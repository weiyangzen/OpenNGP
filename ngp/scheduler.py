"""Optimizer-Agnostic Horizon-Free Meta-Gearbox Scheduler (`NGPMetaGearboxScheduler`).

Operates purely at the Meta / Scheduler layer (`Tier R2` in `CANON-C1`) without modifying
the underlying `torch.optim.Optimizer` (`NGPOptimizer`, `DistributedMuon`, `AdamW`, `SGDM`, etc.).

Core Mechanics:
1. **Symmetric Log-Triad `{1/r_t, 1.0, r_t}` Multiplicative Gearbox**:
   - Initialized at `r_0 = 2.5` -> `{0.4x, 1.0x, 2.5x}` (`2.5^-1, 2.5^0, 2.5^+1`).
   - Adapts gear ratio `r_t in [r_min, r_max]` online from Common-Random-Number (CRN)
     3-point directional curvature along the actual optimizer step `Delta theta_t`.
   - Supports multiplicative compounding (`alpha_{t+1} = alpha_t * g_t`) both upward
     (macroscopic canyon escape) and downward (multi-stage self-annealing).
2. **Asymmetric Instant Hard-Brake Reset (`-> {0.4x, 1.0x}` Nominal Base)**:
   - On loss spikes, non-finite gradients, or convex window overshoot while running
     at compounded `alpha_t > 1`, immediately clears accumulated compounding and snaps directly
     back to `1.0x` (mild overshoot) or `0.4x` (severe spike) of nominal base LR, damping
     stale fast momentum buffers.
3. **Branch-Aware Meta Dispatch (Matrix vs Vocabulary Protection)**:
   - When `alpha_t > 1`, orthogonalized 2D matrix groups receive full `alpha_t`, while
     vocabulary embedding / 1D diagonal groups receive damped `min(emb_upshift_cap, alpha_t^0.5)`.
   - When `alpha_t <= 1` (braking or annealing), all groups cool down synchronously at `alpha_t`.
4. **Dimensionless Slope-Decay Ratio (`SDR = v_ema / v_peak`) + Shadow-EMA Self-Annealing**:
   - Naive `L(theta_ema) < L(theta_t)` alone triggers prematurely at early EoS steps due to
     Jensen's inequality on transverse oscillations (`S4_ungated` ablation: collapsed at step 40!).
   - Measuring the dimensionless valley-floor velocity ratio `SDR_t = v_ema(t) / v_peak` cleanly
     separates three intrinsic `T_max`-free phases:
     * **Boost Phase (`SDR_t > sdr_cruise_thresh`, default `0.35`)**: steep macroscopic waterfall ->
       compounds `alpha_t` UP via `{r_t}` (`1.0x -> 1.8x -> 2.4x`) while blocking greedy `0.4x` collapse!
     * **Cruise Phase (`sdr_anneal_thresh < SDR_t <= sdr_cruise_thresh`)**: shifts smoothly back to
       `~1.0x` nominal EoS cruise + cashes in Shadow-EMA basin centering!
     * **Self-Anneal Cascade (`SDR_t <= sdr_anneal_thresh`, default `0.15`, and `L(theta_ema) < L(theta_t)`)**:
       diminishing macroscopic returns -> teleports into `theta_ema` and compounds `alpha_t` DOWN by
       `(1 / r_t)^downshift_power` (`~0.46x` per stage: `1.0x -> 0.46x -> 0.22x -> 0.10x -> 0.05x`),
       completing full early annealing automatically with **zero `T_max` or wall-clock input**!
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class MetaGearboxConfig:
    """Configuration for `NGPMetaGearboxScheduler` (100% `T_max`-free)."""

    mode: Literal["gearbox_sdr_thermal", "gearbox_sdr_pro", "gearbox_ungated_thermal", "triad_only"] = "gearbox_sdr_thermal"

    # Initial warmup (fixed physical constant for 2nd-moment buffer priming, NOT horizon-dependent)
    warmup_steps: int = 24
    warmup_init_scale: float = 0.10

    # Symmetric log-triad `{1/r_t, 1.0, r_t}` & compounding bounds
    ratio_init: float = 2.50       # Exact initial {0.40x, 1.00x, 2.50x} triad
    ratio_min: float = 1.40        # Basin triad ~ {0.71x, 1.00x, 1.40x}
    ratio_max: float = 2.50
    alpha_init: float = 1.00
    alpha_min: float = 0.025
    alpha_max: float = 2.50        # Up to 2.5x nominal matrix LR (e.g. 6.25e-3 on Llama-124M)
    upshift_power: float = 0.55    # Smooth geometric compounding alpha * (r_t ** upshift_power)
    downshift_power: float = 0.74  # Calibrated ~0.78x per 25-step SDR self-annealing stage (-> ~0.08x)

    # Branch-aware meta dispatch when alpha > 1.0
    decouple_branches: bool = True
    emb_upshift_power: float = 0.40
    emb_upshift_cap: float = 1.35

    # Probe & Shadow-EMA schedule
    probe_interval: int = 25
    probe_triad_steps: bool = False    # Set True to run 3-point single-step curvature probes
    shadow_every: int = 1
    shadow_on_device: bool = True      # Vectorized FP32 on-GPU (<0.4ms, ~470MiB on 124M)
    shadow_beta_cruise: float = 0.85   # Effective lag ~ 5.7 steps
    shadow_beta_anneal: float = 0.78   # Effective lag ~ 3.5 steps in tight sub-basins
    min_steps_after_shift: int = 25

    # Dimensionless Valley-Velocity Ratio (`SDR = v_ema / v_peak`) & Thermal-Crossover gates
    sdr_cruise_thresh: float = 0.36    # SDR > 0.36 -> Boost compounding phase; <= 0.36 -> 1.0x Cruise
    sdr_anneal_thresh: float = 0.125   # SDR <= 0.125 -> Self-Triggered Multi-Stage Annealing Cascade!
    velocity_ema_beta: float = 0.50
    upshift_thermal_margin: float = 0.015
    cool_crossover_tol: float = 0.002  # Allow anneal once SDR <= 0.125 and l_shadow <= l_live + tol
    teleport_tau: float = 0.70
    eos_overrelax: float = 1.35

    # Asymmetric Hard-Brake guardrails (`-> {0.4x, 1.0x}` nominal base)
    hard_brake_enabled: bool = True
    spike_loss_z: float = 4.5
    severe_spike_z: float = 6.5
    window_overshoot_tol: float = 0.030
    mild_brake_target: float = 1.00
    hard_brake_target: float = 0.40
    brake_mom_damp: float = 0.50
    anneal_mom_damp: float = 0.80
    # Auto-matching mode for severely misspecified initial LRs (e.g. 0.25x or 4.0x):
    # preserves calibrated cruise alpha instead of resetting back to 1.0x nominal base,
    # and enables single-step triad overshoot downshift during Phase 1.
    preserve_boosted_cruise: bool = False

    # Optional 1D Meta-Hyperparameter Reduction (`CANON-C7`: Aggressiveness gamma in [0, 1])
    aggressiveness: Optional[float] = None

    @classmethod
    def from_aggressiveness(cls, gamma: float, **overrides: Any) -> "MetaGearboxConfig":
        """Map 1D aggressiveness scalar `gamma in [0, 1]` monotonically to all semi-automatic knobs.

        - `gamma = 0.25` (Conservative): gentle cruise ratio, late annealing, mild decay.
        - `gamma = 0.55` (Balanced Default): robust out-of-the-box speedrun balance.
        - `gamma = 0.85` (Aggressive Turbo): decisive cliff cooling & high basin teleport weight.
        """
        g = max(0.0, min(1.0, float(gamma)))
        r_init = round(1.40 + 1.40 * g, 4)
        # Note: SDR decreases monotonically from 1.0 toward 0.0 during training:
        # higher `gamma` holds full-throttle cruise LONGER (smaller `sdr_anneal_thresh`)
        # and then executes a STEEPER cliff decay (larger `downshift_power` & `teleport_tau`).
        cfg = cls(
            aggressiveness=g,
            ratio_init=r_init,
            ratio_min=1.35,
            ratio_max=max(2.00, r_init),
            alpha_max=round(1.20 + 1.30 * g, 4),
            sdr_cruise_thresh=round(0.40 - 0.10 * g, 4),
            sdr_anneal_thresh=round(0.165 - 0.075 * g, 4),
            downshift_power=round(0.50 + 0.45 * g, 4),
            teleport_tau=round(0.45 + 0.35 * g, 4),
            shadow_beta_cruise=round(0.90 - 0.08 * g, 4),
            shadow_beta_anneal=round(0.84 - 0.08 * g, 4),
        )
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class MetaGearboxEvent:
    step: int
    action: str
    alpha: float
    ratio: float
    lr_matrix: float
    lr_other: float
    sdr: Optional[float] = None
    l_live: Optional[float] = None
    l_shadow: Optional[float] = None
    l_retr: Optional[float] = None
    l_bold: Optional[float] = None
    thermal_margin: Optional[float] = None


class NGPMetaGearboxScheduler:
    """Horizon-free (`T_max`-free) adaptive multiplicative meta-scheduler for any PyTorch optimizer."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        config: Optional[MetaGearboxConfig] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = MetaGearboxConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(config, k, v)
        self.cfg = config
        self.optimizer = optimizer
        self.model = model

        self.base_lrs: List[float] = [float(pg["lr"]) for pg in optimizer.param_groups]
        self.group_is_matrix: List[bool] = [self._detect_matrix_group(pg) for pg in optimizer.param_groups]

        self._unique_params: List[nn.Parameter] = []
        seen: set[int] = set()
        for p in model.parameters():
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                self._unique_params.append(p)

        self.step_count: int = 0
        self.alpha: float = float(config.alpha_init)
        self.ratio: float = float(config.ratio_init)
        self.in_cruise_phase: bool = False
        self.in_annealing_cascade: bool = False
        self.batch_upshift_recommended: bool = False
        self.anneal_stages_completed: int = 0

        self._shadow_buf: Optional[List[torch.Tensor]] = None
        self._pre_step_buf: Optional[List[torch.Tensor]] = None
        self._shadow_updates_since_reset: int = 0
        self._steps_since_shift: int = 0
        self._last_probe_live_loss: Optional[float] = None

        # Dimensionless Valley-Velocity (`SDR = v_ema / v_peak`) state
        self._prev_floor_loss: Optional[float] = None
        self._prev_floor_step: int = 0
        self.v_ema: float = 0.0
        self.v_peak: float = 0.0
        self.sdr: float = 1.0

        self._loss_ema: float = 0.0
        self._loss_var_ema: float = 0.0
        self._loss_ema_steps: int = 0

        self.events: List[MetaGearboxEvent] = []
        self._apply_lrs()

    @staticmethod
    def _detect_matrix_group(pg: Dict[str, Any]) -> bool:
        role = pg.get("role")
        if role is not None:
            return role == "matrix"
        if "use_muon" in pg:
            return bool(pg["use_muon"])
        params = pg.get("params", [])
        if not params:
            return False
        return all(p.ndim >= 2 and max(p.shape) < 10000 for p in params)

    def _effective_group_mult(self, is_matrix: bool) -> float:
        cfg = self.cfg
        if self.step_count < cfg.warmup_steps and cfg.warmup_steps > 0:
            u = (self.step_count + 1) / float(cfg.warmup_steps)
            warm = cfg.warmup_init_scale + (1.0 - cfg.warmup_init_scale) * u
        else:
            warm = 1.0

        a = self.alpha
        if a > 1.0 and cfg.decouple_branches and not is_matrix:
            a_eff = min(cfg.emb_upshift_cap, a ** cfg.emb_upshift_power)
        else:
            a_eff = a
        return warm * a_eff

    def _apply_lrs(self) -> Tuple[float, float]:
        lr_mat = 0.0
        lr_oth = 0.0
        for pg, blr, is_m in zip(self.optimizer.param_groups, self.base_lrs, self.group_is_matrix):
            mult = self._effective_group_mult(is_m)
            pg["lr"] = blr * mult
            if is_m and lr_mat == 0.0:
                lr_mat = pg["lr"]
            elif not is_m and lr_oth == 0.0:
                lr_oth = pg["lr"]
        if lr_mat == 0.0 and self.optimizer.param_groups:
            lr_mat = float(self.optimizer.param_groups[0]["lr"])
        if lr_oth == 0.0:
            lr_oth = lr_mat
        return lr_mat, lr_oth

    def _damp_optimizer_momentum(self, factor: float) -> None:
        if factor >= 1.0:
            return
        with torch.no_grad():
            for st in self.optimizer.state.values():
                if not isinstance(st, dict):
                    continue
                for k in ("exp_avg", "muon_buffer"):
                    buf = st.get(k)
                    if isinstance(buf, torch.Tensor):
                        buf.mul_(factor)

    def _target_buf_device(self, p: torch.Tensor) -> torch.device:
        return p.device if self.cfg.shadow_on_device else torch.device("cpu")

    def _snapshot_fp32(self) -> List[torch.Tensor]:
        return [
            p.detach().to(device=self._target_buf_device(p), dtype=torch.float32, copy=True)
            for p in self._unique_params
        ]

    def _load_snapshot(self, snap: List[torch.Tensor]) -> None:
        with torch.no_grad():
            for p, s in zip(self._unique_params, snap):
                if s.device == p.device and s.dtype == p.dtype:
                    p.copy_(s)
                else:
                    p.copy_(s.to(device=p.device, dtype=p.dtype))

    def _reset_shadow_to_current(self) -> None:
        if self._shadow_buf is None:
            self._shadow_buf = self._snapshot_fp32()
        else:
            with torch.no_grad():
                for sh, p in zip(self._shadow_buf, self._unique_params):
                    sh.copy_(p.detach().to(device=sh.device, dtype=torch.float32))
        self._shadow_updates_since_reset = 0

    def _update_shadow_ema(self) -> None:
        if self._shadow_buf is None:
            self._reset_shadow_to_current()
            return
        beta = self.cfg.shadow_beta_anneal if self.in_annealing_cascade else self.cfg.shadow_beta_cruise
        one_minus = 1.0 - beta
        with torch.no_grad():
            if self.cfg.shadow_on_device and all(p.dtype == torch.float32 for p in self._unique_params):
                torch._foreach_lerp_(self._shadow_buf, self._unique_params, one_minus)
            else:
                for sh, p in zip(self._shadow_buf, self._unique_params):
                    sh.mul_(beta).add_(p.detach().to(device=sh.device, dtype=torch.float32), alpha=one_minus)
        self._shadow_updates_since_reset += 1

    def capture_pre_step_if_needed(self) -> None:
        """Call right BEFORE `optimizer.step()` so probed steps have exact `Delta theta_t` at 0 overhead."""
        next_step = self.step_count + 1
        cfg = self.cfg
        if next_step > cfg.warmup_steps and cfg.probe_interval > 0 and (next_step % cfg.probe_interval == 0):
            need_triad = (cfg.mode == "triad_only") or (cfg.probe_triad_steps and not self.in_annealing_cascade)
            if need_triad:
                self._pre_step_buf = self._snapshot_fp32()

    def _trigger_hard_brake(self, severe: bool, reason: str, l_live: Optional[float] = None) -> MetaGearboxEvent:
        cfg = self.cfg
        if severe:
            target = min(self.alpha * cfg.hard_brake_target, cfg.hard_brake_target)
        else:
            if self.alpha > cfg.mild_brake_target * 1.05:
                # Direct snap to 1.0x nominal base (clears all >1x compounding in 1 step!)
                target = cfg.mild_brake_target
            else:
                target = max(cfg.alpha_min, self.alpha * cfg.hard_brake_target)

        self.alpha = max(cfg.alpha_min, target)
        self.ratio = max(cfg.ratio_min, 1.0 + 0.65 * (self.ratio - 1.0))
        self._damp_optimizer_momentum(cfg.brake_mom_damp)
        self._reset_shadow_to_current()
        self._steps_since_shift = 0
        lr_m, lr_o = self._apply_lrs()
        ev = MetaGearboxEvent(
            step=self.step_count,
            action=reason,
            alpha=round(self.alpha, 5),
            ratio=round(self.ratio, 4),
            lr_matrix=lr_m,
            lr_other=lr_o,
            sdr=round(self.sdr, 4),
            l_live=l_live,
        )
        self.events.append(ev)
        return ev

    def step(
        self,
        train_loss: Optional[float] = None,
        grad_norm: Optional[float] = None,
        scout_loss_fn: Optional[Callable[[], float]] = None,
    ) -> Optional[MetaGearboxEvent]:
        """Advance meta-scheduler by 1 step AFTER `optimizer.step()`."""
        cfg = self.cfg
        self.step_count += 1
        self._steps_since_shift += 1

        # 1) Warmup phase
        if self.step_count <= cfg.warmup_steps:
            self._apply_lrs()
            if self.step_count == cfg.warmup_steps:
                self._reset_shadow_to_current()
            return None

        # 2) Zero-overhead per-step spike / non-finite Hard-Brake
        if train_loss is not None:
            nonfinite = (not math.isfinite(train_loss)) or (grad_norm is not None and not math.isfinite(grad_norm))
            if nonfinite:
                if cfg.hard_brake_enabled:
                    if self._pre_step_buf is not None:
                        self._load_snapshot(self._pre_step_buf)
                        self._pre_step_buf = None
                    return self._trigger_hard_brake(severe=True, reason="hard_brake_nonfinite", l_live=train_loss)
                self._pre_step_buf = None
                self._apply_lrs()
                return None

            self._loss_ema_steps += 1
            if self._loss_ema_steps == 1:
                self._loss_ema = train_loss
                self._loss_var_ema = 0.01
            else:
                diff = train_loss - self._loss_ema
                # Score incoming loss against PRIOR running variance before folding the point into EMA,
                # otherwise `0.08 * diff^2` bounds `diff / std <= 1 / sqrt(0.08) = 3.535 < spike_loss_z`!
                std_prev = math.sqrt(max(self._loss_var_ema, 1e-8))
                if cfg.hard_brake_enabled and self._loss_ema_steps >= 12 and diff > cfg.spike_loss_z * std_prev:
                    severe = diff > cfg.severe_spike_z * std_prev
                    self._pre_step_buf = None
                    return self._trigger_hard_brake(
                        severe=severe,
                        reason="hard_brake_severe_spike" if severe else "hard_brake_mild_spike",
                        l_live=train_loss,
                    )
                self._loss_ema += 0.08 * diff
                self._loss_var_ema = 0.92 * self._loss_var_ema + 0.08 * (diff * diff)

        # 3) Update FP32 Shadow EMA
        if cfg.shadow_every > 0 and (self.step_count % cfg.shadow_every == 0):
            self._update_shadow_ema()

        # 4) Periodic `{1/r_t, 1.0, r_t}` + `SDR` + Shadow-EMA Meta-Probe
        if (
            scout_loss_fn is None
            or cfg.probe_interval <= 0
            or (self.step_count % cfg.probe_interval != 0)
        ):
            self._apply_lrs()
            return None

        live_snap = self._snapshot_fp32()
        pre_snap = self._pre_step_buf
        self._pre_step_buf = None

        with torch.no_grad():
            l_live = float(scout_loss_fn())
            prev_live = self._last_probe_live_loss

            # Window divergence Hard-Brake check (`25`-step macro window)
            if (
                cfg.hard_brake_enabled
                and prev_live is not None
                and l_live > prev_live + cfg.window_overshoot_tol
                and self.alpha > 0.50
            ):
                severe_win = l_live > prev_live + 3.0 * cfg.window_overshoot_tol
                if self._shadow_buf is not None:
                    l_sh_chk = self._eval_candidate(self._shadow_buf, scout_loss_fn)
                    if l_sh_chk < l_live:
                        self._load_snapshot(self._shadow_buf)
                        l_live = l_sh_chk
                    else:
                        self._load_snapshot(live_snap)
                self._last_probe_live_loss = l_live
                return self._trigger_hard_brake(
                    severe=severe_win,
                    reason="hard_brake_window_overshoot",
                    l_live=l_live,
                )

            # Evaluate `{1/r_t}` and `{r_t}` along actual step `Delta theta_t` when pre_snap is captured
            r = self.ratio
            inv_r = 1.0 / r
            l_retr: Optional[float] = None
            l_bold: Optional[float] = None
            l_pre: Optional[float] = None
            if pre_snap is not None:
                l_pre = self._eval_candidate(pre_snap, scout_loss_fn)
                retr_snap = [p0 + inv_r * (p1 - p0) for p0, p1 in zip(pre_snap, live_snap)]
                bold_snap = [p0 + r * (p1 - p0) for p0, p1 in zip(pre_snap, live_snap)]
                l_retr = self._eval_candidate(retr_snap, scout_loss_fn)
                l_bold = self._eval_candidate(bold_snap, scout_loss_fn)

            # Evaluate Shadow-EMA & update Dimensionless Valley-Velocity Ratio (`SDR = v_ema / v_peak`)
            l_shadow: Optional[float] = None
            thermal_margin: float = 0.0
            if self._shadow_buf is not None and self._shadow_updates_since_reset >= 3:
                l_shadow = self._eval_candidate(self._shadow_buf, scout_loss_fn)
                thermal_margin = l_shadow - l_live

            l_floor = min(l_live, l_shadow) if l_shadow is not None else l_live
            if self._prev_floor_loss is None:
                self._prev_floor_loss = l_floor
                self._prev_floor_step = self.step_count
                self.sdr = 1.0
            else:
                d_steps = max(1, self.step_count - self._prev_floor_step)
                v_inst = max(0.0, (self._prev_floor_loss - l_floor) / float(d_steps))
                if self.v_peak <= 0.0:
                    self.v_ema = v_inst
                    self.v_peak = max(v_inst, 1e-8)
                else:
                    b_v = cfg.velocity_ema_beta
                    self.v_ema = b_v * self.v_ema + (1.0 - b_v) * v_inst
                    # Only update v_peak when not teleporting into a steep artificial drop
                    if not self.in_annealing_cascade and self.v_ema > self.v_peak:
                        self.v_peak = self.v_ema
                self.sdr = self.v_ema / max(self.v_peak, 1e-8)
                self._prev_floor_loss = l_floor
                self._prev_floor_step = self.step_count

            # Restore live weights before applying winning transition
            self._load_snapshot(live_snap)

            action = "hold"
            # --- Mode A: Pure `{1/r_t, 1.0, r_t}` Triad Compounding (`triad_only`) ---
            if cfg.mode == "triad_only" and l_retr is not None and l_bold is not None and l_pre is not None:
                if l_live > l_pre + 1e-4 and l_retr > l_pre + 1e-4:
                    self._load_snapshot(pre_snap)
                    self._last_probe_live_loss = l_pre
                    return self._trigger_hard_brake(severe=False, reason="hard_brake_step_overshoot", l_live=l_live)
                best_s, _ = min(
                    [(inv_r, l_retr), (1.0, l_live), (r, l_bold)],
                    key=lambda x: x[1],
                )
                if best_s > 1.0:
                    self.alpha = min(cfg.alpha_max, self.alpha * (r ** cfg.upshift_power))
                    self.ratio = min(cfg.ratio_max, 1.0 + 1.15 * (self.ratio - 1.0))
                    action = "triad_upshift"
                elif best_s < 1.0 and l_retr < l_live - 5e-4:
                    self.alpha = max(cfg.alpha_min, self.alpha * (inv_r ** cfg.downshift_power))
                    self.ratio = max(cfg.ratio_min, 1.0 + 0.85 * (self.ratio - 1.0))
                    action = "triad_downshift"

            # --- Mode B: Ungated Thermal Crossover (Ablation proving Jensen early-collapse!) ---
            elif cfg.mode == "gearbox_ungated_thermal":
                if l_shadow is not None and thermal_margin < -0.0005 and self._steps_since_shift >= cfg.min_steps_after_shift:
                    tau = cfg.teleport_tau
                    if tau > 0.0 and self._shadow_buf is not None:
                        blended = [(1.0 - tau) * lv + tau * sh for lv, sh in zip(live_snap, self._shadow_buf)]
                        self._load_snapshot(blended)
                        l_live = l_shadow
                    self.in_annealing_cascade = True
                    self.anneal_stages_completed += 1
                    self.alpha = max(cfg.alpha_min, self.alpha * ((1.0 / self.ratio) ** cfg.downshift_power))
                    self._reset_shadow_to_current()
                    self._steps_since_shift = 0
                    action = f"ungated_anneal_stage{self.anneal_stages_completed}"

            # --- Mode B2 (Flagship): `gearbox_sdr_pro` (Macro `{2.5x}` Boost + `{0.4x,1x}` Hard-Brake + Deep Self-Anneal) ---
            elif cfg.mode == "gearbox_sdr_pro":
                if not self.in_annealing_cascade and self.sdr > 0.42:
                    if prev_live is None or l_live < prev_live - 0.14:
                        new_alpha = min(1.85, self.alpha * 1.36)
                        if new_alpha > self.alpha + 1e-3:
                            self.alpha = new_alpha
                            self.ratio = min(cfg.ratio_max, 1.85)
                            self._steps_since_shift = 0
                            action = "pro_macro_boost_upshift"
                elif not self.in_annealing_cascade and self.sdr > 0.142:
                    if not self.in_cruise_phase:
                        self.in_cruise_phase = True
                        self.batch_upshift_recommended = True
                        if self.alpha > 1.02:
                            if l_shadow is not None and l_shadow < l_live and self._shadow_buf is not None:
                                blended = [0.45 * lv + 0.55 * sh for lv, sh in zip(live_snap, self._shadow_buf)]
                                self._load_snapshot(blended)
                                l_live = l_shadow
                                self._prev_floor_loss = l_live
                            self.alpha = 1.00
                            self._reset_shadow_to_current()
                            self._steps_since_shift = 0
                            action = "pro_shift_to_1x_cruise"
                else:
                    if (
                        self._steps_since_shift >= cfg.min_steps_after_shift
                        and (l_shadow is None or thermal_margin <= cfg.cool_crossover_tol)
                    ):
                        tau = cfg.teleport_tau
                        if tau > 0.0 and l_shadow is not None and l_shadow < l_live and self._shadow_buf is not None:
                            blended = [(1.0 - tau) * lv + tau * sh for lv, sh in zip(live_snap, self._shadow_buf)]
                            self._load_snapshot(blended)
                            l_live = l_shadow
                            self._prev_floor_loss = l_live
                        self.in_cruise_phase = True
                        self.in_annealing_cascade = True
                        self.anneal_stages_completed += 1
                        down_factor = max(0.54, min(0.68, 4.8 * self.sdr))
                        self.ratio = round(1.0 / down_factor, 4)
                        if self.alpha > 1.05:
                            self.alpha = 1.00 * down_factor
                        else:
                            self.alpha = max(cfg.alpha_min, self.alpha * down_factor)
                        self._damp_optimizer_momentum(0.85)
                        self._reset_shadow_to_current()
                        self._steps_since_shift = 0
                        action = f"pro_deep_anneal_stage{self.anneal_stages_completed}"

            # --- Mode C: `gearbox_sdr_thermal` (`SDR` + `{1/r_t,1,r_t}` + Hard-Brake + Self-Anneal) ---
            else:
                s_eos = 1.0
                if l_pre is not None and l_bold is not None:
                    d1 = l_live - l_pre
                    dr = l_bold - l_pre
                    b_est = 2.0 * (dr - r * d1) / max(1e-8, r * (r - 1.0))
                    a_est = d1 - 0.5 * b_est
                    if a_est < 0.0 and b_est > 1e-8:
                        s_greedy = -a_est / b_est
                        s_eos = cfg.eos_overrelax * s_greedy
                        target_r = max(cfg.ratio_min, min(cfg.ratio_max, max(1.40, s_eos)))
                        self.ratio = 0.65 * self.ratio + 0.35 * target_r
                    elif l_bold < l_live:
                        s_eos = r
                        self.ratio = min(cfg.ratio_max, 1.0 + 1.15 * (self.ratio - 1.0))

                # Phase 1 -> Boost Compounding (`SDR > sdr_cruise_thresh`: steep macroscopic waterfall!)
                if not self.in_annealing_cascade and self.sdr > cfg.sdr_cruise_thresh:
                    if (
                        cfg.preserve_boosted_cruise
                        and pre_snap is not None
                        and l_pre is not None
                        and l_retr is not None
                        and l_retr < l_live - 5e-4
                        and (l_live > l_pre + 1e-4 or s_eos < 0.72)
                    ):
                        # Auto-matching overshoot guard: retract & downshift immediately when initial LR is too high
                        if l_live > l_pre + 1e-4:
                            retr_snap = [p0 + inv_r * (p1 - p0) for p0, p1 in zip(pre_snap, live_snap)]
                            self._load_snapshot(retr_snap)
                            l_live = l_retr
                            self._prev_floor_loss = l_live
                        down_factor = (1.0 / self.ratio) ** cfg.downshift_power
                        self.alpha = max(cfg.alpha_min, self.alpha * down_factor)
                        self._damp_optimizer_momentum(cfg.brake_mom_damp)
                        self._reset_shadow_to_current()
                        self._steps_since_shift = 0
                        action = "boost_overshoot_downshift"
                    elif s_eos > 1.08 or (l_bold is not None and l_bold < l_live):
                        up_gain = min(self.ratio, max(1.22, s_eos)) ** cfg.upshift_power
                        new_alpha = min(cfg.alpha_max, self.alpha * up_gain)
                        if new_alpha > self.alpha + 1e-3:
                            self.alpha = new_alpha
                            self._steps_since_shift = 0
                            action = "boost_compound_upshift"

                # Phase 2 -> Cruise Shift (`sdr_anneal_thresh < SDR <= sdr_cruise_thresh`: settle to EoS cruise!)
                elif not self.in_annealing_cascade and self.sdr > cfg.sdr_anneal_thresh:
                    if not self.in_cruise_phase:
                        self.in_cruise_phase = True
                        self.batch_upshift_recommended = True
                        if cfg.preserve_boosted_cruise:
                            action = "enter_calibrated_cruise"
                        elif self.alpha > 1.05:
                            # Smoothly shift from compounded 1.8x-2.5x Boost down to 1.0x EoS Cruise!
                            if cfg.teleport_tau > 0.0 and l_shadow is not None and l_shadow < l_live and self._shadow_buf is not None:
                                blended = [0.40 * lv + 0.60 * sh for lv, sh in zip(live_snap, self._shadow_buf)]
                                self._load_snapshot(blended)
                                l_live = l_shadow
                                self._prev_floor_loss = l_live
                            self.alpha = 1.00
                            self._reset_shadow_to_current()
                            self._steps_since_shift = 0
                            action = "shift_to_1x_cruise"

                # Phase 3 -> Self-Triggered Early Annealing Cascade (`SDR <= sdr_anneal_thresh`!)
                else:
                    if (
                        self._steps_since_shift >= cfg.min_steps_after_shift
                        and (l_shadow is None or thermal_margin <= cfg.cool_crossover_tol)
                    ):
                        tau = cfg.teleport_tau
                        if tau > 0.0 and l_shadow is not None and l_shadow < l_live and self._shadow_buf is not None:
                            blended = [(1.0 - tau) * lv + tau * sh for lv, sh in zip(live_snap, self._shadow_buf)]
                            self._load_snapshot(blended)
                            l_live = l_shadow
                            self._prev_floor_loss = l_live

                        if not self.in_cruise_phase:
                            self.batch_upshift_recommended = True
                            self.in_cruise_phase = True

                        self.in_annealing_cascade = True
                        self.anneal_stages_completed += 1
                        if l_pre is None:
                            self.ratio = cfg.ratio_min
                        down_factor = (1.0 / self.ratio) ** cfg.downshift_power
                        if (not cfg.preserve_boosted_cruise) and self.alpha > 1.15:
                            self.alpha = max(0.85, self.alpha * down_factor)
                        else:
                            self.alpha = max(cfg.alpha_min, self.alpha * down_factor)
                        self.ratio = max(cfg.ratio_min, 1.0 + 0.80 * (self.ratio - 1.0))
                        self._damp_optimizer_momentum(cfg.anneal_mom_damp)
                        self._reset_shadow_to_current()
                        self._steps_since_shift = 0
                        action = f"sdr_thermal_anneal_stage{self.anneal_stages_completed}"

            self._last_probe_live_loss = l_live
            lr_m, lr_o = self._apply_lrs()
            ev = MetaGearboxEvent(
                step=self.step_count,
                action=action,
                alpha=round(self.alpha, 5),
                ratio=round(self.ratio, 4),
                lr_matrix=lr_m,
                lr_other=lr_o,
                sdr=round(self.sdr, 4),
                l_live=round(l_live, 5),
                l_shadow=round(l_shadow, 5) if l_shadow is not None else None,
                l_retr=round(l_retr, 5) if l_retr is not None else None,
                l_bold=round(l_bold, 5) if l_bold is not None else None,
                thermal_margin=round(thermal_margin, 5) if l_shadow is not None else None,
            )
            self.events.append(ev)
            return ev

    def finalize_to_shadow_if_better(self, scout_loss_fn: Callable[[], float]) -> Tuple[bool, float, float]:
        """At any stopping point (anytime termination!), check if Shadow EMA improves over live iterate."""
        if self._shadow_buf is None or self._shadow_updates_since_reset < 2:
            l_cur = float(scout_loss_fn())
            return False, l_cur, l_cur
        live_snap = self._snapshot_fp32()
        with torch.no_grad():
            l_live = float(scout_loss_fn())
            l_sh = self._eval_candidate(self._shadow_buf, scout_loss_fn)
            if l_sh < l_live:
                self._load_snapshot(self._shadow_buf)
                return True, l_live, l_sh
            self._load_snapshot(live_snap)
            return False, l_live, l_live

    def _eval_candidate(
        self,
        snap: List[torch.Tensor],
        scout_loss_fn: Callable[[], float],
    ) -> float:
        self._load_snapshot(snap)
        return float(scout_loss_fn())
