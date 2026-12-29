"""Zero-Extra-VRAM Adaptive Parameter Governor (`NGPAdaptiveGovernor`).

Lightweight (`<1 ms/step`, `0` extra GPU optimizer-state tensors), opt-in adaptive
controller layered cleanly on top of `NGPOptimizer` (or any PyTorch optimizer /
optimizer list such as `[AdamW, BaselineMuon]`).

Four orthogonal, individually toggleable sub-modules:
  1. `enable_group_trust`: Per-family (`embed_head`, `attn_qkv`, `mlp_proj`, `norm_1d`)
     trust-ratio & gradient-momentum cosine alignment auto-LR within `[0.70, 1.35]`.
  2. `enable_shock_brake`: Single-step (non-latching) soft step-size brake `[0.35, 1.0]`
     triggered by robust EMA+MAD spikes on `train_loss`, `grad_norm`, or negative `cos(g, m)`.
  3. `enable_reversible_cruise`: Reversible cruise / hold / re-ignite controller that
     prevents one-way ratchet premature LR freezing via log-log loss velocity monitoring,
     plus clean steep cooldown over `cooldown_frac`.
  4. `enable_phase_momentum`: Phase-coupled momentum `mu` (`0.90 -> 0.95 -> 0.80`) &
     proportional cooldown weight-decay scaling driven by zero-memory gradient autocorrelation
     `rho_g = cos(g_t, m_{t-1})`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn

SEMANTIC_FAMILIES: Tuple[str, ...] = ("embed_head", "attn_qkv", "mlp_proj", "norm_1d")


@dataclass
class NGPAdaptiveGovernorConfig:
    """Configuration for `NGPAdaptiveGovernor` (all 4 sub-modules individually toggleable)."""

    # Four orthogonal sub-module toggles
    enable_group_trust: bool = True
    enable_shock_brake: bool = True
    enable_reversible_cruise: bool = True
    enable_phase_momentum: bool = True

    # Global horizon & schedule envelope (`progress` passed per step, or `None` for 0 T_max blind mode)
    warmup_frac: float = 0.04
    warmup_steps_blind: int = 16
    cooldown_frac: float = 0.25
    min_lr_scale: float = 0.02
    cooldown_power: float = 1.25

    # Sub-module 1: Per-Group Trust-Ratio Auto-LR
    group_mult_min: float = 0.70
    group_mult_max: float = 1.35
    group_ema_beta: float = 0.90
    group_adapt_rate: float = 0.06
    group_cos_target: float = 0.08
    group_ratio_high: float = 1.85

    # Sub-module 2: Data-Shock Soft Brake (single-step, never latches LR down)
    shock_ema_beta: float = 0.92
    shock_z: float = 3.5
    shock_grad_z: float = 4.0
    shock_cos_neg_thresh: float = -0.10
    shock_min_trust: float = 0.35
    shock_warmup_steps: int = 12

    # Sub-module 3: Reversible Cruise / Hold / Re-Ignite Controller
    velocity_window: int = 16
    powerlaw_exponent: float = 0.22
    stall_vel_ratio: float = 0.30
    reignite_vel_ratio: float = 0.16
    alpha_min_cruise: float = 0.55
    alpha_max_cruise: float = 1.30
    reignite_boost: float = 1.15
    reignite_cooldown_steps: int = 20
    max_reignites: int = 8
    ratchet_decay: float = 0.82  # Used when enable_reversible_cruise=False (one-way ratchet LOO)

    # Sub-module 4: Phase-Coupled Momentum `mu` & Weight Decay
    mu_early: float = 0.90
    mu_cruise: float = 0.95
    mu_end: float = 0.80
    wd_cooldown_floor: float = 0.25
    autocorr_beta: float = 0.90


@dataclass
class GovernorTelemetry:
    """Lightweight per-step scalar telemetry returned by `NGPAdaptiveGovernor`."""

    step: int
    alpha_now: float
    step_trust: float
    shock_triggered: bool
    reignited: bool
    mu_now: float
    wd_mult: float
    global_cos_gm: float
    grad_norm: float
    vel_ratio: float
    group_mults: Dict[str, float] = field(default_factory=dict)
    step_overhead_s: float = 0.0


def classify_param_family(name: str, param: nn.Parameter) -> str:
    """Classify a named parameter into one of 4 semantic families:
    `embed_head`, `attn_qkv`, `mlp_proj`, or `norm_1d`.
    """
    low = name.lower()
    segs = low.split(".")

    # 1) 1D scalars, norms, gains, biases -> norm_1d
    if param.ndim < 2 or "norm" in low or "ln_" in low or low.endswith(".gains") or low.endswith(".bias") or low == "bias":
        return "norm_1d"

    # 2) Embeddings & vocabulary/output readout heads -> embed_head
    is_root_proj = len(segs) == 2 and segs[0] in ("proj", "output", "logits", "readout", "head", "lm_head")
    is_vocab_aspect = (
        param.ndim == 2
        and max(param.shape[0], param.shape[1]) >= 16384
        and max(param.shape[0], param.shape[1]) >= 12 * max(1, min(param.shape[0], param.shape[1]))
    )
    if (
        "embed" in low
        or "wte" in low
        or "wpe" in low
        or "lm_head" in low
        or "output_head" in low
        or is_root_proj
        or is_vocab_aspect
    ):
        return "embed_head"

    # 3) Attention projections -> attn_qkv
    if (
        "attn" in low
        or "qkv" in low
        or "c_attn" in low
        or any(tok in segs for tok in ("q", "k", "v", "q_proj", "k_proj", "v_proj", "o_proj"))
    ):
        return "attn_qkv"

    # 4) MLP & other hidden 2D+ matrices -> mlp_proj
    return "mlp_proj"


def _find_existing_momentum_tensor(opt: torch.optim.Optimizer, p: nn.Parameter) -> Optional[torch.Tensor]:
    """Read existing first-moment buffer from optimizer state without allocating anything."""
    st = opt.state.get(p)
    if not st:
        return None
    for key in ("exp_avg", "momentum_buffer", "muon_buffer", "momentum"):
        buf = st.get(key)
        if torch.is_tensor(buf) and buf.shape == p.shape:
            return buf
    return None


class NGPAdaptiveGovernor:
    """Zero-extra-VRAM Adaptive Parameter Governor for `NGPOptimizer` and baseline optimizers.

    Attaches cleanly to one `Optimizer` or a sequence of `Optimizer`s (`[opt_adam, opt_muon]`),
    partitions mixed param groups by semantic family (`0` extra GPU tensors; optimizer state is
    keyed by `Parameter` identity), and modulates per-family LR, single-step shock trust,
    reversible cruise/re-ignite alpha, and phase-coupled momentum & weight decay in `<1 ms/step`.
    """

    def __init__(
        self,
        optimizer: Union[torch.optim.Optimizer, Sequence[torch.optim.Optimizer]],
        model: nn.Module,
        config: Optional[NGPAdaptiveGovernorConfig] = None,
    ) -> None:
        self.cfg = config if config is not None else NGPAdaptiveGovernorConfig()
        self.optimizers: List[torch.optim.Optimizer] = (
            [optimizer] if isinstance(optimizer, torch.optim.Optimizer) else list(optimizer)
        )
        self.model = model

        # Map parameter data_ptr -> semantic family (`embed_head`, `attn_qkv`, `mlp_proj`, `norm_1d`)
        self._ptr_to_family: Dict[int, str] = {}
        for pname, p in model.named_parameters():
            if p.requires_grad and p.data_ptr() not in self._ptr_to_family:
                self._ptr_to_family[p.data_ptr()] = classify_param_family(pname, p)

        # Partition mixed param groups by semantic family (0 extra GPU tensors!) when
        # `enable_group_trust=True` so each family can receive an independent trust-ratio LR multiplier.
        # When `enable_group_trust=False`, keep original fused optimizer param_groups intact for max GPU throughput!
        self._group_meta: List[Dict[str, Any]] = []
        for opt in self.optimizers:
            if self.cfg.enable_group_trust:
                new_groups: List[Dict[str, Any]] = []
                for pg in opt.param_groups:
                    params = list(pg["params"])
                    by_fam: Dict[str, List[nn.Parameter]] = {}
                    for p in params:
                        fam = self._ptr_to_family.get(p.data_ptr(), "norm_1d" if p.ndim < 2 else "mlp_proj")
                        by_fam.setdefault(fam, []).append(p)
                    if len(by_fam) <= 1:
                        fam_only = next(iter(by_fam.keys())) if by_fam else "mlp_proj"
                        pg["governor_family"] = fam_only
                        new_groups.append(pg)
                    else:
                        for fam in SEMANTIC_FAMILIES:
                            plist = by_fam.get(fam)
                            if not plist:
                                continue
                            sub_pg = {k: v for k, v in pg.items() if k != "params"}
                            sub_pg["params"] = plist
                            sub_pg["governor_family"] = fam
                            new_groups.append(sub_pg)
                opt.param_groups = new_groups
            for pg in opt.param_groups:
                self._group_meta.append(
                    {
                        "opt": opt,
                        "pg": pg,
                        "family": str(pg.get("governor_family", "mlp_proj")),
                        "base_lr": float(pg["lr"]),
                        "base_wd": float(pg.get("weight_decay", 0.0)),
                        "has_matrix_mu": (
                            ("matrix_momentum" in pg)
                            or ("mu" in pg)
                            or ("momentum" in pg and pg.get("use_muon", False))
                            or (pg.get("role") == "matrix" and "momentum" in pg)
                        ),
                    }
                )

        # Pure O(1) Python scalar controller state (ZERO extra GPU tensors!)
        self.step_count: int = 0
        self.alpha_now: float = 1.0
        self.alpha_peak: float = 1.0
        self.cruise_alpha: float = 1.0
        self.step_trust_now: float = 1.0
        self.mu_now: float = float(self.cfg.mu_early if self.cfg.enable_phase_momentum else self.cfg.mu_cruise)
        self.wd_mult_now: float = 1.0
        self.shock_brake_count: int = 0
        self.reignite_count: int = 0
        self.governor_overhead_s: float = 0.0

        self.group_mults: Dict[str, float] = {f: 1.0 for f in SEMANTIC_FAMILIES}
        self._group_cos_ema: Dict[str, float] = {f: 0.0 for f in SEMANTIC_FAMILIES}
        self._group_ratio_ema: Dict[str, float] = {f: 0.0 for f in SEMANTIC_FAMILIES}

        self._loss_ema: Optional[float] = None
        self._loss_mad_ema: float = 0.05
        self._gnorm_ema: Optional[float] = None
        self._gnorm_mad_ema: float = 0.10
        self._rho_g_ema: float = 0.0

        self._loss_history: List[Tuple[int, float]] = []
        self._vel_peak_ema: float = float(self.cfg.powerlaw_exponent)
        self._steps_since_reignite: int = 999
        self._consec_plateau_windows: int = 0
        self._blind_in_cooldown: bool = False
        self._blind_cooldown_start_step: int = 0
        self._last_vel_ratio: float = 1.0

    @torch.no_grad()
    def _collect_family_stats(self) -> Tuple[Dict[str, Tuple[float, float, float]], float, float]:
        """Collect per-family `(cos_gm, ratio_gw, g_norm)` plus global `(cos_gm, grad_norm)` in 1 GPU->CPU sync."""
        # Accumulate 4 scalar 0-D tensors per family on device: [g_sq, w_sq, m_sq, gm_dot]
        fam_to_idx = {f: i for i, f in enumerate(SEMANTIC_FAMILIES)}
        ref_dev: Optional[torch.device] = None
        for gm in self._group_meta:
            for p in gm["pg"]["params"]:
                if p.grad is not None:
                    ref_dev = p.device
                    break
            if ref_dev is not None:
                break

        if ref_dev is None:
            empty = {f: (0.0, 0.0, 0.0) for f in SEMANTIC_FAMILIES}
            return empty, 0.0, 0.0

        acc = [torch.zeros(4, device=ref_dev, dtype=torch.float32) for _ in SEMANTIC_FAMILIES]

        for gm in self._group_meta:
            opt = gm["opt"]
            f_idx = fam_to_idx.get(gm["family"], 2)
            slot = acc[f_idx]
            grads: List[torch.Tensor] = []
            weights: List[torch.Tensor] = []

            for p in gm["pg"]["params"]:
                g = p.grad
                if g is None:
                    continue
                grads.append(g)
                weights.append(p.data)
                m = _find_existing_momentum_tensor(opt, p)
                if m is not None:
                    # Stride-subsample huge vocab tensors (>4M elems) to stay <0.05ms & zero mem spike
                    if g.numel() > 4_000_000:
                        g_v = g.detach().reshape(-1)[::16].float()
                        m_v = m.detach().reshape(-1)[::16].float()
                        scale = 16.0
                    else:
                        g_v = g.detach().reshape(-1).float()
                        m_v = m.detach().reshape(-1).float()
                        scale = 1.0
                    slot[2] = slot[2] + scale * torch.dot(m_v, m_v)
                    slot[3] = slot[3] + scale * torch.dot(g_v, m_v)

            if grads:
                # Vectorized multi-tensor norm (1 fused CUDA launch per family!)
                g_norms = torch._foreach_norm(grads)
                w_norms = torch._foreach_norm(weights)
                g_sq_sum = torch.stack([t.float().square() for t in g_norms]).sum()
                w_sq_sum = torch.stack([t.float().square() for t in w_norms]).sum()
                slot[0] = slot[0] + g_sq_sum
                slot[1] = slot[1] + w_sq_sum

        # ONE single GPU -> CPU transfer for all 16 scalars!
        packed = torch.stack(acc, dim=0).cpu().tolist()
        fam_stats: Dict[str, Tuple[float, float, float]] = {}
        tot_g_sq = 0.0
        tot_m_sq = 0.0
        tot_gm = 0.0
        for f, row in zip(SEMANTIC_FAMILIES, packed):
            g_sq, w_sq, m_sq, gm_dot = float(row[0]), float(row[1]), float(row[2]), float(row[3])
            g_n = math.sqrt(max(0.0, g_sq))
            w_n = math.sqrt(max(0.0, w_sq))
            m_n = math.sqrt(max(0.0, m_sq))
            cos_f = (gm_dot / max(g_n * m_n, 1e-12)) if (g_n > 0.0 and m_n > 0.0) else 0.0
            cos_f = max(-1.0, min(1.0, cos_f))
            ratio_f = g_n / max(w_n, 1e-8)
            fam_stats[f] = (cos_f, ratio_f, g_n)
            tot_g_sq += g_sq
            tot_m_sq += m_sq
            tot_gm += gm_dot

        glob_gn = math.sqrt(max(0.0, tot_g_sq))
        glob_mn = math.sqrt(max(0.0, tot_m_sq))
        glob_cos = (tot_gm / max(glob_gn * glob_mn, 1e-12)) if (glob_gn > 0.0 and glob_mn > 0.0) else 0.0
        glob_cos = max(-1.0, min(1.0, glob_cos))
        return fam_stats, glob_cos, glob_gn

    def _update_shock_brake(self, train_loss: float, grad_norm: float, global_cos: float) -> Tuple[float, bool]:
        cfg = self.cfg
        finite_loss = math.isfinite(train_loss)
        finite_gn = math.isfinite(grad_norm)

        if self._loss_ema is None and finite_loss:
            self._loss_ema = train_loss
            self._loss_mad_ema = max(0.02, 0.05 * abs(train_loss))
        if self._gnorm_ema is None and finite_gn and grad_norm > 0.0:
            self._gnorm_ema = grad_norm
            self._gnorm_mad_ema = max(0.05, 0.15 * grad_norm)

        triggered = False
        step_trust = 1.0

        if cfg.enable_shock_brake and self.step_count > cfg.shock_warmup_steps:
            if (not finite_loss) or (not finite_gn):
                triggered = True
                step_trust = cfg.shock_min_trust
            else:
                z_loss = abs(train_loss - (self._loss_ema or train_loss)) / max(self._loss_mad_ema, 1e-3)
                z_gn = (
                    (grad_norm - self._gnorm_ema) / max(self._gnorm_mad_ema, 1e-3)
                    if (self._gnorm_ema is not None and grad_norm > 0.0)
                    else 0.0
                )
                neg_cos_excess = (
                    (cfg.shock_cos_neg_thresh - global_cos) if global_cos < cfg.shock_cos_neg_thresh else 0.0
                )
                if z_loss > cfg.shock_z or z_gn > cfg.shock_grad_z or neg_cos_excess > 0.0:
                    sev = max(
                        max(0.0, (z_loss - cfg.shock_z) / max(cfg.shock_z, 1.0)),
                        max(0.0, (z_gn - cfg.shock_grad_z) / max(cfg.shock_grad_z, 1.0)),
                        neg_cos_excess / 0.25,
                    )
                    step_trust = max(cfg.shock_min_trust, min(0.85, 1.0 / (1.0 + 0.85 * (1.0 + sev))))
                    triggered = True

        # Update robust EMAs (damp outlier contamination when shocked)
        b = cfg.shock_ema_beta
        eff_b = 0.98 if triggered else b
        if finite_loss:
            prev_l = self._loss_ema if self._loss_ema is not None else train_loss
            dev_l = abs(train_loss - prev_l)
            self._loss_ema = eff_b * prev_l + (1.0 - eff_b) * train_loss
            self._loss_mad_ema = eff_b * self._loss_mad_ema + (1.0 - eff_b) * dev_l
        if finite_gn and grad_norm > 0.0:
            prev_g = self._gnorm_ema if self._gnorm_ema is not None else grad_norm
            dev_g = abs(grad_norm - prev_g)
            self._gnorm_ema = eff_b * prev_g + (1.0 - eff_b) * grad_norm
            self._gnorm_mad_ema = eff_b * self._gnorm_mad_ema + (1.0 - eff_b) * dev_g

        if triggered:
            self.shock_brake_count += 1
        return step_trust, triggered

    def _update_group_trust(self, fam_stats: Dict[str, Tuple[float, float, float]], in_warmup: bool) -> None:
        cfg = self.cfg
        if not cfg.enable_group_trust:
            for f in SEMANTIC_FAMILIES:
                self.group_mults[f] = 1.0
            return

        b = cfg.group_ema_beta
        for f in SEMANTIC_FAMILIES:
            cos_f, ratio_f, g_n = fam_stats[f]
            if g_n <= 0.0:
                continue
            self._group_cos_ema[f] = b * self._group_cos_ema[f] + (1.0 - b) * cos_f
            if self._group_ratio_ema[f] <= 0.0:
                self._group_ratio_ema[f] = ratio_f
            else:
                self._group_ratio_ema[f] = b * self._group_ratio_ema[f] + (1.0 - b) * ratio_f

            if in_warmup:
                continue

            c_bar = self._group_cos_ema[f]
            r_rel = ratio_f / max(self._group_ratio_ema[f], 1e-8)
            mult = self.group_mults[f]
            if c_bar > cfg.group_cos_target and r_rel < cfg.group_ratio_high:
                gain = min(1.0, (c_bar - cfg.group_cos_target) / 0.25)
                mult *= 1.0 + cfg.group_adapt_rate * gain
            elif c_bar < -0.02 or r_rel > cfg.group_ratio_high:
                mult *= 1.0 - 1.5 * cfg.group_adapt_rate
            else:
                mult += 0.02 * (1.0 - mult)
            self.group_mults[f] = max(cfg.group_mult_min, min(cfg.group_mult_max, mult))

    def _update_cruise_and_alpha(
        self,
        progress: Optional[float],
    ) -> Tuple[float, bool, float, float]:
        """Return `(alpha_now, reignited, vel_ratio, cooldown_u)` where `cooldown_u in [0, 1]`."""
        cfg = self.cfg
        reignited = False
        vel_ratio = self._last_vel_ratio
        self._steps_since_reignite += 1

        if self._loss_ema is not None and math.isfinite(self._loss_ema) and self._loss_ema > 1e-6:
            self._loss_history.append((self.step_count, self._loss_ema))
            if len(self._loss_history) > max(4, cfg.velocity_window + 2):
                self._loss_history.pop(0)

        # Compute smoothed log-log loss velocity ratio every `velocity_window` steps (or once window fills)
        if len(self._loss_history) >= cfg.velocity_window and (self.step_count % max(1, cfg.velocity_window // 2) == 0):
            t0, l0 = self._loss_history[0]
            t1, l1 = self._loss_history[-1]
            d_log_t = math.log(max(2.0, float(t1))) - math.log(max(1.0, float(t0)))
            if d_log_t > 1e-6 and l0 > 1e-6 and l1 > 1e-6:
                v_act = -(math.log(l1) - math.log(l0)) / d_log_t
                if v_act > 0.0:
                    self._vel_peak_ema = max(0.88 * self._vel_peak_ema + 0.12 * v_act, cfg.powerlaw_exponent * 0.5)
                vel_ratio = v_act / max(self._vel_peak_ema, 1e-4)
                self._last_vel_ratio = vel_ratio

                # Cruise / Hold / Re-Ignite or One-Way Ratchet update
                in_cruise_zone = (
                    (progress is not None and cfg.warmup_frac <= progress < (1.0 - cfg.cooldown_frac))
                    or (progress is None and self.step_count > cfg.warmup_steps_blind and not self._blind_in_cooldown)
                )
                if in_cruise_zone:
                    if cfg.enable_reversible_cruise:
                        if vel_ratio < cfg.reignite_vel_ratio and self.cruise_alpha < 0.95:
                            # Early shrinkage stalled descent far above convergence -> reversible re-ignite!
                            if (
                                self._steps_since_reignite >= cfg.reignite_cooldown_steps
                                and self.reignite_count < cfg.max_reignites
                            ):
                                self.cruise_alpha = min(
                                    cfg.alpha_max_cruise, max(1.05, self.cruise_alpha * cfg.reignite_boost)
                                )
                                self.reignite_count += 1
                                self._steps_since_reignite = 0
                                reignited = True
                        elif vel_ratio < cfg.stall_vel_ratio:
                            # Soft reversible ease (bounded above `alpha_min_cruise`, never permanent freeze!)
                            self.cruise_alpha = max(cfg.alpha_min_cruise, self.cruise_alpha * 0.94)
                            self._consec_plateau_windows += 1
                        elif vel_ratio > 0.75:
                            # Healthy power-law descent -> gently boost within cruise band
                            self.cruise_alpha = min(cfg.alpha_max_cruise, self.cruise_alpha * 1.03)
                            self._consec_plateau_windows = 0
                        else:
                            self._consec_plateau_windows = 0
                    else:
                        # LOO3: One-way ratchet (never recovers once shrunk!)
                        if vel_ratio < cfg.stall_vel_ratio:
                            self.cruise_alpha = max(cfg.min_lr_scale, self.cruise_alpha * cfg.ratchet_decay)
                            self._consec_plateau_windows += 1
                        else:
                            self._consec_plateau_windows = 0

                    if progress is None and self.step_count > 100 and self._consec_plateau_windows >= 4:
                        self._blind_in_cooldown = True
                        self._blind_cooldown_start_step = self.step_count

        # Combine warmup / cruise / cooldown envelope
        cooldown_u = 0.0
        if progress is not None:
            p = max(0.0, min(1.0, float(progress)))
            if cfg.warmup_frac > 0.0 and p < cfg.warmup_frac:
                u_w = p / cfg.warmup_frac
                alpha = 0.35 + 0.65 * u_w
            elif p < 1.0 - cfg.cooldown_frac:
                alpha = self.cruise_alpha
            else:
                cooldown_u = min(1.0, max(0.0, (p - (1.0 - cfg.cooldown_frac)) / max(1e-8, cfg.cooldown_frac)))
                alpha = cfg.min_lr_scale + (self.cruise_alpha - cfg.min_lr_scale) * (
                    (1.0 - cooldown_u) ** cfg.cooldown_power
                )
        else:
            if self.step_count <= cfg.warmup_steps_blind:
                u_w = self.step_count / float(max(1, cfg.warmup_steps_blind))
                alpha = 0.35 + 0.65 * u_w
            elif not self._blind_in_cooldown:
                alpha = self.cruise_alpha
            else:
                dt_c = max(1, self.step_count - self._blind_cooldown_start_step)
                cooldown_u = min(1.0, dt_c / float(max(32, self._blind_cooldown_start_step // 3)))
                alpha = cfg.min_lr_scale + (self.cruise_alpha - cfg.min_lr_scale) * (
                    (1.0 - cooldown_u) ** cfg.cooldown_power
                )

        self.alpha_now = float(alpha)
        self.alpha_peak = max(self.alpha_peak, self.alpha_now)
        return self.alpha_now, reignited, vel_ratio, cooldown_u

    def _update_phase_momentum_and_wd(
        self,
        global_cos: float,
        progress: Optional[float],
        cooldown_u: float,
    ) -> Tuple[float, float]:
        cfg = self.cfg
        self._rho_g_ema = cfg.autocorr_beta * self._rho_g_ema + (1.0 - cfg.autocorr_beta) * global_cos

        if not cfg.enable_phase_momentum:
            self.mu_now = float(cfg.mu_cruise)
            self.wd_mult_now = 1.0
            return self.mu_now, self.wd_mult_now

        if cooldown_u > 0.0:
            # Final cooldown: damp momentum `mu_cruise -> mu_end` & scale WD proportionally to kill valley ringing
            mu = cfg.mu_cruise - (cfg.mu_cruise - cfg.mu_end) * cooldown_u
            wd_mult = cfg.wd_cooldown_floor + (1.0 - cfg.wd_cooldown_floor) * (1.0 - cooldown_u)
        else:
            # Early fast-rotating curvature uses shorter memory (`mu_early=0.90`), aligned cruise ramps `-> mu_cruise=0.95`.
            # When GPU stat collection is disabled (`enable_group_trust=False and enable_shock_brake=False`),
            # use pure scalar progress/step ramp with 0 GPU->CPU syncs (`<0.15s` total overhead).
            has_gpu_stats = cfg.enable_group_trust or cfg.enable_shock_brake
            if progress is not None:
                prog_u = max(0.0, min(1.0, progress / max(0.18, cfg.warmup_frac * 3.0)))
                if has_gpu_stats:
                    align_u = max(0.0, min(1.0, (self._rho_g_ema + 0.05) / 0.30))
                    blend = 0.5 * align_u + 0.5 * prog_u
                else:
                    blend = prog_u
            else:
                step_u = max(0.0, min(1.0, self.step_count / 64.0))
                if has_gpu_stats:
                    align_u = max(0.0, min(1.0, (self._rho_g_ema + 0.05) / 0.30))
                    blend = 0.5 * align_u + 0.5 * step_u
                else:
                    blend = step_u
            mu = cfg.mu_early + (cfg.mu_cruise - cfg.mu_early) * blend
            wd_mult = 1.0

        self.mu_now = float(mu)
        self.wd_mult_now = float(wd_mult)
        return self.mu_now, self.wd_mult_now

    def _apply_to_optimizers(self) -> None:
        eff_global = self.alpha_now * self.step_trust_now
        for gm in self._group_meta:
            pg = gm["pg"]
            fam = gm["family"]
            f_mult = self.group_mults.get(fam, 1.0)
            pg["lr"] = gm["base_lr"] * eff_global * f_mult

            if gm["base_wd"] > 0.0 and "weight_decay" in pg:
                pg["weight_decay"] = gm["base_wd"] * self.wd_mult_now

            if gm["has_matrix_mu"]:
                if "matrix_momentum" in pg:
                    pg["matrix_momentum"] = self.mu_now
                if "mu" in pg:
                    pg["mu"] = self.mu_now
                if "momentum" in pg and (pg.get("use_muon", False) or pg.get("role") == "matrix"):
                    pg["momentum"] = self.mu_now

    def pre_step(
        self,
        train_loss: float,
        progress: Optional[float] = None,
        grad_norm: Optional[float] = None,
    ) -> GovernorTelemetry:
        """Call right after `backward()` (and optional grad clipping), BEFORE `optimizer.step()`."""
        t0 = time.perf_counter()
        self.step_count += 1

        # Zero-sync fast path: skip per-step GPU norm/cosine reductions and GPU->CPU `.tolist()` sync
        # when both `enable_group_trust` and `enable_shock_brake` are disabled (cuts overhead from ~10.6s -> <0.15s).
        if self.cfg.enable_group_trust or self.cfg.enable_shock_brake:
            fam_stats, glob_cos, computed_gn = self._collect_family_stats()
        else:
            fam_stats = {f: (0.0, 0.0, 0.0) for f in SEMANTIC_FAMILIES}
            glob_cos = 0.0
            computed_gn = 0.0
        eff_gn = float(grad_norm) if grad_norm is not None else computed_gn

        in_warmup = (
            (progress is not None and progress < self.cfg.warmup_frac)
            or (progress is None and self.step_count <= self.cfg.warmup_steps_blind)
        )

        step_trust, shock_trig = self._update_shock_brake(float(train_loss), eff_gn, glob_cos)
        self.step_trust_now = step_trust
        self._update_group_trust(fam_stats, in_warmup=in_warmup)
        alpha_now, reignited, vel_ratio, cooldown_u = self._update_cruise_and_alpha(progress=progress)
        mu_now, wd_mult = self._update_phase_momentum_and_wd(glob_cos, progress=progress, cooldown_u=cooldown_u)
        self._apply_to_optimizers()

        dt = time.perf_counter() - t0
        self.governor_overhead_s += dt
        return GovernorTelemetry(
            step=self.step_count,
            alpha_now=alpha_now,
            step_trust=step_trust,
            shock_triggered=shock_trig,
            reignited=reignited,
            mu_now=mu_now,
            wd_mult=wd_mult,
            global_cos_gm=glob_cos,
            grad_norm=eff_gn,
            vel_ratio=vel_ratio,
            group_mults=dict(self.group_mults),
            step_overhead_s=dt,
        )

    def step(
        self,
        train_loss: float,
        progress: Optional[float] = None,
        grad_norm: Optional[float] = None,
    ) -> GovernorTelemetry:
        """Alias for `pre_step(...)` for convenient unified invocation."""
        return self.pre_step(train_loss=train_loss, progress=progress, grad_norm=grad_norm)

    def summary(self) -> Dict[str, Any]:
        """Return milestone-ready summary dictionary of governor telemetry."""
        return {
            "step_count": self.step_count,
            "shock_brake_count": self.shock_brake_count,
            "reignite_count": self.reignite_count,
            "group_mults": {k: round(float(v), 4) for k, v in self.group_mults.items()},
            "mu_now": round(float(self.mu_now), 4),
            "wd_mult_now": round(float(self.wd_mult_now), 4),
            "alpha_now": round(float(self.alpha_now), 5),
            "alpha_peak": round(float(self.alpha_peak), 5),
            "governor_overhead_s": round(float(self.governor_overhead_s), 4),
        }

    def state_dict(self) -> Dict[str, Any]:
        """Full serializable state for lossless checkpoint resume (pure Python scalars, 0 GPU tensors)."""
        return {
            "step_count": self.step_count,
            "alpha_now": self.alpha_now,
            "alpha_peak": self.alpha_peak,
            "cruise_alpha": self.cruise_alpha,
            "step_trust_now": self.step_trust_now,
            "mu_now": self.mu_now,
            "wd_mult_now": self.wd_mult_now,
            "shock_brake_count": self.shock_brake_count,
            "reignite_count": self.reignite_count,
            "governor_overhead_s": self.governor_overhead_s,
            "group_mults": dict(self.group_mults),
            "group_cos_ema": dict(self._group_cos_ema),
            "group_ratio_ema": dict(self._group_ratio_ema),
            "loss_ema": self._loss_ema,
            "loss_mad_ema": self._loss_mad_ema,
            "gnorm_ema": self._gnorm_ema,
            "gnorm_mad_ema": self._gnorm_mad_ema,
            "rho_g_ema": self._rho_g_ema,
            "loss_history": list(self._loss_history),
            "vel_peak_ema": self._vel_peak_ema,
            "steps_since_reignite": self._steps_since_reignite,
            "consec_plateau_windows": self._consec_plateau_windows,
            "blind_in_cooldown": self._blind_in_cooldown,
            "blind_cooldown_start_step": self._blind_cooldown_start_step,
            "last_vel_ratio": self._last_vel_ratio,
        }

    def load_state_dict(self, state: Dict[str, Any]) -> None:
        """Restore exact governor state and re-apply optimizer hyperparameters."""
        self.step_count = int(state["step_count"])
        self.alpha_now = float(state["alpha_now"])
        self.alpha_peak = float(state["alpha_peak"])
        self.cruise_alpha = float(state["cruise_alpha"])
        self.step_trust_now = float(state["step_trust_now"])
        self.mu_now = float(state["mu_now"])
        self.wd_mult_now = float(state["wd_mult_now"])
        self.shock_brake_count = int(state["shock_brake_count"])
        self.reignite_count = int(state["reignite_count"])
        self.governor_overhead_s = float(state["governor_overhead_s"])
        self.group_mults = {str(k): float(v) for k, v in state["group_mults"].items()}
        self._group_cos_ema = {str(k): float(v) for k, v in state["group_cos_ema"].items()}
        self._group_ratio_ema = {str(k): float(v) for k, v in state["group_ratio_ema"].items()}
        self._loss_ema = None if state["loss_ema"] is None else float(state["loss_ema"])
        self._loss_mad_ema = float(state["loss_mad_ema"])
        self._gnorm_ema = None if state["gnorm_ema"] is None else float(state["gnorm_ema"])
        self._gnorm_mad_ema = float(state["gnorm_mad_ema"])
        self._rho_g_ema = float(state["rho_g_ema"])
        self._loss_history = [(int(t), float(l)) for t, l in state["loss_history"]]
        self._vel_peak_ema = float(state["vel_peak_ema"])
        self._steps_since_reignite = int(state["steps_since_reignite"])
        self._consec_plateau_windows = int(state["consec_plateau_windows"])
        self._blind_in_cooldown = bool(state["blind_in_cooldown"])
        self._blind_cooldown_start_step = int(state["blind_cooldown_start_step"])
        self._last_vel_ratio = float(state["last_vel_ratio"])
        self._apply_to_optimizers()
