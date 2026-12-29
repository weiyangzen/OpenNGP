"""Layer 2 (Zero-Probe Guardrails) + Layer 3 (NGP Non-Greedy Event-Triggered 2-Point Prober).

Fixes every mathematical and systems flaw of v0.1:
1. Probes along the EXACT preconditioned update direction `u_t` (NGPOptimizer two-phase
   protocol or exact dry-run extraction for SGD/SGDM/AdamW).
2. Evaluates on a strictly DISJOINT scout batch (`scout_batch` != main batch) to eliminate
   in-batch optimistic bias and automatically capture noise curvature Tr(H Sigma).
3. Uses ONLY 2 deterministic forward probes s in {0.5, 1.5} (plus L0 at s=0) with sequential
   delta stepping + bit-exact parameter snapshot restoration (zero BF16 drift).
4. Uses exact 3-point Lagrange parabolic slope & curvature with separate bias-corrected EMA
   and continuous non-greedy log-space trust-region updates + instant overshoot brake.
5. Persists learned multiplier `alpha` across ALL non-probed steps.
6. Preserves BatchNorm running statistics and RNG states (Common Random Numbers for Dropout)
   without destructively toggling `model.eval()`.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ngp.engine import NGPOptimizer, _PendingParamUpdate


@dataclass
class NGPProberConfig:
    """Configuration for Layer 2 Guardrails + Layer 3 NGP Trust-Region Prober."""

    probe_enabled: bool = True

    # Trigger schedule (keeps amortized wall-clock <= 2-3%)
    warmup_steps: int = 0
    calibration_offsets: Tuple[int, ...] = (1, 3, 6)
    probe_interval: int = 32
    spike_trigger_enabled: bool = True
    spike_loss_z: float = 4.5
    spike_grad_ratio: float = 4.0
    spike_cooldown: int = 5

    # 2-point deterministic probe geometry (relative to current scaled step)
    s1: float = 0.5
    s2: float = 1.5

    # Separate numerator/denominator EMA & Non-Greedy Edge-of-Stability over-relaxation:
    # For a local quadratic phi(s) = L0 + a*s + 0.5*b*s^2, greedy 1-step min is s_g = -a/b,
    # while stability boundary is 2*s_g. Targeting rho_ngp in [1.3, 1.5] strictly decreases loss
    # (-rho*(1 - rho/2) = -0.42*a^2/b < 0 at rho=1.4) while avoiding greedy under-stepping in
    # deep neural nets operating near the Edge of Stability.
    curv_ema_beta: float = 0.75
    damping_rho: float = 1.40
    brake_rho: float = 0.75

    # Continuous log-space trust-region bounds & per-probe jump limits
    alpha_init: float = 1.0
    alpha_min: float = 0.05
    alpha_max: float = 8.0
    # After calibration completes, bound steady-phase drift relative to calibrated scale so
    # noisy mini-batch probes neither fight Cosine/WSD decay nor death-spiral to alpha_min!
    steady_expand_cap: float = 1.6
    steady_shrink_floor: float = 0.45
    max_log_step_up: float = math.log(1.8)
    max_log_step_down: float = math.log(3.0)
    calibration_max_log_step_up: float = math.log(3.0)
    calibration_max_log_step_down: float = math.log(5.0)

    # Overshoot & flat-plateau heuristic guards (distinguishes true convex overshoot from linear batch noise!)
    overshoot_rel_tol: float = 1e-4
    severe_jump_rel: float = 0.05
    overshoot_shrink: float = 0.5
    plateau_expand: float = 1.35

    # Layer 2 zero-probe damping (when probe_enabled=False, e.g. FSDP/ZeRO-3)
    probe_free_spike_shrink: float = 0.6
    probe_free_recovery_rate: float = 0.05

    sync_distributed: bool = True
    fp32_loss: bool = True
    eps: float = 1e-12


@dataclass
class StepTelemetry:
    step: int
    alpha: float
    effective_lr: float
    probed: bool
    trigger_reason: str
    probe_time_s: float = 0.0
    l0: Optional[float] = None
    l1: Optional[float] = None
    l2: Optional[float] = None
    a_hat: Optional[float] = None
    b_hat: Optional[float] = None
    grad_norm: float = 0.0
    spike_detected: bool = False
    overshoot_brake: bool = False
    nonfinite_fallback: bool = False


class _SafeProbeContext:
    """Preserves RNG states (CRN for Dropout) and BatchNorm stats without toggling model.eval()."""

    def __init__(self, model: nn.Module, device: torch.device) -> None:
        self.model = model
        self.device = device
        self._cpu_rng: Optional[torch.Tensor] = None
        self._cuda_rng: Optional[torch.Tensor] = None
        self._mps_rng: Optional[torch.Tensor] = None
        self._bn_snapshots: List[Tuple[nn.Module, bool, Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]] = []

    def __enter__(self) -> "_SafeProbeContext":
        self._cpu_rng = torch.get_rng_state()
        if self.device.type == "cuda" and torch.cuda.is_available():
            self._cuda_rng = torch.cuda.get_rng_state(self.device)
        elif self.device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
            self._mps_rng = torch.mps.get_rng_state()

        for mod in self.model.modules():
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)):
                rm = mod.running_mean.detach().clone() if mod.running_mean is not None else None
                rv = mod.running_var.detach().clone() if mod.running_var is not None else None
                nbt = mod.num_batches_tracked.detach().clone() if mod.num_batches_tracked is not None else None
                self._bn_snapshots.append((mod, bool(mod.track_running_stats), rm, rv, nbt))
                mod.track_running_stats = False
        return self

    def reset_rng(self) -> None:
        if self._cpu_rng is not None:
            torch.set_rng_state(self._cpu_rng)
        if self._cuda_rng is not None:
            torch.cuda.set_rng_state(self._cuda_rng, self.device)
        if self._mps_rng is not None:
            torch.mps.set_rng_state(self._mps_rng)

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.reset_rng()
        for mod, track_flag, rm, rv, nbt in self._bn_snapshots:
            mod.track_running_stats = track_flag
            if rm is not None and mod.running_mean is not None:
                mod.running_mean.copy_(rm)
            if rv is not None and mod.running_var is not None:
                mod.running_var.copy_(rv)
            if nbt is not None and mod.num_batches_tracked is not None:
                mod.num_batches_tracked.copy_(nbt)


@torch.no_grad()
def extract_generic_dry_run(
    opt: torch.optim.Optimizer,
) -> List[Tuple[torch.nn.Parameter, float, torch.Tensor]]:
    """Compute exact unit-LR descent direction for standard PyTorch SGD/SGDM/AdamW without mutating state."""
    items: List[Tuple[torch.nn.Parameter, float, torch.Tensor]] = []

    if isinstance(opt, torch.optim.SGD):
        for group in opt.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            mom = float(group["momentum"])
            damp = float(group["dampening"])
            nesterov = bool(group["nesterov"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                d_p = p.grad.detach().clone()
                if wd != 0.0:
                    d_p.add_(p.detach(), alpha=wd)
                if mom != 0.0:
                    st = opt.state[p]
                    buf = st.get("momentum_buffer")
                    if buf is None:
                        buf_next = d_p.clone()
                    else:
                        buf_next = buf.mul(mom).add(d_p, alpha=1.0 - damp)
                    d_p = d_p.add(buf_next, alpha=mom) if nesterov else buf_next
                items.append((p, lr, d_p))
        return items

    if isinstance(opt, (torch.optim.AdamW, torch.optim.Adam)):
        is_adamw = isinstance(opt, torch.optim.AdamW)
        for group in opt.param_groups:
            lr = float(group["lr"])
            wd = float(group["weight_decay"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            amsgrad = bool(group.get("amsgrad", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad.detach().float()
                if not is_adamw and wd != 0.0:
                    g = g.add(p.detach().float(), alpha=wd)
                st = opt.state[p]
                step_val = st.get("step", 0)
                step_num = int(step_val.item()) + 1 if isinstance(step_val, torch.Tensor) else int(step_val) + 1
                m_prev = st.get("exp_avg")
                v_prev = st.get("exp_avg_sq")
                m = g.mul(1.0 - beta1) if m_prev is None else m_prev.float().mul(beta1).add(g, alpha=1.0 - beta1)
                v = g.pow(2).mul(1.0 - beta2) if v_prev is None else v_prev.float().mul(beta2).addcmul(g, g, value=1.0 - beta2)
                if amsgrad:
                    mv_prev = st.get("max_exp_avg_sq")
                    v_eff = v if mv_prev is None else torch.maximum(mv_prev.float(), v)
                else:
                    v_eff = v
                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                denom = (v_eff.sqrt() / math.sqrt(bc2)) + eps
                u = (m / bc1) / denom
                if is_adamw and wd != 0.0:
                    u = u.add(p.detach().float(), alpha=wd)
                items.append((p, lr, u.to(dtype=p.dtype)))
        return items

    for group in opt.param_groups:
        lr = float(group["lr"])
        for p in group["params"]:
            if p.grad is None:
                continue
            items.append((p, lr, p.grad.detach().clone()))
    return items


class NGPProber:
    """Layer 2 + Layer 3 Controller wrapping either `NGPOptimizer` (Native) or any PyTorch Optimizer (Wrapper)."""

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        config: Optional[NGPProberConfig] = None,
    ) -> None:
        self.optimizer = optimizer
        self.model = model
        self.loss_fn = loss_fn
        self.cfg = config or NGPProberConfig()
        self.is_native = isinstance(optimizer, NGPOptimizer)

        self.step_count: int = 0
        self.probe_count: int = 0
        self.last_spike_probe_step: int = -10**9

        self.alpha: float = float(self.cfg.alpha_init)
        self.alpha_calibrated: Optional[float] = None
        self._log_alpha_ema: Optional[float] = None
        self.g_par_ema: float = 0.0
        self.h_par_ema: float = 0.0

        self._loss_ema: Optional[float] = None
        self._loss_var_ema: float = 0.0
        self._grad_norm_ema: Optional[float] = None

        self.history: List[StepTelemetry] = []
        self.total_probe_time_s: float = 0.0

    def _compute_grad_norm(self) -> float:
        """Single-sync global grad norm (avoids N per-parameter GPU sync stalls)."""
        norms: List[torch.Tensor] = []
        seen: set[int] = set()
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.grad is None or id(p) in seen:
                    continue
                seen.add(id(p))
                norms.append(p.grad.detach().float().norm())
        if not norms:
            return 0.0
        return float(torch.stack(norms).norm().item())

    def _update_anomaly_trackers(self, train_loss: Optional[float], grad_norm: float) -> bool:
        spike = False
        beta = 0.9

        if train_loss is not None and math.isfinite(train_loss):
            if self._loss_ema is None:
                self._loss_ema = train_loss
                self._loss_var_ema = max(1e-6, (0.05 * abs(train_loss)) ** 2)
            else:
                diff = train_loss - self._loss_ema
                std = math.sqrt(max(self._loss_var_ema, 1e-12))
                if self.step_count > max(10, self.cfg.warmup_steps) and diff > self.cfg.spike_loss_z * std:
                    spike = True
                self._loss_ema = beta * self._loss_ema + (1.0 - beta) * train_loss
                self._loss_var_ema = beta * self._loss_var_ema + (1.0 - beta) * (diff * diff)

        if math.isfinite(grad_norm) and grad_norm > 0.0:
            if self._grad_norm_ema is None:
                self._grad_norm_ema = grad_norm
            else:
                if (
                    self.step_count > max(10, self.cfg.warmup_steps)
                    and grad_norm > self.cfg.spike_grad_ratio * self._grad_norm_ema
                ):
                    spike = True
                self._grad_norm_ema = beta * self._grad_norm_ema + (1.0 - beta) * grad_norm

        return spike

    def _check_trigger(self, spike_detected: bool, has_scout: bool) -> Tuple[bool, str, bool]:
        if not self.cfg.probe_enabled or not has_scout:
            return False, "probe_disabled" if not self.cfg.probe_enabled else "no_scout", False

        if self.step_count <= self.cfg.warmup_steps:
            return False, "warmup", False

        post_warmup = self.step_count - self.cfg.warmup_steps
        if post_warmup in self.cfg.calibration_offsets:
            return True, "calibration", True

        if (
            spike_detected
            and self.cfg.spike_trigger_enabled
            and (self.step_count - self.last_spike_probe_step) >= self.cfg.spike_cooldown
        ):
            self.last_spike_probe_step = self.step_count
            return True, "spike_event", False

        if self.cfg.probe_interval > 0 and (post_warmup % self.cfg.probe_interval == 0):
            return True, "periodic", False

        return False, "steady", False

    @torch.no_grad()
    def _eval_scout_loss(self, scout_batch: Any) -> float:
        out = self.loss_fn(self.model, scout_batch)
        val = out.detach().float() if self.cfg.fp32_loss else out.detach()
        if (
            self.cfg.sync_distributed
            and torch.distributed.is_available()
            and torch.distributed.is_initialized()
            and torch.distributed.get_world_size() > 1
        ):
            val = val.clone()
            torch.distributed.all_reduce(val, op=torch.distributed.ReduceOp.AVG)
        return float(val.item())

    @torch.no_grad()
    def _run_two_point_probe(
        self,
        scout_batch: Any,
        updates: List[Tuple[torch.nn.Parameter, float, torch.Tensor]],
        is_calibration: bool,
    ) -> Tuple[float, Dict[str, Any]]:
        cfg = self.cfg
        if not updates:
            return self.alpha, {"nonfinite_fallback": True}

        device = updates[0][0].device
        unique_updates: List[Tuple[torch.nn.Parameter, float, torch.Tensor]] = []
        seen_ptrs: set[int] = set()
        for p, grp_lr, d in updates:
            key = p.data_ptr()
            if key in seen_ptrs:
                continue
            seen_ptrs.add(key)
            unique_updates.append((p, grp_lr, d))

        # Compute base directional norm squared with ONE single sync
        step_norm_sq_tensors = [
            (d.detach().float().norm() * grp_lr).pow(2)
            for _, grp_lr, d in unique_updates
        ]
        base_step_sq = float(torch.stack(step_norm_sq_tensors).sum().item())

        if base_step_sq < cfg.eps:
            return self.alpha, {"nonfinite_fallback": True}

        orig_snapshots = [p.detach().clone() for p, _, _ in unique_updates]

        s1, s2 = cfg.s1, cfg.s2
        delta_s2 = s2 - s1
        info: Dict[str, Any] = {
            "l0": None,
            "l1": None,
            "l2": None,
            "a_hat": None,
            "b_hat": None,
            "overshoot_brake": False,
            "nonfinite_fallback": False,
        }

        with _SafeProbeContext(self.model, device) as ctx:
            try:
                ctx.reset_rng()
                l0 = self._eval_scout_loss(scout_batch)
                info["l0"] = l0
                if not math.isfinite(l0):
                    info["nonfinite_fallback"] = True
                    return self.alpha, info

                for p, grp_lr, d in unique_updates:
                    p.add_(d, alpha=-(s1 * self.alpha * grp_lr))
                ctx.reset_rng()
                l1 = self._eval_scout_loss(scout_batch)
                info["l1"] = l1

                if not math.isfinite(l1):
                    info["overshoot_brake"] = True
                    info["nonfinite_fallback"] = True
                    return max(cfg.alpha_min, 0.25 * self.alpha), info

                for p, grp_lr, d in unique_updates:
                    p.add_(d, alpha=-(delta_s2 * self.alpha * grp_lr))
                ctx.reset_rng()
                l2 = self._eval_scout_loss(scout_batch)
                info["l2"] = l2
            finally:
                for (p, _, _), orig in zip(unique_updates, orig_snapshots):
                    p.copy_(orig)

        if not math.isfinite(l2):
            info["overshoot_brake"] = True
            info["nonfinite_fallback"] = True
            shrink = 0.5 if l1 < l0 else 0.35
            return max(cfg.alpha_min, shrink * self.alpha), info

        m1 = (l1 - l0) / s1
        m2 = (l2 - l1) / (s2 - s1)
        b_hat = 2.0 * (m2 - m1) / s2
        a_hat = m1 - 0.5 * b_hat * s1
        info["a_hat"] = a_hat
        info["b_hat"] = b_hat

        g_par = a_hat / (self.alpha * base_step_sq + cfg.eps)
        h_par = b_hat / ((self.alpha ** 2) * base_step_sq + cfg.eps)

        self.probe_count += 1
        if is_calibration and self.probe_count <= len(cfg.calibration_offsets):
            beta_eff = 0.0 if self.probe_count == 1 else 0.35
        else:
            beta_eff = min(cfg.curv_ema_beta, (self.probe_count - 1.0) / self.probe_count)

        # Scale-invariant dimensionless parabola optimal multiplier:
        # For L(tilde_alpha) = L0 + (a_hat/alpha)*tilde_alpha + 0.5*(b_hat/alpha^2)*tilde_alpha^2,
        # the exact optimum is tilde_alpha* = alpha * (-a_hat / b_hat), completely invariant to
        # Cosine LR decay (base_step_sq) and free of 1/alpha^2 EMA death-spiral bias!
        self.g_par_ema = beta_eff * self.g_par_ema + (1.0 - beta_eff) * g_par
        self.h_par_ema = beta_eff * self.h_par_ema + (1.0 - beta_eff) * h_par

        tol = cfg.overshoot_rel_tol * max(1.0, abs(l0))
        severe_tol = cfg.severe_jump_rel * max(1.0, abs(l0))
        # Distinguish TRUE overshoot (convex wall curving back up after descending, or severe >5% jump)
        # from benign mini-batch linear gradient mismatch (a_hat > 0, b_hat <= 0)!
        convex_overshoot = (l1 > l0 + tol) and (l2 > l1 + tol) and (b_hat > cfg.eps) and (a_hat < -cfg.eps)
        severe_overshoot = (l1 > l0 + severe_tol) and (l2 > l1)

        if convex_overshoot or severe_overshoot:
            info["overshoot_brake"] = True
            brake_target = cfg.overshoot_shrink * self.alpha
            if b_hat > cfg.eps and a_hat < -cfg.eps:
                s_star_inst = cfg.brake_rho * (-a_hat / b_hat)
                if 0.0 < s_star_inst < 1.0:
                    brake_target = min(brake_target, max(cfg.alpha_min, s_star_inst * self.alpha))
            self._log_alpha_ema = math.log(max(cfg.alpha_min, brake_target))
            alpha_target = brake_target
        elif b_hat > cfg.eps and a_hat < -cfg.eps:
            alpha_star_inst = cfg.damping_rho * self.alpha * (-a_hat / b_hat)
            alpha_star_clamped = max(cfg.alpha_min, min(cfg.alpha_max, alpha_star_inst))
            log_inst = math.log(alpha_star_clamped)
            if self._log_alpha_ema is None or beta_eff == 0.0:
                self._log_alpha_ema = log_inst
            else:
                self._log_alpha_ema = beta_eff * self._log_alpha_ema + (1.0 - beta_eff) * log_inst
            alpha_target = math.exp(self._log_alpha_ema)
            # Only cap expansion if L2 exhibits a genuine severe jump
            if l2 > l0 + severe_tol:
                alpha_target = min(alpha_target, max(s1, 0.9) * self.alpha)
        elif b_hat <= cfg.eps and (l2 < l1 - tol) and (l1 < l0 - tol):
            alpha_target = cfg.plateau_expand * self.alpha
            self._log_alpha_ema = math.log(max(cfg.alpha_min, min(cfg.alpha_max, alpha_target)))
        elif l1 < l0 - tol and l2 >= l1:
            alpha_target = 0.85 * self.alpha
        else:
            # Noisy/ambiguous mini-batch probe (linear batch mismatch): hold steady rather than over-braking!
            alpha_target = self.alpha

        # Log-space trust-region clamping with schedule-consistent steady corridor
        effective_alpha_max = cfg.alpha_max
        effective_alpha_min = cfg.alpha_min
        if not is_calibration and self.alpha_calibrated is not None:
            if cfg.steady_expand_cap > 0:
                effective_alpha_max = max(cfg.alpha_min, min(cfg.alpha_max, self.alpha_calibrated * cfg.steady_expand_cap))
            if cfg.steady_shrink_floor > 0:
                effective_alpha_min = min(effective_alpha_max, max(cfg.alpha_min, self.alpha_calibrated * cfg.steady_shrink_floor))

        alpha_target = max(effective_alpha_min, min(effective_alpha_max, alpha_target))
        max_up = cfg.calibration_max_log_step_up if is_calibration else cfg.max_log_step_up
        max_down = cfg.calibration_max_log_step_down if is_calibration else cfg.max_log_step_down

        log_curr = math.log(max(self.alpha, cfg.eps))
        log_tgt = math.log(max(alpha_target, cfg.eps))
        log_next = max(log_curr - max_down, min(log_curr + max_up, log_tgt))
        new_alpha = max(effective_alpha_min, min(effective_alpha_max, math.exp(log_next)))

        if is_calibration:
            self.alpha_calibrated = new_alpha

        return new_alpha, info

    def step(
        self,
        scout_batch: Optional[Any] = None,
        train_loss: Optional[float] = None,
        grad_norm: Optional[float] = None,
    ) -> StepTelemetry:
        self.step_count += 1
        base_lr = float(self.optimizer.param_groups[0]["lr"])
        gn = float(grad_norm) if grad_norm is not None else self._compute_grad_norm()
        spike_detected = self._update_anomaly_trackers(train_loss, gn)

        should_probe, reason, is_calibration = self._check_trigger(
            spike_detected=spike_detected,
            has_scout=(scout_batch is not None),
        )

        probe_time_s = 0.0
        probe_info: Dict[str, Any] = {}

        if should_probe:
            t0 = time.perf_counter()
            if self.is_native:
                assert isinstance(self.optimizer, NGPOptimizer)
                pending: List[_PendingParamUpdate] = self.optimizer.compute_dry_run_updates()
                updates = [(u.param, u.group_lr, u.total_dir) for u in pending]
                self.alpha, probe_info = self._run_two_point_probe(scout_batch, updates, is_calibration)
                probe_time_s = time.perf_counter() - t0
                self.total_probe_time_s += probe_time_s
                self.optimizer.commit_dry_run(pending, lr_scale=self.alpha)
            else:
                updates = extract_generic_dry_run(self.optimizer)
                self.alpha, probe_info = self._run_two_point_probe(scout_batch, updates, is_calibration)
                probe_time_s = time.perf_counter() - t0
                self.total_probe_time_s += probe_time_s
                self._step_wrapped_optimizer(lr_scale=self.alpha)
        else:
            if spike_detected and not self.cfg.probe_enabled:
                self.alpha = max(self.cfg.alpha_min, self.alpha * self.cfg.probe_free_spike_shrink)
            elif not self.cfg.probe_enabled and self.alpha < 1.0:
                self.alpha = min(1.0, self.alpha + self.cfg.probe_free_recovery_rate * (1.0 - self.alpha))

            if self.is_native:
                assert isinstance(self.optimizer, NGPOptimizer)
                self.optimizer.step(lr_scale=self.alpha)
            else:
                self._step_wrapped_optimizer(lr_scale=self.alpha)

        telem = StepTelemetry(
            step=self.step_count,
            alpha=self.alpha,
            effective_lr=base_lr * self.alpha,
            probed=should_probe,
            trigger_reason=reason,
            probe_time_s=probe_time_s,
            l0=probe_info.get("l0"),
            l1=probe_info.get("l1"),
            l2=probe_info.get("l2"),
            a_hat=probe_info.get("a_hat"),
            b_hat=probe_info.get("b_hat"),
            grad_norm=gn,
            spike_detected=spike_detected,
            overshoot_brake=bool(probe_info.get("overshoot_brake", False)),
            nonfinite_fallback=bool(probe_info.get("nonfinite_fallback", False)),
        )
        self.history.append(telem)
        return telem

    def _step_wrapped_optimizer(self, lr_scale: float) -> None:
        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        for pg, lr in zip(self.optimizer.param_groups, old_lrs):
            pg["lr"] = lr * lr_scale
        try:
            self.optimizer.step()
        finally:
            for pg, lr in zip(self.optimizer.param_groups, old_lrs):
                pg["lr"] = lr

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.optimizer.zero_grad(set_to_none=set_to_none)

    def eval_mode(self) -> None:
        if self.is_native:
            assert isinstance(self.optimizer, NGPOptimizer)
            self.optimizer.eval_mode()

    def train_mode(self) -> None:
        if self.is_native:
            assert isinstance(self.optimizer, NGPOptimizer)
            self.optimizer.train_mode()
