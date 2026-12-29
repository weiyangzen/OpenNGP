"""Universal Adaptive Sharpness-Aware Minimization (ASAM / Fast-ASAM) for NGP.

100% architecture-agnostic and scale-invariant (Kwon et al., ICML 2021):
  e_w = rho * (|w|^2 * g) / || |w| * g ||_2   (when adaptive=True)
  e_w = rho * g / || g ||_2                   (when adaptive=False)

Why ASAM belongs in NGP:
- First-order preconditioners (Polar Express / NorMuon / SOAP) drive training loss to ~0
  dramatically faster, exposing the generalization / sharpness bottleneck early.
- ASAM is strictly scale-invariant under BatchNorm / LayerNorm / RMSNorm rescaling, so a
  single default `rho` works across ResNet, ViT, and Transformer/LLM layers without per-layer
  tuning.
- Automatically freezes BatchNorm running statistics during the 2nd perturbed forward pass
  so adversarial weight perturbations never pollute BN running mean/var.
- Supports `every_k` periodic Fast-ASAM and `start_step` warmup skip so users can dial
  compute overhead continuously from 1.25x to 2.0x while keeping 0 extra persistent VRAM.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, List, Optional

import torch
import torch.nn as nn

_BN_TYPES = (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm)


@dataclass
class SAMConfig:
    """Configuration for NGP Adaptive Sharpness-Aware Minimization (Meta-Optimizer Layer)."""

    rho: float = 1.0
    adaptive: bool = True
    adaptive_mode: str = "elementwise"  # "elementwise" (|w|+eta) or "tensor_norm" (||w||_2+eta: exact Riemannian spherical SAM for WeightNorm!)
    eta: float = 0.01  # Kwon et al. ICML 2021 stabilizer: T_w = |w| + eta (prevents zero-perturbation on biases)
    eps: float = 1e-12
    every_k: int = 1
    start_step: int = 0
    freeze_bn_on_perturbed: bool = True
    lock_rng: bool = True  # Common Random Numbers across Pass 1 (w) and Pass 2 (w+e_w) for stochastic modules (SineGen/Dropout)
    exclude_1d: bool = False  # Keep 1D biases unperturbed (prevents 1-element scalar biases from eating the ASAM budget)
    max_rel_pert: Optional[float] = None  # Optional per-tensor ||e_w|| / max(||w||, eta) cap (e.g. 0.05 for WeightNorm vocoders)
    # Zero-hardcode Closed-Loop Adaptive-Rho Homeostasis (uses free loss1 vs loss2 observation!):
    # Keeps Pass-2 perturbation rise (L(w+e) - L(w)) / |L(w)| inside [target_rel_rise*0.5, target_rel_rise*2.0]
    # and rejects toxic Pass-2 gradients (rolling back cleanly to Pass-1 grads) if rise > max_rel_rise!
    adaptive_rho: bool = False
    target_rel_rise: float = 0.06
    max_rel_rise: float = 0.30
    rho_min: float = 1e-4
    rho_max: float = 2.0
    use_grad_centralization: bool = False  # Meta-GC for any wrapped base optimizer (SGDM/AdamW) on hidden Conv/Linear
    grad_clip_norm: Optional[float] = None


class NGPSAMWrapper:
    """Zero-persistent-VRAM ASAM / Fast-ASAM wrapper for any PyTorch or NGP optimizer."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        config: Optional[SAMConfig] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = SAMConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(config, k, v)
        self.model = model
        self.optimizer = optimizer
        self.cfg = config
        self.step_count: int = 0
        self.sam_steps: int = 0
        self.rejected_steps: int = 0
        self.last_rel_rise: float = 0.0
        self._bn_modules: List[nn.Module] = [
            m for m in model.modules() if isinstance(m, _BN_TYPES)
        ]

    def _collect_unique_params(self) -> List[nn.Parameter]:
        seen = set()
        out: List[nn.Parameter] = []
        for group in self.optimizer.param_groups:
            for p in group["params"]:
                if p.requires_grad and id(p) not in seen:
                    seen.add(id(p))
                    out.append(p)
        return out

    def _should_use_sam(self) -> bool:
        if self.cfg.rho <= 0.0:
            return False
        if self.step_count < self.cfg.start_step:
            return False
        k = max(1, int(self.cfg.every_k))
        return ((self.step_count - self.cfg.start_step) % k) == 0

    def step(
        self,
        loss_closure: Callable[[], torch.Tensor],
        lr_scale: float = 1.0,
        step_fn: Optional[Callable[[], Any]] = None,
    ) -> float:
        """Run 1 optimization step (ASAM two-pass when active, else standard single-pass).

        Args:
            loss_closure: Zero-arg callable computing the scalar training loss (with autocast
                if desired). Called once on standard steps, twice on ASAM steps.
            lr_scale: Optional scalar multiplier forwarded to `NGPOptimizer.step(lr_scale=...)`.
            step_fn: Optional custom optimizer commit callable (e.g. `NGPProber.step`) invoked
                after gradients at `w + e_w` are populated and weights are restored to `w`.

        Returns:
            Scalar float value of the initial loss at `w`.
        """
        use_sam = self._should_use_sam()
        self.step_count += 1

        params = self._collect_unique_params()
        dev = params[0].device if params else torch.device("cpu")

        # Save RNG before Pass 1 so Pass 2 sees identical stochastic noise (SineGen / Dropout)
        cpu_rng = None
        cuda_rng = None
        if use_sam and self.cfg.lock_rng:
            cpu_rng = torch.get_rng_state()
            if dev.type == "cuda" and torch.cuda.is_available():
                cuda_rng = torch.cuda.get_rng_state(dev)

        # Pass 1: gradient at current weights w
        self.optimizer.zero_grad(set_to_none=True)
        loss1 = loss_closure()
        loss1_val = float(loss1.detach().float().item())
        loss1.backward()

        if not use_sam:
            if self.cfg.use_grad_centralization:
                self._centralize_grads(params)
            if self.cfg.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
            if step_fn is not None:
                step_fn()
            else:
                self._call_base_step(lr_scale)
            return loss1_val

        self.sam_steps += 1
        rho = float(self.cfg.rho)
        eta = float(self.cfg.eta)
        eps = float(self.cfg.eps)
        adaptive = bool(self.cfg.adaptive)
        adaptive_mode = str(getattr(self.cfg, "adaptive_mode", "elementwise"))
        exclude_1d = bool(self.cfg.exclude_1d)
        max_rel_pert = self.cfg.max_rel_pert

        # Compute adversarial weight perturbation e_w and move to w + e_w
        ew_list: List[Optional[torch.Tensor]] = []
        with torch.no_grad():
            sq_sum = torch.zeros((), device=dev, dtype=torch.float32)
            for p in params:
                g = p.grad
                if g is None or (exclude_1d and p.ndim < 2):
                    continue
                gf = g.detach().float()
                if adaptive:
                    if adaptive_mode == "tensor_norm":
                        tw = p.detach().float().norm().add_(eta)
                        sq_sum.add_((tw * gf.norm()).pow(2))
                    else:
                        tw = p.detach().abs().float().add_(eta)
                        sq_sum.add_((tw * gf).pow(2).sum())
                else:
                    sq_sum.add_(gf.pow(2).sum())
            scale = rho / (sq_sum.sqrt() + eps)

            for p in params:
                g = p.grad
                if g is None or (exclude_1d and p.ndim < 2):
                    ew_list.append(None)
                    continue
                gf = g.detach().float()
                if adaptive:
                    if adaptive_mode == "tensor_norm":
                        tw = p.detach().float().norm().add_(eta)
                        ew_fp32 = (tw.pow(2) * scale) * gf
                    else:
                        tw = p.detach().abs().float().add_(eta)
                        ew_fp32 = tw.pow(2) * gf * scale
                else:
                    ew_fp32 = gf * scale
                if max_rel_pert is not None and max_rel_pert > 0.0:
                    ew_norm = ew_fp32.norm()
                    w_norm = p.detach().float().norm().clamp(min=eta)
                    cap = float(max_rel_pert) * w_norm
                    ew_fp32 = ew_fp32 * torch.clamp(cap / (ew_norm + eps), max=1.0)
                ew = ew_fp32.to(p.dtype)
                p.add_(ew)
                ew_list.append(ew)

        # Pass 2: sharpness-aware gradient at w + e_w (with BN running stats frozen & RNG locked!)
        # If adaptive_rho is enabled, snapshot Pass-1 gradients so a toxic Pass-2 blowup (loss2 > (1+max_rel_rise)*loss1)
        # can be cleanly rejected without wasting or poisoning the step!
        save_pass1_grads = bool(self.cfg.adaptive_rho)
        pass1_grads: Optional[List[Optional[torch.Tensor]]] = (
            [p.grad.detach().clone() if p.grad is not None else None for p in params]
            if save_pass1_grads
            else None
        )

        old_momenta: List[Optional[float]] = []
        if self.cfg.freeze_bn_on_perturbed and self._bn_modules:
            for m in self._bn_modules:
                old_momenta.append(m.momentum)
                m.momentum = 0.0

        rejected = False
        loss2_val = float("nan")
        try:
            if self.cfg.lock_rng and cpu_rng is not None:
                torch.set_rng_state(cpu_rng)
                if cuda_rng is not None:
                    torch.cuda.set_rng_state(cuda_rng, dev)
            self.optimizer.zero_grad(set_to_none=True)
            loss2 = loss_closure()
            loss2_val = float(loss2.detach().float().item())
            denom_l1 = max(abs(loss1_val), 1e-8)
            rel_rise = (loss2_val - loss1_val) / denom_l1 if (loss2_val == loss2_val) else float("inf")
            self.last_rel_rise = rel_rise
            if save_pass1_grads and ((not (loss2_val == loss2_val)) or rel_rise > float(self.cfg.max_rel_rise)):
                rejected = True
                self.rejected_steps += 1
            else:
                loss2.backward()
        finally:
            if self.cfg.freeze_bn_on_perturbed and self._bn_modules:
                for m, om in zip(self._bn_modules, old_momenta):
                    m.momentum = om
            # Always restore exact base weights w before taking the optimizer step
            with torch.no_grad():
                for p, ew in zip(params, ew_list):
                    if ew is not None:
                        p.sub_(ew)
                if rejected and pass1_grads is not None:
                    for p, g1 in zip(params, pass1_grads):
                        p.grad = g1

        # Closed-loop rho homeostasis from observed relative rise (zero extra forward passes!)
        if self.cfg.adaptive_rho:
            tgt = max(float(self.cfg.target_rel_rise), 1e-4)
            hi = 2.0 * tgt
            lo = 0.5 * tgt
            r_min = float(self.cfg.rho_min)
            r_max = float(self.cfg.rho_max)
            rr = self.last_rel_rise
            if rejected or (not (rr == rr)) or rr > hi:
                ratio = tgt / max(rr, hi) if (rr == rr and rr > 0.0) else 0.25
                factor = max(0.35, min(0.80, ratio ** 0.5))
                self.cfg.rho = max(r_min, min(r_max, float(self.cfg.rho) * factor))
            elif 0.0 < rr < lo:
                factor = min(1.25, (tgt / max(rr, 0.05 * tgt)) ** 0.25)
                self.cfg.rho = max(r_min, min(r_max, float(self.cfg.rho) * factor))

        if self.cfg.use_grad_centralization:
            self._centralize_grads(params)
        if self.cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(params, self.cfg.grad_clip_norm)
        if step_fn is not None:
            step_fn()
        else:
            self._call_base_step(lr_scale)
        return loss1_val

    @staticmethod
    @torch.no_grad()
    def _centralize_grads(params: List[nn.Parameter]) -> None:
        """Apply Gradient Centralization to hidden Conv/Linear weights (excluding raw RGB stems)."""
        for p in params:
            g = p.grad
            if g is None or g.ndim < 2:
                continue
            # Skip raw physical RGB/grayscale input Conv stems (in_channels <= 3)
            if g.ndim >= 3 and g.shape[1] <= 3:
                continue
            dims = tuple(range(1, g.ndim))
            g.sub_(g.mean(dim=dims, keepdim=True))

    def _call_base_step(self, lr_scale: float) -> None:
        if lr_scale != 1.0:
            try:
                self.optimizer.step(lr_scale=lr_scale)  # type: ignore[call-arg]
                return
            except TypeError:
                pass
        self.optimizer.step()
