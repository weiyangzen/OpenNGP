"""Layer 1 Core Engine: NGPOptimizer (Memory-Rich Step-Accelerating Universal Optimizer).

Philosophy: Trade extra optimizer-state VRAM (where compute overhead is ~0%) to maximize
overall step reduction and wall-clock speedup across LLM/Transformer, Vision/CNN, and
Scientific Computing workloads equally.

Key proven classic + 2024-2026 building blocks (all cleanly ablatable):
1. Multi-Frequency Temporal Engine (VRAM -> Steps):
   - High-frequency (1-step): MARS stochastic variance-reduction correction (Yuan et al., 2024/2025),
     elevating non-convex complexity from O(T^-1/4) to O(T^-1/3) with ~0% extra FLOPs.
   - Mid-frequency: Nesterov / standard momentum.
   - Low-frequency (long-horizon): AdEMAMix dual-timescale slow EMA (Apple ML, 2024/2025),
     preserving distant valley direction across long horizons with ~0% extra FLOPs.
2. Geometry-Aware Spatial Preconditioning:
   - 2D+ Hidden Matrices (`matrix_backend`):
     * `"normuon"` (default fast universal): Polar Express 5-step + NorMuon row-wise
       adaptive normalization (norm-preserving) + Moonlight RMS scaling (0.2*sqrt(max(A,B))).
     * `"soap"` (max step-reduction second-order): Dimension-capped Kronecker Eigenbasis SOAP
       with sign-preserving QR subspace iteration (auto-falls back to NorMuon above max_soap_dim).
   - 1D / Embedding / Head / Norm / Vectors: C-AdamW (Cautious Update Masking, optional ADOPT).
3. Unified Regularization & Anytime Averaging:
   - Cautious Weight Decay (CWD, ICLR 2026) across both branches (preserves matrix orthogonality!).
   - Optional Schedule-Free primal-dual averaging (`schedule_free=True`) for anytime training.
4. Two-Phase Dry-Run / Commit Protocol:
   - Lets Layer 3 `NGPProber` probe along the EXACT preconditioned update vector with zero
     redundant computation and zero premature state mutation.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple

import torch

from ngp.polar import (
    OrthoMethod,
    moonlight_rms_scale,
    orthogonalize_3d,
    orthogonalize_batch,
    orthogonalize_matrix,
)
from ngp.soap import soap_matrix_step

MatrixBackend = Literal["normuon", "soap"]
DiagonalBackend = Literal["cadamw", "sgdm"]


@dataclass
class NGPConfig:
    """Configuration for Layer 1 NGPOptimizer with curated presets."""

    lr: float = 1e-3
    betas: Tuple[float, float] = (0.9, 0.95)
    matrix_momentum: float = 0.95
    matrix_norm_beta2: float = 0.95
    weight_decay: float = 0.01
    eps: float = 1e-8

    # High-VRAM, ~0%-FLOP temporal acceleration:
    # Cautious-AdEMAMix is ON by default (verified net win on WikiGPT & Vision ablations);
    # 1-backprop approx MARS is OFF by default (ablation showed slight negative ROI under
    # standard mini-batch noise; keep available via use_mars=True for huge-batch low-noise runs).
    use_mars: bool = False
    mars_gamma: float = 0.025
    mars_clip_ratio: float = 2.0

    use_ademamix: bool = True
    ademamix_beta3: float = 0.999
    ademamix_alpha: float = 2.0
    ademamix_warmup: int = 100
    ademamix_cautious: bool = True
    embedding_use_ademamix: bool = False
    diagonal_use_ademamix: bool = True

    # Branch LR multipliers (applied cleanly inside NGPOptimizer on top of scheduler-managed group["lr"])
    matrix_lr_mult: float = 1.0
    embedding_lr_mult: float = 1.0

    # First-moment / slow-EMA optimizer state precision ("bfloat16" halves state VRAM on 0.8B+ LLMs
    # while keeping second-moment exp_avg_sq / row_sq_avg in float32 to prevent g^2 underflow)
    state_dtype: Literal["float32", "bfloat16"] = "float32"

    # Spatial geometry preconditioning for 2D+ hidden matrices
    matrix_backend: MatrixBackend = "normuon"
    ortho_method: OrthoMethod = "polar_express"
    ortho_steps: int = 5
    ortho_dtype: Literal["auto", "bfloat16", "float32"] = "auto"
    use_batched_ortho: bool = True  # Shape-grouped 3D bmm Polar Express (3x-8x fewer CUDA launches!)
    use_normuon: bool = True
    use_nesterov: bool = True
    target_rms: float = 0.2
    aspect_mode: Literal["moonlight", "row_norm"] = "moonlight"

    # SOAP Kronecker parameters (active when matrix_backend="soap")
    soap_beta: float = 0.95
    soap_precond_freq: int = 10
    soap_max_dim: int = 1024

    # Diagonal branch options (1D / Input Stem / Output Head / Norm / Vectors)
    diagonal_backend: DiagonalBackend = "cadamw"
    diagonal_lr_mult: float = 1.0  # Useful for vision_speedrun (e.g. 25x so Stem/BN/FC SGDM runs at 0.1 when matrix lr=0.004)
    diagonal_weight_decay: Optional[float] = None  # If None & sgdm, auto-matches matrix per-step decay via wd*(1-mu)/mult
    use_cautious_update: bool = True
    cautious_max_boost: float = 4.0
    use_adopt: bool = False

    # Unified regularization & generalizable gradient geometry
    use_cautious_wd: bool = True
    use_grad_centralization: bool = False  # Yong et al. ECCV 2020: zero-mean input-axis gradient projection for hidden matrices (0% VRAM)

    # Anytime Schedule-Free dual iterate averaging (extra +2x VRAM, ~0% FLOPs)
    schedule_free: bool = False

    # Zero-Config Anti-Footgun AutoPilot (`CANON-C7`):
    # Self-calibrates cross-branch LR scales (immune to AdamW 3e-4 vs Muon 0.025 scale mismatch),
    # uses horizon-free step-adaptive beta3(t), and swaps cooled Shadow-EMA weights on model.eval().
    autopilot: bool = False
    aggressiveness: float = 0.55
    auto_eval_shadow: bool = True
    shadow_beta: float = 0.85
    horizon_free_beta3: bool = False

    # Vectorized torch._foreach fast-path for CUDA throughput on multi-tensor architectures (e.g. CNNs / Vocoders)
    use_foreach: bool = True
    # Bucket _step_foreach tensors by per-parameter state["step"] so alternating/partial-layer training
    # with heterogeneous step counts stays 100% on the vectorized _foreach CUDA fast-path (Patch 4).
    foreach_bucket_by_step: bool = True

    @classmethod
    def preset(
        cls,
        name: Literal[
            "standard",
            "autopilot",
            "llm_pretrain",
            "max_step_soap",
            "anytime_sf",
            "lean_fsdp",
            "vision_speedrun",
            "vocoder_gan",
            "f0_pitch",
        ],
        **overrides: Any,
    ) -> "NGPConfig":
        if name == "standard":
            # Ablation-verified NGP Default: 3-Route + Cautious-AdEMAMix + PolarExpress + NorMuon + C-AdamW + CWD
            cfg = cls(
                use_mars=False,
                use_ademamix=True,
                matrix_backend="normuon",
                use_normuon=True,
                use_cautious_update=True,
                use_cautious_wd=True,
                schedule_free=False,
            )
        elif name == "autopilot":
            g = max(0.0, min(1.0, float(overrides.get("aggressiveness", 0.55))))
            cfg = cls(
                betas=(0.9, 0.98),
                matrix_momentum=0.95,
                matrix_norm_beta2=0.95,
                use_mars=False,
                use_ademamix=True,
                ademamix_alpha=round(1.5 + 2.0 * g, 3),
                ademamix_warmup=64,
                ademamix_cautious=True,
                embedding_use_ademamix=False,
                diagonal_use_ademamix=False,
                matrix_backend="normuon",
                ortho_steps=5,
                use_batched_ortho=True,
                use_nesterov=True,
                use_normuon=True,
                target_rms=0.2,
                use_cautious_update=False,
                use_cautious_wd=False,
                schedule_free=False,
                autopilot=True,
                aggressiveness=g,
                auto_eval_shadow=True,
                shadow_beta=round(0.89 - 0.07 * g, 4),
                horizon_free_beta3=True,
                use_foreach=True,
            )
        elif name == "llm_pretrain":
            # 0.1B-1B+ Large-Batch LLM Pretraining Preset (docs/NGP_FOR_LLM.md Laws L1-L6):
            # 1) 5-step Batched Polar Express + NorMuon + Moonlight 0.2*sqrt(max(A,B)) RMS scaling
            #    (pairs with router's auto 3-way QKV & 2-way Gate-Up sub-block splitting)
            # 2) Dual-timescale AdEMAMix across BOTH hidden matrices and 50K+ vocabulary embeddings
            # 3) Calibrated large-batch diagonal/embedding betas=(0.9, 0.99) & exact Moonlight decoupled L2 WD
            # 4) Vectorized _foreach CUDA execution (<1% optimizer step wall-clock overhead)
            cfg = cls(
                betas=(0.9, 0.99),
                matrix_momentum=0.95,
                matrix_norm_beta2=0.95,
                use_mars=False,
                use_ademamix=True,
                ademamix_beta3=0.999,
                ademamix_alpha=4.0,
                ademamix_warmup=2000,
                ademamix_cautious=True,
                embedding_use_ademamix=True,
                matrix_backend="normuon",
                ortho_steps=5,
                use_batched_ortho=True,
                use_nesterov=True,
                use_normuon=True,
                target_rms=0.2,
                use_cautious_update=False,
                use_cautious_wd=False,
                schedule_free=False,
                use_foreach=True,
            )
        elif name == "max_step_soap":
            # Maximum step-count reduction via second-order Kronecker SOAP + Cautious-AdEMAMix + CWD
            cfg = cls(
                use_mars=False,
                use_ademamix=True,
                matrix_backend="soap",
                soap_precond_freq=10,
                soap_max_dim=1024,
                use_cautious_update=True,
                use_cautious_wd=True,
                schedule_free=False,
            )
        elif name == "anytime_sf":
            # Schedule-free anytime training (no cosine decay horizon needed)
            cfg = cls(
                use_mars=False,
                use_ademamix=False,
                matrix_backend="normuon",
                use_normuon=True,
                use_cautious_update=True,
                use_cautious_wd=True,
                schedule_free=True,
            )
        elif name == "lean_fsdp":
            # Low-VRAM fallback for ultra-large FSDP/ZeRO-3 runs (< AdamW state memory)
            cfg = cls(
                use_mars=False,
                use_ademamix=False,
                matrix_backend="normuon",
                use_normuon=True,
                use_cautious_update=True,
                use_cautious_wd=True,
                schedule_free=False,
            )
        elif name == "vision_speedrun":
            # Vision CNN Speedrun preset (100% generalizable optimizer geometry):
            # 1) Shape-grouped 4-step Batched Polar Express + NorMuon on hidden Conv/Linear filters (beta=0.95 Nesterov)
            # 2) Gradient Centralization (0% VRAM, <0.2% compute) for smoother Lipschitz loss landscape
            # 3) Full decoupled L2 WD (use_cautious_wd=False) for BN-Conv rotational equilibrium & calibrated loss
            # 4) Clean SGDM-Nesterov on auto-routed Input Stem (`conv1`), BN, & Output Head (`fc`) at 25x matrix LR
            cfg = cls(
                use_mars=False,
                use_ademamix=False,
                matrix_backend="normuon",
                ortho_steps=4,
                use_batched_ortho=True,
                matrix_momentum=0.95,
                use_nesterov=True,
                use_normuon=True,
                use_grad_centralization=True,
                use_cautious_wd=False,
                diagonal_backend="sgdm",
                diagonal_lr_mult=25.0,
                use_cautious_update=False,
                schedule_free=False,
            )
        elif name == "vocoder_gan":
            # Audio Vocoder / Normalization-Free WeightNorm GAN preset:
            # 1) ConvTranspose-axis-aware 4-step Batched Polar Express + NorMuon
            # 2) NO Gradient Centralization (use_grad_centralization=False): normalization-free waveform
            #    synthesizers (NSF-HiFiGAN / HiFi-GAN / BigVGAN) encode DC/low-pass envelope gain in filter
            #    sums sum(W); GC zeros DC gradients (>1000x suppression), collapsing DC/std and loudness.
            # 3) NO AdEMAMix (non-stationary moving D invalidates 1000-step slow momentum)
            # 4) Full decoupled L2 WD (use_cautious_wd=False) for 0-homogeneous weight_v rotational equilibrium
            # 5) GAN-matched diagonal AdamW betas=(0.8, 0.99), NO cautious update masking on oscillating GAN grads
            cfg = cls(
                betas=(0.8, 0.99),
                matrix_momentum=0.95,
                use_mars=False,
                use_ademamix=False,
                matrix_backend="normuon",
                ortho_steps=4,
                use_batched_ortho=True,
                use_nesterov=True,
                use_normuon=True,
                use_grad_centralization=False,
                use_cautious_wd=False,
                diagonal_backend="cadamw",
                diagonal_lr_mult=1.0,
                use_cautious_update=False,
                schedule_free=False,
                use_foreach=True,
            )
        elif name == "f0_pitch":
            # Audio Pitch & Harmonic Analysis preset (2D Constant-Q / Conformer / Transformer / BiGRU):
            # 1) 4-step Shape-Grouped Batched Polar Express + NorMuon on hidden mixing layers (Conv2d/Linear)
            #    while router keeps Depthwise temporal filters (groups==C), physical spectrogram stems, and
            #    high-resolution sub-pixel pitch heads (720-bin) in the diagonal branch.
            # 2) Vectorized _foreach fast-path (use_foreach=True) for compact (<5M) high-step-rate audio models.
            # 3) Stationary 4-pillar pitch/DDSP/equivariance objective uses calibrated AdamW betas=(0.9, 0.98)
            #    on diagonal branch, full decoupled L2 WD (use_cautious_wd=False), and GC=False by default
            #    (ablatable via use_grad_centralization=True and use_ademamix=True).
            cfg = cls(
                betas=(0.9, 0.98),
                matrix_momentum=0.95,
                use_mars=False,
                use_ademamix=False,
                matrix_backend="normuon",
                ortho_steps=4,
                use_batched_ortho=True,
                use_nesterov=True,
                use_normuon=True,
                use_grad_centralization=False,
                use_cautious_wd=False,
                diagonal_backend="cadamw",
                diagonal_lr_mult=1.0,
                use_cautious_update=False,
                schedule_free=False,
                use_foreach=True,
            )
        else:
            raise ValueError(f"Unknown NGP preset: {name}")
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class _PendingParamUpdate:
    param: torch.nn.Parameter
    group_lr: float
    total_dir: torch.Tensor
    role: str
    new_state: Dict[str, Any]


_NGP_FUSED_PRE_CACHE: Dict[Tuple[bool, bool, bool], Any] = {}
_NGP_FUSED_POST_CACHE: Dict[Tuple[bool, bool, bool], Any] = {}
_NGP_FUSED_CADAMW_CACHE: Dict[Tuple[bool, bool, bool], Any] = {}
_NGP_FUSED_DIAG_SEG_CACHE: Dict[Tuple[bool, bool, bool], Any] = {}


def _get_fused_pre_ortho_fn(use_nesterov: bool, use_ademamix: bool, ademamix_cautious: bool) -> Any:
    key = (bool(use_nesterov), bool(use_ademamix), bool(ademamix_cautious))
    fn = _NGP_FUSED_PRE_CACHE.get(key)
    if fn is not None:
        return fn

    def _impl(
        g_s: torch.Tensor,
        m_s: torch.Tensor,
        sl_s: torch.Tensor,
        sc: torch.Tensor,
    ) -> torch.Tensor:
        beta_m = sc[0]
        om_bm = sc[1]
        m_new = m_s * beta_m + g_s * om_bm
        m_s.copy_(m_new)
        m_eff = g_s * om_bm + m_new * beta_m if use_nesterov else m_new
        if use_ademamix:
            beta3 = sc[2]
            om_b3 = sc[3]
            alpha_mix = sc[4]
            sl_new = sl_s * beta3 + g_s * om_b3
            sl_s.copy_(sl_new)
            if ademamix_cautious:
                slow_gate = (sl_new * m_eff > 0).to(m_eff.dtype)
                m_eff = m_eff + (alpha_mix * slow_gate * sl_new)
            else:
                m_eff = m_eff + (alpha_mix * sl_new)
        return m_eff.to(torch.bfloat16)

    fn = torch.compile(_impl, dynamic=True)
    _NGP_FUSED_PRE_CACHE[key] = fn
    return fn


def _get_fused_post_ortho_fn(use_normuon: bool, has_wd: bool, use_cautious_wd: bool) -> Any:
    key = (bool(use_normuon), bool(has_wd), bool(use_cautious_wd))
    fn = _NGP_FUSED_POST_CACHE.get(key)
    if fn is not None:
        return fn

    def _impl(
        o_bf16: torch.Tensor,
        v_rows: torch.Tensor,
        p_s: torch.Tensor,
        sc: torch.Tensor,
    ) -> torch.Tensor:
        o = o_bf16.float()
        if use_normuon:
            beta_r = sc[0]
            om_br = sc[1]
            bc_r = sc[2]
            eps = sc[3]
            rms_scale = sc[4]
            row_ms = (o * o).mean(dim=2, keepdim=True)
            v_new = v_rows * beta_r + row_ms * om_br
            v_rows.copy_(v_new)
            v_hat = v_new / bc_r
            norm_before = torch.linalg.vector_norm(o, dim=(1, 2), keepdim=True)
            scaled = o / (torch.sqrt(v_hat) + eps)
            norm_after = torch.linalg.vector_norm(scaled, dim=(1, 2), keepdim=True)
            u = scaled * (norm_before / (norm_after + eps)) * rms_scale
        else:
            u = o * sc[4]
        wd = sc[5]
        eff_lr = sc[6]
        if has_wd:
            if use_cautious_wd:
                cwd = (u * p_s >= 0).to(u.dtype)
                p_new = p_s - eff_lr * (u + wd * cwd * p_s)
            else:
                p_new = p_s * (1.0 - eff_lr * wd) - eff_lr * u
        else:
            p_new = p_s - eff_lr * u
        p_s.copy_(p_new)
        return p_s

    fn = torch.compile(_impl, dynamic=True)
    _NGP_FUSED_POST_CACHE[key] = fn
    return fn


def _get_fused_cadamw_step_fn(use_cautious_update: bool, has_wd: bool, use_cautious_wd: bool) -> Any:
    """Fused 2-pass compiled Cautious-AdamW + CWD for large FP32 embedding/head tensors (e.g. wte 309MB).
    Slashes ~18 eager FP32 kernels (>10 GB HBM) to 2 Triton kernels (~2.8 GB HBM) with 0 temp allocations."""
    key = (bool(use_cautious_update), bool(has_wd), bool(use_cautious_wd))
    fn = _NGP_FUSED_CADAMW_CACHE.get(key)
    if fn is not None:
        return fn

    def _impl(
        p: torch.Tensor,
        g: torch.Tensor,
        m: torch.Tensor,
        v: torch.Tensor,
        sc: torch.Tensor,
    ) -> None:
        beta1 = sc[0]
        om_b1 = sc[1]
        beta2 = sc[2]
        om_b2 = sc[3]
        bc1 = sc[4]
        bc2 = sc[5]
        eps = sc[6]
        min_mean = sc[7]
        wd = sc[8]
        eff_lr = sc[9]
        m_new = m * beta1 + g * om_b1
        v_new = v * beta2 + g * g * om_b2
        m.copy_(m_new)
        v.copy_(v_new)
        u = (m_new / bc1) / (torch.sqrt(v_new / bc2) + eps)
        if use_cautious_update:
            active_cnt = (g != 0).sum().to(torch.float32).clamp(min=1.0)
            mask = (u * g > 0).to(torch.float32)
            active_ratio = (mask.sum() / active_cnt).clamp(min=min_mean)
            u = u * (mask / active_ratio)
        if has_wd:
            if use_cautious_wd:
                cwd = (u * p >= 0).to(torch.float32)
                p_new = p - eff_lr * (u + wd * cwd * p)
            else:
                p_new = p - eff_lr * (u + wd * p)
        else:
            p_new = p - eff_lr * u
        p.copy_(p_new)

    fn = torch.compile(_impl, dynamic=True)
    _NGP_FUSED_CADAMW_CACHE[key] = fn
    return fn


def _get_fused_diag_seg_cadamw_fn(use_cautious_update: bool, has_wd: bool, use_cautious_wd: bool) -> Any:
    """Segmented flat-slab compiled Cautious-AdamW + CWD collapsing ~120 small diagonal params
    from ~1,900 eager CUDA launches/step into ~5 launches with exact per-parameter active_ratio."""
    key = (bool(use_cautious_update), bool(has_wd), bool(use_cautious_wd))
    fn = _NGP_FUSED_DIAG_SEG_CACHE.get(key)
    if fn is not None:
        return fn

    def _impl(
        p_flat: torch.Tensor,
        g_flat: torch.Tensor,
        m_flat: torch.Tensor,
        v_flat: torch.Tensor,
        seg_ids: torch.Tensor,
        zero_bins: torch.Tensor,
        sc: torch.Tensor,
    ) -> torch.Tensor:
        beta1 = sc[0]
        om_b1 = sc[1]
        beta2 = sc[2]
        om_b2 = sc[3]
        bc1 = sc[4]
        bc2 = sc[5]
        eps = sc[6]
        min_mean = sc[7]
        wd = sc[8]
        eff_lr = sc[9]
        m_new = m_flat * beta1 + g_flat * om_b1
        v_new = v_flat * beta2 + g_flat * g_flat * om_b2
        m_flat.copy_(m_new)
        v_flat.copy_(v_new)
        u = (m_new / bc1) / (torch.sqrt(v_new / bc2) + eps)
        if use_cautious_update:
            active_f = (g_flat != 0).to(torch.float32)
            mask_f = (u * g_flat > 0).to(torch.float32)
            active_cnt = zero_bins.scatter_add(0, seg_ids, active_f).clamp(min=1.0)
            mask_cnt = zero_bins.scatter_add(0, seg_ids, mask_f)
            ratios = (mask_cnt / active_cnt).clamp(min=min_mean)
            u = u * (mask_f / ratios.index_select(0, seg_ids))
        if has_wd:
            if use_cautious_wd:
                cwd = (u * p_flat >= 0).to(torch.float32)
                p_new = p_flat - eff_lr * (u + wd * cwd * p_flat)
            else:
                p_new = p_flat - eff_lr * (u + wd * p_flat)
        else:
            p_new = p_flat - eff_lr * u
        p_flat.copy_(p_new)
        return p_flat

    fn = torch.compile(_impl, dynamic=True)
    _NGP_FUSED_DIAG_SEG_CACHE[key] = fn
    return fn


class NGPOptimizer(torch.optim.Optimizer):
    """Universal geometry-aware, memory-rich step-accelerating optimizer (Layer 1 of NGP)."""

    def __init__(
        self,
        params: Any,
        config: Optional[NGPConfig] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = NGPConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(config, k, v)
        self.cfg = config

        self._bound_model: Optional[torch.nn.Module] = None
        if isinstance(params, torch.nn.Module):
            from ngp.router import classify_parameters

            self._bound_model = params
            params = classify_parameters(params, weight_decay=config.weight_decay)

        defaults = dict(
            lr=config.lr,
            betas=config.betas,
            matrix_momentum=config.matrix_momentum,
            matrix_norm_beta2=config.matrix_norm_beta2,
            weight_decay=config.weight_decay,
            eps=config.eps,
            role="auto",
        )
        super().__init__(params, defaults)
        for pg in self.param_groups:
            pg.setdefault("_ngp_init_lr", float(pg["lr"]))
            # Record median initial parameter RMS per group for scale-invariant AutoPilot calibration
            rms_vals: List[float] = []
            for p in pg["params"]:
                if p.ndim >= 2 and p.numel() > 0:
                    r = float(p.detach().float().norm().item() / math.sqrt(float(p.numel())))
                    if r > 1e-6:
                        rms_vals.append(r)
            if rms_vals:
                rms_vals.sort()
                pg.setdefault("_ngp_init_rms", rms_vals[len(rms_vals) // 2])
            else:
                pg.setdefault("_ngp_init_rms", 0.02)
        self._in_eval_mode = False
        self._fused_slabs: Dict[Any, Dict[str, torch.Tensor]] = {}

        if self._bound_model is not None and config.autopilot and config.auto_eval_shadow:
            self._install_model_eval_hook(self._bound_model)

    def _install_model_eval_hook(self, model: torch.nn.Module) -> None:
        if getattr(model, "_ngp_train_hooked", False):
            return
        orig_train = model.train
        opt_ref = self

        def _wrapped_train(mode: bool = True):
            res = orig_train(mode)
            if mode:
                opt_ref.train_mode()
            else:
                opt_ref.eval_mode()
            return res

        model.train = _wrapped_train  # type: ignore[method-assign]
        setattr(model, "_ngp_train_hooked", True)

    def _infer_role(self, group: Dict[str, Any], p: torch.Tensor) -> str:
        role = group.get("role", "auto")
        if role in ("matrix", "diagonal", "embedding"):
            return role
        if p.ndim == 2:
            d0, d1 = int(p.shape[0]), int(p.shape[1])
            hi, lo = max(d0, d1), max(1, min(d0, d1))
            if hi >= 16384 and hi >= 12 * lo:
                return "embedding"
            if lo >= 4:
                return "matrix"
            return "diagonal"
        if p.ndim >= 3:
            # Protect raw RGB/audio input stems (in_channels <= 4) and depthwise convs (shape[1] == 1)
            if int(p.shape[1]) <= 4:
                return "diagonal"
            d_out = int(p.shape[0])
            d_in = p.numel() // max(1, d_out)
            if min(d_out, d_in) >= 4:
                return "matrix"
        return "diagonal"

    def _effective_role_lr(self, group: Dict[str, Any], role: str, lr_scale: float) -> float:
        cfg = self.cfg
        cur_lr = float(group["lr"])
        if not cfg.autopilot:
            return cur_lr * lr_scale * self._role_lr_mult(role)

        init_lr = float(group.get("_ngp_init_lr", cur_lr))
        sched_ratio = cur_lr / init_lr if init_lr > 1e-12 else 1.0
        g = max(0.0, min(1.0, float(cfg.aggressiveness)))

        if role == "matrix":
            if cfg.matrix_lr_mult != 1.0:
                return cur_lr * lr_scale * float(cfg.matrix_lr_mult)
            # Note: NGPOptimizer multiplies orthogonalized matrices by Moonlight `0.2 * sqrt(max(A, B))`
            # (~5.54x on d=768), so Moonlight lr in [0.0035, 0.0068] equals raw Muon lr in [0.019, 0.038].
            if init_lr <= 0.008:
                mat_base = max(init_lr * (2.0 + 1.5 * g), 0.0034 + 0.0028 * g)
                mat_base = min(mat_base, 0.0075)
            else:
                # Caller passed raw Muon-scale lr (e.g. 0.025): convert cleanly to Moonlight RMS units
                mat_base = min(max(init_lr * 0.20, 0.0035), 0.0085)
            return mat_base * sched_ratio * lr_scale

        user_mult = self._role_lr_mult(role)
        if user_mult != 1.0:
            return cur_lr * lr_scale * user_mult

        if role == "embedding":
            # Scale-invariant vocabulary step calibration: standard std=0.02 embeddings get ~0.0030,
            # while RMSNorm-wrapped unit-variance embeddings (std=1.0 in Modded-NanoGPT) get ~0.16..0.22!
            init_rms = float(group.get("_ngp_init_rms", 0.02))
            emb_base = min(max(0.15 * (0.85 + 0.45 * g) * max(init_rms, 0.018), 0.0020), 0.32)
            return emb_base * sched_ratio * lr_scale

        # Diagonal (1D gains/biases & zero-initialized readout heads): bounded AdamW trust band
        diag_base = min(max(init_lr, 0.0022 + 0.0014 * g) if init_lr >= 1e-4 else init_lr, 0.0045)
        return diag_base * sched_ratio * lr_scale

    def _effective_beta3(self, step_num: int, beta_fast: float) -> float:
        cfg = self.cfg
        if cfg.horizon_free_beta3:
            denom = max(10.0, min(1000.0, 0.5 * float(step_num)))
            return max(beta_fast, 1.0 - 1.0 / denom)
        w = min(1.0, step_num / max(1, cfg.ademamix_warmup))
        return beta_fast * (1.0 - w) + cfg.ademamix_beta3 * w

    def _role_lr_mult(self, role: str) -> float:
        cfg = self.cfg
        if role == "matrix":
            return float(cfg.matrix_lr_mult)
        if role == "embedding":
            return float(cfg.embedding_lr_mult)
        if role == "diagonal" and cfg.diagonal_backend != "sgdm":
            return float(cfg.diagonal_lr_mult)
        return 1.0

    def _state_first_moment_dtype(self) -> torch.dtype:
        return torch.bfloat16 if self.cfg.state_dtype == "bfloat16" else torch.float32

    def _apply_mars_correction(
        self,
        g_fp32: torch.Tensor,
        beta1: float,
        state: Dict[str, Any],
        next_state: Dict[str, Any],
        commit_inplace: bool,
        num_blocks: int = 1,
    ) -> torch.Tensor:
        """MARS variance-reduced gradient estimator (zero CPU-GPU sync, sub-block aware)."""
        cfg = self.cfg
        if not cfg.use_mars or cfg.mars_gamma <= 0.0:
            return g_fp32

        st_dt = self._state_first_moment_dtype()
        g_prev = state.get("prev_grad")
        if g_prev is None:
            c_t = g_fp32
        else:
            g_prev_f = g_prev.float() if g_prev.dtype != torch.float32 else g_prev
            # Cap effective MARS difference coefficient so high matrix_momentum (0.95)
            # never over-amplifies mini-batch switch noise.
            coeff = min(0.25, cfg.mars_gamma * (beta1 / max(1.0 - beta1, 1e-4)))
            c_t = g_fp32 + coeff * (g_fp32 - g_prev_f)
            # Zero-sync tensor norm clamp (per sub-block when fused QKV/GLU is split)
            if num_blocks > 1 and g_fp32.shape[0] % num_blocks == 0:
                g_b = g_fp32.reshape(num_blocks, -1)
                c_b = c_t.reshape(num_blocks, -1)
                g_norm = g_b.norm(dim=1, keepdim=True)
                c_norm = c_b.norm(dim=1, keepdim=True)
                scale = torch.clamp((cfg.mars_clip_ratio * g_norm) / (c_norm + cfg.eps), max=1.0)
                c_t = (c_b * scale).reshape_as(g_fp32)
            else:
                g_norm = g_fp32.norm()
                c_norm = c_t.norm()
                scale = torch.clamp((cfg.mars_clip_ratio * g_norm) / (c_norm + cfg.eps), max=1.0)
                c_t = c_t * scale

        g_store = g_fp32.to(dtype=st_dt) if st_dt != torch.float32 else g_fp32
        if commit_inplace and "prev_grad" in state and state["prev_grad"].dtype == st_dt:
            state["prev_grad"].copy_(g_store)
            next_state["prev_grad"] = state["prev_grad"]
        else:
            next_state["prev_grad"] = g_store.clone()
        return c_t

    @staticmethod
    def _conv_groups(group: Dict[str, Any], shape: Tuple[int, ...]) -> int:
        mb = int(group.get("matrix_blocks", 1) or 1)
        if mb > 1 and len(shape) >= 2 and shape[0] % mb == 0:
            return mb
        cg = int(group.get("conv_groups", 1) or 1)
        if cg > 1 and len(shape) >= 3 and shape[0] % cg == 0:
            return cg
        return 1

    @staticmethod
    def _split_sizes(group: Dict[str, Any], shape: Tuple[int, ...]) -> Optional[Tuple[int, ...]]:
        ss = group.get("split_sizes")
        if ss is not None and len(shape) == 2:
            ss_tup = tuple(int(x) for x in ss)
            if len(ss_tup) > 1 and sum(ss_tup) == shape[0]:
                return ss_tup
        return None

    @staticmethod
    def _to_geo_blocks(t: torch.Tensor, is_conv_t: bool, conv_groups: int) -> torch.Tensor:
        """Convert single weight/momentum tensor to (conv_groups, d_out_g, d_in_g) geometric 3D blocks."""
        if conv_groups > 1:
            if is_conv_t:
                # ConvTranspose grouped layout: (C_in, C_out/g, *K) -> (g, C_in/g, C_out/g, *K) -> (g, C_out/g, C_in/g * K)
                c_in = t.shape[0]
                c_out_g = t.shape[1]
                k_shape = t.shape[2:]
                return (
                    t.reshape(conv_groups, c_in // conv_groups, c_out_g, *k_shape)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(conv_groups, c_out_g, -1)
                )
            # Standard grouped Conv layout: (C_out, C_in/g, *K) -> (g, C_out/g, C_in/g * K)
            return t.reshape(conv_groups, t.shape[0] // conv_groups, -1)
        geo = t.transpose(0, 1).contiguous() if is_conv_t else t
        return geo.reshape(1, geo.shape[0], -1)

    @staticmethod
    def _from_geo_blocks(blocks: torch.Tensor, orig_shape: Tuple[int, ...], is_conv_t: bool, conv_groups: int) -> torch.Tensor:
        """Inverse of `_to_geo_blocks`: map (conv_groups, d_out_g, d_in_g) back to `orig_shape`."""
        if conv_groups > 1:
            if is_conv_t:
                c_in = orig_shape[0]
                c_out_g = orig_shape[1]
                k_shape = orig_shape[2:]
                return (
                    blocks.reshape(conv_groups, c_out_g, c_in // conv_groups, *k_shape)
                    .transpose(1, 2)
                    .contiguous()
                    .reshape(orig_shape)
                )
            return blocks.reshape(orig_shape)
        if is_conv_t:
            transposed_shape = (orig_shape[1], orig_shape[0], *orig_shape[2:])
            return blocks.reshape(transposed_shape).transpose(0, 1).contiguous()
        return blocks.reshape(orig_shape)

    @staticmethod
    def _apply_gc_single(g_fp32: torch.Tensor, is_conv_t: bool, conv_groups: int) -> torch.Tensor:
        if g_fp32.ndim < 2:
            return g_fp32
        if conv_groups > 1 and is_conv_t:
            sh = g_fp32.shape
            v = g_fp32.reshape(conv_groups, sh[0] // conv_groups, sh[1], *sh[2:])
            gc_dims = (1,) + tuple(range(3, v.ndim))
            return (v - v.mean(dim=gc_dims, keepdim=True)).reshape(sh)
        gc_dims = ((0,) + tuple(range(2, g_fp32.ndim))) if is_conv_t else tuple(range(1, g_fp32.ndim))
        return g_fp32 - g_fp32.mean(dim=gc_dims, keepdim=True)

    @staticmethod
    def _update_first_moment_state(
        prev_opt: Optional[torch.Tensor],
        like_fp32: torch.Tensor,
        src_fp32: torch.Tensor,
        beta: float,
        st_dt: torch.dtype,
        commit_inplace: bool,
        in_state: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return (m_fp32, state_tensor_in_st_dt)."""
        if st_dt == torch.float32:
            if prev_opt is None:
                m_prev = torch.zeros_like(like_fp32)
                m = m_prev.mul_(beta).add_(src_fp32, alpha=1.0 - beta)
                return m, m
            m_prev = prev_opt if prev_opt.dtype == torch.float32 else prev_opt.float()
            if commit_inplace and in_state and prev_opt.dtype == torch.float32:
                m = prev_opt.mul_(beta).add_(src_fp32, alpha=1.0 - beta)
                return m, prev_opt
            m = m_prev.mul(beta).add(src_fp32, alpha=1.0 - beta)
            return m, m

        # bfloat16 compressed state storage with float32 accumulation
        m_prev_f = torch.zeros_like(like_fp32) if prev_opt is None else prev_opt.float()
        m_f = m_prev_f.mul_(beta).add_(src_fp32, alpha=1.0 - beta)
        m_bf16 = m_f.to(dtype=st_dt)
        if commit_inplace and in_state and prev_opt is not None and prev_opt.dtype == st_dt:
            prev_opt.copy_(m_bf16)
            return prev_opt.float(), prev_opt
        return m_bf16.float(), m_bf16

    def _mix_slow_ema(self, fast: torch.Tensor, slow_raw: Optional[torch.Tensor], alpha_mix: float) -> torch.Tensor:
        if slow_raw is None or alpha_mix <= 0.0:
            return fast
        if self.cfg.ademamix_cautious:
            slow_gate = (slow_raw * fast > 0).to(fast.dtype)
            return fast + (alpha_mix * slow_gate * slow_raw)
        return fast + (alpha_mix * slow_raw)

    def _compute_param_step(
        self,
        p: torch.nn.Parameter,
        g: torch.Tensor,
        group: Dict[str, Any],
        state: Dict[str, Any],
        commit_inplace: bool,
        precomputed_ortho: Optional[torch.Tensor | List[torch.Tensor]] = None,
        precomputed_state: Optional[Dict[str, Any]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, Any]]:
        cfg = self.cfg
        role = self._infer_role(group, p)
        wd = float(group["weight_decay"])
        eps = float(group["eps"])
        st_dt = self._state_first_moment_dtype()

        if precomputed_ortho is not None and precomputed_state is not None:
            # Fast path: m_eff and batched Polar Express already computed via shape-grouped `bmm`!
            step_num = int(precomputed_state["step"])
            next_state = state if commit_inplace else precomputed_state
            p_fp32 = p.detach().float()
            is_conv_t = bool(group.get("conv_transpose", False)) and p.ndim >= 3
            ss = self._split_sizes(group, p.shape)

            if isinstance(precomputed_ortho, list) and ss is not None:
                # Unequal GQA split slices: [(s_i, d_in), ...]
                ortho_slices = [t.float() for t in precomputed_ortho]
                if cfg.use_normuon:
                    beta_r = float(group["matrix_norm_beta2"])
                    row_ms_full = torch.cat([sl.pow(2).mean(dim=1, keepdim=True) for sl in ortho_slices], dim=0)
                    v_row_prev = state.get("row_sq_avg")
                    if v_row_prev is None:
                        v_row_prev = torch.zeros_like(row_ms_full)
                    if commit_inplace and "row_sq_avg" in state:
                        v_row = v_row_prev.mul_(beta_r).add_(row_ms_full, alpha=1.0 - beta_r)
                    else:
                        v_row = v_row_prev.mul(beta_r).add(row_ms_full, alpha=1.0 - beta_r)
                    next_state["row_sq_avg"] = v_row
                    bc_r = 1.0 - (beta_r ** step_num)
                    v_slices = torch.split(v_row / bc_r, ss, dim=0)
                    normed_slices: List[torch.Tensor] = []
                    for sl, vr_sl in zip(ortho_slices, v_slices):
                        nb = sl.norm()
                        sc = sl / (vr_sl.sqrt() + eps)
                        na = sc.norm()
                        normed_slices.append(sc * (nb / (na + eps)))
                    ortho_slices = normed_slices
                u = torch.cat(
                    [
                        sl * moonlight_rms_scale((sl.shape[0], sl.shape[1]), target_rms=cfg.target_rms)
                        for sl in ortho_slices
                    ],
                    dim=0,
                )
            else:
                assert isinstance(precomputed_ortho, torch.Tensor)
                cg = self._conv_groups(group, p.shape)
                ortho_blk = precomputed_ortho.float()
                if cfg.use_normuon:
                    beta_r = float(group["matrix_norm_beta2"])
                    # Per-group NorMuon: independent row variance & per-group Frobenius norm preservation
                    row_ms = ortho_blk.pow(2).mean(dim=2, keepdim=True)  # (cg, d_out_g, 1)
                    if cg == 1:
                        row_ms = row_ms.squeeze(0)  # (d_out, 1) backward-compatible state shape
                    v_row_prev = state.get("row_sq_avg")
                    if v_row_prev is None:
                        v_row_prev = torch.zeros_like(row_ms)
                    if commit_inplace and "row_sq_avg" in state:
                        v_row = v_row_prev.mul_(beta_r).add_(row_ms, alpha=1.0 - beta_r)
                    else:
                        v_row = v_row_prev.mul(beta_r).add(row_ms, alpha=1.0 - beta_r)
                    next_state["row_sq_avg"] = v_row
                    bc_r = 1.0 - (beta_r ** step_num)
                    v_row_hat = v_row / bc_r
                    if cg == 1:
                        v_row_hat = v_row_hat.unsqueeze(0)
                    norm_before = ortho_blk.flatten(1).norm(dim=1).view(cg, 1, 1)
                    scaled_blk = ortho_blk / (v_row_hat.sqrt() + eps)
                    norm_after = scaled_blk.flatten(1).norm(dim=1).view(cg, 1, 1)
                    ortho_blk = scaled_blk * (norm_before / (norm_after + eps))
                rms_scale = moonlight_rms_scale(
                    (ortho_blk.shape[1], ortho_blk.shape[2]),
                    target_rms=cfg.target_rms,
                    aspect_mode=cfg.aspect_mode,
                )
                ortho = self._from_geo_blocks(ortho_blk, p.shape, is_conv_t, cg)
                u = ortho * rms_scale

            if wd > 0.0:
                if cfg.use_cautious_wd:
                    cwd_mask = (u * p_fp32 >= 0).to(u.dtype)
                    total_dir = u + (wd * cwd_mask * p_fp32)
                else:
                    total_dir = u + (wd * p_fp32)
            else:
                total_dir = u
            return total_dir.to(dtype=p.dtype), next_state

        step_num = int(state.get("step", 0)) + 1
        next_state: Dict[str, Any] = {} if not commit_inplace else state
        next_state["step"] = step_num

        is_conv_t = bool(group.get("conv_transpose", False)) and p.ndim >= 3
        cg = self._conv_groups(group, p.shape)
        ss = self._split_sizes(group, p.shape)
        g_fp32 = g.detach().float()
        if role == "matrix" and cfg.use_grad_centralization and g_fp32.ndim >= 2:
            g_fp32 = self._apply_gc_single(g_fp32, is_conv_t, cg)
        p_fp32 = p.detach().float()

        # Sparse Embedding fast-path: pure AdamW (+ optional long-horizon AdEMAMix slow-EMA & CWD),
        # NO MARS anti-gradient on unseen tokens, NO Cautious zeroing of rare-token momentum inertia!
        if role == "embedding":
            beta1, beta2 = group["betas"]
            m, m_st = self._update_first_moment_state(
                state.get("exp_avg"), p_fp32, g_fp32, beta1, st_dt, commit_inplace, "exp_avg" in state
            )
            v_prev = state.get("exp_avg_sq")
            if v_prev is None:
                v_prev = torch.zeros_like(p_fp32)
            if commit_inplace and "exp_avg_sq" in state:
                v = v_prev.mul_(beta2).addcmul_(g_fp32, g_fp32, value=1.0 - beta2)
            else:
                v = v_prev.mul(beta2).addcmul(g_fp32, g_fp32, value=1.0 - beta2)
            next_state["exp_avg"] = m_st
            next_state["exp_avg_sq"] = v

            bc1 = 1.0 - (beta1 ** step_num)
            bc2 = 1.0 - (beta2 ** step_num)
            m_hat = m / bc1
            if cfg.use_ademamix and cfg.embedding_use_ademamix:
                w_emb = min(1.0, step_num / max(1, cfg.ademamix_warmup))
                beta3_emb = beta1 * (1.0 - w_emb) + cfg.ademamix_beta3 * w_emb
                alpha_emb = cfg.ademamix_alpha * w_emb
                m_slow_e, m_slow_e_st = self._update_first_moment_state(
                    state.get("m_slow"), p_fp32, g_fp32, beta3_emb, st_dt, commit_inplace, "m_slow" in state
                )
                next_state["m_slow"] = m_slow_e_st
                m_hat = self._mix_slow_ema(m_hat, m_slow_e, alpha_emb)

            denom = (v / bc2).sqrt_().add_(eps)
            u = m_hat.div_(denom)
            if wd > 0.0:
                if cfg.use_cautious_wd:
                    cwd_mask = (u * p_fp32 >= 0).to(u.dtype)
                    total_dir = u + (wd * cwd_mask * p_fp32)
                else:
                    total_dir = u + (wd * p_fp32)
            else:
                total_dir = u
            return total_dir.to(dtype=p.dtype), next_state

        # Select primary beta1 for this branch (used by MARS and slow-EMA warmup)
        branch_beta1 = float(group["matrix_momentum"]) if (role == "matrix" and cfg.matrix_backend == "normuon") else float(group["betas"][0])

        # High-frequency MARS variance-reduction correction
        mars_blocks = cg if role == "matrix" else 1
        c_fp32 = self._apply_mars_correction(g_fp32, branch_beta1, state, next_state, commit_inplace, num_blocks=mars_blocks)

        # Low-frequency AdEMAMix dual-timescale slow EMA
        slow_raw: Optional[torch.Tensor] = None
        alpha_mix = 0.0
        use_adema_here = cfg.use_ademamix and (role != "diagonal" or cfg.diagonal_use_ademamix)
        if use_adema_here:
            w = min(1.0, step_num / max(1, cfg.ademamix_warmup))
            beta3 = branch_beta1 * (1.0 - w) + cfg.ademamix_beta3 * w
            alpha_mix = cfg.ademamix_alpha * w
            m_slow, m_slow_st = self._update_first_moment_state(
                state.get("m_slow"), p_fp32, g_fp32, beta3, st_dt, commit_inplace, "m_slow" in state
            )
            next_state["m_slow"] = m_slow_st
            slow_raw = m_slow

        if role == "matrix":
            d_out = p.shape[0]
            d_in = p.numel() // d_out
            can_soap = (cfg.matrix_backend == "soap") and (min(d_out, d_in) <= cfg.soap_max_dim)

            if can_soap:
                beta1, beta2 = group["betas"]
                m, m_st = self._update_first_moment_state(
                    state.get("exp_avg"), p_fp32, c_fp32, beta1, st_dt, commit_inplace, "exp_avg" in state
                )
                next_state["exp_avg"] = m_st
                m_eff = self._mix_slow_ema(m, slow_raw, alpha_mix)
                u, soap_updates = soap_matrix_step(
                    g_fp32=c_fp32,
                    m_eff_fp32=m_eff,
                    state=state,
                    step_num=step_num,
                    beta1=beta1,
                    beta2=beta2,
                    shampoo_beta=cfg.soap_beta,
                    precondition_frequency=cfg.soap_precond_freq,
                    max_precond_dim=cfg.soap_max_dim,
                    eps=eps,
                    commit_inplace=commit_inplace,
                )
                if not commit_inplace:
                    next_state.update(soap_updates)
            else:
                # NorMuon + Polar Express + Moonlight RMS alignment
                beta_m = float(group["matrix_momentum"])
                m, m_st = self._update_first_moment_state(
                    state.get("exp_avg"), p_fp32, c_fp32, beta_m, st_dt, commit_inplace, "exp_avg" in state
                )
                next_state["exp_avg"] = m_st

                m_eff = c_fp32.mul(1.0 - beta_m).add(m, alpha=beta_m) if cfg.use_nesterov else m
                m_eff = self._mix_slow_ema(m_eff, slow_raw, alpha_mix)

                if ss is not None:
                    ortho_slices = [
                        orthogonalize_matrix(
                            sl,
                            steps=cfg.ortho_steps,
                            method=cfg.ortho_method,
                            ortho_dtype=cfg.ortho_dtype,
                            eps=max(eps, 1e-7),
                        ).float()
                        for sl in torch.split(m_eff, ss, dim=0)
                    ]
                    if cfg.use_normuon:
                        beta_r = float(group["matrix_norm_beta2"])
                        row_ms_full = torch.cat([sl.pow(2).mean(dim=1, keepdim=True) for sl in ortho_slices], dim=0)
                        v_row_prev = state.get("row_sq_avg")
                        if v_row_prev is None:
                            v_row_prev = torch.zeros_like(row_ms_full)
                        if commit_inplace and "row_sq_avg" in state:
                            v_row = v_row_prev.mul_(beta_r).add_(row_ms_full, alpha=1.0 - beta_r)
                        else:
                            v_row = v_row_prev.mul(beta_r).add(row_ms_full, alpha=1.0 - beta_r)
                        next_state["row_sq_avg"] = v_row
                        bc_r = 1.0 - (beta_r ** step_num)
                        v_slices = torch.split(v_row / bc_r, ss, dim=0)
                        ortho_slices = [
                            (sl / (vr_sl.sqrt() + eps)) * (sl.norm() / ((sl / (vr_sl.sqrt() + eps)).norm() + eps))
                            for sl, vr_sl in zip(ortho_slices, v_slices)
                        ]
                    u = torch.cat(
                        [
                            sl * moonlight_rms_scale((sl.shape[0], sl.shape[1]), target_rms=cfg.target_rms)
                            for sl in ortho_slices
                        ],
                        dim=0,
                    )
                else:
                    m_blocks = self._to_geo_blocks(m_eff, is_conv_t, cg)
                    if cg == 1:
                        ortho_blk = orthogonalize_matrix(
                            m_blocks[0],
                            steps=cfg.ortho_steps,
                            method=cfg.ortho_method,
                            ortho_dtype=cfg.ortho_dtype,
                            eps=max(eps, 1e-7),
                        ).float().unsqueeze(0)
                    else:
                        outs_g = orthogonalize_batch(
                            list(m_blocks.unbind(0)),
                            steps=cfg.ortho_steps,
                            method=cfg.ortho_method,
                            ortho_dtype=cfg.ortho_dtype,
                            eps=max(eps, 1e-7),
                        )
                        ortho_blk = torch.stack(outs_g, dim=0).float()

                    if cfg.use_normuon:
                        beta_r = float(group["matrix_norm_beta2"])
                        row_ms = ortho_blk.pow(2).mean(dim=2, keepdim=True)  # (cg, d_out_g, 1)
                        if cg == 1:
                            row_ms = row_ms.squeeze(0)
                        v_row_prev = state.get("row_sq_avg")
                        if v_row_prev is None:
                            v_row_prev = torch.zeros_like(row_ms)
                        if commit_inplace and "row_sq_avg" in state:
                            v_row = v_row_prev.mul_(beta_r).add_(row_ms, alpha=1.0 - beta_r)
                        else:
                            v_row = v_row_prev.mul(beta_r).add(row_ms, alpha=1.0 - beta_r)
                        next_state["row_sq_avg"] = v_row

                        bc_r = 1.0 - (beta_r ** step_num)
                        v_row_hat = v_row / bc_r
                        if cg == 1:
                            v_row_hat = v_row_hat.unsqueeze(0)
                        norm_before = ortho_blk.flatten(1).norm(dim=1).view(cg, 1, 1)
                        scaled_blk = ortho_blk / (v_row_hat.sqrt() + eps)
                        norm_after = scaled_blk.flatten(1).norm(dim=1).view(cg, 1, 1)
                        # Per-group zero-sync Frobenius norm preservation
                        ortho_blk = scaled_blk * (norm_before / (norm_after + eps))

                    rms_scale = moonlight_rms_scale(
                    (ortho_blk.shape[1], ortho_blk.shape[2]),
                    target_rms=cfg.target_rms,
                    aspect_mode=cfg.aspect_mode,
                )
                    ortho = self._from_geo_blocks(ortho_blk, p.shape, is_conv_t, cg)
                    u = ortho * rms_scale
        elif role == "diagonal" and cfg.diagonal_backend == "sgdm":
            # Clean SGDM-Nesterov on auto-routed Input Stem, BN, & Output Classifier Head
            mu = float(group["betas"][0])
            mult = float(cfg.diagonal_lr_mult)
            if wd > 0.0:
                if cfg.diagonal_weight_decay is not None:
                    diag_wd = float(cfg.diagonal_weight_decay)
                else:
                    diag_wd = wd * max(1e-3, 1.0 - mu) / max(1.0, mult)
            else:
                diag_wd = 0.0
            g_reg = g_fp32.add(p_fp32, alpha=diag_wd) if diag_wd > 0.0 else g_fp32
            buf_prev = state.get("exp_avg")
            if buf_prev is None:
                buf = g_reg.clone()
            elif commit_inplace and "exp_avg" in state:
                buf = buf_prev.mul_(mu).add_(g_reg)
            else:
                buf = buf_prev.mul(mu).add(g_reg)
            next_state["exp_avg"] = buf
            u_sgd = g_reg.add(buf, alpha=mu) if cfg.use_nesterov else buf
            return u_sgd.mul(mult).to(dtype=p.dtype), next_state
        else:
            beta1, beta2 = group["betas"]
            v_prev = state.get("exp_avg_sq")
            if v_prev is None:
                v_prev = torch.zeros_like(p_fp32)

            if cfg.use_adopt:
                m_prev = state.get("exp_avg")
                if m_prev is None:
                    m_prev = torch.zeros_like(p_fp32)
                else:
                    m_prev = m_prev.float() if m_prev.dtype != torch.float32 else m_prev
                if step_num == 1:
                    v = c_fp32.pow(2)
                    m = torch.zeros_like(p_fp32)
                    u = c_fp32 / (v.sqrt().clamp(min=1.0) + eps)
                else:
                    bc2_prev = 1.0 - (beta2 ** (step_num - 1))
                    denom = (v_prev / bc2_prev).sqrt().clamp(min=eps)
                    g_normed = (c_fp32 / denom).clamp(-10.0, 10.0)
                    if commit_inplace and "exp_avg" in state and state["exp_avg"].dtype == torch.float32:
                        m = state["exp_avg"].mul_(beta1).add_(g_normed, alpha=1.0 - beta1)
                        v = v_prev.mul_(beta2).addcmul_(c_fp32, c_fp32, value=1.0 - beta2)
                    else:
                        m = m_prev.mul(beta1).add(g_normed, alpha=1.0 - beta1)
                        v = v_prev.mul(beta2).addcmul(c_fp32, c_fp32, value=1.0 - beta2)
                    bc1 = 1.0 - (beta1 ** step_num)
                    u = m / bc1
                next_state["exp_avg"] = m.to(dtype=st_dt) if st_dt != torch.float32 else m
                next_state["exp_avg_sq"] = v
            else:
                m, m_st = self._update_first_moment_state(
                    state.get("exp_avg"), p_fp32, c_fp32, beta1, st_dt, commit_inplace, "exp_avg" in state
                )
                if commit_inplace and "exp_avg_sq" in state:
                    v = v_prev.mul_(beta2).addcmul_(c_fp32, c_fp32, value=1.0 - beta2)
                else:
                    v = v_prev.mul(beta2).addcmul(c_fp32, c_fp32, value=1.0 - beta2)
                next_state["exp_avg"] = m_st
                next_state["exp_avg_sq"] = v

                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                m_hat = m / bc1
                m_hat = self._mix_slow_ema(m_hat, slow_raw, alpha_mix)
                denom = (v / bc2).sqrt_().add_(eps)
                u = m_hat.div_(denom)

            if cfg.use_cautious_update:
                active = (g_fp32 != 0)
                mask = (u * g_fp32 > 0).to(u.dtype)
                active_cnt = active.sum().to(u.dtype).clamp(min=1.0)
                min_mean = 1.0 / max(1.0, cfg.cautious_max_boost)
                active_ratio = (mask.sum() / active_cnt).clamp(min=min_mean)
                u.mul_(mask).div_(active_ratio)

        # Unified Cautious Weight Decay (ICLR 2026)
        if wd > 0.0:
            if cfg.use_cautious_wd:
                cwd_mask = (u * p_fp32 >= 0).to(u.dtype)
                total_dir = u + (wd * cwd_mask * p_fp32)
            else:
                total_dir = u + (wd * p_fp32)
        else:
            total_dir = u

        return total_dir.to(dtype=p.dtype), next_state

    def _precompute_batched_matrix_orthos(
        self,
        commit_inplace: bool,
        skip_ids: Optional[set[int]] = None,
    ) -> Tuple[Dict[int, torch.Tensor | List[torch.Tensor]], Dict[int, Dict[str, Any]]]:
        """Group all normuon `matrix` layers by 2D shape and run batched 3D `bmm` Polar Express."""
        cfg = self.cfg
        if not (cfg.use_batched_ortho and cfg.matrix_backend == "normuon"):
            return {}, {}

        st_dt = self._state_first_moment_dtype()
        buckets: Dict[Tuple[int, int, torch.device], List[Tuple[int, int, int, torch.Tensor]]] = {}
        ss_count_map: Dict[int, int] = {}
        states_map: Dict[int, Dict[str, Any]] = {}
        eps_o = max(float(cfg.eps), 1e-7)

        for group in self.param_groups:
            beta_m = float(group["matrix_momentum"])
            is_conv_t_group = bool(group.get("conv_transpose", False))
            for p in group["params"]:
                if p.grad is None:
                    continue
                if skip_ids is not None and id(p) in skip_ids:
                    continue
                if self._infer_role(group, p) != "matrix":
                    continue
                is_conv_t = is_conv_t_group and p.ndim >= 3
                cg = self._conv_groups(group, p.shape)
                ss = self._split_sizes(group, p.shape)
                state = self.state[p]
                step_num = int(state.get("step", 0)) + 1
                next_state: Dict[str, Any] = state if commit_inplace else {}
                next_state["step"] = step_num
                g_fp32 = p.grad.detach().float()
                if cfg.use_grad_centralization and g_fp32.ndim >= 2:
                    g_fp32 = self._apply_gc_single(g_fp32, is_conv_t, cg)
                c_fp32 = self._apply_mars_correction(
                    g_fp32, beta_m, state, next_state, commit_inplace, num_blocks=cg
                )

                slow_raw: Optional[torch.Tensor] = None
                alpha_mix = 0.0
                if cfg.use_ademamix:
                    w = min(1.0, step_num / max(1, cfg.ademamix_warmup))
                    beta3 = self._effective_beta3(step_num, beta_m)
                    alpha_mix = cfg.ademamix_alpha * w
                    m_slow, m_slow_st = self._update_first_moment_state(
                        state.get("m_slow"), g_fp32, g_fp32, beta3, st_dt, commit_inplace, "m_slow" in state
                    )
                    next_state["m_slow"] = m_slow_st
                    slow_raw = m_slow

                m, m_st = self._update_first_moment_state(
                    state.get("exp_avg"), g_fp32, c_fp32, beta_m, st_dt, commit_inplace, "exp_avg" in state
                )
                next_state["exp_avg"] = m_st

                m_eff = c_fp32.mul(1.0 - beta_m).add(m, alpha=beta_m) if cfg.use_nesterov else m
                m_eff = self._mix_slow_ema(m_eff, slow_raw, alpha_mix)

                pid = id(p)
                states_map[pid] = next_state
                if ss is not None:
                    ss_count_map[pid] = len(ss)
                    for sl_idx, sl in enumerate(torch.split(m_eff, ss, dim=0)):
                        key = (int(sl.shape[0]), int(sl.shape[1]), p.device)
                        buckets.setdefault(key, []).append((pid, sl_idx, 1, sl.unsqueeze(0)))
                else:
                    m_blocks = self._to_geo_blocks(m_eff, is_conv_t, cg)  # (cg, d_out_g, d_in_g)
                    key = (int(m_blocks.shape[1]), int(m_blocks.shape[2]), p.device)
                    buckets.setdefault(key, []).append((pid, -1, cg, m_blocks))

        orthos_map: Dict[int, torch.Tensor | List[torch.Tensor]] = {}
        ss_parts: Dict[int, Dict[int, torch.Tensor]] = {}
        for items in buckets.values():
            flat_blocks: List[torch.Tensor] = []
            slices: List[Tuple[int, int, int, int]] = []
            cursor = 0
            for pid, sl_idx, cg, blks in items:
                flat_blocks.extend(blks.unbind(0))
                slices.append((pid, sl_idx, cursor, cursor + cg))
                cursor += cg
            outs = orthogonalize_batch(
                flat_blocks,
                steps=cfg.ortho_steps,
                method=cfg.ortho_method,
                ortho_dtype=cfg.ortho_dtype,
                eps=eps_o,
            )
            for pid, sl_idx, s0, s1 in slices:
                if sl_idx >= 0:
                    ss_parts.setdefault(pid, {})[sl_idx] = outs[s0]
                else:
                    orthos_map[pid] = torch.stack(outs[s0:s1], dim=0)
        for pid, n_sl in ss_count_map.items():
            orthos_map[pid] = [ss_parts[pid][idx] for idx in range(n_sl)]
        return orthos_map, states_map

    @torch.no_grad()
    def compute_dry_run_updates(self) -> List[_PendingParamUpdate]:
        """Phase 1 of two-phase step: compute exact update vectors without mutating weights/state."""
        orthos_map, states_map = self._precompute_batched_matrix_orthos(commit_inplace=False)
        pending: List[_PendingParamUpdate] = []
        for group in self.param_groups:
            base_lr = float(group["lr"])
            for p in group["params"]:
                if p.grad is None:
                    continue
                role = self._infer_role(group, p)
                lr = base_lr * self._role_lr_mult(role)
                state = self.state[p]
                pid = id(p)
                total_dir, next_state = self._compute_param_step(
                    p, p.grad, group, state, commit_inplace=False,
                    precomputed_ortho=orthos_map.get(pid),
                    precomputed_state=states_map.get(pid),
                )
                pending.append(
                    _PendingParamUpdate(
                        param=p,
                        group_lr=lr,
                        total_dir=total_dir,
                        role=role,
                        new_state=next_state,
                    )
                )
        return pending

    @torch.no_grad()
    def commit_dry_run(
        self,
        pending: List[_PendingParamUpdate],
        lr_scale: float = 1.0,
    ) -> None:
        """Phase 2 of two-phase step: commit state and apply scaled update."""
        for item in pending:
            p = item.param
            state = self.state[p]
            state.update(item.new_state)
            self._apply_weight_update(p, item.total_dir, item.group_lr * lr_scale, state)

    def _apply_weight_update(
        self,
        p: torch.nn.Parameter,
        total_dir: torch.Tensor,
        effective_lr: float,
        state: Dict[str, Any],
    ) -> None:
        if not self.cfg.schedule_free:
            p.add_(total_dir, alpha=-effective_lr)
            return

        beta_sf = self.cfg.betas[0]
        step_num = int(state["step"])
        if "z" not in state:
            state["z"] = p.detach().clone()
            state["x"] = p.detach().clone()
            state["weight_sum"] = 0.0

        z = state["z"]
        x = state["x"]
        z.add_(total_dir, alpha=-effective_lr)

        w_t = effective_lr ** 2
        state["weight_sum"] = float(state["weight_sum"]) + w_t
        ck = w_t / max(state["weight_sum"], 1e-16) if step_num > 1 else 1.0
        x.lerp_(z, ck)
        p.copy_(x.lerp(z, 1.0 - beta_sf))

    @torch.no_grad()
    def eval_mode(self) -> None:
        if self._in_eval_mode:
            return
        use_sf = self.cfg.schedule_free
        use_sh = self.cfg.autopilot and self.cfg.auto_eval_shadow
        if not (use_sf or use_sh):
            return
        swapped_any = False
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if not st:
                    continue
                key = "x" if (use_sf and "x" in st) else ("_shadow" if (use_sh and "_shadow" in st) else None)
                if key is not None:
                    st["_y_backup"] = p.detach().clone()
                    p.copy_(st[key].to(dtype=p.dtype))
                    swapped_any = True
        if swapped_any:
            self._in_eval_mode = True

    @torch.no_grad()
    def train_mode(self) -> None:
        if not self._in_eval_mode:
            return
        for group in self.param_groups:
            for p in group["params"]:
                st = self.state.get(p)
                if st and "_y_backup" in st:
                    p.copy_(st.pop("_y_backup"))
        self._in_eval_mode = False
        self._fused_slabs: Dict[Any, Dict[str, torch.Tensor]] = {}

    @torch.no_grad()
    def _update_autopilot_shadow(self) -> None:
        if not (self.cfg.autopilot and self.cfg.auto_eval_shadow):
            return
        lerp_w = 1.0 - float(self.cfg.shadow_beta)
        sh_buckets: Dict[Tuple[torch.device, torch.dtype], Tuple[List[torch.Tensor], List[torch.Tensor]]] = {}
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                st = self.state[p]
                sh = st.get("_shadow")
                if sh is None:
                    st["_shadow"] = p.detach().clone()
                else:
                    b_sh, b_p = sh_buckets.setdefault((sh.device, sh.dtype), ([], []))
                    b_sh.append(sh)
                    b_p.append(p.detach() if p.dtype == sh.dtype else p.detach().to(dtype=sh.dtype))
        for (_dev, _dt), (b_sh, b_p) in sh_buckets.items():
            if b_sh:
                torch._foreach_lerp_(b_sh, b_p, lerp_w)

    def optimizer_state_bytes(self) -> int:
        """Measure actual bytes held in optimizer state tensors (for VRAM profiling)."""
        total = 0
        for st in self.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor):
                    total += v.numel() * v.element_size()
        return total

    def _can_foreach_matrix(self) -> bool:
        cfg = self.cfg
        return (
            cfg.use_foreach
            and cfg.use_batched_ortho
            and cfg.matrix_backend == "normuon"
            and not cfg.schedule_free
            and not cfg.use_mars
        )

    def _can_foreach_diagonal_cadamw(self) -> bool:
        cfg = self.cfg
        return (
            cfg.use_foreach
            and cfg.diagonal_backend == "cadamw"
            and not cfg.schedule_free
            and not cfg.use_mars
            and not cfg.use_adopt
        )

    def _step_foreach(self, lr_scale: float) -> set[int]:
        """Vectorized torch._foreach fast-path for multi-tensor CNN / Vocoder / LLM speed.

        Supports `use_ademamix`, `use_cautious_wd`, `matrix_blocks`, `state_dtype="bfloat16"`,
        and per-branch `lr_mult`; any remaining parameters (e.g., embeddings, unequal GQA
        `split_sizes`, SGDM diagonal, MARS, or mixed step counts) fall back cleanly.
        """
        cfg = self.cfg
        handled: set[int] = set()
        do_mat = self._can_foreach_matrix()
        do_diag = self._can_foreach_diagonal_cadamw()
        if not (do_mat or do_diag):
            return handled

        eps_o = max(float(cfg.eps), 1e-7)
        st_dt = self._state_first_moment_dtype()

        for group in self.param_groups:
            base_eff_lr = float(group["lr"]) * lr_scale
            wd = float(group["weight_decay"])
            eps = float(group["eps"])
            is_conv_t_group = bool(group.get("conv_transpose", False))

            bucket_by_step = bool(getattr(cfg, "foreach_bucket_by_step", True))
            mat_buckets: Dict[Tuple[Tuple[int, ...], bool, int, Optional[int], torch.device, torch.dtype], List[torch.nn.Parameter]] = {}
            diag_buckets: Dict[Tuple[Optional[int], torch.device, torch.dtype], List[torch.nn.Parameter]] = {}
            emb_fused_list: List[torch.nn.Parameter] = []

            for p in group["params"]:
                if p.grad is None:
                    continue
                role = self._infer_role(group, p)
                st_p = self.state.get(p)
                step_key: Optional[int] = (int(st_p.get("step", 0)) if st_p is not None else 0) if bucket_by_step else None
                if do_mat and role == "matrix":
                    if self._split_sizes(group, p.shape) is not None:
                        continue
                    is_conv_t = is_conv_t_group and p.ndim >= 3
                    cg = self._conv_groups(group, p.shape)
                    mat_buckets.setdefault((tuple(p.shape), is_conv_t, cg, step_key, p.device, p.dtype), []).append(p)
                elif do_diag and role == "diagonal":
                    diag_buckets.setdefault((step_key, p.device, p.dtype), []).append(p)
                elif (
                    do_diag
                    and role == "embedding"
                    and p.is_cuda
                    and p.dtype == torch.float32
                    and st_dt == torch.float32
                    and (not (cfg.use_ademamix and cfg.embedding_use_ademamix))
                ):
                    emb_fused_list.append(p)

            # 1) Vectorized Matrix Buckets (GC + AdEMAMix + Nesterov + Per-Group Batched Polar Express + NorMuon + WD/CWD)
            eff_lr_mat = self._effective_role_lr(group, "matrix", lr_scale)
            beta_m = float(group["matrix_momentum"])
            beta_r = float(group["matrix_norm_beta2"])
            for (shape, is_conv_t, cg, step_key, _dev, p_dtype), ps in mat_buckets.items():
                if step_key is not None:
                    step_num = step_key + 1
                else:
                    steps_set = {int(self.state[p].get("step", 0)) for p in ps}
                    if len(steps_set) != 1:
                        continue
                    step_num = next(iter(steps_set)) + 1
                bufs: List[torch.Tensor] = []
                m_slows: List[torch.Tensor] = []
                v_rows: List[torch.Tensor] = []
                d_out_g = shape[1] if is_conv_t else (shape[0] // cg)
                vr_shape = (cg, d_out_g, 1) if cg > 1 else (d_out_g, 1)
                for p in ps:
                    st = self.state[p]
                    st["step"] = step_num
                    m = st.get("exp_avg")
                    if m is None or m.dtype != st_dt:
                        m = torch.zeros(shape, device=p.device, dtype=st_dt) if m is None else m.to(dtype=st_dt)
                        st["exp_avg"] = m
                    bufs.append(m)
                    if cfg.use_ademamix:
                        msl = st.get("m_slow")
                        if msl is None or msl.dtype != st_dt:
                            msl = torch.zeros(shape, device=p.device, dtype=st_dt) if msl is None else msl.to(dtype=st_dt)
                            st["m_slow"] = msl
                        m_slows.append(msl)
                    if cfg.use_normuon:
                        vr = st.get("row_sq_avg")
                        if vr is None:
                            vr = torch.zeros(vr_shape, device=p.device, dtype=torch.float32)
                            st["row_sq_avg"] = vr
                        v_rows.append(vr)

                bsz = len(ps)
                use_fused_3d_cuda = (
                    _dev.type == "cuda"
                    and p_dtype == torch.float32
                    and st_dt == torch.float32
                    and (not is_conv_t)
                    and (not (cfg.use_grad_centralization and len(shape) >= 3))
                    and cfg.ortho_dtype in ("auto", "bfloat16")
                )
                if use_fused_3d_cuda:
                    # Persistent contiguous moment slabs + tensorized scalars (0 Dynamo float recompiles, -11.0 GB/step HBM copy!)
                    slab_key = (id(group), tuple(id(p) for p in ps), shape, st_dt, cfg.use_ademamix, cfg.use_normuon)
                    slab_entry = self._fused_slabs.get(slab_key)
                    if slab_entry is not None:
                        m_slab = slab_entry["m"]
                        aligned = all(bufs[i].data_ptr() == m_slab[i].data_ptr() for i in range(bsz))
                        if aligned and cfg.use_ademamix:
                            sl_slab = slab_entry["sl"]
                            aligned = all(m_slows[i].data_ptr() == sl_slab[i].data_ptr() for i in range(bsz))
                        if aligned and cfg.use_normuon:
                            vr_slab = slab_entry["vr"]
                            aligned = all(v_rows[i].data_ptr() == vr_slab[i].data_ptr() for i in range(bsz))
                        if not aligned:
                            slab_entry = None
                    if slab_entry is None:
                        m_slab = torch.stack(bufs, dim=0).contiguous()
                        for i, p in enumerate(ps):
                            self.state[p]["exp_avg"] = m_slab[i]
                        if cfg.use_ademamix:
                            sl_slab = torch.stack(m_slows, dim=0).contiguous()
                            for i, p in enumerate(ps):
                                self.state[p]["m_slow"] = sl_slab[i]
                        else:
                            sl_slab = m_slab
                        if cfg.use_normuon:
                            vr_slab = torch.stack(v_rows, dim=0).contiguous()
                            for i, p in enumerate(ps):
                                self.state[p]["row_sq_avg"] = vr_slab[i]
                        else:
                            vr_slab = torch.empty((bsz, *vr_shape), device=_dev, dtype=torch.float32)
                        slab_entry = {
                            "m": m_slab,
                            "sl": sl_slab,
                            "vr": vr_slab,
                            "g": torch.empty((bsz, *shape), device=_dev, dtype=torch.float32),
                            "p": torch.empty((bsz, *shape), device=_dev, dtype=torch.float32),
                            "pre_sc": torch.empty((5,), device=_dev, dtype=torch.float32),
                            "pre_sc_ring": torch.empty((16, 5), dtype=torch.float32, pin_memory=True),
                            "post_sc": torch.empty((7,), device=_dev, dtype=torch.float32),
                            "post_sc_ring": torch.empty((16, 7), dtype=torch.float32, pin_memory=True),
                        }
                        self._fused_slabs[slab_key] = slab_entry
                    m_slab = slab_entry["m"]
                    sl_slab = slab_entry["sl"]
                    vr_slab = slab_entry["vr"]
                    g_list = [p.grad.detach() for p in ps]
                    if g_list[0].dtype == torch.float32:
                        g_stack = torch.stack(g_list, dim=0, out=slab_entry["g"])
                    else:
                        g_stack = torch.stack(g_list, dim=0).float()
                    w_ad = min(1.0, step_num / max(1, cfg.ademamix_warmup)) if cfg.use_ademamix else 0.0
                    beta3 = self._effective_beta3(step_num, beta_m) if cfg.use_ademamix else beta_m
                    alpha_mix = (cfg.ademamix_alpha * w_ad) if cfg.use_ademamix else 0.0
                    r_slot = step_num & 15
                    pre_cpu = slab_entry["pre_sc_ring"][r_slot]
                    pre_cpu[0] = beta_m
                    pre_cpu[1] = 1.0 - beta_m
                    pre_cpu[2] = beta3
                    pre_cpu[3] = 1.0 - beta3
                    pre_cpu[4] = alpha_mix
                    pre_sc = slab_entry["pre_sc"].copy_(pre_cpu, non_blocking=True)
                    pre_fn = _get_fused_pre_ortho_fn(cfg.use_nesterov, cfg.use_ademamix, cfg.ademamix_cautious)
                    m_bf16 = pre_fn(g_stack, m_slab, sl_slab, pre_sc)
                    m_blk = m_bf16.reshape(bsz * cg, d_out_g, -1)
                    d_in_g = m_blk.shape[2]
                    ortho_bf16 = orthogonalize_3d(
                        m_blk,
                        steps=cfg.ortho_steps,
                        method=cfg.ortho_method,
                        ortho_dtype=cfg.ortho_dtype,
                        eps=eps_o,
                        return_compute_dtype=True,
                    )
                    rms_scale = moonlight_rms_scale((d_out_g, d_in_g), target_rms=cfg.target_rms, aspect_mode=cfg.aspect_mode)
                    p_blk = torch.stack([p.detach() for p in ps], dim=0, out=slab_entry["p"]).reshape(bsz * cg, d_out_g, d_in_g)
                    vr_blk = vr_slab.reshape(bsz * cg, d_out_g, 1)
                    post_cpu = slab_entry["post_sc_ring"][r_slot]
                    post_cpu[0] = beta_r
                    post_cpu[1] = 1.0 - beta_r
                    post_cpu[2] = 1.0 - (beta_r ** step_num)
                    post_cpu[3] = eps
                    post_cpu[4] = rms_scale
                    post_cpu[5] = wd
                    post_cpu[6] = eff_lr_mat
                    post_sc = slab_entry["post_sc"].copy_(post_cpu, non_blocking=True)
                    post_fn = _get_fused_post_ortho_fn(cfg.use_normuon, wd > 0.0, cfg.use_cautious_wd)
                    p_new = post_fn(ortho_bf16, vr_blk, p_blk, post_sc)
                    torch._foreach_copy_(ps, list(p_new.reshape(bsz, *shape).unbind(0)))
                    for p in ps:
                        handled.add(id(p))
                    continue

                g_stack = torch.stack([p.grad.detach() for p in ps], dim=0)
                if g_stack.dtype != torch.float32:
                    g_stack = g_stack.float()
                if cfg.use_grad_centralization and g_stack.ndim >= 3:
                    if cg > 1 and is_conv_t:
                        v_gc = g_stack.reshape(bsz, cg, shape[0] // cg, shape[1], *shape[2:])
                        gc_dims = (2,) + tuple(range(4, v_gc.ndim))
                        g_stack = (v_gc - v_gc.mean(dim=gc_dims, keepdim=True)).reshape(bsz, *shape)
                    else:
                        gc_dims = ((1,) + tuple(range(3, g_stack.ndim))) if is_conv_t else tuple(range(2, g_stack.ndim))
                        g_stack = g_stack - g_stack.mean(dim=gc_dims, keepdim=True)

                if st_dt == torch.float32:
                    g_unbind = list(g_stack.unbind(0))
                    torch._foreach_lerp_(bufs, g_unbind, 1.0 - beta_m)
                    m_stack = torch.stack(bufs, dim=0)
                else:
                    m_prev_f = torch.stack(bufs, dim=0).float()
                    m_f = m_prev_f.mul_(beta_m).add_(g_stack, alpha=1.0 - beta_m)
                    m_bf16 = m_f.to(dtype=st_dt)
                    torch._foreach_copy_(bufs, list(m_bf16.unbind(0)))
                    m_stack = m_bf16.float()

                m_eff = g_stack.mul(1.0 - beta_m).add(m_stack, alpha=beta_m) if cfg.use_nesterov else m_stack

                if cfg.use_ademamix:
                    w = min(1.0, step_num / max(1, cfg.ademamix_warmup))
                    beta3 = self._effective_beta3(step_num, beta_m)
                    alpha_mix = cfg.ademamix_alpha * w
                    if st_dt == torch.float32:
                        torch._foreach_lerp_(m_slows, list(g_stack.unbind(0)), 1.0 - beta3)
                        slow_stack = torch.stack(m_slows, dim=0)
                    else:
                        sl_prev_f = torch.stack(m_slows, dim=0).float()
                        sl_f = sl_prev_f.mul_(beta3).add_(g_stack, alpha=1.0 - beta3)
                        sl_bf16 = sl_f.to(dtype=st_dt)
                        torch._foreach_copy_(m_slows, list(sl_bf16.unbind(0)))
                        slow_stack = sl_bf16.float()
                    m_eff = self._mix_slow_ema(m_eff, slow_stack, alpha_mix)

                if cg > 1:
                    if is_conv_t:
                        m_blk = (
                            m_eff.reshape(bsz, cg, shape[0] // cg, shape[1], *shape[2:])
                            .transpose(2, 3)
                            .contiguous()
                            .reshape(bsz * cg, d_out_g, -1)
                        )
                    else:
                        m_blk = m_eff.reshape(bsz * cg, d_out_g, -1)
                else:
                    if is_conv_t:
                        m_eff = m_eff.transpose(1, 2).contiguous()
                    m_blk = m_eff.reshape(bsz, d_out_g, -1)

                d_in_g = m_blk.shape[2]
                outs = orthogonalize_batch(
                    list(m_blk.unbind(0)),
                    steps=cfg.ortho_steps,
                    method=cfg.ortho_method,
                    ortho_dtype=cfg.ortho_dtype,
                    eps=eps_o,
                )
                ortho_blk = torch.stack(outs, dim=0).float()  # (bsz * cg, d_out_g, d_in_g)

                if cfg.use_normuon:
                    row_ms = ortho_blk.pow(2).mean(dim=2, keepdim=True)  # (bsz * cg, d_out_g, 1)
                    row_ms_per_p = row_ms.reshape(bsz, *vr_shape)
                    torch._foreach_lerp_(v_rows, list(row_ms_per_p.unbind(0)), 1.0 - beta_r)
                    v_stack = (torch.stack(v_rows, dim=0) / (1.0 - (beta_r ** step_num))).reshape(bsz * cg, d_out_g, 1)
                    norm_before = ortho_blk.flatten(1).norm(dim=1).view(bsz * cg, 1, 1)
                    scaled_blk = ortho_blk / (v_stack.sqrt() + eps)
                    norm_after = scaled_blk.flatten(1).norm(dim=1).view(bsz * cg, 1, 1)
                    ortho_blk = scaled_blk * (norm_before / (norm_after + eps))

                rms_scale = moonlight_rms_scale((d_out_g, d_in_g), target_rms=cfg.target_rms, aspect_mode=cfg.aspect_mode)
                if cg > 1:
                    if is_conv_t:
                        ortho = (
                            ortho_blk.reshape(bsz, cg, d_out_g, shape[0] // cg, *shape[2:])
                            .transpose(2, 3)
                            .contiguous()
                            .reshape(bsz, *shape)
                        )
                    else:
                        ortho = ortho_blk.reshape(bsz, *shape)
                else:
                    if is_conv_t:
                        ortho = ortho_blk.reshape(bsz, shape[1], shape[0], *shape[2:]).transpose(1, 2).contiguous()
                    else:
                        ortho = ortho_blk.reshape(bsz, *shape)

                if wd > 0.0 and cfg.use_cautious_wd:
                    p_stack = torch.stack([p.detach().float() for p in ps], dim=0)
                    u_stack = ortho * rms_scale
                    cwd_mask = (u_stack * p_stack >= 0).to(u_stack.dtype)
                    tot_stack = u_stack + (wd * cwd_mask * p_stack)
                    upd_list = list(tot_stack.unbind(0)) if p_dtype == torch.float32 else [t.to(dtype=p_dtype) for t in tot_stack.unbind(0)]
                    torch._foreach_add_(ps, upd_list, alpha=-eff_lr_mat)
                else:
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - eff_lr_mat * wd)
                    upd_list = list(ortho.unbind(0)) if p_dtype == torch.float32 else [t.to(dtype=p_dtype) for t in ortho.unbind(0)]
                    torch._foreach_add_(ps, upd_list, alpha=-eff_lr_mat * rms_scale)
                for p in ps:
                    handled.add(id(p))

            # 2) Vectorized Diagonal AdamW Buckets (collapses 120+ small bias/gain launches into ~5 kernels!)
            eff_lr_diag = self._effective_role_lr(group, "diagonal", lr_scale)
            beta1, beta2 = group["betas"]
            use_adema_d = cfg.use_ademamix and cfg.diagonal_use_ademamix
            min_mean_c = 1.0 / max(1.0, float(cfg.cautious_max_boost))
            for (step_key, _dev, p_dtype), ps in diag_buckets.items():
                if step_key is not None:
                    step_num = step_key + 1
                else:
                    steps_set = {int(self.state[p].get("step", 0)) for p in ps}
                    if len(steps_set) != 1:
                        continue
                    step_num = next(iter(steps_set)) + 1
                if cfg.use_cautious_update:
                    # Fused segmented flat-slab Cautious-AdamW + CWD on CUDA FP32; otherwise fall back cleanly.
                    if not (_dev.type == "cuda" and p_dtype == torch.float32 and st_dt == torch.float32 and (not use_adema_d)):
                        continue
                    ms_init: List[torch.Tensor] = []
                    vs_init: List[torch.Tensor] = []
                    for p in ps:
                        st = self.state[p]
                        st["step"] = step_num
                        m = st.get("exp_avg")
                        v = st.get("exp_avg_sq")
                        if m is None or m.dtype != torch.float32:
                            m = torch.zeros(p.shape, device=_dev, dtype=torch.float32) if m is None else m.float()
                            st["exp_avg"] = m
                        if v is None:
                            v = torch.zeros(p.shape, device=_dev, dtype=torch.float32)
                            st["exp_avg_sq"] = v
                        ms_init.append(m)
                        vs_init.append(v)
                    dkey = ("diag_seg", id(group), tuple(id(p) for p in ps), _dev)
                    dentry = self._fused_slabs.get(dkey)
                    if dentry is not None:
                        offs = dentry["offs"]
                        m_flat = dentry["m"]
                        v_flat = dentry["v"]
                        aligned = all(
                            ms_init[i].data_ptr() == (m_flat.data_ptr() + offs[i] * 4)
                            and vs_init[i].data_ptr() == (v_flat.data_ptr() + offs[i] * 4)
                            for i in range(len(ps))
                        )
                        if not aligned:
                            dentry = None
                    if dentry is None:
                        sizes = [int(p.numel()) for p in ps]
                        tot_n = sum(sizes)
                        offs = []
                        cur_o = 0
                        for sz in sizes:
                            offs.append(cur_o)
                            cur_o += sz
                        m_flat = torch.cat([m.reshape(-1) for m in ms_init], dim=0).contiguous()
                        v_flat = torch.cat([v.reshape(-1) for v in vs_init], dim=0).contiguous()
                        for i, p in enumerate(ps):
                            o0, o1 = offs[i], offs[i] + sizes[i]
                            self.state[p]["exp_avg"] = m_flat[o0:o1].view(p.shape)
                            self.state[p]["exp_avg_sq"] = v_flat[o0:o1].view(p.shape)
                        seg_ids = torch.repeat_interleave(
                            torch.arange(len(ps), device=_dev, dtype=torch.int64),
                            torch.tensor(sizes, device=_dev, dtype=torch.int64),
                        )
                        dentry = {
                            "m": m_flat,
                            "v": v_flat,
                            "p": torch.empty((tot_n,), device=_dev, dtype=torch.float32),
                            "g": torch.empty((tot_n,), device=_dev, dtype=torch.float32),
                            "seg_ids": seg_ids,
                            "zero_bins": torch.zeros((len(ps),), device=_dev, dtype=torch.float32),
                            "sizes": sizes,
                            "offs": offs,
                            "sc": torch.empty((10,), device=_dev, dtype=torch.float32),
                            "sc_ring": torch.empty((16, 10), dtype=torch.float32, pin_memory=True),
                        }
                        self._fused_slabs[dkey] = dentry
                    torch.cat([p.detach().reshape(-1) for p in ps], dim=0, out=dentry["p"])
                    g_flat_list = [
                        (p.grad.detach() if p.grad.dtype == torch.float32 else p.grad.detach().float()).reshape(-1)
                        for p in ps
                    ]
                    torch.cat(g_flat_list, dim=0, out=dentry["g"])
                    sc_cpu = dentry["sc_ring"][step_num & 15]
                    sc_cpu[0] = beta1
                    sc_cpu[1] = 1.0 - beta1
                    sc_cpu[2] = beta2
                    sc_cpu[3] = 1.0 - beta2
                    sc_cpu[4] = 1.0 - (beta1 ** step_num)
                    sc_cpu[5] = 1.0 - (beta2 ** step_num)
                    sc_cpu[6] = eps
                    sc_cpu[7] = min_mean_c
                    sc_cpu[8] = wd
                    sc_cpu[9] = eff_lr_diag
                    sc_dev = dentry["sc"].copy_(sc_cpu, non_blocking=True)
                    diag_fn = _get_fused_diag_seg_cadamw_fn(True, wd > 0.0, cfg.use_cautious_wd)
                    p_new_flat = diag_fn(
                        dentry["p"], dentry["g"], dentry["m"], dentry["v"],
                        dentry["seg_ids"], dentry["zero_bins"], sc_dev,
                    )
                    torch._foreach_copy_(
                        ps, [sl.view_as(p) for sl, p in zip(p_new_flat.split(dentry["sizes"]), ps)]
                    )
                    for p in ps:
                        handled.add(id(p))
                    continue

                ms: List[torch.Tensor] = []
                m_slows_d: List[torch.Tensor] = []
                vs: List[torch.Tensor] = []
                gs: List[torch.Tensor] = []
                for p in ps:
                    st = self.state[p]
                    st["step"] = step_num
                    m = st.get("exp_avg")
                    v = st.get("exp_avg_sq")
                    if m is None or m.dtype != st_dt:
                        m = torch.zeros(p.shape, device=p.device, dtype=st_dt) if m is None else m.to(dtype=st_dt)
                        st["exp_avg"] = m
                    if v is None:
                        v = torch.zeros(p.shape, device=p.device, dtype=torch.float32)
                        st["exp_avg_sq"] = v
                    if use_adema_d:
                        msl = st.get("m_slow")
                        if msl is None or msl.dtype != st_dt:
                            msl = torch.zeros(p.shape, device=p.device, dtype=st_dt) if msl is None else msl.to(dtype=st_dt)
                            st["m_slow"] = msl
                        m_slows_d.append(msl)
                    ms.append(m)
                    vs.append(v)
                    g = p.grad.detach()
                    gs.append(g if g.dtype == torch.float32 else g.float())

                if st_dt == torch.float32:
                    torch._foreach_mul_(ms, beta1)
                    torch._foreach_add_(ms, gs, alpha=1.0 - beta1)
                    ms_f = ms
                else:
                    ms_f = [m.float().mul_(beta1).add_(g, alpha=1.0 - beta1) for m, g in zip(ms, gs)]
                    torch._foreach_copy_(ms, [mf.to(dtype=st_dt) for mf in ms_f])
                    ms_f = [m.float() for m in ms]

                torch._foreach_mul_(vs, beta2)
                torch._foreach_addcmul_(vs, gs, gs, value=1.0 - beta2)

                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                denom = torch._foreach_sqrt(vs)
                torch._foreach_div_(denom, math.sqrt(bc2))
                torch._foreach_add_(denom, eps)

                if use_adema_d or (wd > 0.0 and cfg.use_cautious_wd):
                    w_d = min(1.0, step_num / max(1, cfg.ademamix_warmup)) if use_adema_d else 0.0
                    beta3_d = self._effective_beta3(step_num, beta1) if use_adema_d else beta1
                    alpha_d = cfg.ademamix_alpha * w_d
                    if use_adema_d:
                        if st_dt == torch.float32:
                            torch._foreach_mul_(m_slows_d, beta3_d)
                            torch._foreach_add_(m_slows_d, gs, alpha=1.0 - beta3_d)
                            sl_d_f = m_slows_d
                        else:
                            sl_d_f = [msl.float().mul_(beta3_d).add_(g, alpha=1.0 - beta3_d) for msl, g in zip(m_slows_d, gs)]
                            torch._foreach_copy_(m_slows_d, [sf.to(dtype=st_dt) for sf in sl_d_f])
                            sl_d_f = [msl.float() for msl in m_slows_d]
                        m_hats = [self._mix_slow_ema(mf / bc1, sf, alpha_d) for mf, sf in zip(ms_f, sl_d_f)]
                    else:
                        m_hats = [mf / bc1 for mf in ms_f]
                    u_list = torch._foreach_div(m_hats, denom)
                    if wd > 0.0 and cfg.use_cautious_wd:
                        tot_d = [
                            (u + wd * (u * p.detach().float() >= 0).to(u.dtype) * p.detach().float()).to(dtype=p_dtype)
                            for u, p in zip(u_list, ps)
                        ]
                        torch._foreach_add_(ps, tot_d, alpha=-eff_lr_diag)
                    else:
                        if wd > 0.0:
                            torch._foreach_mul_(ps, 1.0 - eff_lr_diag * wd)
                        torch._foreach_add_(ps, [u.to(dtype=p_dtype) for u in u_list], alpha=-eff_lr_diag)
                else:
                    if wd > 0.0:
                        torch._foreach_mul_(ps, 1.0 - eff_lr_diag * wd)
                    if p_dtype == torch.float32:
                        torch._foreach_addcdiv_(ps, ms_f, denom, value=-eff_lr_diag / bc1)
                    else:
                        step_list = torch._foreach_div(ms_f, denom)
                        torch._foreach_add_(ps, [s.to(dtype=p_dtype) for s in step_list], alpha=-eff_lr_diag / bc1)
                for p in ps:
                    handled.add(id(p))

            # 3) Fused Compiled Pure AdamW (+ optional CWD) for Large FP32 Embeddings (e.g. tied wte 309MB: 9 eager -> 1 Triton kernel!)
            # Matches lines 953-993 strictly: embeddings never use cautious update masking.
            if emb_fused_list:
                eff_lr_emb = self._effective_role_lr(group, "embedding", lr_scale)
                emb_fn = _get_fused_cadamw_step_fn(False, wd > 0.0, cfg.use_cautious_wd)
                for p in emb_fused_list:
                    st = self.state[p]
                    step_num = int(st.get("step", 0)) + 1
                    st["step"] = step_num
                    m = st.get("exp_avg")
                    v = st.get("exp_avg_sq")
                    if m is None or m.dtype != torch.float32:
                        m = torch.zeros_like(p, dtype=torch.float32) if m is None else m.float()
                        st["exp_avg"] = m
                    if v is None:
                        v = torch.zeros_like(p, dtype=torch.float32)
                        st["exp_avg_sq"] = v
                    ekey = ("emb_sc", id(p), p.device)
                    eentry = self._fused_slabs.get(ekey)
                    if eentry is None:
                        eentry = {
                            "sc": torch.empty((10,), device=p.device, dtype=torch.float32),
                            "sc_ring": torch.empty((16, 10), dtype=torch.float32, pin_memory=True),
                        }
                        self._fused_slabs[ekey] = eentry
                    sc_cpu = eentry["sc_ring"][step_num & 15]
                    sc_cpu[0] = beta1
                    sc_cpu[1] = 1.0 - beta1
                    sc_cpu[2] = beta2
                    sc_cpu[3] = 1.0 - beta2
                    sc_cpu[4] = 1.0 - (beta1 ** step_num)
                    sc_cpu[5] = 1.0 - (beta2 ** step_num)
                    sc_cpu[6] = eps
                    sc_cpu[7] = min_mean_c
                    sc_cpu[8] = wd
                    sc_cpu[9] = eff_lr_emb
                    sc_dev = eentry["sc"].copy_(sc_cpu, non_blocking=True)
                    g_f = p.grad.detach() if p.grad.dtype == torch.float32 else p.grad.detach().float()
                    emb_fn(p.detach(), g_f, m, v, sc_dev)
                    handled.add(id(p))

        return handled

    @torch.no_grad()
    def step(self, closure=None, lr_scale: float = 1.0):  # type: ignore[override]
        if self._in_eval_mode:
            self.train_mode()

        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        handled = self._step_foreach(lr_scale)
        # Check if any active parameters remain for the general path
        has_remaining = any(
            (p.grad is not None and id(p) not in handled)
            for group in self.param_groups
            for p in group["params"]
        )
        if not has_remaining:
            self._update_autopilot_shadow()
            return loss

        orthos_map, states_map = self._precompute_batched_matrix_orthos(commit_inplace=True, skip_ids=handled)
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None or id(p) in handled:
                    continue
                role = self._infer_role(group, p)
                eff_lr = self._effective_role_lr(group, role, lr_scale)
                state = self.state[p]
                pid = id(p)
                total_dir, _ = self._compute_param_step(
                    p, p.grad, group, state, commit_inplace=True,
                    precomputed_ortho=orthos_map.get(pid),
                    precomputed_state=states_map.get(pid),
                )
                self._apply_weight_update(p, total_dir, eff_lr, state)
        self._update_autopilot_shadow()
        return loss
