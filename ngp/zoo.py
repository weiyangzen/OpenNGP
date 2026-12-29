"""NGP W-Zoo: Non-Greedy Multi-Trajectory Weight-Zoo (GRPO-Inspired Delta-W Beam Search) Optimizer.

Core Philosophy (Trading surplus VRAM for non-greedy multi-trajectory global exploration):
1. Maintains a bounded Weight Zoo (`W-Zoo`) stored as shared anchor weights `theta_bar` plus
   per-member delta tensors `{delta_w^(m)}` (optionally BF16) and isolated optimizer/BN states.
2. Expands Top-N survivors into G active trajectories (expand/contract ratio kappa = G / N,
   elastically breathing between `min_zoo_size` and `max_zoo_size`) using randomized multi-scale
   step multipliers across conservative / base / aggressive / deep-jumper log-bands.
3. GRPO Group-Relative Advantage Engine (isomorphic to GRPO's zero-critic group normalization):
   - Computes scale-invariant group-relative advantages A_m = -(L_m - mu_G) / (sigma_G + eps).
   - Drives GRPO-Advantage Model Soup (interior winner recombination) AND GRPO-Direction
     Contrastive Teleportation (d_GRPO = w_winners - w_losers, pushing away from overshooting /
     stalled losers and toward breakthrough winners, strictly elitism-gated on scout_batch).
   - Drives Elastic Pool Sizing: expands rapidly when exploration/GRPO pays off or on plateaus,
     contracts on smooth convex descent.
4. Compute & VRAM Efficiency Modes:
   - `lazy_refresh` (single-GPU full-batch integrity): 100% original batch B0 (ZERO small-batch
     BN/SNR damage!), leader runs 1 backprop/step, optional Copy-on-Write (`cow_opt_state`) +
     pre-screened local refresh (`max_refresh_branches`) enabling aggressive G=8..16 on 1 GPU!
   - `split_batch`: slices large global batch B across G active branches (1.0x FLOPs when
     B/G >= min_branch_batch).
   - `full_batch`: clones full batch B0 to all G branches (exact CRN fairness; 1.0x wall-clock
     on multi-GPU 1-branch-per-GPU parallel beam search).
5. Tolerates brief "subprime" degradation via Delayed Horizon Pruning (every H steps),
   Multi-Generation Subprime Grace, and Max-Min Distance Diversity survivor slots.
"""

from __future__ import annotations

import copy
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class WZooConfig:
    """Configuration for NGP W-Zoo Non-Greedy Multi-Trajectory Beam Optimizer."""

    # Zoo topology: keep `best_n` (N) survivors, expand to G active trajectories (kappa = G / N)
    best_n: int = 2
    max_zoo_size: int = 8
    expand_ratio: Optional[float] = None  # If set, overrides max_zoo_size = round(best_n * expand_ratio)

    # Elastic pool breathing (contract on smooth descent, aggressively expand on plateau / breakthrough)
    elastic_sizing: bool = False
    min_zoo_size: Optional[int] = None
    expand_step: int = 2
    contract_step: int = 1
    contract_patience: int = 2
    plateau_rel_thresh: float = 1e-3
    grpo_expand_adv_thresh: float = 1.65

    # Horizon: run H steps between expand/prune rounds so bold jumpers can cross ridges/saddles
    horizon_steps: int = 8

    # Compute budget mode:
    # - "lazy_refresh": 100% full original batch B0, amortized low backprop, supports CoW + pre-screened refresh
    # - "split_batch": slices large global batch B across G branches (1.0x FLOPs if B/G >= min_branch_batch)
    # - "full_batch": clones full batch B0 to all G branches (ideal for multi-GPU parallel beam search)
    batch_mode: Literal["lazy_refresh", "split_batch", "full_batch"] = "lazy_refresh"
    min_branch_batch: int = 16

    # VRAM & compute scaling knobs for aggressive GRPO-scale group sizes (G=8..16)
    delta_dtype: Optional[torch.dtype] = None  # e.g., torch.bfloat16 halves delta_w VRAM
    cow_opt_state: bool = False  # Lazy Copy-on-Write optimizer state for lazy_refresh exploratory children
    max_refresh_branches: Optional[int] = None  # Pre-screen G branches & refresh only top-K + 1 diverse

    # Randomized multi-scale branching bands (log-uniform multipliers relative to parent's scale)
    scale_bands: Tuple[Tuple[float, float], ...] = (
        (1.6, 3.5),   # Aggressive jump (barrier / flat valley acceleration)
        (0.30, 0.65), # Conservative brake (sharp curvature / convergence annealing)
        (2.8, 5.5),   # Deep barrier jumper
        (0.15, 0.35), # Fine settling annealer
        (1.15, 1.65), # Moderate accelerator
        (0.65, 0.90), # Gentle damper
    )
    exploit_jitter: Tuple[float, float] = (0.92, 1.08)
    scale_min: float = 0.05
    scale_max: float = 12.0

    # Non-greedy subprime tolerance, multi-generation depth grace, & diversity preservation
    keep_diversity_slot: bool = True
    num_diversity_slots: Optional[int] = None  # Defaults to 1 if best_n >= 2 (or max(1, best_n // 3))
    subprime_loss_tol: float = 0.12
    subprime_grace_rounds: int = 1
    catastrophe_loss_tol: float = 0.35

    # GRPO Group-Relative Advantage Model Soup & Contrastive Teleportation
    enable_centroid_soup: bool = True
    use_grpo_soup: bool = True
    grpo_beta: float = 1.5
    grpo_pos_only: bool = True
    soup_temp_factor: float = 0.5  # Used only if use_grpo_soup=False

    enable_grpo_teleport: bool = True
    grpo_eta: float = 0.75
    grpo_max_norm_ratio: float = 2.0

    # Exterior Outer-Extrapolation ("Zoo Nesterov Teleport")
    enable_outer_extrapolation: bool = True
    extrap_gamma: float = 0.75

    # Warmup steps before first Zoo expansion (run single leader during early warmup)
    warmup_steps: int = 0
    fp32_eval: bool = True
    seed: int = 2026

    @classmethod
    def preset(
        cls,
        name: Literal["balanced", "aggressive", "grpo_aggressive", "multi_gpu_beam"],
        **overrides: Any,
    ) -> "WZooConfig":
        if name == "balanced":
            cfg = cls(
                best_n=2,
                min_zoo_size=4,
                max_zoo_size=6,
                elastic_sizing=True,
                horizon_steps=8,
                batch_mode="lazy_refresh",
                cow_opt_state=True,
                subprime_grace_rounds=1,
            )
        elif name == "aggressive":
            cfg = cls(
                best_n=3,
                min_zoo_size=6,
                max_zoo_size=12,
                elastic_sizing=True,
                expand_step=3,
                horizon_steps=6,
                batch_mode="lazy_refresh",
                cow_opt_state=True,
                max_refresh_branches=4,
                scale_bands=((1.8, 4.0), (0.25, 0.55), (3.5, 7.5), (0.12, 0.30), (1.2, 1.8), (0.55, 0.85)),
                subprime_loss_tol=0.18,
                subprime_grace_rounds=2,
                grpo_eta=0.85,
                extrap_gamma=0.85,
            )
        elif name == "grpo_aggressive":
            # Empirically optimal GRPO-scale config from hparam_search_wzoo:
            # Survivor depth N=3 (Leader + Runner-up + Diverse Subprime), ratio kappa=4x..5.3x (G=12..16),
            # ultra-aggressive bands (0.08x..10x), pure GRPO Advantage Soup + GRPO Contrastive Teleport,
            # and CoW + BF16 deltas + pre-screened refresh for low VRAM & fast single-GPU wall-clock.
            cfg = cls(
                best_n=3,
                min_zoo_size=6,
                max_zoo_size=16,
                elastic_sizing=True,
                expand_step=4,
                contract_step=1,
                horizon_steps=6,
                batch_mode="lazy_refresh",
                cow_opt_state=True,
                delta_dtype=torch.bfloat16,
                max_refresh_branches=4,
                scale_bands=((2.0, 5.0), (0.20, 0.50), (4.5, 10.0), (0.08, 0.25), (1.25, 2.0), (0.55, 0.85)),
                subprime_loss_tol=0.20,
                subprime_grace_rounds=2,
                catastrophe_loss_tol=0.45,
                use_grpo_soup=True,
                grpo_beta=1.6,
                enable_grpo_teleport=True,
                grpo_eta=0.85,
                enable_outer_extrapolation=False,
            )
        elif name == "multi_gpu_beam":
            # Multi-GPU 1-branch-per-GPU full_batch parallel beam search (1.0x wall-clock at G=8!)
            cfg = cls(
                best_n=2,
                min_zoo_size=8,
                max_zoo_size=8,
                elastic_sizing=False,
                horizon_steps=8,
                batch_mode="full_batch",
                subprime_loss_tol=0.18,
                subprime_grace_rounds=2,
                use_grpo_soup=True,
                enable_grpo_teleport=True,
                grpo_eta=0.85,
            )
        else:
            raise ValueError(f"Unknown WZoo preset: {name}")
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class _ZooMember:
    member_id: int
    delta_w: List[torch.Tensor]  # delta relative to self.anchor (same order as self._unique_params)
    bn_buffers: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]
    opt_state: Dict[Any, Dict[str, Any]]
    lr_scale: float
    age: int = 0
    origin_rank: int = 0
    grace_left: int = 0
    last_eval_loss: float = float("inf")
    opt_state_shared: bool = False
    is_soup: bool = False
    is_extrap: bool = False
    is_grpo_teleport: bool = False


@dataclass
class WZooTelemetry:
    round_idx: int
    step: int
    active_zoo_size: int
    next_zoo_size: int
    best_loss: float
    worst_survivor_loss: float
    group_loss_mean: float
    group_loss_std: float
    max_grpo_advantage: float
    leader_scale: float
    survivor_scales: List[float]
    subprime_overtake: bool
    soup_won: bool
    extrap_won: bool
    grpo_won: bool
    soup_loss: Optional[float]
    extrap_loss: Optional[float]
    grpo_loss: Optional[float]
    eval_time_s: float


def _default_slice_batch(batch: Any, start: int, end: int) -> Any:
    """Slice common PyTorch batch containers (Tensor, tuple/list of Tensors, dict of Tensors)."""
    if isinstance(batch, torch.Tensor):
        return batch[start:end]
    if isinstance(batch, tuple):
        return tuple(_default_slice_batch(x, start, end) for x in batch)
    if isinstance(batch, list):
        return [_default_slice_batch(x, start, end) for x in batch]
    if isinstance(batch, dict):
        return {k: _default_slice_batch(v, start, end) for k, v in batch.items()}
    return batch


def _default_batch_len(batch: Any) -> int:
    if isinstance(batch, torch.Tensor):
        return int(batch.shape[0])
    if isinstance(batch, (tuple, list)) and batch:
        return _default_batch_len(batch[0])
    if isinstance(batch, dict) and batch:
        return _default_batch_len(next(iter(batch.values())))
    return 0


class NGPWZoo:
    """Multi-trajectory Non-Greedy Weight-Zoo controller over any base PyTorch/NGP optimizer."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        config: Optional[WZooConfig] = None,
        grad_clip_norm: Optional[float] = None,
        batch_slicer: Optional[Callable[[Any, int, int], Any]] = None,
        batch_len_fn: Optional[Callable[[Any], int]] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.cfg = copy.deepcopy(config) if config is not None else WZooConfig()
        self.grad_clip_norm = grad_clip_norm
        self._slice_batch = batch_slicer or _default_slice_batch
        self._batch_len = batch_len_fn or _default_batch_len

        if self.cfg.expand_ratio is not None:
            self.cfg.max_zoo_size = max(
                self.cfg.best_n + 1, int(round(self.cfg.best_n * self.cfg.expand_ratio))
            )
        if self.cfg.best_n < 1 or self.cfg.max_zoo_size < self.cfg.best_n:
            raise ValueError("Require 1 <= best_n <= max_zoo_size")

        if self.cfg.min_zoo_size is None:
            self.cfg.min_zoo_size = (
                max(self.cfg.best_n + 1, self.cfg.max_zoo_size // 2)
                if self.cfg.elastic_sizing
                else self.cfg.max_zoo_size
            )
        self.cfg.min_zoo_size = max(self.cfg.best_n, min(self.cfg.min_zoo_size, self.cfg.max_zoo_size))
        self.curr_zoo_size: int = (
            self.cfg.min_zoo_size if self.cfg.elastic_sizing else self.cfg.max_zoo_size
        )

        # Deduplicated parameter list (preserves tied weights cleanly)
        self._unique_params: List[torch.nn.Parameter] = []
        seen: set[int] = set()
        for pg in self.optimizer.param_groups:
            for p in pg["params"]:
                if p.data_ptr() not in seen:
                    seen.add(p.data_ptr())
                    self._unique_params.append(p)

        self._bn_modules: List[nn.Module] = [
            mod for mod in self.model.modules()
            if isinstance(mod, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
        ]

        # Shared anchor weights theta_bar
        self.anchor: List[torch.Tensor] = [p.detach().clone() for p in self._unique_params]
        self._rng = torch.Generator().manual_seed(self.cfg.seed)
        self._next_id = 0

        # Initialize Zoo with 1 root survivor (expands after warmup_steps)
        root = _ZooMember(
            member_id=self._alloc_id(),
            delta_w=[self._zeros_delta(p) for p in self._unique_params],
            bn_buffers=self._snapshot_bn(),
            opt_state=self._clone_opt_state(),
            lr_scale=1.0,
            age=0,
            origin_rank=0,
            opt_state_shared=False,
        )
        self.pool: List[_ZooMember] = [root]
        self.expanded: bool = False

        self.step_count: int = 0
        self.round_count: int = 0
        self.subprime_overtakes: int = 0
        self.soup_wins: int = 0
        self.extrap_wins: int = 0
        self.grpo_wins: int = 0
        self.total_backprop_calls: int = 0
        self.total_forward_eval_calls: int = 0
        self._prev_best_loss: Optional[float] = None
        self._consec_exploit_wins: int = 0
        self.total_eval_time_s: float = 0.0
        self.peak_state_bytes: int = self.state_bytes()
        self.history: List[WZooTelemetry] = []

    def _alloc_id(self) -> int:
        mid = self._next_id
        self._next_id += 1
        return mid

    def _zeros_delta(self, ref_param: torch.Tensor) -> torch.Tensor:
        dt = self.cfg.delta_dtype if self.cfg.delta_dtype is not None else ref_param.dtype
        return torch.zeros(ref_param.shape, dtype=dt, device=ref_param.device)

    @torch.no_grad()
    def _snapshot_bn(self) -> List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]:
        snaps = []
        for mod in self._bn_modules:
            rm = mod.running_mean.detach().clone() if mod.running_mean is not None else None
            rv = mod.running_var.detach().clone() if mod.running_var is not None else None
            nbt = mod.num_batches_tracked.detach().clone() if mod.num_batches_tracked is not None else None
            snaps.append((rm, rv, nbt))
        return snaps

    @torch.no_grad()
    def _restore_bn(self, snaps: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]) -> None:
        for mod, (rm, rv, nbt) in zip(self._bn_modules, snaps):
            if rm is not None and mod.running_mean is not None:
                mod.running_mean.copy_(rm)
            if rv is not None and mod.running_var is not None:
                mod.running_var.copy_(rv)
            if nbt is not None and mod.num_batches_tracked is not None:
                mod.num_batches_tracked.copy_(nbt)

    def _clone_bn(
        self, snaps: List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]
    ) -> List[Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]]:
        return [
            (
                rm.clone() if rm is not None else None,
                rv.clone() if rv is not None else None,
                nbt.clone() if nbt is not None else None,
            )
            for rm, rv, nbt in snaps
        ]

    def _clone_opt_state(self, src_state: Optional[Dict[Any, Dict[str, Any]]] = None) -> Dict[Any, Dict[str, Any]]:
        """Deep-clone raw optimizer.state dict (called ONLY at H-step expand / CoW materialize boundaries)."""
        src = self.optimizer.state if src_state is None else src_state
        cloned: Dict[Any, Dict[str, Any]] = defaultdict(dict)
        for p_key, st in src.items():
            cloned[p_key] = {
                sk: (sv.detach().clone() if isinstance(sv, torch.Tensor) else copy.deepcopy(sv))
                for sk, sv in st.items()
            }
        return cloned

    def _swap_opt_state(self, member_state: Dict[Any, Dict[str, Any]]) -> None:
        """O(1) zero-copy pointer swap of optimizer state (eliminates per-step state_dict copy overhead!)."""
        if not isinstance(member_state, defaultdict):
            d: Dict[Any, Dict[str, Any]] = defaultdict(dict)
            d.update(member_state)
            member_state = d
        self.optimizer.state = member_state

    @torch.no_grad()
    def _load_member_weights(self, member: _ZooMember) -> None:
        for p, a, dw in zip(self._unique_params, self.anchor, member.delta_w):
            if dw.dtype == a.dtype:
                p.copy_(a).add_(dw)
            else:
                p.copy_(a).add_(dw.to(a.dtype))
        self._restore_bn(member.bn_buffers)

    @torch.no_grad()
    def _save_member_weights(self, member: _ZooMember) -> None:
        for p, a, dw in zip(self._unique_params, self.anchor, member.delta_w):
            diff = p.detach() - a
            if dw.dtype == diff.dtype:
                dw.copy_(diff)
            else:
                dw.copy_(diff.to(dw.dtype))
        member.bn_buffers = self._snapshot_bn()

    def _sample_log_uniform(self, lo: float, hi: float) -> float:
        u = float(torch.rand(1, generator=self._rng).item())
        return math.exp(math.log(lo) + u * (math.log(hi) - math.log(lo)))

    def _record_peak_vram(self) -> None:
        cur = self.state_bytes()
        if cur > self.peak_state_bytes:
            self.peak_state_bytes = cur

    @torch.no_grad()
    def _expand_zoo(self) -> None:
        """Expand surviving Top-N parents into `target_size` (G) randomized multi-scale branches."""
        parents = self.pool[: self.cfg.best_n]
        new_pool: List[_ZooMember] = []

        # Keep each survivor with a slight exploit jitter on its own learned scale
        for rank, parent in enumerate(parents):
            jit = self._sample_log_uniform(*self.cfg.exploit_jitter)
            new_scale = parent.lr_scale if rank == 0 else max(
                self.cfg.scale_min, min(self.cfg.scale_max, parent.lr_scale * jit)
            )
            parent.lr_scale = new_scale
            parent.origin_rank = rank
            parent.opt_state_shared = False
            new_pool.append(parent)

        target_size = self.curr_zoo_size if self.cfg.elastic_sizing else self.cfg.max_zoo_size
        use_cow = self.cfg.cow_opt_state and (self.cfg.batch_mode == "lazy_refresh")
        n_parents = len(parents)
        n_bands = len(self.cfg.scale_bands)
        # Interleave expanding (geo-mean >= 1) and shrinking (geo-mean < 1) bands so even
        # compact zoos (target_size - best_n == 2) ALWAYS sample both directions regardless
        # of user band ordering (prevents monotonic-shrink starvation).
        exp_bands = [b for b in self.cfg.scale_bands if math.sqrt(max(b[0] * b[1], 1e-12)) >= 1.0]
        shr_bands = [b for b in self.cfg.scale_bands if math.sqrt(max(b[0] * b[1], 1e-12)) < 1.0]
        ordered_bands: List[Tuple[float, float]] = []
        if exp_bands and shr_bands:
            for i in range(max(len(exp_bands), len(shr_bands))):
                if i < len(exp_bands):
                    ordered_bands.append(exp_bands[i])
                if i < len(shr_bands):
                    ordered_bands.append(shr_bands[i])
        else:
            ordered_bands = list(self.cfg.scale_bands)
        n_ord = len(ordered_bands)
        per_parent_band = [0 for _ in range(n_parents)]
        parent_idx = 0
        while len(new_pool) < target_size:
            p_slot = parent_idx % n_parents
            parent = parents[p_slot]
            b_idx = (per_parent_band[p_slot] + p_slot) % n_ord
            per_parent_band[p_slot] += 1
            lo, hi = ordered_bands[b_idx]
            mult = self._sample_log_uniform(lo, hi)
            child_scale = max(self.cfg.scale_min, min(self.cfg.scale_max, parent.lr_scale * mult))

            if use_cow:
                child_state = parent.opt_state
                is_shared = True
            else:
                child_state = self._clone_opt_state(parent.opt_state)
                is_shared = False

            child = _ZooMember(
                member_id=self._alloc_id(),
                delta_w=[dw.clone() for dw in parent.delta_w],
                bn_buffers=self._clone_bn(parent.bn_buffers),
                opt_state=child_state,
                lr_scale=child_scale,
                age=0,
                origin_rank=parent.origin_rank if parent.origin_rank >= 1 else (1 if mult > 1.3 or mult < 0.7 else 0),
                grace_left=self.cfg.subprime_grace_rounds if (mult > 1.5 or mult < 0.6) else 0,
                opt_state_shared=is_shared,
            )
            new_pool.append(child)
            parent_idx += 1

        self.pool = new_pool
        self.expanded = True
        self._record_peak_vram()

    def _step_single_member(self, member: _ZooMember, batch: Any) -> float:
        """Load member weights + O(1) swap state, run 1 forward/backward/step at `lr * member.lr_scale`."""
        # Copy-on-Write protection: materialize an independent optimizer state before mutating
        if member.opt_state_shared:
            member.opt_state = self._clone_opt_state(member.opt_state)
            member.opt_state_shared = False

        self._load_member_weights(member)
        self._swap_opt_state(member.opt_state)

        self.optimizer.zero_grad(set_to_none=True)
        loss = self.loss_fn(self.model, batch)
        loss_val = float(loss.detach().float().item())
        if math.isfinite(loss_val):
            loss.backward()
            self.total_backprop_calls += 1
            if self.grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(self._unique_params, self.grad_clip_norm)

            old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
            for pg, lr in zip(self.optimizer.param_groups, old_lrs):
                pg["lr"] = lr * member.lr_scale
            try:
                self.optimizer.step()
            finally:
                for pg, lr in zip(self.optimizer.param_groups, old_lrs):
                    pg["lr"] = lr

            self._save_member_weights(member)
            member.opt_state = self.optimizer.state  # O(1) pointer keep (zero copy!)
            member.age += 1
        return loss_val

    @torch.no_grad()
    def _eval_member_loss(self, member: _ZooMember, eval_batch: Any) -> float:
        self._load_member_weights(member)
        was_training = self.model.training
        self.model.eval()
        try:
            out = self.loss_fn(self.model, eval_batch)
            self.total_forward_eval_calls += 1
            val = float(out.detach().float().item()) if self.cfg.fp32_eval else float(out.detach().item())
            return val if math.isfinite(val) else float("inf")
        finally:
            if was_training:
                self.model.train()

    @staticmethod
    def _compute_grpo_advantages(
        finite: List[Tuple[float, _ZooMember]],
    ) -> Tuple[List[float], float, float]:
        """Compute GRPO Group-Relative Standardized Advantages: A_m = -(L_m - mu_G) / (sigma_G + eps)."""
        if not finite:
            return [], float("inf"), 0.0
        losses = torch.tensor([lv for lv, _ in finite], dtype=torch.float32)
        mu = float(losses.mean().item())
        sigma = float(losses.std(unbiased=False).item()) if len(finite) > 1 else 0.0
        if sigma < 1e-12:
            return [0.0 for _ in finite], mu, 0.0
        advs = [-(lv - mu) / (sigma + 1e-8) for lv, _ in finite]
        return advs, mu, sigma

    @torch.no_grad()
    def _build_soup_candidate(
        self,
        finite: List[Tuple[float, _ZooMember]],
        advs: List[float],
    ) -> Optional[_ZooMember]:
        """Build a GRPO-Advantage-weighted (or loss-Softmax) Model Soup Centroid candidate."""
        if len(finite) < 2:
            return None
        leader = finite[0][1]

        if self.cfg.use_grpo_soup:
            if self.cfg.grpo_pos_only:
                chosen = [(a, m) for a, (_, m) in zip(advs, finite) if a > 0.0]
                if len(chosen) < 2:
                    chosen = [(advs[i], finite[i][1]) for i in range(min(2, len(finite)))]
            else:
                k = max(2, min(len(finite), self.cfg.best_n + 2))
                chosen = [(advs[i], finite[i][1]) for i in range(k)]
            a_tensor = torch.tensor([a for a, _ in chosen], dtype=torch.float32)
            weights = torch.softmax(self.cfg.grpo_beta * a_tensor, dim=0).tolist()
            members = [m for _, m in chosen]
        else:
            top_k = finite[: max(2, min(len(finite), self.cfg.best_n + 1))]
            losses = torch.tensor([lv for lv, _ in top_k], dtype=torch.float32)
            std = float(losses.std().item()) if len(top_k) > 1 else 0.0
            tau = max(1e-4, std * self.cfg.soup_temp_factor)
            weights = torch.softmax(-(losses - losses.min()) / tau, dim=0).tolist()
            members = [m for _, m in top_k]

        soup_dw: List[torch.Tensor] = []
        for idx, ref_dw in enumerate(leader.delta_w):
            acc = torch.zeros_like(ref_dw, dtype=torch.float32)
            for w, m in zip(weights, members):
                acc.add_(m.delta_w[idx].float(), alpha=w)
            soup_dw.append(acc.to(ref_dw.dtype))

        log_scale = sum(w * math.log(max(m.lr_scale, 1e-6)) for w, m in zip(weights, members))
        soup_scale = max(self.cfg.scale_min, min(self.cfg.scale_max, math.exp(log_scale)))
        return _ZooMember(
            member_id=self._alloc_id(),
            delta_w=soup_dw,
            bn_buffers=self._clone_bn(leader.bn_buffers),
            opt_state=leader.opt_state,
            lr_scale=soup_scale,
            age=leader.age,
            origin_rank=-1,
            opt_state_shared=True,
            is_soup=True,
        )

    @torch.no_grad()
    def _build_grpo_teleport_candidate(
        self,
        finite: List[Tuple[float, _ZooMember]],
        advs: List[float],
        sigma_g: float,
    ) -> Optional[_ZooMember]:
        """Build a GRPO-Direction Contrastive Teleport candidate:
            d_GRPO = E_{A>0}[delta_w] - E_{A<0}[delta_w]
            delta_teleport = E_{A>0}[delta_w] + eta_grpo * clip(d_GRPO)
        Pushes AWAY from negative-advantage losers (overshooting or stalled branches) and TOWARD
        positive-advantage winners in weight space AND log-scale space!
        """
        if len(finite) < 3 or sigma_g < 1e-10:
            return None
        pos = [(a, m) for a, (_, m) in zip(advs, finite) if a > 0.0]
        neg = [(a, m) for a, (_, m) in zip(advs, finite) if a < 0.0]
        if not pos or not neg:
            return None

        w_pos = torch.softmax(
            self.cfg.grpo_beta * torch.tensor([a for a, _ in pos], dtype=torch.float32), dim=0
        ).tolist()
        w_neg = torch.softmax(
            self.cfg.grpo_beta * torch.tensor([-a for a, _ in neg], dtype=torch.float32), dim=0
        ).tolist()

        leader = finite[0][1]
        pos_dws: List[torch.Tensor] = []
        dir_dws: List[torch.Tensor] = []
        leader_sq = 0.0
        dir_sq = 0.0

        for idx, ref_dw in enumerate(leader.delta_w):
            p_cent = torch.zeros_like(ref_dw, dtype=torch.float32)
            for w, (_, m) in zip(w_pos, pos):
                p_cent.add_(m.delta_w[idx].float(), alpha=w)
            n_cent = torch.zeros_like(ref_dw, dtype=torch.float32)
            for w, (_, m) in zip(w_neg, neg):
                n_cent.add_(m.delta_w[idx].float(), alpha=w)
            d_vec = p_cent - n_cent
            pos_dws.append(p_cent)
            dir_dws.append(d_vec)
            l_norm = float(ref_dw.float().norm().item())
            d_norm = float(d_vec.norm().item())
            leader_sq += l_norm * l_norm
            dir_sq += d_norm * d_norm

        if dir_sq <= 1e-16:
            return None

        r_leader = math.sqrt(leader_sq)
        r_dir = math.sqrt(dir_sq)
        max_dir = self.cfg.grpo_max_norm_ratio * max(r_leader, 1e-6)
        clip_mult = min(1.0, max_dir / max(r_dir, 1e-12))
        step_alpha = self.cfg.grpo_eta * clip_mult

        tele_dw = [
            (pc + step_alpha * dv).to(ref_dw.dtype)
            for pc, dv, ref_dw in zip(pos_dws, dir_dws, leader.delta_w)
        ]

        log_s_pos = sum(w * math.log(max(m.lr_scale, 1e-6)) for w, (_, m) in zip(w_pos, pos))
        log_s_neg = sum(w * math.log(max(m.lr_scale, 1e-6)) for w, (_, m) in zip(w_neg, neg))
        log_delta = max(-0.7, min(0.7, log_s_pos - log_s_neg))
        tele_scale = max(
            self.cfg.scale_min,
            min(self.cfg.scale_max, math.exp(log_s_pos + 0.35 * self.cfg.grpo_eta * log_delta)),
        )

        return _ZooMember(
            member_id=self._alloc_id(),
            delta_w=tele_dw,
            bn_buffers=self._clone_bn(leader.bn_buffers),
            opt_state=leader.opt_state,
            lr_scale=tele_scale,
            age=leader.age,
            origin_rank=-3,
            opt_state_shared=True,
            is_grpo_teleport=True,
        )

    @torch.no_grad()
    def _build_extrap_candidate(self, leader: _ZooMember) -> _ZooMember:
        """Build Zoo Outer-Extrapolation (Nesterov-of-Zoo) candidate: theta_best + gamma * (theta_best - anchor)."""
        gamma = self.cfg.extrap_gamma
        ext_dw = [dw.float().mul(1.0 + gamma).to(dw.dtype) for dw in leader.delta_w]
        return _ZooMember(
            member_id=self._alloc_id(),
            delta_w=ext_dw,
            bn_buffers=self._clone_bn(leader.bn_buffers),
            opt_state=leader.opt_state,
            lr_scale=leader.lr_scale,
            age=leader.age,
            origin_rank=-2,
            opt_state_shared=True,
            is_extrap=True,
        )

    @torch.no_grad()
    def _delta_distance(self, a: _ZooMember, b: _ZooMember) -> float:
        sq = 0.0
        for da, db in zip(a.delta_w, b.delta_w):
            diff = (da.float() - db.float()).norm().item()
            sq += diff * diff
        return math.sqrt(sq)

    @torch.no_grad()
    def _prune_and_reanchor(self, scout_batch: Any) -> WZooTelemetry:
        """Score all G Zoo branches + GRPO Soup + GRPO Teleport + Outer Extrap; select non-greedy Top-N."""
        t0 = time.perf_counter()
        self._record_peak_vram()
        active_size = len(self.pool)
        scored: List[Tuple[float, _ZooMember]] = []
        for m in self.pool:
            lv = self._eval_member_loss(m, scout_batch)
            m.last_eval_loss = lv
            scored.append((lv, m))
        scored.sort(key=lambda pair: pair[0])

        pre_best_loss = scored[0][0]
        pre_leader = scored[0][1]

        # Compute GRPO Group-Relative Advantages across all finite real trajectories
        finite_base = [(lv, m) for lv, m in scored if math.isfinite(lv)]
        advs, mu_g, sigma_g = self._compute_grpo_advantages(finite_base)
        max_adv = max(advs) if advs else 0.0

        # 1) GRPO-Advantage Model Soup (interior winner centroid)
        soup_loss: Optional[float] = None
        soup_won = False
        if self.cfg.enable_centroid_soup:
            soup = self._build_soup_candidate(finite_base, advs)
            if soup is not None:
                sl = self._eval_member_loss(soup, scout_batch)
                soup.last_eval_loss = sl
                soup_loss = sl
                if sl < pre_best_loss:
                    soup_won = True
                scored.append((sl, soup))

        # 2) GRPO-Direction Contrastive Teleport (push away from losers, toward winners)
        grpo_loss: Optional[float] = None
        grpo_won = False
        if self.cfg.enable_grpo_teleport:
            tele = self._build_grpo_teleport_candidate(finite_base, advs, sigma_g)
            if tele is not None:
                gl = self._eval_member_loss(tele, scout_batch)
                tele.last_eval_loss = gl
                grpo_loss = gl
                scored.append((gl, tele))

        # 3) Outer Extrapolation (Zoo Nesterov along leader delta)
        extrap_loss: Optional[float] = None
        extrap_won = False
        if self.cfg.enable_outer_extrapolation and math.isfinite(pre_best_loss):
            extrap = self._build_extrap_candidate(pre_leader)
            el = self._eval_member_loss(extrap, scout_batch)
            extrap.last_eval_loss = el
            extrap_loss = el
            scored.append((el, extrap))

        scored.sort(key=lambda pair: pair[0])
        eval_time_s = time.perf_counter() - t0
        self.total_eval_time_s += eval_time_s

        # Determine true overall winner flags
        best_loss, leader = scored[0]
        if leader.is_soup:
            soup_won = True
            self.soup_wins += 1
        elif leader.is_grpo_teleport:
            grpo_won = True
            self.grpo_wins += 1
        elif leader.is_extrap:
            extrap_won = True
            self.extrap_wins += 1
        else:
            soup_won = False

        # Select Top-N survivors with Non-Greedy Subprime Diversity & Multi-Generation Grace Protection
        survivors: List[_ZooMember] = [leader]
        subprime_overtake = (leader.origin_rank >= 1)
        if subprime_overtake:
            self.subprime_overtakes += 1

        remaining = scored[1:]
        if self.cfg.keep_diversity_slot and self.cfg.best_n >= 2:
            n_div = (
                self.cfg.num_diversity_slots
                if self.cfg.num_diversity_slots is not None
                else max(1, self.cfg.best_n // 3)
            )
            n_div = min(n_div, self.cfg.best_n - 1)
        else:
            n_div = 0

        need_greedy = self.cfg.best_n - 1 - n_div
        for _, m in remaining[: max(0, need_greedy)]:
            survivors.append(m)
        remaining = remaining[max(0, need_greedy) :]

        # Max-min distance subprime diversity selection
        tol_limit = best_loss + self.cfg.subprime_loss_tol * max(1.0, abs(best_loss))
        cat_limit = best_loss + self.cfg.catastrophe_loss_tol * max(1.0, abs(best_loss))
        while len(survivors) < self.cfg.best_n and remaining:
            eligible = [
                (lv, m) for lv, m in remaining
                if math.isfinite(lv) and (lv <= tol_limit or (m.grace_left > 0 and lv <= cat_limit))
            ]
            if not eligible:
                eligible = remaining[:1]
            # Pick candidate maximizing minimum distance to already-selected survivors
            diverse_pair = max(
                eligible,
                key=lambda pair: min(self._delta_distance(s, pair[1]) for s in survivors),
            )
            diverse_pick = diverse_pair[1]
            diverse_pick.grace_left = max(0, diverse_pick.grace_left - 1)
            survivors.append(diverse_pick)
            remaining = [(lv, m) for lv, m in remaining if m.member_id != diverse_pick.member_id]

        # Ensure every survivor owns a strictly independent optimizer state (materialize CoW clones)
        seen_state_ids: set[int] = set()
        for s in survivors:
            sid = id(s.opt_state)
            if s.opt_state_shared or sid in seen_state_ids:
                s.opt_state = self._clone_opt_state(s.opt_state)
            s.opt_state_shared = False
            seen_state_ids.add(id(s.opt_state))

        # Elastic pool expand/contract regulation driven by exploration payoff + GRPO advantage spread
        if self.cfg.elastic_sizing:
            is_plateau = (
                self._prev_best_loss is not None
                and math.isfinite(best_loss)
                and (self._prev_best_loss - best_loss)
                < self.cfg.plateau_rel_thresh * max(1.0, abs(self._prev_best_loss))
            )
            high_grpo_signal = (max_adv >= self.cfg.grpo_expand_adv_thresh and sigma_g > 1e-6)
            if subprime_overtake or grpo_won or extrap_won or is_plateau or high_grpo_signal:
                self.curr_zoo_size = min(self.cfg.max_zoo_size, self.curr_zoo_size + self.cfg.expand_step)
                self._consec_exploit_wins = 0
            else:
                self._consec_exploit_wins += 1
                if self._consec_exploit_wins >= self.cfg.contract_patience:
                    self.curr_zoo_size = max(
                        self.cfg.min_zoo_size or self.cfg.best_n,
                        self.curr_zoo_size - self.cfg.contract_step,
                    )
                    self._consec_exploit_wins = 0
        self._prev_best_loss = best_loss

        # Re-anchor theta_bar <- leader so leader.delta_w == 0 (zero numerical drift)
        new_anchor = [
            a + (dw if dw.dtype == a.dtype else dw.to(a.dtype))
            for a, dw in zip(self.anchor, leader.delta_w)
        ]
        for s in survivors:
            for i in range(len(self.anchor)):
                old_dw = s.delta_w[i]
                full_w = self.anchor[i] + (old_dw if old_dw.dtype == self.anchor[i].dtype else old_dw.to(self.anchor[i].dtype))
                new_dw = full_w - new_anchor[i]
                s.delta_w[i] = new_dw if old_dw.dtype == new_dw.dtype else new_dw.to(old_dw.dtype)
        self.anchor = new_anchor
        self.pool = survivors
        self.expanded = False
        self.round_count += 1

        self._load_member_weights(leader)
        self._swap_opt_state(leader.opt_state)

        telem = WZooTelemetry(
            round_idx=self.round_count,
            step=self.step_count,
            active_zoo_size=active_size,
            next_zoo_size=self.curr_zoo_size if self.cfg.elastic_sizing else self.cfg.max_zoo_size,
            best_loss=best_loss,
            worst_survivor_loss=max(m.last_eval_loss for m in survivors),
            group_loss_mean=mu_g,
            group_loss_std=sigma_g,
            max_grpo_advantage=max_adv,
            leader_scale=leader.lr_scale,
            survivor_scales=[round(m.lr_scale, 3) for m in survivors],
            subprime_overtake=subprime_overtake,
            soup_won=soup_won,
            extrap_won=extrap_won,
            grpo_won=grpo_won,
            soup_loss=soup_loss,
            extrap_loss=extrap_loss,
            grpo_loss=grpo_loss,
            eval_time_s=eval_time_s,
        )
        self.history.append(telem)
        return telem

    def _select_refresh_members(self, train_batch: Any) -> List[_ZooMember]:
        """In lazy_refresh mode with large G, optionally forward pre-screen G branches and refresh
        only Top-(K-1) + 1 most distant diverse subprime branch to keep wall-clock & CoW VRAM small."""
        non_leaders = self.pool[1:]
        k = self.cfg.max_refresh_branches
        if k is None or len(non_leaders) <= k:
            return non_leaders

        leader = self.pool[0]
        screened: List[Tuple[float, _ZooMember]] = []
        for m in non_leaders:
            lv = self._eval_member_loss(m, train_batch)
            screened.append((lv, m))
        screened.sort(key=lambda pair: pair[0])

        chosen: List[_ZooMember] = [m for _, m in screened[: max(1, k - 1)]]
        rest = [(lv, m) for lv, m in screened[max(1, k - 1) :] if math.isfinite(lv)]
        if rest and len(chosen) < k:
            # Add 1 most distant finite subprime jumper so ridge jumpers still get local far-side grads!
            diverse = max(rest, key=lambda pair: self._delta_distance(leader, pair[1]))[1]
            chosen.append(diverse)
        return chosen

    def _step_lazy_refresh(self, train_batch: Any, scout_batch: Optional[Any]) -> Tuple[float, Optional[WZooTelemetry]]:
        """Single-GPU optimal W-Zoo: 100% full original batch B0, amortized low backprop."""
        post_warmup = self.step_count - self.cfg.warmup_steps
        step_in_round = (post_warmup - 1) % self.cfg.horizon_steps  # 0 .. H-1

        # Step 1: Advance Leader on full B0 and capture its unit-scale parameter displacement
        leader = self.pool[0]
        prev_leader_dw = [dw.float().clone() for dw in leader.delta_w]
        leader_loss = self._step_single_member(leader, train_batch)
        inv_scale = 1.0 / max(leader.lr_scale, 1e-8)
        leader_step_disp = [
            (new_dw.float() - old_dw).mul_(inv_scale)
            for new_dw, old_dw in zip(leader.delta_w, prev_leader_dw)
        ]

        losses = [leader_loss]
        is_refresh_step = (step_in_round == self.cfg.horizon_steps - 1)

        if is_refresh_step:
            to_refresh = self._select_refresh_members(train_batch)
            refreshed_ids = {m.member_id for m in to_refresh}
            # Non-refreshed members still get zero-backprop multi-scale propagation + fresh BN stats
            with torch.no_grad():
                for member in self.pool[1:]:
                    if member.member_id not in refreshed_ids:
                        for dw, disp in zip(member.delta_w, leader_step_disp):
                            if dw.dtype == disp.dtype:
                                dw.add_(disp, alpha=member.lr_scale)
                            else:
                                dw.copy_((dw.float() + disp * member.lr_scale).to(dw.dtype))
                        if self._bn_modules:
                            member.bn_buffers = self._clone_bn(leader.bn_buffers)
                        member.age += 1
            for member in to_refresh:
                losses.append(self._step_single_member(member, train_batch))
            self._record_peak_vram()
        else:
            with torch.no_grad():
                for member in self.pool[1:]:
                    for dw, disp in zip(member.delta_w, leader_step_disp):
                        if dw.dtype == disp.dtype:
                            dw.add_(disp, alpha=member.lr_scale)
                        else:
                            dw.copy_((dw.float() + disp * member.lr_scale).to(dw.dtype))
                    member.age += 1

        telem: Optional[WZooTelemetry] = None
        if post_warmup % self.cfg.horizon_steps == 0:
            eval_batch = scout_batch if scout_batch is not None else train_batch
            telem = self._prune_and_reanchor(eval_batch)
        else:
            self._load_member_weights(self.pool[0])

        return sum(losses) / max(1, len(losses)), telem

    def step(self, train_batch: Any, scout_batch: Optional[Any] = None) -> Tuple[float, Optional[WZooTelemetry]]:
        """Execute one full NGP W-Zoo step (encapsulates forward, backward, and Zoo update)."""
        self.step_count += 1

        # Warmup phase: advance single root leader on full batch
        if self.step_count <= self.cfg.warmup_steps:
            loss_val = self._step_single_member(self.pool[0], train_batch)
            self._record_peak_vram()
            return loss_val, None

        # Expand Zoo at start of each horizon round
        if not self.expanded:
            self._expand_zoo()

        if self.cfg.batch_mode == "lazy_refresh":
            return self._step_lazy_refresh(train_batch, scout_batch)

        m_size = len(self.pool)
        losses: List[float] = []

        if self.cfg.batch_mode == "split_batch":
            bsz = self._batch_len(train_batch)
            if bsz >= m_size * max(1, self.cfg.min_branch_batch):
                chunk = bsz // m_size
                for idx, member in enumerate(self.pool):
                    st = idx * chunk
                    ed = bsz if idx == m_size - 1 else (idx + 1) * chunk
                    sub_batch = self._slice_batch(train_batch, st, ed)
                    losses.append(self._step_single_member(member, sub_batch))
            elif bsz >= self.cfg.min_branch_batch:
                win = min(bsz, max(self.cfg.min_branch_batch, bsz // max(1, m_size // 2)))
                stride = max(1, (bsz - win) // max(1, m_size - 1))
                for idx, member in enumerate(self.pool):
                    st = min(bsz - win, idx * stride)
                    sub_batch = self._slice_batch(train_batch, st, st + win)
                    losses.append(self._step_single_member(member, sub_batch))
            else:
                for member in self.pool:
                    losses.append(self._step_single_member(member, train_batch))
        else:
            for member in self.pool:
                losses.append(self._step_single_member(member, train_batch))

        self._record_peak_vram()
        post_warmup = self.step_count - self.cfg.warmup_steps
        telem: Optional[WZooTelemetry] = None
        if post_warmup % self.cfg.horizon_steps == 0:
            eval_batch = scout_batch if scout_batch is not None else train_batch
            telem = self._prune_and_reanchor(eval_batch)
        else:
            self._load_member_weights(self.pool[0])

        return sum(losses) / max(1, len(losses)), telem

    def vram_breakdown(self) -> Dict[str, int]:
        """Exact deduplicated VRAM byte breakdown (anchor, deltas, unique optimizer states)."""
        anchor_bytes = sum(a.numel() * a.element_size() for a in self.anchor)
        delta_bytes = sum(dw.numel() * dw.element_size() for m in self.pool for dw in m.delta_w)
        seen_state_ids: set[int] = set()
        seen_ptrs: set[Tuple[int, int]] = set()
        opt_bytes = 0
        for m in self.pool:
            sid = id(m.opt_state)
            if sid in seen_state_ids:
                continue
            seen_state_ids.add(sid)
            for st in m.opt_state.values():
                if isinstance(st, dict):
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            key = (v.data_ptr(), v.numel() * v.element_size())
                            if key not in seen_ptrs:
                                seen_ptrs.add(key)
                                opt_bytes += key[1]
        return {
            "anchor_bytes": anchor_bytes,
            "delta_bytes": delta_bytes,
            "opt_state_bytes": opt_bytes,
            "total_bytes": anchor_bytes + delta_bytes + opt_bytes,
            "unique_opt_states": len(seen_state_ids),
            "active_members": len(self.pool),
        }

    def state_bytes(self) -> int:
        """Total deduplicated bytes occupied by anchor + Zoo deltas + unique optimizer states."""
        return self.vram_breakdown()["total_bytes"]

    @property
    def leader_scale(self) -> float:
        return self.pool[0].lr_scale


@dataclass
class MicrobatchDeltaWZooConfig:
    """Configuration for Zero-Extra-Backprop Tangent-Space `MicrobatchDeltaWZoo`."""

    zoo_interval: int = 10
    warmup_steps: int = 8
    warmup_init_alpha: float = 0.75

    # Multi-scale radial ray-shooting scales in tangent space `T_{W_anchor} M`
    ray_scales: Tuple[float, ...] = (0.60, 1.00, 1.60, 2.35)
    include_shadow_candidates: bool = True
    nesterov_lookahead: float = 0.65

    # GRPO group-relative advantage & contrastive tangent extrapolation
    grpo_beta: float = 1.60
    grpo_eta: float = 0.35
    reortho_matrix_delta: bool = False

    # Adaptive aggressive step-size inheritance (`alpha_t`)
    alpha_init: float = 1.25
    alpha_cruise_floor: float = 0.85
    alpha_max: float = 2.80
    alpha_min: float = 0.012
    upshift_gain_power: float = 0.55

    # Branch-aware vocabulary/head protection when `alpha_t > 1`
    decouple_branches: bool = True
    aux_upshift_power: float = 0.50
    aux_upshift_cap: float = 1.60

    # Horizon-free `SDR` cliff annealing & on-GPU FP32 Shadow EMA
    sdr_anneal_thresh: float = 0.135
    min_cruise_steps: int = 0
    use_loglog_sdr: bool = False
    external_alpha_schedule: bool = False
    forbid_cruise_shrink: bool = False
    max_tail_snapshots: int = 8
    anneal_decay: float = 0.58
    velocity_ema_beta: float = 0.50
    shadow_beta_cruise: float = 0.86
    shadow_beta_anneal: float = 0.76
    anneal_mom_damp: float = 0.88


@dataclass
class DeltaWZooEvent:
    step: int
    phase: str
    winner: str
    alpha: float
    s_grpo: float
    sdr: float
    l_base: float
    l_best: float
    l_grpo: float


class MicrobatchDeltaWZoo:
    """Tangent-Space GRPO `Delta W-Zoo` with Adaptive Aggressive Step Inheritance (`0 MB` extra opt state).

    Stores `1` FP32 shared window anchor `W_anchor` + `1` FP32 Shadow EMA buffer on device, and evaluates
    multi-scale + shadow tangent deltas `{Delta W^(m)} in T_{W_anchor} M` in full relative floating-point
    precision (zero BF16 mantissa swallowing, zero cross-basin Mode Barrier, zero duplicate optimizer state).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        model: nn.Module,
        config: Optional[MicrobatchDeltaWZooConfig] = None,
        **kwargs: Any,
    ) -> None:
        if config is None:
            config = MicrobatchDeltaWZooConfig(**kwargs)
        elif kwargs:
            for k, v in kwargs.items():
                setattr(config, k, v)
        self.cfg = config
        self.optimizer = optimizer
        self.model = model

        self.base_lrs: List[float] = [float(pg["lr"]) for pg in optimizer.param_groups]
        self.group_is_matrix: List[bool] = [
            (pg.get("role") == "matrix")
            or (
                pg.get("role") is None
                and len(pg["params"]) > 0
                and pg["params"][0].ndim == 2
                and max(pg["params"][0].shape) < 16384
            )
            for pg in optimizer.param_groups
        ]

        self._params: List[nn.Parameter] = []
        seen: set[int] = set()
        for p in model.parameters():
            if p.requires_grad and p.data_ptr() not in seen:
                seen.add(p.data_ptr())
                self._params.append(p)

        self.step_count: int = 0
        self.alpha: float = float(config.alpha_init)
        self.alpha_peak_seen: float = float(config.alpha_init)
        self.in_annealing: bool = False
        self.anneal_stages: int = 0
        self.sdr: float = 1.0
        self.v_ema: float = 0.0
        self.v_peak: float = 0.0
        self._prev_floor_loss: Optional[float] = None
        self._prev_floor_step: int = 0

        self._window_anchor: List[torch.Tensor] = [p.detach().float().clone() for p in self._params]
        self._shadow_buf: List[torch.Tensor] = [p.detach().float().clone() for p in self._params]
        self._prev_shadow_anchor: List[torch.Tensor] = [p.detach().float().clone() for p in self._params]
        self._tail_snapshots: List[List[torch.Tensor]] = []
        self.events: List[DeltaWZooEvent] = []
        self._apply_lrs()

    def _effective_mult(self, is_matrix: bool) -> float:
        cfg = self.cfg
        if self.step_count < cfg.warmup_steps:
            u = float(self.step_count + 1) / float(max(1, cfg.warmup_steps))
            a = cfg.warmup_init_alpha + (self.alpha - cfg.warmup_init_alpha) * u
        else:
            a = self.alpha
        if is_matrix or not cfg.decouple_branches or a <= 1.0:
            return a
        return min(cfg.aux_upshift_cap, a ** cfg.aux_upshift_power)

    def _apply_lrs(self) -> None:
        for pg, blr, is_mat in zip(self.optimizer.param_groups, self.base_lrs, self.group_is_matrix):
            pg["lr"] = blr * self._effective_mult(is_mat)

    @torch.no_grad()
    def _load_anchor_plus_delta(self, deltas: List[torch.Tensor], scale: float = 1.0) -> None:
        for p, w0, dw in zip(self._params, self._window_anchor, deltas):
            if scale == 1.0:
                p.copy_((w0 + dw).to(dtype=p.dtype))
            else:
                p.copy_((w0 + scale * dw).to(dtype=p.dtype))

    @torch.no_grad()
    def _damp_matrix_momentum(self, factor: float) -> None:
        if factor >= 0.999:
            return
        for pg, is_mat in zip(self.optimizer.param_groups, self.group_is_matrix):
            if not is_mat:
                continue
            if "matrix_momentum" in pg:
                pg["matrix_momentum"] = max(0.82, float(pg["matrix_momentum"]) * factor + 0.82 * (1.0 - factor))
            if "mu" in pg:
                pg["mu"] = max(0.82, float(pg["mu"]) * factor + 0.82 * (1.0 - factor))

    @torch.no_grad()
    def step(self, crn_scout_loss_fn: Optional[Callable[[], float]] = None) -> Optional[DeltaWZooEvent]:
        """Call immediately AFTER `optimizer.step()`."""
        cfg = self.cfg
        self.step_count += 1

        # Vectorized on-GPU FP32 Shadow EMA update (<0.3ms)
        sh_beta = cfg.shadow_beta_anneal if self.in_annealing else cfg.shadow_beta_cruise
        torch._foreach_lerp_(self._shadow_buf, [p.detach().float() for p in self._params], 1.0 - sh_beta)

        if self.step_count <= cfg.warmup_steps:
            self._apply_lrs()
            if self.step_count == cfg.warmup_steps:
                for w0, sh, psh, p in zip(
                    self._window_anchor, self._shadow_buf, self._prev_shadow_anchor, self._params
                ):
                    pf = p.detach().float()
                    w0.copy_(pf)
                    sh.copy_(pf)
                    psh.copy_(pf)
            return None

        if crn_scout_loss_fn is None or cfg.zoo_interval <= 0 or (self.step_count % cfg.zoo_interval != 0):
            self._apply_lrs()
            return None

        if cfg.forbid_cruise_shrink:
            # --- Fast Vectorized Valley-Ray Multi-Probing (`torch._foreach_*`, <0.25s/100st) ---
            live_snap = [p.detach().clone() for p in self._params]
            dw_valley = torch._foreach_sub(self._shadow_buf, self._prev_shadow_anchor)

            if not self.in_annealing:
                # 1) Closed-loop multi-probing along denoised valley tangent `{W_prev_sh + s * dw_valley}`
                ray_losses = []
                for s in cfg.ray_scales:
                    cand_s = torch._foreach_add(self._prev_shadow_anchor, dw_valley, alpha=float(s))
                    for p, cs in zip(self._params, cand_s):
                        p.copy_(cs.to(dtype=p.dtype))
                    ray_losses.append((float(s), float(crn_scout_loss_fn())))

                # 2) Restore hot `W_live` & test forward-only denoised valley boost (`+0.30 * dw_valley`)
                torch._foreach_copy_(self._params, live_snap)
                l_live_cur = float(crn_scout_loss_fn())
                winner_name = "live_1.00x"
                l_best = l_live_cur

                cand_fwd = [
                    (lv.float() + 0.30 * dv).to(dtype=lv.dtype)
                    for lv, dv in zip(live_snap, dw_valley)
                ]
                torch._foreach_copy_(self._params, cand_fwd)
                l_fwd = float(crn_scout_loss_fn())
                if math.isfinite(l_fwd) and (l_fwd < l_best - 0.002):
                    l_best = l_fwd
                    winner_name = "valley_fwd_0.30x"
                else:
                    torch._foreach_copy_(self._params, live_snap)

                l_1x = next((ls for s, ls in ray_losses if abs(s - 1.0) < 1e-3), l_live_cur)
                l_grpo = l_best
                l_sdr_signal = min(ls for _, ls in ray_losses) if ray_losses else l_best
            else:
                # Steep Cooldown Multi-Probing: probe `{0.70x, 1.00x, 1.30x}` valley step + Host-RAM BF16 snap!
                ray_losses = []
                for s_c in (0.70, 1.00, 1.30):
                    cand_c = torch._foreach_add(self._prev_shadow_anchor, dw_valley, alpha=float(s_c))
                    for p, cc in zip(self._params, cand_c):
                        p.copy_(cc.to(dtype=p.dtype))
                    ray_losses.append((float(s_c), float(crn_scout_loss_fn())))
                torch._foreach_copy_(self._params, live_snap)
                l_1x = float(crn_scout_loss_fn())
                l_best = l_1x
                l_grpo = l_1x
                l_sdr_signal = min(ls for _, ls in ray_losses) if ray_losses else l_1x
                winner_name = "cooldown_multiprobe"
                cpu_snap = [p.detach().to(dtype=torch.bfloat16).cpu() for p in self._params]
                self._tail_snapshots.append(cpu_snap)
                if len(self._tail_snapshots) > max(2, cfg.max_tail_snapshots):
                    self._tail_snapshots.pop(0)

            for w0, psh, sh, p in zip(
                self._window_anchor, self._prev_shadow_anchor, self._shadow_buf, self._params
            ):
                w0.copy_(p.detach().float())
                psh.copy_(sh)
        else:
            # --- Classic Full Tangent-Space Ray-Shooting + Shadow + GRPO Contrastive Extrapolation ---
            dw_base: List[torch.Tensor] = [p.detach().float() - w0 for p, w0 in zip(self._params, self._window_anchor)]
            cand_names: List[str] = []
            cand_deltas: List[List[torch.Tensor]] = []
            cand_losses: List[float] = []

            ray_losses = []
            for s in cfg.ray_scales:
                self._load_anchor_plus_delta(dw_base, scale=float(s))
                ls = float(crn_scout_loss_fn())
                cand_names.append(f"ray_{s:.2f}x")
                cand_deltas.append([float(s) * d for d in dw_base])
                cand_losses.append(ls)
                ray_losses.append((float(s), ls))

            if cfg.include_shadow_candidates:
                dw_sh = [sh - w0 for sh, w0 in zip(self._shadow_buf, self._window_anchor)]
                self._load_anchor_plus_delta(dw_sh, scale=1.0)
                l_sh = float(crn_scout_loss_fn())
                cand_names.append("shadow_center")
                cand_deltas.append(dw_sh)
                cand_losses.append(l_sh)

                gamma_lk = float(cfg.nesterov_lookahead)
                dw_lk = [dsh + gamma_lk * (db - dsh) for dsh, db in zip(dw_sh, dw_base)]
                self._load_anchor_plus_delta(dw_lk, scale=1.0)
                l_lk = float(crn_scout_loss_fn())
                cand_names.append("shadow_lookahead")
                cand_deltas.append(dw_lk)
                cand_losses.append(l_lk)

            finite_idx = [i for i, v in enumerate(cand_losses) if math.isfinite(v)]
            if not finite_idx:
                self._load_anchor_plus_delta(dw_base, scale=1.0)
                return None

            vals = [cand_losses[i] for i in finite_idx]
            mu_g = sum(vals) / float(len(vals))
            var_g = sum((v - mu_g) ** 2 for v in vals) / float(len(vals))
            std_g = math.sqrt(max(var_g, 1e-10))
            advs = {i: -(cand_losses[i] - mu_g) / std_g for i in finite_idx}

            pos_idx = [i for i in finite_idx if advs[i] > 0.0]
            neg_idx = [i for i in finite_idx if advs[i] < 0.0]
            l_grpo = float("inf")
            if pos_idx and neg_idx:
                max_pa = max(advs[i] for i in pos_idx)
                w_pos_raw = [math.exp(min(12.0, cfg.grpo_beta * (advs[i] - max_pa))) for i in pos_idx]
                z_pos = sum(w_pos_raw)
                w_pos = [w / z_pos for w in w_pos_raw]

                max_na = max(-advs[j] for j in neg_idx)
                w_neg_raw = [math.exp(min(12.0, cfg.grpo_beta * (-advs[j] - max_na))) for j in neg_idx]
                z_neg = sum(w_neg_raw)
                w_neg = [w / z_neg for w in w_neg_raw]

                dw_grpo: List[torch.Tensor] = []
                eta = float(cfg.grpo_eta)
                for p_idx in range(len(self._params)):
                    d_plus = torch.zeros_like(self._window_anchor[p_idx])
                    for wi, ci in zip(w_pos, pos_idx):
                        d_plus.add_(cand_deltas[ci][p_idx], alpha=wi)
                    d_minus = torch.zeros_like(self._window_anchor[p_idx])
                    for wj, cj in zip(w_neg, neg_idx):
                        d_minus.add_(cand_deltas[cj][p_idx], alpha=wj)
                    d_syn = d_plus + eta * (d_plus - d_minus)
                    dw_grpo.append(d_syn)

                if cfg.reortho_matrix_delta:
                    from ngp.polar import orthogonalize_matrix

                    for p_idx, p in enumerate(self._params):
                        if p.ndim == 2 and max(p.shape) < 16384 and min(p.shape) >= 16:
                            d_orig = dw_grpo[p_idx]
                            orig_norm = d_orig.norm()
                            if orig_norm > 1e-8:
                                d_ort = orthogonalize_matrix(d_orig, steps=5, ortho_dtype="bfloat16").float()
                                dw_grpo[p_idx] = d_ort * (orig_norm / (d_ort.norm() + 1e-8))

                self._load_anchor_plus_delta(dw_grpo, scale=1.0)
                l_grpo = float(crn_scout_loss_fn())
                if math.isfinite(l_grpo):
                    cand_names.append("grpo_contrastive_extrap")
                    cand_deltas.append(dw_grpo)
                    cand_losses.append(l_grpo)

            best_i = min(range(len(cand_losses)), key=lambda i: cand_losses[i])
            winner_name = cand_names[best_i]
            l_best = cand_losses[best_i]
            self._load_anchor_plus_delta(cand_deltas[best_i], scale=1.0)
            for w0, psh, sh, p in zip(
                self._window_anchor, self._prev_shadow_anchor, self._shadow_buf, self._params
            ):
                w0.copy_(p.detach().float())
                psh.copy_(sh)
            l_1x = next((ls for s, ls in ray_losses if abs(s - 1.0) < 1e-3), cand_losses[0])
            l_sdr_signal = l_best

        # Update dimensionless valley-velocity `SDR = v_ema / v_peak`
        min_peak_step = max(cfg.warmup_steps + cfg.zoo_interval, cfg.min_cruise_steps // 3)
        if self._prev_floor_loss is None:
            self._prev_floor_loss = l_sdr_signal
            self._prev_floor_step = self.step_count
            self.sdr = 1.0
        else:
            d_st = max(1, self.step_count - self._prev_floor_step)
            if cfg.use_loglog_sdr:
                ln_prev = math.log(max(self._prev_floor_loss, 1e-6))
                ln_cur = math.log(max(l_sdr_signal, 1e-6))
                d_lnt = math.log(max(float(self.step_count) / float(max(1, self._prev_floor_step)), 1.0001))
                v_inst = max(0.0, (ln_prev - ln_cur) / d_lnt)
            else:
                v_inst = max(0.0, (self._prev_floor_loss - l_sdr_signal) / float(d_st))

            if self.step_count < min_peak_step:
                self.v_ema = v_inst
                self.sdr = 1.0
            elif self.v_peak <= 0.0:
                self.v_ema = v_inst
                self.v_peak = max(v_inst, 1e-8)
                self.sdr = 1.0
            else:
                bv = cfg.velocity_ema_beta
                self.v_ema = bv * self.v_ema + (1.0 - bv) * v_inst
                if (not self.in_annealing) and self.v_ema > self.v_peak:
                    self.v_peak = self.v_ema
                self.sdr = self.v_ema / max(self.v_peak, 1e-8)
            self._prev_floor_loss = l_sdr_signal
            self._prev_floor_step = self.step_count

        # GRPO advantage-weighted radial step inheritance `s_grpo`
        finite_rays = [(s, ls) for s, ls in ray_losses if math.isfinite(ls)]
        if finite_rays:
            r_mu = sum(ls for _, ls in finite_rays) / float(len(finite_rays))
            r_std = math.sqrt(max(sum((ls - r_mu) ** 2 for _, ls in finite_rays) / float(len(finite_rays)), 1e-10))
            r_adv = [-(ls - r_mu) / r_std for _, ls in finite_rays]
            m_ra = max(r_adv)
            rw = [math.exp(min(10.0, cfg.grpo_beta * (a - m_ra))) for a in r_adv]
            rz = sum(rw)
            s_grpo = sum((w / rz) * s for w, (s, _) in zip(rw, finite_rays))
        else:
            s_grpo = 1.0

        # Adaptive Aggressive Cruise vs Self-Triggered Steep Cliff Annealing
        if cfg.external_alpha_schedule and self.in_annealing:
            phase = "multiprobe_cliff_zoo"
            adj = max(0.78, min(1.25, s_grpo ** 0.35))
            self.alpha = max(cfg.alpha_min, self.alpha * adj)
            for sh, p in zip(self._shadow_buf, self._params):
                sh.copy_(0.40 * sh + 0.60 * p.detach().float())
        elif (not self.in_annealing) and (
            self.step_count < cfg.min_cruise_steps or self.sdr > cfg.sdr_anneal_thresh
        ):
            phase = "aggressive_cruise"
            gain = s_grpo ** cfg.upshift_gain_power
            self.alpha = max(cfg.alpha_cruise_floor, min(cfg.alpha_max, self.alpha * gain))
            self.alpha_peak_seen = max(self.alpha_peak_seen, self.alpha)
        else:
            self.in_annealing = True
            self.anneal_stages += 1
            phase = f"cliff_anneal_s{self.anneal_stages}"
            self.alpha = max(cfg.alpha_min, self.alpha * cfg.anneal_decay)
            self._damp_matrix_momentum(cfg.anneal_mom_damp)
            # Re-center Shadow EMA around winning basin point
            for sh, p in zip(self._shadow_buf, self._params):
                sh.copy_(0.35 * sh + 0.65 * p.detach().float())

        self._apply_lrs()
        ev = DeltaWZooEvent(
            step=self.step_count,
            phase=phase,
            winner=winner_name,
            alpha=round(self.alpha, 5),
            s_grpo=round(s_grpo, 4),
            sdr=round(self.sdr, 4),
            l_base=round(l_1x, 5),
            l_best=round(l_best, 5),
            l_grpo=round(l_grpo, 5) if math.isfinite(l_grpo) else round(l_best, 5),
        )
        self.events.append(ev)
        return ev

    @torch.no_grad()
    def finalize_to_best(self, scout_loss_fn: Callable[[], float]) -> Tuple[str, float]:
        """Anytime final readout: pick best of `{live, shadow, extrap, grpo_tail_soup, grpo_contrastive_extrap}` on `scout`."""
        cfg = self.cfg
        live_snap = [p.detach().float().clone() for p in self._params]
        l_live = float(scout_loss_fn())
        candidates: List[Tuple[str, float, List[torch.Tensor]]] = [("live", l_live, live_snap)]

        for p, sh in zip(self._params, self._shadow_buf):
            p.copy_(sh.to(dtype=p.dtype))
        l_sh = float(scout_loss_fn())
        candidates.append(("shadow", l_sh, self._shadow_buf))

        extrap_snap = [lv + 0.25 * (lv - sh) for lv, sh in zip(live_snap, self._shadow_buf)]
        for p, ex in zip(self._params, extrap_snap):
            p.copy_(ex.to(dtype=p.dtype))
        l_ex = float(scout_loss_fn())
        candidates.append(("extrap", l_ex, extrap_snap))

        # Host-RAM Cooldown `Delta W` Pool (`Law L6` GRPO Contrastive Basin Extrapolation, `0 MB` extra GPU VRAM!)
        if len(self._tail_snapshots) >= 3:
            snap_losses: List[float] = []
            for snap in self._tail_snapshots:
                for p, sc in zip(self._params, snap):
                    p.copy_(sc.to(device=p.device, dtype=p.dtype))
                snap_losses.append(float(scout_loss_fn()))
            # Include current live_snap in the pool
            all_snaps_gpu_fn = list(self._tail_snapshots)
            snap_losses_all = list(snap_losses) + [l_live]
            finite_s = [i for i, v in enumerate(snap_losses_all) if math.isfinite(v)]
            if len(finite_s) >= 3:
                mu_s = sum(snap_losses_all[i] for i in finite_s) / float(len(finite_s))
                std_s = math.sqrt(
                    max(sum((snap_losses_all[i] - mu_s) ** 2 for i in finite_s) / float(len(finite_s)), 1e-10)
                )
                adv_s = {i: -(snap_losses_all[i] - mu_s) / std_s for i in finite_s}
                pos_s = [i for i in finite_s if adv_s[i] > 0.0]
                neg_s = [i for i in finite_s if adv_s[i] < 0.0]
                if pos_s and neg_s:
                    mp = max(adv_s[i] for i in pos_s)
                    wp_r = [math.exp(min(12.0, cfg.grpo_beta * (adv_s[i] - mp))) for i in pos_s]
                    zp = sum(wp_r)
                    wp = [w / zp for w in wp_r]

                    mn = max(-adv_s[j] for j in neg_s)
                    wn_r = [math.exp(min(12.0, cfg.grpo_beta * (-adv_s[j] - mn))) for j in neg_s]
                    zn = sum(wn_r)
                    wn = [w / zn for w in wn_r]

                    soup_w: List[torch.Tensor] = []
                    grpo_w: List[torch.Tensor] = []
                    eta = float(cfg.grpo_eta)
                    for pidx, p in enumerate(self._params):
                        w_plus = torch.zeros_like(live_snap[pidx])
                        for wi, si in zip(wp, pos_s):
                            src_t = (
                                live_snap[pidx]
                                if si == len(all_snaps_gpu_fn)
                                else all_snaps_gpu_fn[si][pidx].to(device=p.device, dtype=torch.float32)
                            )
                            w_plus.add_(src_t, alpha=wi)
                        w_minus = torch.zeros_like(live_snap[pidx])
                        for wj, sj in zip(wn, neg_s):
                            src_t = (
                                live_snap[pidx]
                                if sj == len(all_snaps_gpu_fn)
                                else all_snaps_gpu_fn[sj][pidx].to(device=p.device, dtype=torch.float32)
                            )
                            w_minus.add_(src_t, alpha=wj)
                        delta_c = w_plus - w_minus
                        if cfg.reortho_matrix_delta and p.ndim == 2 and max(p.shape) < 16384 and min(p.shape) >= 16:
                            from ngp.polar import orthogonalize_matrix

                            dn = delta_c.norm()
                            if dn > 1e-8:
                                dort = orthogonalize_matrix(delta_c, steps=5, ortho_dtype="bfloat16").float()
                                delta_c = dort * (dn / (dort.norm() + 1e-8))
                        soup_w.append(w_plus)
                        grpo_w.append(w_plus + eta * delta_c)

                    for p, sw in zip(self._params, soup_w):
                        p.copy_(sw.to(dtype=p.dtype))
                    l_soup = float(scout_loss_fn())
                    candidates.append(("grpo_tail_soup", l_soup, soup_w))

                    for p, gw in zip(self._params, grpo_w):
                        p.copy_(gw.to(dtype=p.dtype))
                    l_grpo_ex = float(scout_loss_fn())
                    candidates.append(("grpo_contrastive_extrap", l_grpo_ex, grpo_w))

        best_mode, best_l, best_w = min(candidates, key=lambda x: x[1])
        for p, w in zip(self._params, best_w):
            p.copy_(w.to(dtype=p.dtype))
        return best_mode, best_l

    def state_dict(self) -> Dict[str, Any]:
        return {
            "step_count": self.step_count,
            "alpha": self.alpha,
            "alpha_peak_seen": self.alpha_peak_seen,
            "in_annealing": self.in_annealing,
            "anneal_stages": self.anneal_stages,
            "sdr": self.sdr,
            "v_ema": self.v_ema,
            "v_peak": self.v_peak,
            "_prev_floor_loss": self._prev_floor_loss,
            "_prev_floor_step": self._prev_floor_step,
            "_window_anchor": [t.cpu().clone() for t in self._window_anchor],
            "_shadow_buf": [t.cpu().clone() for t in self._shadow_buf],
            "_prev_shadow_anchor": [t.cpu().clone() for t in self._prev_shadow_anchor],
            "_tail_snapshots": [[t.clone() for t in snap] for snap in self._tail_snapshots],
        }

    def load_state_dict(self, sd: Dict[str, Any]) -> None:
        self.step_count = int(sd["step_count"])
        self.alpha = float(sd["alpha"])
        self.alpha_peak_seen = float(sd["alpha_peak_seen"])
        self.in_annealing = bool(sd["in_annealing"])
        self.anneal_stages = int(sd["anneal_stages"])
        self.sdr = float(sd["sdr"])
        self.v_ema = float(sd["v_ema"])
        self.v_peak = float(sd["v_peak"])
        self._prev_floor_loss = sd["_prev_floor_loss"]
        self._prev_floor_step = int(sd["_prev_floor_step"])
        for dst, src in zip(self._window_anchor, sd["_window_anchor"]):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        for dst, src in zip(self._shadow_buf, sd["_shadow_buf"]):
            dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        if "_prev_shadow_anchor" in sd:
            for dst, src in zip(self._prev_shadow_anchor, sd["_prev_shadow_anchor"]):
                dst.copy_(src.to(device=dst.device, dtype=dst.dtype))
        if "_tail_snapshots" in sd:
            self._tail_snapshots = [[t.clone() for t in snap] for snap in sd["_tail_snapshots"]]
        self._apply_lrs()
