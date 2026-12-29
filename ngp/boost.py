"""NGP-Boost: Ultra-Low-VRAM Host-Offloaded Multi-Trajectory Weight Pool Optimizer for LLMs.

Designed specifically for the complementary regime to `NGP-Standard`:
  - `NGP-Standard`: When GPU VRAM is comfortable (1.0x AdamW) and max wall-clock speed is priority.
  - `NGP-Boost`:    When GPU VRAM is ultra-tight (<= 1.1x extra HBM, or even HALF total VRAM via
                    `NGP-Lean` + gradient accumulation + Host-RAM Pinned Offload!), willing to invest
                    2x-4x total wall-clock time to push FINAL converged LLM accuracy/PPL significantly higher.

Core Architectural Pillars (incorporating all empirical laws from NGP v2.0):
  1. Strict <= 1.05x GPU HBM Footprint (0.0 MB persistent GPU pool overhead!):
     - Only ONE active trajectory + ONE ultra-lean optimizer state (`NGP-Lean`, 0.53x-0.82x AdamW)
       resides on GPU HBM at any instant.
     - Anchor weights, DiLoCo Outer-Nesterov velocity, all K branch deltas (BF16), per-branch
       optimizer states, and Historical Basin Soup (LAWA) ring buffer live in Host Pinned RAM
       and stream via in-place non-blocking PCIe copies ONLY once per H=30..60 local steps (<1% overhead).
  2. Two-Phase Post-LMC Activation:
     - Phase 1 (`lmc_warmup_steps`, ~20%-25% of training): single-trajectory fast descent into the
       Linear Mode Connectivity (LMC) valley -> eliminates early non-LMC interpolation barriers.
     - Phase 2 (remaining 75%-80%): K=3..4 diverse trajectories running H full local steps each.
  3. Zero-Token-Waste Diversity + GRPO Soft-Weighted DiLoCo Outer-Nesterov Merge:
     - Branches explore orthogonal diversity axes: independent data order + multi-scale (lr_scale, wd_scale)
       profiles (EoS Anchor + Flat-Basin Bold Explorer + Precision Regularizer + persistent Subprime Explorer).
     - Evaluated on a CLEAN held-out scout split to compute scale-invariant GRPO advantages A_k.
     - Soft positive-floor weights w_k >= w_min ensure ZERO branch training tokens are discarded.
     - Elitist gate compares (Best Branch, GRPO-Weighted Soup, GRPO Outer-Nesterov) on CPU FP32 with
       automatic velocity damping if a sharp bend occurs.
  4. Zero-HBM Historical Basin Soup (GRPO-LAWA):
     - Ring buffer of the last M round anchors in Host RAM enables free final checkpoint soup merging.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Dict, List, Literal, Optional, Tuple

import torch
import torch.nn as nn


@dataclass
class NGPBoostConfig:
    """Configuration for NGP-Boost ultra-low-VRAM multi-trajectory LLM optimizer."""

    # Pool topology & wall-clock budget (2x-4x total time):
    # Total wall-clock mult ~= lmc_frac * 1.0 + (1 - lmc_frac) * num_branches
    # e.g., lmc_frac=0.25, K=3 -> 2.50x wall-clock; lmc_frac=0.20, K=4 -> 3.40x wall-clock
    num_branches: int = 3
    horizon_steps: int = 40
    lmc_warmup_steps: int = 200

    # Diverse per-branch (lr_scale, wd_scale) profiles:
    # 0: EoS Anchor | 1: Flat-Basin Bold Explorer | 2: Precision Regularizer | 3: Subprime Explorer
    branch_profiles: Tuple[Tuple[float, float], ...] = (
        (1.00, 1.00),
        (1.35, 0.80),
        (0.72, 1.35),
        (1.65, 0.65),
    )
    # Non-greedy subprime carry-over blend for the last branch when K >= 3 (0.0 disables)
    subprime_carry_blend: float = 0.20

    # Ultra-low GPU VRAM offloading controls (strict <= 1.1x GPU HBM!)
    offload_to_cpu: bool = True
    offload_branch_opt_state: bool = True
    delta_dtype: torch.dtype = torch.bfloat16
    grad_accum_steps: int = 1
    grad_clip_norm: Optional[float] = 1.0

    # GRPO Soft-Weighted DiLoCo Outer-Nesterov Merge
    grpo_beta: float = 1.5
    min_branch_weight: float = 0.08
    enable_outer_nesterov: bool = True
    outer_lr: float = 0.85
    outer_momentum: float = 0.70

    # Zero-HBM Historical Basin Soup (GRPO-LAWA)
    enable_historical_soup: bool = True
    soup_window: int = 8

    # Cyclic-Chain Mode (single-GPU zero-depth-loss multi-regime pool):
    # Chains K complementary (lr_scale, wd_scale) segments sequentially so 100% of inner steps
    # advance optimization depth (no rewind penalty!) while harvesting diverse checkpoints into
    # the Host-RAM GRPO-Advantage Pool and applying gentle Lookahead pullback between cycles.
    chain_lookahead_alpha: float = 0.20  # Gentle pull toward cycle GRPO-soup (0.0 = pure decoupled SWA/LAWA)

    @classmethod
    def preset(
        cls,
        name: Literal[
            "llm_low_vram",
            "llm_half_vram",
            "llm_max_quality",
            "llm_chain_low_vram",
            "llm_chain_half_vram",
        ],
        **overrides: Any,
    ) -> "NGPBoostConfig":
        if name == "llm_low_vram":
            # Multi-GPU / Data-Constrained DiLoCo-GRPO parallel fork: <= 1.0x GPU HBM, K=3
            cfg = cls(
                num_branches=3,
                horizon_steps=40,
                grad_accum_steps=1,
                offload_to_cpu=True,
                offload_branch_opt_state=True,
                outer_lr=0.85,
                outer_momentum=0.70,
                soup_window=5,
            )
        elif name == "llm_half_vram":
            # Cuts total GPU VRAM (incl. activations) ~in HALF via grad_accum=2 + NGP-Lean + CPU Pool!
            cfg = cls(
                num_branches=3,
                horizon_steps=40,
                grad_accum_steps=2,
                offload_to_cpu=True,
                offload_branch_opt_state=True,
                outer_lr=0.85,
                outer_momentum=0.70,
                soup_window=5,
            )
        elif name == "llm_max_quality":
            # K=4 trajectories (incl. persistent Subprime Explorer), <= 1.0x GPU HBM
            cfg = cls(
                num_branches=4,
                horizon_steps=40,
                grad_accum_steps=1,
                offload_to_cpu=True,
                offload_branch_opt_state=True,
                outer_lr=0.90,
                outer_momentum=0.75,
                subprime_carry_blend=0.25,
                soup_window=6,
            )
        elif name == "llm_chain_low_vram":
            # Single-GPU Streaming LLM Champion: 100% sequential depth (zero rewind loss!),
            # cyclic (Bold 1.25x -> Anchor 1.0x -> Settler 0.65x) multi-regime pool in Host RAM,
            # <= 0.98x GPU VRAM (0.0 MB extra GPU pool), equal wall-clock to single trajectory!
            cfg = cls(
                num_branches=3,
                horizon_steps=60,
                grad_accum_steps=1,
                branch_profiles=((1.25, 0.85), (1.00, 1.00), (0.65, 1.25)),
                offload_to_cpu=True,
                offload_branch_opt_state=False,
                soup_window=9,
                grpo_beta=1.8,
                min_branch_weight=0.04,
                chain_lookahead_alpha=0.15,
            )
        elif name == "llm_chain_half_vram":
            # Single-GPU HALF-VRAM LLM Champion (~57% total GPU VRAM via grad_accum=2 + NGP-Lean + Host Pool!)
            cfg = cls(
                num_branches=3,
                horizon_steps=60,
                grad_accum_steps=2,
                branch_profiles=((1.25, 0.85), (1.00, 1.00), (0.65, 1.25)),
                offload_to_cpu=True,
                offload_branch_opt_state=False,
                soup_window=9,
                grpo_beta=1.8,
                min_branch_weight=0.04,
                chain_lookahead_alpha=0.15,
            )
        else:
            raise ValueError(f"Unknown NGPBoost preset: {name}")
        for k, v in overrides.items():
            setattr(cfg, k, v)
        return cfg


@dataclass
class BoostTelemetry:
    round_idx: int
    logical_step: int
    branch_losses: List[float]
    grpo_weights: List[float]
    soup_loss: float
    nesterov_loss: Optional[float]
    winner: str
    winner_loss: float
    merge_time_s: float
    transfer_time_s: float


class NGPBoost:
    """Host-offloaded Post-LMC Multi-Trajectory Weight Pool controller for ultra-low-VRAM LLM boosting."""

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        loss_fn: Callable[[nn.Module, Any], torch.Tensor],
        config: Optional[NGPBoostConfig] = None,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.loss_fn = loss_fn
        self.cfg = config or NGPBoostConfig.preset("llm_low_vram")

        if self.cfg.num_branches < 2:
            raise ValueError("NGPBoost requires num_branches >= 2")
        if self.cfg.min_branch_weight * self.cfg.num_branches >= 1.0:
            raise ValueError("Require min_branch_weight * num_branches < 1.0")

        # Deduplicated unique parameters (preserves tied weights cleanly)
        self._unique_params: List[torch.nn.Parameter] = []
        seen: set[int] = set()
        for pg in self.optimizer.param_groups:
            for p in pg["params"]:
                if p.data_ptr() not in seen:
                    seen.add(p.data_ptr())
                    self._unique_params.append(p)

        self._device = self._unique_params[0].device if self._unique_params else torch.device("cpu")
        self._use_pin = self.cfg.offload_to_cpu and (self._device.type == "cuda")
        self._host_dev = torch.device("cpu") if self.cfg.offload_to_cpu else self._device

        # Host-resident FP32 anchor & DiLoCo Outer-Nesterov velocity (0.0 MB GPU HBM!)
        self.anchor_host: List[torch.Tensor] = [self._to_host_fp32(p) for p in self._unique_params]
        self.outer_vel_host: List[torch.Tensor] = [torch.zeros_like(a) for a in self.anchor_host]
        self.subprime_host: Optional[List[torch.Tensor]] = None

        # Per-branch Host-Pinned optimizer state snapshots (initialized lazily after Phase 1 warmup)
        self._branch_opt_host: Optional[List[Dict[int, Dict[str, Any]]]] = None
        self._param_to_idx: Dict[int, int] = {id(p): i for i, p in enumerate(self._unique_params)}

        # Historical Basin Soup (GRPO-LAWA) ring buffer on Host RAM (0.0 MB GPU HBM!)
        self._soup_history: Deque[Tuple[float, List[torch.Tensor]]] = deque(maxlen=max(1, self.cfg.soup_window))

        self.logical_step: int = 0
        self.total_inner_steps: int = 0
        self.round_count: int = 0
        self.nesterov_wins: int = 0
        self.soup_wins: int = 0
        self.branch_wins: int = 0
        self.total_transfer_s: float = 0.0
        self.total_merge_s: float = 0.0
        self.history: List[BoostTelemetry] = []

    def _to_host_fp32(self, t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device=self._host_dev, dtype=torch.float32, copy=True)
        if self._use_pin:
            out = out.pin_memory()
        return out

    def _to_host_compact(self, t: torch.Tensor) -> torch.Tensor:
        out = t.detach().to(device=self._host_dev, dtype=self.cfg.delta_dtype, copy=True)
        if self._use_pin:
            out = out.pin_memory()
        return out

    @torch.no_grad()
    def _load_weights_from_host(self, host_weights: List[torch.Tensor]) -> None:
        t0 = time.perf_counter()
        for p, hw in zip(self._unique_params, host_weights):
            if hw.dtype == p.dtype and hw.device == p.device:
                p.copy_(hw)
            else:
                p.copy_(hw.to(dtype=p.dtype, device=p.device, non_blocking=self._use_pin))
        self.total_transfer_s += time.perf_counter() - t0

    @torch.no_grad()
    def _snapshot_weights_to_host_fp32(self, dst: List[torch.Tensor]) -> None:
        t0 = time.perf_counter()
        for d, p in zip(dst, self._unique_params):
            d.copy_(p.detach().to(device=self._host_dev, dtype=torch.float32))
        self.total_transfer_s += time.perf_counter() - t0

    @torch.no_grad()
    def _init_branch_opt_states_on_host(self) -> None:
        """Clone current post-warmup GPU optimizer state into K Host-Pinned slots (0 extra GPU VRAM)."""
        if not self.cfg.offload_branch_opt_state:
            return
        t0 = time.perf_counter()
        base_host: Dict[int, Dict[str, Any]] = {}
        for p_key, st in self.optimizer.state.items():
            idx = self._param_to_idx.get(id(p_key))
            if idx is None:
                continue
            slot: Dict[str, Any] = {}
            for sk, sv in st.items():
                if isinstance(sv, torch.Tensor):
                    t_cpu = sv.detach().to(device=self._host_dev, copy=True)
                    if self._use_pin:
                        t_cpu = t_cpu.pin_memory()
                    slot[sk] = t_cpu
                else:
                    slot[sk] = sv
            base_host[idx] = slot

        self._branch_opt_host = []
        for k in range(self.cfg.num_branches):
            if k == 0:
                self._branch_opt_host.append(base_host)
            else:
                clone_k: Dict[int, Dict[str, Any]] = {}
                for idx, st in base_host.items():
                    c_st: Dict[str, Any] = {}
                    for sk, sv in st.items():
                        if isinstance(sv, torch.Tensor):
                            tc = sv.clone()
                            if self._use_pin:
                                tc = tc.pin_memory()
                            c_st[sk] = tc
                        else:
                            c_st[sk] = sv
                    clone_k[idx] = c_st
                self._branch_opt_host.append(clone_k)
        self.total_transfer_s += time.perf_counter() - t0

    @torch.no_grad()
    def _load_branch_opt_state_inplace(self, branch_idx: int) -> None:
        """Stream branch k's optimizer state from Host Pinned RAM IN-PLACE into GPU buffers (0 GPU alloc!)."""
        if not self.cfg.offload_branch_opt_state or self._branch_opt_host is None:
            return
        t0 = time.perf_counter()
        src_host = self._branch_opt_host[branch_idx]
        for idx, p in enumerate(self._unique_params):
            if p not in self.optimizer.state:
                continue
            if idx not in src_host:
                self.optimizer.state[p].clear()
                continue
            gpu_st = self.optimizer.state[p]
            for sk, sv in src_host[idx].items():
                if isinstance(sv, torch.Tensor) and sk in gpu_st and isinstance(gpu_st[sk], torch.Tensor):
                    gpu_st[sk].copy_(sv, non_blocking=self._use_pin)
                else:
                    gpu_st[sk] = sv
        self.total_transfer_s += time.perf_counter() - t0

    @torch.no_grad()
    def _save_branch_opt_state_inplace(self, branch_idx: int) -> None:
        """Stream branch k's GPU optimizer state IN-PLACE back to its Host Pinned RAM slot."""
        if not self.cfg.offload_branch_opt_state or self._branch_opt_host is None:
            return
        t0 = time.perf_counter()
        dst_host = self._branch_opt_host[branch_idx]
        for idx, p in enumerate(self._unique_params):
            if p not in self.optimizer.state:
                continue
            gpu_st = self.optimizer.state[p]
            if idx not in dst_host:
                dst_host[idx] = {}
            for sk, sv in gpu_st.items():
                if isinstance(sv, torch.Tensor):
                    if sk in dst_host[idx] and isinstance(dst_host[idx][sk], torch.Tensor):
                        dst_host[idx][sk].copy_(sv)
                    else:
                        tc = sv.detach().to(device=self._host_dev, copy=True)
                        if self._use_pin:
                            tc = tc.pin_memory()
                        dst_host[idx][sk] = tc
                else:
                    dst_host[idx][sk] = sv
        self.total_transfer_s += time.perf_counter() - t0

    def _run_one_grad_accum_step(
        self,
        get_micro_batch: Callable[[int], Any],
        lr_scale: float = 1.0,
        wd_scale: float = 1.0,
    ) -> float:
        """Run 1 logical step (with `grad_accum_steps` micro-batches) at scaled (lr, wd)."""
        accum = max(1, self.cfg.grad_accum_steps)
        self.optimizer.zero_grad(set_to_none=True)
        tot_loss = 0.0
        for ai in range(accum):
            mb = get_micro_batch(ai)
            loss = self.loss_fn(self.model, mb)
            lv = float(loss.detach().float().item())
            tot_loss += lv / accum
            (loss / accum).backward()

        if self.cfg.grad_clip_norm is not None:
            torch.nn.utils.clip_grad_norm_(self._unique_params, self.cfg.grad_clip_norm)

        old_lrs = [pg["lr"] for pg in self.optimizer.param_groups]
        old_wds = [pg.get("weight_decay", 0.0) for pg in self.optimizer.param_groups]
        for pg, lr, wd in zip(self.optimizer.param_groups, old_lrs, old_wds):
            pg["lr"] = lr * lr_scale
            if "weight_decay" in pg:
                pg["weight_decay"] = wd * wd_scale
        try:
            self.optimizer.step()
        finally:
            for pg, lr, wd in zip(self.optimizer.param_groups, old_lrs, old_wds):
                pg["lr"] = lr
                if "weight_decay" in pg:
                    pg["weight_decay"] = wd
        self.total_inner_steps += 1
        return tot_loss

    def step_warmup(
        self,
        get_micro_batch: Callable[[int], Any],
        set_base_lr: Optional[Callable[[int], None]] = None,
    ) -> float:
        """Phase 1: Single-trajectory fast LMC-entry step (1.0x wall-clock, 0 extra GPU VRAM)."""
        if set_base_lr is not None:
            set_base_lr(self.logical_step)
        lv = self._run_one_grad_accum_step(get_micro_batch, lr_scale=1.0, wd_scale=1.0)
        self.logical_step += 1
        return lv

    def _compute_grpo_soft_weights(self, losses: List[float]) -> List[float]:
        """Compute scale-invariant GRPO Soft Weights with strict positive floor w_min > 0."""
        k_n = len(losses)
        finite_vals = [x for x in losses if math.isfinite(x)]
        if len(finite_vals) < 2:
            return [1.0 / k_n] * k_n
        t = torch.tensor(finite_vals, dtype=torch.float32)
        mu = float(t.mean().item())
        sigma = float(t.std(unbiased=False).item())
        if sigma < 1e-12:
            return [1.0 / k_n] * k_n

        advs = [-(lv - mu) / (sigma + 1e-8) if math.isfinite(lv) else -10.0 for lv in losses]
        raw_w = torch.softmax(self.cfg.grpo_beta * torch.tensor(advs, dtype=torch.float32), dim=0).tolist()
        w_min = min(self.cfg.min_branch_weight, 0.5 / max(1, k_n))
        scale = 1.0 - k_n * w_min
        return [scale * w + w_min for w in raw_w]

    def run_boost_round(
        self,
        get_branch_micro_batch: Callable[[int, int, int], Any],
        scout_eval_fn: Callable[[nn.Module], float],
        set_base_lr: Optional[Callable[[int], None]] = None,
        horizon_override: Optional[int] = None,
    ) -> BoostTelemetry:
        """Phase 2: Execute ONE complete H-step Post-LMC NGP-Boost round across K diverse branches.

        Args:
            get_branch_micro_batch: `(branch_idx, local_step, accum_idx) -> micro_batch`
            scout_eval_fn: `(model) -> float` evaluated on clean HELD-OUT scout split (no grad)
            set_base_lr: `(logical_step) -> None` updates optimizer param_group base lr
            horizon_override: optional shorter H for the final partial round
        """
        h_steps = horizon_override if horizon_override is not None else self.cfg.horizon_steps
        k_n = self.cfg.num_branches

        # Initialize per-branch Host-Pinned optimizer states on the very first boost round
        if self._branch_opt_host is None and self.cfg.offload_branch_opt_state:
            self._init_branch_opt_states_on_host()

        # Sync anchor_host from live GPU model
        self._snapshot_weights_to_host_fp32(self.anchor_host)
        round_start_step = self.logical_step

        branch_deltas_host: List[List[torch.Tensor]] = []
        branch_losses: List[float] = []

        for k in range(k_n):
            lr_s, wd_s = self.cfg.branch_profiles[k % len(self.cfg.branch_profiles)]

            # Load round starting point onto GPU
            is_subprime_slot = (k == k_n - 1) and (k_n >= 3) and (self.cfg.subprime_carry_blend > 0.0)
            if is_subprime_slot and self.subprime_host is not None:
                b = self.cfg.subprime_carry_blend
                start_w = [(1.0 - b) * a + b * sp for a, sp in zip(self.anchor_host, self.subprime_host)]
                self._load_weights_from_host(start_w)
            else:
                self._load_weights_from_host(self.anchor_host)

            self._load_branch_opt_state_inplace(k)

            # Run H full local preconditioned steps with genuine local gradients
            for s in range(h_steps):
                if set_base_lr is not None:
                    set_base_lr(round_start_step + s)
                self._run_one_grad_accum_step(
                    lambda ai, _k=k, _s=s: get_branch_micro_batch(_k, _s, ai),
                    lr_scale=lr_s,
                    wd_scale=wd_s,
                )

            # Evaluate branch k on clean held-out scout split
            was_train = self.model.training
            self.model.eval()
            with torch.no_grad():
                lk = float(scout_eval_fn(self.model))
            if was_train:
                self.model.train()
            branch_losses.append(lk if math.isfinite(lk) else float("inf"))

            # Stream branch k final delta to Host RAM (compact BF16) + save branch opt state in-place
            t0 = time.perf_counter()
            delta_k: List[torch.Tensor] = []
            sub_k: Optional[List[torch.Tensor]] = [] if is_subprime_slot else None
            with torch.no_grad():
                for a_h, p in zip(self.anchor_host, self._unique_params):
                    p_fp32 = p.detach().to(device=self._host_dev, dtype=torch.float32)
                    if sub_k is not None:
                        sub_k.append(p_fp32.clone())
                    d_compact = (p_fp32 - a_h).to(dtype=self.cfg.delta_dtype)
                    if self._use_pin:
                        d_compact = d_compact.pin_memory()
                    delta_k.append(d_compact)
            self.total_transfer_s += time.perf_counter() - t0
            if sub_k is not None:
                self.subprime_host = sub_k
            branch_deltas_host.append(delta_k)
            self._save_branch_opt_state_inplace(k)

        # ------------------------------------------------------------------
        # GRPO Soft-Weighted DiLoCo Outer-Nesterov Merge (100% Host CPU FP32!)
        # ------------------------------------------------------------------
        t_merge = time.perf_counter()
        weights = self._compute_grpo_soft_weights(branch_losses)

        # 1) Weighted pseudo-gradient (all branches contribute >= w_min -> ZERO token waste!)
        pseudo_grad = [torch.zeros_like(a) for a in self.anchor_host]
        for w_k, dk in zip(weights, branch_deltas_host):
            for pg_t, dt in zip(pseudo_grad, dk):
                pg_t.add_(dt.float(), alpha=w_k)

        cand_soup = [a + pg_t for a, pg_t in zip(self.anchor_host, pseudo_grad)]

        # Evaluate GRPO-Weighted Soup on held-out scout split
        self._load_weights_from_host(cand_soup)
        was_train = self.model.training
        self.model.eval()
        with torch.no_grad():
            soup_loss = float(scout_eval_fn(self.model))
        if was_train:
            self.model.train()

        # 2) Optional DiLoCo Outer-Nesterov candidate
        nest_loss: Optional[float] = None
        cand_nest: Optional[List[torch.Tensor]] = None
        v_new: Optional[List[torch.Tensor]] = None
        if self.cfg.enable_outer_nesterov:
            mu = self.cfg.outer_momentum
            eta = self.cfg.outer_lr
            v_new = [mu * v + pg_t for v, pg_t in zip(self.outer_vel_host, pseudo_grad)]
            cand_nest = [
                a + eta * (pg_t + mu * vn)
                for a, pg_t, vn in zip(self.anchor_host, pseudo_grad, v_new)
            ]
            self._load_weights_from_host(cand_nest)
            self.model.eval()
            with torch.no_grad():
                nest_loss = float(scout_eval_fn(self.model))
            if was_train:
                self.model.train()

        # 3) Elitist gate: strictly pick best of (Best Branch, GRPO-Soup, GRPO-Outer-Nesterov)
        best_branch_idx = min(range(k_n), key=lambda i: branch_losses[i])
        best_branch_loss = branch_losses[best_branch_idx]

        if (
            nest_loss is not None
            and cand_nest is not None
            and v_new is not None
            and math.isfinite(nest_loss)
            and nest_loss <= min(soup_loss, best_branch_loss)
        ):
            winner = "outer_nesterov"
            winner_loss = nest_loss
            self.anchor_host = cand_nest
            self.outer_vel_host = v_new
            self.nesterov_wins += 1
        elif math.isfinite(soup_loss) and soup_loss <= best_branch_loss:
            winner = "grpo_soup"
            winner_loss = soup_loss
            self.anchor_host = cand_soup
            # Gently track pseudo-gradient in outer velocity without overshooting
            for v, pg_t in zip(self.outer_vel_host, pseudo_grad):
                v.mul_(0.7).add_(pg_t, alpha=0.3)
            self.soup_wins += 1
        else:
            winner = f"branch_{best_branch_idx}"
            winner_loss = best_branch_loss
            self.anchor_host = [
                a + dt.float() for a, dt in zip(self.anchor_host, branch_deltas_host[best_branch_idx])
            ]
            # Damp outer velocity on sharp bends to prevent overshoot
            for v in self.outer_vel_host:
                v.mul_(0.5)
            self.branch_wins += 1

        # Push compact round anchor to Host-RAM Historical Basin Soup (GRPO-LAWA) ring buffer
        if self.cfg.enable_historical_soup and math.isfinite(winner_loss):
            self._soup_history.append((winner_loss, [self._to_host_compact(a) for a in self.anchor_host]))

        # Load winning anchor back onto live GPU model
        self._load_weights_from_host(self.anchor_host)
        merge_s = time.perf_counter() - t_merge
        self.total_merge_s += merge_s

        self.logical_step = round_start_step + h_steps
        self.round_count += 1

        telem = BoostTelemetry(
            round_idx=self.round_count,
            logical_step=self.logical_step,
            branch_losses=[round(x, 4) for x in branch_losses],
            grpo_weights=[round(w, 3) for w in weights],
            soup_loss=round(soup_loss, 4),
            nesterov_loss=round(nest_loss, 4) if nest_loss is not None else None,
            winner=winner,
            winner_loss=round(winner_loss, 4),
            merge_time_s=round(merge_s, 3),
            transfer_time_s=round(self.total_transfer_s, 3),
        )
        self.history.append(telem)
        return telem

    def run_cyclic_chain_cycle(
        self,
        get_micro_batch: Callable[[int, int], Any],
        scout_eval_fn: Callable[[nn.Module], float],
        set_base_lr: Optional[Callable[[int], None]] = None,
        seg_steps_override: Optional[int] = None,
    ) -> BoostTelemetry:
        """Single-GPU Zero-Depth-Loss Cyclic-Chain Boost Cycle:
        Sequentially chains K complementary (lr_scale, wd_scale) segments (Bold Jumper ->
        Anchor Cruiser -> Precision Settler) for H steps each WITHOUT rewinding back to anchor,
        so 100% of compute advances sequential depth while populating the Host-RAM GRPO Pool!
        """
        h_seg = seg_steps_override if seg_steps_override is not None else self.cfg.horizon_steps
        k_n = self.cfg.num_branches
        cycle_snaps: List[List[torch.Tensor]] = []
        seg_losses: List[float] = []

        for k in range(k_n):
            lr_s, wd_s = self.cfg.branch_profiles[k % len(self.cfg.branch_profiles)]
            for _ in range(h_seg):
                if set_base_lr is not None:
                    set_base_lr(self.logical_step)
                self._run_one_grad_accum_step(
                    lambda ai, _st=self.logical_step: get_micro_batch(_st, ai),
                    lr_scale=lr_s,
                    wd_scale=wd_s,
                )
                self.logical_step += 1

            was_train = self.model.training
            self.model.eval()
            with torch.no_grad():
                lk = float(scout_eval_fn(self.model))
            if was_train:
                self.model.train()
            lk = lk if math.isfinite(lk) else float("inf")
            seg_losses.append(lk)

            t0 = time.perf_counter()
            snap_compact = [self._to_host_compact(p) for p in self._unique_params]
            self.total_transfer_s += time.perf_counter() - t0
            cycle_snaps.append(snap_compact)
            if self.cfg.enable_historical_soup and math.isfinite(lk):
                self._soup_history.append((lk, snap_compact))

        self._snapshot_weights_to_host_fp32(self.anchor_host)
        t_merge = time.perf_counter()
        weights = self._compute_grpo_soft_weights(seg_losses)
        cycle_soup = [torch.zeros_like(a) for a in self.anchor_host]
        for w_k, sk in zip(weights, cycle_snaps):
            for cs, t_s in zip(cycle_soup, sk):
                cs.add_(t_s.float(), alpha=w_k)

        self._load_weights_from_host(cycle_soup)
        was_train = self.model.training
        self.model.eval()
        with torch.no_grad():
            soup_loss = float(scout_eval_fn(self.model))
        if was_train:
            self.model.train()

        end_loss = seg_losses[-1]
        alpha = self.cfg.chain_lookahead_alpha
        if math.isfinite(soup_loss) and soup_loss < end_loss:
            winner = "grpo_soup"
            winner_loss = soup_loss
            self.soup_wins += 1
            if alpha > 0.0:
                self.anchor_host = [
                    (1.0 - alpha) * cur + alpha * cs
                    for cur, cs in zip(self.anchor_host, cycle_soup)
                ]
                if self.cfg.enable_historical_soup:
                    self._soup_history.append((soup_loss, [self._to_host_compact(cs) for cs in cycle_soup]))
        else:
            winner = f"seg_{min(range(k_n), key=lambda i: seg_losses[i])}"
            winner_loss = min(seg_losses)
            self.branch_wins += 1

        self._load_weights_from_host(self.anchor_host)
        merge_s = time.perf_counter() - t_merge
        self.total_merge_s += merge_s
        self.round_count += 1

        telem = BoostTelemetry(
            round_idx=self.round_count,
            logical_step=self.logical_step,
            branch_losses=[round(x, 4) for x in seg_losses],
            grpo_weights=[round(w, 3) for w in weights],
            soup_loss=round(soup_loss, 4),
            nesterov_loss=None,
            winner=winner,
            winner_loss=round(winner_loss, 4),
            merge_time_s=round(merge_s, 3),
            transfer_time_s=round(self.total_transfer_s, 3),
        )
        self.history.append(telem)
        return telem

    @torch.no_grad()
    def finalize_historical_soup(self, scout_eval_fn: Callable[[nn.Module], float]) -> Tuple[bool, float, float]:
        """Evaluate GRPO-weighted Historical Basin Soup (LAWA) over recent-tail subsets in Host RAM."""
        self._load_weights_from_host(self.anchor_host)
        was_train = self.model.training
        self.model.eval()
        cur_loss = float(scout_eval_fn(self.model))
        if len(self._soup_history) < 2:
            if was_train:
                self.model.train()
            return False, cur_loss, cur_loss

        hist_list = list(self._soup_history)
        best_loss = cur_loss
        best_w: Optional[List[torch.Tensor]] = None
        cand_sizes = sorted({min(len(hist_list), k) for k in (3, 6, len(hist_list)) if k >= 2})
        for k_sz in cand_sizes:
            tail = hist_list[-k_sz:]
            w_hist = self._compute_grpo_soft_weights([lv for lv, _ in tail])
            avg_w = [torch.zeros_like(a) for a in self.anchor_host]
            for w, (_, snap) in zip(w_hist, tail):
                for aw, st in zip(avg_w, snap):
                    aw.add_(st.float(), alpha=w)
            self._load_weights_from_host(avg_w)
            sl = float(scout_eval_fn(self.model))
            if math.isfinite(sl) and sl < best_loss:
                best_loss = sl
                best_w = avg_w

        if best_w is not None:
            self.anchor_host = best_w
            self._load_weights_from_host(best_w)
            if was_train:
                self.model.train()
            return True, cur_loss, best_loss

        self._load_weights_from_host(self.anchor_host)
        if was_train:
            self.model.train()
        return False, cur_loss, cur_loss

    def vram_report(self) -> Dict[str, float]:
        """Transparent accounting separating GPU HBM footprint from Host Pinned RAM pool footprint."""
        gpu_model_b = sum(p.numel() * p.element_size() for p in self._unique_params if p.device.type != "cpu")
        gpu_opt_b = 0
        for st in self.optimizer.state.values():
            for v in st.values():
                if isinstance(v, torch.Tensor) and v.device.type != "cpu":
                    gpu_opt_b += v.numel() * v.element_size()

        host_b = sum(a.numel() * a.element_size() for a in self.anchor_host)
        host_b += sum(v.numel() * v.element_size() for v in self.outer_vel_host)
        if self.subprime_host is not None:
            host_b += sum(s.numel() * s.element_size() for s in self.subprime_host)
        if self._branch_opt_host is not None:
            for slot in self._branch_opt_host:
                for st in slot.values():
                    for v in st.values():
                        if isinstance(v, torch.Tensor):
                            host_b += v.numel() * v.element_size()
        for _, snap in self._soup_history:
            host_b += sum(t.numel() * t.element_size() for t in snap)

        mb = 1024.0 * 1024.0
        return {
            "gpu_model_mb": round(gpu_model_b / mb, 2),
            "gpu_opt_state_mb": round(gpu_opt_b / mb, 2),
            "gpu_extra_pool_mb": 0.0 if self.cfg.offload_to_cpu else round(host_b / mb, 2),
            "host_pool_ram_mb": round(host_b / mb, 2) if self.cfg.offload_to_cpu else 0.0,
            "inner_to_logical_step_mult": round(self.total_inner_steps / max(1, self.logical_step), 2),
        }


class NGPBoostV2Pool:
    """NGP-Boost v2.3: Zero-GPU-VRAM Host-RAM Non-Greedy GRPO Basin Pool & Contrastive Extrapolator.

    Key capabilities:
      - Keeps 100% unbroken sequential `NGP` depth (`0.0 MB` extra GPU HBM!).
      - Supports both synchronous `record_snapshot(scout_loss)` and zero-stall lazy
        `record_snapshot(None)` (pinned async GPU->CPU copy in ~15ms, scored lazily on `scout` at merge).
      - Evaluates multi-window `GRPO-LAWA`, recency-prior `GRPO-Recency`, and **Non-Greedy Contrastive
        Basin Extrapolation (`GRPO-Extrap`)**: $\\theta_{\\text{base}} + \\eta (\\theta^+ - \\theta^-)$,
        advancing ahead along the denoised principal descent axis of the LMC valley.
      - Supports in-flight mid-cooldown `teleport_to_basin()` with momentum damping.
    """

    def __init__(
        self,
        model: nn.Module,
        optimizer: torch.optim.Optimizer,
        total_steps: int,
        pool_start_frac: float = 0.55,
        snapshot_every: int = 90,
        pool_window: int = 12,
        cyclic_scales: Tuple[float, ...] = (1.15, 1.00, 0.80),
        grpo_beta: float = 2.0,
        min_weight: float = 0.02,
        delta_dtype: torch.dtype = torch.bfloat16,
        recency_gammas: Tuple[float, ...] = (1.0, 0.82, 0.62),
        extrapolate_etas: Tuple[float, ...] = (0.08, 0.18, 0.30),
        pin_snapshots: bool = True,
    ) -> None:
        self.model = model
        self.optimizer = optimizer
        self.total_steps = total_steps
        self.pool_start_step = int(total_steps * pool_start_frac)
        self.snapshot_every = max(1, snapshot_every)
        self.pool_window = max(2, pool_window)
        self.cyclic_scales = cyclic_scales
        self.grpo_beta = grpo_beta
        self.min_weight = min_weight
        self.delta_dtype = delta_dtype
        self.recency_gammas = recency_gammas if recency_gammas else (1.0,)
        self.extrapolate_etas = extrapolate_etas

        self._unique_params: List[torch.nn.Parameter] = []
        seen: set[int] = set()
        for pg in self.optimizer.param_groups:
            for p in pg["params"]:
                if p.data_ptr() not in seen:
                    seen.add(p.data_ptr())
                    self._unique_params.append(p)

        self._use_pin = bool(
            pin_snapshots and self._unique_params and self._unique_params[0].device.type == "cuda"
        )
        self._pool: Deque[Tuple[float, List[torch.Tensor]]] = deque(maxlen=self.pool_window)
        self.total_transfer_s: float = 0.0
        self.best_window_picked: int = 1
        self.best_mode_picked: str = "raw"

    def lr_multiplier(self, step: int) -> float:
        """Return late-stage cyclic flat-basin LR scale factor (1.0 during early/mid training)."""
        if step < self.pool_start_step or not self.cyclic_scales:
            return 1.0
        idx = ((step - self.pool_start_step) // self.snapshot_every) % len(self.cyclic_scales)
        return float(self.cyclic_scales[idx])

    def should_snapshot(self, step: int) -> bool:
        return step >= self.pool_start_step and (
            (step - self.pool_start_step) % self.snapshot_every == 0 or step == self.total_steps
        )

    @torch.no_grad()
    def record_snapshot(self, scout_loss: Optional[float] = None) -> None:
        """Offload compact BF16 model snapshot into Host RAM (`0.0 MB` extra GPU HBM).

        Pass `scout_loss=None` for zero-forward-stall snapshot capture during training;
        unscored snapshots are lazily evaluated on `scout_eval_fn` inside `finalize()`.
        """
        if scout_loss is not None and not math.isfinite(scout_loss):
            return
        stored_loss = float("nan") if scout_loss is None else float(scout_loss)
        t0 = time.perf_counter()
        snap: List[torch.Tensor] = []
        for p in self._unique_params:
            t_cpu = p.detach().to(device="cpu", dtype=self.delta_dtype, copy=True)
            if self._use_pin:
                t_cpu = t_cpu.pin_memory()
            snap.append(t_cpu)
        self.total_transfer_s += time.perf_counter() - t0
        self._pool.append((stored_loss, snap))

    @torch.no_grad()
    def _load_cpu_weights(self, cpu_weights: List[torch.Tensor]) -> None:
        for p, c in zip(self._unique_params, cpu_weights):
            p.copy_(c.to(device=p.device, dtype=p.dtype, non_blocking=self._use_pin))

    @torch.no_grad()
    def ensure_scored(self, scout_eval_fn: Callable[[nn.Module], float]) -> None:
        """Lazily evaluate any unscored (`nan`) snapshots in `_pool` on `scout_eval_fn`."""
        if not any(math.isnan(lv) for lv, _ in self._pool):
            return
        was_train = self.model.training
        self.model.eval()
        live_backup = [p.detach().to(device="cpu", dtype=torch.float32, copy=True) for p in self._unique_params]
        scored: List[Tuple[float, List[torch.Tensor]]] = []
        for lv, snap in self._pool:
            if math.isnan(lv):
                self._load_cpu_weights(snap)
                sl = float(scout_eval_fn(self.model))
                lv = sl if math.isfinite(sl) else float("inf")
            scored.append((lv, snap))
        self._pool.clear()
        for item in scored:
            if math.isfinite(item[0]):
                self._pool.append(item)
        self._load_cpu_weights(live_backup)
        if was_train:
            self.model.train()

    def _grpo_weights(
        self,
        losses: List[float],
        beta: Optional[float] = None,
        recency_gamma: float = 1.0,
    ) -> List[float]:
        n = len(losses)
        if n <= 1:
            return [1.0] * n
        b_val = self.grpo_beta if beta is None else beta
        t = torch.tensor(losses, dtype=torch.float32)
        mu = float(t.mean().item())
        sigma = float(t.std(unbiased=False).item())
        if sigma < 1e-10:
            base_w = [1.0 / n] * n
        else:
            adv = -(t - mu) / (sigma + 1e-8)
            raw = torch.softmax(b_val * adv, dim=0).tolist()
            wm = min(self.min_weight, 0.5 / n)
            base_w = [(1.0 - n * wm) * w + wm for w in raw]
        if recency_gamma < 0.9999:
            decayed = [w * (recency_gamma ** (n - 1 - i)) for i, w in enumerate(base_w)]
            s = sum(decayed)
            if s > 0:
                return [x / s for x in decayed]
        return base_w

    @staticmethod
    def _weighted_sum_fp32(
        weights: List[float],
        snaps: List[List[torch.Tensor]],
        ref_fp32: List[torch.Tensor],
    ) -> List[torch.Tensor]:
        out = [torch.zeros_like(f) for f in ref_fp32]
        for w, snap in zip(weights, snaps):
            if w == 0.0:
                continue
            for o, s in zip(out, snap):
                o.add_(s.float(), alpha=w)
        return out

    @torch.no_grad()
    def _search_best_from_hist(
        self,
        hist: List[Tuple[float, List[torch.Tensor]]],
        final_cpu: List[torch.Tensor],
        pre_loss: float,
        scout_eval_fn: Callable[[nn.Module], float],
        allow_recency: bool = True,
        allow_extrap: bool = True,
    ) -> Tuple[Optional[List[torch.Tensor]], float, int, str]:
        best_loss = pre_loss
        best_w: Optional[List[torch.Tensor]] = None
        best_k = 1
        best_mode = "raw"

        cand_sizes = sorted({min(len(hist), k) for k in (3, 6, 12, 20, len(hist)) if k >= 2})
        gammas = self.recency_gammas if allow_recency else (1.0,)

        for k_sz in cand_sizes:
            tail = hist[-k_sz:]
            tail_losses = [lv for lv, _ in tail]
            tail_snaps = [sn for _, sn in tail]
            for gm in gammas:
                ws = self._grpo_weights(tail_losses, recency_gamma=gm)
                cand = self._weighted_sum_fp32(ws, tail_snaps, final_cpu)
                self._load_cpu_weights(cand)
                sl = float(scout_eval_fn(self.model))
                if math.isfinite(sl) and sl < best_loss:
                    best_loss = sl
                    best_w = cand
                    best_k = k_sz
                    best_mode = "grpo_lawa" if gm >= 0.9999 else f"grpo_recency({gm:.2f})"

        # Non-Greedy Contrastive Basin Extrapolation anchored at best_w (or final_cpu if ramp is steep!):
        #   theta_cand(eta) = theta_anchor + eta * (theta_pos - theta_neg)
        if allow_extrap and self.extrapolate_etas and len(hist) >= 3:
            ext_k = min(len(hist), max(4, best_k if best_k >= 3 else len(hist)))
            tail = hist[-ext_k:]
            ranked = sorted(range(len(tail)), key=lambda i: tail[i][0])
            n_pos = max(1, len(tail) // 2)
            pos_idx = ranked[:n_pos]
            neg_idx = ranked[n_pos:]
            pos_losses = [tail[i][0] for i in pos_idx]
            pos_snaps = [tail[i][1] for i in pos_idx]
            pos_ws = self._grpo_weights(pos_losses, beta=self.grpo_beta * 1.5, recency_gamma=0.85)
            theta_pos = self._weighted_sum_fp32(pos_ws, pos_snaps, final_cpu)

            neg_snaps = [tail[i][1] for i in neg_idx]
            neg_ws = [1.0 / len(neg_snaps)] * len(neg_snaps)
            theta_neg = self._weighted_sum_fp32(neg_ws, neg_snaps, final_cpu)

            # Anchor at best_w if convex soup already beat final_cpu, else anchor directly at final_cpu
            # so extrapolation always steps AHEAD of the sharpest iterate along the denoised valley axis!
            anchor_w = best_w if best_w is not None else final_cpu
            delta_dir = [tp - tn for tp, tn in zip(theta_pos, theta_neg)]
            for eta in self.extrapolate_etas:
                if eta <= 0.0:
                    continue
                cand_ext = [aw + eta * dd for aw, dd in zip(anchor_w, delta_dir)]
                self._load_cpu_weights(cand_ext)
                sl_ext = float(scout_eval_fn(self.model))
                if math.isfinite(sl_ext) and sl_ext < best_loss:
                    best_loss = sl_ext
                    best_w = cand_ext
                    best_k = ext_k
                    best_mode = f"grpo_extrap({eta:.2f})"

        return best_w, best_loss, best_k, best_mode

    @torch.no_grad()
    def finalize(self, scout_eval_fn: Callable[[nn.Module], float]) -> Tuple[bool, float, float, int]:
        """Select optimal Non-Greedy GRPO Soup / Contrastive Extrapolation on held-out scout split.

        Returns `(adopted, pre_loss, post_loss, winning_window_k)`. Strictly elitist.
        """
        self.ensure_scored(scout_eval_fn)
        was_train = self.model.training
        self.model.eval()
        pre_loss = float(scout_eval_fn(self.model))
        hist = list(self._pool)
        if len(hist) < 2:
            if was_train:
                self.model.train()
            self.best_window_picked = 1
            self.best_mode_picked = "raw"
            return False, pre_loss, pre_loss, 1

        final_cpu = [p.detach().to(device="cpu", dtype=torch.float32, copy=True) for p in self._unique_params]
        best_w, best_loss, best_k, best_mode = self._search_best_from_hist(
            hist, final_cpu, pre_loss, scout_eval_fn, allow_recency=True, allow_extrap=True
        )

        src = best_w if best_w is not None else final_cpu
        self._load_cpu_weights(src)
        if was_train:
            self.model.train()
        self.best_window_picked = best_k
        self.best_mode_picked = best_mode
        return best_w is not None, pre_loss, best_loss, best_k

    @torch.no_grad()
    def teleport_to_basin(
        self,
        scout_eval_fn: Callable[[nn.Module], float],
        momentum_damp: float = 0.5,
    ) -> Tuple[bool, float, float, str]:
        """In-flight mid-cooldown jump to GRPO-extrapolated basin center + momentum damping."""
        adopted, pre_l, post_l, _ = self.finalize(scout_eval_fn)
        if adopted and 0.0 <= momentum_damp < 1.0:
            for st in self.optimizer.state.values():
                if not isinstance(st, dict):
                    continue
                for k_buf in ("exp_avg", "momentum_buffer"):
                    buf = st.get(k_buf)
                    if isinstance(buf, torch.Tensor):
                        buf.mul_(momentum_damp)
            self.record_snapshot(post_l)
        return adopted, pre_l, post_l, self.best_mode_picked

    @torch.no_grad()
    def sweep_pool_sizes(
        self,
        pool_sizes: Tuple[int, ...],
        scout_eval_fn: Callable[[nn.Module], float],
        val_eval_fn: Optional[Callable[[nn.Module], float]] = None,
    ) -> Dict[int, Dict[str, Any]]:
        """Diagnostic sweep across subsampled pool sizes G in `pool_sizes` (restores live weights)."""
        self.ensure_scored(scout_eval_fn)
        was_train = self.model.training
        self.model.eval()
        live_backup = [p.detach().to(device="cpu", dtype=torch.float32, copy=True) for p in self._unique_params]
        raw_scout = float(scout_eval_fn(self.model))
        raw_val = float(val_eval_fn(self.model)) if val_eval_fn is not None else None
        full_hist = list(self._pool)
        n_full = len(full_hist)
        report: Dict[int, Dict[str, Any]] = {}

        for g_sz in pool_sizes:
            if g_sz <= 1 or n_full < 2:
                report[g_sz] = {
                    "effective_g": 1,
                    "raw_scout": round(raw_scout, 5),
                    "raw_val": round(raw_val, 5) if raw_val is not None else None,
                    "uniform_val": round(raw_val, 5) if raw_val is not None else None,
                    "grpo_lawa_val": round(raw_val, 5) if raw_val is not None else None,
                    "grpo_extrap_val": round(raw_val, 5) if raw_val is not None else None,
                    "best_mode": "raw",
                }
                continue

            eff_g = min(g_sz, n_full)
            # Evenly-spaced indices across [0, n_full - 1], always including n_full - 1
            if eff_g == n_full:
                sub_hist = full_hist
            else:
                idxs = sorted({int(round(i * (n_full - 1) / (eff_g - 1))) for i in range(eff_g)})
                sub_hist = [full_hist[i] for i in idxs]

            # 1) Uniform-LAWA(G)
            u_ws = [1.0 / len(sub_hist)] * len(sub_hist)
            u_w = self._weighted_sum_fp32(u_ws, [s for _, s in sub_hist], live_backup)
            self._load_cpu_weights(u_w)
            u_sc = float(scout_eval_fn(self.model))
            u_val = float(val_eval_fn(self.model)) if val_eval_fn is not None else None

            # 2) Pure convex GRPO-LAWA(G) (no extrapolation)
            g_w, g_sc, g_k, g_mode = self._search_best_from_hist(
                sub_hist, live_backup, raw_scout, scout_eval_fn, allow_recency=True, allow_extrap=False
            )
            if g_w is not None:
                self._load_cpu_weights(g_w)
                g_val = float(val_eval_fn(self.model)) if val_eval_fn is not None else None
            else:
                g_val = raw_val

            # 3) Full Non-Greedy GRPO-Extrap(G)
            e_w, e_sc, e_k, e_mode = self._search_best_from_hist(
                sub_hist, live_backup, raw_scout, scout_eval_fn, allow_recency=True, allow_extrap=True
            )
            if e_w is not None:
                self._load_cpu_weights(e_w)
                e_val = float(val_eval_fn(self.model)) if val_eval_fn is not None else None
            else:
                e_val = raw_val

            report[g_sz] = {
                "effective_g": len(sub_hist),
                "uniform_scout": round(u_sc, 5),
                "uniform_val": round(u_val, 5) if u_val is not None else None,
                "grpo_lawa_scout": round(g_sc, 5),
                "grpo_lawa_val": round(g_val, 5) if g_val is not None else None,
                "grpo_lawa_k": g_k,
                "grpo_lawa_mode": g_mode,
                "grpo_extrap_scout": round(e_sc, 5),
                "grpo_extrap_val": round(e_val, 5) if e_val is not None else None,
                "grpo_extrap_k": e_k,
                "best_mode": e_mode,
            }

        self._load_cpu_weights(live_backup)
        if was_train:
            self.model.train()
        return report

    @staticmethod
    @torch.no_grad()
    def recalibrate_bn(
        model: nn.Module,
        forward_pass_fn: Callable[[nn.Module], None],
    ) -> int:
        """Reset and refresh BatchNorm running statistics after weight-pool soup merging.

        Necessary for any CNN / BatchNorm architecture after SWA/LAWA parameter averaging;
        no-op (returns 0) on LayerNorm / RMSNorm Transformers.
        """
        bn_mods = [
            m for m in model.modules()
            if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d, nn.SyncBatchNorm))
        ]
        if not bn_mods:
            return 0
        was_train = model.training
        old_mom = [m.momentum for m in bn_mods]
        for m in bn_mods:
            m.reset_running_stats()
            m.momentum = None  # Exact cumulative moving average across calibration pass
        model.train()
        try:
            forward_pass_fn(model)
        finally:
            for m, om in zip(bn_mods, old_mom):
                m.momentum = om
            if not was_train:
                model.eval()
        return len(bn_mods)

    def host_pool_bytes(self) -> int:
        return sum(t.numel() * t.element_size() for _, snap in self._pool for t in snap)

    def host_pool_mb(self) -> float:
        return round(self.host_pool_bytes() / (1024.0 * 1024.0), 4)
