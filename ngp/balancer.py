"""Layer 0 Core Primitives: Multi-Objective & Adversarial Equilibrium Balancers for NGP.

1. `NGPObjectiveBalancer` (Generator / Multi-Loss Bottleneck Controller):
   Designed for multi-objective and adversarial architectures (GAN Vocoders, Audio Codecs,
   VQGAN/VAE-GANs, multi-pillar Pitch/DDSP, PINNs) where heterogeneous sub-losses (e.g.
   shrinking physical losses vs growing multi-family adversarial losses) meet at a shared
   output bottleneck tensor `y_hat` before entering a 0-homogeneous matrix optimizer.
   - Self-Calibrated Deadband Gradient-Share Homeostasis (Inner Loop)
   - Per-Adversary, Per-Sample Null-Space Conflict Projection (Middle Loop)
   - Scout Relative-Stagnation Advantage Tilt (Outer Loop)

2. `NGPDiscriminatorEquilibrium` (Discriminator Internal Self-Balancer):
   Designed for multi-family, multi-sub-discriminator GANs (e.g. 7-period MPD + 3-res MRD):
   - Eliminates hardcoded sub-discriminator count bias (7:3 sum -> 1:1 per-family mean).
   - Tracks per-sub-discriminator Nash separation margin EMA(D_j(real) - D_j(fake)) and
     applies non-greedy deadband damping to overpowering/memorizing sub-discriminators while
     boosting lagging sub-discriminators.
   - Regulates internal `fm / adv` balance per family on the generator side at 0% extra
     discriminator backward cost so runaway feature-matching never drowns adversarial signal.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import torch


@dataclass
class ObjectiveBalancerConfig:
    """Configuration for Layer-0 NGPObjectiveBalancer."""

    enabled: bool = True

    # Automatic natural-share calibration window [calib_start_step, calib_end_step]
    calib_start_step: int = 2000
    calib_end_step: int = 3200
    min_init_share: float = 0.06
    max_init_share: float = 0.55
    adv_min_init_share: float = 0.06
    adv_max_init_share: float = 0.25

    # Inner-loop EMA & non-greedy deadband homeostasis
    ema_beta: float = 0.98
    deadband_ratio: float = 1.15
    inner_lr: float = 0.08
    min_mult: float = 0.20
    max_mult: float = 4.00
    # Optional per-key semantic guardrails (prevent starving spectral/phase critics or hijacking via one block)
    key_min_mult: Optional[Dict[str, float]] = None
    key_max_mult: Optional[Dict[str, float]] = None

    # Scale-invariant gradient-share calibration: eliminates arbitrary raw-norm gaps (e.g. 100x MPD vs Mel)
    # so adversarial blocks actually receive their intended gradient share on `y_hat`.
    scale_normalize_on_calib: bool = False
    adv_target_total_share: Optional[float] = None
    fixed_target_shares: Optional[Dict[str, float]] = None
    # Direction-preserving per-step adversarial spike clamp (0 = disabled, e.g. 3.0 = cap single-batch spike at 3x EMA)
    adv_spike_clip_ratio: float = 0.0

    # Per-adversary, per-sample conflict projection (PCGrad on bottleneck tensor)
    project_adv_conflict: bool = True

    # Outer-loop scout relative-stagnation advantage tilt
    outer_lr: float = 0.20
    outer_share_min_factor: float = 0.65
    outer_share_max_factor: float = 1.50
    scout_ema_beta: float = 0.70

    eps: float = 1e-12


class NGPObjectiveBalancer:
    """Bottleneck-tensor multi-loss gradient balancer with differentiable surrogate output."""

    def __init__(
        self,
        keys: Sequence[str],
        adv_keys: Iterable[str] = ("mpd", "mrd"),
        config: Optional[ObjectiveBalancerConfig] = None,
    ) -> None:
        if len(keys) < 2:
            raise ValueError("NGPObjectiveBalancer requires at least 2 loss keys")
        self.keys: Tuple[str, ...] = tuple(keys)
        self.adv_keys: set[str] = set(adv_keys)
        self.recon_keys: Tuple[str, ...] = tuple(k for k in self.keys if k not in self.adv_keys)
        self.cfg = config or ObjectiveBalancerConfig()

        n = len(self.keys)
        uniform = 1.0 / float(n)
        self.init_shares: Dict[str, float] = {k: uniform for k in self.keys}
        self.target_shares: Dict[str, float] = {k: uniform for k in self.keys}
        self.ema_norms: Dict[str, float] = {}
        self.calib_accum: Dict[str, float] = {k: 0.0 for k in self.keys}
        self.calib_count: int = 0
        self.calibrated: bool = False

        self.log_mults: Dict[str, float] = {k: 0.0 for k in self.keys}
        self.scout_emas: Dict[str, float] = {}
        self.step_count: int = 0
        self.conflict_clip_frac_ema: float = 0.0
        # Backward-compat alias
        self.conflict_Clip_frac_ema: float = 0.0
        self.last_telemetry: Dict[str, float] = {}

    def multipliers(self) -> Dict[str, float]:
        return {k: math.exp(self.log_mults[k]) for k in self.keys}

    def state_dict(self) -> Dict[str, object]:
        return {
            "init_shares": dict(self.init_shares),
            "target_shares": dict(self.target_shares),
            "ema_norms": dict(self.ema_norms),
            "calib_accum": dict(self.calib_accum),
            "calib_count": int(self.calib_count),
            "calibrated": bool(self.calibrated),
            "log_mults": dict(self.log_mults),
            "scout_emas": dict(self.scout_emas),
            "step_count": int(self.step_count),
            "conflict_clip_frac_ema": float(self.conflict_clip_frac_ema),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if not state:
            return
        for attr in ("init_shares", "target_shares", "ema_norms", "calib_accum", "log_mults", "scout_emas"):
            if attr in state and isinstance(state[attr], dict):
                getattr(self, attr).update(
                    {str(k): float(v) for k, v in state[attr].items() if k in self.keys or attr == "scout_emas"}
                )
        if "calib_count" in state:
            self.calib_count = int(state["calib_count"])
        if "calibrated" in state:
            self.calibrated = bool(state["calibrated"])
        if "step_count" in state:
            self.step_count = int(state["step_count"])
        if "conflict_clip_frac_ema" in state:
            self.conflict_clip_frac_ema = float(state["conflict_clip_frac_ema"])
            self.conflict_Clip_frac_ema = self.conflict_clip_frac_ema

    def _key_log_bounds(self, key: str) -> Tuple[float, float]:
        cfg = self.cfg
        kmin = cfg.key_min_mult or {}
        kmax = cfg.key_max_mult or {}
        mn = max(1e-6, float(kmin.get(key, cfg.min_mult)))
        mx = max(mn, float(kmax.get(key, cfg.max_mult)))
        return math.log(mn), math.log(mx)

    def _finalize_calibration(self) -> None:
        cfg = self.cfg
        tot = sum(max(self.calib_accum.get(k, 0.0), 0.0) for k in self.keys)
        if tot <= cfg.eps:
            self.calibrated = True
            return

        if cfg.fixed_target_shares:
            raw_t = {k: max(float(cfg.fixed_target_shares.get(k, 0.0)), cfg.eps) for k in self.keys}
            st = sum(raw_t.values())
            shares = {k: v / max(st, cfg.eps) for k, v in raw_t.items()}
        elif cfg.adv_target_total_share is not None and self.adv_keys and self.recon_keys:
            adv_tot = min(0.80, max(0.02, float(cfg.adv_target_total_share)))
            rec_tot = 1.0 - adv_tot
            adv_list = [k for k in self.keys if k in self.adv_keys]
            per_adv = adv_tot / float(len(adv_list))
            rec_raw = {k: max(self.calib_accum.get(k, 0.0), cfg.eps) for k in self.recon_keys}
            rec_sum = sum(rec_raw.values())
            rec_clamped = {}
            for k in self.recon_keys:
                rel = rec_raw[k] / max(rec_sum, cfg.eps)
                lo = cfg.min_init_share / max(rec_tot, cfg.eps)
                hi = cfg.max_init_share / max(rec_tot, cfg.eps)
                rec_clamped[k] = min(hi, max(lo, rel))
            rc_sum = sum(rec_clamped.values())
            shares = {}
            for k in self.keys:
                if k in self.adv_keys:
                    shares[k] = per_adv
                else:
                    shares[k] = rec_tot * (rec_clamped[k] / max(rc_sum, cfg.eps))
        else:
            raw = {k: max(self.calib_accum.get(k, 0.0), 0.0) / tot for k in self.keys}
            clamped: Dict[str, float] = {}
            for k in self.keys:
                lo = cfg.adv_min_init_share if k in self.adv_keys else cfg.min_init_share
                hi = cfg.adv_max_init_share if k in self.adv_keys else cfg.max_init_share
                clamped[k] = min(hi, max(lo, raw[k]))
            s = sum(clamped.values())
            shares = {k: v / max(s, cfg.eps) for k, v in clamped.items()}

        self.init_shares = dict(shares)
        self.target_shares = dict(shares)

        if cfg.scale_normalize_on_calib:
            # Solve exact initial multipliers so `mult[k] * ema_norm[k] / sum == target_shares[k]`,
            # anchored so the primary recon key stays at mult=1.0 (zero step discontinuity on base LR).
            calib_means = {k: max(self.calib_accum.get(k, 0.0) / float(max(self.calib_count, 1)), cfg.eps) for k in self.keys}
            raw_log = {k: math.log(max(shares[k], cfg.eps) / calib_means[k]) for k in self.keys}
            prim = max(self.recon_keys, key=lambda rk: shares.get(rk, 0.0)) if self.recon_keys else self.keys[0]
            anchor = raw_log[prim]
            for k in self.keys:
                log_lo, log_hi = self._key_log_bounds(k)
                self.log_mults[k] = min(log_hi, max(log_lo, raw_log[k] - anchor))

        self.calibrated = True

    def _update_inner_multipliers(self, raw_norms: Dict[str, float], step: int) -> None:
        cfg = self.cfg
        beta = cfg.ema_beta
        for k in self.keys:
            val = raw_norms.get(k, 0.0)
            if not math.isfinite(val):
                continue
            if k not in self.ema_norms:
                self.ema_norms[k] = val
            else:
                self.ema_norms[k] = beta * self.ema_norms[k] + (1.0 - beta) * val

        if not self.calibrated:
            if step >= cfg.calib_start_step:
                for k in self.keys:
                    self.calib_accum[k] = self.calib_accum.get(k, 0.0) + self.ema_norms.get(k, 0.0)
                self.calib_count += 1
            if step >= cfg.calib_end_step and self.calib_count >= 1:
                self._finalize_calibration()
            return

        mults = self.multipliers()
        eff = {k: mults[k] * max(self.ema_norms.get(k, 0.0), 0.0) for k in self.keys}
        tot_eff = sum(eff.values())
        if tot_eff <= cfg.eps:
            return

        hi = max(1.01, cfg.deadband_ratio)
        lo = 1.0 / hi

        for k in self.keys:
            share = eff[k] / tot_eff
            tgt = max(self.target_shares.get(k, 1.0 / len(self.keys)), cfg.eps)
            ratio = share / tgt
            if ratio > hi:
                delta = -cfg.inner_lr * math.log(ratio / hi)
            elif ratio < lo:
                delta = cfg.inner_lr * math.log(lo / max(ratio, cfg.eps))
            else:
                delta = 0.0
            log_lo, log_hi = self._key_log_bounds(k)
            if delta != 0.0:
                self.log_mults[k] = min(log_hi, max(log_lo, self.log_mults[k] + delta))
            else:
                self.log_mults[k] = min(log_hi, max(log_lo, self.log_mults[k]))

        # Anchor geometric mean of physical reconstruction multipliers to 1.0 so base LR never drifts
        if self.recon_keys and not cfg.scale_normalize_on_calib:
            mean_log_recon = sum(self.log_mults[k] for k in self.recon_keys) / float(len(self.recon_keys))
            for k in self.keys:
                log_lo, log_hi = self._key_log_bounds(k)
                self.log_mults[k] = min(log_hi, max(log_lo, self.log_mults[k] - mean_log_recon))
        elif self.recon_keys and cfg.scale_normalize_on_calib:
            # Anchor primary reconstruction key (largest target share) to 1.0 so non-uniform raw scales stay centered
            prim = max(self.recon_keys, key=lambda rk: self.target_shares.get(rk, 0.0))
            shift = self.log_mults[prim]
            if abs(shift) > 1e-6:
                for k in self.keys:
                    log_lo, log_hi = self._key_log_bounds(k)
                    self.log_mults[k] = min(log_hi, max(log_lo, self.log_mults[k] - shift))

    def combine(
        self,
        y_hat: torch.Tensor,
        losses: Dict[str, torch.Tensor],
        step: Optional[int] = None,
        update_state: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Combine `losses` via bottleneck gradient balancing & per-adversary conflict projection."""
        cfg = self.cfg
        cur_step = self.step_count if step is None else int(step)
        if update_state and step is None:
            self.step_count += 1
        elif update_state and step is not None:
            self.step_count = int(step)

        mults = self.multipliers()
        if (not cfg.enabled) or (not torch.is_grad_enabled()) or (not y_hat.requires_grad):
            total_val = sum(mults[k] * losses[k] for k in self.keys if k in losses)
            return total_val, {f"bal/m_{k}": mults[k] for k in self.keys}

        present_keys = [k for k in self.keys if k in losses and losses[k].requires_grad]
        if len(present_keys) < 2:
            total_val = sum(mults[k] * losses[k] for k in self.keys if k in losses)
            return total_val, {f"bal/m_{k}": mults[k] for k in self.keys}

        raw_grads: Dict[str, torch.Tensor] = {}
        raw_norms: Dict[str, float] = {}
        n_pres = len(present_keys)
        for idx, k in enumerate(present_keys):
            keep = idx < (n_pres - 1)
            gk = torch.autograd.grad(losses[k], y_hat, retain_graph=keep, allow_unused=True)[0]
            if gk is None:
                gk = torch.zeros_like(y_hat)
            else:
                gk = gk.detach()
            raw_grads[k] = gk
            raw_norms[k] = float(gk.float().norm().item())

        if all(math.isfinite(v) for v in raw_norms.values()) and update_state:
            self._update_inner_multipliers(raw_norms, cur_step)
        mults = self.multipliers()

        # Sum physical reconstruction gradients
        g_recon = torch.zeros_like(y_hat, dtype=torch.float32)
        has_recon = False
        adv_grads: List[torch.Tensor] = []
        spike_cap = float(cfg.adv_spike_clip_ratio)
        for k, gk in raw_grads.items():
            mk = float(mults[k])
            if k in self.adv_keys:
                ga = gk.float().mul(mk)
                if spike_cap > 0.0 and k in self.ema_norms:
                    cap_norm = spike_cap * mk * max(self.ema_norms[k], cfg.eps)
                    cur_norm = mk * raw_norms.get(k, 0.0)
                    if cur_norm > cap_norm and cur_norm > cfg.eps:
                        ga.mul_(cap_norm / cur_norm)
                adv_grads.append(ga)
            else:
                g_recon.add_(gk.float(), alpha=mk)
                has_recon = True

        # Independently project EACH adversarial block (e.g. MPD and MRD separately!) per sample
        g_adv_sum = torch.zeros_like(y_hat, dtype=torch.float32)
        conflict_frac = 0.0
        if adv_grads:
            if cfg.project_adv_conflict and has_recon:
                bsz = y_hat.shape[0] if y_hat.ndim >= 2 else 1
                gr_flat = g_recon.reshape(bsz, -1)
                denom = gr_flat.pow(2).sum(dim=1, keepdim=True).add_(cfg.eps)
                c_sum = 0.0
                for ga in adv_grads:
                    ga_flat = ga.reshape(bsz, -1)
                    dots = (ga_flat * gr_flat).sum(dim=1, keepdim=True)
                    cf = float((dots < 0.0).float().mean().item())
                    c_sum += cf
                    if cf > 0.0:
                        proj_scale = torch.clamp(dots, max=0.0) / denom
                        ga_flat = ga_flat - proj_scale * gr_flat
                        ga = ga_flat.reshape_as(ga)
                    g_adv_sum.add_(ga)
                conflict_frac = c_sum / float(len(adv_grads))
                if update_state:
                    self.conflict_clip_frac_ema = 0.95 * self.conflict_clip_frac_ema + 0.05 * conflict_frac
                    self.conflict_Clip_frac_ema = self.conflict_clip_frac_ema
            else:
                for ga in adv_grads:
                    g_adv_sum.add_(ga)

        g_total = (g_recon + g_adv_sum).to(dtype=y_hat.dtype).detach()
        val_detached = sum(float(mults[k]) * losses[k].detach() for k in self.keys if k in losses)
        surrogate = val_detached + (y_hat * g_total).sum() - (y_hat.detach() * g_total).sum()

        tot_eff = sum(mults[k] * raw_norms.get(k, 0.0) for k in self.keys) + cfg.eps
        telem: Dict[str, float] = {"bal/conflict_frac": conflict_frac, "bal/calibrated": float(self.calibrated)}
        for k in self.keys:
            telem[f"bal/m_{k}"] = mults[k]
            telem[f"bal/share_{k}"] = (mults[k] * raw_norms.get(k, 0.0)) / tot_eff
        self.last_telemetry = telem
        return surrogate, telem

    def update_from_scout(self, scout_metrics: Dict[str, float]) -> Dict[str, float]:
        """Outer-loop NGP advantage tilt: gently boost target shares of stagnating physical objectives."""
        cfg = self.cfg
        if not cfg.enabled or not self.calibrated:
            return dict(self.target_shares)

        valid_keys = [
            k for k in self.recon_keys
            if k in scout_metrics and math.isfinite(scout_metrics[k]) and scout_metrics[k] > 0.0
        ]
        if len(valid_keys) < 2:
            return dict(self.target_shares)

        rel_progress: Dict[str, float] = {}
        for k in valid_keys:
            cur = float(scout_metrics[k])
            if k not in self.scout_emas:
                self.scout_emas[k] = cur
            else:
                prev_ema = self.scout_emas[k]
                rel_progress[k] = (prev_ema - cur) / max(abs(prev_ema), cfg.eps)
                self.scout_emas[k] = cfg.scout_ema_beta * prev_ema + (1.0 - cfg.scout_ema_beta) * cur

        if len(rel_progress) < 2:
            return dict(self.target_shares)

        mean_prog = sum(rel_progress.values()) / float(len(rel_progress))
        adv_std = math.sqrt(
            sum((v - mean_prog) ** 2 for v in rel_progress.values()) / float(len(rel_progress))
        )
        if adv_std < 1e-8:
            return dict(self.target_shares)

        budget = sum(self.target_shares[k] for k in valid_keys)
        new_sub: Dict[str, float] = {}
        for k in valid_keys:
            norm_adv = max(-2.0, min(2.0, (rel_progress[k] - mean_prog) / (adv_std + 1e-8)))
            factor = math.exp(-cfg.outer_lr * 0.25 * norm_adv)
            init_s = self.init_shares[k]
            cand = self.target_shares[k] * factor
            new_sub[k] = min(cfg.outer_share_max_factor * init_s, max(cfg.outer_share_min_factor * init_s, cand))

        sub_sum = sum(new_sub.values())
        if sub_sum > cfg.eps:
            for k in valid_keys:
                self.target_shares[k] = budget * (new_sub[k] / sub_sum)

        return dict(self.target_shares)


@dataclass
class DiscEquilibriumConfig:
    """Configuration for D-side per-sub-discriminator Nash margin & internal fm/adv equilibrium."""

    enabled: bool = True
    ema_beta: float = 0.96

    # Healthy Nash separation margin band: D(real) - D(fake) in [margin_lo, margin_hi]
    margin_lo: float = 0.12
    margin_hi: float = 0.28
    k_over: float = 4.0
    k_under: float = 3.0
    min_sub_weight: float = 0.10
    max_sub_weight: float = 1.60

    # Adversarial loss family: "lsgan" (default) or "rplsgan" (Pointwise Relativistic LSGAN: D(real)-D(fake))
    gan_loss_type: str = "lsgan"

    # Family mean normalization (eliminates 7-MPD vs 3-MRD count bias!)
    family_mean_norm: bool = True

    # Internal fm/adv homeostasis inside each family on G-step (0% extra backprop)
    calib_start_step: int = 2000
    calib_end_step: int = 3200
    fm_adv_deadband: float = 1.20
    fm_adv_lr: float = 0.08
    fm_mult_min: float = 0.30
    fm_mult_max: float = 2.50
    eps: float = 1e-8


class NGPDiscriminatorEquilibrium:
    """Adaptive per-sub-discriminator Nash-margin balancer & per-family fm/adv regulator."""

    def __init__(self, config: Optional[DiscEquilibriumConfig] = None) -> None:
        self.cfg = config or DiscEquilibriumConfig()
        self.ema_margins: Dict[str, float] = {}
        self.last_sub_weights: Dict[str, float] = {}

        # Internal fm/adv ratio regulators per discriminator family (e.g. 'mpd', 'mrd')
        self.ema_fm: Dict[str, float] = {}
        self.ema_adv: Dict[str, float] = {}
        self.fm_ratio_accum: Dict[str, float] = {}
        self.fm_ratio_cnt: Dict[str, int] = {}
        self.fm_ratio_target: Dict[str, float] = {}
        self.fm_log_mult: Dict[str, float] = {}
        self.last_telemetry: Dict[str, float] = {}

    def state_dict(self) -> Dict[str, object]:
        return {
            "ema_margins": dict(self.ema_margins),
            "ema_fm": dict(self.ema_fm),
            "ema_adv": dict(self.ema_adv),
            "fm_ratio_accum": dict(self.fm_ratio_accum),
            "fm_ratio_cnt": dict(self.fm_ratio_cnt),
            "fm_ratio_target": dict(self.fm_ratio_target),
            "fm_log_mult": dict(self.fm_log_mult),
        }

    def load_state_dict(self, state: Dict[str, object]) -> None:
        if not state:
            return
        for attr in ("ema_margins", "ema_fm", "ema_adv", "fm_ratio_accum", "fm_ratio_target", "fm_log_mult"):
            if attr in state and isinstance(state[attr], dict):
                getattr(self, attr).update({str(k): float(v) for k, v in state[attr].items()})
        if "fm_ratio_cnt" in state and isinstance(state["fm_ratio_cnt"], dict):
            self.fm_ratio_cnt.update({str(k): int(v) for k, v in state["fm_ratio_cnt"].items()})

    def _margin_weight(self, margin: float) -> float:
        cfg = self.cfg
        if margin > cfg.margin_hi:
            return max(cfg.min_sub_weight, math.exp(-cfg.k_over * (margin - cfg.margin_hi)))
        if margin < cfg.margin_lo:
            return min(cfg.max_sub_weight, math.exp(cfg.k_under * (cfg.margin_lo - margin)))
        return 1.0

    def compute_d_loss(
        self,
        families: Dict[str, Tuple[Sequence[torch.Tensor], Sequence[torch.Tensor]]],
        update_state: bool = True,
    ) -> Tuple[torch.Tensor, Dict[str, torch.Tensor], Dict[str, float]]:
        """Compute Nash-margin-balanced, family-mean-normalized LSGAN loss for D.

        `families`: e.g. `{"mpd": (y_df_r, y_df_g), "mrd": (y_ds_r, y_ds_g)}`.
        """
        cfg = self.cfg
        fam_losses: Dict[str, torch.Tensor] = {}
        telem: Dict[str, float] = {}
        total: Optional[torch.Tensor] = None

        for fam, (reals, fakes) in families.items():
            n_sub = max(len(reals), 1)
            f_loss: Optional[torch.Tensor] = None
            w_vals: List[float] = []
            m_vals: List[float] = []
            for j, (dr, dg) in enumerate(zip(reals, fakes)):
                dr_f = dr.float()
                dg_f = dg.float()
                if cfg.gan_loss_type == "rplsgan":
                    if dr_f.shape == dg_f.shape:
                        diff = dr_f - dg_f
                        sum_pair = dr_f + dg_f
                    else:
                        diff = dr_f - dg_f.mean()
                        sum_pair = dr_f + dg_f.mean()
                    # Zero-centered Relativistic Pairing LSGAN: uniquely anchors D(real)->+0.5, D(fake)->-0.5
                    # and 0.25 factor matches LSGAN gradient scale so G/D equilibrium stays crisp.
                    l_j = 0.25 * torch.mean((diff - 1.0) ** 2) + 0.10 * torch.mean(sum_pair ** 2)
                else:
                    l_j = torch.mean((1.0 - dr_f) ** 2) + torch.mean(dg_f ** 2)
                key = f"{fam}_{j}"
                if cfg.enabled:
                    cur_m = float((dr_f.mean() - dg_f.mean()).detach().item())
                    if update_state and math.isfinite(cur_m):
                        if key not in self.ema_margins:
                            self.ema_margins[key] = cur_m
                        else:
                            self.ema_margins[key] = cfg.ema_beta * self.ema_margins[key] + (1.0 - cfg.ema_beta) * cur_m
                    ema_m = self.ema_margins.get(key, cur_m)
                    w_j = self._margin_weight(ema_m)
                    self.last_sub_weights[key] = w_j
                    m_vals.append(ema_m)
                    w_vals.append(w_j)
                    l_j = l_j * w_j
                f_loss = l_j if f_loss is None else (f_loss + l_j)
            assert f_loss is not None
            if cfg.family_mean_norm:
                f_loss = f_loss / float(n_sub)
            fam_losses[fam] = f_loss
            total = f_loss if total is None else (total + f_loss)
            if w_vals:
                telem[f"deq/{fam}_w_min"] = min(w_vals)
                telem[f"deq/{fam}_w_max"] = max(w_vals)
                telem[f"deq/{fam}_margin_mean"] = sum(m_vals) / float(len(m_vals))
                telem[f"deq/{fam}_margin_max"] = max(m_vals)

        assert total is not None
        self.last_telemetry = telem
        return total, fam_losses, telem

    def compute_g_adv_loss(
        self,
        reals: Sequence[torch.Tensor],
        fakes: Sequence[torch.Tensor],
    ) -> torch.Tensor:
        """Generator adversarial loss matching `cfg.gan_loss_type` (sum over sub-discriminators)."""
        cfg = self.cfg
        total: Optional[torch.Tensor] = None
        for dr, dg in zip(reals, fakes):
            dg_f = dg.float()
            if cfg.gan_loss_type == "rplsgan":
                dr_d = dr.detach().float()
                if dr_d.shape == dg_f.shape:
                    diff = dg_f - dr_d
                else:
                    diff = dg_f - dr_d.mean()
                l_j = 0.25 * torch.mean((diff - 1.0) ** 2)
            else:
                l_j = torch.mean((1.0 - dg_f) ** 2)
            total = l_j if total is None else (total + l_j)
        assert total is not None
        return total

    def combine_g_family(
        self,
        family: str,
        adv_loss: torch.Tensor,
        fm_loss: torch.Tensor,
        n_sub: int,
        step: int,
        update_state: bool = True,
    ) -> torch.Tensor:
        """Normalize a discriminator family's G-step loss by `n_sub` and regulate internal `fm/adv` balance."""
        cfg = self.cfg
        denom = float(max(n_sub, 1)) if cfg.family_mean_norm else 1.0
        adv_n = adv_loss / denom
        fm_n = fm_loss / denom
        if not cfg.enabled:
            return adv_n + fm_n

        adv_v = float(adv_n.detach().float().item())
        fm_v = float(fm_n.detach().float().item())
        if update_state and math.isfinite(adv_v) and math.isfinite(fm_v):
            if family not in self.ema_adv:
                self.ema_adv[family] = max(adv_v, cfg.eps)
                self.ema_fm[family] = max(fm_v, cfg.eps)
            else:
                self.ema_adv[family] = cfg.ema_beta * self.ema_adv[family] + (1.0 - cfg.ema_beta) * max(adv_v, cfg.eps)
                self.ema_fm[family] = cfg.ema_beta * self.ema_fm[family] + (1.0 - cfg.ema_beta) * max(fm_v, cfg.eps)

            cur_ratio = self.ema_fm[family] / max(self.ema_adv[family], cfg.eps)
            if family not in self.fm_ratio_target:
                if step >= cfg.calib_start_step:
                    self.fm_ratio_accum[family] = self.fm_ratio_accum.get(family, 0.0) + cur_ratio
                    self.fm_ratio_cnt[family] = self.fm_ratio_cnt.get(family, 0) + 1
                if step >= cfg.calib_end_step and self.fm_ratio_cnt.get(family, 0) >= 1:
                    self.fm_ratio_target[family] = self.fm_ratio_accum[family] / float(self.fm_ratio_cnt[family])
            else:
                lm = self.fm_log_mult.get(family, 0.0)
                eff_ratio = math.exp(lm) * cur_ratio
                tgt = max(self.fm_ratio_target[family], cfg.eps)
                dev = eff_ratio / tgt
                hi = max(1.01, cfg.fm_adv_deadband)
                lo = 1.0 / hi
                if dev > hi:
                    lm -= cfg.fm_adv_lr * math.log(dev / hi)
                elif dev < lo:
                    lm += cfg.fm_adv_lr * math.log(lo / max(dev, cfg.eps))
                self.fm_log_mult[family] = min(math.log(cfg.fm_mult_max), max(math.log(cfg.fm_mult_min), lm))

        fm_mult = math.exp(self.fm_log_mult.get(family, 0.0))
        return adv_n + fm_mult * fm_n
