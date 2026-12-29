"""Automatic parameter geometry router for NGP.

Classifies parameters cleanly across Transformers, CNNs, MLPs, and scientific models:
- `matrix`: Hidden 2D+ weight tensors (Linear / Attention / MLP / Conv2d/3d kernels).
- `diagonal`: 1D vectors, biases, normalization scales, Embeddings, LM/classifier heads,
  small degenerate tensors, and tied weights.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
import torch.nn as nn

_DEFAULT_DIAGONAL_NAME_SUBSTRINGS: Tuple[str, ...] = (
    "embed",
    "wte",
    "wpe",
    "tok_embeddings",
    "lm_head",
    "output_head",
    "classifier",
    "cls_head",
    "patch_embed",
    "norm",
    "ln_",
    "bn",
    "bias",
    "a_log",
    "dt_bias",
    "lora_a",
    "lora_b",
    "lora_",
    "loop_gate",
    "halt_gate",
    "message_gate",
    "forget_gate",
    "attn_out_gate",
    "cross_pass_gate",
    "out_gate",
    "head_gate",
    "value_gate",
    "ve_gate",
    "short_conv",
    "depth_q",
    "resid_lambda",
    "x0_lambda",
    "pass_scale",
    "pass_shift",
    "attn_res",
    "newton_gate",
    "hessian_gate",
    "shrinkage_gate",
)

# Exact dotted-path module segments that denote input stems, final output heads, or MoE routers
# (never apply orthogonalization to raw RGB input stems, unnormalized logit heads, or categorical
# expert routers; using exact segment match ensures hidden layers like `multihead`/`q_head`/`fc1`/`c_fc`
# stay `matrix`!)
_DEFAULT_DIAGONAL_EXACT_SEGMENTS: Tuple[str, ...] = (
    "fc",
    "conv1",
    "stem",
    "cls_head",
    "head",
    "router",
)

_NON_OUTPUT_HEAD_SEGMENTS: Tuple[str, ...] = (
    "q_head",
    "k_head",
    "v_head",
    "o_head",
    "attn_head",
    "multi_head",
    "self_attn_head",
)


def _is_output_head_segment(seg: str) -> bool:
    if seg in ("head", "heads"):
        return True
    if (seg.endswith("_head") or seg.endswith("_heads")) and seg not in _NON_OUTPUT_HEAD_SEGMENTS:
        return True
    return False


# Fused 2D Transformer projection segment names auto-partitioned along dim=0 into independent
# geometric sub-blocks (Law L1: prevents cross-subspace coupling & sqrt(k) Moonlight RMS inflation).
_DEFAULT_FUSED_QKV_SEGMENTS: Tuple[str, ...] = (
    "c_attn",
    "qkv_proj",
    "wqkv",
    "qkv",
    "in_proj_weight",
)

_DEFAULT_FUSED_GLU_SEGMENTS: Tuple[str, ...] = (
    "gate_up_proj",
    "w12",
    "fc_gate_up",
    "up_gate_proj",
    "kv_proj",
)

_NORM_MODULE_TYPES = (
    nn.BatchNorm1d,
    nn.BatchNorm2d,
    nn.BatchNorm3d,
    nn.SyncBatchNorm,
    nn.LayerNorm,
    nn.GroupNorm,
    nn.InstanceNorm1d,
    nn.InstanceNorm2d,
    nn.InstanceNorm3d,
)

_CONV_MODULE_TYPES = (
    nn.Conv1d,
    nn.Conv2d,
    nn.Conv3d,
)

_CONV_TRANSPOSE_MODULE_TYPES = (
    nn.ConvTranspose1d,
    nn.ConvTranspose2d,
    nn.ConvTranspose3d,
)


@dataclass
class RoutingSummary:
    matrix_tensors: int = 0
    matrix_numel: int = 0
    embedding_tensors: int = 0
    embedding_numel: int = 0
    diagonal_decay_tensors: int = 0
    diagonal_decay_numel: int = 0
    diagonal_nodecay_tensors: int = 0
    diagonal_nodecay_numel: int = 0

    def as_dict(self) -> Dict[str, int]:
        return {
            "matrix_tensors": self.matrix_tensors,
            "matrix_numel": self.matrix_numel,
            "embedding_tensors": self.embedding_tensors,
            "embedding_numel": self.embedding_numel,
            "diagonal_decay_tensors": self.diagonal_decay_tensors,
            "diagonal_decay_numel": self.diagonal_decay_numel,
            "diagonal_nodecay_tensors": self.diagonal_nodecay_tensors,
            "diagonal_nodecay_numel": self.diagonal_nodecay_numel,
        }


def _collect_embedding_param_ids(model: nn.Module) -> Set[int]:
    ids: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, nn.Embedding):
            for p in mod.parameters(recurse=False):
                ids.add(id(p))
    return ids


def _collect_norm_param_ids(model: nn.Module) -> Set[int]:
    ids: Set[int] = set()
    for mod in model.modules():
        is_rms_norm = type(mod).__name__.lower().endswith("rmsnorm")
        if isinstance(mod, _NORM_MODULE_TYPES) or is_rms_norm:
            for p in mod.parameters(recurse=False):
                ids.add(id(p))
    return ids


def _collect_input_stem_param_ids(model: nn.Module) -> Set[int]:
    """Identify raw physical input stem convolutions (e.g. RGB/grayscale in_channels <= 3)."""
    ids: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _CONV_MODULE_TYPES) and getattr(mod, "in_channels", 999) <= 3:
            for p in mod.parameters(recurse=False):
                ids.add(id(p))
    return ids


def _collect_conv_transpose_param_ids(model: nn.Module) -> Set[int]:
    """Identify ConvTranspose1d/2d/3d weight tensors whose layout is (C_in, C_out/g, *K)."""
    ids: Set[int] = set()
    for mod in model.modules():
        if isinstance(mod, _CONV_TRANSPOSE_MODULE_TYPES):
            for pname, p in mod.named_parameters(recurse=False):
                if p.ndim >= 3 and not pname.endswith("weight_g"):
                    ids.add(id(p))
    return ids


def _collect_conv_group_info(model: nn.Module) -> Dict[int, Tuple[int, int, int]]:
    """Map grouped/depthwise Conv & ConvTranspose weight param IDs -> (groups, in_channels, out_channels)."""
    info: Dict[int, Tuple[int, int, int]] = {}
    for mod in model.modules():
        if isinstance(mod, (_CONV_MODULE_TYPES, _CONV_TRANSPOSE_MODULE_TYPES)):
            g = int(getattr(mod, "groups", 1))
            if g > 1:
                cin = int(mod.in_channels)
                cout = int(mod.out_channels)
                for pname, p in mod.named_parameters(recurse=False):
                    if p.ndim >= 3 and not pname.endswith("weight_g"):
                        info[id(p)] = (g, cin, cout)
    return info


def classify_parameters(
    model: nn.Module,
    weight_decay: float = 0.01,
    lr: Optional[float] = None,
    min_matrix_dim: int = 4,
    auto_no_decay: bool = True,
    diagonal_name_substrings: Sequence[str] = _DEFAULT_DIAGONAL_NAME_SUBSTRINGS,
    diagonal_exact_segments: Sequence[str] = _DEFAULT_DIAGONAL_EXACT_SEGMENTS,
    route_input_stems_diagonal: bool = True,
    detect_conv_transpose: bool = True,
    detect_conv_groups: bool = True,
    auto_split_fused_llm: bool = True,
    fused_qkv_segments: Sequence[str] = _DEFAULT_FUSED_QKV_SEGMENTS,
    fused_glu_segments: Sequence[str] = _DEFAULT_FUSED_GLU_SEGMENTS,
    matrix_blocks_map: Optional[Dict[str, int]] = None,
    split_sizes_map: Optional[Dict[str, Sequence[int]]] = None,
    embedding_weight_decay: Optional[float] = None,
    no_decay_output_head: bool = False,
    force_matrix_names: Optional[Iterable[str]] = None,
    force_diagonal_names: Optional[Iterable[str]] = None,
    include_frozen: bool = False,
    return_summary: bool = False,
) -> List[Dict[str, Any]] | Tuple[List[Dict[str, Any]], RoutingSummary]:
    """Build parameter groups for `NGPOptimizer` with automatic geometry routing.

    Handles standard dense layers, fused LLM projections (`c_attn` QKV 3-way & `gate_up_proj` 2-way
    block-orthogonalization, plus unequal GQA `split_sizes_map`), ConvTranspose (C_in, C_out, *K)
    axis transposition, depthwise convolutions (routed to `diagonal`), and multi-group convolutions
    (`conv_groups=g` for exact block-diagonal per-group Polar Express & NorMuon).
    """
    force_matrix = set(force_matrix_names or ())
    force_diagonal = set(force_diagonal_names or ())
    embed_ids = _collect_embedding_param_ids(model)
    norm_ids = _collect_norm_param_ids(model)
    stem_ids = _collect_input_stem_param_ids(model) if route_input_stems_diagonal else set()
    conv_t_ids = _collect_conv_transpose_param_ids(model) if detect_conv_transpose else set()
    conv_g_info = _collect_conv_group_info(model) if detect_conv_groups else {}
    exact_seg_set = set(diagonal_exact_segments)
    qkv_seg_set = set(fused_qkv_segments)
    glu_seg_set = set(fused_glu_segments)
    mb_map = dict(matrix_blocks_map or {})
    ss_map: Dict[str, Tuple[int, ...]] = {
        k: tuple(int(x) for x in v) for k, v in (split_sizes_map or {}).items()
    }

    # Buckets keyed by (is_conv_transpose, conv_groups, matrix_blocks, split_sizes)
    matrix_buckets: Dict[
        Tuple[bool, int, int, Optional[Tuple[int, ...]]], List[torch.nn.Parameter]
    ] = {}
    embedding_params: List[torch.nn.Parameter] = []
    diag_decay_params: List[torch.nn.Parameter] = []
    diag_nodecay_params: List[torch.nn.Parameter] = []
    seen_ids: Set[int] = set()
    summary = RoutingSummary()

    for name, param in model.named_parameters():
        if not include_frozen and not param.requires_grad:
            continue
        pid = id(param)
        if pid in seen_ids:
            continue
        seen_ids.add(pid)

        lower = name.lower()
        segments = lower.split(".")
        # Strip transparent wrapper prefixes (DDP `module.` / torch.compile `_orig_mod.`)
        eff_segments = list(segments)
        while len(eff_segments) > 2 and eff_segments[0] in ("module", "_orig_mod"):
            eff_segments.pop(0)
        is_root_readout_name = (
            len(eff_segments) == 2
            and eff_segments[0] in ("proj", "output", "logits", "readout")
        )
        is_root_readout = (
            is_root_readout_name
            and param.ndim == 2
            and param.shape[0] > 2 * param.shape[1]
        )
        is_vocab_aspect = (
            param.ndim == 2
            and max(param.shape[0], param.shape[1]) >= 16384
            and max(param.shape[0], param.shape[1]) >= 12 * max(1, min(param.shape[0], param.shape[1]))
        )
        is_weight_g = lower.endswith(".weight_g") or lower == "weight_g"
        is_embed = (pid in embed_ids) or ("embed" in lower and "patch_embed" not in lower) or ("wte" in lower) or ("wpe" in lower)
        conv_groups = 1
        if pid in conv_g_info:
            conv_groups = conv_g_info[pid][0]

        if name in force_matrix:
            role = "matrix"
        elif name in force_diagonal or is_weight_g:
            role = "diagonal"
        elif is_embed:
            role = "embedding"
        else:
            is_norm = pid in norm_ids
            is_stem = pid in stem_ids
            has_diag_name = any(tok in lower for tok in diagonal_name_substrings)
            has_exact_seg = any((seg in exact_seg_set) or _is_output_head_segment(seg) for seg in segments)
            if param.ndim < 2 or is_norm or is_stem or has_diag_name or has_exact_seg or is_root_readout or is_vocab_aspect:
                role = "diagonal"
            elif pid in conv_g_info:
                cg, cin, cout = conv_g_info[pid]
                # Depthwise convs (groups == in_channels or groups == out_channels) have 1 channel
                # per group and MUST stay diagonal; degenerate grouped convs likewise stay diagonal.
                is_depthwise = (cg == cin) or (cg == cout)
                d_out_g = cout // cg
                d_in_g = param.numel() // max(cout, 1)
                if is_depthwise or min(d_out_g, d_in_g) < min_matrix_dim:
                    role = "diagonal"
                else:
                    role = "matrix"
            else:
                d_out = param.shape[0]
                d_in = param.numel() // d_out
                role = "matrix" if min(d_out, d_in) >= min_matrix_dim else "diagonal"

        if role == "matrix":
            is_ct = pid in conv_t_ids
            matrix_blocks = 1
            split_sizes: Optional[Tuple[int, ...]] = None
            if name in ss_map:
                cand_ss = ss_map[name]
                if len(cand_ss) > 1 and sum(cand_ss) == param.shape[0] and min(cand_ss) >= min_matrix_dim:
                    split_sizes = cand_ss
            elif name in mb_map:
                cand_mb = int(mb_map[name])
                if cand_mb > 1 and param.shape[0] % cand_mb == 0 and (param.shape[0] // cand_mb) >= min_matrix_dim:
                    matrix_blocks = cand_mb
            elif auto_split_fused_llm and param.ndim == 2 and not is_ct and conv_groups == 1:
                if any(seg in qkv_seg_set for seg in segments) and param.shape[0] == 3 * param.shape[1]:
                    matrix_blocks = 3
                elif (
                    any(seg in glu_seg_set for seg in segments)
                    and param.shape[0] % 2 == 0
                    and (param.shape[0] // 2) >= min_matrix_dim
                ):
                    matrix_blocks = 2

            matrix_buckets.setdefault((is_ct, conv_groups, matrix_blocks, split_sizes), []).append(param)
            summary.matrix_tensors += 1
            summary.matrix_numel += param.numel()
        elif role == "embedding":
            embedding_params.append(param)
            summary.embedding_tensors += 1
            summary.embedding_numel += param.numel()
        else:
            is_out_head = (
                ("lm_head" in lower)
                or ("output_head" in lower)
                or any(_is_output_head_segment(seg) for seg in segments)
                or is_root_readout_name
                or (
                    is_vocab_aspect
                    and len(eff_segments) >= 2
                    and eff_segments[-2] in ("proj", "output", "logits", "readout")
                )
            )
            no_decay = auto_no_decay and (
                param.ndim < 2
                or pid in norm_ids
                or is_weight_g
                or lower.endswith(".bias")
                or lower == "bias"
                or (no_decay_output_head and is_out_head)
            )
            if no_decay:
                diag_nodecay_params.append(param)
                summary.diagonal_nodecay_tensors += 1
                summary.diagonal_nodecay_numel += param.numel()
            else:
                diag_decay_params.append(param)
                summary.diagonal_decay_tensors += 1
                summary.diagonal_decay_numel += param.numel()

    groups: List[Dict[str, Any]] = []
    # Emit standard (False, 1, 1, None) and (True, 1, 1, None) first for full backward compatibility
    ordered_keys = sorted(
        matrix_buckets.keys(),
        key=lambda kv: (kv[3] is not None, kv[3] or (), kv[2], kv[1], kv[0]),
    )
    for is_ct, cg, mb, ss in ordered_keys:
        g_dict: Dict[str, Any] = {
            "params": matrix_buckets[(is_ct, cg, mb, ss)],
            "role": "matrix",
            "conv_transpose": is_ct,
            "weight_decay": weight_decay,
        }
        if cg > 1:
            g_dict["conv_groups"] = cg
        if mb > 1:
            g_dict["matrix_blocks"] = mb
        if ss is not None:
            g_dict["split_sizes"] = ss
        if lr is not None:
            g_dict["lr"] = lr
        groups.append(g_dict)

    if embedding_params:
        # Sparse embeddings (including tied lm_head): pure sparse-safe AdamW + optional slow-EMA & CWD,
        # NO MARS (g_t - g_{t-1} reverses unseen tokens!) and NO Cautious zeroing of rare-token inertia.
        emb_wd = (0.0 if auto_no_decay else weight_decay) if embedding_weight_decay is None else float(embedding_weight_decay)
        g = {
            "params": embedding_params,
            "role": "embedding",
            "weight_decay": emb_wd,
        }
        if lr is not None:
            g["lr"] = lr
        groups.append(g)

    if diag_decay_params:
        g = {"params": diag_decay_params, "role": "diagonal", "weight_decay": weight_decay}
        if lr is not None:
            g["lr"] = lr
        groups.append(g)

    if diag_nodecay_params:
        g = {"params": diag_nodecay_params, "role": "diagonal", "weight_decay": 0.0}
        if lr is not None:
            g["lr"] = lr
        groups.append(g)

    if return_summary:
        return groups, summary
    return groups
