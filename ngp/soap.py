"""Dimension-capped SOAP (Shampoo with Adam in the Preconditioner's Eigenbasis) for NGP.

Trades extra optimizer-state VRAM (L, R Kronecker factors + eigenbases Q_L, Q_R + eigenbasis
second-moment V) to dramatically cut total training steps on anisotropic / ill-conditioned
2D+ matrices, while capping max_precond_dim and using sign-preserving QR subspace iteration
so eigendecomposition never becomes a wall-clock bottleneck.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import torch


def _safe_eigh(mat: torch.Tensor, fallback: Optional[torch.Tensor] = None) -> torch.Tensor:
    """Compute descending-eigenvalue orthonormal eigenvectors safely across CPU/CUDA/MPS.

    Hardened against cuSOLVER error 129 on ultra-ill-conditioned matrices (e.g. stiff PINNs
    with kappa >= 1e8): escalates to float64 with trace-scaled Tikhonov jitter before falling
    back cleanly to `fallback` or identity.
    """
    orig_device = mat.device
    sym = 0.5 * (mat.float() + mat.float().mT)
    if not torch.isfinite(sym).all():
        return fallback.clone() if fallback is not None else torch.eye(mat.shape[0], device=orig_device, dtype=torch.float32)

    if orig_device.type == "mps":
        try:
            _, vecs = torch.linalg.eigh(sym.cpu())
            return vecs.flip(dims=(-1,)).to(device=orig_device, dtype=torch.float32)
        except RuntimeError:
            pass
    else:
        try:
            _, vecs = torch.linalg.eigh(sym)
            return vecs.flip(dims=(-1,)).to(dtype=torch.float32)
        except RuntimeError:
            pass

    # Robust escalation: CPU float64 + adaptive trace-scaled Tikhonov damping
    n = sym.shape[0]
    sym64 = sym.detach().to(device="cpu", dtype=torch.float64)
    scale = max(float(sym64.diagonal().abs().mean().item()), 1e-12)
    eye64 = torch.eye(n, dtype=torch.float64)
    for jitter in (1e-8, 1e-6, 1e-4, 1e-2, 1e-1):
        try:
            _, vecs64 = torch.linalg.eigh(sym64 + (jitter * scale) * eye64)
            return vecs64.flip(dims=(-1,)).to(device=orig_device, dtype=torch.float32)
        except RuntimeError:
            continue

    return fallback.clone() if fallback is not None else torch.eye(n, device=orig_device, dtype=torch.float32)


def _qr_power_update(
    cov: torch.Tensor,
    q_prev: torch.Tensor,
    eps: float = 1e-8,
) -> torch.Tensor:
    """Sign-preserving QR simultaneous iteration to update eigenbasis without sign flips."""
    orig_device = cov.device
    sym = 0.5 * (cov.float() + cov.float().mT)
    q = q_prev.float()

    # Sort columns by current Rayleigh quotient so eigenbasis tracks descending spectrum
    proj = sym @ q
    rq = (q * proj).sum(dim=0)
    order = torch.argsort(rq, descending=True)
    q_sorted = q[:, order]
    prod = sym @ q_sorted

    try:
        if orig_device.type == "mps":
            q_new, r = torch.linalg.qr(prod.cpu())
            signs = torch.where(torch.diagonal(r) >= 0, 1.0, -1.0)
            q_new = (q_new * signs.unsqueeze(0)).to(device=orig_device, dtype=torch.float32)
        else:
            q_new, r = torch.linalg.qr(prod)
            signs = torch.where(torch.diagonal(r) >= 0, 1.0, -1.0)
            q_new = (q_new * signs.unsqueeze(0)).to(dtype=torch.float32)
    except RuntimeError:
        return _safe_eigh(sym + eps * torch.eye(sym.shape[0], device=sym.device, dtype=sym.dtype), fallback=q)

    # Fallback to hardened eigh if numerical degeneracy occurred
    if not torch.isfinite(q_new).all():
        return _safe_eigh(sym + eps * torch.eye(sym.shape[0], device=sym.device, dtype=sym.dtype), fallback=q)
    return q_new


@torch.no_grad()
def soap_matrix_step(
    g_fp32: torch.Tensor,
    m_eff_fp32: torch.Tensor,
    state: Dict[str, Any],
    step_num: int,
    beta1: float,
    beta2: float,
    shampoo_beta: float,
    precondition_frequency: int,
    max_precond_dim: int,
    eps: float,
    commit_inplace: bool,
) -> Tuple[torch.Tensor, Dict[str, Any]]:
    """Compute SOAP preconditioned update U = Q_L * (M' / (sqrt(V_hat) + eps)) * Q_R^T.

    Supports one-sided preconditioning automatically if one dimension exceeds `max_precond_dim`.
    Does not mutate `state` when `commit_inplace=False`.
    """
    orig_shape = g_fp32.shape
    g2d = g_fp32.reshape(orig_shape[0], -1)
    m2d = m_eff_fp32.reshape(orig_shape[0], -1)
    d_out, d_in = g2d.shape
    device = g2d.device

    use_left = d_out <= max_precond_dim
    use_right = d_in <= max_precond_dim

    updates_state: Dict[str, Any] = {} if not commit_inplace else state

    # 1. Update Kronecker covariance accumulators L = G G^T, R = G^T G
    q_l: Optional[torch.Tensor] = state.get("soap_Q_L")
    q_r: Optional[torch.Tensor] = state.get("soap_Q_R")
    need_basis_update = (step_num == 1) or (step_num % max(1, precondition_frequency) == 0)

    if use_left:
        cov_l_curr = g2d @ g2d.mT
        l_prev = state.get("soap_L")
        if l_prev is None:
            l_mat = cov_l_curr.clone()
        elif commit_inplace:
            l_mat = l_prev.mul_(shampoo_beta).add_(cov_l_curr, alpha=1.0 - shampoo_beta)
        else:
            l_mat = l_prev.mul(shampoo_beta).add(cov_l_curr, alpha=1.0 - shampoo_beta)
        updates_state["soap_L"] = l_mat

        if need_basis_update or q_l is None:
            reg_l = l_mat + (eps * torch.eye(d_out, device=device, dtype=torch.float32))
            q_l = _safe_eigh(reg_l) if q_l is None else _qr_power_update(reg_l, q_l, eps=eps)
        updates_state["soap_Q_L"] = q_l

    if use_right:
        cov_r_curr = g2d.mT @ g2d
        r_prev = state.get("soap_R")
        if r_prev is None:
            r_mat = cov_r_curr.clone()
        elif commit_inplace:
            r_mat = r_prev.mul_(shampoo_beta).add_(cov_r_curr, alpha=1.0 - shampoo_beta)
        else:
            r_mat = r_prev.mul(shampoo_beta).add(cov_r_curr, alpha=1.0 - shampoo_beta)
        updates_state["soap_R"] = r_mat

        if need_basis_update or q_r is None:
            reg_r = r_mat + (eps * torch.eye(d_in, device=device, dtype=torch.float32))
            q_r = _safe_eigh(reg_r) if q_r is None else _qr_power_update(reg_r, q_r, eps=eps)
        updates_state["soap_Q_R"] = q_r

    # 2. Project gradient and momentum into rotated eigenbasis
    g_rot = g2d
    m_rot = m2d
    if q_l is not None:
        g_rot = q_l.mT @ g_rot
        m_rot = q_l.mT @ m_rot
    if q_r is not None:
        g_rot = g_rot @ q_r
        m_rot = m_rot @ q_r

    # 3. Update elementwise second-moment accumulator in eigenbasis
    v_prev = state.get("soap_V")
    if v_prev is None:
        v_rot = g_rot.pow(2).mul(1.0 - beta2)
    elif commit_inplace:
        v_rot = v_prev.mul_(beta2).addcmul_(g_rot, g_rot, value=1.0 - beta2)
    else:
        v_rot = v_prev.mul(beta2).addcmul(g_rot, g_rot, value=1.0 - beta2)
    updates_state["soap_V"] = v_rot

    bc1 = 1.0 - (beta1 ** step_num)
    bc2 = 1.0 - (beta2 ** step_num)
    denom = (v_rot / bc2).sqrt() + eps
    u_rot = (m_rot / bc1) / denom

    # 4. Project back to original parameter space
    u2d = u_rot
    if q_l is not None:
        u2d = q_l @ u2d
    if q_r is not None:
        u2d = u2d @ q_r.mT

    return u2d.reshape(orig_shape), updates_state
