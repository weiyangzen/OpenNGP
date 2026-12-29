"""Comprehensive mathematical and systems unit tests for NGP v2.0."""

from __future__ import annotations

import copy
import math

import pytest
import torch
import torch.nn as nn

from ngp import (
    BoostTelemetry,
    NGPBoost,
    NGPBoostConfig,
    NGPBoostV2Pool,
    NGPConfig,
    NGPOptimizer,
    NGPProber,
    NGPProberConfig,
    NGPSAMWrapper,
    NGPWZoo,
    SAMConfig,
    WZooConfig,
    classify_parameters,
    moonlight_rms_scale,
    orthogonalize_matrix,
    soap_matrix_step,
)
from ngp.prober import extract_generic_dry_run


def test_polar_express_orthogonality_and_moonlight_rms() -> None:
    torch.manual_seed(42)
    # Build an ill-conditioned rectangular matrix (kappa ~ 1e3)
    u, _ = torch.linalg.qr(torch.randn(64, 64))
    v, _ = torch.linalg.qr(torch.randn(128, 128))
    s = torch.logspace(0, -3, steps=64)
    mat = u @ torch.diag(s) @ v[:64, :]

    o_pe_fp32 = orthogonalize_matrix(mat, steps=5, method="polar_express", ortho_dtype="float32")
    o_ns_fp32 = orthogonalize_matrix(mat, steps=5, method="newton_schulz", ortho_dtype="float32")
    o_pe_bf16 = orthogonalize_matrix(mat, steps=5, method="polar_express", ortho_dtype="bfloat16")

    eye = torch.eye(64)
    err_pe = (o_pe_fp32 @ o_pe_fp32.T - eye).norm().item() / math.sqrt(64)
    err_ns = (o_ns_fp32 @ o_ns_fp32.T - eye).norm().item() / math.sqrt(64)
    err_pe_bf16 = (o_pe_bf16.float() @ o_pe_bf16.float().T - eye).norm().item() / math.sqrt(64)

    assert err_pe < 0.30, f"Polar Express fp32 orthogonality error too high: {err_pe}"
    assert err_pe_bf16 < 0.30, f"Polar Express bf16 orthogonality error too high: {err_pe_bf16}"
    assert err_pe < 0.65 * err_ns, f"Expected Polar Express ({err_pe}) much tighter than NS-5 ({err_ns})"
    sv_pe = torch.linalg.svdvals(o_pe_fp32)
    assert 0.95 < sv_pe.median().item() < 1.05, f"Polar Express median singular value off: {sv_pe.median().item()}"

    # Verify Moonlight RMS alignment yields elementwise RMS ~ 0.2 for tall, wide, and Conv2d shapes
    for shape in [(64, 128), (128, 64), (32, 16, 3, 3)]:
        w = torch.randn(shape)
        o = orthogonalize_matrix(w, steps=5, method="polar_express", ortho_dtype="float32")
        scaled = o * moonlight_rms_scale(shape, target_rms=0.2)
        rms = scaled.pow(2).mean().sqrt().item()
        assert 0.15 < rms < 0.25, f"Moonlight RMS mismatch for shape {shape}: got {rms}"


def test_soap_eigenbasis_qr_and_dimension_guard() -> None:
    torch.manual_seed(7)
    # One-sided guard: d_out=16 <= 32, d_in=64 > 32 -> only left Q_L constructed
    state = {}
    for step in range(1, 15):
        g = torch.randn(16, 64)
        u, st_out = soap_matrix_step(
            g_fp32=g,
            m_eff_fp32=g,
            state=state,
            step_num=step,
            beta1=0.9,
            beta2=0.95,
            shampoo_beta=0.9,
            precondition_frequency=5,
            max_precond_dim=32,
            eps=1e-8,
            commit_inplace=True,
        )
        assert u.shape == g.shape
        assert torch.isfinite(u).all()
    assert "soap_Q_L" in state and "soap_Q_R" not in state
    q_l = state["soap_Q_L"]
    ortho_err = (q_l.T @ q_l - torch.eye(16)).norm().item()
    assert ortho_err < 1e-4, f"SOAP QR eigenbasis lost orthogonality: {ortho_err}"


class _MiniNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.embed = nn.Embedding(32, 16)
        self.conv = nn.Conv2d(4, 8, kernel_size=3, padding=1)
        self.bn = nn.BatchNorm2d(8)
        self.drop = nn.Dropout(p=0.3)
        self.fc1 = nn.Linear(16, 16)
        self.norm = nn.LayerNorm(16)
        self.lm_head = nn.Linear(16, 32, bias=False)
        # Tied weight between embed and lm_head
        self.lm_head.weight = self.embed.weight

    def forward(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        x_tok = self.embed(batch["tok"])
        h = self.norm(self.drop(torch.relu(self.fc1(x_tok))))
        logits = self.lm_head(h)
        c = self.bn(self.conv(batch["img"])).mean()
        return logits.pow(2).mean() + c.pow(2)


def test_router_tied_weights_and_classification() -> None:
    model = _MiniNet()
    groups, summary = classify_parameters(model, weight_decay=0.02, return_summary=True)
    # Only conv.weight (8x36) and fc1.weight (16x16) should be routed to matrix
    assert summary.matrix_tensors == 2
    assert summary.embedding_tensors == 1
    # Total unique trainable params: embed(1), conv.w(1), conv.b(1), bn.w(1), bn.b(1), fc1.w(1), fc1.b(1), norm.w(1), norm.b(1) = 9
    total_tensors = (
        summary.matrix_tensors
        + summary.embedding_tensors
        + summary.diagonal_decay_tensors
        + summary.diagonal_nodecay_tensors
    )
    assert total_tensors == 9
    # Verify no duplicate parameter ids across groups
    seen = set()
    for g in groups:
        for p in g["params"]:
            assert id(p) not in seen
            seen.add(id(p))


@pytest.mark.parametrize("mode", ["ngp_normuon", "ngp_soap", "sgd_nesterov", "adamw"])
def test_dry_run_exact_parity_and_no_state_mutation(mode: str) -> None:
    torch.manual_seed(123)
    model_a = nn.Sequential(nn.Linear(16, 24), nn.ReLU(), nn.Linear(24, 8))
    model_b = copy.deepcopy(model_a)

    def make_opt(m: nn.Module) -> torch.optim.Optimizer:
        if mode == "ngp_normuon":
            cfg = NGPConfig.preset("standard", lr=1e-2, weight_decay=0.05)
            return NGPOptimizer(classify_parameters(m, weight_decay=0.05), config=cfg)
        if mode == "ngp_soap":
            cfg = NGPConfig.preset("max_step_soap", lr=1e-2, weight_decay=0.05, soap_precond_freq=3)
            return NGPOptimizer(classify_parameters(m, weight_decay=0.05), config=cfg)
        if mode == "sgd_nesterov":
            return torch.optim.SGD(m.parameters(), lr=1e-2, momentum=0.9, nesterov=True, weight_decay=0.05)
        return torch.optim.AdamW(m.parameters(), lr=1e-2, weight_decay=0.05)

    opt_a = make_opt(model_a)
    opt_b = make_opt(model_b)

    # Run 5 identical warm steps so momentum / second-moment / MARS / AdEMAMix / SOAP state are populated
    for _ in range(5):
        x = torch.randn(8, 16)
        opt_a.zero_grad()
        model_a(x).pow(2).mean().backward()
        opt_a.step()

        opt_b.zero_grad()
        model_b(x).pow(2).mean().backward()
        opt_b.step()

    # Step 6: run dry-run on A, real step on B with lr_scale=1.7
    x = torch.randn(8, 16)
    opt_a.zero_grad()
    model_a(x).pow(2).mean().backward()
    opt_b.zero_grad()
    model_b(x).pow(2).mean().backward()

    # Snapshot state_dict and parameters mapped by name (router groups reorder params!)
    state_before = copy.deepcopy(opt_a.state_dict())
    params_before_by_id = {id(p): p.detach().clone() for p in model_a.parameters()}
    name_by_id_a = {id(p): name for name, p in model_a.named_parameters()}
    params_b_by_name = {name: p for name, p in model_b.named_parameters()}
    scale = 1.7

    if isinstance(opt_a, NGPOptimizer):
        pending = opt_a.compute_dry_run_updates()
        # Verify state NOT mutated during dry-run!
        state_after_dry = opt_a.state_dict()
        for k, st_b in state_before["state"].items():
            for sk, sv in st_b.items():
                av = state_after_dry["state"][k][sk]
                if isinstance(sv, torch.Tensor):
                    assert torch.equal(sv, av), f"Dry-run mutated state tensor {sk}"
                else:
                    assert sv == av, f"Dry-run mutated state scalar {sk}"
        predicted_by_name = {
            name_by_id_a[id(u.param)]: params_before_by_id[id(u.param)] - (u.group_lr * scale) * u.total_dir
            for u in pending
        }
        opt_a.commit_dry_run(pending, lr_scale=scale)
        assert isinstance(opt_b, NGPOptimizer)
        opt_b.step(lr_scale=scale)
    else:
        updates = extract_generic_dry_run(opt_a)
        state_after_dry = opt_a.state_dict()
        for k, st_b in state_before["state"].items():
            for sk, sv in st_b.items():
                av = state_after_dry["state"][k][sk]
                if isinstance(sv, torch.Tensor):
                    assert torch.equal(sv, av)
                else:
                    assert sv == av
        predicted_by_name = {
            name_by_id_a[id(p)]: params_before_by_id[id(p)] - (lr * scale) * d
            for p, lr, d in updates
        }
        for pg in opt_b.param_groups:
            pg["lr"] *= scale
        opt_b.step()

    for name, actual_b in params_b_by_name.items():
        pred = predicted_by_name[name]
        diff = (pred - actual_b.detach()).abs().max().item()
        assert diff < 1e-5, f"Dry-run parity failed for {mode} on {name}: max diff = {diff}"
    # Also verify model_a (commit_dry_run) matches model_b (step) identically!
    for (name, pa), (_, pb) in zip(model_a.named_parameters(), model_b.named_parameters()):
        if isinstance(opt_a, NGPOptimizer):
            diff_ab = (pa.detach() - pb.detach()).abs().max().item()
            assert diff_ab < 1e-5, f"commit_dry_run vs step mismatch for {mode} on {name}: {diff_ab}"


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_probe_bit_exact_restore_bn_and_crn_dropout(dtype: torch.dtype) -> None:
    torch.manual_seed(99)
    model = _MiniNet().to(dtype=dtype)
    model.train()

    batch = {
        "tok": torch.randint(0, 32, (4, 6)),
        "img": torch.randn(4, 4, 8, 8, dtype=dtype),
    }

    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=1e-2))
    prober = NGPProber(
        optimizer=opt,
        model=model,
        loss_fn=lambda m, b: m(b),
        config=NGPProberConfig(probe_interval=1),
    )

    # First backward to get gradients
    loss = model(batch)
    loss.backward()
    pending = opt.compute_dry_run_updates()
    updates = [(u.param, u.group_lr, u.total_dir) for u in pending]

    # Snapshot all unique params + BN running stats
    param_snaps = [p.detach().clone() for p in model.parameters()]
    bn_rm = model.bn.running_mean.detach().clone()
    bn_rv = model.bn.running_var.detach().clone()
    bn_nbt = model.bn.num_batches_tracked.detach().clone()

    # Run 10 consecutive probes without committing
    for _ in range(10):
        prober._run_two_point_probe(batch, updates, is_calibration=False)

    # Bit-exact parameter preservation (even in BF16!)
    for snap, p in zip(param_snaps, model.parameters()):
        assert torch.equal(snap, p.detach()), f"Parameter drifted after probing in {dtype}!"

    # Bit-exact BatchNorm running stats preservation
    assert torch.equal(bn_rm, model.bn.running_mean)
    assert torch.equal(bn_rv, model.bn.running_var)
    assert torch.equal(bn_nbt, model.bn.num_batches_tracked)
    assert model.training is True

    # CRN Dropout invariance check: with zero update direction, L0 == L1 == L2 identically!
    zero_updates = [(p, 1.0, torch.zeros_like(p)) for p, _, _ in updates]
    # Add tiny epsilon dir only to bypass zero-norm guard, check exact CRN via context
    from ngp.prober import _SafeProbeContext
    with _SafeProbeContext(model, batch["img"].device) as ctx:
        ctx.reset_rng()
        v0 = float(model(batch).float().item())
        ctx.reset_rng()
        v1 = float(model(batch).float().item())
    assert v0 == v1, f"CRN dropout mismatch: {v0} vs {v1}"


def test_exact_three_point_quadratic_recovery_and_overshoot_brake() -> None:
    torch.manual_seed(0)
    d = 64
    q, _ = torch.linalg.qr(torch.randn(d, d))
    eigs = torch.logspace(0, 4, steps=d)  # kappa = 1e4
    h_mat = q @ torch.diag(eigs) @ q.T

    class QuadModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.theta = nn.Parameter(torch.randn(d))

        def forward(self, _batch=None) -> torch.Tensor:
            return 0.5 * (self.theta @ (h_mat @ self.theta))

    # Case 1: 10x OVERSIZED initial LR relative to exact steepest-descent step size!
    model = QuadModel()
    loss = model(None)
    loss.backward()
    g = model.theta.grad.detach()
    eta_star_exact = float((g @ g) / (g @ (h_mat @ g)))
    bad_lr = 10.0 * eta_star_exact

    opt = torch.optim.SGD(model.parameters(), lr=bad_lr)
    prober = NGPProber(
        optimizer=opt,
        model=model,
        loss_fn=lambda m, b: m(b),
        config=NGPProberConfig(
            calibration_offsets=(1,),
            damping_rho=1.0,
            brake_rho=1.0,
            alpha_min=0.01,
            alpha_max=20.0,
            calibration_max_log_step_down=math.log(20.0),
        ),
    )
    telem = prober.step(scout_batch=True, train_loss=float(loss.item()))
    assert telem.probed is True
    assert telem.overshoot_brake is True
    # Exact parabola should recover eta_star_exact to < 1e-3 relative error in 1 single probe!
    rel_err = abs(telem.effective_lr - eta_star_exact) / eta_star_exact
    assert rel_err < 1e-3, f"Expected exact quadratic recovery: got {telem.effective_lr} vs {eta_star_exact}"

    # Verify alpha persists on Step 2 (non-probed step!)
    prober.zero_grad()
    loss2 = model(None)
    loss2.backward()
    telem2 = prober.step(scout_batch=True, train_loss=float(loss2.item()))
    assert telem2.probed is False
    assert abs(telem2.alpha - telem.alpha) < 1e-12, "Alpha failed to persist on non-probed step!"


def test_nan_inf_failsafe_and_schedule_free_swap() -> None:
    torch.manual_seed(5)
    model = nn.Linear(8, 4)
    opt = NGPOptimizer(
        classify_parameters(model),
        config=NGPConfig.preset("anytime_sf", lr=1e-2),
    )
    x = torch.randn(4, 8)

    call_idx = {"n": 0}

    def exploding_loss(m: nn.Module, b: torch.Tensor) -> torch.Tensor:
        call_idx["n"] += 1
        # Make s2 (3rd eval) return NaN
        if call_idx["n"] == 3:
            return torch.tensor(float("nan"))
        return m(b).pow(2).mean()

    prober = NGPProber(
        optimizer=opt,
        model=model,
        loss_fn=exploding_loss,
        config=NGPProberConfig(calibration_offsets=(1,)),
    )
    loss = model(x).pow(2).mean()
    loss.backward()
    telem = prober.step(scout_batch=x, train_loss=float(loss.item()))
    assert telem.nonfinite_fallback is True
    assert telem.overshoot_brake is True
    assert telem.alpha < 1.0
    for p in model.parameters():
        assert torch.isfinite(p).all()

    # Schedule-Free eval/train swap check
    y_before = model.weight.detach().clone()
    prober.eval_mode()
    prober.train_mode()
    assert torch.equal(y_before, model.weight.detach())


def test_cautious_sparse_embedding_no_false_boost() -> None:
    """Regression test:
    1) Embedding routed to `embedding` skips MARS anti-gradient reversal when a token disappears on step 2.
    2) Diagonal branch with sparse grads normalizes Cautious ratio strictly over active (g != 0) entries.
    """
    torch.manual_seed(0)
    emb = nn.Embedding(1000, 32)
    opt = NGPOptimizer(
        classify_parameters(emb, weight_decay=0.0),
        config=NGPConfig.preset("standard", lr=1e-2, weight_decay=0.0),
    )
    # Step 1: rows 0..9 active
    emb(torch.arange(10)).pow(2).mean().backward()
    opt.step()
    # Verify embedding route did NOT allocate MARS prev_grad or AdEMAMix m_slow
    st = opt.state[emb.weight]
    assert "prev_grad" not in st and "m_slow" not in st

    # Step 2: diagonal-role sparse tensor must NOT get 4x false Cautious boost
    w = nn.Parameter(torch.randn(1000, 32))
    opt_d = NGPOptimizer(
        [{"params": [w], "role": "diagonal", "weight_decay": 0.0}],
        config=NGPConfig(lr=1e-2, weight_decay=0.0, use_mars=False, use_ademamix=False, use_cautious_update=True),
    )
    w_before = w.detach().clone()
    w[:10].pow(2).mean().backward()
    opt_d.step()
    delta_active = (w[:10].detach() - w_before[:10]).abs().max().item()
    assert abs(delta_active - 1e-2) < 1e-3, f"Sparse diagonal falsely boosted: delta={delta_active}"
    assert torch.equal(w[10:].detach(), w_before[10:])


def test_wzoo_expand_prune_reanchor_and_bn_isolation() -> None:
    torch.manual_seed(7)
    model = nn.Sequential(nn.Linear(8, 12), nn.BatchNorm1d(12), nn.ReLU(), nn.Linear(12, 4))
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=1e-2))
    zoo = NGPWZoo(
        model=model,
        optimizer=opt,
        loss_fn=lambda m, b: m(b).pow(2).mean(),
        config=WZooConfig(best_n=2, max_zoo_size=4, horizon_steps=3, batch_mode="split_batch", warmup_steps=1),
    )
    for step in range(1, 10):
        x = torch.randn(16, 8)
        sx = torch.randn(8, 8)
        _, telem = zoo.step(x, scout_batch=sx)
        if step == 1:
            assert len(zoo.pool) == 1
        elif (step - 1) % 3 == 0:
            assert telem is not None
            assert len(zoo.pool) == 2  # Pruned back to best_n
            # Leader delta_w must be re-anchored to exact zero
            for dw in zoo.pool[0].delta_w:
                assert dw.abs().max().item() < 1e-6
        else:
            assert len(zoo.pool) == 4  # Expanded to max_zoo_size
    assert zoo.round_count == 2
    assert zoo.state_bytes() > 0


def test_wzoo_lazy_refresh_full_batch_mode() -> None:
    """Verify lazy_refresh mode keeps full batch B0 (zero small-batch damage) with amortized low backprop."""
    torch.manual_seed(11)
    model = nn.Sequential(nn.Linear(12, 16), nn.BatchNorm1d(16), nn.GELU(), nn.Linear(16, 4))
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=1e-2))
    zoo = NGPWZoo(
        model=model,
        optimizer=opt,
        loss_fn=lambda m, b: m(b).pow(2).mean(),
        config=WZooConfig(best_n=2, max_zoo_size=4, horizon_steps=4, batch_mode="lazy_refresh", warmup_steps=1),
    )
    x = torch.randn(32, 12)
    sx = torch.randn(16, 12)
    init_loss = float(model(sx).pow(2).mean().item())
    for _ in range(13):
        zoo.step(x, scout_batch=sx)
    final_loss = float(model(sx).pow(2).mean().item())
    assert zoo.round_count == 3
    assert final_loss < init_loss * 0.5, f"lazy_refresh failed to decrease loss: {init_loss} -> {final_loss}"


def test_wzoo_non_greedy_barrier_escape() -> None:
    """Non-convex multi-basin test: W-Zoo's randomized multi-scale jumps + subprime survival escape a local trap."""
    class AsymmetricDoubleWell(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # Start at x = -0.35 near shallow local well (x ~ -1.0, loss ~ 0.6),
            # separated by ridge at x = 0.0 (loss ~ 1.0) from deep global basin at x ~ +1.5 (loss ~ 0.0)
            self.x = nn.Parameter(torch.tensor([-0.35]))

        def forward(self, _batch=None) -> torch.Tensor:
            x = self.x
            # Deep well at x=1.5, shallow local well at x=-1.0
            return 0.35 * (x - 1.5).pow(2) * (x + 1.0).pow(2) - 0.35 * x + 0.8

    # Single-trajectory greedy SGD gets trapped in shallow local well x ~ -1.0
    m_sgd = AsymmetricDoubleWell()
    opt_sgd = torch.optim.SGD(m_sgd.parameters(), lr=0.15)
    for _ in range(40):
        opt_sgd.zero_grad()
        m_sgd().backward()
        opt_sgd.step()
    loss_sgd = float(m_sgd().item())

    # NGP W-Zoo expands randomized multi-scale jumps & keeps subprime diverse branches -> jumps over ridge!
    m_zoo = AsymmetricDoubleWell()
    opt_z = torch.optim.SGD(m_zoo.parameters(), lr=0.15)
    zoo = NGPWZoo(
        model=m_zoo,
        optimizer=opt_z,
        loss_fn=lambda m, b: m(),
        config=WZooConfig(
            best_n=2,
            max_zoo_size=4,
            horizon_steps=3,
            batch_mode="full_batch",
            scale_bands=((2.0, 4.5), (0.5, 0.8), (3.5, 7.0)),
            subprime_loss_tol=0.60,
            seed=42,
        ),
    )
    for _ in range(40):
        zoo.step(None, scout_batch=None)
    loss_zoo = float(m_zoo().item())
    assert loss_zoo < loss_sgd - 0.25, f"Expected W-Zoo ({loss_zoo:.4f}) to escape local well trapped by SGD ({loss_sgd:.4f})"


def test_wzoo_grpo_teleport_elastic_and_cow_vram() -> None:
    """Verify GRPO advantage soup/teleport, elastic pool breathing, BF16 deltas, and CoW VRAM savings."""
    torch.manual_seed(2026)
    model = nn.Sequential(nn.Linear(16, 24), nn.GELU(), nn.Linear(24, 8))
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=2e-2))
    cfg = WZooConfig.preset(
        "grpo_aggressive",
        best_n=2,
        min_zoo_size=6,
        max_zoo_size=12,
        horizon_steps=4,
        delta_dtype=torch.bfloat16,
        cow_opt_state=True,
        max_refresh_branches=3,
        warmup_steps=1,
    )
    zoo = NGPWZoo(
        model=model,
        optimizer=opt,
        loss_fn=lambda m, b: m(b).pow(2).mean(),
        config=cfg,
    )
    x = torch.randn(32, 16)
    sx = torch.randn(16, 16)
    init_loss = float(model(sx).pow(2).mean().item())

    saw_expanded_cow = False
    for step in range(1, 14):
        _, telem = zoo.step(x, scout_batch=sx)
        if step == 2:
            # Right after first expansion, before refresh: active >= 6, unique_opt_states <= best_n!
            vb = zoo.vram_breakdown()
            assert vb["active_members"] >= 6
            assert vb["unique_opt_states"] <= cfg.best_n
            saw_expanded_cow = True
        if telem is not None:
            # After prune, every survivor must have its own strictly independent optimizer state
            surv_ids = [id(m.opt_state) for m in zoo.pool]
            assert len(surv_ids) == cfg.best_n
            assert len(set(surv_ids)) == cfg.best_n
            assert math.isfinite(telem.max_grpo_advantage)

    assert saw_expanded_cow is True
    assert zoo.round_count == 3
    assert zoo.peak_state_bytes >= zoo.state_bytes()
    final_loss = float(model(sx).pow(2).mean().item())
    assert final_loss < init_loss * 0.4, f"grpo_aggressive failed to descend: {init_loss} -> {final_loss}"


def test_wzoo_expand_ratio_and_grpo_contrastive_direction() -> None:
    """Verify expand_ratio computes max_zoo_size=round(best_n*ratio) and GRPO teleport points winner-minus-loser."""
    model = nn.Linear(4, 2, bias=False)
    opt = torch.optim.SGD(model.parameters(), lr=0.1)
    zoo = NGPWZoo(
        model=model,
        optimizer=opt,
        loss_fn=lambda m, b: m(b).pow(2).mean(),
        config=WZooConfig(best_n=2, expand_ratio=5.0, elastic_sizing=False),
    )
    assert zoo.cfg.max_zoo_size == 10
    # Construct synthetic finite group where winner delta=+1, loser delta=-1 -> GRPO teleport > +1
    m_win = copy.deepcopy(zoo.pool[0])
    m_win.delta_w = [torch.ones_like(p) for p in zoo._unique_params]
    m_mid = copy.deepcopy(zoo.pool[0])
    m_mid.delta_w = [torch.zeros_like(p) for p in zoo._unique_params]
    m_lose = copy.deepcopy(zoo.pool[0])
    m_lose.delta_w = [-torch.ones_like(p) for p in zoo._unique_params]
    finite = [(0.1, m_win), (1.0, m_mid), (5.0, m_lose)]
    advs, mu, sigma = zoo._compute_grpo_advantages(finite)
    assert advs[0] > 0 and advs[-1] < 0 and sigma > 0
    tele = zoo._build_grpo_teleport_candidate(finite, advs, sigma)
    assert tele is not None
    # Teleport must step further in the winner direction (+1) away from loser (-1)
    assert float(tele.delta_w[0].mean().item()) > 1.0


def test_ngp_boost_offload_diloco_grpo_and_historical_soup() -> None:
    """Verify NGP-Boost Phase-1 warmup, Host-RAM offload (0 extra GPU pool MB), DiLoCo-GRPO merge, and LAWA soup."""
    torch.manual_seed(2026)
    model = nn.Sequential(nn.Linear(16, 32), nn.LayerNorm(32), nn.GELU(), nn.Linear(32, 8))
    opt = NGPOptimizer(classify_parameters(model, weight_decay=0.02), config=NGPConfig.preset("lean_fsdp", lr=2e-2, weight_decay=0.02))
    cfg = NGPBoostConfig.preset("llm_half_vram", num_branches=3, horizon_steps=4, lmc_warmup_steps=4, soup_window=3)
    boost = NGPBoost(model=model, optimizer=opt, loss_fn=lambda m, b: m(b).pow(2).mean(), config=cfg)

    x_pool = [torch.randn(8, 16) for _ in range(16)]
    x_scout = torch.randn(32, 16)
    init_loss = float(model(x_scout).pow(2).mean().item())

    # Phase 1: LMC warmup (4 steps, grad_accum_steps=2)
    for s in range(cfg.lmc_warmup_steps):
        boost.step_warmup(lambda ai, _s=s: x_pool[(_s * 2 + ai) % len(x_pool)])
    assert boost.logical_step == 4

    # Phase 2: 3 boost rounds x 4 steps x 3 branches
    for r in range(3):
        telem = boost.run_boost_round(
            get_branch_micro_batch=lambda k, s, ai, _r=r: x_pool[(k * 5 + s * 2 + ai + _r) % len(x_pool)],
            scout_eval_fn=lambda m: float(m(x_scout).pow(2).mean().item()),
        )
        assert isinstance(telem, BoostTelemetry)
        assert len(telem.branch_losses) == 3
        assert abs(sum(telem.grpo_weights) - 1.0) < 1e-2
        assert all(w >= cfg.min_branch_weight - 1e-3 for w in telem.grpo_weights)
        assert telem.winner_loss <= min(telem.branch_losses) + 1e-5

    adopted, cur_l, soup_l = boost.finalize_historical_soup(lambda m: float(m(x_scout).pow(2).mean().item()))
    final_loss = float(model(x_scout).pow(2).mean().item())
    assert final_loss <= cur_l + 1e-6
    assert final_loss < init_loss * 0.25, f"NGPBoost failed to descend cleanly: {init_loss} -> {final_loss}"

    rep = boost.vram_report()
    assert rep["gpu_extra_pool_mb"] == 0.0
    assert rep["host_pool_ram_mb"] > 0.0
    assert 2.0 <= rep["inner_to_logical_step_mult"] <= 3.0


def test_ngp_boost_cyclic_chain_zero_depth_loss() -> None:
    """Verify NGP-Boost Cyclic-Chain mode advances 100% sequential depth with 0 extra GPU pool VRAM."""
    torch.manual_seed(77)
    model = nn.Sequential(nn.Linear(12, 24), nn.LayerNorm(24), nn.GELU(), nn.Linear(24, 6))
    opt = NGPOptimizer(classify_parameters(model, weight_decay=0.01), config=NGPConfig.preset("lean_fsdp", lr=2e-2, weight_decay=0.01))
    cfg = NGPBoostConfig.preset("llm_chain_low_vram", num_branches=3, horizon_steps=3, lmc_warmup_steps=3, soup_window=6)
    boost = NGPBoost(model=model, optimizer=opt, loss_fn=lambda m, b: m(b).pow(2).mean(), config=cfg)

    xs = [torch.randn(16, 12) for _ in range(12)]
    x_sc = torch.randn(24, 12)
    init_l = float(model(x_sc).pow(2).mean().item())
    for s in range(3):
        boost.step_warmup(lambda _ai, _s=s: xs[_s % len(xs)])
    for _ in range(2):
        boost.run_cyclic_chain_cycle(
            get_micro_batch=lambda st, _ai: xs[st % len(xs)],
            scout_eval_fn=lambda m: float(m(x_sc).pow(2).mean().item()),
        )
    assert boost.logical_step == 3 + 2 * 9  # 100% sequential depth!
    assert boost.total_inner_steps == boost.logical_step
    boost.finalize_historical_soup(lambda m: float(m(x_sc).pow(2).mean().item()))
    assert float(model(x_sc).pow(2).mean().item()) < init_l * 0.25
    assert boost.vram_report()["gpu_extra_pool_mb"] == 0.0


def test_ngp_boost_v2_decoupled_host_pool() -> None:
    """Verify NGPBoostV2Pool cyclic LR scale, zero-GPU-VRAM Host BF16 snapshots, and elitist multi-window GRPO soup."""
    torch.manual_seed(99)
    model = nn.Sequential(nn.Linear(12, 24), nn.GELU(), nn.Linear(24, 4))
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=2e-2))
    pool = NGPBoostV2Pool(model, opt, total_steps=12, pool_start_frac=0.5, snapshot_every=2, pool_window=4)
    x_sc = torch.randn(32, 12)
    for st in range(1, 13):
        opt.zero_grad()
        model(torch.randn(16, 12)).pow(2).mean().backward()
        opt.step()
        if pool.should_snapshot(st):
            with torch.no_grad():
                pool.record_snapshot(float(model(x_sc).pow(2).mean().item()))
    assert pool.host_pool_mb() > 0.0
    adopted, pre_l, post_l, win_k = pool.finalize(lambda m: float(m(x_sc).pow(2).mean().item()))
    assert post_l <= pre_l + 1e-6
    assert win_k >= 1


def test_batched_polar_express_parity_and_vision_speedrun() -> None:
    """Verify Shape-Grouped Batched Polar Express matches per-layer orthogonalize_matrix to <1e-5, and vision_speedrun works."""
    torch.manual_seed(321)
    m_batched = nn.Sequential(nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 16), nn.ReLU(), nn.Linear(16, 4))
    m_serial = copy.deepcopy(m_batched)
    opt_b = NGPOptimizer(classify_parameters(m_batched), config=NGPConfig.preset("standard", lr=1e-2, use_batched_ortho=True))
    opt_s = NGPOptimizer(classify_parameters(m_serial), config=NGPConfig.preset("standard", lr=1e-2, use_batched_ortho=False))
    for _ in range(4):
        x = torch.randn(8, 16)
        opt_b.zero_grad(); m_batched(x).pow(2).mean().backward(); opt_b.step()
        opt_s.zero_grad(); m_serial(x).pow(2).mean().backward(); opt_s.step()
    for pb, ps in zip(m_batched.parameters(), m_serial.parameters()):
        assert (pb.detach() - ps.detach()).abs().max().item() < 1e-5

    # Smoke-test vision_speedrun (Batched PolarExp + NorMuon + SGDM-Nesterov on BN/Head)
    m_v = nn.Sequential(nn.Conv2d(3, 8, 3, padding=1, bias=False), nn.BatchNorm2d(8), nn.ReLU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(8, 4))
    opt_v = NGPOptimizer(classify_parameters(m_v, weight_decay=2e-2), config=NGPConfig.preset("vision_speedrun", lr=4e-3, weight_decay=2e-2))
    xv = torch.randn(8, 3, 8, 8)
    l0 = float(m_v(xv).pow(2).mean().item())
    for _ in range(10):
        opt_v.zero_grad(); m_v(xv).pow(2).mean().backward(); opt_v.step()
    assert float(m_v(xv).pow(2).mean().item()) < l0 * 0.5


def test_router_stem_and_head_auto_detection() -> None:
    """Verify RGB input stem (`conv1`) & output head (`fc`) auto-route to diagonal while hidden `fc1`/`c_fc`/Conv stay matrix."""
    class _HybridVisionMLP(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(16)
            self.hidden_conv = nn.Conv2d(16, 16, 3, padding=1, bias=False)
            self.mlp = nn.ModuleDict({"fc1": nn.Linear(16, 32, bias=False), "c_fc": nn.Linear(32, 16, bias=False)})
            self.fc = nn.Linear(16, 10)

    model = _HybridVisionMLP()
    groups, summary = classify_parameters(model, weight_decay=0.1, return_summary=True)
    role_by_id = {id(p): (g["role"], g["weight_decay"]) for g in groups for p in g["params"]}
    assert role_by_id[id(model.conv1.weight)] == ("diagonal", 0.1)
    assert role_by_id[id(model.fc.weight)] == ("diagonal", 0.1)
    assert role_by_id[id(model.fc.bias)] == ("diagonal", 0.0)
    assert role_by_id[id(model.bn1.weight)] == ("diagonal", 0.0)
    assert role_by_id[id(model.hidden_conv.weight)] == ("matrix", 0.1)
    assert role_by_id[id(model.mlp["fc1"].weight)] == ("matrix", 0.1)
    assert role_by_id[id(model.mlp["c_fc"].weight)] == ("matrix", 0.1)
    assert summary.matrix_tensors == 3


def test_grad_centralization_batched_parity() -> None:
    """Verify Gradient Centralization yields <1e-5 parity between batched and serial Polar Express."""
    torch.manual_seed(77)
    m_b = nn.Sequential(nn.Linear(16, 16, bias=False), nn.ReLU(), nn.Linear(16, 16, bias=False), nn.ReLU(), nn.Linear(16, 4))
    m_s = copy.deepcopy(m_b)
    opt_b = NGPOptimizer(classify_parameters(m_b), config=NGPConfig.preset("vision_speedrun", lr=1e-2, use_batched_ortho=True))
    opt_s = NGPOptimizer(classify_parameters(m_s), config=NGPConfig.preset("vision_speedrun", lr=1e-2, use_batched_ortho=False))
    for _ in range(3):
        x = torch.randn(8, 16)
        opt_b.zero_grad(); m_b(x).pow(2).mean().backward(); opt_b.step()
        opt_s.zero_grad(); m_s(x).pow(2).mean().backward(); opt_s.step()
    for pb, ps in zip(m_b.parameters(), m_s.parameters()):
        assert (pb.detach() - ps.detach()).abs().max().item() < 1e-5


def test_ngp_sam_wrapper_and_bn_recalibration() -> None:
    """Verify NGPSAMWrapper (ASAM + periodic every_k + start_step + BN freeze) and BN recalibration."""
    torch.manual_seed(55)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
    )
    opt = NGPOptimizer(
        classify_parameters(model, weight_decay=0.1),
        config=NGPConfig.preset("vision_speedrun", lr=4e-3, weight_decay=0.1),
    )
    sam = NGPSAMWrapper(model, opt, config=SAMConfig(rho=0.5, adaptive=True, every_k=2, start_step=2))
    x = torch.randn(16, 3, 8, 8)
    l0 = float(model(x).pow(2).mean().item())
    for _ in range(8):
        sam.step(lambda: model(x).pow(2).mean())
    assert sam.step_count == 8
    assert sam.sam_steps == 3  # steps 2, 4, 6 (0-indexed)
    assert float(model(x).pow(2).mean().item()) < l0 * 0.6
    # Verify BN recalibration updates running stats cleanly
    n_bn = NGPBoostV2Pool.recalibrate_bn(model, lambda m: m(x))
    assert n_bn == 2


def test_ngp_meta_sgdm_nesterov_full_stack() -> None:
    """Verify NGP as a pure Meta-Optimizer wrapping SGDM-Nesterov (ASAM + GC + Prober + BoostV2Pool + BN-Recal)."""
    torch.manual_seed(123)
    model = nn.Sequential(
        nn.Conv2d(3, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.Conv2d(8, 8, 3, padding=1, bias=False),
        nn.BatchNorm2d(8),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(8, 4),
    )
    groups = classify_parameters(model, weight_decay=5e-4)
    # Strip custom 'role' key cleanly when passing to native torch.optim.SGD
    sgd_groups = [{"params": g["params"], "weight_decay": g["weight_decay"]} for g in groups]
    sgd = torch.optim.SGD(sgd_groups, lr=0.1, momentum=0.9, nesterov=True)
    prober = NGPProber(
        sgd,
        model,
        loss_fn=lambda m, b: m(b).pow(2).mean(),
        config=NGPProberConfig(probe_enabled=True, warmup_steps=2, probe_interval=4),
    )
    sam = NGPSAMWrapper(
        model,
        sgd,
        config=SAMConfig(rho=0.5, adaptive=True, eta=0.01, use_grad_centralization=True),
    )
    pool = NGPBoostV2Pool(model, sgd, total_steps=8, pool_start_frac=0.5, snapshot_every=2, pool_window=4)
    x = torch.randn(16, 3, 8, 8)
    l0 = float(model(x).pow(2).mean().item())
    for st in range(1, 9):
        sam.step(lambda: model(x).pow(2).mean(), step_fn=lambda: prober.step(scout_batch=x))
        if pool.should_snapshot(st):
            with torch.no_grad():
                pool.record_snapshot(float(model(x).pow(2).mean().item()))
    assert prober.probe_count >= 1
    adopted, pre_l, post_l, _ = pool.finalize(lambda m: float(m(x).pow(2).mean().item()))
    if adopted:
        NGPBoostV2Pool.recalibrate_bn(model, lambda m: m(x))
    assert post_l <= pre_l + 1e-6
    assert float(model(x).pow(2).mean().item()) < l0 * 0.5


def test_soap_ultra_ill_conditioned_no_crash() -> None:
    """Verify hardened _safe_eigh in SOAP handles rank-1 / kappa=1e12 / repeated-zero matrices without crashing."""
    from ngp.soap import _safe_eigh
    u = torch.randn(32, 1)
    rank1 = u @ u.T  # 31 exact repeated zero eigenvalues + huge condition number
    vecs = _safe_eigh(rank1)
    assert vecs.shape == (32, 32)
    assert torch.isfinite(vecs).all()
    assert (vecs.T @ vecs - torch.eye(32)).norm().item() < 1e-4


def test_prober_no_alpha_death_spiral_under_cosine_decay() -> None:
    """Verify scale-invariant log-alpha EMA & steady_shrink_floor prevent alpha->0.05 death spiral under Cosine LR decay."""
    torch.manual_seed(77)
    model = nn.Linear(16, 8)
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=1e-2))
    prober = NGPProber(
        opt,
        model,
        loss_fn=lambda m, b: (m(b[0]) - b[1]).pow(2).mean(),
        config=NGPProberConfig(
            probe_enabled=True,
            warmup_steps=0,
            calibration_offsets=(1, 2, 3),
            probe_interval=2,
            steady_shrink_floor=0.45,
        ),
    )
    w_true = torch.randn(16, 8)
    for st in range(1, 35):
        # Steep 10x Cosine LR decay + noisy mini-batches
        cur_lr = 1e-2 * (0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * st / 35)))
        for pg in opt.param_groups:
            pg["lr"] = cur_lr
        x = torch.randn(16, 16)
        y = x @ w_true + 0.2 * torch.randn(16, 8)
        xs = torch.randn(16, 16)
        ys = xs @ w_true + 0.2 * torch.randn(16, 8)
        opt.zero_grad()
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        prober.step(scout_batch=(xs, ys), train_loss=float(loss.item()))
    assert prober.alpha_calibrated is not None
    assert prober.alpha >= 0.45 * prober.alpha_calibrated - 1e-6, f"alpha choked below steady floor: {prober.alpha} vs cal {prober.alpha_calibrated}"


def test_vocoder_conv_transpose_routing_and_foreach_parity() -> None:
    """Verify ConvTranspose1d axis transpose, weight_g auto-no-decay, and <1e-5 foreach parity."""
    from torch.nn.utils import weight_norm

    class MiniVocoder(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.conv_pre = weight_norm(nn.Conv1d(16, 16, 3, padding=1))
            self.up = weight_norm(nn.ConvTranspose1d(16, 8, 4, stride=2, padding=1))  # shape (16, 8, 4) -> C_out=8!
            self.res1 = weight_norm(nn.Conv1d(8, 8, 3, padding=1))
            self.res2 = weight_norm(nn.Conv1d(8, 8, 3, padding=1))
            self.conv_post = weight_norm(nn.Conv1d(8, 1, 3, padding=1))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = self.conv_pre(x)
            h = self.up(h)
            h = h + self.res2(torch.relu(self.res1(h)))
            return self.conv_post(h)

    torch.manual_seed(42)
    m_fe = MiniVocoder()
    m_ref = MiniVocoder()
    m_ref.load_state_dict(m_fe.state_dict())

    g_fe = classify_parameters(m_fe, weight_decay=0.002)
    g_ref = classify_parameters(m_ref, weight_decay=0.002)

    # Verify weight_g is diagonal with wd=0.0 and ConvTranspose1d.weight_v is matrix with conv_transpose=True
    info_by_id = {id(p): (g["role"], g.get("conv_transpose", False), g["weight_decay"]) for g in g_fe for p in g["params"]}
    assert info_by_id[id(m_fe.up.weight_v)] == ("matrix", True, 0.002)
    assert info_by_id[id(m_fe.up.weight_g)] == ("diagonal", False, 0.0)
    assert info_by_id[id(m_fe.res1.weight_v)] == ("matrix", False, 0.002)
    assert info_by_id[id(m_fe.conv_post.weight_v)] == ("diagonal", False, 0.002)

    cfg_fe = NGPConfig.preset("vocoder_gan", lr=2e-3, weight_decay=0.002, use_foreach=True)
    cfg_ref = NGPConfig.preset("vocoder_gan", lr=2e-3, weight_decay=0.002, use_foreach=False)
    assert cfg_fe.use_grad_centralization is False, "vocoder_gan must disable GC to preserve DC/low-pass filter gain"
    opt_fe = NGPOptimizer(g_fe, config=cfg_fe)
    opt_ref = NGPOptimizer(g_ref, config=cfg_ref)

    for step in range(1, 6):
        torch.manual_seed(100 + step)
        x = torch.randn(4, 16, 16)
        opt_fe.zero_grad(); m_fe(x).pow(2).mean().backward(); opt_fe.step()
        opt_ref.zero_grad(); m_ref(x).pow(2).mean().backward(); opt_ref.step()

    # ConvTranspose1d (C_in=16, C_out=8, K=4) must track NorMuon row_sq_avg along C_out=8, NOT C_in=16!
    assert opt_fe.state[m_fe.up.weight_v]["row_sq_avg"].shape == (8, 1)
    assert opt_ref.state[m_ref.up.weight_v]["row_sq_avg"].shape == (8, 1)
    assert opt_fe.state[m_fe.up.weight_v]["step"] == 5

    for (n1, p1), (_, p2) in zip(m_fe.named_parameters(), m_ref.named_parameters()):
        diff = (p1.detach() - p2.detach()).abs().max().item()
        assert diff < 1e-5, f"foreach parity mismatch on {n1}: {diff}"


def test_foreach_mixed_embedding_and_matrix_no_double_step() -> None:
    """Verify mixed embedding (fallback) + matrix/diagonal (foreach) groups each step exactly once."""
    class MixedNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(32, 8)
            self.fc = nn.Linear(8, 8)

        def forward(self, idx: torch.Tensor) -> torch.Tensor:
            return self.fc(self.emb(idx))

    torch.manual_seed(9)
    m = MixedNet()
    opt = NGPOptimizer(classify_parameters(m), config=NGPConfig.preset("vocoder_gan", lr=1e-2, use_foreach=True))
    for st in range(1, 4):
        opt.zero_grad()
        m(torch.randint(0, 32, (4, 5))).pow(2).mean().backward()
        opt.step()
        for p in m.parameters():
            assert opt.state[p]["step"] == st


def test_sam_rng_lock_and_max_rel_pert() -> None:
    """Verify NGPSAMWrapper locks RNG across Pass 1 & 2 and caps per-tensor relative perturbation."""
    class StochasticNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.randn(8, 8))
            self.tiny_bias = nn.Parameter(torch.tensor([0.01]))

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            noise = 0.2 * torch.randn_like(x)
            return (x + noise) @ self.w + self.tiny_bias

    torch.manual_seed(0)
    net = StochasticNet()
    opt = torch.optim.SGD(net.parameters(), lr=1e-2)
    sam = NGPSAMWrapper(net, opt, config=SAMConfig(rho=1.0, adaptive=True, eta=0.01, lock_rng=True, max_rel_pert=0.05))
    x = torch.randn(4, 8)

    seen_noises = []

    def closure() -> torch.Tensor:
        n = torch.randn(4, 8)
        seen_noises.append(n.clone())
        return ((x + 0.1 * n) @ net.w + net.tiny_bias).pow(2).mean()

    sam.step(closure)
    assert len(seen_noises) == 2
    assert torch.equal(seen_noises[0], seen_noises[1]), "SAM Pass 1 and Pass 2 RNG were not locked!"

    # Also verify perturbation norm cap directly on tiny_bias by checking weights stayed finite & well-behaved
    assert torch.isfinite(net.tiny_bias).all()
    assert abs(float(net.tiny_bias.item())) < 1.0


def test_router_depthwise_and_grouped_conv_classification() -> None:
    """Depthwise convs MUST route to diagonal; non-degenerate grouped convs keep matrix with conv_groups=g."""
    class HybridConvNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw1d = nn.Conv1d(64, 64, 7, padding=3, groups=64)
            self.dw2d = nn.Conv2d(32, 32, 3, padding=1, groups=32)
            self.dw_wn = nn.utils.weight_norm(nn.Conv1d(32, 32, 5, padding=2, groups=32))
            self.small_grp = nn.Conv1d(8, 8, 3, padding=1, groups=4)        # per-group (2, 6) -> min=2 < 4 -> diagonal
            self.sparse_g4_hi = nn.utils.weight_norm(nn.Conv1d(128, 128, 3, padding=1, groups=4))  # per-group (32, 96)
            self.sparse_g4_lo = nn.utils.weight_norm(nn.Conv1d(16, 16, 3, padding=1, groups=4))    # per-group (4, 12)
            self.grp_ct = nn.ConvTranspose1d(32, 32, 4, stride=2, padding=1, groups=4)             # per-group (8, 32)
            self.dense = nn.Conv1d(32, 32, 3, padding=1)

    m = HybridConvNet()
    groups = classify_parameters(m, weight_decay=0.01)
    role_by_id = {id(p): (g["role"], g.get("conv_groups", 1), g.get("conv_transpose", False)) for g in groups for p in g["params"]}

    # All depthwise & degenerate grouped convs MUST be diagonal (never enter Polar Express!)
    assert role_by_id[id(m.dw1d.weight)][0] == "diagonal"
    assert role_by_id[id(m.dw2d.weight)][0] == "diagonal"
    assert role_by_id[id(m.dw_wn.weight_v)][0] == "diagonal"
    assert role_by_id[id(m.small_grp.weight)][0] == "diagonal"

    # Non-degenerate grouped convs (exact sparse-medium shapes!) stay matrix with exact conv_groups=4
    assert role_by_id[id(m.sparse_g4_hi.weight_v)] == ("matrix", 4, False)
    assert role_by_id[id(m.sparse_g4_lo.weight_v)] == ("matrix", 4, False)
    assert role_by_id[id(m.grp_ct.weight)] == ("matrix", 4, True)
    assert role_by_id[id(m.dense.weight)] == ("matrix", 1, False)


def test_grouped_conv_block_diagonal_zero_coupling_and_wide_orthogonality() -> None:
    """Verify per-group Polar Express has ZERO cross-group coupling and preserves per-group wide row-orthogonality."""
    torch.manual_seed(42)
    # Exact sparse-medium K=3 layer where naive stacking flips (32, 96) wide -> (128, 96) tall!
    conv_a = nn.Conv1d(128, 128, 3, padding=1, groups=4, bias=False)
    conv_b = nn.Conv1d(128, 128, 3, padding=1, groups=4, bias=False)
    conv_b.load_state_dict(conv_a.state_dict())

    cfg = NGPConfig.preset("vocoder_gan", lr=1e-2, weight_decay=0.0, use_foreach=True, ortho_dtype="float32")
    opt_a = NGPOptimizer(classify_parameters(conv_a, weight_decay=0.0), config=cfg)
    opt_b = NGPOptimizer(classify_parameters(conv_b, weight_decay=0.0), config=cfg)

    w0 = conv_a.weight.detach().clone()
    grad_a = torch.randn_like(conv_a.weight)
    grad_b = grad_a.clone()
    # Perturb ONLY group 0 (channels 0..31) by 1000x!
    grad_b[:32] = grad_b[:32] * 1000.0 + 50.0

    conv_a.weight.grad = grad_a
    conv_b.weight.grad = grad_b
    opt_a.step()
    opt_b.step()

    # Groups 1, 2, 3 (channels 32..127) MUST be bit-identical (ZERO cross-group ghost coupling!)
    diff_other_groups = (conv_a.weight.detach()[32:] - conv_b.weight.detach()[32:]).abs().max().item()
    assert diff_other_groups == 0.0, f"Cross-group leakage detected: {diff_other_groups}"

    # Verify exact block-diagonal Polar Express equivalence: each (32, 96) group matches independent
    # orthogonalize_matrix on that group alone (wide axis preserved, NOT flipped tall into (128, 96)!)
    conv_c = nn.Conv1d(128, 128, 3, padding=1, groups=4, bias=False)
    conv_c.load_state_dict({"weight": w0})
    cfg_pure = NGPConfig.preset(
        "vocoder_gan", lr=1e-2, weight_decay=0.0, use_normuon=False, ortho_steps=5,
        use_foreach=True, ortho_dtype="float32",
    )
    opt_c = NGPOptimizer(classify_parameters(conv_c, weight_decay=0.0), config=cfg_pure)
    conv_c.weight.grad = grad_a.clone()
    opt_c.step()

    delta = (w0 - conv_c.weight.detach()) / (1e-2 * (0.2 * (96 ** 0.5)))
    m_eff = grad_a * (1.0 - 0.95) + 0.95 * (grad_a * (1.0 - 0.95))
    for grp_idx in range(4):
        blk = delta[grp_idx * 32 : (grp_idx + 1) * 32].reshape(32, 96)
        ref_blk = orthogonalize_matrix(
            m_eff[grp_idx * 32 : (grp_idx + 1) * 32].reshape(32, 96),
            steps=5, method="polar_express", ortho_dtype="float32",
        )
        assert (blk - ref_blk).abs().max().item() < 1e-5
        sv = torch.linalg.svdvals(blk)
        assert sv.min().item() / sv.max().item() > 0.65, f"Group {grp_idx} poorly conditioned: {sv.min()}/{sv.max()}"


def test_grouped_conv_all_engine_paths_bit_parity() -> None:
    """Verify _step_foreach, batched-ortho fallback, single-param fallback, and dry_run agree on grouped Conv & ConvT."""
    class GroupedMix(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.dw = nn.Conv1d(16, 16, 5, padding=2, groups=16)
            self.g4 = nn.utils.weight_norm(nn.Conv1d(32, 32, 3, padding=1, groups=4))
            self.g4_ct = nn.ConvTranspose1d(32, 32, 4, stride=2, padding=1, groups=4)
            self.dense = nn.Conv1d(32, 32, 3, padding=1)

    torch.manual_seed(123)
    base = GroupedMix()
    grads = [torch.randn_like(p) for p in base.parameters()]

    results = []
    for use_foreach, use_batched, use_dry in [
        (True, True, False),
        (False, True, False),
        (False, False, False),
        (False, True, True),
    ]:
        m = GroupedMix()
        m.load_state_dict(base.state_dict())
        cfg = NGPConfig.preset(
            "vocoder_gan", lr=5e-3, weight_decay=0.002,
            use_foreach=use_foreach, use_batched_ortho=use_batched, ortho_dtype="float32",
        )
        opt = NGPOptimizer(classify_parameters(m, weight_decay=0.002), config=cfg)
        for _ in range(3):
            for p, g in zip(m.parameters(), grads):
                p.grad = g.clone()
            if use_dry:
                pending = opt.compute_dry_run_updates()
                opt.commit_dry_run(pending, lr_scale=1.0)
            else:
                opt.step()
        results.append([p.detach().clone() for p in m.parameters()])

    ref = results[0]
    for mode_idx, out in enumerate(results[1:], start=1):
        for p_idx, (a, b) in enumerate(zip(ref, out)):
            max_diff = (a - b).abs().max().item()
            assert max_diff < 1e-5, f"Parity mismatch mode={mode_idx} param={p_idx}: {max_diff}"


def test_f0_pitch_preset_and_foreach_parity() -> None:
    """Verify NGPConfig.preset('f0_pitch') routes depthwise/stems/heads cleanly and maintains <1e-5 foreach parity."""
    class MiniPitchNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.stem = nn.Conv2d(4, 16, kernel_size=(5, 3), padding=(2, 1), bias=False)
            self.harm = nn.Conv2d(16, 16, kernel_size=(3, 3), padding=(1, 1), bias=False)
            self.dw = nn.Conv1d(16, 16, kernel_size=15, padding=7, groups=16)
            self.dw_half = nn.Parameter(torch.randn(16, 1, 8) * 0.05)  # custom zero-phase depthwise kernel
            self.proj = nn.Linear(16, 16, bias=False)
            self.pitch_head = nn.Linear(16, 32)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = torch.relu(self.harm(torch.relu(self.stem(x)))).mean(dim=2)  # [B, 16, T]
            w = torch.cat([self.dw_half, self.dw_half[..., :-1].flip(-1)], dim=-1)
            h = h + self.dw(h) + torch.nn.functional.conv1d(h, w, padding=7, groups=16)
            return self.pitch_head(self.proj(h.transpose(1, 2)))

    torch.manual_seed(2026)
    m_fe = MiniPitchNet()
    m_ref = MiniPitchNet()
    m_ref.load_state_dict(m_fe.state_dict())

    force_diag = {"dw_half"}
    g_fe = classify_parameters(m_fe, weight_decay=0.01, force_diagonal_names=force_diag)
    g_ref = classify_parameters(m_ref, weight_decay=0.01, force_diagonal_names=force_diag)
    roles = {id(p): g["role"] for g in g_fe for p in g["params"]}
    assert roles[id(m_fe.stem.weight)] == "diagonal"
    assert roles[id(m_fe.dw.weight)] == "diagonal"
    assert roles[id(m_fe.dw_half)] == "diagonal"
    assert roles[id(m_fe.pitch_head.weight)] == "diagonal"
    assert roles[id(m_fe.harm.weight)] == "matrix"
    assert roles[id(m_fe.proj.weight)] == "matrix"

    opt_fe = NGPOptimizer(g_fe, config=NGPConfig.preset("f0_pitch", lr=3e-3, weight_decay=0.01, use_foreach=True, ortho_dtype="float32"))
    opt_ref = NGPOptimizer(g_ref, config=NGPConfig.preset("f0_pitch", lr=3e-3, weight_decay=0.01, use_foreach=False, ortho_dtype="float32"))
    for st in range(1, 5):
        torch.manual_seed(500 + st)
        x = torch.randn(2, 4, 12, 16)
        opt_fe.zero_grad(); m_fe(x).pow(2).mean().backward(); opt_fe.step()
        opt_ref.zero_grad(); m_ref(x).pow(2).mean().backward(); opt_ref.step()
    for (n1, p1), (_, p2) in zip(m_fe.named_parameters(), m_ref.named_parameters()):
        diff = (p1.detach() - p2.detach()).abs().max().item()
        assert diff < 1e-5, f"f0_pitch foreach parity mismatch on {n1}: {diff}"


def test_sam_tensor_norm_weightnorm_scale_invariance() -> None:
    """Verify SAMConfig(adaptive_mode='tensor_norm') is tangent & invariant under WeightNorm v -> c*v scaling."""
    from torch.nn.utils import weight_norm
    from ngp.sam import NGPSAMWrapper, SAMConfig

    torch.manual_seed(77)
    c1 = weight_norm(nn.Conv1d(8, 8, kernel_size=5, padding=2, bias=False))
    c2 = weight_norm(nn.Conv1d(8, 8, kernel_size=5, padding=2, bias=False))
    c2.load_state_dict(c1.state_dict())
    with torch.no_grad():
        c2.weight_v.mul_(7.5)  # arbitrary global/layer norm inflation on weight_v

    x = torch.randn(2, 8, 32)
    assert (c1(x) - c2(x)).abs().max().item() < 1e-6

    opt1 = torch.optim.SGD([c1.weight_v], lr=0.0)
    opt2 = torch.optim.SGD([c2.weight_v], lr=0.0)
    cfg = SAMConfig(rho=0.05, adaptive=True, adaptive_mode="tensor_norm", eta=0.0, every_k=1, max_rel_pert=0.04)
    sam1 = NGPSAMWrapper(c1, opt1, config=cfg)
    sam2 = NGPSAMWrapper(c2, opt2, config=cfg)

    sam1.step(lambda: c1(x).pow(2).mean())
    sam2.step(lambda: c2(x).pow(2).mean())

    # Perturbed effective outputs (and normalized Pass-2 tangent gradients) must match despite 7.5x ||v|| difference!
    g1_unit = c1.weight_v.grad / c1.weight_v.grad.norm()
    g2_unit = c2.weight_v.grad / c2.weight_v.grad.norm()
    assert (g1_unit - g2_unit).abs().max().item() < 1e-5


def test_ngp_objective_balancer_homeostasis_conflict_projection_and_sam_compat() -> None:
    """Verify Layer-0 NGPObjectiveBalancer: exact surrogate grad, runaway GAN suppression, PCGrad projection, and SAM."""
    from ngp.balancer import NGPObjectiveBalancer, ObjectiveBalancerConfig
    from ngp.sam import NGPSAMWrapper, SAMConfig

    torch.manual_seed(2026)
    gen = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 12))
    cfg = ObjectiveBalancerConfig(
        calib_start_step=1,
        calib_end_step=4,
        ema_beta=0.5,
        deadband_ratio=1.10,
        inner_lr=0.35,
        project_adv_conflict=True,
    )
    bal = NGPObjectiveBalancer(keys=("gan", "mel", "stft", "ear"), adv_keys=("gan",), config=cfg)

    x = torch.randn(4, 8)
    target = torch.randn(4, 12)

    # 1) Calibrate over steps 1..4 with balanced initial norms
    for st in range(1, 5):
        gen.zero_grad()
        yh = gen(x)
        losses = {
            "gan": (yh - target).pow(2).mean(),
            "mel": (yh - target).abs().mean(),
            "stft": (yh[:, :6] - target[:, :6]).pow(2).mean(),
            "ear": (yh[:, 6:] - target[:, 6:]).abs().mean(),
        }
        surr, telem = bal.combine(yh, losses, step=st)
        surr.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in gen.parameters())
    assert bal.calibrated is True

    # 2) Simulate a 15x runaway adversarial gradient opposing physical reconstruction!
    for st in range(5, 18):
        yh = gen(x)
        # Adversarial term deliberately pulls OPPOSITE to target (`+target` vs `-target`) at 15x scale!
        losses = {
            "gan": 15.0 * (yh + 3.0 * target).pow(2).mean(),
            "mel": (yh - target).abs().mean(),
            "stft": (yh[:, :6] - target[:, :6]).pow(2).mean(),
            "ear": (yh[:, 6:] - target[:, 6:]).abs().mean(),
        }
        # Capture per-sample physical reconstruction gradient to verify orthogonal projection
        yh_probe = yh.detach().requires_grad_(True)
        l_rec = (yh_probe - target).abs().mean() + (yh_probe[:, :6] - target[:, :6]).pow(2).mean() + (yh_probe[:, 6:] - target[:, 6:]).abs().mean()
        g_rec_ref = torch.autograd.grad(l_rec, yh_probe)[0]

        yh_leaf = yh.detach().requires_grad_(True)
        losses_leaf = {
            "gan": 15.0 * (yh_leaf + 3.0 * target).pow(2).mean(),
            "mel": (yh_leaf - target).abs().mean(),
            "stft": (yh_leaf[:, :6] - target[:, :6]).pow(2).mean(),
            "ear": (yh_leaf[:, 6:] - target[:, 6:]).abs().mean(),
        }
        surr, telem = bal.combine(yh_leaf, losses_leaf, step=st)
        surr.backward()
        assert yh_leaf.grad is not None
        # Total gradient must NEVER point >90 deg against physical reconstruction on ANY sample!
        dots = (yh_leaf.grad * g_rec_ref).sum(dim=1)
        assert (dots >= -1e-5).all(), f"Adversarial conflict leaked through projection: {dots}"

    # Runaway `gan` multiplier must have been automatically dialed down well below 1.0, while recon geo-mean stays ~1.0!
    mults = bal.multipliers()
    assert mults["gan"] < 0.45, f"Expected runaway gan multiplier to shrink, got {mults}"
    geo_recon = (mults["mel"] * mults["stft"] * mults["ear"]) ** (1.0 / 3.0)
    assert abs(geo_recon - 1.0) < 1e-4

    # 3) Outer-loop scout relative-stagnation boost: `mel` stagnates while `ear` & `stft` improve -> `mel` target share rises!
    pre_mel_share = bal.target_shares["mel"]
    bal.update_from_scout({"mel": 0.30, "stft": 0.80, "ear": 2.40})
    bal.update_from_scout({"mel": 0.305, "stft": 0.72, "ear": 2.10})
    assert bal.target_shares["mel"] > pre_mel_share

    # 4) Verify seamless 2-pass SAM closure compatibility + state_dict round-trip
    opt = NGPOptimizer(classify_parameters(gen), config=NGPConfig.preset("vocoder_gan", lr=2e-3))
    sam = NGPSAMWrapper(gen, opt, config=SAMConfig(rho=0.05, adaptive=True, adaptive_mode="tensor_norm", every_k=1))

    def sam_closure() -> torch.Tensor:
        y_pred = gen(x)
        ls = {
            "gan": (y_pred - target).pow(2).mean(),
            "mel": (y_pred - target).abs().mean(),
            "stft": (y_pred[:, :6] - target[:, :6]).pow(2).mean(),
            "ear": (y_pred[:, 6:] - target[:, 6:]).abs().mean(),
        }
        s_loss, _ = bal.combine(y_pred, ls, update_state=False)
        return s_loss

    sam.step(sam_closure)
    sd = bal.state_dict()
    bal2 = NGPObjectiveBalancer(keys=("gan", "mel", "stft", "ear"), adv_keys=("gan",), config=cfg)
    bal2.load_state_dict(sd)
    assert abs(bal2.multipliers()["gan"] - mults["gan"]) < 1e-7


def test_ngp_discriminator_equilibrium_and_5block_mpd_mrd_isolation() -> None:
    """Verify D-side per-sub-D Nash margin braking, 7:3 mean norm, internal fm/adv balance, and MPD/MRD isolation."""
    from ngp.balancer import (
        DiscEquilibriumConfig,
        NGPDiscriminatorEquilibrium,
        NGPObjectiveBalancer,
        ObjectiveBalancerConfig,
    )

    deq = NGPDiscriminatorEquilibrium(
        DiscEquilibriumConfig(ema_beta=0.5, margin_lo=0.12, margin_hi=0.28, calib_start_step=1, calib_end_step=3, fm_adv_lr=0.4)
    )
    # 7 MPD sub-Ds (sub-D 0 is overpowering with margin=0.85, sub-D 1..6 healthy margin=0.20) + 3 lagging MRD sub-Ds (margin=0.02)
    for _ in range(8):
        mpd_r = [torch.full((2, 16), 0.92, requires_grad=True)] + [torch.full((2, 16), 0.60, requires_grad=True) for _ in range(6)]
        mpd_g = [torch.full((2, 16), 0.07, requires_grad=True)] + [torch.full((2, 16), 0.40, requires_grad=True) for _ in range(6)]
        mrd_r = [torch.full((2, 16), 0.51, requires_grad=True) for _ in range(3)]
        mrd_g = [torch.full((2, 16), 0.49, requires_grad=True) for _ in range(3)]
        tot_d, fam_d, telem = deq.compute_d_loss({"mpd": (mpd_r, mpd_g), "mrd": (mrd_r, mrd_g)})

    # Overpowering mpd_0 must be strongly damped (<0.20), healthy mpd_1 stayed ~1.0, lagging mrd_0 boosted (>1.20)
    assert deq.last_sub_weights["mpd_0"] < 0.20
    assert abs(deq.last_sub_weights["mpd_1"] - 1.0) < 1e-6
    assert deq.last_sub_weights["mrd_0"] > 1.25
    assert torch.isfinite(tot_d) and abs(float(tot_d) - float(fam_d["mpd"] + fam_d["mrd"])) < 1e-6

    # Internal fm/adv homeostasis inside MPD: calibrate at 2:1, then surge fm by 6x -> fm_mult shrinks cleanly
    for st in range(1, 4):
        deq.combine_g_family("mpd", torch.tensor(1.0), torch.tensor(2.0), n_sub=7, step=st)
    for st in range(4, 15):
        deq.combine_g_family("mpd", torch.tensor(1.0), torch.tensor(12.0), n_sub=7, step=st)
    assert math.exp(deq.fm_log_mult["mpd"]) < 0.55

    # 5-block G balancer isolates MPD surge WITHOUT starving MRD!
    torch.manual_seed(11)
    bal5 = NGPObjectiveBalancer(
        keys=("mpd", "mrd", "mel", "stft", "ear"),
        adv_keys=("mpd", "mrd"),
        config=ObjectiveBalancerConfig(calib_start_step=1, calib_end_step=3, ema_beta=0.5, inner_lr=0.35),
    )
    tgt = torch.randn(4, 16)
    for st in range(1, 4):
        y = torch.randn(4, 16, requires_grad=True)
        bal5.combine(y, {"mpd": (y - tgt).pow(2).mean(), "mrd": (y - tgt).pow(2).mean(),
                         "mel": (y - tgt).abs().mean(), "stft": (y - tgt).pow(2).mean(), "ear": (y - tgt).abs().mean()}, step=st)
    for st in range(4, 18):
        y = torch.randn(4, 16, requires_grad=True)
        # MPD explodes 12x while MRD stays 1x!
        bal5.combine(y, {"mpd": 12.0 * (y + tgt).pow(2).mean(), "mrd": (y - tgt).pow(2).mean(),
                         "mel": (y - tgt).abs().mean(), "stft": (y - tgt).pow(2).mean(), "ear": (y - tgt).abs().mean()}, step=st)
    m5 = bal5.multipliers()
    assert m5["mpd"] < 0.35 and m5["mrd"] > 0.70, f"MPD surge wrongly starved MRD: {m5}"


def test_wzoo_compact_round_band_rotation() -> None:
    """Verify compact zoos (max_zoo_size - best_n < len(scale_bands)) rotate across ALL bands instead of starving upper bands."""
    from ngp.zoo import NGPWZoo, WZooConfig

    torch.manual_seed(0)
    model = nn.Linear(8, 4)
    opt = torch.optim.SGD(model.parameters(), lr=1e-2)
    cfg = WZooConfig(
        best_n=2,
        min_zoo_size=4,
        max_zoo_size=4,
        elastic_sizing=False,
        horizon_steps=1,
        scale_bands=((0.7, 0.8), (0.85, 0.95), (1.15, 1.30)),
        exploit_jitter=(1.0, 1.0),
    )
    zoo = NGPWZoo(model, opt, loss_fn=lambda m, b: m(b).pow(2).mean(), config=cfg)
    seen_expanded = False
    for r in range(4):
        zoo.round_count = r
        zoo.pool = zoo.pool[:2] if len(zoo.pool) >= 2 else [zoo.pool[0], zoo.pool[0]]
        for p in zoo.pool:
            p.lr_scale = 1.0
        zoo._expand_zoo()
        if any(m.lr_scale > 1.10 for m in zoo.pool[2:]):
            seen_expanded = True
            break
    assert seen_expanded, "Compact zoo starved upper expanding band across rounds!"


def test_sam_closed_loop_adaptive_rho_and_toxic_pass2_guard() -> None:
    """Verify adaptive_rho shrinks oversized rho to target_rel_rise and rejects toxic Pass-2 blowups cleanly."""
    torch.manual_seed(7)
    # Ultra-sharp quartic/steep linear manifold where naive rho=0.5 causes >100% Pass-2 loss blowup
    model = nn.Sequential(nn.Linear(8, 16), nn.ReLU(), nn.Linear(16, 4))
    with torch.no_grad():
        for p in model.parameters():
            p.mul_(3.0)
    opt = torch.optim.SGD(model.parameters(), lr=1e-3)
    sam = NGPSAMWrapper(
        model,
        opt,
        config=SAMConfig(
            rho=0.5,
            adaptive=True,
            adaptive_mode="tensor_norm",
            every_k=1,
            adaptive_rho=True,
            target_rel_rise=0.06,
            max_rel_rise=0.30,
            rho_min=1e-4,
            rho_max=2.0,
        ),
    )
    x = torch.randn(16, 8)
    y = torch.randn(16, 4)
    l_init = float((model(x) - y).pow(2).mean().item())
    for _ in range(15):
        sam.step(lambda: (model(x) - y).pow(2).mean())
    l_final = float((model(x) - y).pow(2).mean().item())
    assert sam.rejected_steps >= 1, "Expected initial oversized rho=0.5 to trigger toxic Pass-2 rejection!"
    assert sam.cfg.rho < 0.20, f"Expected adaptive_rho to shrink from 0.5, got {sam.cfg.rho}"
    assert sam.last_rel_rise <= 0.30, f"Expected settled rel_rise <= 0.30, got {sam.last_rel_rise}"
    assert l_final < l_init, f"Expected monotone descent under toxic-guarded SAM: {l_init} -> {l_final}"


def test_balancer_per_key_guardrails_and_rplsgan() -> None:
    """Verify per-key min/max guardrails prevent MRD starvation and RpLSGAN gives healthy relativistic D/G grads."""
    from ngp.balancer import (
        DiscEquilibriumConfig,
        NGPDiscriminatorEquilibrium,
        NGPObjectiveBalancer,
        ObjectiveBalancerConfig,
    )

    bcfg = ObjectiveBalancerConfig(
        calib_start_step=1,
        calib_end_step=3,
        deadband_ratio=1.05,
        inner_lr=0.4,
        key_min_mult={"mrd": 0.85, "stft": 0.75},
        key_max_mult={"mpd": 2.0, "ear": 1.6},
    )
    bal = NGPObjectiveBalancer(keys=("mpd", "mrd", "mel", "stft", "ear"), adv_keys=("mpd", "mrd"), config=bcfg)
    for st in range(1, 30):
        # Simulate huge MRD grad (would normally crush mrd->0.20) & tiny MPD/ear grads (would push ->4.0)
        y = torch.randn(4, 16, requires_grad=True)
        losses = {
            "mpd": (0.05 * y).pow(2).mean(),
            "mrd": (20.0 * y).pow(2).mean() if st > 3 else (1.0 * y).pow(2).mean(),
            "mel": (1.0 * y).pow(2).mean(),
            "stft": (1.0 * y).pow(2).mean(),
            "ear": (0.05 * y).pow(2).mean(),
        }
        bal.combine(y, losses, step=st, update_state=True)
    m = bal.multipliers()
    assert m["mrd"] >= 0.85 - 1e-6, f"MRD violated floor 0.85: {m}"
    assert m["mpd"] <= 2.00 + 1e-6, f"MPD violated cap 2.00: {m}"
    assert m["ear"] <= 1.60 + 1e-6, f"ear violated cap 1.60: {m}"

    # Verify Pointwise Relativistic LSGAN (rplsgan)
    deq = NGPDiscriminatorEquilibrium(DiscEquilibriumConfig(gan_loss_type="rplsgan", family_mean_norm=True))
    dr = [torch.full((4, 8), 0.7, requires_grad=True), torch.full((4, 8), 0.6, requires_grad=True)]
    dg = [torch.full((4, 8), 0.2, requires_grad=True), torch.full((4, 8), 0.1, requires_grad=True)]
    ld, fams, telem = deq.compute_d_loss({"mpd": (dr, dg)}, update_state=True)
    assert torch.isfinite(ld) and float(ld.item()) > 0.0
    assert abs(telem["deq/mpd_margin_mean"] - 0.5) < 1e-5
    lg = deq.compute_g_adv_loss(dr, dg)
    assert torch.isfinite(lg) and float(lg.item()) > 0.0
    lg.backward()
    assert dg[0].grad is not None and float(dg[0].grad.mean().item()) < 0.0  # pushes dg UP toward dr+1!


def test_balancer_scale_invariant_true_gan_shares() -> None:
    """Verify scale_normalize_on_calib overcomes 100x raw norm gap (e.g. MPD vs Mel) to hit exact GAN share."""
    from ngp.balancer import NGPObjectiveBalancer, ObjectiveBalancerConfig

    bcfg = ObjectiveBalancerConfig(
        calib_start_step=1,
        calib_end_step=4,
        ema_beta=0.5,
        deadband_ratio=1.10,
        inner_lr=0.25,
        min_mult=0.02,
        max_mult=80.0,
        scale_normalize_on_calib=True,
        adv_target_total_share=0.28,
        project_adv_conflict=False,
        adv_spike_clip_ratio=3.0,
    )
    bal = NGPObjectiveBalancer(keys=("mpd", "mrd", "spec", "ear"), adv_keys=("mpd", "mrd"), config=bcfg)
    telem = {}
    for st in range(1, 12):
        y = torch.ones(4, 16, requires_grad=True)
        losses = {
            "mpd": (0.10 * y).pow(2).mean(),   # 100x smaller raw gradient than spec! (0.1^2 = 0.01)
            "mrd": (0.45 * y).pow(2).mean(),   # ~5x smaller raw gradient than spec!
            "spec": (1.00 * y).pow(2).mean(),
            "ear": (0.30 * y).pow(2).mean(),
        }
        _, telem = bal.combine(y, losses, step=st, update_state=True)
    # After calibration, MPD and MRD MUST each be ~14% (total GAN ~28%), NOT starved at 0.9%!
    assert 0.11 <= telem["bal/share_mpd"] <= 0.17, f"MPD share missed 14% target: {telem}"
    assert 0.11 <= telem["bal/share_mrd"] <= 0.17, f"MRD share missed 14% target: {telem}"
    assert abs(bal.multipliers()["spec"] - 1.0) < 1e-4, f"Primary recon anchor drifted: {bal.multipliers()}"
    assert telem["bal/conflict_frac"] == 0.0









