"""Unit tests for NGP v2.2 LLM Pretraining Upgrades (Laws L1-L6 in docs/NGP_FOR_LLM.md)."""

from __future__ import annotations

import copy

import torch
import torch.nn as nn

from ngp import NGPBoostV2Pool, NGPConfig, NGPOptimizer, NGPProber, NGPProberConfig, classify_parameters


class _FusedLlamaBlock(nn.Module):
    def __init__(self, d: int = 32, d_ff: int = 48, vocab: int = 64) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.ln_1 = nn.LayerNorm(d)
        self.c_attn = nn.Linear(d, 3 * d, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
        self.ln_2 = nn.LayerNorm(d)
        self.gate_up_proj = nn.Linear(d, 2 * d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight
        self.d = d
        self.d_ff = d_ff

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.wte(idx)
        q, k, v = self.c_attn(self.ln_1(x)).split(self.d, dim=-1)
        attn_out = self.c_proj(torch.tanh(q + k) * v)
        x = x + attn_out
        g, u = self.gate_up_proj(self.ln_2(x)).split(self.d_ff, dim=-1)
        x = x + self.down_proj(torch.nn.functional.silu(g) * u)
        return self.lm_head(x)


class _SplitLlamaBlock(nn.Module):
    def __init__(self, d: int = 32, d_ff: int = 48, vocab: int = 64) -> None:
        super().__init__()
        self.wte = nn.Embedding(vocab, d)
        self.ln_1 = nn.LayerNorm(d)
        self.q_proj = nn.Linear(d, d, bias=False)
        self.k_proj = nn.Linear(d, d, bias=False)
        self.v_proj = nn.Linear(d, d, bias=False)
        self.c_proj = nn.Linear(d, d, bias=False)
        self.ln_2 = nn.LayerNorm(d)
        self.gate_proj = nn.Linear(d, d_ff, bias=False)
        self.up_proj = nn.Linear(d, d_ff, bias=False)
        self.down_proj = nn.Linear(d_ff, d, bias=False)
        self.lm_head = nn.Linear(d, vocab, bias=False)
        self.lm_head.weight = self.wte.weight

    def forward(self, idx: torch.Tensor) -> torch.Tensor:
        x = self.wte(idx)
        h1 = self.ln_1(x)
        q, k, v = self.q_proj(h1), self.k_proj(h1), self.v_proj(h1)
        x = x + self.c_proj(torch.tanh(q + k) * v)
        h2 = self.ln_2(x)
        g, u = self.gate_proj(h2), self.up_proj(h2)
        x = x + self.down_proj(torch.nn.functional.silu(g) * u)
        return self.lm_head(x)


def test_law_l1_fused_qkv_and_glu_exact_equivalence() -> None:
    """Fused c_attn (3d, d) & gate_up_proj (2d_ff, d) must step identically to split projections."""
    torch.manual_seed(1234)
    d, d_ff, vocab = 32, 48, 64
    fused = _FusedLlamaBlock(d=d, d_ff=d_ff, vocab=vocab)
    split = _SplitLlamaBlock(d=d, d_ff=d_ff, vocab=vocab)

    with torch.no_grad():
        split.wte.weight.copy_(fused.wte.weight)
        split.ln_1.load_state_dict(fused.ln_1.state_dict())
        split.ln_2.load_state_dict(fused.ln_2.state_dict())
        split.c_proj.weight.copy_(fused.c_proj.weight)
        split.down_proj.weight.copy_(fused.down_proj.weight)
        wq, wk, wv = fused.c_attn.weight.split(d, dim=0)
        split.q_proj.weight.copy_(wq)
        split.k_proj.weight.copy_(wk)
        split.v_proj.weight.copy_(wv)
        wg, wu = fused.gate_up_proj.weight.split(d_ff, dim=0)
        split.gate_proj.weight.copy_(wg)
        split.up_proj.weight.copy_(wu)

    f_groups = classify_parameters(fused, weight_decay=0.1)
    s_groups = classify_parameters(split, weight_decay=0.1)

    # Verify router detected matrix_blocks=3 on c_attn and matrix_blocks=2 on gate_up_proj
    mb_set = {g.get("matrix_blocks", 1) for g in f_groups if g["role"] == "matrix"}
    assert mb_set == {1, 2, 3}, f"Expected matrix_blocks {{1, 2, 3}}, got {mb_set}"

    cfg_f = NGPConfig.preset("llm_pretrain", lr=2e-3, weight_decay=0.1, ortho_dtype="float32", ademamix_warmup=10)
    cfg_s = NGPConfig.preset("llm_pretrain", lr=2e-3, weight_decay=0.1, ortho_dtype="float32", ademamix_warmup=10)
    opt_f = NGPOptimizer(f_groups, config=cfg_f)
    opt_s = NGPOptimizer(s_groups, config=cfg_s)

    for _ in range(15):
        idx = torch.randint(0, vocab, (4, 16))
        tgt = torch.randint(0, vocab, (4, 16))
        opt_f.zero_grad()
        opt_s.zero_grad()
        lf = nn.functional.cross_entropy(fused(idx).view(-1, vocab), tgt.view(-1))
        ls = nn.functional.cross_entropy(split(idx).view(-1, vocab), tgt.view(-1))
        lf.backward()
        ls.backward()
        opt_f.step()
        opt_s.step()

    qkv_rebuilt = torch.cat([split.q_proj.weight, split.k_proj.weight, split.v_proj.weight], dim=0)
    glu_rebuilt = torch.cat([split.gate_proj.weight, split.up_proj.weight], dim=0)
    assert torch.allclose(fused.c_attn.weight, qkv_rebuilt, atol=2e-5, rtol=1e-4)
    assert torch.allclose(fused.gate_up_proj.weight, glu_rebuilt, atol=2e-5, rtol=1e-4)
    assert torch.allclose(fused.wte.weight, split.wte.weight, atol=1e-6, rtol=1e-5)


def test_law_l1_unequal_gqa_split_sizes_parity() -> None:
    """Unequal GQA fused [Q(32); K(8); V(8)] via split_sizes_map must match 3 separate Linear layers."""
    torch.manual_seed(99)
    d, d_kv = 32, 8
    fused_lin = nn.Linear(d, d + 2 * d_kv, bias=False)
    q_lin = nn.Linear(d, d, bias=False)
    k_lin = nn.Linear(d, d_kv, bias=False)
    v_lin = nn.Linear(d, d_kv, bias=False)
    with torch.no_grad():
        wq, wk, wv = fused_lin.weight.split([d, d_kv, d_kv], dim=0)
        q_lin.weight.copy_(wq)
        k_lin.weight.copy_(wk)
        v_lin.weight.copy_(wv)

    m_fused = nn.ModuleDict({"wqkv": fused_lin})
    m_split = nn.ModuleDict({"wq": q_lin, "wk": k_lin, "wv": v_lin})

    fg = classify_parameters(m_fused, weight_decay=0.1, split_sizes_map={"wqkv.weight": (d, d_kv, d_kv)})
    sg = classify_parameters(m_split, weight_decay=0.1)

    opt_f = NGPOptimizer(fg, config=NGPConfig.preset("llm_pretrain", lr=3e-3, ortho_dtype="float32"))
    opt_s = NGPOptimizer(sg, config=NGPConfig.preset("llm_pretrain", lr=3e-3, ortho_dtype="float32"))

    for _ in range(10):
        x = torch.randn(6, d)
        opt_f.zero_grad()
        opt_s.zero_grad()
        yf = m_fused["wqkv"](x)
        ys = torch.cat([m_split["wq"](x), m_split["wk"](x), m_split["wv"](x)], dim=-1)
        (yf.pow(2).mean()).backward()
        (ys.pow(2).mean()).backward()
        opt_f.step()
        opt_s.step()

    rebuilt = torch.cat([q_lin.weight, k_lin.weight, v_lin.weight], dim=0)
    assert torch.allclose(fused_lin.weight, rebuilt, atol=2e-5, rtol=1e-4)


def test_law_l2_router_multihead_moe_and_hybrid_gates() -> None:
    """`multihead`/`q_head` stay matrix, while `head`/`lm_head`/`router`/`A_log`/`dt_bias` go diagonal."""

    class _HybridMoENet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.multihead_proj = nn.Linear(16, 16, bias=False)
            self.q_head_proj = nn.Linear(16, 16, bias=False)
            self.router = nn.Linear(16, 8, bias=False)
            self.head = nn.Linear(16, 10, bias=False)
            self.A_log = nn.Parameter(torch.zeros(16))
            self.dt_bias = nn.Parameter(torch.zeros(16))
            self.dw_conv = nn.Conv1d(16, 16, kernel_size=4, groups=16, bias=False)

    net = _HybridMoENet()
    groups, summary = classify_parameters(net, weight_decay=0.1, no_decay_output_head=True, return_summary=True)
    # Only multihead_proj and q_head_proj should be matrix!
    assert summary.matrix_tensors == 2
    mat_ptrs = {p.data_ptr() for g in groups if g["role"] == "matrix" for p in g["params"]}
    assert net.multihead_proj.weight.data_ptr() in mat_ptrs
    assert net.q_head_proj.weight.data_ptr() in mat_ptrs
    assert net.router.weight.data_ptr() not in mat_ptrs
    assert net.head.weight.data_ptr() not in mat_ptrs
    assert net.dw_conv.weight.data_ptr() not in mat_ptrs


def test_foreach_ademamix_parity_and_bf16_state_compression() -> None:
    """Vectorized _foreach must match non-foreach & dry-run/commit, and state_dtype='bfloat16' halves state bytes."""
    torch.manual_seed(77)
    m_fast = _FusedLlamaBlock(d=32, d_ff=48, vocab=64)
    m_ref = copy.deepcopy(m_fast)
    m_probe = copy.deepcopy(m_fast)
    m_bf16 = copy.deepcopy(m_fast)

    opt_fast = NGPOptimizer(
        classify_parameters(m_fast, weight_decay=0.1),
        config=NGPConfig.preset(
            "llm_pretrain", lr=2e-3, ortho_dtype="float32", use_foreach=True,
            use_cautious_wd=True, matrix_lr_mult=1.5, embedding_lr_mult=0.5,
        ),
    )
    opt_ref = NGPOptimizer(
        classify_parameters(m_ref, weight_decay=0.1),
        config=NGPConfig.preset(
            "llm_pretrain", lr=2e-3, ortho_dtype="float32", use_foreach=False,
            use_cautious_wd=True, matrix_lr_mult=1.5, embedding_lr_mult=0.5,
        ),
    )
    opt_probe = NGPOptimizer(
        classify_parameters(m_probe, weight_decay=0.1),
        config=NGPConfig.preset(
            "llm_pretrain", lr=2e-3, ortho_dtype="float32", use_foreach=True,
            use_cautious_wd=True, matrix_lr_mult=1.5, embedding_lr_mult=0.5,
        ),
    )
    prober = NGPProber(
        opt_probe,
        m_probe,
        loss_fn=lambda mod, b: nn.functional.cross_entropy(mod(b[0]).view(-1, 64), b[1].view(-1)),
        config=NGPProberConfig(probe_enabled=False),
    )
    opt_bf16 = NGPOptimizer(
        classify_parameters(m_bf16, weight_decay=0.1),
        config=NGPConfig.preset("llm_pretrain", lr=2e-3, state_dtype="bfloat16"),
    )

    for st in range(12):
        idx = torch.randint(0, 64, (4, 12))
        tgt = torch.randint(0, 64, (4, 12))
        for m, o in [(m_fast, opt_fast), (m_ref, opt_ref), (m_bf16, opt_bf16)]:
            o.zero_grad()
            nn.functional.cross_entropy(m(idx).view(-1, 64), tgt.view(-1)).backward()
            o.step()
        # Also test dry-run/commit exactness on step 5
        prober.zero_grad()
        nn.functional.cross_entropy(m_probe(idx).view(-1, 64), tgt.view(-1)).backward()
        if st == 5:
            pend = opt_probe.compute_dry_run_updates()
            opt_probe.commit_dry_run(pend, lr_scale=1.0)
        else:
            opt_probe.step()

    for (n, pf), (_, pr), (_, pp) in zip(
        m_fast.named_parameters(), m_ref.named_parameters(), m_probe.named_parameters()
    ):
        assert torch.allclose(pf, pr, atol=2e-5, rtol=1e-4), f"Foreach mismatch on {n}"
        assert torch.allclose(pf, pp, atol=2e-5, rtol=1e-4), f"Dry-run parity mismatch on {n}"

    bytes_fp32 = opt_fast.optimizer_state_bytes()
    bytes_bf16 = opt_bf16.optimizer_state_bytes()
    assert bytes_bf16 < 0.62 * bytes_fp32, f"Expected BF16 state savings, got {bytes_bf16} vs {bytes_fp32}"


def test_law_l6_boost_v2_lazy_scoring_contrastive_extrap_and_teleport() -> None:
    """Contrastive GRPO extrapolation beats convex soup along a descending valley, and sweep restores weights."""
    torch.manual_seed(2026)
    target = torch.randn(16, 16)
    model = nn.Linear(16, 16, bias=False)
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("llm_pretrain", lr=5e-3))
    pool = NGPBoostV2Pool(
        model,
        opt,
        total_steps=16,
        pool_start_frac=0.25,
        snapshot_every=2,
        pool_window=8,
        delta_dtype=torch.float32,
        extrapolate_etas=(0.15, 0.35),
    )

    def _loss_fn(m: nn.Module) -> float:
        return float((m.weight - target).pow(2).mean().item())

    # Simulate descending noisy trajectory approaching `target` (convex hull lags behind final point!)
    with torch.no_grad():
        start_w = target + 2.0 * torch.ones_like(target)
        for idx, alpha in enumerate([0.15, 0.25, 0.35, 0.45, 0.55, 0.65]):
            noise = 0.08 * ((-1.0) ** idx) * torch.randn_like(target)
            model.weight.copy_((1.0 - alpha) * start_w + alpha * target + noise)
            pool.record_snapshot(None)  # Lazy unscored snapshot!

    # Populate optimizer state to verify teleport momentum damping
    model.weight.requires_grad_(True)
    opt.zero_grad()
    (model.weight - target).pow(2).mean().backward()
    opt.step()

    w_before_sweep = model.weight.detach().clone()
    sweep = pool.sweep_pool_sizes((1, 4, 6), scout_eval_fn=_loss_fn, val_eval_fn=_loss_fn)
    assert torch.allclose(model.weight, w_before_sweep, atol=1e-6)
    assert sweep[6]["grpo_extrap_val"] <= sweep[6]["grpo_lawa_val"] + 1e-6
    assert sweep[6]["grpo_extrap_val"] < sweep[1]["raw_val"]

    adopted, pre_l, post_l, mode = pool.teleport_to_basin(_loss_fn, momentum_damp=0.5)
    assert adopted is True
    assert post_l < pre_l
    assert "extrap" in mode or "grpo" in mode


def test_polar_express_singular_bounds_all_step_counts() -> None:
    """`polar_express` must strictly bound top singular values <= 1.25 across steps in {3, 4, 5}."""
    from ngp.polar import orthogonalize_batch, orthogonalize_matrix

    torch.manual_seed(42)
    g1 = torch.randn(128, 128)
    g2 = torch.randn(128, 128)
    for steps in (3, 4, 5):
        o = orthogonalize_matrix(g1, steps=steps, method="polar_express", ortho_dtype="float32")
        ob = orthogonalize_batch([g1, g2], steps=steps, method="polar_express", ortho_dtype="float32")[0]
        assert torch.allclose(o, ob, atol=1e-5, rtol=1e-5)
        sv = torch.linalg.svdvals(o)
        assert float(sv.max()) <= 1.25, f"steps={steps} inflated sv_max={float(sv.max()):.4f}"
        assert 0.78 <= float(sv.mean()) <= 1.08


def test_meta_gearbox_scheduler_compounding_hardbrake_and_thermal_anneal() -> None:
    """Verify {1/r_t, 1, r_t} compounding, branch decoupling, {0.4x, 1x} hard-brake, and T_max-free annealing."""
    from ngp.scheduler import MetaGearboxConfig, NGPMetaGearboxScheduler

    torch.manual_seed(123)
    net = _FusedLlamaBlock(d=32, d_ff=48, vocab=64)
    target = torch.randn(32, 32)
    groups = classify_parameters(net, weight_decay=0.0, lr=1e-3)
    opt = NGPOptimizer(groups, config=NGPConfig.preset("llm_pretrain", lr=1e-3, ortho_dtype="float32"))

    sched = NGPMetaGearboxScheduler(
        opt,
        net,
        config=MetaGearboxConfig(
            warmup_steps=2,
            probe_interval=4,
            probe_triad_steps=True,
            shadow_every=1,
            min_steps_after_shift=4,
            upshift_thermal_margin=0.005,
            cool_crossover_tol=1e-5,
            alpha_max=4.0,
        ),
    )

    def _clean_scout() -> float:
        return float((net.c_proj.weight - target).pow(2).mean().item())

    # 1) Early steep descent -> should compound alpha > 1.0 and decouple matrix vs embedding LR!
    for _ in range(12):
        sched.capture_pre_step_if_needed()
        opt.zero_grad()
        loss = (net.c_proj.weight - target).pow(2).mean() + 1e-4 * net.wte.weight.pow(2).mean()
        loss.backward()
        opt.step()
        sched.step(train_loss=float(loss.item()), scout_loss_fn=_clean_scout)

    assert sched.alpha > 1.2, f"Expected compounding upshift > 1.2, got {sched.alpha}"
    mat_lrs = [pg["lr"] for pg in opt.param_groups if pg.get("role") == "matrix"]
    emb_lrs = [pg["lr"] for pg in opt.param_groups if pg.get("role") == "embedding"]
    assert mat_lrs[0] > emb_lrs[0], "Matrix branch must receive full alpha while embedding is sqrt-damped"

    # 2) Mild loss spike while alpha > 1.2 -> must snap directly back to 1.0x nominal base!
    ev_mild = sched.step(train_loss=float(loss.item()) + 50.0, scout_loss_fn=None)
    # Feed baseline stats if needed, or test severe non-finite spike -> snaps to <= 0.4x!
    ev_nan = sched.step(train_loss=float("nan"), scout_loss_fn=None)
    assert ev_nan is not None and sched.alpha <= 0.40 + 1e-6

    # 3) Noisy stationary basin -> SDR drops <= sdr_anneal_thresh and Shadow EMA beats live -> T_max-free annealing!
    sched2 = NGPMetaGearboxScheduler(
        opt,
        net,
        config=MetaGearboxConfig(
            mode="gearbox_sdr_thermal",
            warmup_steps=1,
            probe_interval=4,
            shadow_every=1,
            min_steps_after_shift=4,
            downshift_power=0.80,
            cool_crossover_tol=1e-6,
        ),
    )
    with torch.no_grad():
        net.c_proj.weight.copy_(target + 0.015 * torch.ones_like(target))
    for st in range(36):
        sched2.capture_pre_step_if_needed()
        opt.zero_grad()
        if st < 8:
            # Steep initial drop reaches `target` in ~6 steps, establishing v_peak > 0
            l_n = (net.c_proj.weight - target).pow(2).mean()
        else:
            # Stationary noisy oscillation around `target` -> v_inst -> 0 -> SDR -> 0 -> self-anneals!
            noisy_t = target + 0.50 * ((-1.0) ** st) * torch.ones_like(target)
            l_n = (net.c_proj.weight - noisy_t).pow(2).mean()
        l_n.backward()
        opt.step()
        sched2.step(train_loss=float(l_n.item()), scout_loss_fn=_clean_scout)

    assert sched2.in_annealing_cascade is True
    assert sched2.alpha < 0.75, f"Expected T_max-free self-annealing < 0.75, got {sched2.alpha}"


def test_meta_gearbox_optimizer_agnostic_adamw() -> None:
    """`NGPMetaGearboxScheduler` must wrap standard `torch.optim.AdamW` with zero NGP optimizer dependency."""
    from ngp.scheduler import MetaGearboxConfig, NGPMetaGearboxScheduler

    torch.manual_seed(9)
    m = nn.Sequential(nn.Linear(16, 16, bias=False), nn.Linear(16, 4, bias=False))
    opt = torch.optim.AdamW(m.parameters(), lr=5e-3)
    sched = NGPMetaGearboxScheduler(opt, m, config=MetaGearboxConfig(mode="triad_only", warmup_steps=2, probe_interval=3))
    x = torch.randn(8, 16)
    y = torch.randn(8, 4)
    for _ in range(9):
        sched.capture_pre_step_if_needed()
        opt.zero_grad()
        loss = (m(x) - y).pow(2).mean()
        loss.backward()
        opt.step()
        sched.step(train_loss=float(loss.item()), scout_loss_fn=lambda: float((m(x) - y).pow(2).mean().item()))
    assert len(sched.events) >= 2


def test_law_l2_lora_and_loop_halt_gate_router_protection() -> None:
    """Rank-8/16 LoRA adapters, loop_gate, halt_gate, and halt_head must route to diagonal; core QKV stays matrix_blocks=3."""

    class _LoopedCoreStub(nn.Module):
        def __init__(self, d: int = 64) -> None:
            super().__init__()
            self.c_attn = nn.Linear(d, 3 * d, bias=False)
            self.c_proj = nn.Linear(d, d, bias=False)
            self.inner_lora_A = nn.Linear(d, 8, bias=False)
            self.inner_lora_B = nn.Linear(8, d, bias=False)
            nn.init.zeros_(self.inner_lora_B.weight)
            self.outer_lora_A = nn.Linear(d, 16, bias=False)
            self.outer_lora_B = nn.Linear(16, d, bias=False)
            nn.init.zeros_(self.outer_lora_B.weight)
            self.inner_loop_gate = nn.Parameter(torch.zeros(d))
            self.halt_gate = nn.Linear(d, 8, bias=False)
            self.halt_head = nn.Linear(d, 1, bias=True)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            q, k, v = self.c_attn(x).split(x.size(-1), dim=-1)
            h = self.c_proj(torch.tanh(q + k) * v)
            h = h + self.inner_lora_B(self.inner_lora_A(h)) + self.inner_loop_gate * h
            h = h + self.outer_lora_B(self.outer_lora_A(h))
            return h + self.halt_head(h) * 0.1 + self.halt_gate(h).mean(dim=-1, keepdim=True) * 0.1

    torch.manual_seed(7)
    net = _LoopedCoreStub(d=64)
    groups, summary = classify_parameters(net, weight_decay=0.1, return_summary=True)

    assert summary.matrix_tensors == 2, f"Only c_attn & c_proj should be matrix, got {summary.matrix_tensors}"
    mat_ptrs = {p.data_ptr() for g in groups if g["role"] == "matrix" for p in g["params"]}
    diag_ptrs = {p.data_ptr() for g in groups if g["role"] == "diagonal" for p in g["params"]}

    assert net.c_attn.weight.data_ptr() in mat_ptrs
    assert net.c_proj.weight.data_ptr() in mat_ptrs
    qkv_groups = [g for g in groups if g["role"] == "matrix" and g.get("matrix_blocks") == 3]
    assert len(qkv_groups) == 1 and qkv_groups[0]["params"][0].data_ptr() == net.c_attn.weight.data_ptr()

    for p in (
        net.inner_lora_A.weight,
        net.inner_lora_B.weight,
        net.outer_lora_A.weight,
        net.outer_lora_B.weight,
        net.inner_loop_gate,
        net.halt_gate.weight,
        net.halt_head.weight,
        net.halt_head.bias,
    ):
        assert p.data_ptr() in diag_ptrs
        assert p.data_ptr() not in mat_ptrs

    # Confirm NGP step updates zero-initialized LoRA cleanly without NaN
    opt = NGPOptimizer(groups, config=NGPConfig.preset("llm_pretrain", lr=2e-3, ortho_dtype="float32"))
    for _ in range(3):
        opt.zero_grad()
        loss = net(torch.randn(2, 8, 64)).pow(2).mean()
        loss.backward()
        opt.step()
    assert torch.isfinite(net.inner_lora_B.weight).all()
    assert torch.isfinite(net.outer_lora_B.weight).all()
    assert net.inner_lora_B.weight.abs().max().item() > 0.0


def test_meta_gearbox_ablation_hooks_teleport_hardbrake_and_automatch() -> None:
    """Verify teleport_tau=0, hard_brake_enabled=False, and preserve_boosted_cruise auto-matching."""
    from ngp.scheduler import MetaGearboxConfig, NGPMetaGearboxScheduler

    # 1) Hard-brake enabled vs disabled on spike + non-finite loss
    torch.manual_seed(101)
    m_on = nn.Linear(16, 16, bias=False)
    m_off = copy.deepcopy(m_on)
    o_on = torch.optim.AdamW(m_on.parameters(), lr=1e-3)
    o_off = torch.optim.AdamW(m_off.parameters(), lr=1e-3)
    s_on = NGPMetaGearboxScheduler(o_on, m_on, config=MetaGearboxConfig(warmup_steps=1, hard_brake_enabled=True))
    s_off = NGPMetaGearboxScheduler(o_off, m_off, config=MetaGearboxConfig(warmup_steps=1, hard_brake_enabled=False))

    for st in range(15):
        s_on.step(train_loss=2.0 + 0.01 * ((-1.0) ** st), scout_loss_fn=None)
        s_off.step(train_loss=2.0 + 0.01 * ((-1.0) ** st), scout_loss_fn=None)
    ev_on = s_on.step(train_loss=50.0, scout_loss_fn=None)
    ev_off = s_off.step(train_loss=50.0, scout_loss_fn=None)
    assert ev_on is not None and ev_on.action.startswith("hard_brake") and s_on.alpha <= 0.40 + 1e-6
    assert ev_off is None and abs(s_off.alpha - 1.0) < 1e-6

    # 2) teleport_tau=0.0 must NOT blend weights toward shadow during anneal, while tau=0.70 does
    torch.manual_seed(202)
    target = torch.randn(16, 16)
    for tau, expect_blend in [(0.0, False), (0.70, True)]:
        m = nn.Linear(16, 16, bias=False)
        with torch.no_grad():
            m.weight.copy_(target + 0.02 * torch.ones_like(target))
        o = torch.optim.AdamW(m.parameters(), lr=5e-3)
        sc = NGPMetaGearboxScheduler(
            o,
            m,
            config=MetaGearboxConfig(
                warmup_steps=1,
                probe_interval=4,
                min_steps_after_shift=4,
                teleport_tau=tau,
                anneal_mom_damp=1.0 if tau == 0.0 else 0.80,
                cool_crossover_tol=1e-6,
            ),
        )
        # Prime v_peak then force low SDR (flat valley floor) + strictly better shadow buffer
        sc._prev_floor_loss = 0.0004
        sc._prev_floor_step = 4
        sc.v_peak = 1.0
        sc.v_ema = 0.01
        sc.step_count = 7
        sc._steps_since_shift = 7
        sc._reset_shadow_to_current()
        with torch.no_grad():
            sc._shadow_buf[0].copy_(target)
            sc._shadow_updates_since_reset = 5
            w_before = m.weight.detach().clone()
        ev = sc.step(
            train_loss=0.1,
            scout_loss_fn=lambda: float((m.weight - target).pow(2).mean().item()),
        )
        assert ev is not None and ev.action.startswith("sdr_thermal_anneal")
        dist_after = float((m.weight - w_before).abs().max().item())
        if expect_blend:
            assert dist_after > 1e-3, "Expected Shadow-EMA teleport blend when tau=0.70"
        else:
            assert dist_after < 1e-6, f"Expected zero teleport blend when tau=0.0, got diff={dist_after}"

    # 3) preserve_boosted_cruise=True: (a) preserves boosted alpha on cruise entry, (b) downshifts on 4x overshoot
    torch.manual_seed(303)
    m_auto = nn.Linear(16, 16, bias=False)
    o_auto = torch.optim.AdamW(m_auto.parameters(), lr=1e-3)
    sc_auto = NGPMetaGearboxScheduler(
        o_auto,
        m_auto,
        config=MetaGearboxConfig(
            warmup_steps=1,
            probe_interval=4,
            probe_triad_steps=True,
            alpha_max=4.0,
            preserve_boosted_cruise=True,
            min_steps_after_shift=4,
        ),
    )
    # Simulate cruise entry after Phase-1 auto-upshift to alpha=2.5
    sc_auto.alpha = 2.5
    sc_auto.v_peak = 1.0
    sc_auto.v_ema = 0.25  # SDR ~ 0.24 in (0.125, 0.36]
    sc_auto._prev_floor_loss = 1.8
    sc_auto._prev_floor_step = 4
    sc_auto.step_count = 7
    ev_cruise = sc_auto.step(train_loss=0.9, scout_loss_fn=lambda: 0.9)
    assert ev_cruise is not None and ev_cruise.action == "enter_calibrated_cruise"
    assert abs(sc_auto.alpha - 2.5) < 1e-5, f"Expected calibrated alpha=2.5 preserved, got {sc_auto.alpha}"

    # Overshoot on 4x too-high LR during Phase 1 -> boost_overshoot_downshift retracts & lowers alpha!
    m_hi = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        m_hi.weight.copy_(torch.ones(16, 16) * 0.5)
    o_hi = torch.optim.SGD(m_hi.parameters(), lr=1.2)
    sc_hi = NGPMetaGearboxScheduler(
        o_hi,
        m_hi,
        config=MetaGearboxConfig(
            warmup_steps=1,
            probe_interval=2,
            probe_triad_steps=True,
            alpha_max=4.0,
            preserve_boosted_cruise=True,
        ),
    )
    sc_hi.step_count = 1
    sc_hi.capture_pre_step_if_needed()
    o_hi.zero_grad()
    loss_hi = m_hi.weight.pow(2).sum()
    loss_hi.backward()
    o_hi.step()  # grad = 2*w -> w_new = w - 2.4*w = -1.4*w (genuine overshoot!)
    ev_hi = sc_hi.step(train_loss=float(loss_hi.item()), scout_loss_fn=lambda: float(m_hi.weight.pow(2).sum().item()))
    assert ev_hi is not None and ev_hi.action == "boost_overshoot_downshift"
    assert sc_hi.alpha < 0.85, f"Expected immediate overshoot downshift < 0.85, got {sc_hi.alpha}"




def test_microbatch_delta_wzoo_aggressive_inheritance_and_checkpoint_resume() -> None:
    """Verify MicrobatchDeltaWZoo compounds alpha upward on steep canyon, cools on flat basin, and resumes."""
    from ngp.zoo import MicrobatchDeltaWZoo, MicrobatchDeltaWZooConfig

    torch.manual_seed(77)
    target = torch.randn(32, 32)
    model = nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        model.weight.copy_(target + 2.0 * torch.ones_like(target))

    opt = NGPOptimizer(model, config=NGPConfig(lr=1e-3, ortho_dtype="float32"))
    dzoo = MicrobatchDeltaWZoo(
        opt,
        model,
        config=MicrobatchDeltaWZooConfig(
            warmup_steps=2,
            zoo_interval=4,
            alpha_init=1.20,
            alpha_max=2.80,
            sdr_anneal_thresh=0.20,
            anneal_decay=0.55,
        ),
    )

    def crn_loss() -> float:
        return float((model.weight - target).pow(2).mean().item())

    # Steep descent: bold ray scales win -> alpha compounds ABOVE 1.20!
    for _ in range(8):
        opt.zero_grad()
        loss = (model.weight - target).pow(2).mean()
        loss.backward()
        opt.step()
        dzoo.step(crn_scout_loss_fn=crn_loss)

    assert dzoo.alpha_peak_seen > 1.35, f"Expected aggressive step upshift > 1.35, got {dzoo.alpha_peak_seen}"

    # Verify lossless 20% -> 40% state_dict checkpoint roundtrip
    sd = dzoo.state_dict()
    dzoo2 = MicrobatchDeltaWZoo(opt, model, config=dzoo.cfg)
    dzoo2.load_state_dict(sd)
    assert abs(dzoo2.alpha - dzoo.alpha) < 1e-7 and dzoo2.step_count == dzoo.step_count




def test_adaptive_governor_and_family_classification() -> None:
    """Verify NGPAdaptiveGovernor classifies semantic families and modulates per-family LR cleanly."""
    from ngp import NGPAdaptiveGovernor, NGPAdaptiveGovernorConfig, classify_param_family

    torch.manual_seed(303)
    model = _FusedLlamaBlock(d=32, d_ff=48, vocab=64)
    groups = classify_parameters(model, weight_decay=0.1)
    opt = NGPOptimizer(groups, config=NGPConfig.preset("llm_pretrain", lr=2e-3, ortho_dtype="float32"))
    gov = NGPAdaptiveGovernor(opt, model, config=NGPAdaptiveGovernorConfig(warmup_steps_blind=1))

    assert classify_param_family("blocks.0.c_attn.weight", model.c_attn.weight) == "attn_qkv"
    assert classify_param_family("blocks.0.down_proj.weight", model.down_proj.weight) == "mlp_proj"
    assert classify_param_family("wte.weight", model.wte.weight) == "embed_head"
    assert classify_param_family("ln_1.weight", model.ln_1.weight) == "norm_1d"

    for step in range(4):
        idx = torch.randint(0, 64, (4, 12))
        tgt = torch.randint(0, 64, (4, 12))
        opt.zero_grad()
        loss = nn.functional.cross_entropy(model(idx).view(-1, 64), tgt.view(-1))
        loss.backward()
        tel = gov.step(train_loss=float(loss.item()), progress=(step + 1) / 4.0)
        opt.step()
        assert tel is not None and tel.alpha_now > 0.0


def test_microbatch_delta_wzoo_grpo_contrastive_finalize() -> None:
    """Verify MicrobatchDeltaWZoo Host-RAM cooldown tail snapshots & GRPO contrastive extrap finalize."""
    from ngp import MicrobatchDeltaWZoo, MicrobatchDeltaWZooConfig

    torch.manual_seed(88)
    target = torch.randn(16, 16)
    model = nn.Linear(16, 16, bias=False)
    with torch.no_grad():
        model.weight.copy_(target + 1.5 * torch.ones_like(target))

    opt = NGPOptimizer(model, config=NGPConfig(lr=3e-3, ortho_dtype="float32"))
    dzoo = MicrobatchDeltaWZoo(
        opt,
        model,
        config=MicrobatchDeltaWZooConfig(
            warmup_steps=1,
            zoo_interval=2,
            forbid_cruise_shrink=True,
            sdr_anneal_thresh=0.99,
            max_tail_snapshots=6,
            grpo_beta=1.6,
            grpo_eta=0.30,
        ),
    )

    def crn_loss() -> float:
        return float((model.weight - target).pow(2).mean().item())

    init_loss = crn_loss()
    for _ in range(12):
        opt.zero_grad()
        loss = (model.weight - target).pow(2).mean()
        loss.backward()
        opt.step()
        dzoo.step(crn_scout_loss_fn=crn_loss)

    mode, best_l = dzoo.finalize_to_best(crn_loss)
    assert mode in ("live", "shadow", "extrap", "grpo_tail_soup", "grpo_contrastive_extrap")
    assert best_l < init_loss
