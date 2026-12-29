"""OpenNGP × GRPO 权重空间耦合引擎快速上手示例。

演示三大 GRPO 关联权重空间优化器组件：
  1. `NGPBoostV2Pool`：零 GPU 显存占用（Host-RAM BF16 Pinned）GRPO-LAWA 与 GRPO-Extrap 对比盆地外推；
  2. `MicrobatchDeltaWZoo`：切空间 Delta W-Zoo（零额外优化器显存，射线探测 + GRPO 对比外推 + SDR 悬崖退火）；
  3. `NGPWZoo`：弹性多轨迹权重动物园（GRPO-Advantage Soup + GRPO Contrastive Teleport）。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ngp import (
    MicrobatchDeltaWZoo,
    MicrobatchDeltaWZooConfig,
    NGPBoostV2Pool,
    NGPConfig,
    NGPOptimizer,
    NGPWZoo,
    WZooConfig,
    classify_parameters,
)


def demo_zero_vram_grpo_extrap_pool() -> None:
    """示例 1：NGPBoostV2Pool —— 零 GPU 显存主机内存 GRPO-Extrap 盆地外推。"""
    torch.manual_seed(42)
    target = torch.randn(32, 32)
    model = nn.Linear(32, 32, bias=False)
    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("llm_pretrain", lr=5e-3, ortho_dtype="float32"))

    # 关键：所有历史轨迹快照异步卸载到主机内存（0.0 MB 额外 GPU 显存），
    # 末尾在物理隔离的 scout 验证集上自动对比 raw / GRPO-LAWA / GRPO-Extrap，严格精英门控采纳。
    pool = NGPBoostV2Pool(
        model,
        opt,
        total_steps=20,
        pool_start_frac=0.40,
        snapshot_every=2,
        pool_window=8,
        delta_dtype=torch.float32,
        extrapolate_etas=(0.08, 0.18, 0.30),
    )

    def scout_eval(m: nn.Module) -> float:
        return float((m.weight - target).pow(2).mean().item())

    for step in range(1, 21):
        opt.zero_grad()
        noisy_target = target + 0.05 * torch.randn_like(target)
        loss = (model.weight - noisy_target).pow(2).mean()
        loss.backward()
        opt.step()
        if pool.should_snapshot(step):
            pool.record_snapshot(None)  # 延迟评估，训练期零前向停顿

    adopted, pre_l, post_l, win_k = pool.finalize(scout_eval)
    print(
        f"[NGPBoostV2Pool GRPO-Extrap] adopted={adopted} mode={pool.best_mode_picked} "
        f"k={win_k} scout_loss: {pre_l:.5f} -> {post_l:.5f} (host_pool={pool.host_pool_mb():.3f} MB, gpu_extra=0.0 MB)"
    )


def demo_tangent_space_delta_wzoo() -> None:
    """示例 2：MicrobatchDeltaWZoo —— 切空间 GRPO Delta W-Zoo（无额外优化器状态显存）。"""
    torch.manual_seed(77)
    target = torch.randn(32, 32)
    model = nn.Linear(32, 32, bias=False)
    with torch.no_grad():
        model.weight.copy_(target + 1.5 * torch.ones_like(target))

    opt = NGPOptimizer(model, config=NGPConfig(lr=2e-3, ortho_dtype="float32"))
    dzoo = MicrobatchDeltaWZoo(
        opt,
        model,
        config=MicrobatchDeltaWZooConfig(
            warmup_steps=2,
            zoo_interval=4,
            alpha_init=1.20,
            alpha_max=2.80,
            grpo_beta=1.6,
            grpo_eta=0.35,
            sdr_anneal_thresh=0.18,
        ),
    )

    def crn_scout_loss() -> float:
        return float((model.weight - target).pow(2).mean().item())

    for _ in range(16):
        opt.zero_grad()
        loss = (model.weight - target).pow(2).mean()
        loss.backward()
        opt.step()
        ev = dzoo.step(crn_scout_loss_fn=crn_scout_loss)
        if ev is not None:
            print(
                f"  [DeltaWZoo step={ev.step:02d}] phase={ev.phase} winner={ev.winner} "
                f"alpha={ev.alpha:.4f} s_grpo={ev.s_grpo:.3f} sdr={ev.sdr:.3f} l_best={ev.l_best:.5f}"
            )

    best_mode, best_l = dzoo.finalize_to_best(crn_scout_loss)
    print(f"[MicrobatchDeltaWZoo 完成] finalize_mode={best_mode}, scout_loss={best_l:.5f}")


def demo_elastic_grpo_wzoo() -> None:
    """示例 3：NGPWZoo —— 弹性多轨迹 GRPO-Advantage Soup 与对比瞬移。"""
    torch.manual_seed(99)
    model = nn.Sequential(nn.Linear(16, 32), nn.ReLU(), nn.Linear(32, 8))
    x_tr, y_tr = torch.randn(16, 16), torch.randn(16, 8)
    x_sc, y_sc = torch.randn(16, 16), torch.randn(16, 8)

    opt = NGPOptimizer(classify_parameters(model), config=NGPConfig.preset("standard", lr=5e-3, ortho_dtype="float32"))
    wzoo = NGPWZoo(
        model,
        opt,
        loss_fn=lambda m, b: (m(b[0]) - b[1]).pow(2).mean(),
        config=WZooConfig.preset("balanced", horizon_steps=4, max_zoo_size=6),
    )

    for _ in range(12):
        wzoo.step(train_batch=(x_tr, y_tr), scout_batch=(x_sc, y_sc))

    final_loss = float((model(x_sc) - y_sc).pow(2).mean().item())
    print(f"[NGPWZoo 完成] scout_loss={final_loss:.5f}, 历史轮数={len(wzoo.history)}")


if __name__ == "__main__":
    demo_zero_vram_grpo_extrap_pool()
    demo_tangent_space_delta_wzoo()
    demo_elastic_grpo_wzoo()
