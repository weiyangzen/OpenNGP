"""OpenNGP 快速上手示例：核心优化器、零视界元变速箱、EoS 曲率探针与视觉 Fast-ASAM。

本脚本仅使用极简合成张量演示优化器 API 接入方式，不包含任何业务模型结构。
"""

from __future__ import annotations

import torch
import torch.nn as nn

from ngp import (
    MetaGearboxConfig,
    NGPConfig,
    NGPMetaGearboxScheduler,
    NGPOptimizer,
    NGPProber,
    NGPProberConfig,
    NGPSAMWrapper,
    SAMConfig,
    classify_parameters,
)


def demo_llm_standard_and_meta_gearbox() -> None:
    """示例 1：Transformer / LLM 标准配置 + 零视界（无需 T_max）SDR 元变速箱。"""
    torch.manual_seed(0)
    model = nn.Sequential(
        nn.Linear(64, 192, bias=False),  # 模拟融合投影层
        nn.GELU(),
        nn.Linear(192, 64, bias=False),
        nn.LayerNorm(64),
        nn.Linear(64, 32, bias=False),
    )

    # 1) 四路几何自动路由：隐藏矩阵走 PolarExpress-5 + NorMuon + Cautious-AdEMAMix，
    #    1D 归一化与输出头自动隔离走对角自适应分支。
    groups, summary = classify_parameters(model, weight_decay=0.1, return_summary=True)
    print(f"[路由摘要] matrix={summary.matrix_tensors}, diag_decay={summary.diagonal_decay_tensors}, no_decay={summary.diagonal_nodecay_tensors}")

    opt = NGPOptimizer(
        groups,
        config=NGPConfig.preset("llm_pretrain", lr=3e-3, weight_decay=0.1, ortho_dtype="float32"),
    )

    # 2) 零视界元变速箱：完全不需要预先知道总训练步数 T_max，
    #    自动基于无量纲谷底速度比 SDR = v_ema / v_peak 完成升档、硬刹与退火。
    sched = NGPMetaGearboxScheduler(
        opt,
        model,
        config=MetaGearboxConfig(
            warmup_steps=4,
            probe_interval=8,
            sdr_anneal_thresh=0.125,
            teleport_tau=0.70,
        ),
    )

    x_train = torch.randn(16, 64)
    y_train = torch.randn(16, 32)
    x_scout = torch.randn(16, 64)
    y_scout = torch.randn(16, 32)

    def scout_loss_fn() -> float:
        with torch.no_grad():
            return float((model(x_scout) - y_scout).pow(2).mean().item())

    for step in range(24):
        sched.capture_pre_step_if_needed()
        opt.zero_grad()
        loss = (model(x_train) - y_train).pow(2).mean()
        loss.backward()
        opt.step()
        ev = sched.step(train_loss=float(loss.item()), scout_loss_fn=scout_loss_fn)
        if ev is not None:
            print(f"  [MetaGearbox step={ev.step:02d}] action={ev.action} alpha={ev.alpha:.4f} sdr={ev.sdr:.4f}")

    print(f"[示例 1 完成] final_scout_loss={scout_loss_fn():.5f}, alpha={sched.alpha:.4f}\n")


def demo_autopilot_and_prober() -> None:
    """示例 2：零配置 AutoPilot + EoS 曲率探针（对抗 3x–5x 错配超大 LR）。"""
    torch.manual_seed(1)
    model = nn.Sequential(nn.Linear(32, 64), nn.SiLU(), nn.Linear(64, 16))
    x = torch.randn(16, 32)
    y = torch.randn(16, 16)

    # 故意传入超大错配学习率 lr=0.05，交由 NGPProber 在线探测自动刹稳
    opt = NGPOptimizer(model, config=NGPConfig.preset("standard", lr=0.05, ortho_dtype="float32"))
    prober = NGPProber(
        opt,
        model,
        loss_fn=lambda m, b: (m(b[0]) - b[1]).pow(2).mean(),
        config=NGPProberConfig(probe_interval=5, warmup_steps=2),
    )

    for _ in range(15):
        prober.zero_grad()
        loss = (model(x) - y).pow(2).mean()
        loss.backward()
        prober.step(scout_batch=(x, y), train_loss=float(loss.item()))

    print(f"[示例 2 完成] 自动校准后 alpha={prober.alpha:.4f}, final_loss={(model(x) - y).pow(2).mean().item():.5f}\n")


def demo_vision_fast_asam() -> None:
    """示例 3：视觉 CNN（如 CIFAR-100 ResNet）速通配方 —— NGP 几何引擎 + 后段周期 Fast-ASAM。"""
    torch.manual_seed(2)
    cnn = nn.Sequential(
        nn.Conv2d(3, 16, kernel_size=3, padding=1, bias=False),  # 输入 Stem 自动保护不走正交化
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.Conv2d(16, 16, kernel_size=3, padding=1, bias=False),  # 隐藏卷积核自动走 PolarExpress-5
        nn.BatchNorm2d(16),
        nn.ReLU(),
        nn.AdaptiveAvgPool2d(1),
        nn.Flatten(),
        nn.Linear(16, 10),  # 输出分类头自动保护
    )
    groups = classify_parameters(cnn, weight_decay=0.15)
    v_opt = NGPOptimizer(groups, config=NGPConfig.preset("vision_speedrun", lr=4e-3, ortho_dtype="float32"))
    sam = NGPSAMWrapper(
        cnn,
        v_opt,
        config=SAMConfig(rho=1.0, adaptive=True, eta=0.01, every_k=2, start_step=2),
    )

    imgs = torch.randn(8, 3, 16, 16)
    labels = torch.randint(0, 10, (8,))
    loss_fn = nn.CrossEntropyLoss()

    val = 0.0
    for _ in range(6):
        def closure() -> torch.Tensor:
            return loss_fn(cnn(imgs), labels)

        val = sam.step(closure)  # 前段纯一阶加速，start_step 后自动开启周期 Fast-ASAM 平坦化
    print(f"[示例 3 完成] 最终 loss={val:.5f}")


if __name__ == "__main__":
    demo_llm_standard_and_meta_gearbox()
    demo_autopilot_and_prober()
    demo_vision_fast_asam()
