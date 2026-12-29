# OpenNGP：通用几何感知元优化器与 GRPO 权重空间加速引擎

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](pyproject.toml)

**OpenNGP** 是面向 PyTorch 的**跨架构、高泛化通用优化器与元优化套件**，将五大核心思想统一进一套零配置、可插拔的工程实现中：

1. **几何感知矩阵预处理（Layer 1）**：四路自动参数路由 + 融合 `QKV`/`SwiGLU` 自动分块 + 零同步 5 步 `Polar Express` 批量正交化 + `NorMuon` 行方差归一化 + `Cautious-AdEMAMix` 符号同向双轨谷底记忆 + 维度封顶 Kronecker `SOAP`。
2. **零视界元调度与非贪心曲率探针（Layer 2）**：完全不依赖总训练步数 `T_max` 的无量纲谷底速度比 `SDR` 元变速箱（`NGPMetaGearboxScheduler`）、事件触发非贪心 EoS 曲率探针（`NGPProber`）、零额外显存语义族自适应调控器（`NGPAdaptiveGovernor`）、尺度不变周期 `Fast-ASAM`（`NGPSAMWrapper`）以及多目标稳态冲突投影平衡器（`NGPObjectiveBalancer`）。
3. **GRPO 权重空间与切空间加速引擎（Layer 3）**：将 GRPO 的**无 Critic 组内相对优势归一化**迁移至参数空间与切空间——包含零 GPU 显存占用的主机内存对比外推池（`NGPBoostV2Pool`：`GRPO-LAWA` + `GRPO-Extrap`）、无额外优化器显存的切空间射线外推引擎（`MicrobatchDeltaWZoo`），以及弹性多轨迹权重动物园（`NGPWZoo`）。

> **开源边界与许可协议声明**
> - **只开源泛化能力最强的通用优化器与 GRPO 权重空间代码，不开源任何特定业务模型架构或权重**；全部 11 个核心模块完全与模型解耦，可直接无缝接入任意 `Llama / GPT / Modded-NanoGPT / Loop Transformer / ResNet / ViT / 扩散与音频网络`。
> - **许可协议**：本项目采用 **[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE)** 开源。请在使用或二次分发前完整阅读 [`LICENSE`](LICENSE) 第 2 条排除条款。

---

## 一、核心原理：NGP 如何系统性碾压 `D-Muon` / `ModdedMuon` / `AdamW` / `SGDM`？

传统一阶对角优化器（`AdamW`、`SGDM`）忽略了隐藏层权重矩阵的谱几何结构；而新一代矩阵正交优化器（`D-Muon` / `DistributedMuon`、`ModdedMuon`）虽然迈出了关键一步，但在**融合层奇异谱耦合、首尾层与门控误正交化、单轨动量短视、强依赖离线 `T_max` 退火、以及缺乏权重空间 GRPO 外推**五个维度上存在系统性天花板。OpenNGP 从第一性原理逐一击穿这五大瓶颈：

```mermaid
flowchart LR
    A["任意 PyTorch 模型\nLLM / Loop / CNN / ViT"] --> B["Layer 1: router.py\n四路自动路由 + QKV/GLU 自动分块\n隔离 Stem / Head / Router / Loop门控"]
    B --> C["Layer 1: engine.py + polar.py + soap.py\n5步 Polar Express 批量bmm正交化\n+ NorMuon + Cautious-AdEMAMix双轨"]
    C --> D["Layer 2: scheduler.py / prober.py / sam.py\n零视界 SDR 元变速箱 (0 T_max)\n+ EoS非贪心探针 + 后段周期Fast-ASAM"]
    D --> E["Layer 3: boost.py + zoo.py (GRPO 引擎)\n0-VRAM Host-RAM GRPO-Extrap 对比外推\n+ 切空间 MicrobatchDeltaWZoo / NGPWZoo"]
```

### 为什么 `NGP` 在「纯换优化器（Tier R1）」就能直接碾压 `D-Muon` 与 `ModdedMuon`？

| 痛点维度 | `D-Muon` / `ModdedMuon` 的结构性缺陷 | OpenNGP 的根治方案与对应源码 | 实测直接收益（同构冻结架构） |
| :--- | :--- | :--- | :--- |
| **融合层奇异谱混叠** | 把 `c_attn (3d, d)` 或 `gate_up_proj (2d_ff, d)` 当成单个大矩阵正交化，混叠 Q/K/V 谱空间并使 `Moonlight` 缩放误放大 $\sqrt{3}\approx 1.732\times$ | **`ngp/router.py` + `ngp/engine.py`**（`Law L1`）：自动识别融合投影并拆分为 3 个 `(d, d)` 或 2 个 `(d_ff, d)` 独立子块，在单个 3D `torch.bmm` 核内并行正交化 | `Llama-124M` 上 `A0 → A1` **零墙钟开销**净降 **`-0.0137 nats`** |
| **正交多项式效率与收缩性** | 官方 `ModdedMuon` 跑 12 步 Newton-Schulz 开销大；若强截短至 3–4 步，非收缩多项式会将小奇异值放大至 `1.87×` | **`ngp/polar.py`**：Zolotarev/Remez 5 步 `Polar Express` + 同形分桶 3D `torch.bmm`（减少 `3×–13×` Kernel 启动），并在 `<5` 步自动切换严格收缩五次多项式 | `Modded-NanoGPT` 上 `B1 PolarNorMuon` 比 12 步 `NS` 单步**反快 `20.6 ms/step`**，40% 节点提前 **`4.55 min`** 且更低 `-0.0084 nats` |
| **单轨短视动量 vs 峡谷轴向记忆** | `D-Muon` 仅维护单一短视动量，在高曲率峡谷中纵向推进与横向震荡互相掣肘 | **`ngp/engine.py`**（`Cautious-AdEMAMix`）：短轨追踪局部陡降 + 长轨 ($\beta_3=0.995$) 记忆峡谷主轴，配合**符号同向门控**仅在梯度与动量一致时放行，同时把矩阵与词表学习率解耦 | `Llama-124M` 冻结官方 `Cosine` 下，纯优化器 **`NGP-A2` (`4.0761`) 碾压 `D-Muon` (`4.1223`) 达 `-0.0462 nats` (`-2.79 PPL`)**；`NGP-A3` 拿下 **`39.05%` 5-Task ZS (`+1.08 pp`)** |
| **首尾层 / 路由 / Loop 门控误伤** | 粗暴按 `ndim >= 2` 路由，把词表、CNN 首层卷积、分类头、MoE `router`、Loop `loop_gate / halt_head` 与低秩 LoRA 全部送进正交化导致坍塌 | **`ngp/router.py`**（`Law L2`）：基于命名分段与形状启发式的四路自动隔离，完整保护输入 Stem (`in_channels<=3`)、输出 Head、共享词表、SSM/DeltaNet 门控以及 **Loop Transformer 专属门控/停止头** | `CIFAR-100` 纯一阶立降 `-0.176 CE`；**`Loop Transformer` 跨 `S5-0/S5-1/S5-2` 全线压制 `D-Muon` (`-0.010 ~ -0.050 nats`)** |
| **强依赖离线 `T_max` 与超参脆弱** | `Cosine` / `WSD` 必须提前知道精确总步数 `T_max`；一旦学习率拍错 `3×–5×`，`AdamW` 崩溃、`Muon` 长程过冲退化 | **`ngp/scheduler.py` + `ngp/prober.py`**（`Law L8`）：通过无量纲谷底速度比 $\text{SDR}_t = v_{\text{ema}} / v_{\text{peak}}$ 驱动**零视界元变速箱**自动升档/硬刹/自退火；配合 EoS 2 点非贪心探针自动把 `3×–5×` 错配 LR 刹回甜点区 | `Llama-124M` `<40%` 墙钟零预知盲跑 **`S8 = 4.3275 / ZS 36.88%`**，直接打败预知 `T_max` 的离线 `WSD` (`4.3390`) 与 `D-Muon` (`4.3619`)；`Mini-BERT 5× LR` 下 `91.70%` vs `AdamW 26.46%` |
| **退火期权重融合反向退化** | 传统 `Uniform-LAWA` 在陡峭退火期把前期高 loss 快照与末尾锐利点做凸平均，反而系统性劣化 `+0.018 ~ +0.026 nats` | **`ngp/boost.py` + `ngp/zoo.py`**（`GRPO 权重空间引擎`）：零 GPU 显存卸载 BF16 快照至主机内存，用 GRPO 相对优势构造对比方向 $\theta_{\text{anchor}} + \eta(\theta^+ - \theta^-)$ 向前外推，并在独立 `scout` 集上严格精英门控 | 全部速通实验 **`100%` 稳定正采纳**；`Modded-NanoGPT` 上 `B5 NGP-Apex` 较 `ModdedMuon` **少 `400` 步 (`1.142×`)、省 `305.3s` 墙钟**；`WikiGPT-50M` 仅用 **`58.9%` 显存**双杀 `AdamW` 与 `Muon` |

---

## 二、和 GRPO 关联的核心权重空间代码体系（`ngp/boost.py` & `ngp/zoo.py`）

OpenNGP 将强化学习中 **GRPO（Group Relative Policy Optimization）** 的核心数学思想——**无需 Critic 网络，直接在一组候选轨迹内计算尺度不变的组内相对优势**：

$$A_i = -\frac{L_i - \mu_G}{\sigma_G + \varepsilon}, \qquad w_i = \operatorname{softmax}(\beta A_i)$$

系统推广到神经网络训练的**权重空间（Weight Space）**与**切空间（Tangent Space）**，整理为三大开箱即用的模块（完整数学推导与调参手册见 [`docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md`](docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md)）：

1. **`NGPBoostV2Pool`（[`ngp/boost.py`](ngp/boost.py)）—— 零 GPU 显存主机内存 `GRPO-LAWA` & `GRPO-Extrap` 对比外推器**
   - **0.0 MB 额外 GPU 显存**：训练期异步将 BF16 权重快照通过 pinned memory 卸载到 Host RAM（单次拷贝 `~15 ms`，支持 `record_snapshot(None)` 零停顿延迟打分）。
   - **突破凸包下界（`GRPO-Extrap`）**：在独立 `scout` 集上按相对优势 $A_i$ 将轨迹拆分为精英组质心 $\theta^+$ 与谷壁组质心 $\theta^-$，沿去噪后的峡谷主降轴执行非贪心对比外推 $\theta_{\text{cand}}(\eta) = \theta_{\text{anchor}} + \eta(\theta^+ - \theta^-)$，彻底根治 `Uniform-LAWA` 拖后腿的问题。
   - **内置 `teleport_to_basin()`（退火中段瞬移 + 动量阻尼）** 与 **`recalibrate_bn()`（CNN BatchNorm 融合后自动重校准）**。
2. **`MicrobatchDeltaWZoo`（[`ngp/zoo.py`](ngp/zoo.py)）—— 切空间 GRPO `Delta W-Zoo`（零额外优化器显存）**
   - **为何切空间严格优于全权重 `W-Zoo`**：全权重 `BF16` 平均会吞噬小步长尾数且需要复制多份优化器状态；`MicrobatchDeltaWZoo` 仅保留共享窗口锚点 $W_{\text{anchor}}$ 与 GPU FP32 影子缓冲，在切空间 $T_{W_{\text{anchor}}}\mathcal{M}$ 内评估去噪谷底切向量 $\Delta W_{\text{valley}} = \bar{W}_k - \bar{W}_{k-1}$ 的多尺度射线，计算 GRPO 优势加权步长继承 $s_{\text{GRPO}}$ 与对比外推 $\Delta W^+ + \eta(\Delta W^+ - \Delta W^-)$（支持 `reortho_matrix_delta` 切空间极分解重正交化），结合无量纲 `SDR` 自动触发陡峭悬崖退火。
3. **`NGPWZoo` 与 `NGPBoost`（[`ngp/zoo.py`](ngp/zoo.py)、[`ngp/boost.py`](ngp/boost.py)）—— 弹性多轨迹动物园与低显存 DiLoCo-GRPO**
   - 支持 **Copy-on-Write (`cow_opt_state`) 优化器状态**、弹性池呼吸（平台期自动扩容、顺畅期收缩）、**次优宽限期（Subprime Grace）** 跨越非凸鞍点，以及多分支 `GRPO` 软加权外层 Nesterov 融合（零训练 Token 浪费）。

---

## 三、全套对照实验结果大表（逐列独立 `🏅 🥈 🥉` 机械校验）

> **严谨实验纪律说明**：
> - 所有对比均严格区分因果层级：**`Tier R0`（外部原装基线）→ `Tier R1`（纯换优化器，锁死外部原始调度器）→ `Tier R2`（优化器 + 元调度 / GRPO 池）**；
> - 所有在线选优与权重池门控**严格只读物理隔离的 `scout` 集**，`val` 留出集零泄漏；
> - 下方每一张表均以**行代表实验方案、列代表评测指标**，所有可比数值列均按表头优化方向（`↓` 越小越优、`↑` 越大越优）采用标准竞赛排名（`1, 1, 3`）独立标注 **`🏅 🥈 🥉`**。

### 3.1 官方 `Modded-NanoGPT` Track-3 优化速通基准（`GPT-124M`, `FineWeb-10B`, 单卡 `RTX PRO 6000`）

> 100% 冻结官方 [`KellerJordan/modded-nanogpt`](https://github.com/KellerJordan/modded-nanogpt) `train_gpt_simple.py` 架构（`162.35M` 参数、`seed=0`）、冻结 `FineWeb-10B` 语料与冻结全局批大小 `524,288 tok/step`，达标门槛 `val_loss <= 3.2800`（`10.49M` 留出 Token）。

| 实验方案 / 血缘 (`seed=0`, 冻结 `GPT-124M`) | 因果层级 | 视界步数 | `ms/step` ↓ | 峰值显存 (MiB) ↓ | 达 `≤3.28` 步数 ↓ | 步数提速 ↑ | 达 `≤3.28` 纯墙钟 ↓ | `40%` `val_loss` ↓ | `70%` `val_loss` ↓ | 终局 `val_loss` ↓ | 全程墙钟 (s) ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`B5 · NGP-Apex` (`Opt+Sched+GRPO-Extrap`)** | Tier R2 全栈 | 2,900 | 1,902.0 | 60,559 | 🏅 **2,825** (`-400`) | 🏅 **1.142×** | 🏅 **5,368.2s** | 3.60144 | 3.40314 | 🥈 **3.27799** | 🥉 **5,515.9s** |
| **`NGP-Optimizer-Only`** (锁死官方 `linear_wsd` + `μ=0.95`) | Tier R1 纯优化器 | 3,250 | 1,886.7 | 61,123 | 🥈 **3,125** (`-100`) | 🥈 **1.032×** | 🥉 5,894.6s | 3.61099 | 3.42518 | 🏅 **3.26799** | 6,131.9s |
| **`A0 · Baseline-ModdedMuon`** (官方 #36 `NS-12`) | Tier R0 强基线 | 3,250 | 1,759.2 | 🏅 57,088 | 🥉 3,225 | 🥉 1.000× | 🥈 5,673.5s | 3.57784 | 3.41324 | 🥉 3.27818 | 5,717.5s |
| `B3 · NGP-SOAP-Muon` (`20×5` 血缘) | Tier R2 消融 | 2,900 | 1,863.4 | 59,842 | 未达 | — | — | 🥈 3.55148 | 🏅 **3.38600** | 3.28507 | 🥈 5,403.8s |
| `B2 · NGP-AdEMAMix Dual-Rail` (`20×5` 血缘) | Tier R2 消融 | 2,900 | 🥉 1,740.8 | 57,571 | 未达 | — | — | 🏅 **3.55057** | 🥈 3.39283 | 3.29998 | 🏅 **5,048.4s** |
| `B1 · NGP-PolarNorMuon` (`20×5` 血缘，70% 剪枝) | Tier R2 消融 | 2,900 | 🥈 1,738.6 | 🥈 57,235 | — | — | — | 🥉 3.56948 | 🥉 3.40026 | — *(70%剪枝)* | — |
| `Baseline-AdamW` (Track-3 #2 纯 AdamW) | Tier R0 基线 | 3,250 | 🏅 1,711.8 | 🥉 57,413 | 未达 (`>3,250`) | — | — | 3.84854 | 3.62727 | 3.52585 | 5,563.3s |

- **核心结论**：
  1. **纯换优化器（`NGP-Optimizer-Only` vs `A0 ModdedMuon`）**：锁死官方 `linear_wsd` 和固定 `μ=0.95`，仅替换优化器即提前 **`100` 步达标（`3,125` vs `3,225`）**，并在同 `3,250` 步时下探到 **`3.26799`**（比 `ModdedMuon 3.27818` 深 **`-0.01019 nats`**，比 `AdamW 3.52585` 深 **`-0.25786 nats`**）。
  2. **全栈协同（`B5 · NGP-Apex`）**：结合 `PowerCool` 与零显存 `GRPO-Extrap(0.30)`，仅需 **`2,825` 步（比 `ModdedMuon` 少 `400` 步，`1.142×` 步数提速）**、单卡纯墙钟 **`5,368.2s`（净省 `305.3s` / `5.09 min`）** 率先击穿 `3.2800`。

---

### 3.2 基础大模型 `Llama-124M` 正面碾压 `D-Muon` / `MARS` / `AdamW`（单卡 `RTX 4090 48GB`）

> 100% 遵循标准 [`epfml/llm-optimizer-benchmark`](https://github.com/epfml/llm-optimizer-benchmark) 协议（冻结同构 `Llama-124M`、`FineWeb sample-100BT` 非重复流式语料 + 完整 5 项零样本评测 `HellaSwag / PIQA / ARC-Easy / ARC-Challenge / SciQ`）。

| 实验方案 (`Llama-124M`, `FineWeb-100BT`, `seed=0`) | 因果层级 | 预知 `T_max` | 总墙钟 (s) ↓ | 相对 `D-Muon` 墙钟 ↓ | 实吃 Tokens (M) ↑ | 峰值显存 (MiB) ↓ | `val_loss` ↓ | `Val PPL` ↓ | `5-Task ZS` ↑ | `HS` ↑ | `PIQA` ↑ | `ARC-E` ↑ | `ARC-C` ↑ | `SciQ` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP + WSD-Sqrt + GRPO-Extrap`** (`100%` 满档冲顶) | Tier R2 全栈 | ✅ | 741.7 | 100.6% | 🏅 101.2 | 31,933 | 🏅 **4.0682** | 🏅 **58.45** | 38.00% | 🥈 26.79 | 57.56 | 🥉 33.08 | 🥉 21.84 | 50.60 |
| **`NGP-A2`** (`QKV 3-Split + Cautious-AdEMA`, 冻结官方 `Cosine`) | Tier R1 纯优化器 | ✅ | 744.9 | 101.0% | 🥈 98.3 | 31,931 | 🥈 **4.0761** | 🥈 **58.91** | 🥈 **38.69%** | 🏅 27.05 | 57.62 | 🥈 33.21 | 21.76 | 🥈 53.80 |
| **`NGP-A3`** (`QKV 3-Split + Ungated-AdEMA`, 冻结官方 `Cosine`) | Tier R1 纯优化器 | ✅ | 741.9 | 100.6% | 🥈 98.3 | 31,931 | 🥉 **4.0814** | 🥉 **59.23** | 🏅 **39.05%** | 🥉 26.64 | 🥈 58.43 | 🏅 33.75 | 🥉 21.84 | 🏅 54.60 |
| `NGP-A1` (`QKV 3-Split + NorMuon`, 冻结官方 `Cosine`) | Tier R1 纯优化器 | ✅ | 739.0 | 100.2% | 🥈 98.3 | 31,457 | 4.1022 | 60.47 | 38.02% | 26.41 | 🏅 58.98 | 33.00 | 21.33 | 50.40 |
| **`NGP 69.5% 墙钟`** (`WSD 65.5K`, **提前 30.5% 反超满档 `D-Muon`**) | Tier R2 中档 | ✅ | 512.7 | 69.5% | 65.5 | 🏅 17,134 | **4.1114** | **61.03** | 37.98% | — | — | — | — | — |
| `NGP-A0` (无 QKV 分块 / 无 AdEMA, 冻结官方 `Cosine`) | Tier R1 消融 | ✅ | 738.7 | 100.2% | 🥈 98.3 | 31,453 | 4.1159 | 61.31 | 🥉 38.18% | 26.49 | 🥉 58.38 | 32.41 | 🥈 21.93 | 51.70 |
| **`D-Muon` (满档外部最强基线, `lr=2e-3`, 官方 `Cosine`)** | Tier R0 强基线 | ✅ | 737.3 | 100.0% | 🥈 98.3 | 31,464 | 4.1223 | 61.70 | 37.97% | 26.52 | 57.67 | 32.11 | 21.67 | 🥉 51.90 |
| **`S8 · NGP + MetaGearbox 2D`** (`<40%` **零视界盲跑**胜离线 `WSD`!) | Tier R2 零视界 | ❌ 盲跑 | 🥉 **286.6** | 🥉 **38.9%** | 37.2 | 31,445 | 4.3275 | 75.75 | 36.88% | 26.32 | 56.15 | 32.07 | 21.16 | 48.70 |
| `S7 · NGP + MetaGearbox 1D` (`<40%` 固定 `65.5K` 零视界盲跑) | Tier R2 零视界 | ❌ 盲跑 | 🥉 **286.6** | 🥉 **38.9%** | 38.2 | 31,445 | 4.3402 | 76.72 | 36.53% | 26.46 | 57.18 | 31.78 | 21.33 | 45.90 |
| `D-Muon + 离线 WSD-Sqrt` (`<40%` 同调度对照) | Tier R2 对照 | ✅ | 🏅 286.2 | 🏅 38.8% | 40.4 | 🥉 30,982 | 4.3619 | 78.41 | 36.29% | 🥉 26.64 | 56.75 | 31.44 | 20.31 | 46.30 |
| `D-Muon + MetaGearbox 1D` (`<40%` 验证调度器跨优化器通用性) | Tier R2 跨优化器 | ❌ 盲跑 | 286.7 | 🥉 38.9% | 38.4 | 31,445 | 4.3772 | 79.62 | 36.52% | 26.41 | 56.91 | 30.68 | 🏅 22.18 | 46.40 |
| `D-Muon Raw` (`<40%` `Cos745s` 未退火截断) | Tier R0 截断 | ❌ | 🏅 286.2 | 🏅 38.8% | 40.4 | 🥈 30,973 | 4.4386 | 84.66 | 35.74% | 26.43 | 56.37 | 31.02 | 19.28 | 45.60 |
| `MARS` (满档外部基线, 官方 `Cosine`) | Tier R0 基线 | ✅ | 725.0 | 98.3% | 🥈 98.3 | 32,285 | 4.5331 | 93.04 | 33.56% | 25.64 | 54.52 | 29.63 | 20.31 | 37.70 |
| `AdamW` (满档调优 `2e-3`, 官方 `Cosine`) | Tier R0 基线 | ✅ | 718.3 | 97.4% | 🥈 98.3 | 31,778 | 4.6980 | 109.73 | 32.22% | 25.14 | 54.84 | 29.88 | 21.25 | 30.00 |

- **三大碾压性结论（正面击穿 `D-Muon`）**：
  1. **满墙钟纯优化器碾压**：在完全冻结官方 `Cosine` 调度与 `131K` 批大小下，仅把 `D-Muon` 换成 `NGP-A2` 即从 `4.1223 / PPL 61.70` 降至 **`4.0761 / PPL 58.91`（`-0.0462 nats` / `-2.79 PPL`）**，`NGP-A3` 更把 5 项零样本从 `37.97%` 拉升至 **`39.05%`（`+1.08 pp`）**；叠加 `GRPO-Extrap` 全栈进一步下探至 **`4.0682 / PPL 58.45`（比 `D-Muon` 净赢 `-0.0542 nats`，比 `AdamW` 净赢 `-51.3 PPL`）**。
  2. **提前 `30.5%` 墙钟反超满档 `D-Muon`**：`NGP` 在 **`69.5%` 墙钟（`512.7s`, 仅 `65.5M` tokens）** 即达到 **`4.1114 / PPL 61.03 / ZS 37.98%`**，全面提前反超跑满 `100%` 墙钟（`737.3s`, `98.3M` tokens）的 `D-Muon`（`4.1223 / PPL 61.70 / ZS 37.97%`）。
  3. **`<40%` 墙钟零视界盲跑（无需 `T_max`）击败离线 `WSD` 与 `D-Muon`**：`S8`（`NGP + NGPMetaGearbox 2D`，**完全不传入总步数 `T_max`**）在 `38.9%` 墙钟（`286.6s`）跑出 **`4.3275 / PPL 75.75 / ZS 36.88%`**，同时击败预知 `T_max` 的 `D-Muon + WSD` (`4.3619`) 以及跑满 `100%` 墙钟的 `MARS` (`4.5331`) 与 `AdamW` (`4.6980`)；且把同一套 `MetaGearbox` 挂到 `D-Muon` 上也能把盲截断 `4.4386` 救回至 `4.3772`，证实调度器本身具备跨优化器通用性。

---

### 3.3 单卡 `RTX 4090 48GB` `Modded-NanoGPT (GPT-124M)`：满档、`<=40%` 速通、切空间 `Delta W-Zoo` 与零配置 `AutoPilot`

> 同构冻结 `GPT-124M`（`162.35M` 参数、`seed=0`），全面对比官方 `ModdedMuon (#36)`、外部 `D-Muon`、`AdamW` 与 NGP 各层级能力（含 `MicrobatchDeltaWZoo` 切空间 GRPO、`MetaGearbox` 零视界盲跑、`AutoPilot` 零配置容错与 `<=40%` 3-Seed 全胜记录）。

| 实验方案 (`Modded-NanoGPT GPT-124M`, `1× RTX 4090 48GB`) | 因果层级 | 预知 `T_max` | 总墙钟 (s) ↓ | 相对 `F1` 墙钟 ↓ | 实吃 Tokens (M) ↑ | `val_loss` ↓ | `Val PPL` ↓ | `5-Task ZS` ↑ | `HS` ↑ | `PIQA` ↑ | `ARC-E` ↑ | `ARC-C` ↑ | `SciQ` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F5 · NGP EqualWall Meta Full`** (`PolarNorMuon + Cliff + Shadow`) | Tier R2 满档 | ✅ | 731.7 | 100.0% | 🥉 100.8 | 🏅 **3.9258** | 🏅 **50.70** | 🥉 39.28% | 🥈 26.91 | 🥉 59.09 | 🏅 34.93 | 21.16 | 🥈 54.30 |
| **`F2b · NGP-PolarNorMuon Opt-Only`** (锁死官方 `linear_wsd`) | Tier R1 纯优化器 | ✅ | 711.1 | 97.2% | 98.3 | 🥈 **3.9377** | 🥈 **51.30** | 🥈 39.45% | 🏅 27.15 | 🏅 59.58 | 34.43 | 🥉 22.10 | 🥉 54.00 |
| **`NGP-Apex40-Adaptive (3-Seed 均值)`** (`<=40%` 墙钟 **3/3 全胜 100% F1**) | Tier R2 `<40%` 3-Seed | ✅ | 288.0±0.7 | 39.37% | 🏅 167.9 | 🥉 **3.9505±0.003** | 🥉 **51.96** | 🏅 **40.11±0.11%** | 🥉 26.86 | 58.60 | 🥈 34.82 | 21.24 | 🏅 59.03 |
| **`F1 · Raw ModdedMuon Full`** (官方 #36 `100%` 满档锚点) | Tier R0 强基线 | ✅ | 731.6 | 100.0% | 98.3 | 3.9548 | 52.19 | 39.11% | 26.72 | 🏅 59.58 | 🥉 34.64 | 20.99 | 53.60 |
| `B0 · Raw D-Muon Cosine Full` (外部 `D-Muon` `100%` 满档) | Tier R0 基线 | ✅ | 732.0 | 100.1% | 🥈 102.4 | 3.9919 | 54.16 | 38.37% | — | — | — | — | — |
| **`C31 · NGP + MicrobatchDeltaWZoo`** (`40→20` 切空间 GRPO 漏斗 #1) | Tier R2 GRPO切空间 | ✅ | 289.6 | 39.59% | 36.6 | 4.2676 | 71.35 | 36.32% | 26.31 | 56.47 | 31.73 | 🏅 23.38 | 43.70 |
| `C17 · NGP + ReOrtho DeltaWZoo` (锁死 `seq=1024` 切空间 GRPO) | Tier R2 GRPO切空间 | ✅ | 288.7 | 39.47% | 37.5 | 4.2825 | 72.42 | 35.42% | 25.88 | 56.42 | 30.56 | 21.84 | 42.40 |
| **`S7 · NGP MetaGearbox γ*=0.85`** (`<40%` **零视界盲跑**胜离线 `WSD`!) | Tier R2 零视界 | ❌ 盲跑 | 🥉 287.5 | 🥉 39.30% | 36.7 | 4.3270 | 75.72 | 35.56% | 25.73 | 56.80 | 30.51 | 🥈 22.27 | 42.50 |
| `F3 · NGP AutoPilot 零配置` (`NGPOptimizer(model, lr=3e-4)` + `Cosine`) | Tier R1 零配置 | ✅ | 709.6 | 97.0% | 98.3 | 4.3316 | 76.06 | 33.76% | 25.58 | 55.82 | 30.30 | 🥉 22.10 | 35.00 |
| `S1b · ModdedMuon + 离线 WSD40` (`<40%` 预知 `T_max` 对照) | Tier R2 对照 | ✅ | 🏅 286.9 | 🏅 39.22% | 36.2 | 4.3401 | 76.72 | 35.45% | 26.16 | 56.15 | 31.02 | 21.42 | 42.50 |
| `S2 · NGP Opt-Only Trunc40` (`<40%` 未退火截断) | Tier R1 截断 | ❌ | 287.6 | 39.32% | 39.5 | 4.4477 | 85.43 | 34.72% | 26.18 | 55.60 | 29.08 | 21.84 | 40.90 |
| `S1 · Raw ModdedMuon Trunc40` (`<40%` 未退火截断) | Tier R0 截断 | ❌ | 🥈 287.2 | 🥈 39.26% | 38.5 | 4.4589 | 86.39 | 34.16% | 25.88 | 55.82 | 29.55 | 20.65 | 38.90 |
| `F0 · Raw AdamW Full` (`100%` 满档 `AdamW 1.5e-3`) | Tier R0 基线 | ✅ | 686.8 | 93.88% | 98.3 | 5.1951 | 180.38 | 29.98% | 24.95 | 52.56 | 27.65 | 21.76 | 23.00 |

- **核心亮点**：
  - **纯优化器双杀速度与精度**：`F2b`（锁死官方 `linear_wsd`）比官方 `F1 ModdedMuon` **快 `20.5s`（`711.1s` vs `731.6s`）且 `val_loss` 低 `-0.0171 nats`（`3.9377` vs `3.9548`）、5-Task ZS 更高（`39.45%` vs `39.11%`）**；同墙钟 `F5` 进一步压至 **`3.9258 / PPL 50.70`**（较 `B0 D-Muon 3.9919` 领先 **`-0.0661 nats`**）。
  - **切空间 GRPO 引擎 (`MicrobatchDeltaWZoo`) 断层领先**：在同 `<40%` 墙钟与同等 `~37M` Token 下，切空间 GRPO 引擎 `C31`（`4.2676 / PPL 71.35 / ZS 36.32%`）比预知 `T_max` 的 `ModdedMuon + WSD40`（`4.3401`）净胜 **`-0.0725 nats`**，且独立 `scout.bin` 零误差选出真实 Top-3。
  - **零配置 `AutoPilot` 兜底**：即使用户直接写 `NGPOptimizer(model, lr=3e-4)` 搭配 `AdamW` 的 `Cosine` 调度（零手动分组调参），`F3` 依然跑出 **`4.3316 / PPL 76.06`**，碾压满档精调 `AdamW`（`5.1951 / PPL 180.38`）超 **`104` PPL**。
  - **`<=40%` 墙钟三随机种子 `3/3` 反杀 `100%` 官方 `ModdedMuon`**：`NGP-Apex40-Adaptive` 仅用 **`39.37%` 墙钟（`288.0s`，真提速 `2.54×`）**，3 个独立随机种子全部击败 `100%` 官方 `F1 ModdedMuon`（`3.9505 ± 0.0031` vs `3.9548`，5-Task ZS **`40.11% ± 0.11%`** vs `39.11%`）。

---

### 3.4 分形循环架构 `Loop Transformer (124M)` 上 `NGP` vs `D-Muon` 完整对照（单卡 `RTX PRO 6000`）

> 在权重共享的循环 Transformer（`Prelude + Core × K + Coda`，如 `2+8×2+2`、`3+6×3+3`、`2+4×5+2`）中，同一套权重矩阵被反复迭代作用 $K$ 次，对优化器的**频谱稳定性、有效秩保持能力以及门控参数隔离**提出极高要求。下表展示 NGP 在 `100%` 标准训练、`Shared-KV` 以及 `500%` 长程训练下对同构 `D-Muon` 的全面优势。

| 分形循环架构与优化器 (`124M`, 单卡 `RTX PRO 6000`) | 参数 (M) ↓ | 有效深度 `L_eff` ↑ | 墙钟等效层 `L_wall` ↓ | `100%` `val` ↓ | `100%` `ZS` ↑ | `1.00ep` 等Token `val` ↓ | `1.00ep` `ZS` ↑ | `500%` 长训 `val` ↓ | `500%` `ZS` ↑ | 压缩率 `ρ` ↓ | `K=1..8` 稳定性 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FS3 · Loop 2+8×2+2` + `NGP`** (纯共享核 `100%`) | 123.66 | 20L | 🥉 17.3L | 🥈 **3.98355** | 39.02% | — | — | — | — | 🏅 0.5442 | 0.00005 |
| **`FS1 · Loop 2+4×5+2` + `NGP`** (仅 8 层物理深度) | 🏅 **95.35** | 🥈 24L | 🥈 15.0L | 🥉 3.99353 | 38.70% | — | — | — | — | 🥈 0.5758 | 🏅 **0.00000** |
| **`FS2 · Loop 3+6×3+3` + `NGP`** (均衡循环核) | 123.66 | 🥈 24L | 18.0L | 4.01014 | 🥈 **39.19%** | — | — | — | — | 🥉 0.6034 | 🏅 **0.00000** |
| `FS9 · Loop 3+6×3+3` + `D-Muon` (同 `FS2` 公平外控) | 123.66 | 🥈 24L | 18.3L | 4.04359 | 38.93% | — | — | — | — | 0.6270 | 🏅 0.00000 |
| **`M5 · Loop 3+6×3+3 + Shared-KV (2×)` + `NGP`** | 🥈 123.59 | 🥈 24L | 18.8L | 4.01936 | 🥉 39.18% | — | — | — | — | 0.7656 | 0.02933 |
| `M7 · Loop 3+6×3+3 + 独立 KV` + `NGP` (消融对照) | 🥈 123.59 | 🥈 24L | 19.5L | 4.02740 | 38.53% | — | — | — | — | 0.8021 | 0.07339 |
| `M8 · Loop MoR-ACT` + `D-Muon` (同 MoR 栈外控) | 🥈 123.59 | 🏅 30L | 21.4L | 4.10549 | 38.27% | — | — | — | — | 0.8132 | 0.12870 |
| **`ME2 · Loop 2+8×2+2` + `NGP`** (`500%` 长训 `3,725s`) | 123.66 | 20L | 20.2L | — | — | 🥈 **3.68531** | 🏅 **43.42%** | 🥈 **3.53029** | 🥈 **44.89%** | — | — |
| `ME3 · Loop 2+8×2+2` + `D-Muon` (`500%` 公平外控) | 123.66 | 20L | 20.4L | — | — | 🏅 3.67434 | 🥈 42.87% | 🥉 3.54066 | 🥉 44.40% | — | — |
| `FS10 / ME4 · 12L Dense 锚点` + `NGP` (非循环参照) | 🥈 123.59 | 12L | 🏅 12.0L | 🏅 3.85691 | 🏅 39.98% | 🥉 3.76681 | 🥉 41.93% | 🏅 3.48420 | 🏅 44.99% | — | — |

- **为什么 NGP 特别适合 `Loop Transformer`？**
  1. **全线压制同构 `D-Muon`（`-0.010 ~ -0.050 nats`）**：`FS2 (NGP)` vs `FS9 (D-Muon)` 在完全一致的 `3+6×3+3` 拓扑下净胜 **`-0.03345 nats`** 且压缩率更优（`0.6034` vs `0.6270`）；`500%` 长训 `ME2 (NGP)` 在终局 `val_loss`（`3.53029` vs `3.54066`）和零样本（`44.89%` vs `44.40%`，`1.00ep` 等 Token `43.42%` vs `42.87%`）全面压制 `ME3 (D-Muon)`。
  2. **更高的循环核有效秩与更低谱范数**：谱探针实测显示，NGP 长期将循环核有效秩维持在 **`0.850–0.860`**（`D-Muon` 仅 `0.827–0.846`），同时谱范数压低至 **`5.18`**（`D-Muon` 为 `6.67`），促使共享循环核自发收敛为严格 **Banach 压缩映射**（$\rho \in [0.48, 0.60] < 1.0$），测试期循环深度外推至 `K = 1..8` 保持 **`0.00000`** 零发散。
  3. **长训涌现与等 Token 反杀 Dense**：在精确 `1.00 Epoch (500M tok)` 上，`ME2 (2+8×2+2 + NGP)` 以 **`3.68531 / ZS 43.42%`** 大幅碾压同参数 `12L Dense`（`3.76681 / ZS 41.93%`）整整 **`-0.08150 nats` + `+1.49% ZS`**，单次循环深度增益 $K=1 \to K=2$ 随训练拉长暴涨 `33×`（达 `-0.4025 nats`）。
  4. **路由原生支持 Loop 架构**：`ngp/router.py` 已内置识别 `loop_gate`、`halt_gate`、`halt_head` 及低秩适配器，防止正交化破坏循环停止与门控动态。

---

### 3.5 视觉 CNN 分类基准 `CIFAR-100 (ResNet-18)` 完整对照大表（单卡 `RTX 3080 20GB`）

> 参照标尺：经典 200ep `SGDM-Nesterov`（`B=128, lr=0.1, wd=5e-4, RandomCrop+HFlip`）=`79.27% Top-1 / 94.51% Top-5 / 0.8438 Val Loss`（单卡净机墙钟 `*1,470s = 100%`）；除 200ep `AdamW` 需 `85.6 MB` 优化器状态外，表中所有 `NGP / SGDM / Muon` 方案的优化器状态显存均严格锁定 **`42.8 MB`（`0.5× AdamW`）**。

| 优化器与赛道 (`ResNet-18`, `CIFAR-100`, 单卡 `RTX 3080 20GB`) | 因果层级 / 配方 | Epochs ↓ | 单视 `Top-1` ↑ | `2×TTA Top-1` ↑ | `Top-5` ↑ | `Val Loss` ↓ | 总墙钟 (s) ↓ | 相对 200ep 墙钟 ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Meta(SGDM-Nesterov)` (200ep 冲顶)** | Tier R2 元优化+通用配方 | 200 | 🏅 **81.32%** | — | 🥈 95.16% | 0.8663 | 3,098.1 | 210.8% |
| **`C2 · NGP-v2 + Late-FastASAM(ep30, k=2)`** | Tier R2 60ep 精度王 | 60 | 🥈 **80.19%** | — | 95.14% | 🥉 0.8606 | 797.6 | 54.3% |
| **`C4 · NGP-v2 + Late-FastASAM [NoEMA]`** | Tier R2 42%墙钟反超 | 60 | 🥉 **79.92%** | — | 🥈 95.16% | 0.8628 | 621.7 | 42.3% |
| **`U4 · NGP-Ultra-50ep` (末 30% Full-ASAM)** | Tier R2 50ep 速通 | 50 | 79.68% | 🏅 **80.44%** | 🏅 **95.23%** | 0.8643 | 764.7 | 52.0% |
| `C1 · NGP-v2 + CutMix + DynBatch` (1× 无 ASAM) | Tier R2 60ep 一阶消融 | 60 | 79.36% | — | 94.83% | 0.8769 | 647.7 | 44.1% |
| `SGDM-Nesterov` (`200ep` 公开 SOTA 锚点) | Tier R0 200ep 锚点 | 200 | 79.27% | — | 94.51% | 🥈 0.8438 | 1,470.0* | 100.0% |
| **`U2 · NGP-Ultra-45ep` (`<40%` 墙钟追平 SOTA!)** | Tier R2 `<40%` 速通 | 🥈 45 | 79.17% | 🥈 79.89% | 94.70% | 0.8871 | 586.2 | **39.9%** |
| `U1 · NGP-Ultra-40ep` (末 35% Fast-ASAM) | Tier R2 40ep 极速 | 🏅 40 | 78.85% | 🥉 79.60% | 94.41% | 0.8907 | 🥉 522.1 | 🥉 35.5% |
| `C0 · SGDM-Nesterov + CutMix + DynBatch` (60ep 对照) | Tier R2 60ep 公平对照 | 60 | 78.42% | — | 94.70% | 0.8877 | 584.3 | 39.7% |
| `U0 · SGDM-Nesterov` (45ep WSD+渐进批 对照) | Tier R2 45ep 公平对照 | 🥈 45 | 77.97% | 78.66% | 94.37% | 0.9028 | 🏅 398.7 | 🏅 27.1% |
| **`NGP-ASAM-v2` (60ep 零额外增强纯优化器)** | Tier R1 纯优化器 | 60 | 77.96% | — | 94.84% | 🏅 **0.8358** | 1,311.4 | 89.2% |
| `NGP-ASAM-v2 3× 错配 LR` (`lr=0.012 + Prober`) | Tier R1 免调参压测 | 60 | 77.55% | — | 94.18% | 0.8759 | 1,318.9 | 89.7% |
| `SGDM-Nesterov` (60ep 零增强原装对照) | Tier R0 60ep 基线 | 60 | 77.07% | — | 94.06% | 0.8958 | 🥈 440.8 | 🥈 30.0% |
| `NGP-Speedrun-v2` (60ep 1× 算力零增强) | Tier R1 一阶纯优化器 | 60 | 76.97% | — | 93.97% | 1.0487 | 708.7 | 48.2% |
| `Muon-PolarExp-Batched` (60ep 零增强原装) | Tier R0 Muon 基线 | 60 | 75.71% | — | 93.11% | 1.2474 | 671.6 | 45.7% |
| `AdamW` (200ep 公开基线对照) | Tier R0 AdamW 基线 | 200 | 74.98% | — | — | 1.3715 | — | — |

- **视觉 CNN 四大核心发现**：
  1. **纯优化器（零额外增强）即击败原装 `Muon` 与 `SGDM`**：60ep 零增强下，`NGP-Speedrun-v2`（`76.97%`）因自动保护 `conv1` Stem 与 `fc` 分类头直接碾压 `Muon-PolarExp`（`75.71%`，`+1.26%` Top-1 / `-0.199` CE）；开启 `NGPSAMWrapper` 的 **`NGP-ASAM-v2`** 在仅 60ep 零增强下即拿下 **`0.8358` 全场最低 Val Loss** 与 **`94.84%` Top-5**，双超 200ep `SGDM` SOTA。
  2. **严格 `<40%` 墙钟（`2.51×` 真提速）追平 200ep SOTA**：`U2`（45ep + 末 35% 周期 `Fast-ASAM` + `NGP-Boost` 快照池）在 **`586.2s`（`39.9%` 墙钟）** 即达 **`79.17%`（2×TTA `79.89%`）**，高出同配方 45ep `SGDM` 整整 **`+1.20%`**。
  3. **42% 墙钟稳定反超、60ep 突破 80% 大关**：`C4`（`42.3%` 墙钟，`2.36×` 提速）达 **`79.92%`**；`C2`（60ep）达 **`80.19%`**（优于全 60ep ASAM 且快 `25%`），较同配方 60ep `SGDM`（`78.42%`）高出 **`+1.77%`**。
  4. **元优化器跨底座冲顶 `81.32%` + `3×` 错配 LR 免调参**：将 `NGP` 元栈包装在普通 `SGDM-Nesterov` 之上，200ep 冲顶 **`81.32% Top-1`**（超 SOTA **`+2.05%`**）；而在 `lr=0.012` 拍错 `3×` 时，`NGPProber` 自动把 `α` 刹稳至 `0.240`，精度仅差精调版 `0.41%`。

---

### 3.6 长程流式 `WikiGPT-50M`（半显存 `GRPO-LAWA`）、`GRPO-Extrap` 窗口缩放律与 `5×` 错配 LR 鲁棒性

#### （A）`WikiGPT-50M` 9,000 步可信终局收敛（73.73M 非重复 token，末尾 15% 漂移 `< 0.1 PPL`）

| 优化器 / 模式 (`WikiGPT-50M`, `WikiText-103` 73.7M 非重复 token) | 步数 | Val PPL ↓ | Official Test PPL ↓ | 末 900 步漂移 ↓ | 总墙钟 (s) ↓ | 单步耗时 (ms) ↓ | 峰值显存 (MB) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Boost v2.1 HalfVRAM (9k)`** (`0 MB` GPU 池 + 主机 `GRPO-LAWA`) | 9,000 | 🏅 **38.80** | 🏅 **31.41** | 🥈 0.04 | 1,725.8 | 191.8 | 🥈 **3,731** (`58.9%`) |
| `Muon-PolarExp-Batched-9k` (`2e-3` 长程精调) | 9,000 | 🥈 38.88 | 🥈 31.56 | 🥈 0.04 | 🥉 1,625.4 | 🥈 180.6 | 6,240 (`98.5%`) |
| **`NGP-Standard v2.1 (9k)`** (纯优化器 + 冻结 `Cosine`) | 9,000 | 🥉 39.43 | 🥉 32.41 | 🏅 **0.02** | 2,261.4 | 251.3 | 6,344 (`100.2%`) |
| `AdamW-9k` (精调 `1.5e-3`, Fused) | 9,000 | 45.33 | 36.18 | 0.06 | 🥈 1,418.2 | 🏅 157.6 | 6,333 (`100.0%`) |
| `NGP-Boost v2.1 HalfVRAM (4.5k)` (半程等墙钟胜 `AdamW/Muon`) | 4,500 | 47.14 | 37.58 | 1.83 | 🏅 849.8 | 188.8 | 🏅 **3,728** (`58.8%`) |
| `Muon-PolarExp-Batched-9k` (`6e-3` 短程 LR 过冲反例) | 9,000 | 60.44 | 46.00 | 0.37 | 1,633.7 | 🥉 181.5 | 🥉 6,239 (`98.5%`) |

> **流式 & 防过拟合补充**：在 `3,120` 步短程流式（`58M` token）上，`NGP-Boost v2 HalfVRAM` 达 **`39.92` Test PPL**（碾压 `AdamW 60.20` **`-20.28` PPL**、碾压 `Muon 53.63` **`-13.71` PPL**）；在固定 `8M` 防过拟合对照上，较 `NGP-Standard` 再降 **`-4.42` Test PPL**，全程仅占 **`58.8%`** 峰值显存。

#### （B）零 GPU 显存 `NGPBoostV2Pool` 窗口大小 `G` 缩放律（`Llama-124M`，`0.0 MB` 额外 GPU 显存）

| 主机内存池窗口 `G` (`0.0 MB` 额外 GPU 显存) | `Uniform-LAWA(G)` `val_loss` ↓ | 纯凸 `GRPO-LAWA(G)` `val_loss` | 非贪心对比外推 `GRPO-Extrap(G)` `val_loss` ↓ | 相对 `Raw` 净收益 (nats) ↓ | 胜出模式 (`scout.bin` 盲选) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`G = 8` (甜点窗口)** | 🥈 4.53668 *(退化)* | 4.51493 | 🏅 **4.51375** | 🏅 **-0.00118** | `grpo_extrap(0.18)` |
| `G = 12` | 🥉 4.53678 *(退化)* | 4.51493 | 🥈 4.51380 | 🥈 -0.00113 | `grpo_extrap(0.18)` |
| `G = 16` | 4.53681 *(退化)* | 4.51493 | 🥉 4.51384 | 🥉 -0.00109 | `grpo_extrap(0.18)` |
| `G = 4` | 4.53701 *(退化)* | 4.51493 | 4.51386 | -0.00107 | `grpo_extrap(0.18)` |
| `G = 24` | 4.53682 *(退化)* | 4.51493 | 4.51478 | -0.00015 | `grpo_extrap(0.30)` |
| `G = 1` (`Raw` 原始终态) | 🏅 4.51493 | 4.51493 | 4.51493 | 0.00000 | `raw` |

> 陡峭退火期内，经典 `Uniform-LAWA` 在所有窗口下均稳定退化 `+0.0218 ~ +0.0221 nats`，而 `GRPO-Extrap` 在 **`G = 8`** 甜点窗口及全部 `G >= 4` 上实现 **100% 稳定正收益**；搭配后段周期平坦盆地学习率调制（`1.18 / 1.00 / 0.82`）还可再降 **`-0.0224 nats`**。

#### （C）`Mini-BERT 17.7M`（AG News）`5×` 超大错配 LR 鲁棒性压测

| 优化器 (`Mini-BERT 17.7M`, `AG News`) | 正常 `1×` LR Acc ↑ | 正常 `1×` Val Loss ↓ | `5×` 错配 LR (`1e-2`) Acc ↑ | `5×` LR Val Loss ↓ | 达 `88%` 步数 (`5×`) ↓ | 终态 `α` (`5×`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Standard`** (三层完整 + v2.1 Prober) | 🥈 91.60% | 🥉 0.2571 | 🏅 **91.70%** | 🥈 0.2581 | 🏅 **150** (`12.3s`) | `0.179` |
| **`NGP-SOAP`** (Kronecker 二阶 + Prober) | 🥉 91.31% | 🏅 **0.2516** | 🥈 **91.46%** | 🏅 **0.2526** | 🥈 225 (`16.6s`) | `0.387` |
| `Muon-PolarExp` (`Cosine`) | 🏅 **91.94%** | 🥈 0.2564 | — | — | — | — |
| `NGP-Wrap + AdamW` (仅探针包装) | 79.35% | 0.5426 | 🥉 26.46% *(崩溃)* | 🥉 1.3855 | 永不收敛 | `0.188` |
| `AdamW` (`Cosine`) | 72.36% | 0.6727 | 🥉 26.46% *(崩溃)* | 1.3857 | 永不收敛 | — |

---

## 四、仓库代码结构（仅开源泛化能力最强的通用优化器与 GRPO 引擎）

```text
OpenNGP/
├── LICENSE                                  # MIT + NO CLAUDE License (MITNC-1.0)
├── pyproject.toml                           # 轻量依赖（仅 torch>=2.4, numpy）
├── README.md                                # 全中文总览、原理剖析与机械校验实验大表
├── docs/
│   └── NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md    # 数学推导、与 D-Muon/Uniform-LAWA 逐项对比及调参手册
├── ngp/                                     # 核心优化器包（11 个架构无关通用模块）
│   ├── __init__.py                          # 统一导出接口
│   ├── router.py                            # Layer 1: 四路自动几何路由 + QKV/GLU 自动分块 + Stem/Head/Loop 门控保护
│   ├── polar.py                             # Layer 1: 零同步 5 步 Polar Express + 3D bmm 批量正交化 + Moonlight 缩放
│   ├── soap.py                              # Layer 1: 维度封顶 (max_precond_dim=1024) Kronecker 特征基 SOAP
│   ├── engine.py                            # Layer 1: NGPOptimizer（NorMuon / Cautious-AdEMAMix / C-AdamW / CWD / 5 预设）
│   ├── prober.py                            # Layer 2: 事件触发非贪心 EoS (ρ=1.40) 2 点曲率探针（兼容任意 PyTorch 优化器）
│   ├── scheduler.py                         # Layer 2: 零视界 (0 T_max) 无量纲 SDR 元变速箱 + GPU 影子 EMA 盆地瞬移
│   ├── sam.py                               # Layer 2: 尺度不变 Kwon ASAM / 周期 Fast-ASAM（含 BN 冻结与 RNG 锁定）
│   ├── governor.py                          # Layer 2: 零额外显存语义族自适应调控器（冲击软刹 / 可逆巡航重燃 / 相位动量）
│   ├── balancer.py                          # Layer 2: 多目标稳态自动平衡器与梯度冲突投影（兼容 GAN / 多任务）
│   ├── boost.py                             # Layer 3 (GRPO): 零 GPU 显存 Host-RAM GRPO-LAWA / GRPO-Extrap 对比外推池 & DiLoCo-GRPO
│   └── zoo.py                               # Layer 3 (GRPO): 切空间 MicrobatchDeltaWZoo（0 额外优化器显存）& 弹性多轨迹 NGPWZoo
├── examples/
│   ├── quickstart_ngp.py                    # LLM + 零视界元变速箱 / 错配 LR 探针 / 视觉 Fast-ASAM 最小可运行示例
│   └── quickstart_grpo_pool_and_zoo.py      # 零显存 GRPO-Extrap / 切空间 Delta W-Zoo / 弹性 NGPWZoo 最小可运行示例
└── tests/
    ├── test_ngp_core.py                     # 41 项数学性质、数值等价性与系统级单测
    └── test_ngp_grpo_and_meta.py            # 13 项 Law L1-L6、Loop 路由、MetaGearbox、Governor 与 GRPO 引擎单测
```

---

## 五、快速安装、运行示例与单元测试

### 5.1 安装与运行 54 项全量单测

```bash
git clone https://github.com/weiyangzen/OpenNGP.git
cd OpenNGP
pip install -e ".[dev]"

# 运行全部 54 项数学与系统单元测试（约 3 秒完成）
pytest -v tests/

# 运行核心优化器与 GRPO 权重空间引擎最小示例
python examples/quickstart_ngp.py
python examples/quickstart_grpo_pool_and_zoo.py
```

### 5.2 四种最常用实战接入模板

#### （1）现代 LLM / Loop Transformer 主力训练（碾压 `D-Muon` 推荐配置）

```python
from ngp import (
    MetaGearboxConfig, NGPBoostV2Pool, NGPConfig,
    NGPMetaGearboxScheduler, NGPOptimizer, classify_parameters,
)

# 1. 自动四路路由：自动拆分融合 QKV/SwiGLU，自动隔离词表、输出头与 Loop 门控/停止头
groups = classify_parameters(model, weight_decay=0.1)
opt = NGPOptimizer(groups, config=NGPConfig.preset("llm_pretrain", lr=2.5e-3, weight_decay=0.1))

# 2. 可选：零视界元变速箱（无需预知总步数 T_max，随时停训都能自动退火到盆地）
sched = NGPMetaGearboxScheduler(opt, model, config=MetaGearboxConfig(sdr_anneal_thresh=0.125, teleport_tau=0.70))

# 3. 可选：0 MB 额外 GPU 显存主机内存 GRPO-Extrap 对比外推池（末段免费再降 Loss）
pool = NGPBoostV2Pool(model, opt, total_steps=total_steps, pool_start_frac=0.55, pool_window=8)
```

#### （2）零配置免调参模式（不确定 LR 或刚换新架构时）

```python
from ngp import NGPConfig, NGPOptimizer, NGPProber, NGPProberConfig

# 直接传入 model 即可自动路由；搭配 NGPProber 在 3x–5x 错配超大 LR 下自动刹回甜点区
opt = NGPOptimizer(model, config=NGPConfig.preset("standard", lr=4e-3, weight_decay=0.1))
prober = NGPProber(opt, model, loss_fn=loss_fn, config=NGPProberConfig(probe_interval=80))
```

#### （3）切空间 GRPO `MicrobatchDeltaWZoo`（短墙钟极限压榨 + 0 额外优化器显存）

```python
from ngp import MicrobatchDeltaWZoo, MicrobatchDeltaWZooConfig, NGPConfig, NGPOptimizer

opt = NGPOptimizer(model, config=NGPConfig.preset("llm_pretrain", lr=3e-3))
dzoo = MicrobatchDeltaWZoo(opt, model, config=MicrobatchDeltaWZooConfig(zoo_interval=20, grpo_beta=1.6, grpo_eta=0.35))

# 训练循环内：optimizer.step() 后紧跟 dzoo.step(crn_scout_loss_fn=scout_fn)
# 训练结束前：best_mode, best_scout_loss = dzoo.finalize_to_best(scout_fn)
```

#### （4）视觉 CNN 速通与冲顶（`CIFAR-100 ResNet` 实证配方）

```python
from ngp import NGPBoostV2Pool, NGPConfig, NGPOptimizer, NGPSAMWrapper, SAMConfig, classify_parameters

groups = classify_parameters(cnn, weight_decay=0.15)  # 自动保护 conv1 Stem 与分类头
opt = NGPOptimizer(groups, config=NGPConfig.preset("vision_speedrun", lr=4e-3, weight_decay=0.15))
# 前段纯一阶高速推进，后段开启周期 Fast-ASAM (every_k=2) 冲破锐度天花板
sam = NGPSAMWrapper(cnn, opt, config=SAMConfig(rho=1.0, adaptive=True, eta=0.01, every_k=2, start_step=half_steps))
# 结束融合后对 BatchNorm 自动重校准：NGPBoostV2Pool.recalibrate_bn(cnn, bn_pass_fn)
```

---

## 六、许可证（License）

本项目以 **[MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE)** 发布。除 [`LICENSE`](LICENSE) 第 2 条明确列举的排除方及禁止用途外，任何人均可免费使用、复制、修改、合并、发布、分发本软件及其衍生作品（须保留原始版权声明与第 2 条流转约束）。
