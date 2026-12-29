# OpenNGP：比 `D-Muon` 更快、跨架构全泛化的开源通用优化器与 GRPO 权重空间加速引擎

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-brightgreen.svg)](pyproject.toml)
[![PyTorch 2.4+](https://img.shields.io/badge/PyTorch-2.4%2B-ee4c2c.svg)](pyproject.toml)

> **一句话核心论点**：在不改模型架构、不增加显存负担的前提下，将 `AdamW`、`D-Muon / ModdedMuon` 或 `SGDM` 直接替换为 **OpenNGP**，可在 LLM、分形循环 `Loop Transformer` 与视觉 CNN 上实现 **`1.24× – 2.84×` 真实达标墙钟加速**（达到同等验证精度所需物理时间），并同步把终局精度推得更深。

- **纯换优化器就更快、还更省数据（`Tier R1`，0 改架构、0 改调度）**：`Llama-124M` 上锁死官方 `Cosine`，达到满档 `D-Muon` 同等精度快 **`1.24×`（少用 `18%` 数据）**、达到满档 `AdamW` 快 **`2.84×`（少用 `63%` 数据）**；`Modded-NanoGPT` 上锁死官方 `linear_wsd`，比官方 `ModdedMuon` **单卡墙钟反快 `20.5s` 且终局再降 `-0.0171 nats`**。
- **叠加元调度 / 零显存 GRPO 池再加速（`Tier R2`，同构冻结、更省数据或半显存）**：`Llama-124M` 用 **`69.5%` 墙钟（`1.44×` 加速、`0.67×` 数据、`0.54×` 显存）** 反超满档 `D-Muon`；官方 `Modded-NanoGPT Track-3` 击穿 `3.28` **少用 `400` 步（`1.14×` 步数提速、单卡省 `5.09 min`）**；`WikiGPT-50M` 仅用 **`58.9%` 显存**比 `AdamW` 快 **`1.40×`（少用 `41%` 数据）** 且终局反超长程精调 `Muon`。
- **跨架构通吃（`Loop Transformer` & 视觉 CNN）**：`CIFAR-100 (ResNet-18)` 仅用 **`39.9%` 墙钟（`2.51×` 真加速、`45ep`）** 追平 200ep `SGDM` SOTA、**`42.3%` 墙钟（`2.36×`）** 反超至 `79.92%`；`Loop Transformer (124M)` 全线压制同构 `D-Muon` 且 `K=1..8` 外推 **`0.00000`** 零发散。
- **端到端短墙钟极限（诚实透明的数据账）**：`Modded-NanoGPT` 叠加全栈训练策略后，**`39.37%` 墙钟（`2.54×` 真实达标墙钟加速）** 三随机种子 `3/3` 击败 `100%` 官方 `ModdedMuon`（明确标出实吃 `1.71×` / 扫描 `3.06×` 数据——严格按物理达标时间算 **`2.54×`**，绝不乘以数据倍率虚标成 `7.5×`）。

> **开源边界与许可协议**：本仓库**只开源架构无关、泛化能力最强的 11 个通用优化器与 GRPO 权重空间核心模块**，不开源特定业务模型与权重；采用 **[MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE)** 开源（使用或分发前请阅读 [`LICENSE`](LICENSE) 第 2 条排除条款）。

---

## 一、先看核心结果：OpenNGP 到底加速了多少倍？

衡量优化器加速唯一诚实的指标是**真实达标墙钟加速比（Time-to-Target Wall-Clock Speedup）**：

$$\text{真实达标加速比} = \frac{T_{\text{baseline}}(\text{target})}{T_{\text{NGP}}(\text{target})}$$

为杜绝“靠多吃数据/改架构伪装优化器加速”的行业通病，下表严格按 **因果归因层级（`Tier R1 纯换优化器` → `Tier R2 +元调度/GRPO` → `端到端全栈`）** 拆开记账，并并列列出 **达标数据倍率**（`< 1.00×` 表示**既更快、又更省数据**；`> 1.00×` 表示叠加了数据侧吞吐手段，**只算墙钟倍率 `2.54×`，绝不相乘夸大**）：

| OpenNGP 核心配置 vs 基线目标 | 因果归因层级 | 基线达标墙钟 | NGP 达标墙钟 | 真实达标加速 ↑ | 达标墙钟占比 ↓ | 达标数据倍率 ↓ | 峰值显存倍率 ↓ | 终局额外收益（相对同基线） |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **`NGP-A2`** vs `100% AdamW` (`Llama-124M`) | Tier R1 纯优化器 | 718.3s (`4.698`) | 252.6s (`iter 279`) | 🏅 **2.84×** | 🏅 **35.2%** | 🥉 **0.37×** (`-63%`数据) | 1.00× | 终局 **`4.0761`** (`-50.8 PPL`, `+6.47 pp` ZS) |
| **`NGP-Apex40 (3-Seed)`** vs `100% ModdedMuon` (`GPT-124M`) | 端到端全栈 *(含宽升/数据筛)* | 731.6s (`3.955`) | 288.0s (`3/3胜`) | 🥈 **2.54×** | 🥈 39.4% | 1.71× *(扫3.06×)* | 1.31× *(宽升峰值)* | **`3.9505±0.003`**, ZS **`40.11%`** (`+1.00 pp`) |
| **`U2 · NGP-Ultra-45ep`** vs `200ep SGDM SOTA` (`CIFAR-100`) | Tier R2 +Fast-ASAM+Boost | 1,470.0s (`79.27%`) | 586.2s (`45ep`) | 🥉 **2.51×** | 🥉 39.9% | 🏅 **0.23×** (`45ep`) | 0.99× *(状态0.5×AdamW)* | 单视 `79.17%` / 2×TTA **`79.89%`**；`C4` 42%达 **`79.92%`** |
| **`C4 · NGP-v2 (60ep)`** vs `200ep SGDM SOTA` (`CIFAR-100`) | Tier R2 +Late-FastASAM | 1,470.0s (`79.27%`) | 621.7s (`60ep`) | **2.36×** | 42.3% | 🥈 0.30× (`60ep`) | 🥉 0.98× *(状态0.5×AdamW)* | **`79.92%`** Top-1 (`+0.65%`) / **`95.16%`** Top-5 |
| **`NGP + WSD (69.5%)`** vs `100% D-Muon` (`Llama-124M`) | Tier R2 +WSD | 737.3s (`4.122`) | 512.7s (`65.5M`) | **1.44×** | 69.5% | 0.67× (`-33%`数据) | 🏅 **0.54×** (`17.1GB`) | **`4.1114 / PPL 61.03`**, 全面反超满档 `D-Muon` |
| **`NGP-Boost v2.1 HalfVRAM`** vs `AdamW-9k` (`WikiGPT-50M`) | Tier R2 半显存+GRPO池 | 1,418.2s (`36.18 PPL`) | 1,011.5s (`5.3k步`) | **1.40×** | 71.3% | 0.59× (`-41%`数据) | 🥈 **0.59×** (`3.73GB`) | 终局 **`31.41 PPL`** (`-4.77` vs AdamW, 胜 Muon) |
| **`NGP-A2`** vs `100% D-Muon` (`Llama-124M`, 冻结 `Cosine`) | Tier R1 纯优化器 | 737.3s (`4.122`) | 596.5s (`iter 618`) | **1.24×** | 80.9% | 0.82× (`-18%`数据) | 1.01× | 终局 **`4.0761`** (`-0.0462 nats`), `A3` ZS **`39.05%`** |
| **`B5 · NGP-Apex`** vs `A0 ModdedMuon (#36)` (`Track-3 PRO6000`) | Tier R2 +PowerCool+GRPO | 5,673.5s (`3,225步`) | 5,368.2s (`2,825步`) | 1.06× *(步数1.14×)* | 94.6% | 0.88× (`-400`步) | 1.06× | 单卡净省 **`305.3s`**；纯优化器终局 **`3.26799`** |

> **关于 `<40%` 墙钟对照的常见误区澄清**：
> 1. 同是 `<40%` 墙钟（`~287s`）停训时，`D-Muon` 停在 `4.3619`（尚未收敛到 `100%` 终局 `4.1223`，差了 `+0.240 nats`）；而 OpenNGP 的 `1.24× / 1.44× / 2.51× / 2.84×` 全部是**追平甚至反超基线 `100%` 满训终局精度**的真实达标加速。
> 2. `NGP-Apex40` 在 `39.37%` 墙钟内实吃 `1.71×` / 扫描 `3.06×` 数据并 `3/3` 反杀 `100%` 官方 `ModdedMuon`，这证明了**真实墙钟提速 `2.54×`**（而非 `2.54 × 3 ≈ 7.6×`，多扫数据是成本项而不是速度乘子）。纯优化器不靠多吃数据的真实样本效率增益看 `Tier R1`（`0.82×` / `0.37×`）与 `Tier R2`（`0.67×` / `0.59×` / `0.23×`）。

---

## 二、四大核心论点与精简实证

下面每一节围绕一个核心论点展开：**1 句判断 + 极简机理 + 1 张直击要害的机械校验 `🏅 🥈 🥉` 对照表**（所有次级消融与全量长表已完整归档至 [`docs/FULL_BENCHMARK_APPENDIX.md`](docs/FULL_BENCHMARK_APPENDIX.md)，数学推导与调参手册见 [`docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md`](docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md)）。

---

### 论点 1：同架构、同数据、甚至锁死官方调度，纯换 OpenNGP 即可全面碾压 `D-Muon` / `ModdedMuon` / `AdamW`

`D-Muon` 与 `ModdedMuon` 把矩阵正交化带入 LLM 预训练，但存在三个硬伤：**把融合 `QKV`/`SwiGLU` 当整块大矩阵正交化**（混叠子空间并使 Moonlight 步长错放大 $\sqrt{3}\approx 1.732\times$）、**12 步 Newton-Schulz 算子重且截短即谱爆炸**、**单轨短视动量在峡谷纵横方向互相牵制**。OpenNGP 在 Layer 1 一次根治：

1. **融合投影自动分块独立正交化（[`ngp/router.py`](ngp/router.py) + [`ngp/engine.py`](ngp/engine.py)）**：自动把 `c_attn (3d, d)` / `gate_up_proj (2d_ff, d)` 拆成独立子块在单次 3D `torch.bmm` 内并行正交化——`Llama-124M` 上**零墙钟开销**净降 `-0.0137 nats`。
2. **零同步 5 步 `Polar Express` + 收缩保护（[`ngp/polar.py`](ngp/polar.py)）**：Zolotarev/Remez 最优多项式 + 同形分桶 3D `bmm`（减少 `3×–13×` Kernel 启动），`<5` 步自动切换严格收缩多项式杜绝奇异值爆炸——单步比官方 12 步 `NS` **反快 `20.6 ms/step`**。
3. **`Cautious-AdEMAMix` 符号同向双轨记忆（[`ngp/engine.py`](ngp/engine.py)）**：短轨抓局部陡降 + 长轨 ($\beta_3=0.995$) 记峡谷主轴，配合符号同向门控仅放行同向分量，同时解耦矩阵与词表学习率。

#### 核心论据 1A：`Llama-124M` 正面击穿 `D-Muon` / `MARS` / `AdamW`（`FineWeb-100BT`, 单卡 `RTX 4090`）

| 实验方案 (`Llama-124M`, `FineWeb-100BT`, `RTX 4090`) | 因果层级 | 总墙钟 (s) ↓ | 达标 `D-Muon` 加速 ↑ | 实吃数据 (M) | `val_loss` ↓ | `Val PPL` ↓ | `5-Task ZS` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP + WSD-Sqrt + GRPO-Extrap`** (`100%` 满档冲顶) | Tier R2 全栈 | 741.7 | — | 101.2 | 🏅 **4.0682** | 🏅 **58.45** | 🥉 38.00% |
| **`NGP-A2`** (`QKV分块 + Cautious-AdEMA`, 冻结官方 `Cosine`) | Tier R1 纯优化器 | 744.9 | 🥈 **1.24×** (`596.5s`) | 98.3 | 🥈 **4.0761** | 🥈 **58.91** | 🥈 **38.69%** |
| **`NGP-A3`** (`QKV分块 + Ungated-AdEMA`, 冻结官方 `Cosine`) | Tier R1 纯优化器 | 741.9 | 🥉 1.21× (`610.3s`) | 98.3 | 🥉 **4.0814** | 🥉 **59.23** | 🏅 **39.05%** |
| **`NGP 69.5% 墙钟`** (`WSD 65.5K`, **提前30.5%反超 `D-Muon`**) | Tier R2 +WSD | 🥉 512.7 | 🏅 **1.44×** (`512.7s`) | 65.5 | **4.1114** | **61.03** | 37.98% |
| **`D-Muon`** (满档外部最强基线, `lr=2e-3`, 官方 `Cosine`) | Tier R0 强基线 | 737.3 | 1.00× (`737.3s`) | 98.3 | 4.1223 | 61.70 | 37.97% |
| **`S8 · NGP + MetaGearbox 2D`** (`<40%` **零 `T_max` 盲跑**) | Tier R2 零视界 | 🥈 286.6 | — | 37.2 | 4.3275 | 75.75 | 36.88% |
| `D-Muon + 离线 WSD-Sqrt` (`<40%` 预知 `T_max` 同墙钟对照) | Tier R2 对照 | 🏅 286.2 | — | 40.4 | 4.3619 | 78.41 | 36.29% |
| `MARS` (满档外部基线, 官方 `Cosine`) | Tier R0 基线 | 725.0 | — | 98.3 | 4.5331 | 93.04 | 33.56% |
| `AdamW` (满档调优 `2e-3`, 官方 `Cosine`) | Tier R0 基线 | 718.3 | — | 98.3 | 4.6980 | 109.73 | 32.22% |

> **一针见血的证据**：完全锁死官方 `Cosine` 与 `98.3M` 数据，仅替换优化器 **`NGP-A2` 即提前 `1.24×`（省 `18%` 数据）击穿 `D-Muon`、`2.84×`（省 `63%` 数据）击穿 `AdamW`**，终局再深 `-0.0462 nats`（`-2.79 PPL`），`NGP-A3` 把 5 项零样本推至 **`39.05%` (`+1.08 pp`)**；搭配 `WSD` 仅需 **`69.5%` 墙钟（`1.44×` 加速、`65.5M` 数据、`17.1 GB` 显存）** 即全面反超满档 `D-Muon`。

#### 核心论据 1B：官方 `Modded-NanoGPT Track-3`（100% 冻结 `GPT-124M` + `FineWeb-10B`, 单卡 `RTX PRO 6000`）

| 实验方案 (`Modded-NanoGPT Track-3`, `FineWeb-10B`, `PRO 6000`) | 因果层级 | 达 `≤3.28` 步数 ↓ | 步数提速 ↑ | 达 `≤3.28` 墙钟 ↓ | 墙钟提速 ↑ | 终局 `val_loss` ↓ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`B5 · NGP-Apex`** (`Opt + PowerCool + 0-VRAM GRPO-Extrap`) | Tier R2 全栈 | 🏅 **2,825** (`-400`) | 🏅 **1.14×** | 🏅 **5,368.2s** | 🏅 **1.06×** | 🥈 3.27799 |
| **`NGP-Optimizer-Only`** (锁死官方 `linear_wsd` + `μ=0.95`) | Tier R1 纯优化器 | 🥈 **3,125** (`-100`) | 🥈 1.03× | 🥉 5,894.6s | 🥉 0.96× | 🏅 **3.26799** |
| **`A0 · Baseline-ModdedMuon`** (官方 #36 `NS-12` 锚点) | Tier R0 强基线 | 🥉 3,225 | 🥉 1.00× | 🥈 5,673.5s | 🥈 1.00× | 🥉 3.27818 |
| `Baseline-AdamW` (Track-3 #2 纯 AdamW) | Tier R0 基线 | — | — | — | — | 3.52585 |

#### 核心论据 1C：单卡 `RTX 4090` `Modded-NanoGPT`（纯优化器双杀、切空间 GRPO 与 `<=40%` 3-Seed 全胜）

| 实验方案 (`Modded-NanoGPT GPT-124M`, `FineWeb-100BT`, `RTX 4090`) | 因果层级 | 总墙钟 (s) ↓ | 相对 `F1` 墙钟 ↓ | 实吃数据 (M) | `val_loss` ↓ | `Val PPL` ↓ | `5-Task ZS` ↑ |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`F5 · NGP EqualWall Meta`** (`PolarNorMuon + Cliff + Shadow`) | Tier R2 满档 | 731.7 | 100.00% | 100.8 | 🏅 **3.9258** | 🏅 **50.70** | 🥉 39.28% |
| **`F2b · NGP-PolarNorMuon Opt-Only`** (锁死官方 `linear_wsd`) | Tier R1 纯优化器 | 711.1 | 97.20% | 98.3 | 🥈 **3.9377** | 🥈 **51.30** | 🥈 **39.45%** |
| **`NGP-Apex40 (3-Seed)`** (`<=40%` 端到端全栈, **2.54×** `3/3`胜) | 端到端全栈 *(扫301M)* | 🥈 288.0±0.7 | 🥈 39.37% | 167.9 | 🥉 **3.9505±0.003** | 🥉 **51.96** | 🏅 **40.11±0.11%** |
| **`F1 · Raw ModdedMuon Full`** (官方 #36 `100%` 锚点) | Tier R0 强基线 | 731.6 | 100.00% | 98.3 | 3.9548 | 52.19 | 39.11% |
| `B0 · Raw D-Muon Cosine Full` (外部 `D-Muon` `100%` 满档) | Tier R0 基线 | 732.0 | 100.10% | 102.4 | 3.9919 | 54.16 | 38.37% |
| **`C31 · NGP + MicrobatchDeltaWZoo`** (`<40%` 切空间 GRPO) | Tier R2 GRPO切空间 | 🥉 289.6 | 🥉 39.59% | 36.6 | 4.2676 | 71.35 | 36.32% |
| `S1b · ModdedMuon + 离线 WSD40` (`<40%` 预知 `T_max` 对照) | Tier R2 对照 | 🏅 286.9 | 🏅 39.22% | 36.2 | 4.3401 | 76.72 | 35.45% |
| `F0 · Raw AdamW Full` (`100%` 满档调优 `1.5e-3`) | Tier R0 基线 | 686.8 | 93.88% | 98.3 | 5.1951 | 180.38 | 29.98% |

> **一针见血的证据**：Track-3 冻结协议下，纯优化器比官方 `ModdedMuon (#36)` 少 `100` 步达标且终局再深 **`-0.01019 nats`**，叠加 `PowerCool + 0-VRAM GRPO-Extrap`（`B5`）**少 `400` 步（`1.14×` 步数提速）、单卡省 `305.3s`**；4090 上纯优化器 **`F2b` 同时比官方 `F1` 更快（`711.1s` vs `731.6s`）、更低 Loss（`3.9377` vs `3.9548`）、更高 ZS（`39.45%` vs `39.11%`）**；端到端 `NGP-Apex40` 在 **`39.37%` 墙钟（`2.54×` 真提速）** 达成 3-Seed `3/3` 全胜。

---

### 论点 2：强跨架构泛化 — 在 `Loop Transformer` 循环核与 `CIFAR-100` 视觉 CNN 上同样大幅领先

许多矩阵优化器只为标准 Dense Transformer 调优，一遇到**权重共享循环网络**或**带 Stem/Head/BatchNorm 的 CNN** 立刻露馅：`D-Muon` 粗暴把 `ndim >= 2` 全部正交化，既会误伤 CNN 的 `conv1` Stem / 分类头与 Loop 的 `loop_gate / halt_head`，又会让共享循环核的谱范数膨胀（`6.67` vs NGP `5.18`）、有效秩塌缩。

OpenNGP 通过 **`ngp/router.py` 四路自动几何隔离** + **更低谱范数/更高有效秩的极分解控制** + **后段周期 `Fast-ASAM`（[`ngp/sam.py`](ngp/sam.py)）** 彻底打通跨架构泛化：

#### 核心论据 2A：分形循环架构 `Loop Transformer (124M)` — 压制同构 `D-Muon` 且 `K=1..8` 零发散（`RTX PRO 6000`）

| 循环拓扑与优化器 (`Loop Transformer 124M`, `RTX PRO 6000`) | 参数 (M) | 等效深度 | `100%` `val` ↓ | `100%` `ZS` ↑ | `1.00ep` `val` ↓ | `1.00ep` `ZS` ↑ | `500%` `val` ↓ | `500%` `ZS` ↑ | 压缩率 `ρ` ↓ | `K=1..8` 漂移 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`FS3 · Loop 2+8×2+2` + `NGP`** (`100%` 纯共享核) | 123.66 | 20L | 🥈 **3.98355** | 🥉 39.02% | — | — | — | — | 🥈 0.5442 | 0.00005 |
| **`FS1 · Loop 2+4×5+2` + `NGP`** (仅 8 物理层) | **95.35** | 24L | 🥉 3.99353 | 38.70% | — | — | — | — | 🥉 0.5758 | 🏅 **0.00000** |
| **`FS2 · Loop 3+6×3+3` + `NGP`** (`100%` 同拓扑正面对决) | 123.66 | 24L | 4.01014 | 🥈 **39.19%** | — | — | — | — | 0.6034 | 🏅 **0.00000** |
| `FS9 · Loop 3+6×3+3` + `D-Muon` (同 `FS2` 公平外控) | 123.66 | 24L | 4.04359 | 38.93% | — | — | — | — | 0.6270 | 🏅 **0.00000** |
| **`ME2 · Loop 2+8×2+2` + `NGP`** (`500%` 长训 `3,725s`) | 123.66 | 20L | — | — | 🥈 **3.68531** | 🏅 **43.42%** | 🥈 **3.53029** | 🥈 **44.83%** | 🏅 **0.4695** | — |
| `ME3 · Loop 2+8×2+2` + `D-Muon` (`500%` 公平外控) | 123.66 | 20L | — | — | 🏅 3.67434 | 🥈 42.87% | 🥉 3.54066 | 🥉 44.34% | — | — |
| `FS10 / ME4 · 12L Dense` + `NGP` (非循环参照锚点) | 123.59 | 12L | 🏅 **3.85691** | 🏅 **39.98%** | 🥉 3.76681 | 🥉 41.93% | 🏅 **3.48420** | 🏅 **44.93%** | — | — |

> **一针见血的证据**：完全相同的 `3+6×3+3` 循环拓扑下，`FS2 (NGP)` 净胜 `FS9 (D-Muon)` **`-0.03345 nats`** 且压缩率更优（`0.6034` vs `0.6270`）；`500%` 长训 `ME2 (NGP)` 在终局 `val_loss`（`3.53029` vs `3.54066`）和零样本（`44.83%` vs `44.34%`，`1.00ep` `43.42%` vs `42.87%`）全面压制 `D-Muon`，且在等 Token `1.00ep` 反杀 `12L Dense` **`-0.08150 nats` + `+1.49 pp` ZS**。谱探针证实 NGP 维持更高有效秩（`0.850–0.860` vs `0.827–0.846`）与更低谱范数（`5.18` vs `6.67`），驱动共享核自发成为严格 **Banach 压缩映射**（$\rho \in [0.47, 0.60] < 1$）。

#### 核心论据 2B：视觉 CNN `CIFAR-100 (ResNet-18)` — `<40%` 墙钟 `2.51×` 追平、42% 反超、200ep 冲顶 `81.32%`（`RTX 3080`）

| 优化器方案 (`CIFAR-100`, `ResNet-18`, `RTX 3080`, 状态同为 `42.8 MB`) | Epochs | 单视 `Top-1` ↑ | `Top-5` ↑ | `Val Loss` ↓ | 总墙钟 (s) ↓ | 达标 SOTA 加速 ↑ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Meta(SGDM)`** (`200ep` 跨底座冲顶) | 200 | 🏅 **81.32%** | 🏅 **95.16%** | 0.8663 | 3,098.1 | — |
| **`C2 · NGP-v2 + Late-FastASAM`** (`60ep` 精度王) | 60 | 🥈 **80.19%** | 🥉 95.14% | 🥉 0.8606 | 797.6 | 🥉 1.84× |
| **`C4 · NGP-v2 + Late-FastASAM`** (`42.3%` 墙钟稳定反超) | 60 | 🥉 **79.92%** | 🏅 **95.16%** | 0.8628 | 🥉 621.7 | 🥈 **2.36×** |
| **`U2 · NGP-Ultra-45ep`** (`39.9%` 墙钟追平 SOTA, 2×TTA **`79.89%`**) | 45 | 79.17% | 94.70% | 0.8871 | 🥈 586.2 | 🏅 **2.51×** |
| `SGDM-Nesterov` (`200ep` 经典公开 SOTA 锚点) | 200 | 79.27% | 94.51% | 🥈 0.8438 | 1,470.0* | 1.00× |
| `U0 · SGDM-Nesterov` (`45ep` 同配方公平对照) | 45 | 77.97% | 94.37% | 0.9028 | 🏅 398.7 | — |
| **`NGP-ASAM-v2`** (`60ep` 零额外增强纯优化器, 3×LR仍达 `77.55%`) | 60 | 77.96% | 94.84% | 🏅 **0.8358** | 1,311.4 | — |
| `Muon-PolarExp-Batched` (`60ep` 零增强原装对照) | 60 | 75.71% | 93.11% | 1.2474 | 671.6 | — |
| `AdamW` (`200ep` 公开基线, 状态 `85.6 MB = 2×`) | 200 | 74.98% | — | 1.3715 | — | — |

> **一针见血的证据**：优化器状态显存与 `SGDM` 完全一致（**`42.8 MB = 0.5× AdamW`**）。纯 60ep 零额外增强下，自动保护 `conv1`/分类头的 `NGP-ASAM-v2` 拿下 **`0.8358` 全场最低 Val Loss** 与 **`94.84%` Top-5**（双超 200ep `SGDM` SOTA，较 60ep `Muon` 高 `+2.25%` Top-1）；结合后段周期 `Fast-ASAM` + `NGP-Boost` 快照池，**`U2` 仅用 `39.9%` 墙钟（`2.51×` 真提速、`45ep`）即追平 200ep SOTA**（超同配方 45ep `SGDM +1.20%`），**`C4` 在 `42.3%` 墙钟（`2.36×`）直接反超至 `79.92%`**，元包装 200ep 冲顶 **`81.32%`**（超 SOTA `+2.05%`）。

---

### 论点 3：GRPO 权重空间与切空间加速引擎 — 零额外 GPU 显存把「退火平均必败」翻盘为「100% 稳定再加速」

在高速收敛与陡峭退火期，经典 `Uniform-LAWA` 把前期高 Loss 快照与末尾点做凸平均，反而会系统性向后拖拽（实测全窗口劣化 **`+0.0218 ~ +0.0221 nats`**）。OpenNGP 将强化学习中 **GRPO 的无 Critic 组内相对优势归一化**迁移至参数空间与切空间：

$$A_i = -\frac{L_i - \mu_G}{\sigma_G + \varepsilon}, \qquad w_i = \operatorname{softmax}(\beta A_i), \qquad \theta_{\text{cand}}(\eta) = \theta_{\text{anchor}} + \eta\,(\theta^+ - \theta^-)$$

沉淀为三大架构无关模块：
- **`NGPBoostV2Pool`（[`ngp/boost.py`](ngp/boost.py)）**：**`0.0 MB` 额外 GPU 显存**（BF16 快照异步卸载至 Host RAM，单次 `~15 ms`），用 GRPO 精英/谷壁质心构造去噪主降轴并**跨出凸包向前外推**，经独立 `scout` 集严格精英门控——`Llama-124M` 窗口扫描（`G=4..24`）**100% 稳定正收益**（`G=8` 甜点 **`4.51375`** vs `Raw 4.51493` vs `Uniform-LAWA 4.53668`），`Track-3` 上助 `B5` 净省 `400` 步。
- **`MicrobatchDeltaWZoo`（[`ngp/zoo.py`](ngp/zoo.py)）**：**零额外优化器显存**的切空间 GRPO 射线与外推引擎（保留 `256×–2048×` 有效尾数精度、巡航期禁止横向收缩减速）——4090 `<40%` 墙钟上 `C31` 拿下 **`4.2676 / ZS 36.32%`**，较同墙钟离线 `WSD` 的 `ModdedMuon (4.3401)` 净胜 **`-0.0725 nats`**。
- **`NGPWZoo` & `NGPBoost`（[`ngp/zoo.py`](ngp/zoo.py)、[`ngp/boost.py`](ngp/boost.py)）**：支持 Copy-on-Write 优化器状态、弹性池呼吸与半显存流式 `GRPO-LAWA`：

#### 核心论据 3：`WikiGPT-50M` 9,000 步长程流式 — `58.9%` 显存反超 `AdamW`（`1.40×` 加速）与长程精调 `Muon`

| 优化器与显存模式 (`WikiGPT-50M`, `WikiText-103` 73.7M 非重复 token) | `Val PPL` ↓ | `Test PPL` ↓ | 总墙钟 (s) ↓ | 达 `AdamW` 加速 ↑ | 峰值显存 (MB) ↓ | 显存占比 ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Boost v2.1 HalfVRAM (9k)`** (`0 MB` GPU池 + 主机 `GRPO-LAWA`) | 🏅 **38.80** | 🏅 **31.41** | 1,725.8 | 🏅 **1.40×** (`0.59×`数据) | 🏅 **3,731** | 🏅 **58.9%** |
| `Muon-PolarExp-Batched-9k` (`2e-3` 长程精调) | 🥈 38.88 | 🥈 31.56 | 🥈 1,625.4 | — | 🥉 6,240 | 🥈 98.5% |
| **`NGP-Standard v2.1 (9k)`** (纯优化器 + 冻结 `Cosine`) | 🥉 39.43 | 🥉 32.41 | 2,261.4 | — | 6,344 | 100.2% |
| `AdamW-9k` (精调 `1.5e-3`, Fused 基准) | 45.33 | 36.18 | 🏅 1,418.2 | 🥈 1.00× | 6,333 | 100.0% |
| `Muon-PolarExp-Batched-9k` (`6e-3` 短程 LR 过冲反例) | 60.44 | 46.00 | 🥉 1,633.7 | — | 🥈 6,239 | 🥈 98.5% |

> **补充实证**：在 `3,120` 步短程流式（`58M` token）上，`NGP-Boost v2 HalfVRAM` 达 **`39.92` Test PPL**（碾压 `AdamW 60.20` **`-20.28` PPL**、碾压 `Muon 53.63` **`-13.71` PPL**），全程仅占 **`58.8%`** 峰值显存；完整 `G=1..24` 缩放律表见 [`docs/FULL_BENCHMARK_APPENDIX.md`](docs/FULL_BENCHMARK_APPENDIX.md)。

---

### 论点 4：零视界（`0 T_max`）随时停训 + `3×–5×` 错配 LR 免调参鲁棒性

工程落地最痛的两个场景是**“不知道要训多久、随时可能停训”**与**“换新架构第一次跑把学习率拍错 `3×–5×`”**。OpenNGP 在 Layer 2 用两个零架构依赖模块彻底兜底：

- **零视界元变速箱（[`ngp/scheduler.py`](ngp/scheduler.py)，`NGPMetaGearboxScheduler`）**：不传入任何 `T_max`，仅凭无量纲谷底速度比 $\text{SDR}_t = v_{\text{ema}}/v_{\text{peak}}$ 自动触发升档/硬刹/影子 EMA 盆地瞬移——在 `Llama-124M <40%` 墙钟零预知盲跑出 **`S8 = 4.3275 / ZS 36.88%`**，直接打败预知 `T_max` 的离线 `WSD` (`4.3390`) 与 `D-Muon` (`4.3619`)；在 `Modded-NanoGPT <40%` 盲跑出 **`S7 = 4.3270`**，同样击败离线 `ModdedMuon + WSD40 (4.3401)`！
- **非贪心 EoS 曲率探针（[`ngp/prober.py`](ngp/prober.py)，`NGPProber`）**：事件触发 2 点曲率拟合，将错配 `3×–5×` 超大 LR 自动刹回临界稳定甜点区（`CIFAR-100 3× LR` 自动刹稳至 `α=0.240`，精度 `77.55%` 仅差精调 `0.41%`；`Modded-NanoGPT` 零配置 `NGPOptimizer(model, lr=3e-4)` 跑出 `PPL 76.06` vs 精调 `AdamW PPL 180.38`）：

#### 核心论据 4：`Mini-BERT 17.7M`（AG News）`5×` 超大错配学习率（`1e-2`）压测

| 优化器 (`Mini-BERT 17.7M`, `AG News`) | 正常 `1×` LR Acc ↑ | 正常 `1×` Loss ↓ | `5×` 错配 LR Acc ↑ | `5×` LR Loss ↓ | 达 `88%` 步数 (`5×`) ↓ |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **`NGP-Standard`** (三层完整 + v2.1 Prober) | 🥈 91.60% | 🥉 0.2571 | 🏅 **91.70%** | 🥈 0.2581 | 🏅 **150** (`12.3s`) |
| **`NGP-SOAP`** (Kronecker 二阶 + Prober) | 🥉 91.31% | 🏅 **0.2516** | 🥈 91.46% | 🏅 **0.2526** | 🥈 225 (`16.6s`) |
| `Muon-PolarExp` (`Cosine`) | 🏅 **91.94%** | 🥈 0.2564 | — | — | — |
| `AdamW` (`Cosine`) | 72.36% | 0.6727 | 🥉 26.46% *(崩溃)* | 🥉 1.3857 | — |

---

## 三、架构总览与 5 分钟极速上手

```mermaid
flowchart LR
    A["任意 PyTorch 模型\nLLM / Loop / CNN / ViT"] --> B["Layer 1 · router.py\n四路路由 + QKV/GLU 自动分块\n隔离 Stem / Head / Router / Loop门控"]
    B --> C["Layer 1 · engine.py + polar.py + soap.py\n5步 Polar Express 批量bmm\n+ NorMuon + Cautious-AdEMAMix"]
    C --> D["Layer 2 · scheduler / prober / sam\n零视界 SDR 元变速箱 (0 T_max)\n+ EoS 曲率探针 + 后段 Fast-ASAM"]
    D --> E["Layer 3 · boost.py + zoo.py (GRPO)\n0-VRAM Host-RAM GRPO-Extrap\n+ 切空间 MicrobatchDeltaWZoo"]
```

### 3.1 安装与运行 54 项全量单元测试（~3 秒）

```bash
git clone https://github.com/weiyangzen/OpenNGP.git
cd OpenNGP
pip install -e ".[dev]"

pytest -v tests/                            # 54 项数学性质、路由隔离与 GRPO 引擎单测
python examples/quickstart_ngp.py           # LLM / 零视界变速箱 / 错配 LR 探针 / CNN Fast-ASAM
python examples/quickstart_grpo_pool_and_zoo.py  # 0-VRAM GRPO-Extrap / 切空间 Delta W-Zoo / NGPWZoo
```

### 3.2 三段最常用即插即用模板

#### （1）LLM / `Loop Transformer` 主力训练（直接替换 `D-Muon` / `AdamW`）

```python
from ngp import (
    MetaGearboxConfig, NGPBoostV2Pool, NGPConfig,
    NGPMetaGearboxScheduler, NGPOptimizer, classify_parameters,
)

# 自动拆分融合 QKV/SwiGLU，自动隔离词表、输出头与 Loop 门控/停止头
groups = classify_parameters(model, weight_decay=0.1)
opt = NGPOptimizer(groups, config=NGPConfig.preset("llm_pretrain", lr=2.5e-3, weight_decay=0.1))

# 可选 1：零视界元变速箱（无需预知总步数 T_max，随时停训自动退火到盆地）
sched = NGPMetaGearboxScheduler(opt, model, config=MetaGearboxConfig(sdr_anneal_thresh=0.125, teleport_tau=0.70))

# 可选 2：0.0 MB 额外 GPU 显存 Host-RAM GRPO-Extrap 对比外推池
pool = NGPBoostV2Pool(model, opt, total_steps=total_steps, pool_start_frac=0.55, pool_window=8)
```

#### （2）切空间 GRPO `MicrobatchDeltaWZoo`（短墙钟压榨 + `0` 额外优化器显存）

```python
from ngp import MicrobatchDeltaWZoo, MicrobatchDeltaWZooConfig, NGPConfig, NGPOptimizer

opt = NGPOptimizer(model, config=NGPConfig.preset("llm_pretrain", lr=3e-3))
dzoo = MicrobatchDeltaWZoo(opt, model, config=MicrobatchDeltaWZooConfig(zoo_interval=20, grpo_beta=1.6, grpo_eta=0.35))

# 训练步内：opt.step() 后执行 dzoo.step(crn_scout_loss_fn=scout_fn)
# 训练结束前：best_mode, best_loss = dzoo.finalize_to_best(scout_fn)
```

#### （3）视觉 CNN 速通与免调参（`CIFAR-100` `2.51×` 实证配方）

```python
from ngp import NGPBoostV2Pool, NGPConfig, NGPOptimizer, NGPSAMWrapper, SAMConfig, classify_parameters

groups = classify_parameters(cnn, weight_decay=0.15)  # 自动保护 conv1 Stem 与分类头
opt = NGPOptimizer(groups, config=NGPConfig.preset("vision_speedrun", lr=4e-3, weight_decay=0.15))
sam = NGPSAMWrapper(cnn, opt, config=SAMConfig(rho=1.0, adaptive=True, eta=0.01, every_k=2, start_step=half_steps))
# 结束融合后自动重校准 BatchNorm：NGPBoostV2Pool.recalibrate_bn(cnn, bn_pass_fn)
```

### 3.3 仓库模块速览与扩展文档

| 模块 / 文档 | 定位与职责 |
| :--- | :--- |
| [`ngp/router.py`](ngp/router.py) · [`polar.py`](ngp/polar.py) · [`soap.py`](ngp/soap.py) · [`engine.py`](ngp/engine.py) | **Layer 1 核心优化器**：四路几何路由、QKV/GLU 自动分块、5 步批量 `Polar Express`、`NorMuon`、`Cautious-AdEMAMix`、`SOAP` |
| [`ngp/scheduler.py`](ngp/scheduler.py) · [`prober.py`](ngp/prober.py) · [`sam.py`](ngp/sam.py) · [`governor.py`](ngp/governor.py) · [`balancer.py`](ngp/balancer.py) | **Layer 2 元调度与自适应控制**：零视界 `SDR` 元变速箱、EoS 非贪心曲率探针、周期 `Fast-ASAM`、语义族调控器、多目标平衡器 |
| [`ngp/boost.py`](ngp/boost.py) · [`ngp/zoo.py`](ngp/zoo.py) | **Layer 3 GRPO 权重空间引擎**：零 GPU 显存 `NGPBoostV2Pool` (`GRPO-Extrap`/`LAWA`)、切空间 `MicrobatchDeltaWZoo`、弹性 `NGPWZoo` |
| [`docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md`](docs/NGP_VS_DMUON_AND_GRPO_DEEPDIVE.md) | **深度技术白皮书**：第一性原理数学推导、与 `D-Muon`/`Uniform-LAWA` 逐项剖析、`Loop Transformer` 专属规律与调参手册 |
| [`docs/FULL_BENCHMARK_APPENDIX.md`](docs/FULL_BENCHMARK_APPENDIX.md) | **完整实验附录**：全部 66 行未删减消融大表（含完整分项 ZS、`20×5` 血缘、CIFAR 全配方与 `G=1..24` 缩放律） |
| [`examples/`](examples/) · [`tests/`](tests/) | 最小可运行示例与 54 项数学/系统单元测试 |

---

## 四、许可证（License）

本项目采用 **[MIT + NO CLAUDE License (`MITNC-1.0`)](LICENSE)** 开源。除 [`LICENSE`](LICENSE) 第 2 条明确列举的排除方及禁止用途外，任何人均可免费使用、复制、修改、合并、发布与分发本软件及其衍生作品（须保留原始版权声明及第 2 条流转约束）。
