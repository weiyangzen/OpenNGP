# OpenNGP 深度技术白皮书：如何系统性碾压 `D-Muon`，以及 GRPO 权重空间加速引擎与 `Loop Transformer` 适配指南

> 本文档对应 OpenNGP 开源代码包 [`ngp/`](../ngp/)，聚焦**架构无关、泛化能力最强的通用优化器与 GRPO 权重空间引擎**背后的数学原理、工程实现与跨领域实战调参指南。主 [`README.md`](../README.md) 汇总核心加速结论与精简实证，全部未删减消融大表归档于 [`FULL_BENCHMARK_APPENDIX.md`](FULL_BENCHMARK_APPENDIX.md)。所有代码均采用 **[MITNC-1.0](../LICENSE)** 许可协议。

---

## 一、从第一性原理看：NGP 为什么能系统性碾压 `D-Muon` / `ModdedMuon`？

`Muon` / `D-Muon`（Distributed Muon）的核心突破在于对隐藏层 2D 权重矩阵的梯度动量执行极分解近似（Newton-Schulz 迭代），将病态条件数的奇异谱近似拉平为半正交矩阵，从而在 Transformer 隐藏层上显著领先对角优化器 `AdamW`。

但在大量严格控制变量（冻结模型、冻结数据、冻结全局 Batch Size 与随机种子）的对照实验中，我们发现 `D-Muon` 与 `ModdedMuon` 存在 **5 个结构性短板**，而 OpenNGP 的 11 个核心模块正是对这 5 个短板的系统化根治：

### 1.1 融合投影的奇异谱混叠与 $\sqrt{3}\times$ 尺度失真（`ngp/router.py` + `ngp/engine.py`）
在现代 LLM（GPT / Llama / Modded-NanoGPT）中，注意力投影常被写为融合矩阵 `c_attn` $\in \mathbb{R}^{3d \times d}$，门控前馈层常被写为 `gate_up_proj` $\in \mathbb{R}^{2 d_{\text{ff}} \times d}$。
- **`D-Muon` 的问题**：直接对整个 $(3d, d)$ 矩阵做正交化。一方面强制 Q、K、V 三个语义完全不同的子空间共享同一组奇异值归一约束；另一方面，按 Moonlight RMS 缩放公式 $0.2\sqrt{\max(m, n)}$，整块正交化使步长被错误放大为 $0.2\sqrt{3d} = \sqrt{3}\times(0.2\sqrt{d}) \approx 1.732\times$。
- **OpenNGP 根治方案（`Law L1`）**：`classify_parameters(..., auto_split_fused_llm=True)` 自动识别融合 `QKV`（`matrix_blocks=3`）、`SwiGLU`（`matrix_blocks=2`）以及不等宽 GQA（`split_sizes_map`），在 `ngp/engine.py` 内将其重排为独立子块并送入同一个 3D `torch.bmm` 批正交核中并行处理，每个子块独立应用 `NorMuon` 行方差归一化与精确的 $0.2\sqrt{d}$ 尺度。
- **实测因果证明**：在 `Llama-124M`（冻结官方 `Cosine` 调度）上，仅打开 QKV 3-Split（`A0 → A1`）即以 **`0.0%` 额外墙钟开销**净赚 **`-0.0137 nats`**（`4.1159 → 4.1022`）。

### 1.2 5 步 `Polar Express` + 收缩多项式保护 vs 12 步 Newton-Schulz（`ngp/polar.py`）
- **问题**：官方 `ModdedMuon` 依赖 12 步 Newton-Schulz；而普通 5 步耦合极分解多项式（Zolotarev/Remez 系数）前 3 级会将小奇异值放大高达 `1.87×`（`sv_max/sv_min = 81.5×`），一旦步数配置少于 5 步就会引发谱爆炸。
- **OpenNGP 根治方案（`Law L4`）**：
  - 5 步模式下运行高精度 Zolotarev/Remez `POLAR_EXPRESS_COEFFS_5`，配合按形状自动分桶的 `orthogonalize_batch()`（3D `torch.bmm`，减少 `3×–13×` CUDA Kernel 启动开销）；
  - 当用户显式设置 `steps < 5` 时，`_select_polar_express_coeffs` 自动切换至严格收缩的五次不动点多项式，保证任意步数下最大奇异值严格受控（`sv_max <= 1.25`，已在 `tests/test_ngp_grpo_and_meta.py` 单元测试锁定）。
  - 在 `Modded-NanoGPT` Track-3（单卡 `RTX PRO 6000`）上，`B1 · NGP-PolarNorMuon` 单步耗时 `1,738.6 ms` 比官方 12 步 `NS`（`1,759.2 ms`）**反快 `20.6 ms/step`**，40% 节点提前 `4.55 min` 且 loss 更低 `-0.0084 nats`。

### 1.3 `Cautious-AdEMAMix` 符号同向双轨谷底记忆（`ngp/engine.py`）
- **`D-Muon` 的问题**：单轨一阶动量 $\beta_1 \approx 0.95$ 只有约 20 步的指数衰减记忆窗口，面对长程高曲率狭长峡谷时无法同时兼顾“当前局部去噪”与“长期峡谷轴向积累”。
- **OpenNGP 根治方案（`Law L3`）**：
  - 维护快轨动量 $m_t$（$\beta_1$）与慢轨谷底记忆 $s_t$（$\beta_3 = 0.995\text{–}0.999$），合成方向 $u_t = m_t + \alpha_t s_t$；
  - 引入**符号同向谨慎门控（Cautious Mask）**：仅在当前梯度与合成动量同向的分量上放大步长，反向震荡分量立即抑制，避免长轨在弯道处冲过头；
  - 同时严格解耦矩阵分支与词表分支：由于极分解具有尺度不变性 $O(\lambda M) = O(M)$ 而嵌入层对角更新与 $(1+\alpha)$ 成正比，OpenNGP 允许隐藏矩阵采用 `1.5×–2.0×` 激进倍率，同时将绑定 `wte / lm_head` 稳锚在 `beta2 = 0.99` 的低噪声区间。
  - **实测因果证明**：在 `Llama-124M`（冻结官方 `Cosine` 调度）上，叠加 `Cautious-AdEMAMix`（`A1 → A2`）再降 **`-0.0261 nats`**（`4.1022 → 4.0761`，领先 `D-Muon 4.1223` 达 **`-0.0462 nats` / `-2.79 PPL`**）。

### 1.4 零配置四路几何隔离（保护首尾层、MoE 路由、SSM 与 Loop 门控）（`ngp/router.py`）
`classify_parameters()` 自动执行四路路由：
1. **`matrix`**：隐藏层 2D Linear、隐藏 `Conv1d/2d/3d`、`ConvTranspose1d`（自动转置输出通道轴）、分组卷积（块对角零耦合）；
2. **`embedding`**：词表嵌入与绑定输出头（自动指针去重）；
3. **`diagonal (decay)`**：CNN 输入 Stem（`in_channels <= 3`）、输出分类头（`fc / head / classifier / lm_head`，同时精准放行隐藏层 `fc1 / fc2 / c_fc / multihead / q_head`）、MoE `router`、深度可分离卷积、以及 **Loop Transformer 的 `loop_gate / halt_gate / halt_head` 与低秩 LoRA 适配器**；
4. **`diagonal (no_decay)`**：1D 偏置、`RMSNorm / LayerNorm / BatchNorm` 缩放参数、`weight_g` 范数参数、SSM 标量衰减门（`A_log / dt_bias / D`）。

### 1.5 零视界无量纲 `SDR` 元变速箱与 EoS 非贪心探针（`ngp/scheduler.py` + `ngp/prober.py`）
传统的 `Cosine` 与 `WSD` 必须预先把总训练步数 `T_max` 写死在代码里——一旦预算提前结束（如 40% 截断），模型停在高学习率震荡区，效果暴跌；一旦超参拍错 `3×–5×`，`AdamW` 直接崩盘。

OpenNGP 提供了两套可独立开启的自适应机制：
- **`NGPMetaGearboxScheduler`（零视界 `0 T_max`）**：
  - 在 GPU 上维护一份超轻量的 FP32 影子 EMA 缓冲（更新耗时 `<0.4 ms`），完全不依赖 `T_max`，而是实时监测无量纲谷底速度比：
    $$\text{SDR}_t = \frac{v_{\text{ema}}(t)}{v_{\text{peak}}}, \qquad v_{\text{inst}} = \max\!\left(0, \frac{L_{\text{prev}} - L_{\text{cur}}}{\Delta t}\right)$$
  - **避开三大已证伪陷阱**：
    1. *陷阱 1（单步贪心三档探针）*：在 EoS 峡谷壁上，单步 `{0.4x, 1x, 2.5x}` 永远贪心选最小步长 `0.4x` 导致早衰（`4.7142`）；
    2. *陷阱 2（无门控 `L(EMA) < L(Live)`）*：由 Jensen 不等式，第 40 步就会误判进入退火（`4.8128`）；
    3. *陷阱 3（正反馈比例缩放 `c·SDR`）*：缩 LR 导致速度再降形成死亡螺旋（`4.4859`）。
  - **正确物理律**：当 $\text{SDR}_t \le 0.36$ 时先升档 Batch（如 `32.8K → 65.5K`）释放信噪比；仅当 $\text{SDR}_t \le 0.125$ 且影子 EMA 严格优于实时权重时，才触发几何退火（`×0.78`）+ 影子盆地瞬移（`teleport_tau = 0.70`）。实测在 `Llama-124M` `<40%` 墙钟零预知盲跑达 **`4.3275 / ZS 36.88%`**，直接打败预知 `T_max` 的离线 `WSD`（`4.3390`）和 `D-Muon`（`4.3619`）。
- **`NGPProber`（非贪心 EoS 曲率探针）**：
  - 每隔 `probe_interval` 步执行一次无状态 Dry-Run 2 点曲率拟合，将步长稳控在 Edge-of-Stability 临界区（$\rho_{\text{NGP}} = 1.40$），并加入尺度不变 `log-α` EMA 与 `steady_shrink_floor = 0.45` 防止长程退火误刹。在 `Mini-BERT 5× LR` 与 `CIFAR-100 3× LR` 压测中均实现零调参自动刹稳。

---

## 二、GRPO 权重空间与切空间加速引擎详解（`ngp/boost.py` & `ngp/zoo.py`）

### 2.1 为什么陡峭退火期 `Uniform-LAWA` 必败，而 `GRPO-Extrap` 100% 稳定正收益？

在快速收敛或 `WSD` 陡峭退火末尾，参数轨迹沿着低曲率峡谷单调高速下滑：早期快照 $L(\theta_1) \gg L(\theta_G)$。
- **经典 `Uniform-LAWA` 的致命缺陷**：把窗口内所有快照等权平均 $\bar{\theta} = \frac{1}{G}\sum_{i=1}^G \theta_i$。任何凸组合必然落在历史轨迹的**凸包内部**，被前期高 Loss 快照向后拖拽，实测在几乎全部 LLM 速通实验中稳定劣化 **`+0.018 ~ +0.026 nats`**。
- **`NGPBoostV2Pool` 的 `GRPO-Extrap` 对比盆地外推（`0.0 MB` 额外 GPU 显存）**：
  1. 训练过程中每隔 `snapshot_every` 步将模型权重异步转成 BF16 Pinned Tensor 卸载至 Host RAM（单次 `~15 ms`，GPU HBM 零增量）。
  2. 在物理隔离的 `scout` 集上计算组内相对优势 $A_i = -(L_i - \mu_G)/(\sigma_G + \varepsilon)$，用精英半区构造去噪前沿质心 $\theta^+$，用落后半区构造去噪谷壁质心 $\theta^-$。
  3. 锚定当前最优迭代点 $\theta_{\text{anchor}}$，沿去噪主降轴**向前跨出凸包外推**：
     $$\theta_{\text{cand}}(\eta) = \theta_{\text{anchor}} + \eta\,(\theta^+ - \theta^-), \qquad \eta \in \{0.08, 0.18, 0.30\}$$
  4. 严格执行 `scout` 精英门控——仅当外推点在 `scout` 上严格优于原始终态与凸组合时才采纳，杜绝任何非 LMC 势垒导致的回退风险。

### 2.2 为什么切空间 `MicrobatchDeltaWZoo` 严格优于全权重 `W-Zoo`？

在 [`ngp/zoo.py`](../ngp/zoo.py) 中，我们保留了面向非凸探索的全权重 `NGPWZoo`，更沉淀出了泛化最强、系统开销最低的切空间引擎 **`MicrobatchDeltaWZoo`**：
1. **精度红利（`256×–2048×` 有效尾数精度）**：在全权重空间对 BF16 参数做微步融合极易发生尾数吞噬；在切空间 $T_{W_{\text{anchor}}}\mathcal{M}$ 内显式操作增量 $\Delta W_{\text{valley}} = \bar{W}_k - \bar{W}_{k-1}$，完全保留相对有效精度。
2. **零额外优化器状态显存**：只需要 1 份共享窗口锚点与 1 份 FP32 影子缓冲，不复制任何 `AdamW / Muon` 动量状态。
3. **无横向收缩减速**：在巡航期绝不把缩小的探索点回写覆盖活跃权重（避开 Jensen 横向减速陷阱），而是通过多尺度射线探测计算 GRPO 优势加权倍率 $s_{\text{GRPO}}$ 向上复利传导给后续步长，并在退火期自动开启 Host-RAM 尾快照对比外推（可选 `reortho_matrix_delta=True` 保持切向量谱正交性）。
4. **实测成绩**：在单卡 `RTX 4090` `Modded-NanoGPT (<40% 墙钟)` 上，`MicrobatchDeltaWZoo` 取得 `4.2676 / PPL 71.35 / ZS 36.32%`，比同墙钟离线 `WSD` 的 `ModdedMuon`（`4.3401`）净胜 **`-0.0725 nats`**。

---

## 三、`Loop Transformer`（分形循环架构）专属优化规律与接入指南

在权重共享的循环 Transformer（`Prelude + Core × K + Coda`）上，OpenNGP 总结出四条经大样本消融验证的实证规律：

1. **必须保持循环核纯共享，禁止 Per-Loop 适配器**：给每次循环叠加独立的 `PerLoopNormScale` 或 `PerLoopLoRA` 会直接破坏不动点压缩性（实测压缩率 $\rho$ 从 `0.54` 爆炸至 `2.27` 乃至 `276.95`，深度外推 $K=8$ 彻底发散）。
2. **为什么 NGP 在循环核上持续压制 `D-Muon`**：循环核权重 $W$ 连续作用 $K$ 次时，误差按谱半径 $\rho(W)^K$ 指数放大。NGP 的 5 步 `Polar Express` + `NorMuon` + `Cautious-AdEMAMix` 长期维持更低的谱范数（`5.18` vs `D-Muon 6.67`）和更高的核有效秩（`0.850–0.860` vs `0.827–0.846`），使循环核自发收敛为严格 **Banach 压缩映射**（$\rho \in [0.48, 0.60] < 1$），外推到 `K = 1..8` 保持 `0.00000` 零发散。
3. **Loop 门控与停止头自动隔离**：调用 `classify_parameters(loop_model)` 时，`ngp/router.py` 会自动把 `loop_gate`、`halt_gate`、`halt_head` 路由至对角分支，仅对循环核心的 `QKV / O / MLP` 投影矩阵执行分块正交化。
4. **配合三阶段深度课程（`K=1 → VarLoop → K_max`）**：可进一步减少前期循环反传开销（`FS1` vs `FS11` 净赚 `-0.09028 nats`、`+1.09% ZS`、`1.62×` 吞吐）。

---

## 四、场景化选型与调参速查手册

| 任务场景 | 推荐组合 | 关键参数建议 | 实测预期收益 |
| :--- | :--- | :--- | :--- |
| **LLM / Loop Transformer 主力预训练** | `NGPOptimizer(preset="llm_pretrain")` + `NGPBoostV2Pool(pool_window=8)` | `lr=2e-3 ~ 3e-3`, `weight_decay=0.1`, `auto_split_fused_llm=True` | 纯优化器稳赢 `D-Muon` `-0.03 ~ -0.05 nats`；叠加零显存 `GRPO-Extrap` 再省 `10%–30%` 步数 |
| **不确定训练总步数 / 随时停训（盲视界）** | `NGPOptimizer` + `NGPMetaGearboxScheduler` | `sdr_anneal_thresh=0.125`, `teleport_tau=0.70`, 无需传 `T_max` | `<40%` 墙钟零预知盲跑击败预知 `T_max` 的离线 `WSD` 与 `D-Muon` |
| **显存受限的 LLM 长程流式训练** | `NGPOptimizer(preset="lean_fsdp", state_dtype="bfloat16")` + `NGPBoostV2Pool` | `grad_accum=2`, `pool_start_frac=0.55`, `pool_window=12` | 峰值显存降至 **`58.9%`**，终局 Test PPL 双杀 `AdamW` 与长程精调 `Muon` |
| **短墙钟极限压榨 / 多轨迹切空间探索** | `NGPOptimizer` + `MicrobatchDeltaWZoo` | `zoo_interval=20`, `grpo_beta=1.6`, `grpo_eta=0.35`, `forbid_cruise_shrink=True` | 同 `<40%` 墙钟较 `ModdedMuon + WSD` 净胜 `-0.0725 nats`，`0` 额外优化器显存 |
| **视觉 CNN（CIFAR-100 / ResNet 等）** | `NGPOptimizer(preset="vision_speedrun")` + 后段 `NGPSAMWrapper(every_k=2)` + `NGPBoostV2Pool` | 关 AdEMAMix/CWD，后 35%–50% 开启 `Fast-ASAM(rho=1.0)`，融合后调用 `recalibrate_bn()` | `<40%` 墙钟追平 200ep `SGDM` SOTA，60ep 破 `80.19%`，元包装 200ep 冲顶 `81.32%` |
| **新架构首跑 / 怕 LR 拍错崩盘** | `NGPOptimizer(model, preset="standard")` + `NGPProber` | `probe_interval=80`, `steady_shrink_floor=0.45` | `3×–5×` 错配超大 LR 自动刹回甜点区，彻底避免 `AdamW` 式的发散崩溃 |
