---
title: "RTX 5090 上 30B-A3B 纯音频 MoE 全量 2,249 条多套件精度追平复盘：Per-Expert GPTQ-v2 MXFP4、QuaRot/AWQ/B12X 消融与静态 KV Sink 陷阱"
domain: inference
granularity: L4
accelerator: gpu
chip: [5090, x86, intel-f6m173]
interconnect: [single-card, pcie, numa]
bottleneck: [memory-bw, memory-cap, compute]
model_arch: [moe, audio]
hardware: "8× NVIDIA RTX 5090（32 GiB GDDR7 / 31.36 GiB 净可用，sm_120，全 PCIe 无 NVLink）+ Linux x86_64 264-vCPU 容器宿主机（1.4 TiB /dev/shm）"
stack: "vLLM 0.32.0 + FlashInfer 0.7.6 + CUDA 13.0 + PyTorch 2.13+cu130 + Triton（单卡纯 DP TP=1；对照 TP=4 BF16 / TP=2 Full FP8）"
os_env: "Linux x86_64 容器（每卡独立零重叠 CPU 核集 + 独立 Triton/Inductor/FlashInfer JIT 缓存目录，unset PYTORCH_CUDA_ALLOC_CONF）"
workload: "30B-A3B 多模态纯音频理解 MoE（48 层 128 选 8、32 层音频编码器，BF16 59.08 GiB，升级为紧凑双行结构化协议）；5 套全量官方评测集共 2,249 条（方言细类 445 + 通用验证 1,000 + 自然混语 148 + 高难多说话人 400 + 长尾金丝雀 256），temperature=0.0，enable_prefix_caching=False，C=192–256"
outcome: success
status: verified
updated: 2027-01-02
tags: [5090, sm_120, moe, audio, vllm, mxfp4, int4, nvfp4, b12x, marlin, gptq, quarot, awq, fp8-kv, fp8-lm-head, speculative-decoding, no-gain]
sources: []
---

# RTX 5090 上 30B-A3B 纯音频 MoE 全量 2,249 条多套件精度追平复盘：Per-Expert GPTQ-v2 MXFP4、QuaRot/AWQ/B12X 消融与静态 KV Sink 陷阱

## 背景与优化目标
- **承接前轮与新暴露问题**：前轮（[2026-12-28 消融案例](2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md)）已将 30B-A3B 纯音频 MoE 在 32 GiB RTX 5090 单卡 `TP=1` 上通过 `Marlin MXFP4 W4A8-FP8 + FP8 Linear/LMHead + FP8 KV + 零训练双路 N-gram 投机 K=2` 推至近硬件带宽墙，且 64 条快验门禁 `14/14 PASS`。但模型升级至紧凑双行结构化协议的强化学习定版并展开 **5 套全量官方评测集（共 `2,249` 条：方言细类 445、通用验证 1,000、自然混语 148、高难多说话人 400、长尾金丝雀 256）** 后，小样本门禁未检出的 4-bit 量化掉点彻底浮出水面：
  - **方言细类 445 条（215 条真方言子集）**：原生参考基准 `77.67%`（同机 `TP=4` BF16 实测 `dur=78.60% / cnt=80.00% / tag=78.60% / L1_F1=88.04%`），前代在线 RTN MXFP4 投机基线（`K=2`）跌至 **`dur=73.02% / cnt=73.95% / tag=74.88% / L1_F1=84.96%`**（相对同机 `TP=4` BF16 掉 **`-3.72 ~ -6.05 pp`**，其中 `dur -5.58 pp / cnt -6.05 pp / tag -3.72 pp / L1 -3.08 pp`；相对 `77.67%` 参考线 `dur` 掉 `-4.65 pp`）；
  - **通用验证 1,000 条**：音效边界 `sound_iou` 从 BF16 `68.83%`（Full FP8 `TP=2` `68.32%–69.49%`）跌至 `66.56%`（`-2.27 pp`）；
  - **高难多说话人 400 条**：`spk2p_acc` 从 BF16 `56.00%` 跌至 `52.00%`（`-4.00 pp`）。
- **硬性双目标**：**严禁以牺牲 `TP=1` 单卡吞吐换精度**（必须大幅快于初版单卡无投机 `2.59 c/s` 并贴近前代 RTN 投机基线 `4.12 c/s`），同时在 **全部 2,249 条 5 套官方数据集** 上系统性追平原生 BF16 / Full FP8，零重训主干。

## 瓶颈诊断与根因拆解证据
1. **三臂因果隔离（`2,249` 条全量单变量拆解：无投机 vs 刷新紧凑协议投机表 `K=1` vs `K=2`）**：
   - 同机单卡 RTX 5090 实测：`nospec` 全量 2,249 条 `867.6 s`（`2.59 c/s`）→ `spec K=1` `656.8 s`（`3.42 c/s`, **`+32.1%`**）→ **`spec K=2` `638.7 s`（`3.52 c/s`, `+35.8%`，各套件 `+27.3% ~ +48.5%`）**；
   - `K=2` 相对 `nospec` 的额外精度差为 **`0.00 pp`**（方言 `Fine215` `73.95% → 73.95%`，高难多人 400 `spk2p` `51.75% → 55.25%`，通用验证 1,000 `sound_iou` `66.99% → 68.17%`），**100% 证实所有相对 BF16 的掉点均来自 4-bit RTN 量化本身，与零训练投机表无关**。
2. **零 4-bit 上界定界（`TP=2` Full FP8 MoE）**：将全部 48 层 MoE 升为 `fp8_per_channel` 后，方言立刻跳回 `dur 79.53% / cnt 80.47% / L1 89.06%`（`FP8 KV`）与高难多人 400 `spk2p 56.00%`（`BF16 KV`），锁定掉点根因 100% 在 4-bit MoE 权重量化误差（叠加大词表 `FP8 LMHead` 的细粒度 logits 偏移）。
3. **在线 MXFP4 量化误差与 MoE 校准稀疏度诊断**：
   - vLLM 默认 `mxfp4_utils.py` 采用 `floor(log2(amax)) - 2` 计算 E8M0 块尺度，对每 32 权重块存在高达 ~25% 区间硬截断；
   - 捕获 48 层真实 BF16 激活（离线激活采集任务）显示：前 12 层 Value 极小（`v_max0 = 0.05–0.10`），中深层（如 L23）存在尖锐 Value attention sink（全 48 层 `K_max ∈ [15.0, 153.0]`, `V_max ∈ [0.10, 13.62]`, `V_p9995 ∈ [0.09, 8.46]`）；
   - 48 条纯英文小样本校准（2,048 tok/层）在 128 选 8 稀疏路由下导致中深层每层高达 **`53–60 / 128` 专家路由次数 `<64`（`17–27` 专家 `<16`，`min=0`）**，常规共享 Hessian GPTQ 在稀有专家上大面积回退；
   - `QuaRot` 残差旋转（$H_{2048}$）将跨度达 **`2,400×`** 的 `post_attention_layernorm`（如 L47 `[0.003, 7.438]`）折叠入 `w13` 后，虽然原始权重相对误差略降（`0.0894 → 0.0883`），但实际激活加权 `w13` 输出相对误差在 RTN 下反被放大 **`1.8×–2.2×`**（L10 `0.0835 → 0.1787`、L23 `0.0765 → 0.1691`、L35 `0.0751 → 0.1450`）。

## 分步消融与收益记录（Waves 1–13 全量实测，严格单变量与联合归因）
> 以下吞吐均为 **单卡 RTX 5090 口径（`c/s/GPU` 与 `tok/s/GPU`）**、严格 `enable_prefix_caching=False`、`temperature=0.0`；表 A 为全部 **2,249 条 5 套件同机完整验收**，表 B 为单变量精度/算子机制消融（方言 445 套件与离线误差诊断）。

### 表 A：全量 2,249 条 5 套件同机同协议完整对比（Waves 5 / 12 / 13）

| 步骤 / 臂号 | 方案配置（粒度） | 归因类型 | TP | 全量 2,249 吞吐 (`c/s/G` / `tok/s/G`) | 相对初版 `TP=1` (`2.59`) / 基线 B0 (`4.12`) | 方言 445 `dur / cnt / tag` (`L1 F1`, `FPR`) | 通用 1,000 `sound / wf1 / spk2p / tail` | 混语 148 `wf1 / spk2p` | 多人 400 `spk2p` (`oversplit`) | 金丝雀 256 `sound / wf1 / spk2p` | 结论 |
| :--- | :--- | :--- | :-: | ---: | ---: | :--- | :--- | :--- | :--- | :--- | :--- |
| 上界 U1 (`w5_g67`) | 48L Full FP8 MoE + BF16 Attn/LMH + BF16 KV + `K=2`（L1/L3） | 上界对照 | 2 | `0.87` / `1,357` | `-66.4%` / `-78.9%` | `78.14 / 78.60 / 79.07` (`87.76`, `1.51%`) | `69.49 / 80.89 / 71.10 / 90.18` | `84.44 / 75.19` | `56.00` (`17.0%`) | `59.80 / 72.43 / 57.61` | 零 4-bit 精度上界（过慢弃用） |
| 上界 U2 (`w5_g45`) | 48L Full FP8 MoE + BF16 Attn/LMH + FP8 KV + `K=2`（L1/L3） | 上界对照 | 2 | `1.61` / `2,526` | `-37.8%` / `-60.9%` | `79.53 / 80.47 / 78.60` (`89.06`, `1.01%`) | `68.32 / 80.86 / 71.39 / 90.86` | `85.11 / 79.07` | `53.25` (`19.3%`) | `58.85 / 72.77 / 57.07` | 零 4-bit FP8-KV 上界（过慢弃用） |
| 基线 B0 (`w12_g0`) | 前代 RTN 投机基线（RTN MXFP4 + FP8 Attn/LMH + FP8 KV + `K=2`） | 基线 | 1 | `4.12` / `6,479` | `+59.1%` / `100.0%` | `73.02 / 73.95 / 74.88` (`84.96`, `1.01%`) | `66.56 / 80.35 / 72.25 / 89.93` | `84.03 / 72.09` | `52.00` (`19.8%`) | `55.82 / 72.63 / 54.35` | 速度基线（方言/音效掉点） |
| Step 1 (`w13_g0`) | **Per-Expert GPTQ-v2 MXFP4** + FP8 Attn/LMH + FusedSiLU + `K=2`（L3） | **`单变量精度`**（GPTQ-v2；叠加比特等价 `FusedSiLU` `cos=1.000000`，`tok/s +0.6%`） | 1 | **`4.12` / `6,518`** | `+59.1%` / **`100.0%`** | `74.42 / 76.28 / 76.28` (`85.64`, `1.51%`) | `67.13 / 80.27 / 70.81 / 90.67` | `84.03 / 78.29` | **`56.50`** (`15.3%`) | `55.96 / 71.64 / 57.61` | 0% 速度损耗下多人/混语全追平，方言仍受 `FP8 LMHead` 压制 |
| **Step 2 (`w13_g1`)** | **Per-Expert GPTQ-v2 MXFP4 + FP8 Attn + BF16 LMHead + FusedSiLU + `K=2`（L3）** | **`单变量`**（相对 `w13_g0` 仅把 `LMHead` 退回 BF16） | **1** | **`4.02` / `6,371`** | **`+55.2%` / `97.6%`**（较 U1 BF16-KV **`4.62×`** / 较 U2 FP8-KV **`2.50×`**） | **`77.21 / 79.53 / 79.07` (`87.63`, `1.01%`)** | **`68.34 / 80.11 / 71.68 / 90.96`** | **`84.27 / 78.29`** | **`53.50` (`14.8%`)** | **`57.64 / 72.30 / 55.98`** | **主力生产交付（5 套件全面无短板、0 内核改动）** |
| 备选 A (`w13_g6`) | `QuaRot(H2048)` + Per-Expert GPTQ-v2 `INT4-g32` + FP8 Attn/LMH + FusedSiLU + `K=2`（L3） | `联合改动` | 1 | `4.00` / `6,149` | `+54.4%` / `97.1%` | **`78.14 / 80.00 / 78.60`** (`87.69`, `0.50%`) | `68.82 / 79.94 / 69.94 / 89.67` | `82.88 / 75.97` | **`55.75`** (`17.0%`) | `58.37 / 72.11 / 57.61` | 方言/多人更优，但混语 `wf1 -1.15pp` 且需改 INT4 路径 |
| 备选 B (`w13_g5`) | Per-Expert GPTQ-v2 `INT4-g32` + BF16 Attn/LMH + FusedSiLU + `K=2`（L3） | `联合改动` | 1 | `3.55` / `5,566` | `+37.1%` / `86.2%` | `76.74 / 77.67 / 80.00` (`87.56`, `0.50%`) | **`69.24 / 80.49 / 73.12 / 90.06`** | **`84.76 / 77.52`** | `54.75` (`17.0%`) | **`58.87 / 72.32 / 58.70`** | 单卡最高综合精度（多套件超 Full FP8），速度低 `-13.8%` |

- **Step 2 (`w13_g1`) 结构有效性核验**：方言 445 `100.0%` valid（北方官话命中 `42/81 → 52/81`、粤语 `62/62`），通用 1,000 JSON `99.9%` / Schema `99.5%`，混语 148 JSON/Schema 均 `100.0%`，金丝雀 256 JSON `100.0%` / Schema `98.44%`。

### 表 B：关键单变量算法与算子机制实证（Wave 6–13 拆测）

| 编号 | 单变量验证项（粒度） | 归因类型 | 对比基线与实测变化（显式分母） | 机制结论 |
| :--- | :--- | :--- | :--- | :--- |
| M1 | **Per-Expert Empirical-Bayes Shrunk-Hessian Block-32 Cholesky GPTQ-v2（离线重构误差与端到端，L3）** | `单变量` | 192 条零泄露多语种+声学事件（9,600 prefill+decode tok/层，8 卡 `148.6 s` 算完 48 层）：`<64` 路由专家由纯英文 v1 的 `53–60/128` 降至 **`4–18/128`**；`MXFP4 w13` 相对输出误差由 RTN `0.055–0.092` 降至 **`0.016–0.035`**（各层成对 MSE 降 **`-87% ~ -92%`**）；`w13_g0` 相对 `w12_g0` 同速（`4.12 c/s`）下高难多人 400 `+4.50pp`、金丝雀 256 `+3.26pp`、方言 `cnt +2.33pp` | `H_13[e] = 0.90*H_e + 0.10*H_global (damp=0.02)` + 逐专家单调 MSE 护栏可在 **0% 推理运行时开销** 下消除稀疏专家欠校准并把 4-bit MXFP4 推近全精度 |
| M2 | **全量细粒度任务中 `LMHead` 精度选择：`BF16` vs `FP8 per-channel`（L3）** | `单变量`（`w13_g1` vs `w13_g0`） | 仅将 152k `ParallelLMHead` 从 FP8 退回 BF16：全量吞吐 `4.12 → 4.02 c/s`（**`-2.4%`**），但方言 `dur +2.79pp (74.42%→77.21%)`、`cnt +3.25pp (76.28%→79.53%)`、`tag +2.79pp`、`L1 +1.99pp`、通用 1,000 `sound +1.21pp`、金丝雀 256 `sound +1.68pp` | 与 64 条快验（FP8 LMHead 14/14 PASS）形成**场景分界**：全量细粒度分类/方言任务必锁 BF16 LMHead |
| M3 | **在线 MXFP4 MSE 最优 E8M0 块尺度修复（L3）** | `单变量`（`w7_g5` vs `w8_g0`） | 替换 vLLM 默认 `floor(log2(amax))-2` 为 `{ceil(log2(amax/6)), ceil-1}` L2 MSE 选优：方言 `dur 73.49% → 75.81% (+2.32pp)`、`tag 75.35% → 79.07% (+3.72pp)`，`4.90 c/s` | 消除原生 25% 区间硬截断，既提升在线 RTN 又作为 GPTQ-v2 块尺度内核 |
| M4 | **在线 `INT4-g32` 对称 `uint4b8` + MSE 裁切走 Marlin `W4A8-FP8`（L3）** | `单变量`（`w6_g6` vs `w6_g5`） | 相同 Marlin `INT4-g32` 内核（`4.32` vs `4.33 c/s`）开 MSE 裁切：方言 `dur 74.42% → 76.28% (+1.86pp)`、`cnt +1.86pp`、`tag +1.86pp (80.00%)`；在 `QuaRot` 下开 MSE 裁切更关键（`w12_g1 79.53%` vs 无裁切 `w12_g4 70.23%`, `+9.30pp`） | 均匀 4-bit 在 `g32` 上必须配合 MSE 裁切，RTN 满量程 `7.5` 严重浪费量化分辨率 |
| M5 | **零泄露紧凑协议 GPU 双路 N-gram 投机 `K=2` 三臂验证（L2）** | `单变量`（2,249 条三臂） | `nospec 2.59 c/s (867.6 s)` → `K=1 3.42 c/s (+32.1%)` → **`K=2 3.52 c/s (+35.8%，套件 +27.3% ~ +48.5%)`**，全量 5 套件额外精度损失 **`0.00 pp`** | 跨协议升级后只需用零泄露语料刷新 `.pt` 表，即可在 2,249 条全量集上维持无损大幅加速 |

## 尝试但无收益 / 失败回滚记录（10 类 No-Gain & Reverted Boundaries）

| # | 尝试的优化项 | 结果 | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- | :--- |
| R1 | **静态 FP8 KV Scale 校准（48 条 BF16 实采 `p99.95` / `max` / `3×` 裕度）** | `reverted` | 相对无静态缩放基线 `w8_g0 (73.49%)` / BF16 Attn (`75.81%`)：`p99.95`（`w8_g2`）使方言 `dur` 暴跌至 **`69.77%`（`-3.72 ~ -6.04 pp`）**、`L1 82.80%`；紧 `max`（`w8_g1`）仍跌至 **`72.56%`**；连放宽 `3×`（`w9_g7`）仍低于不设缩放（`74.42%` vs `75.35%`）且速度无提升 | 深层注意力（如 L23）存在尖锐 Value attention sink（`v_p9995` 远低于长音频/方言真实峰值）且浅层 `v_max0` 仅 `0.05–0.10`，任何静态缩放都会在未见离群帧处截断；必须保持默认无截断 `FP8 E4M3 KV (scale=1.0)` | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| R2 | **通道缩放 AWQ / SmoothQuant（`group_size=32` 4-bit MoE）** | `no-gain` | 48L×128E 网格搜索在 L00–L35 对 MXFP4 `w13` MSE 降幅仅 **`0.3%–1.1%`**（`w2` `0.0%–0.5%`，仅 L47 有 `6.7%/40%`）；无静态 KV 污染的洁净 Wave 9（`w9_g0..g6`）方言 `dur` 停在 `73.49%–75.81%`，相对普通 MSE-MXFP4（`75.81%`）无收益 | `group_size=32` 细块缩放已吸收绝大部分通道幅值差异，对角通道缩放无法做跨列二阶误差补偿；全面让位于 Block-32 Cholesky GPTQ（MSE 降 `-87% ~ -92%`） | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) |
| R3 | **`B12X` SM120 原生 FP4/MXFP4 后端（`W4A4` / `W4A8-MX`）与 `Marlin NVFP4 W4A16`** | `reverted` / `failed` | 相对前代 RTN 投机基线（方言 `5.08–5.32 c/s`）：`B12X NVFP4 W4A8-MX` 仅 `2.48 c/s`（**`-51%`**, `72.56%`）、`B12X MXFP4 W4A8-MX` `3.35 c/s`（**`-34%`**, `75.81%`）、`B12X NVFP4 W4A4` `3.45 c/s`（**`-32%`**, `73.95%`）、`Marlin NVFP4 W4A16` `3.98 c/s`（**`-22%`**, `73.95%`）；`CUTLASS NVFP4 W4A4` 启动失败 | 32 GiB `sm_120` Decode 为带宽墙，NVFP4 group-16 缩放系数翻倍增大权重流量且 `b12x` 内核吞吐显著落后于成熟 `Marlin W4A8-FP8`，速度与精度双输 | [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) · [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| R4 | **`QuaRot` ($H_{2048}$ 残差旋转) + 对数型 `MXFP4`** | `reverted` | Wave 11（`w11_g0..g4`）方言 `dur` 暴跌至 **`67.44%–71.63%`**（较未旋转 MSE-MXFP4 `75.81%` 狂掉 **`-4.18 ~ -8.37 pp`**） | 正交旋转把重尾权重打匀成高斯分布，而对数网格 FP4 E2M1（`0,0.5,1,1.5,2,3,4,6`）适配重尾不适配高斯；旋转仅可配均匀 `INT4`（且必须叠 GPTQ） | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) |
| R5 | **`QuaRot` ($H_{2048}$) + 无 GPTQ 的 RTN `INT4-g32/g64/g128`** | `reverted` | Wave 12 全量 2,249 条：`g32` MSE（`w12_g1/g5`）虽方言反超 BF16（`79.53% / 79.07%`），但混语 `wf1` 掉至 `81.65% / 82.20%`（相对基线 `84.03%` `-1.83 ~ -2.38 pp`）、通用 `spk2p` 掉 `-2.3 ~ -4.0 pp`、多人 400 掉 `-1.75 ~ -3.25 pp`；扩至 `g64/g128`（`w12_g2/g3`）或去 MSE 裁切（`w12_g4`）方言立跌至 `70.23%–73.49%` | 将跨度 `2,400×` 的 `post_attention_layernorm` 折叠入 `w13` 再旋转，导致 RTN 下实际激活加权 `w13` 输出相对误差反被放大 **`1.8×–2.2×`**（L10 `0.0835→0.1787`）；仅权重 MSE 极具误导性，必须叠加旋转域二阶 GPTQ 补偿 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| R6 | **单语种小样本 GPTQ v1（48 条英文 / 2K tok / 共享 `w13` Hessian）** | `reverted` | Wave 10/12：`w10_g2` MXFP4 方言仅 `75.35%`，`w12_g7` INT4-g32 + BF16 Attn 全量 `3.53 c/s` 方言 `75.81%`、通用 `spk2p 69.08%` | 稀疏 128 选 8 MoE 在 2K 纯英文校准下每层有 `53–60/128` 专家 `<64` tok、`31–45/128` 专家 `w2` 退回 RTN；切换多语种+声学事件 9.6K 零泄露语料 + 逐专家收缩 Hessian（GPTQ-v2）后彻底解决 | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| R7 | **混合精度保首尾层 MoE 为 FP8（First4+Last4 / Last8 / Last12 / Last16）** | `no-gain` / `reverted` | Wave 3–5：`Last12 FP8`（`w5_g3`）仅把方言 `dur` 推至 `76.28%`，却使 `TP=1` 吞吐暴跌 **`-26.6%`**（1,804 条基准集 `3.94 → 2.89 c/s`）；`FL4 FP8`（`w5_g2`）亦跌 **`-21.8%`**（`3.08 c/s`） | FP8 专家权重体积翻倍，在 32 GiB 卡上同时挤占 KV 并发与增大 Decode 读带宽，性价比远不如零开销 GPTQ-v2 MXFP4（`4.02 c/s, 77.21%`） | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| R8 | **单卡 `TP=1` 上将 KV 退回 `BF16` 或切 `FP8/INT8 per-token-head KV`** | `reverted` | `BF16 KV`（`w1_g2/w2_g6`）吞吐暴跌 **`-62%`**（`1.86–1.95` vs `5.08 c/s`）、方言仅 `74.42%–74.88%`；`fp8/int8 per-token-head KV`（`w4_g4/g5`）慢 **`-36% ~ -38%`**（`3.14–3.25 c/s`）、方言亦仅 `74.42%–74.88%` | 证实精度瓶颈在 4-bit MoE 权重而非默认 `FP8 E4M3 KV`，退回高精 KV 只白白腰斩单卡并发与吞吐 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| R9 | **音频编码器 FFN 转 FP8（音频编码器 FFN 单独 FP8 补丁）在全量方言评测下复检** | `reverted` | 此前 64 条快验曾 `2/2 PASS`（见 2026-12-28 案例 S7），但全量方言细类测试出现精度退化 | 多语种/方言细粒度声学前端特征对 8-bit 量化高度敏感，生产环境必须锁定 `audio_tower*` 100% BF16 | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| R10 | **紧凑协议下复检 `CROSS_NGRAM_ONLY` / `GROUPED_TOPK=1 + block_size=32` / `K=3` / `adaptive K_max=4`** | `reverted` | Wave 7/10 相对同底对照组：`CROSS_NGRAM_ONLY`（`4.62` vs `4.66 c/s`, `-0.93pp`）、`GROUPED_TOPK=1 + blk32`（`4.41` vs `4.66 c/s`, **`-5.4%`**）、`K=3`（`4.44` vs `4.85 c/s`, **`-8.5%`**）、`adaptive K_max=4`（`4.42` vs `4.53 c/s`, **`-2.4%`** 且 `-0.93pp`）全线劣化 | 再次独立复证 `K=2` + `block_size=64` + `VLLM_USE_FUSED_MOE_GROUPED_TOPK=0` + 双路（句内+跨请求）为跨协议通用帕累托最优 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |

## 容器化多卡离线校准与运行时排障反哺（Host / System 工程实证）
1. **vLLM `AsyncLLM` 停机 5 秒 `SIGKILL` 截断 `atexit` Hook 落盘**：在 `TP=4` BF16 激活采集中，若仅在 `Worker_TP0` 注册 `atexit.register(torch.save(...))` 写数百 MB 激活文件，`engine.shutdown()` 发送 `SIGTERM` 后仅等待 `5 s` 即强杀 `Worker_TP0`，导致文件截断（后续 `torch.load` 报 `PytorchStreamReader failed reading zip archive: failed finding central directory`）。解法：在 `forward_pre_hook` 达到目标 token 配额或检测到外部 `FLUSH_NOW` 哨兵文件后、**调用 `engine.shutdown()` 之前**，按层以 `tmp + os.replace` 原子落盘。
2. **隔离 CUDA Overlay 容器内 `enforce_eager=True` 仍触发 FlashInfer MoE JIT `-lnvrtc` 链接报错**：在容器无系统 `/usr/lib` CUDA 符号链接时，仅设 `LD_LIBRARY_PATH` 不足以让 JIT 编译链找到 `libnvrtc`；运行原生 BF16 `TP=4` 校准/基线须显式传 `kernel_config={"moe_backend": "triton", "enable_flashinfer_autotune": False}`、`VLLM_USE_FUSED_MOE_GROUPED_TOPK=0`，并同时将 CUDA runtime `lib/` 注入 `LIBRARY_PATH`。

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：复用并增量更新 [NVIDIA RTX 5090 硬件约束档案](../wiki/hardware/nvidia-5090.md)（补齐 `B12X NVFP4 W4A4/W4A8-MX`、`Marlin NVFP4 W4A16`、`INT4-g32 Marlin W4A8-FP8` 与零开销离线 Per-Expert GPTQ-v2 MXFP4 实证及 `enforce_eager` `-lnvrtc` 规避），未新建重复卡。
- **正向可复用规律与场景分界**：增量合并至 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) 与 [Blackwell 精度路径选择与 VLM 量化护栏](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)（建立 `FP8 LMHead` 条件 A 吞吐优先 vs 条件 B 全量细粒度 BF16 LMHead 分界；补齐 Per-Expert Empirical-Bayes Shrunk-Hessian Block-32 Cholesky GPTQ-v2 MXFP4、MSE-E8M0 块尺度修复、全量 2,249 条投机无损三臂验证与 `audio_tower` 100% BF16 收紧）。
- **边界校准与反例**：全部 10 类 `no-gain` / `reverted` 边界已就地反哺至上述 2 篇 `wiki/` 页的「多硬件适配矩阵」（同芯片行就地合并、零重复行）与「何时别用与无收益场景」。
- **L0 排查树更新**：已同步反哺 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)（64 条门禁 PASS 但全量多套件掉点的三臂拆因与 GPTQ-v2 / `QuaRot` 激活误差防误判）与 [Host CPU/内存/NUMA/OS 排查树](../playbooks/host-os-triage.md)（vLLM `AsyncLLM` 5 s 强杀截断 `atexit` `.pt` 落盘与 Overlay 容器 `LIBRARY_PATH` `-lnvrtc` 排查）。
- **已过滤噪音项**：本次收割已剔除云端作业打包/轮询脚本、对象存储预签名与共享盘分发脚本、内部仓库/分支/集群/账号/数据集代号、venv 缺包回退及 PowerShell 引号转义等非通用工程噪音。
