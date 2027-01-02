---
title: "Blackwell 消费卡上 vLLM MoE 量化选型、单核融合与零训练双路 N-gram 无损投机"
domain: inference
granularity: L2
accelerator: gpu
chip: 5090
interconnect: [single-card, pcie]
bottleneck: [memory-bw, memory-cap, launch-bound]
model_arch: [moe, audio]
hardware: "NVIDIA RTX 5090（32 GiB GDDR7 / 31.36 GiB 净可用，1,792 GB/s，sm_120，单卡纯 DP）"
stack: "vLLM 0.32.0 + FlashInfer 0.7.6 + CUDA 13.0 + PyTorch 2.x–2.13+cu130 + Triton"
os_env: "Linux x86_64（关闭 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True）"
status: verified
updated: 2027-01-02
tags: [5090, sm_120, vllm, moe, mxfp4, nvfp4, int4, b12x, marlin, gptq, quarot, awq, fp8-lm-head, triton-fusion, speculative-decoding, ngram, cuda-graph, expandable-segments, prefill-coalescing, no-gain]
sources:
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
  - cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md
---

# Blackwell 消费卡上 vLLM MoE 量化选型、单核融合与零训练双路 N-gram 无损投机

## 一句话结论
> 在 32 GiB 显存且无 NVLink 的 RTX 5090（`sm_120`）上服务 30B-A3B 级结构化输出 MoE（短 Prefill + 超长 Decode）时，**单卡纯 DP + `Marlin MXFP4 W4A8-FP8`（`fp32_reduce=True, bm=64`）+ `FP8 E4M3 KV (bs=64)` + `FULL_DECODE_ONLY` 密集 CUDA Graph + `unset expandable_segments`** 已将 Decode 推至 80–90% GDDR7 带宽屋顶线；在此底座上叠加**单遍 Triton 融合 `SiLU-and-Mul + 动态 FP8 量化`**（单变量 **`+1.3%`**）与**零训练 GPU 双路（跨请求表 + 句内历史）N-gram 无损投机 `K=2`**（单变量 **`+34.2%–+43.3%`**；全量 2,249 条紧凑协议三臂实证 `+35.8%`、`0.00 pp` 额外精度损），可突破 Decode 物理带宽天花板。若全量细粒度评测暴露 4-bit 在线 RTN 掉点，通过**零运行时开销离线 Per-Expert GPTQ-v2 MXFP4 + `BF16 LMHead`** 可在不改 Marlin 内核、保持 **`97.6%`** 吞吐（`4.02` vs `4.12 c/s`）下全面追平原生 BF16；而盲切真 `NVFP4 W4A4` / `B12X`、保首尾 FP8 混精、退回 BF16 KV 或大步长 `K>=3` 均无收益或显著劣化。本文 `verified` 结论严格限定于单变量与 Profiler 实证项。

## 适用前提（When to use）
- **主导瓶颈**：Decode 阶段占端到端耗时 `>= 80%`，且受 **GDDR7 权重/KV 读带宽（`memory-bw`）** 与 **32 GiB 显存容量（`memory-cap`）** 双重约束。
- **模型与负载特征**：稀疏 MoE（如 30B-A3B 128 选 8，BF16 权重超单卡容量需 4-bit 塞入 `TP=1`）、大词表（如 152k）且输出为强结构化文本（JSON / 代码 / 固定协议打标）、高并发（`C=128–256`）贪婪解码（`temperature=0.0`）。
- **生效前置条件**：`sm_120` + CUDA 13.0 + vLLM 0.32 + FlashInfer 0.7.6；投机表必须通过严格去重与与评测集零重合的断言（防止数据泄露虚高）。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA RTX 5090 (`5090`, `sm_120`, 32 GiB PCIe) | `Marlin MXFP4 W4A8-FP8`（`VLLM_MARLIN_INPUT_DTYPE=fp8`, `fp32_reduce=True, bm=64`；高精度档加载离线 **Per-Expert GPTQ-v2 MXFP4** + `BF16 LMHead`，纯吞吐档开在线 `FP8 LMHead`）+ `FP8 E4M3 KV` + 融合 `SiLU+FP8` + `FULL_DECODE_ONLY` CG + GPU 双路 N-gram `K=2` + 持续流式队列 + `unset expandable_segments` | `verified`（单变量与 Profiler 实证项） | 关 CG→开 CG `4.62×`；`FP8 LMHead` 单算子 `1.78×` / 省 `297 MiB` / cuBLAS BF16 降 `22.1×`；融合 `SiLU+FP8` 单变量 `+1.3%`（`1,514 GB/s`, `cos=1.000000`）；双路 N-gram `K=2` 单变量 `F2 +43.3% / ALL +36.7% / ST128 +34.2%`（2,249 条紧凑协议三臂 `+35.8%`, `0.00 pp` 损）；`cudagraph_mm_encoder=True` `+1.1%`；句内 `n>=3` 优先 `+1.2%`；持续流式消 `46.8%` 尾拖（满队 `ST +18.7%–+39.1%` / `ALL +3.8%–+8.9%`）；单卡 Prefill 合并突发 `N=8 +3.43%`；**离线 Per-Expert GPTQ-v2 MXFP4（0% 速度税）+ `BF16 LMHead`（`-2.4%` 速度）** 在 2,249 条 5 套件追平 BF16（`4.02 c/s`，相对 RTN 方言 `dur +4.19pp / cnt +5.58pp`，较 Full FP8 `TP=2` + BF16 KV `4.62×` / + FP8 KV `2.50×`） | **真 `NVFP4 W4A4` 反慢 `-12% ~ -18%`**（group-16 scale 胖 `+0.85 GiB` 挤掉 `40k–60k` KV，投机档 `F2 -17.3% / ST -18.1%`）；`B12X` 慢 `24%–51%`（`NVFP4 W4A4` `-32%` / `W4A8-MX` `-51%`），`Marlin NVFP4 W4A16` 慢 `-22%`；保 `Last12 FP8` MoE 慢 `-26.6%`；`BF16/pth KV` 慢 `-36%~-62%`；`expandable_segments:True` 反慢 `-2.35% ~ -4.09%`；`FULL_AND_PIECEWISE` 反慢 `-2.32%`；`K>=3/5` 大并发收益跌或反慢 `1.55×`；`enable_adaptive_verification` 与 `PassConfig` 全融合均精度 FAIL；多模态占位符置前致 Prefix Cache `0%`（AWQ/`QuaRot` PTQ 退化见 L3 页） |
| NVIDIA H100 / 数据中心 NVLink GPU (`h100`, 80+ GiB, NVLink) | 同构 Marlin / 数据中心级原生低比特算子 + 零训练 GPU 双路 N-gram 无损投机 | `hypothesis` | 显存充裕、无 32 GiB 容量硬墙，且数据中心架构原生算子成熟度与消费级 `sm_120` 不同；双路 N-gram 投机在 `T=0` 结构化打标下原理可迁移 | 禁止直接把 5090 的「`NVFP4 W4A4` 因权重胖 `+0.85 GiB` 挤 KV 而反慢」结论外推至大显存 NVLink 卡，须按目标卡重测 |
| Ascend NPU (`910b / 910c / 950`) | `vLLM-Ascend` `FULL_DECODE_ONLY` ACLGraph + 原生 MTP/DMTP | `hypothesis` | `FULL_DECODE_ONLY` 与高并发控制投机深度 `K=1/2` 思想相通（详见 [910B/910C PD 全图与投机](npu-ascend-vllm-pd-decode-graph-and-hccs.md)） | 禁止迁移 CUDA Marlin / Triton FP8 内核与 `sm_120` 量化后端矩阵 |

## 核心单变量与 Profiler 实证机制

1. **4-bit MoE 带宽与显存双约束选型：`Marlin MXFP4 W4A8-FP8` 胜过真 `NVFP4 W4A4`（`Profiler实证`）**
   - 32 GiB 卡上 30B-A3B MoE 解码的瓶颈是 **GDDR7 读带宽** 与 **剩余 KV 决定并发上限**。`MXFP4`（每 32 权重 1 个 scale）压至 `14.34 GiB`，激活切 `FP8`（`VLLM_MARLIN_INPUT_DTYPE=fp8`）并守住 `use_fp32_reduce=True`、`use_atomic_add=False`、`block_size_m=64`，2 代 Trace 实测 Decode 已达 **85–90% 物理带宽**、Prefill 达 **90%+ FP8 算力**。
   - 搭配 `FP8 E4M3 KV` + `block_size=64`（将 KV 从 BF16 的 ~82k 扩至 ~236k tokens），方能把无抢占并发从 `C=128` 推至 `C=256`。
2. **大词表输出头精度场景分界：在线 `FP8 per-channel LMHead` vs `BF16 LMHead`（`单变量` + `Profiler实证`）**
   - **条件 A（纯吞吐优先 / 通用粗粒度门禁）**：152k 词表 BF16 `lm_head` 在高并发下既占近 `600 MiB` 显存，又成为最后残余的 cuBLAS BF16 热点。运行时在线转为 `FP8 per-channel` 实测微基准提速 **`1.78×`**、净省 **`297 MiB` 显存（约 +6k KV tokens）**，2 代 Trace 中 cuBLAS BF16 GEMM 占比由 `4.42% → 0.20%`（降低 **`22.1×`**），权重余弦 **`0.9993`**，64 条快验 `14/14` 全过。
   - **条件 B（全量多套件细粒度分类/方言高精度优先）**：在全量 2,249 条 5 套件评测下（同 Per-Expert GPTQ-v2 MXFP4 权重单变量对照），关闭在线 FP8 输出头补丁、将 `ParallelLMHead` 退回 **BF16** 仅损失 **`-2.4%`** 吞吐（`4.12 → 4.02 c/s`），却单变量追回方言 `dur +2.79 pp (74.42%→77.21%)`、`cnt +3.25 pp (76.28%→79.53%)`、`tag +2.79 pp`、`L1 F1 +1.99 pp` 与通用验证 `sound_iou +1.21 pp`、金丝雀 `sound_iou +1.68 pp`；细粒度高精度任务应锁 `BF16 LMHead`。
3. **单遍 Triton 融合 `SiLU-and-Mul + 动态 FP8 量化`（`单变量`）**
   - `Marlin W4A8-FP8` MoE 每层在 `w1` 门控上投影后需先做 `act_and_mul(SiLU)` 写回 BF16 中间张量，再读出做 `marlin_quant_input` 动态 FP8 量化，48 层累计引入 `~120 ms` 显存往返。
   - 合并为单遍 Triton kernel（`17.5 us`，实测带宽 **`1,514 GB/s`**，数值 `cos=1.000000`, `max_scale_rel=0.000000`），端到端持续流式 `ALL` 单变量净增 **`+1.3%`**（`7,085 → 7,175 tok/s`），`5/5` 精度全过。
4. **零训练 GPU 驻留双路 N-gram 无损投机（`K=2`, `~9.5 us` Triton，`单变量`）**
   - 针对结构化 JSON/代码/模板打标，在 Decode 阶段用单核 Triton 联合查询 **句内历史（`n=2..5`）** 与 **L2 驻留跨请求静态哈希表（`~39 MiB`, `n=1..6`, 离线由与评测集零重合语料构表）**，在 `temperature=0.0` 下经主模型标准前向校验，数学 **100% 无损**。
   - **单变量收益（同底座 `C=256`, `pc=0`）**：开启 `K=2` 使 `F2` 从 `2.984 → 4.277 c/s`（**`+43.3%`**）、`ALL` 从 `5,182 → 7,085 tok/s`（**`+36.7%`**）、`ST128` 从 `6,579 → 8,832 tok/s`（**`+34.2%`**, `TPOT 25.48 → 19.63 ms`）；未见 64 条集实测第 1 位命中 `60.1%`、第 2 位 `38.6%`、均值 **`1.987 tok/step`**；跨语种分布偏移测试（全中文构表测多语集 `1.830`、去英文 `1.896` vs 全语种 `1.916` 仅 **`-1.0%`**，即 `-0.020 tok/step`）证明其抗偏移能力强。
   - **实现细节**：句内历史匹配须准确计算草稿起点（`draft_start = best_pos + best_n` 而非取模错位，修正确认单变量追回 `+5%–+8%`）；让句内 `n>=3` 优先于静态表可单变量再涨 **`+1.22%`**（`7,063 → 7,149 tok/s`）。升级至紧凑双行协议后的全量 2,249 条三臂实证（`nospec 2.59 → K=1 3.42 [+32.1%] → K=2 3.52 c/s [+35.8%]`，额外精度损 **`0.00 pp`**）再次独立验证跨协议刷新零泄露表即可无损复现高加速。
5. **图捕获收敛：`FULL_DECODE_ONLY` 密集桶 + `cudagraph_mm_encoder=True`（`单变量`）**
   - 相对 `--enforce-eager` 关图，开 CUDA Graph 单变量提速 **`4.62×`**；将捕获档位收敛至高并发工作区（如 `496..912` 步长 `16`）可消大并发 padding 浪费并省显存；对多模态音频编码器再开 `cudagraph_mm_encoder=True` 单变量再涨 **`+1.06%–+1.20%`**（`ALL 7,063 → 7,138`, `TPOT 19.73 → 19.41 ms`），0 精度风险。
6. **高方差长输出调度与多模态前缀排布（`单变量` + Token 拆解实证）**
   - **持续流式补队消固定批尾拖**：当结构化输出长度方差达 `6×`（`637–3,908` tokens）时，192 条一次性提交的固定批有 **`46.8%`** 墙钟耗在 `B=110→1` 线性排空；改用 Bounded Semaphore（`C=256`）持续流式补队，满队列稳态 `ST` 较固定批 `F2` 净增 **`+18.7%–+39.1%`**（Step 5 `6,775→8,832 tok/s`, `+30.4%`），含短尾流式 `ALL` 较 `F2` 增 **`+3.8%–+8.9%`**。
   - **单卡 Prefill 合并突发 vs 流式分界**：解锁 `EngineCore._should_throttle_prefills` 在突发批 `F2`（`N=8`）单变量提速 **`+3.43%`**（`4.174→4.317 c/s`），但持续流式仅 `N=4` 小涨 `+0.62%`（`7,063→7,107`）、`N>=8` 持平/反降（`7,033/6,991`），须按突发批与持续流式分开选档。
   - **多模态占位符置前导致 `0%` Prefix Cache**：若模板把 `<|audio_pad|>`（`130` tokens）或图像占位符放在固定长指令（`622` tokens）之前，生产唯一请求在第 4 token 处即断掉前缀哈希（真实命中 `0%`，而重复集开 `pc=1` 会制造 `59.5%–67%` 虚高假增益）；压测须强制 `enable_prefix_caching=False`（`pc=0`），设计新模板时应将固定系统指令前置。
7. **零运行时开销离线 Per-Expert GPTQ-v2 MXFP4 接入与高精度备选档（`单变量` 实证）**
   - 全量细粒度评测暴露在线 RTN MXFP4 掉点时，将离线 **Per-Expert Empirical-Bayes Shrunk-Hessian Block-32 Cholesky GPTQ-v2 MXFP4**（多语种+声学事件 9.6K 激活校准、各层成对 `w13` MSE 降 `-87% ~ -92%`，算法谱系与 AWQ/`QuaRot` 对照详见 [Blackwell 精度与量化护栏](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)）加载期直接喂入原生 `Marlin MXFP4 W4A8-FP8`，推理期 **`0.0%`** 运行时开销：同 `4.12 c/s` 下高难多人 400 即升 `+4.50 pp`、金丝雀 `+3.26 pp`、方言 `cnt +2.33 pp`；再叠 `BF16 LMHead`（`4.02 c/s`, `97.6%` 吞吐，较 Full FP8 `TP=2` + BF16 KV 快 `4.62×` / + FP8 KV 快 `2.50×`）即全量 5 套件追平原生 BF16。
   - 若业务允许再让出 `-13.8%` 吞吐（`3.55 c/s`），可将离线 Per-Expert GPTQ-v2 对称 `INT4-g32`（`uint4b8` + BF16 g32 尺度，走同款 `Marlin W4A8-FP8`）与 `BF16 Attn/LMHead` 作为**联合高精备选档**（全量多套件反超 Full FP8 `TP=2`，具体联合指标留 L4 案例）。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **低并发或自由文本开放对话场景用静态跨请求 N-gram 表**：静态表收益依赖协议骨架（固定键名/格式/高频短语）与重复实体；开放式发散创作的命中率极低，此时高并发投机验证步只会平白增加计算负担。
- **用通用 `ops.scaled_fp8_quant` 强替 `marlin_quant_input`**：速度无增益（持平），且因 `min_scale`/舍入细节差异导致音频定位指标暴跌 **`-7.0 pp`（精度 FAIL）**。
- **单卡 32 GiB 上保首尾层（`First4+Last4` / `Last12`）MoE 为 FP8 混精**：`Last12 FP8` 仅把方言 `dur` 微升至 `76.28%`，却因 FP8 权重翻倍挤 KV + 增读带宽令单卡吞吐暴跌 **`-26.6%`**（`3.94 → 2.89 c/s`），全面劣于零开销 GPTQ-v2 MXFP4（`4.02 c/s`, `77.21%`）；`group_size=32` 通道缩放 AWQ 无收益机制见 [Blackwell 精度与量化护栏](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)。

### 负优化与副作用（Regression / Pitfalls）
- **RTX 5090 32 GiB 上盲切真 `NVFP4 W4A4`（`CUTLASS` / `Humming`）或 `B12X` / `Marlin NVFP4 W4A16`**：相对 `Marlin MXFP4 W4A8-FP8`，真 `NVFP4 W4A4` **反慢 `12%–18%`**（投机档 `F2 -17.3% / ST -18.1%`），解锁后的 `B12X NVFP4 W4A4` 慢 `~32%`、`B12X NVFP4 W4A8-MX` 慢 `~51%`、`B12X MXFP4 W4A8-MX` 慢 `24%–34%`、`Marlin NVFP4 W4A16` 慢 `~22%` 且方言精度无一优于 `Marlin MXFP4 W4A8-FP8`。根因：Decode 卡 GDDR7 带宽非 FP4 算力，NVFP4 group-16 scale 比 MXFP4 group-32 翻倍致权重反胖 **`+0.85 GiB`** 挤掉 **`40k–60k` KV tokens**。关联实证：[2026-12-28 消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) · [2027-01-02 全量 GPTQ-v2 复盘](../../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md)。
- **单卡 `TP=1` 上退回 `BF16 KV` 或切 `FP8/INT8 per-token-head KV`**：吞吐暴跌 **`-36% ~ -62%`**（`1.86–3.25` vs `5.08 c/s`）而方言仍卡 `74.4%–74.9%`，证明瓶颈不在默认 `FP8 E4M3 KV`。
- **对数型 `MXFP4` 叠 `QuaRot` 或无旋转域 GPTQ 的 `QuaRot + RTN INT4`**：前者方言掉 `-4.18 ~ -8.37 pp`，后者因折叠 `2,400×` LN 放大 `w13` 激活输出误差 `1.8×–2.2×` 导致混语/多人掉点（仅旋转域 GPTQ-v2 可消除，详见 [Blackwell 精度与量化护栏](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)）。
- **vLLM 0.32 `sm_120` 未成熟 4-bit / 分块后端报错**：`FLASHINFER_CUTLASS` Ninja 编译失败；在线 `nvfp4_per_token` 仅支持非消费级数据中心架构；`fp8_per_block` 触发 DeepGEMM CUDA error 719；`mxfp4` Linear 遇维度非 32 倍数（如 `4304`）报错（`B12X` 慢 `24%–51%` 见上条）。
- **高并发下盲目拉大投机深度 `K>=3` 或关闭句内历史（`cross_only`）**：`K=5` 相对无投机反慢 **`1.55×`**；`C=256` 下 `K=3` 产出仅 `+11.8%`（`1.987→2.221`）但验证计算 `+33%`，满载 `ST` 反低于 `K=2`；关闭句内历史仅查跨请求表反慢 **`-2.96%`**（`6,854` vs `7,063`）。
- **开启 vLLM 0.32 `enable_adaptive_verification=True`（`K_max=4`）**：峰值 `ST` 虽达 `9,207 tok/s`，但多次精度验收连续 `word_bag_f1 FAIL`（`-3.4 ~ -3.9 pp`），不可上线。
- **放宽 Marlin 归约精度或调小 `block_size_m`**：`use_fp32_reduce=False` 与 `use_atomic_add=True` 均导致精度 FAIL（含长复读截断）且更慢；`bm ∈ {16, 32, 48}` 全线慢于默认 `64`（`6,300–6,567` vs `6,717`）。
- **在 32 GiB 卡开 `FULL_AND_PIECEWISE` CUDA Graph 或 `PassConfig` 全融合**：前者额外吃 `1.5–2 GiB` KV 显存且反慢 **`-2.32%`**（`6,899` vs `7,063`）；后者既降速（`6,800–6,982`）又致精度 `word_bag_f1 FAIL`。
- **静态 KV + `FULL_DECODE_ONLY` CUDA Graph 推理下误开 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（`单变量`）**：与变长高水位训练（需开以消碎片重试）截然相反，静态内存池 + CUDA Graph 推理服务中启用该开关会干扰固定内存池虚拟段映射，实测同卡 `F2` 反慢 `-2.35%`（`3.829→3.739 c/s`）、8 卡满载长稳反慢 **`-4.09%`**（`6,780→6,503 tok/s`），推理启动脚本必须显式 `unset`。
- **逼近 32 GiB 物理极限或超配并发**：`mem>=0.978` / `ws=32MB` 触发图捕获 OOM；~236k KV 下硬拉 `C=272` 因 KV 抢占反跌 **`-3.7%`**（`6,910` vs `7,175`）。

## 关键配置与落地要点
1. **核心稳定组合起步值（32 GiB RTX 5090）**：`TP=1`、`VLLM_MARLIN_INPUT_DTYPE=fp8`、保 `use_fp32_reduce=True` / `use_atomic_add=False` / `bm=64`、`kv_cache_dtype=fp8_e4m3` + `block_size=64`、`mem=0.960–0.962`、`ws=64MB`、`C=256`、`FULL_DECODE_ONLY` 密集档位、`VLLM_USE_FUSED_MOE_GROUPED_TOPK=0`、`OMP_NUM_THREADS=1`、`unset PYTORCH_CUDA_ALLOC_CONF`（或移除 `expandable_segments`）。
2. **外置投机表部署与平滑降级**：将静态 N-gram `.pt` 表外置随模型权重存放（不塞进代码仓），构表脚本硬断言 `train_ids ∩ eval_ids == ∅`；缺失表文件时自动平滑降级为纯非投机底座。
3. **继续突破屋顶线的方向**：当 2 代 Trace 证实主干 MoE/Attention 已达 80–90% 带宽且零训练 N-gram `K=2` 已打满至 `~2.0 tok/step` 时，纯推理工程剩余空间仅余 `1%–3%`；进一步大跨步提速需冻结主干蒸馏轻量 1 层 MTP / EAGLE Draft Head（将单步产出推向 `3.0–3.6 tok/step`）。

## 验证方式与观测指标（How to verify）
- **必看指标**：严格 `pc=0` + 预热后的 `F2` 固定批、`ALL` 持续流式与去尾 `ST` 吞吐、`TPOT`、KV 峰值水位与抢占次数、投机逐位接收率（`Pos 1..K`），以及**多轮（`>= 5` 次）官方多维度精度门禁全 PASS**。
- **Profiler 证据**：CUDA Trace 核对 `Marlin MoE` 与 `FlashInfer XQA` 是否跑至 75–90% GDDR7 带宽、`cuBLAS BF16 GEMM` 占比降至 `< 0.5%`、48 层 `act_and_mul` 独立核消失且无 GPU 长气泡。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA RTX 5090 硬件约束档案](../hardware/nvidia-5090.md) · [Intel x86_64 Family 6 Model 173 档案](../hardware/cpu-x86-intel-f6m173.md)
- 关联 L0 排查树：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) · [Host CPU/内存/NUMA/OS 排查树](../../playbooks/host-os-triage.md)
- 关联技术页：[Blackwell 精度路径选择、VLM 量化离群保护与无损 BF16 优化](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [语音解码常驻的启动检查、缓存边界与批次稳定性](resident-decoding-and-batch-stability.md) · [Ascend 910B/910C PD 全图捕获与投机](npu-ascend-vllm-pd-decode-graph-and-hccs.md)
- 完整正向与反例实证：[RTX 5090 30B-A3B 纯音频 MoE 全量 2,249 条 GPTQ-v2 MXFP4 与 QuaRot/B12X 复盘](../../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md) · [RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md)
