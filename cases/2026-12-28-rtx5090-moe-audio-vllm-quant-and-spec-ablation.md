---
title: "RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融：4-bit 量化选型、单核融合、零训练双路 N-gram 无损投机与 14 类边界复盘"
domain: inference
granularity: L4
accelerator: gpu
chip: [5090, x86, intel-f6m173]
interconnect: [single-card, pcie, numa]
bottleneck: [memory-bw, memory-cap, launch-bound, comm, compute]
model_arch: [moe, audio]
hardware: "4 节点 × 8× NVIDIA RTX 5090（32 GiB GDDR7 / 31.36 GiB 净可用，1,792 GB/s 峰值带宽，575W TDP，全 PIX PCIe 无 NVLink）+ Intel x86_64 264-vCPU 6-NUMA 宿主机"
stack: "vLLM 0.32.0 + FlashInfer 0.7.6 + CUDA 13.0 + PyTorch 2.x + Triton（单卡纯 DP；对照初始 BF16 TP=4 / 8-bit TP=2）"
os_env: "Linux x86_64 / 每卡 11 物理核零重叠绑核 / 每卡独立本地 NVMe JIT 编译缓存"
workload: "30B-A3B 多模态纯音频理解 MoE（48 层 128 选 8、32 层音频编码器，BF16 权重 59.08 GiB）；10.00s 音频 ~752–770 输入（130 音频占位在前 + 622 固定英文指令在后）→ ~1,594–1,851 输出单行结构化 JSON；temperature=0.0，enable_prefix_caching=False，C=128→256"
outcome: success
status: verified
updated: 2026-12-28
tags: [5090, sm_120, moe, audio, vllm, mxfp4, nvfp4, marlin, fp8-kv, fp8-lm-head, triton-fusion, speculative-decoding, ngram, cuda-graph, expandable-segments, no-gain]
sources: []
---

# RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融：4-bit 量化选型、单核融合、零训练双路 N-gram 无损投机与 14 类边界复盘

## 背景与优化目标
- **模型与负载画像**：30B-A3B 多模态纯音频理解 MoE（总参 ~30.5B，单 token 激活 ~3B，48 层 MoE **128 选 8**，32 层音频编码器，BF16 权重 `59.08 GiB`；纯音频任务通过 `limit_mm_per_prompt={"image":0,"video":0}` 跳过未用视觉塔，占 `0 GiB`）。单条 10.00s 音频总输入 `~752–770` tokens（`130` 音频占位 token 在前 + `622` 固定英文指令在后），输出 `~1,594–1,851` tokens 单行结构化 JSON（6 键多说话人转写/时间戳/音效/声学描述），长度方差达 `6×`（`637–3,908` tokens）。
- **严格评测与压测口径**：
  - **精度红线**：64 条官方多维度精度对齐基准（15 项指标含语音/音效边界 IoU、词袋 F1、说话人数准确率与 100% JSON/Schema 合法、`0` 长度截断；`temperature=0.0`、`max_model_len >= 10240`、`max_tokens=8192`），关键候选均要求多轮复跑通过防小样本单次波动误判。
  - **性能口径**：严格关闭前缀缓存（`enable_prefix_caching=False`, `pc=0`），执行强制预热（16 并发 + 2 串行），8 卡每卡 11 物理核零重叠绑核并隔离本地 NVMe Triton/Inductor/FlashInfer 编译缓存；同步报告 **192 条固定批（`F2` 口径）**、**持续流式全窗口（`ALL`）** 与 **去尾满队列稳态（`ST128` / `ST384`）**。
- **优化目标**：在 32 GiB RTX 5090（全 `PIX` 无 NVLink）上，从 BF16 `TP=4`（`0.320 clips/s/GPU`）经交接初版 `F2`（`2.485 clips/s/GPU` / `3,962 tok/s/GPU`）持续向硬件物理极限压榨，零重训主干模型且 100% 守住官方多维精度红线。

## 瓶颈诊断证据
1. **初代基线 Profile（`F2` 配置 `C=128`, `torch.profiler` 20 步）**：
   - `B=128` 稳态 GPU Busy 达 `93.6%`，`100% FULL CUDA Graph` 命中（步间 CPU 气泡仅 `0.1–0.3 ms`），非 Launch-bound；单步 GPU 耗时 `15.99 → 18.5 ms`。
   - **主瓶颈 1（Decode GDDR7 带宽受限）**：`Marlin W4A16` MoE 占 **`55.9%`**（`8.67 ms`，`15.4 GB / 8.67 ms ≈ 1,776 GB/s`，逼近 RTX 5090 `1,792 GB/s` 物理带宽墙）；`FlashInfer XQA` FP8 KV Attention 占 **`20.6%+`**（`3.19 → 5.5 ms`）；Dense FP8 Linear 占 `11.3%`（`1.75 ms`）；LMHead BF16 占 `3.5%`（`0.405 ms`）。
   - **主瓶颈 2（显存容量暗墙 + 静态批长尾 + 前缀缓存结构性失效）**：
     - 192 条固定批实测 `t=35..64 s`（占总墙钟 **`46.8%`**）处于 `B=110→1` 线性排空尾拖；
     - 模板把 `130` 音频占位 token 放在 `622` 固定英文指令**之前**，导致生产唯一音频在第 4 token 处即断掉 Prefix Cache（真实命中率 `0%`），重复集开启 `pc=1` 测出的高吞吐属评测假象；
     - `mem=0.93` 下 KV 仅分到 `7.82 GiB`（`170,896` tokens），`C=128` 即触发 `99.6%` 满水位抢占，且仍有 `1.46 GiB` 显存白白闲置。
2. **二代 Roofline Profile（升级底座 + `FP8 LMHead` + 无损投机 `K=2`, `C=256`, 16.7 MB CUDA Trace，Wall `6,227 ms`，GPU Busy `84.5%` / Idle `15.5%`）**：
   - **Marlin W4A8-FP8 MoE（`w1+w2`）**：`2,153.2 ms`（**`40.93%`**），Decode 达 **85–90% GDDR7 带宽**，Prefill 达 **90%+ FP8 算力**；
   - **FlashInfer Attention**：`1,586.0 ms`（**`30.22%`**：`kernel_mha` `25.48%` 达 **75–81% GDDR7 带宽** + `BatchPrefill` `4.66%`）；
   - **CUTLASS FP8 Linear + FP8 LMHead**：`957.0 ms`（**`18.19%`**），SM120 FP8 Tensor Core 接近饱和；
   - **Quant + Norms + Act**：`343.0 ms`（**`6.51%`**），其中 48 层 `act_and_mul(SiLU)` + 动态 FP8 量化之间的 BF16 显存往返约占 `~120 ms`（随后被单遍 Triton 融合核消除）；
   - **MoE Routing + `moe_sum_vec`**：`129.0 ms`（**`2.44%`**，`VLLM_USE_FUSED_MOE_GROUPED_TOPK=0` 令 128 选 8 路由降 `-16%`）；
   - **cuBLAS BF16 GEMM**：从 `4.42%` 压降至 **`0.20%`**（`10.7 ms`，降低 **`22.1×`**），验证在线 FP8 LMHead 已彻底消除大词表 BF16 瓶颈，同时确认零训练纯推理已逼近硬件 Roofline，及时止损不再盲卷手写 GEMM 内核。

## 分步消融与收益记录（18 项正向优化全链路归因）
> 严格区分 `单变量`、`Profiler实证` 与 `联合改动`：仅单变量/Profiler 实证结论升格进 `wiki/`，多开关联合改动仅留本 L4 案例；所有加速比均显式写明对比分母。

### 表 A：跨阶段主线演进（BF16 `A1` → 交接 `F2` → 非投机底座 → 投机主力 → 单核融合 → 8 卡满载长稳）

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏参数/思路） | `F2` 固定批 (`c/s` / `tok/s`) | 持续流式 `ALL` / 稳态 `ST` (`tok/s` / `TPOT`) | 副作用（显存/精度/截断） | 结论 |
| :--- | :--- | :--- | :--- | ---: | ---: | :--- | :--- |
| Step 0 (`A1`) | BF16 全精度基线（L1） | 基线 | `TP=4` PCIe，64 条精度集（均长 `11.39s` / 输出 `~1,851 tok`） | `0.320` / `592` (`3.126 gpu_s/clip`) | — | 官方精度参考线（`100%` JSON, `0` 截断） | 基线 |
| Step 1 (`E5/E6`) | 8-bit 量化降 `TP=2`（L1/L3） | `单变量` | FP8 / INT8 W8A16 MoE + BF16 KV，`TP=2` PCIe（同 64 条集） | `0.593` / `1,089`（相对 `A1` `1.85×`） | — | ~30 GiB 仍装不进单卡，被 PCIe AllReduce 锁死 | 确立必须压进 `TP=1` |
| Step 2 (`B2`) | MXFP4 W4A16 进单卡 `TP=1` + CG（L1/L2/L3） | `联合改动`（CG 项见 `D1` 单变量） | Marlin MXFP4 MoE（59→14.34 GiB）+ BF16 KV + CUDA Graph `bs=32`（同 64 条集） | `1.025` / `1,916`（相对 `A1` `3.20×`；较关 CG `D1` `0.222 c/s` 快 **`4.62×`**） | — | BF16 KV 仅 ~82k tok，扩 `bs=64`（`E1`）因抢占反退至 `0.846 c/s` | 首次单卡纯 DP 跑通 |
| Step 3 (`F1/F2`) | 交接初版 `FP8 KV + FP8 Lin + async_scheduling`（L2/L3） | `联合改动` | `FP8 E4M3 KV` + Backbone `fp8_per_channel`（保 `audio_tower` BF16 省 `0.85 GiB`）+ `C=128, mem=0.93, pc=0`；`F1` 64 条集 / `F2` 严格 10.00s | `F1`: `2.016` / `3,782`（相对 `A1` `6.30×`）；**`F2`: `2.485` / `3,962`**（10s 口径 `~7.7×`） | 同机洁净复测 `W1_00`: `F2 2.696 / 4,271`、`ALL 4,587`、`ST128 5,069` | KV 增至 ~171k tok；官方 64 条 PASS；8 卡无 OOM | 交接验收基线 |
| Step 4 (`W13_01` / `NOSPEC`) | 纯非投机底座全面升级（L2/L3） | `联合改动`（LMHead/expseg 见表 B 单变量） | `VLLM_MARLIN_INPUT_DTYPE=fp8`（W4A8-FP8，`fp32_reduce=True, bm=64`）+ 在线 `FP8 per-channel LMHead`（省 `297 MiB`）+ 保护 `audio_tower/embed/*mlp.gate` BF16 + `block_size=64`（~236k KV）+ `FULL_DECODE_ONLY` 密集 CG `496..912 step 16` + `C=256, mem=0.962` + `OMP=1, V1_MP=0, GROUPED_TOPK=0, stream_interval=32, ws=64MB` + `unset expandable_segments` | **`2.984–3.009`** / **`4,758–4,788`**（相对交接 `F2` **`+20.1%–+21.1%`**；相对 `W1_00` `+11.6%`） | **`ALL 5,151–5,182`** (`3.258 c/s`, 相对 `W1_00` `+13.0%`) / **`ST128 6,579–6,617`** (`+29.8%–+30.5%`, `TPOT 25.48–25.93 ms`) | JSON/Schema `100%/100%`，`0` 截断；无投机表时自动平滑降级 | 保留（非投机底座） |
| Step 5 (`SPEC`) | 零训练 GPU 跨请求 + 句内双路 N-gram 无损投机 `K=2`（L2） | **`单变量`**（相对 Step 4 `NOSPEC`） | 单核 Triton（`~9.5 us`）查表：联合句内历史 `n=2..5`（修正匹配偏移 `s1=score-1; draft_start=best_pos+best_n`，单独追回 `+5%–+8%`）与 `39 MiB` 零泄露静态表（3,068 条与评测集硬断言零重合输出 / 445.8 万 tok，`n=1..6`），`K=2` | **`4.277` / `6,775`**（相对 `NOSPEC` **`+43.3%`**；相对交接 `F2` **`+72.1%`**） | **`ALL 7,085`** (`4.441 c/s`, 相对 `NOSPEC` **`+36.7%`**) / **`ST128 8,832`** (`+34.2%`, `TPOT 19.63 ms` `-23.0%`) | `T=0` 数学 100% 无损；官方 64 条累计 **`12/12 PASS`**（分支双次 15/15 PASS，`26.5–26.8s`，`0` 截断） | 保留（生产默认主力） |
| Step 6 (`W16_02`) | 单遍 Triton 融合 `SiLU-and-Mul + 动态 FP8 量化`（L3） | **`单变量`**（相对 Step 5） | 消除 48 层 MoE `act_and_mul` 后 BF16 显存回写与重读（微基准 `17.5 us`, `1,514 GB/s`, `cos=1.000000`, `max_scale_rel=0.000000`） | `4.239` / `6,782`（同 `F2` 口径相对交接 `F2` `+70.6%`） | **`ALL 7,175`**（**`4.518 c/s`**，相对 Step 5 **`+1.3%`**；同 `ALL` 口径相对 `W1_00 4,587` **`+56.4%`**；跨协议相对固定批交接 `F2` `+81.8%`）/ `ST128 8,697` (`TPOT 19.48 ms`) | 官方 64 条 **`5/5 PASS`**（家族累计 **`14/14 PASS`**） | 保留（精度铁稳最强版） |
| Step 7 (`SOAK8`) | 整机 8 卡 5,888 条满载长稳验证（L1/Host） | 整机验证 | 8×RTX 5090 纯 DP × 736 条 = 5,888 条，每卡 11 物理核零重叠绑核 + 独立 NVMe JIT 缓存 + Step 6 配方 + `unset expandable_segments` | 8 卡均值 **`4.149 c/s`** | 8 卡均值 **`ALL736 = 7,127 tok/s`（整机 `57,016 tok/s`）** / **`ST384 = 7,405 tok/s`**（单卡峰值 `7,558`） | **`0 / 5,888` 截断**，满载温度 `71–74°C` | 生产长稳验收通过 |

### 表 B：单变量专项消融明细（含 LMHead、分配器反转与 Wave 18 微调赢家）

| 编号 | 单变量优化项（粒度） | 归因类型 | 对比基线与实测变化（显式分母） | 精度与边界说明 |
| :--- | :--- | :--- | :--- | :--- |
| S1 | **152k 大词表在线 `FP8 per-channel LMHead`（L3）** | `单变量` + `Profiler实证` | 微基准 `1.78×` 提速；释显存 **`297 MiB`**（+6k KV）；2 代 Profile 中 cuBLAS BF16 GEMM 占比由 `4.42% → 0.20%`（降 `22.1×`） | 权重余弦 `0.9993`；在 Step 5/6 下累计 `14/14 PASS` |
| S2 | **显式关闭 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`（L2/System）** | `单变量` | 同卡 A/B（`W15_01` OFF vs `W15_02` ON）：`F2 3.829` vs `3.739 c/s`（开启反慢 `-2.35%`，关闭追回 **`+2.41%`**）；8 卡满载长稳 `6,780` vs `6,503 tok/s`（开启反慢 **`-4.09%`**） | 与变长高水位训练场景相反，静态 KV + CUDA Graph 推理必 `unset` |
| S3 | **持续流式常驻队列（Bounded Semaphore）替代固定批（L1/L2）** | `单变量`（同配置对照） | 同配置 Step 5：192 条固定批 `F2 4.277 c/s`（`6,775 tok/s`）→ 持续流式 `ALL 4.441 c/s`（`+3.8%`；跨阶段 `W1_00/Step 4` 含短尾 `ALL` 增 `+3.8%–+8.9%`）/ 满队列稳态 `ST128 8,832 tok/s (~5.54 eqC/s)`（消尾拖相对固定批 `F2` 净增 **`+30.4%`**；跨阶段 `W1_00/Step 4` 为 `+18.7%–+39.1%`） | 零精度影响；固定批长尾在 6× 长度方差下吞噬高达 `46.8%` 墙钟 |
| S4 | **多模态编码器开启 CUDA Graph（`cudagraph_mm_encoder=True`，L2）** | `单变量`（`W18_07 vs W18_01`） | 相对同批基线 `W18_01`（`F2 4.174 / ALL 7,063 / TPOT 19.73 ms`）：`ALL 7,138`（**`+1.06%`**）、`F2 4.224`（`+1.20%`）、`TPOT 19.41 ms`（`-1.62%`） | 纯图执行，0 精度风险 |
| S5 | **双路投机句内 `n>=3` 优先于静态表（L2/L3）** | `单变量`（`W18_17 vs W18_01`） | 相对 `W18_01`（`ALL 7,063`）：`ALL 7,149`（`4.506 c/s`，**`+1.22%`**） | `T=0` 数学无损，0 精度风险 |
| S6 | **单卡 Prefill 合并调度补丁（解锁 `EngineCore._should_throttle_prefills`，L2）** | `单变量`（`W18_02/03 vs W18_01`） | 突发批 `F2`（`N=8`）：`4.174 → 4.317 c/s`（**`+3.43%`**）；持续流式仅 `N=4` 小涨 `7,063 → 7,107`（`+0.62%`），`N>=8` 在流式持平/反降（`7,033 / 6,991`） | 官方 64 条 PASS；分突发批与持续流式两档选型 |
| S7 | **仅量化音频编码器 FFN、保留 BF16 Audio Attn 与 Embed（`C=288`, L3）** | `单变量`（`W18_21 vs W18_01`） | 相对 `W18_01`（`ALL 7,063 / ST 8,826`）：`ALL 7,164`（**`+1.43%`**）、`ST128 8,854`（`+0.32%`） | 对比全压音频塔+INT8 Embed（`~8/10 PASS` 偶发声学边界擦边），本项 `2/2 PASS`（暂标候选待补多轮复验） |

### 表 C：零泄露投机表在未见 64 条基准上的逐位接收率与跨语种鲁棒性

| 投机长度 `K` | 平均每步产出 (`tok/step`) | 总体草稿接收率 | 逐位累计命中率 (`Pos 1 → K`) | 单步命中数分布 (`0 / 1 / 2 / ...`) | 高并发 `C=256` 决策 |
| :--- | ---: | ---: | :--- | :--- | :--- |
| `K=1` | `1.626` | `62.6%` | `62.6%` | `37.4% / 62.6%` | 偏保守 |
| **`K=2`（主力）** | **`1.987`** | **`49.4%`** | **`60.1% → 38.6%`** | **`39.9% / 21.5% / 38.6%`** | **验证计算量与产出帕累托最优** |
| `K=3` | `2.221` | `40.7%` | `58.2% → 36.7% → 27.4%` | `41.8% / 21.5% / 9.3% / 27.4%` | 产出仅 `+11.8%` 但验证计算 `+33%`，满载 `ST` 反略低 |
| `K=4` | `2.379` | `34.5%` | `57.3% → 35.2% → 25.9% → 19.6%` | `42.7% / 22.1% / 9.3% / 6.3% / 19.6%` | 后两位收益过低，大并发不划算 |

- **跨语种分布偏移验证**：仅用纯中文音频（`N=165`, 0 英文）构表测多语未见基准仍达 `1.830 tok/step`；去掉全部英文语料（`N=619`）达 `1.896` vs 全语种 `1.916`（仅降 **`-1.0%`**，即 `-0.020 tok/step`），因为结构化 JSON 键名与标点骨架跨语种共享，对生产域偏移具备强鲁棒性。

## 尝试但无收益 / 失败回滚记录（全部 14 类 No-Gain & Reverted Boundaries）

| # | 尝试的优化项 | 结果 | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- | :--- |
| N1 | **真 NVFP4 W4A4（`CUTLASS` / `Humming`）** | `reverted` | 相对 `Marlin MXFP4 W4A8-FP8`（`F2 ~4.28 / ST ~8,832`）**反慢 `12%–18%`**（投机档 `F2 ~3.54` `-17.3%`, `ST ~7,231` `-18.1%`）；Humming 精度 `13/13` 可 PASS | Decode 瓶颈是 GDDR7 带宽而非 FP4 算力；NVFP4 需每 16 权重 1 个 scale（较 MXFP4 每 32 个翻倍），权重反胖 **`+0.85 GiB`**，在 32 GiB 卡上挤掉 **`40k–60k` KV tokens** 迫使并发跌至 `C=192–224`，再叠每步动态块量化开销 | [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) · [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) |
| N2 | **vLLM 0.32 `sm_120` 其他 4-bit / 分块量化路径（`B12X` / `FLASHINFER_CUTLASS` / 在线 `nvfp4_per_token` / `fp8_per_block` / `mxfp4` Linear）** | `failed` / `reverted` | `B12X` MXFP4 比 Marlin W4A8-FP8 **慢 `24%–31%`**；其余分别触发 Ninja 编译失败、非消费级数据中心架构专属报错、DeepGEMM CUDA error 719、维数 `4304` 不可被 `32` 整除报错 | vLLM 0.32 在消费级 `sm_120` 上 4-bit 算子适配尚不完整，仅 `Marlin MXFP4 MoE` + `fp8_per_channel` Linear 稳定成熟 | [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) · [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N3 | **48 层小样本离线静态 FP8 KV Scale 校准** | `reverted` | 速度持平，但官方精度门禁 **`11/14 FAIL`**（词袋 F1 普跌 `-3.2 ~ -4.3 pp`） | 模型前 12 层正常 Value 激活峰值极低（`v_amax = 0.096–0.49`），小样本静态 `amax` 算出极小 scale（如 `0.000225`），遇到长音频离群激活时剧烈截断；默认无截断 `scale=1.0` 明显更稳 | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| N4 | **`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`** | `reverted` | 同卡 A/B `F2 -2.35%`（`3.829→3.739`）；8 卡满载长稳 **`-4.09%`**（`6,780→6,503 tok/s`） | 与 `FULL_DECODE_ONLY` CUDA Graph 固定内存池虚拟段映射冲突，拖慢每步 TPOT；与变长高水位训练场景正好相反，必须显式 `unset` | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) · [host-os-triage.md](../playbooks/host-os-triage.md) |
| N5 | **vLLM 0.32 `enable_adaptive_verification=True`（置信度门控自适应投机 `K_max=4`）** | `reverted` | `ST` 峰值可达 `9,207 tok/s`，但多次精度复跑连续 **`word_bag_f1 FAIL`（`-3.4 ~ -3.9 pp`）** | 当前版本自适应验证截断路径在高并发下存在精度隐患；固定 `K=2` 已 14/14 PASS | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N6 | **高并发大投机步长 `K=3/4/5` 与仅用跨请求表关闭句内历史（`cross_only`）** | `reverted` | `K=5`（`D3`）比无投机 `B1` **反慢 `1.55×`**（`1.031` vs `0.664 s/clip`）；`K=3` 满载 `ST` 反低于 `K=2`；关闭句内历史相对 `W18_01` **反慢 `-2.96%`**（`6,854` vs `7,063`） | 高并发验证步放大有效 batch 导致 MoE 激活专家暴增进入算力区，`K=2` 为帕累托甜点；句内重复实体（说话人/时间戳）实打实贡献 `+3%` | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N7 | **Marlin `use_fp32_reduce=False` / `use_atomic_add=True` / `block_size_m ∈ {16, 32, 48}`** | `reverted` | 前两者**精度 FAIL**（含 8192 复读循环）且更慢；小 `bm` 全线慢于默认 `64`（`6,300–6,567` vs `6,717`） | 降低 MoE 归约累加精度导致数值漂移；高并发 `C=256` 需 `bm=64` 填满 Tensor Core | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) |
| N8 | **Linear `fp8_per_tensor` 与 `NVFP4 / TurboQuant / fp8_e5m2` KV Cache** | `failed` | 全部**精度 FAIL**（`fp8_per_tensor` 声学定位与 JSON 失格且几乎无提速；NVFP4 KV 3/3 崩） | 线性层通道动态范围大须 `fp8_per_channel`；长音频跨段注意力对 KV 尾数精度敏感，须保留 `fp8_e4m3` | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) |
| N9 | **`FULL_AND_PIECEWISE` CUDA Graph（含紧上限 `1024`）** | `reverted` | 相对 `W18_01`（`FULL_DECODE_ONLY`）**反慢 `-2.32%`**（`6,899` vs `7,063`），大尺寸额外多占 `1.5–2 GiB` KV | 32 GiB 卡显存稀缺，分段图吃掉 KV 并发带来的损失大于消除少量混合 Prefill 气泡的收益 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N10 | **vLLM `PassConfig` 全融合（`fuse_norm/act/attn/qk_norm_rope_kv`, `1024`）** | `reverted` | 吞吐反降（`6,800–6,982` vs `7,063`）且**精度 `word_bag_f1 FAIL`** | Inductor 融合重写路径在 `sm_120` + Marlin 组合下既损性能又引入数值漂移 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N11 | **用通用 `ops.scaled_fp8_quant` 替换 `marlin_quant_input`** | `reverted` | 速度持平，但官方精度 **`sound_pos_iou FAIL`（`-7.0 pp`）** | `min_scale` 与舍入细节差异引起声学时间边界漂移 | [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |
| N12 | **Attention 切换（`use_prefill_query_quantization` / `disable_flashinfer_q_quantization` / `use_trtllm_attention=False` / `FLASH_ATTN` / `use_inductor_graph_partition`）** | `failed` / `reverted` | 前两者相对 `W18_01` 分别慢 `-3.2%` / `-2.1%`；关 `trtllm_attention` 暴跌 **`-60%`**；后两者初始化直接报错 | `sm_120` 上 FlashInfer 默认 XQA 路径已是当前最优 | [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) |
| N13 | **RTX 5090 PCIe `TP=2/4` 与 `--enforce-eager` 关 CUDA Graph** | `reverted` | 同 64 条集 8-bit `TP=2`（`0.593 c/s`, `1.686 s/clip`）→ 单卡 MXFP4 DP `B2`（`1.025 c/s`, `1.73×`）/ `F1`（`2.016 c/s`, `3.40×`），跨至 10s `F2`（`2.485 c/s`, `0.402 s/clip`）为联合 **`4.19×`**（含 4-bit/FP8 KV 与去 PCIe AllReduce）；单变量关 CG（`D1`）比开 CG（`B2`）慢 **`4.62×`** | 消费级 Blackwell 无 NVLink，PCIe AllReduce 锁死扩展；关图暴露全部单步 Launch 开销 | [nvidia-5090.md](../wiki/hardware/nvidia-5090.md) |
| N14 | **激进显存水位（`mem>=0.978` / `ws=32MB` / `C=272` 越界 / `max_model_len=8192`）与过度压缩敏感前端（全压 `audio_tower` + INT8 Embed）** | `failed` / `reverted` | `mem>=0.978` 与 `ws=32MB` 触发图捕获 OOM；~236k KV 下硬拉 `C=272` 因抢占反跌 **`-3.7%`**（`6,910` vs `7,175`）；`len=8192` 致长样本截断；全压音频塔+INT8 Embed 虽峰值 `9,183–9,261 ST` 但精度仅 `~8/10 PASS` | 32 GiB 卡必须留足图捕获与 KV 安全水位（甜点 `mem=0.960–0.962, ws=64MB, C=256, len>=10240`）；多模态音频编码器注意力与词嵌入对量化敏感，不可为 `1%–4%` 牺牲精度稳定性 | [gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [gpu-blackwell-vllm-moe-quant-and-spec-decode.md](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：复用并增量更新 [NVIDIA RTX 5090 硬件约束档案](../wiki/hardware/nvidia-5090.md)（补 `sm_120` vLLM 0.32 4-bit MoE 矩阵、`MXFP4 W4A8-FP8` vs `NVFP4 W4A4`、`expandable_segments` 与 PCIe `TP=2/4` vs 单卡 DP 实证）及 [Intel x86_64 Family 6 Model 173 档案](../wiki/hardware/cpu-x86-intel-f6m173.md)（8×5090 单卡 DP 多进程物理核零重叠绑核 + 独立 NVMe JIT 缓存），未新建重复硬件卡。
- **正向可复用规律**：新建 L2 技术页 [Blackwell 消费卡上 vLLM MoE 量化选型、单核融合与零训练双路 N-gram 无损投机](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md)（同时收拢 5090 持续流式队列消尾拖、单卡 Prefill 合并分界、占位符置前 `0%` Prefix Cache 陷阱及 `expandable_segments:True` 推理负优化边界），并增量合并进 [Blackwell 精度路径选择与量化护栏](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)（音频多模态三件套 BF16 护栏、大词表 `FP8 LMHead` 与 48 层小样本静态 KV 校准回滚）。
- **边界校准与反例**：全部 14 类 `no-gain` / `reverted` / `failed` 边界已分别反哺至上述技术页「何时别用与无收益场景」与硬件档案卡。
- **L0 排查树更新**：已同步反哺 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)（5090 NVFP4 W4A4 反慢于 MXFP4、小样本静态 FP8 KV Scale 校准截断离群值、多模态占位符置前 0% Prefix Cache、小样本精度门禁单跑假象）与 [Host CPU/内存/NUMA/OS 排查树](../playbooks/host-os-triage.md)（CUDA Graph 推理下 `expandable_segments:True` 反慢与 8 卡共享 JIT 缓存争抢）。
- **已过滤噪音项**：本次收割已剔除业务仓库代码交付脚本、集群占卡脚本、模型/数据集/分支内部代号、内网地址与共享存储绝对路径等非通用工程噪音。
