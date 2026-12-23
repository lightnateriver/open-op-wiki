---
title: "Ascend 950DT (Atlas A5) 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
status: verified
updated: 2026-12-23
tags: [hardware-profile, ascend, npu, 950, 950dt, atlas-a5, mxfp8, mxfp4, uos, triton-ascend, bsa, nd-only, urma]
sources:
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md
---

# Ascend 950DT (Atlas A5) 硬件约束档案

> **状态说明**：**Ascend 950 DT（`Ascend950DT_9582`，单卡 `96 GiB` HBM、32 AIC + 64 AIV，CANN `9.3.0.P253` + PyTorch 2.13 + `torch_npu 2.13.0.post1` + `triton-ascend 3.6.0` + `vLLM-Ascend` + `MemFabric DEVICE_URMA`）** 已同时通过 **8 卡 SP=8 多模态 DiT 扩散推理消融** 与 **8 卡 35B-A3B 在线 LLM/VLM 服务全栈（MME 无损认证、峰值/能效、PD 分离、246K 与 L2 DRAM）** 双线实测，正式升级为 `verified`；其余未实测 950 子型号及片上 L0C/UB 精确上限仍标注待测，禁止外推。

## 1. 计算与原生精度特性
- **实测核配比（`Ascend950DT_9582`）**：每卡 **32 AIC（Cube）+ 64 AIV（Vector）**（AIV 持久化 Triton 核与融合调度须按 `64 AIV` 对齐网格）。
- **DiT 扩散原生低比特 ND GEMM 算力阶梯（单层 `5120×5376→28672` vs BF16 `3.661 ms`）**：
  - **INT8 W8A8（ND 原生）**：**`1.91×`**（`53.3 dB`）；**MXFP8**（`float8_e4m3fn` + Block-32 E8M0）：**`1.96×`**（配 `npu_swiglu_mx_quant` 达 **`2.05×`**）；
  - **MXFP4 UOS（`scale_alg=2`, W4A4）**：**`3.70×`**（`0.989 ms`，较 OCP 白赚 `+0.34 dB`）；Dual-Scale（`3.01×`）与 MXFP4 W4A8（`1.42×`）无性价比；
  - **手写 PyTorch `F.linear` 禁强转 NZ**：950 DT 原生 `F.linear` 强行 `npu_format_cast(..., 29)` 会报 `(30, 29)` 不支持；而在 `vLLM-Ascend` 内部 `weight_nz_mode=2` 量化/MoE 路径下，MoE TextGR FRACTAL_NZ 动态分派甜点为 **`<= 1024` tokens**（放宽至 `<= 16384` 会令长文/大批量 prefill 倒退 `-6%..-20%`）。
- **LLM/VLM 在线推理实测（35B-A3B W4A8-MXFP）**：
  - 单卡 `TP=1` 峰值 **`9,439.4 tok/s/die`**（`10.48×` 910C），`8×950DT` `DP=8` 峰值 **`71,598.5 tok/s`**（`8,949.8/die`, `94.8%` 线性扩展，1s 功耗 `5,167–5,520 W`，峰值能效 **`13.18M tok/MW` / `0.0759 J/tok`**）；
  - **无损 BF16 `weight_nz_mode=2` 压倒在线 W8A8**：对稠密层再叠在线动态 W8A8 在 `c=1..384` 全区间劣化；
  - **FLA GDN Prefill `state_v_first=False`（`O27F-A5`）**：满足 `num_chunks >= 8 && num_chunks > 2 * num_seqs` 时，16K `c=4` 饱和 prefill TTFT P50 **`-31.9%`**、输入吞吐 **`+40.5%`**。
- **CANN `9.3.0.P253` 与 Triton-Ascend `3.6.0` 算子边界**：
  - `npu_dynamic_mx_quant` 返回 3D `(N, ceil(K/64), 2)` uint8 scale；`npu_swiglu_mx_quant` 仅支持 MXFP8（传 FP4 报 `561002`）；`npu_swiglu` 门控/上投影切分顺序需离线交换半区；
  - **Attention 算子**：原生 BF16 SDPA 优于旧版 `npu_fusion_attention`（切换反慢 `+3.67%`）；`npu_block_sparse_attention` 须用 `TND + int8` 掩码（`BNSD` 静默错算），合规调用 `sp=0.5/0.7/0.8` 加速 `1.91× / 2.92× / 4.00×`；
  - **Triton `tl.dot_scaled` 竞态坑**：`BM=128, multibuffer=True` 会触发 head 0 静默掉精（`33.0 dB`），收敛至 `BM=64` 并拆核恢复 `72.9–82.7 dB`；Cube↔Vector 经 GM 落盘使 Triton 量化 Attention 慢于 CANN BF16 SDPA，打穿须用 Ascend C。

## 2. 显存容量与带宽特征（`96 GiB` HBM / Die）
- **多模态 DiT 常驻红利**：8 卡 SP=8 开启 MXFP4 UOS + BSA 后单卡 Alloc 压至 `42.03 GiB`（较 BF16 `-27.81 GiB`），叠加 50 层大文本编码器全常驻仍余 `>40 GiB`，文本编码提速 **`11.05×`**。
- **LLM 单卡 `TP=1` 全面碾压 `TP=2`**：96 GiB HBM 单卡轻松承载 44 GiB 权重 + 大 KV；`TP=1` 达 `9,439 tok/s/die`（vs `TP=2` `3,000 tok/s/die` = **`3.15×`**），应优先 `TP=1 + DP=N` 或 `TP=1` PD 分离。
- **Engram PLE 双模帕累托律**：In-HBM（`cpu_offload=false`，占 `19.1 GiB`）彻底消除 8 进程宿主 DRAM 争抢，在线 SLA 全胜；Host-Offload（`cpu_offload=true`，多释 `19 GiB` KV 至 `~55.3 GiB`）仅适于 `c=320–384`/卡单波离线洪峰或单卡 `256K` 超长文。
- **原生休眠唤醒**：须设 `weight_nz_mode=0`，单卡释放 **`82.81 GiB`** HBM（冷睡 `7.43s`、热睡 **`0.631s`**、唤醒 **`1.409s`**、`0 MB` 泄漏、`10/10` 一致）。

## 3. 互联拓扑、SP=8、PD 分离（`DEVICE_URMA`）与 `MTP=2` 交叉点
- **SP=8 序列并行（HCCS/HCCL）**：细粒度头分段 `phaa_num=7` + `HCCL_OP_EXPANSION_MODE=AI_CPU` 较 `phaa_num=2` 单步快 `-5.93 ms` 且省 reserved 显存 `-5.37 GiB`。
- **8 卡 LLM 全场景 3/3 SLA 通关帕累托律（`In-HBM PLE + 65K`，`MTP=2` 经 2,374 题 MME 无损认证 `2,170.06` / `parsed 94.44%` / `0` 错）**：
  - `online_chat C=1,024`（`DP=8 + MTP=2`）：**`10,928.6 tok/s`**（`1,366.1/card`, PASS, `+31.3%` vs `MTP=1`），`TTFT95 1,410ms`、`TPOT95 13.56ms`、`ITL99 99.7ms`；
  - `coding_agent C=512`（`DP=8 + MTP=2`）：**`8,832.1 tok/s`**（`1,104.0/card`, PASS, `+52.9%` vs `MTP=1`），`TTFT95 1,419ms`、`TPOT95 12.45ms`、`ITL99 73.0ms`；
  - `rag_longctx` 16K–34K `C=256`（**`5P+3D DEVICE_URMA + MTP=2`**）：**`3,517.4 tok/s`**（`439.7/card` goodput / `468.5 raw/card`, PASS），`TTFT95 3,951ms`、`TPOT95 13.20ms`、`ITL99 43.1ms`（同开 `MTP=2` 对比 `DP=8` 原始 `+24.0%`、解码 `2.59×`、降抖 **`14.1×`**）。
- **`MTP=2` vs `MTP=1` 并发交叉点（`~100–120 req/die`）**：在线 SLA（`<=96–110 req/die`）`MTP=2` 全胜（`c=1 169.4 tok/s/u`）；超并发离线洪峰（`c=1,024..3,072`）`MTP=1` 反胜（`71,599 vs 45,174 tok/s`, `13.18M vs 11.05M tok/MW`）。
- **8 卡 PD 配比帕累托定理 & `Sticky-2C` 路由**：三点实证锁定 **`5P+3D`** 为长文 RAG 最优（`4P+4D` 预填充受限；`6P+2D` 虽借 Sticky-2C 将热点溢出由 `616→7` `-98.9%` 并打平 `694W/702W` 功耗，但 2D 解码 KV 池仅 `2.71M tok`，`C>=320` 触发解码抢占）；`5P+3D + MTP=2 + 694 GiB Slab L2` 统一栈 `400×26.73K` 三跳达 **`4.04×` 墙钟 / `4.24×` TTFT P50 / `4.10×` TTFT P95 / `93.61%` 命中 / `398/400` 零错**（`4P+4D` 同步达 `95.77%` / `5.03×` TTFT P95）。
- **单卡 `19K → 246K` (`~256K`) 超长上下文**：线性预填充（`246K` TTFT `12.66s`）+ 近恒定 **`O(1)` 解码 `220–258 tok/s/u`** + **`21/21 (100%)` 捞针无损**。

## 4. 执行模型、图捕获与 Host 耦合特征
- **PyTorch 2.13 初始化坑**：`torch_npu.npu.get_device_capability` 在 950 DT 返回 `None`，`dist.broadcast` 须做 `(8, 0)` 兜底；容器需带 **`--pid=host`** 以绑核 `uvb_poll_window_thread`；在线长文需开 `--max-model-len 65536`。
- **图捕获与小算子融合**：64-AIV 持久化 Triton 融合在 BF16 DiT 省 `-45.85 ms/step`；LLM 栈下 **`enable_npugraph_ex: true`** 为默认高性能路径；`static_kernel + super_kernel` 仅对 `c <= 128` 收益大（`short_c1 200.9 tok/s/u`, `16k_warm_c128 +33.0%`），`c >= 256` 收益归零。
- **Host DRAM L2 卸载双跨代定律**：
  - **锁页内存膨胀与整页拼接（上游 PR `vllm-project/vllm-ascend#27820`）**：`torch_npu CachingHostAllocator` pow2 取整令 41–43 张量物理占用膨胀至 `~2.63× cpu_bytes_to_use`；二进制 FFD 整页拼接压入 5 个 256B 对齐 slab（浪费 `0.23%–0.26%`），8 卡立省 **`238–608 GiB`**；
  - **稀疏 Mamba `bpc=4` 对齐修复**：4 桶 `mod 4` 同源实证将 Turn-2 外部命中由 `24.74%` 提至 **`94.01% (3.80×)`**、R2 墙钟提速 **`3.56×`**；8 卡 `1.084 TiB` `520×26.73K`（`13.90M` tok, `1.79×` 超 HBM）达 **`95.77%` 理论上限命中、400.6 GB/s H2D DMA、TTFT P95 `-80.4% (5.11×)`**。

## 5. Profiling 工具链与核心指标
- 主力工具：`npu-smi info`（`25.1.rc3.2` 支持 1s 功耗采点，满载稳态 `45–52°C`）、`msprof`、`torch_npu.profiler`。
- 精度验收：扩散侧优先核对编码前 `float64` Latent PSNR/CosSim 与逐头 `max_diff`；LLM/VLM 侧以全量 2,374 题 MME 为硬门禁（950DT W4A8-MXFP Pure Stock `2,163.47`；5 层优化栈 `MTP=1 2,181.37/2,163.05`、`MTP=2 2,170.06`，`parsed 94.4%–95.7%`）。

## 6. 关联实证案例与技术页
- 实证案例（DiT 扩散）：[8×Ascend 950 DT 多模态音视频扩散 SP=8 全链路分步消融与近无损 MXFP8/INT8-PV Attention 复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)
- 实证案例（LLM/VLM 服务）：[Ascend 950DT 8 卡全栈优化、DEVICE_URMA PD 与 L2 DRAM 实证复盘](../../cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md)
- 关联技术页：[Ascend 多平台低比特 GEMM 布局、动态 M 与整网收益边界](../inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 稠密低比特 Attention、块稀疏与片上融合算子开发](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 融合算子数值合同与异步生命周期边界](../inference/npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend NPU 序列并行通信流水与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [扩散链路的容量边界、条件缓存与测量归因](../inference/diffusion-capacity-and-measurement.md) · [昇腾 CANN 官方推理配方与工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 950`
- 查无收益反例：`python scripts/query_kb.py --chip 950 --outcome no-gain`
