---
title: "Ascend 950DT (Atlas A5) 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
status: verified
updated: 2026-12-23
tags: [hardware-profile, ascend, npu, 950, 950dt, atlas-a5, urma]
sources:
  - cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md
---

# Ascend 950DT (Atlas A5) 硬件约束档案

> **状态说明**：已在单节点 `8× Ascend 950DT (96 GiB HBM/Die, 768 GiB HBM, 384 vCPU ARM64, 1.5 TiB RAM, 8× UB/RoCE)` + `CANN 9.3.0.P253` + `vLLM / vLLM-Ascend` + `MemFabric Hybrid (DEVICE_URMA)` 上完成全量 2,374 题 MME 无损认证、单卡/8 卡峰值与能效（连续 1s 功耗采样）、8 卡 `DP=8` vs `4P+4D/6P+2D DEVICE_URMA` PD 帕累托矩阵、原生休眠唤醒与 Host DRAM L2 卸载实测，正式升级为 `verified`。

## 1. 计算与原生精度特性
- **原生低比特与 MX 格式优势**：950DT 原生支持 W4A8-MXFP4/MXFP8 混合计算与 `weight_nz_mode=2` FRACTAL_NZ 权重排布。单卡 `TP=1` 满载 35B-A3B W4A8-MXFP 峰值吞吐达 **`9,439.4 tok/s/die`**（相对同模型 910C 峰值实现 **`10.48×`** 跨代跃升），`8×950DT` `DP=8` 实测节点峰值 **`71,598.5 tok/s`**（`8,949.8 tok/s/die`，`94.8%` 线性扩展，连续 1s 功耗稳态 **`5,167–5,520 W`**，能效峰值 **`13.18M tok/MW` / `0.0759 J/tok`**）。
- **无损 BF16 `weight_nz_mode=2` 压倒在线 W8A8**：在 950DT 上对稠密/注意力层强行叠加在线动态 W8A8 量化在全并发区间（`c=1..384`）反而劣于原生无损 BF16 + `weight_nz_mode=2`（**反例边界**：严禁盲目搬运上一代 W8A8 量化习惯）。
- **动态 MoE FRACTAL_NZ 分派阈值（`max1024` 甜点）**：将 `hc_fused` TextGR FRACTAL_NZ 动态阈值保持在 **`<= 1024` tokens** 最佳；盲目放大至 `<= 16384` 会在长文/大批量 prefill 触发 **`-6%` 至 `-20%`** 吞吐退化。
- **FLA GDN Prefill `state_v_first=False`（`O27F-A5`）**：在 950DT `arch35` FLA GDN prefill 内核上，对 chunk 数满足 `num_chunks >= 8 && num_chunks > 2 * num_seqs` 的长前缀启用 `state_v_first=False`，单变量将 16K `c=4` 冷 prefill TTFT P50 压降 **`-31.9%`**、输入吞吐提升 **`+40.5%`**（`12,539 → 17,622 in_tok/s`）。

## 2. 显存容量与带宽特征（96 GiB HBM / Die）
- **单卡 `TP=1` 全面碾压 `TP=2`**：96 GiB HBM 足以单卡宽松承载 35B-A3B 权重（44 GiB）及大 KV 池；实测 `TP=2` 经 UB 通信仅得 `3,000 tok/s/die`，而 `TP=1` 达 `9,439 tok/s/die`（`3.15×`），同规模集群应优先 **`TP=1 + DP=N` 或 `TP=1` PD 分离**。
- **Host-Offloaded 嵌入表（Engram PLE）双模帕累托律**：
  - **In-HBM（`cpu_offload=false`）**：占用 `~19.1 GiB` HBM，但在多进程 8 卡部署下彻底消除宿主机 DRAM 争抢（实测 8 卡开 `cpu_offload=true` 时单 P 预填充会从 `24.5K` 塌缩至 `1.5–2.6K tok/s`），在 `c <= 256`/卡及全部在线 SLA 场景全面胜出。
  - **Host-Offload（`cpu_offload=true`）**：多释放 `~19 GiB` KV 显存（可用 KV `~55.3 GiB`），仅适合单波超高并发离线洪峰（`c = 320–384`/卡，避免拆波）。
- **原生休眠唤醒约束**：启用 `--enable-sleep-mode` 时必须配合 **`weight_nz_mode=0`**（避免 FRACTAL_NZ 卸载约束），单卡可释放 **`82.81 GiB`** HBM（冷睡 `7.43s`、热睡 `0.631s`、唤醒 `1.409s`、`0 MB` 显存泄漏、`10/10` 逐字一致）。

## 3. 互联拓扑、PD 分离（MemFabric `DEVICE_URMA`）、MTP=2 交叉点与路由约束
- **原生 `DEVICE_URMA` 跨卡 KV 直传**：950DT 配合 `MemFabric Hybrid`（`DEVICE_URMA` 协议）可直接在 8 卡内实现零损 `4P+4D` / `5P+3D` / `6P+2D` PD 分离（16K 捞针 `16/16` 精确无损）。
- **8 卡全场景 3/3 SLA 通关帕累托律（同配置 `In-HBM PLE + 前缀亲和 + 65K`，且已通过全量 2,374 题 MME `MTP=2` 无损认证 `2,170.06` / `parsed 94.44%` / `first3 86.73%` / `0` 错）**：
  - **在线对话（`online_chat C=1,024`）**：**`DP=8 + MTP=2` + `skew=6`** 单机 8 卡首次冲破万级大关达 **`10,928.6 tok/s`（`1,366.1 tok/s/card`, PASS!, `+31.3%` vs `MTP=1` `8,322`）**，`TTFT P95 1,410ms`、`TPOT P95 13.56ms`（`77.1 tok/s/u`）、`ITL P99 99.7ms`；
  - **代码代理（`coding_agent C=512`）**：**`DP=8 + MTP=2` + `skew=6`** 达 **`8,832.1 tok/s`（`1,104.0 tok/s/card`, PASS!, `+52.9%` vs `MTP=1` `5,775`）**，`TTFT P95 1,419ms`、`TPOT P95 12.45ms`（`81.9 tok/s/u`）、`ITL P99 73.0ms`（冷启抖动敏感场景选 PD 分离可将冷启 `ITL P99` 压低 `11.7×`）；
  - **16K–34K 长文 RAG（`rag_longctx C=256`）**：**`5P+3D DEVICE_URMA + MTP=2` + `skew=12` + 预热** 在 8 卡上首次打穿 `C=256` 全 SLA 门禁，达 **`3,517.4 tok/s`（`439.7/card` goodput / `468.5 raw/card`, PASS!）**，`TTFT P95 3,951ms`、`TPOT P95 13.20ms`（`77.0 tok/s/u`）、`ITL P99 43.1ms`（`C=64` 交互度高达 `132.5 tok/s/u`）；同开 `MTP=2` 严格同源对比 `DP=8 MTP=2`（全灭、`C=256 raw 377.9/c`、`ITL P99 608.1ms`），`5P+3D` 原始吞吐反超 **`+24.0%`**、解码快 **`2.59×`**、尾抖动压降 **`14.1×`**！
- **`MTP=2` vs `MTP=1` 精确并发交叉点定律（`~100–120 req/die`）**：
  - 在线交互/SLA 区间（`c=1` 至 `<= 96–110 req/die`）：**`MTP=2` 全胜**（单流 `169.4 tok/s/u`、Coding `+26.0%..+52.9%`、Chat `+13.3%..+31.3%`、`c=512 +5.6%`）；
  - 离线超并发批处理区间（`>= 128–384 req/die`，`c=1,024..3,072`）：**`MTP=1` 反胜**（`c=3,072` `71,599 vs 45,174 tok/s`, `13.18M vs 11.05M tok/MW`），因 `MTP=2` 将单步验证 token 放大 `1.5×` 触发 Cube 算力与捕获图上界墙。
- **PD 网关必须带前缀亲和 + 有界偏斜（`skew=6..12`）或 Sticky-2C 粘性双副本** + **JIT 预热（`16–20×8K`）**：三点配比实证锁定 **`5P+3D` 为 8 卡 950DT 长上下文 RAG 最优配比**（`4P+4D` 预填充受限；`6P+2D` 虽可借 Sticky-2C 将溢出由 `616→7` `-98.9%` 并打平 `694W/702W` 功耗，但 2D 总 KV 池仅 `2.71M tok`，`C>=320` 触发解码抢占）；`5P+3D + MTP=2 + 694 GiB Slab L2` 统一栈实现 `400×26.73K` 三跳 **`4.04×` 墙钟、`4.24×` TTFT P50、`4.10×` TTFT P95、`93.61%` 外部命中、`398/400` 无损零错**（`4P+4D` 同步实现 `95.77%` 命中与 `5.03×` TTFT P95）。锁页整页拼接已回流上游 PR `vllm-project/vllm-ascend#27820`（`pack_pinned_slabs`）。
- **单卡超长上下文 `19K–246K` (`~256K`) 线性扩展与 `O(1)` 解码**：单张 950DT（`MTP=2`, `engram cpu_offload=true`）在 `19.1K → 38.1K → 76.1K → 113.6K → 126.1K → 188.7K → 246.1K` 全区间保持线性预填充（`19.4K–22.7K in_tok/s`，`246K` TTFT 仅 `12.66 s`）与近乎恒定的 **`O(1)` 解码速度 `3.88–4.53 ms/tok（220–258 tok/s/user）`**，**`21/21 (100%)` 捞针零错**。

## 4. 执行模型、图捕获与 Host 耦合特征
- **`--pid=host` 必选（内核线程 NUMA 绑核）**：容器需带 `--pid=host`，否则 `cpu_binding.py` 无法发现并绑核宿主机 UB 轮询内核线程 `uvb_poll_window_thread`。
- **`enable_npugraph_ex: true` 为 950DT 默认高性能路径**：与 910C 退场路线不同，950DT 当前 `CANN 9.3.0.P253` 栈下开启 `enable_npugraph_ex: true` 可稳定跑出 `9,439 tok/s/die` 并通过全量 2,374 题 MME 双轮无损认证。
- **`static_kernel + super_kernel` 批量帕累托边界**：低/中并发（`c <= 128`）收益显著（单流 `short_c1` 冲至 `200.9 tok/s/u` `4.98ms`，`16k_warm_c128` **`+33.0%`** 至 `4,070 tok/s`）；高并发大批量（`c = 256–384`）已触及 HBM/Cube 饱和墙，**收益归零**（`9,212 vs 9,439 tok/s`）却额外耗费 `~15 min` 冷编译时间，大批量/多卡上线可跳过以大幅提速部署。
- **真实长上下文服务请放开 `--max-model-len 65536`**：32K 上限在真实 RAG 混合流（含 32.9K–34.3K 样本）会触发 HTTP 400 拒单；升至 `65536` 实现全场景 `0` 错且无 HBM 额外惩罚。
- **Host DRAM 二级 KV 卸载与 8 卡 `1.084 TiB` 实测定律**：
  - **单卡 `128 GiB` L2 DRAM**（`100×24.6K`, `coalesced_1dma + block_size=2560`）：R1 墙钟 **`-19.5%`**（P95 `-61.6%`）、R2 墙钟 **`-41.0%`**（P95 **`-69.9%`**）、外部命中 `49.2%`（`57.38 GB` 存取）。
  - **锁页内存精确物理公式（跨代通用）**：混合 QSA+GDN 41 个张量 logical 合计 **`~1.82 × cpu_bytes_to_use`**；原生 `torch_npu CachingHostAllocator` 按张量 pow2 向上取整（实测 `10×1.1 GiB` 占 `21.23 GiB = 1.93×`），导致物理占用膨胀至 **`~2.63 × cpu_bytes_to_use`** 并在 8 卡节点触发 `aclrtMallocHostWithCfg` OOM（错误码 `207001`）。采用二进制 FFD 整页拼接（`VLLM_ASCEND_PINNED_SLAB_PACK=1`）可将 41 个张量压进 5 个 256B 对齐 slab，浪费降至 **`0.23%–0.31%`**（物理降至 **`~1.83 × cpu_bytes_to_use`**，8 卡立省 **`238–608 GiB`**）。
  - **8 卡 `1.084 TiB`（`1,110 GiB`）实证 + vLLM 稀疏 Mamba 对齐修复**：在 `520×26.73K = 13.90M` tokens（`1.79×` 超 HBM、HBM 命中 `0.0%`、`c=64`）上，暴露并修复了 vLLM `blocks_per_chunk=4 (2560)` 下 75% 长度（`(L//640)%4 != 0`）因 `MambaManager` 仅对齐 640 导致 Turn-1 静默丢弃 Mamba 状态的隐蔽 Bug（`VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`）；开启后 R1/R2 全量存取 **`298.35 GB`**，**外部前缀命中直达理论极限 `95.77%`（`25,600/26,732`）**，8 卡聚合 DMA 达 **`397.4 GB/s` 写 / `400.6 GB/s` 读**（单卡 `50.1 GB/s`），对比 Pure HBM 实现 R2 墙钟 **`-42.5%`（`81.52 → 46.88s`）**、TTFT P50 **`-61.2%`（`3,682 → 1,427ms`）**、**TTFT P95 `-80.4%`（`8,948 → 1,753ms`, `5.11×`）**，`519/520` 无损零错。

## 5. Profiling 工具链与核心指标
- 主力工具：`npu-smi info`（支持 1s 连续单卡实时功耗采集，8 卡总功耗列为 `parts[4]`）、`msprof`、`torch_npu.profiler`。
- 全量 2,374 题 MME 无损基准（950DT W4A8-MXFP）：Pure Stock `2,163.47/2,800`；5 层无损优化栈两轮复测 **`2,181.37` / `2,163.05`**，逐题 `parsed_match = 94.98% / 95.74%`（门禁 `>= 90%`）、首三字一致率 **`86.85% / 86.60%`**（门禁 `>= 80%`）。

## 6. 关联实证案例
- 实证复盘：[Ascend 950DT 8 卡全栈优化、DEVICE_URMA PD 与 L2 DRAM 实证复盘](../../cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 950`
- 查无收益反例：`python scripts/query_kb.py --chip 950 --outcome no-gain`
