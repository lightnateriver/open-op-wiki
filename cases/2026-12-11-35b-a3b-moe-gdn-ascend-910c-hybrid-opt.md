---
title: "2×Ascend 910C 混合 GDN/MoE 35B-A3B 推理多轮消融、Profiling 与竞态修复复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, comm, memory-bw, os-sched]
model_arch: [moe, vlm]
hardware: "2x Ascend 910C (Atlas A3, DP1xTP2+EP, HCCS)"
stack: "vLLM-Ascend (Atlas A3) + CANN + torch_npu"
os_env: "Linux / ARM64 container (cgroup v2, nr_throttled=0)"
workload: "35B-A3B W4A8 混合 GDN/Attention/MoE VLM；纯文本压测 seed=42, C=16, n=32, warmup=8（text-short 均值 559.8->256.0 tok、text-longctx 均值 4255.8->128.0/123.6 tok）与全量离线 MME 2,374 题门禁"
outcome: success
status: verified
updated: 2026-12-11
tags: [ascend-910c, moe, gdn, mtp, fused-mc2, static-kernel, superkernel, omp, ablation, profiling]
sources: []
---

# 2×Ascend 910C 混合 GDN/MoE 35B-A3B 推理多轮消融、Profiling 与竞态修复复盘

> **关联续篇**：`DP2xTP1+EP2`、LM Head 动态 per-channel `W8A8_NZ`（`S6`）、clean `prof-r3` 与 Atlas A3 `1P+1D` PD 冒烟复盘见 [Round 5 复盘案例](2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md)。

## 背景与优化目标
- **硬件与部署**：2×Ascend 910C（Atlas A3 双 Die，HCCS 互联，`DP1xTP2+EP`），W4A8 权重量化的 35B-A3B 混合架构 VLM（线性注意力 GDN + 稀疏注意力 QSA/Indexer + MoE FFN + Hyper-Connections mHC）。容器经核查 `cpu.stat` `nr_throttled=0`。
- **评测口径**：
  - 吞吐/延迟：纯文本合成压测（`seed=42, C=16, n=32, warmup=8`），分 `text-short`（目标 `512->256`，均值 `559.8->256.0` tok）与 `text-longctx`（目标 `4096->128`，均值 `4255.8->128.0/123.6` tok）。最终递进曲线（`L0->L5`）在**同双 Die 逐级新起容器、等运行时长**下完成（12 组全 0 错误），所有端到端百分比分母均显式对齐同卡 `L0_stock`（`475.33 tok/s` short / `246.43 tok/s` longctx）。
  - 精度门禁：全量离线 MME（2,374 题，`enable_thinking=false, C=16, max_tokens=2048`），要求相对 Stock B0（`2144.09`）掉点 `<= 3.0%`。
- **最终达成**：`L5_r4_best_static` 相对同卡 `L0_stock` 实现 **`text-short` 输出吞吐 `+59.07%`**（`475.33 -> 756.12 tok/s`，TPOT Mean `28.92 -> 18.24 ms` / **`-36.93%`**）、**`text-longctx` 输出吞吐 `+15.15%`**（`246.43 -> 283.76 tok/s`，TPOT Mean `48.31 -> 37.02 ms` / **`-23.37%`**）；全量 MME 得分 **`2196.22 / 2800`**（较 B0 `2144.09` **`+52.13 pts / +2.43%`**，2,374/2,374 零错误，Macro Mean Acc `85.38%`，MTP1 接受率 `78.51%`，**PASS**）。

## 瓶颈诊断证据（`prof-r1`）
使用 `TorchNPUProfilerWrapper`（Level1 + PipeUtilization）抓取 `text-short`（`C=16, n=8`）Rank 0 稳态窗口，对比 Stock 与 Round 1 组合栈（`overlap + BATCH_MEMCPY=1 + SYNC_OPT=1 + GDN_META_REUSE=1 + MTP1`，`646.34 tok/s` short / `246.32 tok/s` longctx）：
- **瓶颈转移**：Device WAIT/Free 从 Stock 的 **`66.7%`** 降至 **`41.33%`**（`2885.5 / 6981.6 ms`，`-25.4 pp`）；Compute 占比升至 **`55.47%`**（`3872.6 ms`）；HCCL 暴露墙钟从 **`18.0%`** 降至 **`3.20%`**（`223.6 ms` 非重叠 + `40.1 ms` 重叠，kernel 合计占 `11.62%`）。
- **剩余 Idle 拆解（合计 `2,800 ms`）**：`43.5%`（`1,217.9 ms`，4,386 个 `0.1–1 ms` 空隙）来自步内/MTP 校验-草稿胶水与图外 eager 下发；`39.4%`（`1,103.3 ms`，16 个 `>10 ms` 空隙）为 burst 边界/prefill 调度；`12.2%`（`341.1 ms`）为 `<100 us` 微空隙。Host API 热点：`aclrtSynchronizeEvent` `2465.7 ms`（274 次）、`node::launch` `463.7 ms`（49,474 次）、图外 `aclrtLaunchKernelWithHostArgs` `262.1 ms`（47,667 次）。
- **Device Kernel 子系统占比（总计 `4,624.3 ms`，`292,595` calls）**：MoE FFN `33.60%` | Hyper-Connections `16.08%` | Dense BF16 MatMul `15.79%` | HCCL `11.62%` | GDN/Mamba `6.55%` | QSA+Indexer `6.51%` | Elementwise/Norm/Copy `7.68%`。Top 热点核：`aclnnTextGatedResidual`（`662.08 ms`, `14.32%`, M=16 下 launch/tiling 受限 `mac=0.03`）、`GroupedMatmulSwigluQuantV2`（`606.05 ms`, `13.11%`）、BF16 `MatMulV2`（`604.40 ms`, `13.07%`, 35.7k 小核）、`GroupedMatmul`（`349.55 ms`, `7.56%`）、`MoeDistributeDispatchV2`（`301.85 ms`, `6.53%`）、`hcom_allReduce_`（`221.05 ms`, `4.78%`）、`RecurrentGatedDeltaRule`（`170.03 ms`, `3.68%`）、`hcom_allGather_`（`136.46 ms`, `2.95%`）、`MoeDistributeCombineV2`（`133.30 ms`, `2.88%`）、`GenericBlockSparseAttention`（`84.67 ms`, `1.83%`）。

## 分步消融与收益记录（同双 Die 严格递进曲线 `L0 -> L5`）
> 每步均在同双 Die 重启新容器实测；`L4` 同时引入 `MTP1 + GDN 16-slot 环缓冲修复` 标为 `联合改动`（单变量拆分见下节）。

| 步骤 | 优化项（粒度） | 归因类型 | `text-short` TTFT P50 / TPOT / 吞吐（相对 `L0_stock`） | `text-longctx` TTFT P50 / TPOT / 吞吐（相对 `L0_stock`） | 副作用与备注 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `L0_stock` | `PROFILE=stock` | 基线 | `557.20 ms` / `28.92 ms` / `475.33 tok/s` (`+0.00%`) | `1209.29 ms` / `48.31 ms` / `246.43 tok/s` (`+0.00%`) | ITL P99: `31.77` / `300.82 ms` | 基线 |
| `L1_mc2v3` | `+enable_fused_mc2=3`（L3） | `单变量` | `520.79 ms` / `27.66 ms` / `496.85 tok/s` (`+4.53%`) | `1055.27 ms` / `44.02 ms` / `273.60 tok/s` (`+11.03%`) | 自动禁用 `multistream_overlap_shared_expert`；单变量长文本实测相对 `S1_ref_s3` `+17.02%` | 保留 |
| `L2_batch_memcpy` | `+BATCH_MEMCPY=1`（L2） | `单变量` | `527.58 ms` / `28.31 ms` / `486.87 tok/s` (`+2.43%`, 步差 `-2.01%`) | `1076.59 ms` / `45.14 ms` / `266.90 tok/s` (`+8.31%`, 步差 `-2.45%`) | 独立对照 `S0` 有效（`+3.09%`/`+7.57%`），叠在 `MC2=3` 后与无 MTP 基线存在轻微负耦合，但在 `X2` 高并发组合下稳定 | 条件保留 |
| `L3_omp4` | `+OMP_NUM_THREADS=4`（L0/Host） | `单变量` | `533.49 ms` / `27.91 ms` / `491.49 tok/s` (`+3.40%`, 步差 `+0.95%`) | `1051.85 ms` / `44.16 ms` / `272.43 tok/s` (`+10.55%`, 步差 `+2.07%`) | Round 1 单变量相对 `OMP=8`（`S1_ref_s4`）长文本 `+3.88%`、短文本 ITL P99 降 `-25.3%` | 保留 |
| `L4_r4_best` | `+MTP1 (spec=1) + GDN 16-slot 环修复`（L2+L3） | `联合改动` | `522.56 ms` / `19.31 ms` / `733.90 tok/s` (`+54.40%`, 步差 `+49.32%`) | `1307.27 ms` / `44.06 ms` / `268.56 tok/s` (`+8.98%`, 步差 `-1.42%`) | 启动 `433 s`；短文本 TTFT P99 `3440.51->856.48 ms`；全量 MME `2196.22`（`+2.43%` PASS）；MTP1 单变量见下 | 保留 |
| `L5_r4_best_static` | `+SuperKernel (enable_static_kernel=true) + 精简捕获桶 [1..32]`（L2/L3） | `单变量` | `789.01 ms` / **`18.24 ms`** / **`756.12 tok/s`** (**`+59.07%`**, 步差 `+3.03%`) | `1564.67 ms` / **`37.02 ms`** / **`283.76 tok/s`** (**`+15.15%`**, 步差 `+5.66%`) | 5 decode + 5 prefill 桶编译致冷启动约 `15 min`；MTP1 接受率 `77.1%–82.4%`；短/长文本 TPOT 相对 `L0_stock` 降 `-36.93%` / `-23.37%` | 保留（长驻服务） |

### 关键单变量验证摘要（Round 1 & Round 2 拆测）
- **`M1_mtp1`（`spec=1`，单变量 vs `S1_ref_s4`）**：`text-short` `481.95 -> 649.70 tok/s`（`+34.81%`，TPOT `27.93 -> 21.40 ms`，接受率 `80.35%`），`text-longctx` `238.56 -> 246.52 tok/s`（`+3.34%`）；叠加 `gpu_memory_utilization=0.92`（`B2_gmu92_mtp1` vs `S1_overlap`）达 `+42.62%` short / `+3.27%` longctx。
- **`F2_mc2v3_mtp1_racefix`（GDN 异步 H2D 16-slot 环缓冲，单变量 vs `F1_no_patch`）**：未修复前 `MC2=3 + MTP1 + MB=4096` 在 `text-longctx` 100% 崩溃（`0/32`，NPU `507035` `GatherV3Base` 越界）；开启零同步 16-slot 环缓冲后 `text-longctx` `32/32` 全过（`270.75 tok/s`，TPOT `40.55 ms`），且 `text-short` 无性能损耗（`695.36 -> 704.31 tok/s`）。
- **`SK1`（`enable_static_kernel=true`，单变量 vs `SK0_mc2v3_batch`）**：无 MTP 下 7 decode 桶编译耗时 `419 -> 872 s`，`text-short` `497.45 -> 514.47 tok/s`（`+3.42%`），`text-longctx` `265.45 -> 284.25 tok/s`（`+7.08%`）；与 MTP1 联用且裁剪桶 `[1..32]`（`SK2`，`904 s` 启动）相对 `M1` 再提 `+11.4%` short / `+8.0%` longctx。
- **`C2b_hccl_aicpu`（`HCCL_OP_EXPANSION_MODE=AI_CPU`，单变量 vs `S1_overlap`）**：`+1.52%` short / `+2.30%` longctx。

## 尝试但无收益 / 失败回滚记录（4 桶盘点：No-Gain、Failed/Reverted 与丢弃项）

| 尝试的优化项 | 桶别（`no-gain` / `failed` / `reverted`） | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| **`C2_hccl_sdma`**（`HCCL_OP_EXPANSION_MODE=SDMA`） | `failed` | 启动即报错退出 | Atlas A3（910C）该环境变量仅支持枚举 `AI_CPU \| AIV`，传 `SDMA` 非法 | [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) |
| **`B1_prefill_mc2`**（默认 `HCCL_BUFFSIZE`）与 **`R2_prefill_mc2`**（`HCCL_BUFFSIZE=1536`） | `failed` / `reverted` | 默认初始化报错（需 `>=1280`）；提至 `1536` 后相对 `R2_base_aicpu` 短 `-1.08%` / 长 `-0.82%` | EP=2 下 prefill-side MC2 通信缓冲开销大于切分收益 | [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) |
| **`X1_mc2v3_overlap`**（`MC2=3` + `multistream_overlap_shared_expert`） | `no-gain` | 相对 `S1_ref_s3` 短 `+0.10%`（与纯 `MC2=3` 等价） | `ascend_config.py` 硬互斥：`enable_fused_mc2` 会自动关闭 `multistream_overlap_shared_expert` | [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) |
| **`A0b_anchor_mc2v2`**（`enable_fused_mc2=2` vs `=3`） | `no-gain` | 相对 `A0_anchor`（`MC2=3`）短 `735.04 -> 704.13 tok/s`（`-4.20%`） | `MC2=3` 在 MTP1 锚点下比 `MC2=2` 高 `+4.39%`，优先选 `=3` | [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) |
| **`M2_mtp2` / `M3_mtp3`**（`spec=2/3`） | `reverted` | 相对 `S1_ref_s4`/`S1_overlap`：短 `+17.63%`/`+19.63%`（远低于 `M1` `+34.81%`），长 **`-9.72%`/`-5.37%`** | `spec=2` 接受率跌至 `60.43%`，长文本 verify/draft 额外前向计算反超收益 | 本案例留档 |
| **`T2/T3`**（`max_num_batched_tokens=8192/16384` vs `4096`） | `reverted` | 相对 `T1`（`4096`）短 `-4.85%` / `-4.90%`；加修复后 `F3`（`8192`）相对 `F2`（`4096`）短 `-6.66%` / 长 `-11.14%` | 过大 chunked prefill 窗口加剧 decode 抢占与 TPOT 膨胀（`40.55 -> 55.35 ms`） | 本案例留档 |
| **`K1` / `T4`**（默认全桶 `enable_static_kernel=true`） | `failed` | `750 s`（6/7 桶）与 `1200 s`（13 桶）启动超时 | SuperKernel 按捕获桶逐一编译，未裁剪 `cudagraph_capture_sizes` 会击穿常规启动超时阈值 | [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) |
| **`A1_full_and_piecewise`**（混合分段图模式 vs `FULL_DECODE_ONLY`） | `reverted` | 相对 `A0_anchor` 短 `-6.13%`（TPOT `+7.3%`），仅 TTFT 改善 | 分段图在 decode 路径引入额外切分/下发开销 | 本案例留档 |
| **`B1_textgr_nz_unlock` / `B2_textgr_nz_patch` / `C1_weight_nz2` / `C2_max_seqs64`** | `reverted` | 相对 `A0_anchor` 短分别 `-2.21%` / `-13.47%` / `-9.63%` / `-9.17%` | 拆解 `aclnnTextGatedResidual` 为 5 个 NZ 算子丧失融合优势；`WEIGHT_NZ_MODE=2` 与 `MAX_NUM_SEQS=64` 增大调度/布局开销 | 本案例留档 |
| **`C1_flashcomm1` / `R2_shared_exp_dp`** | `reverted` | `C1` 短 `-3.45%`（长 `+6.02%`）；`R2_shared_exp_dp` 短 `-1.83%` / 长 `-1.32%` | EP=2 下 FlashComm1 恶化短序列延迟，Shared-Expert DP 切分通信开销高于收益 | 本案例留档 |
| **`P1_sync_opt` / `P2_gc_freeze` / `P3_gdn_meta`**（Python 运行时微补丁） | `no-gain` / `reverted` | 单测短 `+0.55%–2.22%` 但长 `-0.56%–1.51%`；叠加 `MC2=3+MTP1`（`X4` vs `X3`）短反降 `-6.42%` | 在 `MC2=3 + MTP1` 组合下被主路径掩盖并引入额外分支开销，最终剔除 | 本案例留档 |
| **丢弃的纯业务/工程噪音（第 4 桶，不入 `wiki/`）** | 丢弃 | — | 压测编排胶水脚本、容器健康检查超时脚本、HTML 汇总报表生成逻辑、单次环境路径适配 | 明确过滤不入库 |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：已增量更新并将 [Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md) 升格为 `verified`（无 `model_arch` 字段），沉淀 A3 `HCCL_OP_EXPANSION_MODE` 枚举、`enable_fused_mc2=3` 收益与互斥边界、`SuperKernel` 编译耗时与桶裁剪、`gdn_attn_builder.py` 异步 H2D 环缓冲竞态与 `prof-r1` 瓶颈画像。
- **L0 排查树反哺**：已将 `nr_throttled=0` 前提下 `OMP_NUM_THREADS=4` vs `8`（长文本 `+3.88%`、短文本 ITL P99 `-25.3%`）反哺至 [Host CPU/内存/OS 排查决策树](../playbooks/host-os-triage.md)。
- **诚实归因守则**：`L4_r4_best` 联合改动与多步叠测留在本文 `cases/`；仅具备单变量或 Profiler 实证的通用硬件/OS 规律写入 `wiki/hardware/ascend-910c.md` 与 `playbooks/host-os-triage.md`。
