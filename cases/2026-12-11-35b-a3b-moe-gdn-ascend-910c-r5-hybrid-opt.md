---
title: "2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 5（DP2+S6+PD 冒烟）消融与边界复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, comm, memory-bw, os-sched]
model_arch: [moe, vlm]
hardware: "2x Ascend 910C (Atlas A3 Same-Die, DP2xTP1+EP2, HCCS)"
stack: "vLLM-Ascend (Atlas A3) + CANN (HDK 25.5.1) + torch_npu + Mooncake"
os_env: "Linux / ARM64 container (cgroup v2, nr_throttled=0)"
workload: "35B-A3B W4A8 混合 GDN/QSA/MoE/mHC VLM；Same-Die DP2 合成压测（decode_tput/mixed_interference/longctx_qsa 16K）、全量离线 MME（2,374 题）、clean prof-r3 与 1P+1D PD 冒烟"
outcome: success
status: verified
updated: 2026-12-11
tags: [ascend-910c, moe, gdn, dp2, mtp, fused-mc2, w8a8-nz, superkernel, pd-disagg, mooncake]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
---

# 2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 5（DP2+S6+PD 冒烟）消融与边界复盘

> **续篇说明**：本案承接并独立于同双 Die `DP1xTP2+EP` 基线复盘 [Round 1–4 消融案例](2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md)；两者分母与拓扑不同，均完整保留、互不覆盖。Round 6 进一步收官 `D3`/`D4_final`、`early_eos` 根因定性与 Hybrid `ITL P99` 物理边界，详见 [Round 6 复盘案例](2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md)。

## 背景与优化目标
- **硬件与拓扑**：2×Ascend 910C（Atlas A3 Same-Die，HCCS 互联），从 `S0_stock`（`DP1xTP2+EP2, MTP=0`）切换并调优至 `DP2xTP1+EP2`（`OMP=4, MTP=1, MB=4096, SuperKernel [1,2,4,8,12,16,32]`）+ 2 项源码改动（`D1` GDN 16-slot 环缓冲 + `enable_fused_mc2=3`；`D2` 4 个 target+draft LM Head 动态 per-channel `W8A8_NZ`），联合预设记为 **`S6`**。
- **评测与门禁口径**：
  - 吞吐/延迟分项对照同双 Die `S0_stock` 与零代码配置基线 `B0_config_only`；双 DP 压测严格以全目标并发（`>= max(C, dp_size*4)`）预热；
  - 精度门禁：Direct Full MME（2,374 题，0 错）对照 Stock（`2144.09/2800`）；另单独核查混合 16K chunked prefill（`ignore_eos=False`）下的 `early_eos` 比例。

## 瓶颈诊断证据（clean `prof-r3`）
- 在 `D2_s6_champion`（`S6`）稳态 Decode 窗口抓取 clean `prof-r3`：
  - **Device 忙闲反转**：稳态 Decode `WAIT%` 较 Stock 的 **`66.7%`** 降至 **`3.35%`**（**`96.65%`** NPU 有效忙碌）。
  - **算子占比分布**：`MegaMoe` **`40.29%`** | `SuperKernel` **`22.52%`** | `MatMulV2` **`14.36%`** | `W8A8 LM Head` **`3.93%`** | `_hc_combine` **`2.57%`**。

## 分步消融与收益记录（Same-Die `S0 -> B0 -> D1 -> D2 / S6`）
> 每步显式标注对比分母；`B0_config_only` 与 `D2_s6_champion` 含多配置/联合预设（`S6`），单变量拆测与负向边界见下节。

| 步骤 | 优化项（粒度） | 归因类型 | `decode_tput`（tok/s/c） | `mixed_interference` | 其他关键指标 / 精度 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S0_stock` | `DP1xTP2+EP2, MTP=0` | 基线 | `233.68`（`+0.00%`） | `147.72`（`+0.00%`） | `decode_lat` `23.75`；Full MME `2144.09/2800` | 基线 |
| `B0_config_only` | Zero-Dev `DP2xTP1+EP2, OMP=4, MTP=1, MB=4096, SuperKernel [1,2,4,8,12,16,32]`（L1+L2+L3） | `联合改动` | **`371.98`**（相对 `S0` **`+59.2%`**） | **`200.46`**（相对 `S0` **`+35.7%`**） | `decode_lat` `41.82`（相对 `S0` `+76.1%`） | 保留（零改码上限） |
| `D1_gdn_fix_mc2v3` | `+Dev #1` 16-slot pinned-CPU/device 环缓冲 `GDN_INDEX_RACE_FIX=1` 解锁 `enable_fused_mc2=3`（L2+L3） | `Profiler实证` / 竞态修复 | **`392.99`**（相对 `B0` **`+5.65%`**） | **`226.99`**（相对 `B0` **`+13.23%`**） | `longctx_qsa (16K)` **`44.47`**（相对 `B0` **`+18.07%`**）；消除异步 H2D `507035` `GatherV3Base` 越界 | 保留 |
| `D2_s6_champion` | `+Dev #2` 4 个 target+draft LM Head 动态 per-channel `W8A8_NZ`（与 `D1` 组成 **`S6`**）（L3） | `单变量`（相对 `D1`）/ 联合预设 `S6` | **`398.93`**（相对 `B0` **`+7.25%`** / 相对 `S0` **`+70.7%`**） | **`232.15`**（相对 `B0` **`+15.81%`** / 相对 `S0` **`+57.2%`**） | Direct Full MME（2,374 题, 0 err）**`2194.90/2800`**（相对 Stock `2144.09` **`+2.37%`**）；`prof-r3` `WAIT% 3.35%` | **冠军预设 `S6`** |

## 尝试但无收益 / 失败回滚与边界记录（4 桶盘点）

| 尝试项 / 发现 | 桶别 | 实测变化（显式分母） | 为什么没收益 / 边界根因 | 是否已反哺 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| `MTP=2/3 + index_share_for_mtp_iteration=true` 与 `MB=8192` | `reverted` | 910C Hybrid `C=16` 下 `pos2 < 20%`，ITL P99 **`+56%`** | 上游 GPU 配方直接照搬到 910C 导致长尾抢占与 draft 命中骤降 | [910C 档案](../wiki/hardware/ascend-910c.md)、[Recipes 交叉校验](../wiki/inference/vllm-recipes-api-and-cross-hardware-verification.md) |
| `F4_HC` `260->272` NZ 改写 | `reverted` | 相对 SuperKernel 路径降 **`-2.4%` / `-7.8%`** | SuperKernel 已将原版 `TextGR` 编译至 `40.6 us`，额外 NZ 改写破坏融合 | [910C 档案](../wiki/hardware/ascend-910c.md) |
| `2–25 MB` 小规模稠密 `W8A8_NZ` GEMM | `no-gain` / `reverted` | 相对 BF16 ND 慢 **`1.12x–3.00x`** | 小矩阵下 `W8A8_NZ` 反量化/布局转换开销超过带宽收益；仅大 LM Head 收益稳定 | [910C 档案](../wiki/hardware/ascend-910c.md) |
| `DECODE_ONLY_MC2=1` | `reverted` | 在 Atlas A3 上负优化 | `#24290` 为 A2（910B）专属路径，A3 不适用 | [910C 档案](../wiki/hardware/ascend-910c.md) |
| `MC2=3 + MTP1` 下 `HCCL_OP_EXPANSION_MODE=AI_CPU` | `reverted` | 相对 `AIV` 在长上下文降 **`-9.7%`** | 与无 `MC2=3+MTP1` 的 `DP1xTP2` 不同，`MC2=3+MTP1` 下需设 `AIV` | [910C 档案](../wiki/hardware/ascend-910c.md) |
| `enable_fused_mc2=3` 副作用与 `early_eos` | `partial` / 边界 | 自动关闭共享专家融合（`shared_experts.py:280/756`）；混合 16K chunked prefill（`ignore_eos=False`）现 **`8.8%–26.5%`** `early_eos`（`MC2=0` 为 **`0.00%`**；独立 5 prompt `C=5` 为 `5/5` 连贯） | 混合 16K 长短批处理下 `MC2=3` 存在早停敏感边界，须按业务场景启用并监控 | [910C 档案](../wiki/hardware/ascend-910c.md)、[推理排查树](../playbooks/inference-triage.md) |
| 废弃参数 `cudagraph_capture_sizes` | `failed` / 坑点 | 静默截断 `decode_cudagraph_capture_request_sizes` | 旧字段覆盖/钳制新解码捕获桶，导致大图档位失效 | [910C 档案](../wiki/hardware/ascend-910c.md)、[推理排查树](../playbooks/inference-triage.md) |
| Dual-DP 欠并发预热 | `failed` / 坑点 | 出现单次 **`11.1 s`** `ArgSort` rank 冷启动尖刺 | 预热并发低于 `max(C, dp_size*4)` 未触发全 rank 图/算子编译 | [910C 档案](../wiki/hardware/ascend-910c.md)、[推理排查树](../playbooks/inference-triage.md) |
| 丢弃的工程噪音（第 4 桶） | `drop` | — | 临时压测驱动脚本、日志解析与格式化胶水 | 不入库 |

## Atlas A3 HDK `25.5.1` PD 分离（`1P+1D` 冒烟记录，已暂停）
- **实证可行路径**：`ASCEND_ENABLE_USE_FABRIC_MEM=1` 可与 Mooncake 原生协同，暖态 D2D KV 传输实测 **`~58–73 GB/s`**。
- **必需启动约束（冒烟验证通过）**：设 `GBSA_PAGE_SIZE=128`（**省略 `--block-size`**）、两端一致 `kv_lease_duration=120`、开启 `--no-enable-prefix-caching`、`engram dp_shared_memory=false`、`--network host`、Proxy 健康探针 `/healthcheck`，并**省略 `--chat-template` 及 `--reasoning-parser` / `--tool-call-parser <model_parser>`**。
