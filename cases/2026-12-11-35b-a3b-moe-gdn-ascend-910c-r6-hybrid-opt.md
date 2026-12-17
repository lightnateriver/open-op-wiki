---
title: "2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 6（D3/D4_final、early_eos 根因与 SLA 边界）"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, comm, memory-bw, os-sched, memory-cap]
model_arch: [moe, vlm]
hardware: "2x Ascend 910C (Atlas A3 Same-Die, DP2xTP1+EP2, HCCS)"
stack: "vLLM-Ascend (Atlas A3) + CANN (HDK 25.5.1) + torch_npu"
os_env: "Linux / ARM64 container (cgroup v2, nr_throttled=0)"
workload: "35B-A3B W4A8 混合 GDN/QSA/MoE/mHC VLM；Same-Die DP2 合成压测（decode_tput/mixed_interference/longctx_qsa）、Suite 2 mixed_prod 4 档 QPS（0.5/1.0/2.0/3.0）、MB=1024..4096 扫描与 Direct Full MME（2,374 题）"
outcome: success
status: verified
updated: 2026-12-11
tags: [ascend-910c, moe, gdn, dp2, fused-mc2, early-eos, chunked-prefill, host-opt, sla-boundary]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
---

# 2×Ascend 910C 混合 GDN/MoE 35B-A3B Round 6（D3/D4_final、early_eos 根因与 SLA 边界）

> **续篇说明**：本案承接 [Round 5 复盘](2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md) 与 [Round 1–4 复盘](2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md)，完成 `D3` / `D4_final` 递进收官、`early_eos` 根因定性与两条修复路径实证、Hybrid `ITL P99` 物理边界扫测及 `D4_final` 全量 MME 精度验收。

## 1. `early_eos` 根因定性与两条实证修复路径
- **二分隔离排除 Dev #1 & #2**：单变量关闭 `enable_fused_mc2` 保留两项源码改动的对照 **`H6_b0_gdnfix_w8a8`**（`MC2=0 + GDN_INDEX_RACE_FIX=1 + DENSE_W8A8=1`）在全部 4 档 QPS 下均录得 **`0.00%` `early_eos`**，证实 Dev #1（16-slot GDN 环修复）与 Dev #2（LM Head `W8A8_NZ`）本身干净无早停副作用。
- **真正触发源**：`CANN MegaMoe (enable_fused_mc2=3)` 在 `MAX_NUM_BATCHED_TOKENS=4096` 混合 chunked prefill 调度下诱发 **`11.8%–23.5%`** 早截断。
- **两条已验证修复方案**：
  1. **降批窗至 `MAX_NUM_BATCHED_TOKENS=2048`（`D4_final`，推荐 Hybrid 帕累托最优）**：`0.5 / 1.0 / 3.0 QPS` 下 **`early_eos 0.00%`**，`2.0 QPS` 下降至 **`2.94%`**，同时大幅压低长尾延迟（`ITL P99` 降 **`-39%..-48%`**）。
  2. **显式开启 Decode-Only MC2 开关（opt-in，仅在 Decode 路径启用融合 MC2）**：在 `MB=2048` 下全部 4 档 QPS 均实现 **`0.00%` `early_eos`**，代价是 Atlas A3 上 **`-7%..-12%`** 吞吐折衷。

## 2. Round 6 递进档位（`D3` & `D4_final`）与对比基线
> 所有百分比均显式标注对照分母（`S0` / `B0` / `B0_mb2048`）；`D3`、`D4_final` 属多配置联合档位，单变量/分档边界见第 3 节。

| 档位 | 配置组成 | 归因类型 | 关键吞吐与延迟指标（显式分母） | 精度 / 早停表现 | 定位 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`D3`** (`H6_d2_hostopt_mem92`) | `D2 + enable_cpu_binding=true + GC_FREEZE=1 + SYNC_OPT=1 + gpu_memory_utilization=0.92` | `联合改动` | 短输出峰值 **`403.85 tok/s/c`**（总计 `807.70`，相对 `B0` **`+8.57%`** / 相对 `S0` **`+72.8%`**）；`TTFT Mean 479.8 ms`（相对 `S0` **`-64.0%`**）；`prefill_ttft (8K)` **`55.3 tok/s`**（相对 `S0 35.8` **`+54.4%`**，`TPOT -59.6%`）；`TPOT P50 17.38 ms`；KV `32.64 GiB` | 承接 `D2` Direct MME `2194.90/2800`（`+2.37%` PASS）；`MB=4096` 仍存在 `MC2=3` 混合 chunked prefill `early_eos` 边界 | **短序列与 8K 峰值参考** |
| **`D4_final`** (`D3 + MB=2048`) | `D3 + MAX_NUM_BATCHED_TOKENS=2048` | `单变量`（相对 `D3`）/ 联合交付档 | `decode_tput` **`395.02 tok/s/c`**（总计 `790.04`，相对 `S0` **`+69.0%`** / 相对 `B0_mb2048` **`+8.9%`**）；`mixed_interference` **`225.87 tok/s/c`**（相对 `B0_mb2048` **`+25.8%`**，`ITL P99 219.17 ms` 较 `B0` **`-44.1%`**）；`prefill_ttft (8K)` **`49.0 tok/s`**（相对 `B0_mb2048 33.3` **`+47.2%`**，`TTFT 1438.7 ms` 较 `B0_mb2048 -30.9%`，`ITL P99 228.7 ms` `-42.2%`）；`longctx_qsa` **`37.08 tok/s/c`**（相对 `B0_mb2048` **`+31.1%`**，`ITL P99 240.85 ms` 较 `B0` **`-48.4%`**） | Suite 2 `mixed_prod`：`0.5 QPS` **`100.00%`** 单请求 SLA 通过（`34/34`，`TTFT P95 2455.81 ms`, `TPOT P95 33.37 ms`, `ITL P99 233.01 ms`, `early_eos 0.00%`）；`1.0 QPS` **`141.61 tok/s/c`**（`61.76%` 通过，`0.00%` eos）；`3.0 QPS` `0.00%` eos，`2.0 QPS` `2.94%` eos | **Hybrid 生产交付帕累托最优** |

### NPU 利用率全链路跃升与分层诚实归因
- **4 轮实测 Profiling 稳态 Decode NPU 有效算力轨迹**：`Stock (S0) 33.3% (WAIT 66.7%)` → `R1 Overlap 58.7% (41.3%)` → `R2 DP2+MTP1+SuperKernel+MC2 93.4% (6.6%)` → **`终版 (+4×W8A8_NZ) 96.65% (WAIT 3.35%, HCCL 阻塞 0.00%)`**。
- **诚实来源归因**：框架自带能力（`DP2×TP1+EP2`、`OMP=4/AIV`、`MTP=1`、`SuperKernel`）贡献大盘吞吐主力（`+27%..+59%`）并将利用率推至 `93.4%`；自研与工程代码主要提供**稳定性解锁**（`GDN 16-slot` 环形缓冲消除 `16/32→0/32` `507035` 崩溃以安全启用 `MC2=3`；`MB=2048 / Decode-Only MC2` 消除 `early_eos`）及局部精抠（`4× W8A8_NZ +1.5%..+2.8%`；`GC_FREEZE+SYNC_OPT+cpu_binding+0.92 KV` 短交互首字 `-15.4%` / 8K `+28.9%`）。当前 `MegaMoE 40.3% + SuperKernel 22.5%` 处于 CANN 闭源底层核，下一阶段需 AscendC 底层算子自研或切换 PD 分离。

## 3. Hybrid SLA 物理边界与 `no-gain` 阈值（`MB=1024..4096` 扫描）
- **`MB=1024/1536/2048/4096` 扫描实证**：
  - **`MB=1024`**（`reverted` / `no-gain` 边界）：4× 切分 chunking 开销反噬 **TTFT 与 TPOT**，综合劣于 `MB=2048`。
  - **`MB=2048`（`D4_final`）**：Hybrid 形态帕累托最优点（兼顾吞吐、`early_eos` 抑制与 `ITL P99 -39%..-48%` 改善）。
  - **`200 ms` `ITL P99` 物理硬边界**：在整个 `MB=1024..4096` 扫描区间内，Hybrid chunked-prefill 架构的 `ITL P99` 始终落在 **`205.9–233.0 ms`**；**低于 `200 ms` 的严格 `ITL P99` SLA 无法靠 Hybrid 调小 `MB` 达成，必须切换 PD 分离架构**。
- **Decode-Only MC2 开关边界（`partial` / 权衡项）**：虽可在 `MB=2048` 下将全部 4 档 QPS `early_eos` 压至 `0.00%`，但在 Atlas A3 上带来 **`-7%..-12%`** 吞吐损失；仅在业务要求 4 档 QPS 绝对零早停且可接受吞吐折衷时启用。

## 4. Direct Full MME 全量精度门禁（2,374/2,374，`enable_thinking=false`，0 错误）
| 档位 | 总分（`/2800`） | Perception | Cognition | Macro Acc | 相对 Stock `B0`（`2144.09`） | 门禁结果 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`D4_final`** | **`2168.88`** | `1527.45` | `641.43` | `84.69%` | **`+1.16%`** | **PASS** |
| **`D2`** | **`2194.90`** | `1548.83` | `646.07` | `85.38%` | **`+2.37%`** | **PASS** |
