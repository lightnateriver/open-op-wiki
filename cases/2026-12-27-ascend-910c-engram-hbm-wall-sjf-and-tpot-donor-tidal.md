---
title: "Ascend 910C (Atlas A3) 64GB Engram HBM 墙、TASK_QUEUE_ENABLE 单变量反证、Rust Auto-SJF 与 TPOT 余量捐赠潮汐首破 A 级（81.08）复盘"
domain: inference
granularity: L4
accelerator: npu
chip: 910c
interconnect: [hccs, roce]
bottleneck: [memory-cap, queueing, launch-bound, compute]
model_arch: moe
hardware: "Atlas A3 (Ascend 910C, 8 dies, 64 GiB HBM/Die, 376 TFLOPS BF16/Die, 1.60 TB/s HBM BW)"
stack: "CANN 9.3.0 / vLLM 0.35.0 / vLLM-Ascend / MooncakeConnectorV2 / ECCPUConnector / Pure Rust rsi-pd-router V2.18"
os_env: "Linux aarch64"
workload: "Qwen4-35B-A3B-W4A8 CC-Bench v2.1 (8 subsets x 3 rounds, c=48 / 6 req/die, MTP=2 + ACLGraph FULL_DECODE_ONLY)"
outcome: success
status: verified
updated: 2026-12-27
tags: [ascend-910c, qwen4, engram, hbm-wall, task-queue, sjf, tidal-rebind, mfu, mbu, cc-bench, mooncake, tp2-bug]
sources: []
---

# Ascend 910C（Atlas A3）：64GB Engram HBM 墙、Rust Auto-SJF 与 TPOT 余量捐赠潮汐首破 A 级复盘

## 核心结论摘要
1. **Atlas A3 `c=48` 首次突破 `A` 级（`81.08 A`，`errs=0` / 2,448 reqs）**：在 `CC-Bench v2.1` 逐轮冷隔离严苛基准下，综合指数从 `DP=8 Stock 41.19 (D)` → `5P+3D Stock 68.07 (C)` → `Opt 68.29 (C)` → `Rust SR-BRing 71.91 (B)` → `Auto-Tidal v5 76.66 (B)` → **`S9 (6P+2D + ECCPUConnector + Rust Auto-SJF + TPOT 余量捐赠潮汐) 81.08 (A)`**（较 `v5` 净增 **`+4.42` 分**，较原生 PD 净增 **`+13.01` 分**，跨硬件榜同步由 `54.47 (D)` 跃升至 `57.11 (C)`）。
2. **64 GiB HBM Engram 显存墙硬边界（必须 `engram_cpu_offload=true`）**：在 64 GiB 910C 单卡 `TP=1` 部署中，若沿用 96 GiB 950DT 的 `engram_cpu_offload=false`，Engram 词表独占 **`19.34 GiB`** HBM，将 `Available KV cache memory` 从 **`24.46 GiB`（`827K` tokens）骤砍至 `5.12 GiB`（`173K` tokens）**，引发剧烈 KV 抢占（`TTFT P95 880ms → 4624ms`，`TPOT P95 21ms → 48ms`）。跨代配置统一遵循 `COMMON_OPTIMAL_PROFILE + 证据化 HW_DELTA_OVERRIDES`，对 64 GiB 910C 锁定 `engram_cpu_offload=true`。
3. **潮汐感知动态 $\bar{N}_P/\bar{N}_D$ MFU/MBU 遥测揪出隐形算力锁死**：通过每秒轮询路由 `/stats` 对活跃池宽做时间积分，实测揭示 `v5/S7` 在重 Prefill 子集期间长期滞留 `4P+4D`（`adv_code_agent` $\bar{N}_P=4.20$，`TTFT95=4192ms`，池内有效 MFU `41–54%`），而 Decode 端极其宽裕（`TPOT95=19–21ms << 35ms SLA`，`dMBU` 仅 `5.4–6.2%`）。引入**投影安全 TPOT 余量捐赠机制**（当实测 `EWMA TPOT <= 0.72 * SLO` 且捐赠 1 卡后投影负载 `d_reqs * N_D / (N_D - 1) <= 0.85 * d_overload_reqs` 时允许 `D→P` 归还）并配合 `6P+2D` 初始态，实现无抖动 `6P+2D ↔ 4P+4D` 双向自适应弹性。
4. **纯 Rust 零克隆自动 SJF 优先级注入（`--auto-sjf-priority`）**：仅在引擎开启 `--scheduling-policy priority` 而无客户端显式 `priority` 字段时会退化队列调度；在路由层基于保守 token 估算就地注入分层优先级（`<=512 → -20`，`<=2048 → -10`，`>2048 → 0`），零深拷贝消除短长混跑头阻，将 `high_mixed_interference` 从 `76.7% / 6.93 QPS (TTFT95 3230ms)` 推升至 **`85.1%–86.1% / 7.96 QPS (TTFT95 2482ms, -23.2%)`**。

## 单变量消融实测表（8×Ascend 910C，`c=48`，`0` 报错）

| 实验臂 | 关键单变量改动 | 独立分 | `basic_short_chat` | `adv_multimodal` | `high_hotspot_skew` | `high_mixed_interference` | `high_tidal_phase_shift` |
|---|---|---:|---:|---:|---:|---:|---:|
| `v5`（历史最优） | `5P+3D + Auto-Tidal v5` | 58.90 | 93.4% / 13.21 | 71.2% / 9.41 | 37.5% / 3.37 | 76.7% / 6.93 | 39.4% / 2.20 |
| `S6` (`TQ=0` 反证) | `+EC(2GB) + Auto-SJF + TASK_QUEUE_ENABLE=0` | 59.46 | 81.9% / 11.86 | 52.1% / 7.05 | 41.3% / 3.79 | 80.2% / 7.42 | 43.8% / 2.51 |
| `S7` (`TQ=1` 恢复) | 单变量恢复 `TASK_QUEUE_ENABLE=1` | 61.77 | 90.6% / 13.17 | 63.2% / 8.22 | 42.0% / 4.04 | 84.4% / 7.84 | **45.4% / 2.63** |
| `S8` (TPOT 捐赠) | `+TPOT-Donor 0.72` | 62.60 | 91.0% / 13.45 | 67.7% / 8.97 | **47.9% / 4.58** | **86.1% / 7.96** | 42.6% / 2.43 |
| `S9` (`6P+2D` 满血) | 初始 `6P+2D` + `TPOT-Donor 0.72` | **62.82 (81.08 A)** | **92.4% / 13.09** | **70.8% / 9.46** (峰 83.3%) | 47.2% / 4.44 | 85.1% / 7.94 | 43.8% / 2.52 |

## 两项明确负结果排雷边界
1. **`TASK_QUEUE_ENABLE=0` 仅适配自研 C++ 发射引擎，不可直接照搬至 vLLM-Ascend Eager Prefill**：实测单变量对比 `S6 (TQ=0)` vs `S7 (TQ=1)` 证实，在 PyTorch/vLLM-Ascend 910C 上关闭异步任务队列会增加约 **`~100 ms`** 主机派发延迟，导致短对话（`944ms → 852ms`）与多模态（`930ms → 893ms`）越过 `800ms` TTFT SLA 悬崖（SLA 分别暴跌 `-8.7 pp` 与 `-11.1 pp`）。
2. **`Qwen4-35B-A3B` W4A8 在 910C 芯内 HCCS `TP=2` Prefill 触发 `EI0005` 失败**：以 `2×TP2-P + 4×TP1-D`（`MooncakeConnectorV2` 非对称 `tp_size=2→1`）启动时，在 `determine_available_memory` 阶段触发 `HcomAllReduce` 秩间元素数不一致（`56623104` vs `75497472`，精确 `3:4` 比例），属当前 `Qwen4Exp` `TP=2` 初始化路径已知硬边界，生产部署应保持 `TP=1` PD 分离。
