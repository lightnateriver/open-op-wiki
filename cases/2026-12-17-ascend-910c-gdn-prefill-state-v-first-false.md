---
title: "Ascend 910C 35B-A3B GDN Prefill 边界态转置（state_v_first=False）：Kernel→E2E→MME 单变量复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [memory-bw, launch-bound]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3) 4-Die 3P+1D on a 320-vCPU ARM64 host"
stack: "vLLM-Ascend (vLLM 65ada0c4) + CANN 9.3.0 + torch_npu 2.x"
os_env: "Linux ARM64 container"
workload: "Qwen4-35B-A3B W4A8 pure BF16 GDN path; mixed_prod_hybrid 16K; 10K+16-image; MME 2,374"
outcome: success
status: verified
updated: 2026-12-17
tags: [ascend-910c, qwen4, gdn, prefill, state-layout, mme, lossless]
---

# Ascend 910C 35B-A3B GDN Prefill 边界态转置（state_v_first=False）单变量复盘

> **归因边界**：E2E 绝对值只适用于本页 4-Die 3P+1D / 320-vCPU 组合；跨硬件与其他拓扑不可直接照搬。下面的 E2E 对比在同一栈内只开启 GDN 开关，为单变量（对照栈 3P+1D 已含 Decode TextGR NZ 与 AscendC v3 Async）。

## 1. 背景与优化目标

- Qwen4-35B-A3B：40 层，30 层 GDN + 10 层 QSA，256 路由专家；在 Atlas A3 910C 上以纯 BF16 GDN 路径跑 3P+1D 4-Die。
- FLA NPU 的 A2/A3 `chunk_gated_delta_rule_fwd` 默认 `state_v_first=True`：对外保持 (K,V) 状态布局，但在每个 chunk 的递推中都做中间态转置。
- 目标：保持 adaptor 对调用方 `[N, Hv, Dk, Dv]` 合同不变，改用 kernel 的 `state_v_first=False`，仅在初始/终态各做一次边界转置。

## 2. 瓶颈诊断证据

- 30 层 GDN Prefill 单变量微基准（Hk=16, Hv=32, D=128, chunk=64）：`state_v_first=False` 相对 `state_v_first=True` 在 T=8192 省 10.38 ms、T=14144 省 19.60 ms（约 -14.4%）；输出与终态最大绝对误差 `0.0e+00`（逐比特一致）。
- E2E 单变量（同一 4-Die 3P+1D 栈，仅新增 `VLLM_ASCEND_QWEN4_GDN_PREFILL_VFIRST_FALSE=1`）：
  - 6.15 QPS：goodput/card 236.18 -> 244.98（总 944.73 -> 979.91 tok/s，+3.72%）；TTFT P95 1774.0 -> 1700.8 ms（-4.1%）；TPOT P90 32.15 -> 31.71 ms（-1.36%）；ITL P99 73.0 -> 72.9 ms。
  - 5.75 QPS：goodput/card 225.50 -> 229.70（+1.86%）；TTFT P95 2431.0 -> 2231.1 ms（-8.2%）；TPOT P90 28.29 -> 28.74 ms（+1.57%）。
  - 全量 2,374 题 MME：2184.8193，相对 Pure Stock 3 次均值 2186.23 ± 11.85 为 -0.12σ；`errors=0`、`unparsed=0`、Yes/No=910/1464、parsed 一致率 91.36%、首三字一致率 82.43%。
  - 代价：6.15 QPS J/tok 0.7352 -> 0.7393（+0.56%）；5.75 QPS J/tok 0.7901 -> 0.7644（-3.25%）；功耗与吞吐使用同一 cohort wall window。
- 副作用/噪声：Suite3 10K+16 图 C=1 TTFT 1275.6 -> 1226.7 ms（-3.8%），但 C=1 TPOT 9.64 -> 10.03 ms（+4.0%）；C=16 平均 TTFT 4336.9 -> 4825.5 ms（+11.3%、P95 +19.6%），但中位 3922.7 -> 3262.4 ms（-16.8%）。C=16 尾部波动列为复测/归因项，尚未作为定论。
- **证据强度**：单次候选 run 对单次对照 run（同机、同镜像、4-Die 3P+1D）；未做多轮重复 E2E。因此只把本配对的 `+3.72% goodput / -4.1% TTFT P95` 作为该次单变量结论，不宣称方差界；Suite3 C=16 尾部异常留待复测。

## 3. 分步消融与收益记录

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏参数/思路） | 关键指标 1：TTFT P95 (6.15 QPS) | 关键指标 2：goodput | 副作用（精度/能量） | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 0 | Baseline | 基线 | 3P+1D 4-Die，Decode TextGR NZ + AscendC v3 Async，`state_v_first=True` | 1774.0 ms | 236.18 tok/s/card（944.73 total） | — | 基线 |
| Step 1 | GDN prefill 边界态转置 | `单变量` | adaptor 只转置 initial/final state，kernel 传 `state_v_first=False`；opt-in 开关；`SKIP_WORKER_PATCHES=1` 下 by-path loader | 1700.8 ms（-4.1%） | 244.98 tok/s/card（979.91 total，+3.72%） | MME 2184.8193（-0.12σ、0 err、0 unparsed）；6.15 QPS J/tok +0.56% | 保留 |

- 额外通过点：5.75 QPS goodput +1.86%、TTFT P95 -8.2%。

## 4. 尝试但无收益 / 失败回滚记录

| 尝试的优化项 | 结果 | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| 用 Suite3 C=16 的 P95 单点判定回归 | `no-gain` 结论暂缓 | P95 +19.6%，但 P50 -16.8%、均值 +11.3% | 单次测量受并发/MTP 接受率等尾部噪声影响，不能归因 | 暂不升格，标记待复测 |
| 同步修改 A5 arch35 的 GDN 路径 | 未实测 | — | 只有 A2/A3 910C 有实机证据，A5 未做资格化 | 不改 A5 路径，保持边界 |

## 5. 提炼的可复用规律与反哺清单

- **状态布局边界**：把“每个中间 chunk 的一次转置”改成“仅首尾边界态的一次转置”，适用于 FLA GDN prefill 的 (K,V)/(V,K) 布局；调用方合同不变。
- **实现要点**：`initial_state.transpose(-2,-1)[keep_meta]` 的 advanced indexing 结果已是 contiguous (V,K)，无需再加一次 `.contiguous()`；`final_state` 的 `.contiguous()` 只在无 `keep_meta` 分支需要，有 `keep_meta` 时原地 scatter 到 contiguous clone 即可。
- **加载要点**：当 `SKIP_WORKER_PATCHES=1` 时，新 worker patch 需要单独的 by-path loader；`opt-in` 默认关闭，不破坏 Stock 基线。
- **Gate**：全量 2,374 题 MME 必须同时看 `errors`/`unparsed`/Yes-No 分布/逐题 parsed 与首三字一致率；本项 2184.8193（-0.12σ）、0 error、0 unparsed。
- **上游**：vllm-ascend `#26755`（`[Performance][Qwen4Exp] Transpose only GDN prefill boundary states`），已包含现有 CPU UT 更新。
- **开放项**：Suite3 C=16 尾部重复测量与归因；A5 资格化；跨 192-vCPU 主机的独立复核（禁止混算）。

## 6. 复现 与相互引用

- 运行：`VLLM_ASCEND_QWEN4_GDN_PREFILL_VFIRST_FALSE=1` 仅加在 Prefill 端；对照/候选除该开关外完全一致。
- 指标口径：`mixed_prod_hybrid 16384`、160 req、6.15 QPS 通过；MME `2,374`、`enable_thinking=false`、无人工截断。
- 互链：[Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md) · [35B-A3B 三线融合生产推理服务](2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
