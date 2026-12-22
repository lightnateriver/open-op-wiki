---
title: "Ascend 910C 35B-A3B 上 48-AIV AscendC PLE Conv 的 E2E 无收益复盘（单请求 Prefill 才命中）"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, memory-bw]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3) 4-Die 3P+1D on a 320-vCPU ARM64 host"
stack: "vLLM-Ascend (vLLM 65ada0c4) + CANN 9.3.0 + torch_npu 2.x + x114 AscendC ops (Apache-2.0)"
os_env: "Linux ARM64 container"
workload: "Qwen4-35B-A3B W4A8 pure BF16; 10K+16-image; mixed_prod_hybrid 16K; MME 2,374"
outcome: no-gain
status: verified
updated: 2026-12-17
tags: [ascend-910c, qwen4, ple, conv, ascendc, no-gain, prefill]
---

# Ascend 910C 35B-A3B 上 48-AIV AscendC PLE Conv 的 E2E 无收益复盘

> **归因边界**：基线为同 3P+1D 4-Die / 320-vCPU / 同镜像的 [GDN state_v_first=False case](2026-12-17-ascend-910c-gdn-prefill-state-v-first-false.md)，候选只新增 x114 48-AIV AscendC PLE conv opt-in。E2E 为单次 run，不宣称方差界。

## 1. 背景与候选

- Qwen4-35B-A3B 的 PLE short conv prefill（`K=4`、dilation `3`、`C=8192`）在 Triton `_ple_conv_kernel` 中按 `T * (C/512)` 发射大量 program。
- 参考 [xiaonaiping114/qwen4-1p1d-ttft](https://github.com/xiaonaiping114/qwen4-1p1d-ttft)（Apache-2.0, @xiaonaiping114）的 48-AIV AscendC 双缓冲 `ple_conv_prefill`，替换 Triton prefill 调用；写回仍复用原 `_ple_conv_writeback_kernel`。
- opt-in：`RSI_ASCENDC_PLE_CONV=1`，库路径由 `RSI_ASCENDC_PLE_CONV_LIB` 指定；默认关闭。wrapper 的 dispatch 条件包含 `state_indices.numel()==1`、`inputs.shape[0]>=256`、`inputs.shape[1]%1024==0`、`dilation in (3,4)`、BF16 等。

## 2. 微基准（单卡、单请求）

| T | C | dilation | Triton ms | AscendC ms | Δ | max_abs residual | max_abs state |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 2048 | 2048 | 4 | 0.328 | 0.251 | -23.5% | 4.88e-4 | 0.0 |
| 8192 | 8192 | 3 | 1.243 | 0.351 | -71.8% | 4.88e-4 | 0.0 |

- 两个路径包含相同的 clone/zero 开销；`4.88e-4` 约为该取值下 0.6 个 BF16 ULP，终态逐比特一致（0.0）。
- 微基准显示值得验证 E2E，但最终是否保留由下面的全栈单变量结果决定。

## 3. E2E 结果（同栈，仅新增 PLE conv opt-in）

| 指标 | baseline | +PLE conv | Δ |
|---|---:|---:|---:|
| Suite3 C=1 TTFT avg | 1226.71 ms | 1222.22 ms | -0.37% |
| Suite3 C=1 TTFT P95 | 1248.53 ms | 1231.16 ms | -1.39% |
| Suite3 C=1 TPOT avg | 10.03 ms | 10.48 ms | +4.49% |
| Suite3 C=16 TTFT avg | 4825.51 ms | 5285.65 ms | +9.54% |
| Suite3 C=16 TTFT P95 | 10890.53 ms | 12094.72 ms | +11.06% |
| Suite3 C=16 output tok/s | 59.14 | 55.45 | -6.24% |
| Suite2 6.15 QPS goodput/card | 244.977 | 245.677 | +0.29% |
| Suite2 5.75 QPS TTFT P95 | 2231.054 ms | 2405.089 ms | +7.80% |
| 全量 MME（2,374） | 2184.8193 | 2182.0016 | -2.82 pts（-0.13%，-0.36σ） |

- **命中证据**：3 份 Prefill 日志均出现 C=1 的 `HIT T=8192 C=8192 K=4 dilation=3 outer=True`；Suite2/C=16 出现 `MISS fallback: n_reqs=2`（guard 要求 `state_indices.numel()==1`）。
- MME `2182.0016`：`errors=0`、`unparsed=0`、yes/no `903/1471`、cjk drift 6、parsed 一致率 `91.45%`、prefix-3 `82.9%`，仍在 `±2σ` 无损带内。

## 4. 为什么没有 E2E 收益

1. **覆盖范围不足**：实际生产 prefill（Suite2、Suite3 的 C=16）多为 `n_reqs=2` 的批，wrapper guard 直接 `MISS`，所以这些主场景完全没有用上 AscendC kernel；Suite2 的 `+0.29%` 属于 run-to-run 噪声。
2. **只有 C=1 命中**：在唯一命中的单请求路径，TTFT 仅降 `0.37%`（P95 `1.39%`），TPOT 反而 +4.49%，单次 run 无法认定稳定收益。
3. **优化相关性**：PLE conv 的微基准节省在整条 prefill 中占比有限；当前 guard 又把多请求场景排除在外。

## 5. 结论与边界

- **结论：no-gain / 不保留为默认**。该 opt-in 在当前 A3 栈默认关闭，不进入默认发布配置。
- **何时别用**：多请求 prefill（`state_indices.numel()!=1`）不会命中；若只对 C=1 延迟敏感，需先做重复 E2E 确认，当前单次差异不能作为收益证据。
- **可继续的方向**：只有当 kernel 支持多请求 prefill 或重复 run 显示稳定 C=1 收益时再评估；当前仅保留 opt-in 作为实验开关。
- **来源**：基线 [GDN state_v_first=False case](2026-12-17-ascend-910c-gdn-prefill-state-v-first-false.md) · [纯 BF16 服务栈](2026-12-17-ascend-910c-pure-bf16-serving-stack.md)
