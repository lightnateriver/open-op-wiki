---
title: "Ascend 910C 35B-A3B 纯 BF16 服务栈：CG64 ACLGraph 崖修复、150 层预转置、Decode TextGR NZ Unleashed 与 v3 Async 里程碑"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, compute, memory-bw]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3) 4-Die 3P+1D and 8-Die 6P+2D on a 320-vCPU ARM64 host"
stack: "vLLM-Ascend (vLLM 65ada0c4) + CANN 9.3.0 + torch_npu 2.x"
os_env: "Linux ARM64 container"
workload: "Qwen4-35B-A3B W4A8 pure BF16 GDN/QSA/MoE; mixed_prod_hybrid 16K; 10K+16-image; MME 2,374"
outcome: success
status: verified
updated: 2026-12-17
tags: [ascend-910c, qwen4, cg64, aclgraph, bf16-pretrans, textgr, ascendc, mme]
---

# Ascend 910C 35B-A3B 纯 BF16 服务栈：CG64 图崖修复、150 层预转置、Decode TextGR NZ Unleashed 与 v3 Async

> **归因边界**：本页是 v1.0 里程碑之后的服务栈阶段结果（多步 `联合改动` + 单变量 2×2 MME 因子），与早前 48-AIV TextGR V2 / GDN W8A8 的里程碑页互补，不重复其结论。所有绝对吞吐都在 320-vCPU 同机、同一镜像上测得，禁止跨 192-vCPU 混算。
>
> **证据强度**：本页 E2E 点为单次 run（未做多轮重复），不宣称方差界；2×2 MME 为四臂单次测试。

## 1. 背景与瓶颈转移

- Qwen4-35B-A3B（40 层，30 层 GDN + 10 层 QSA，MoE）在该镜像走纯 BF16、opt-in 的服务栈。
- 早期瓶颈：`decode_cudagraph_capture_sizes` 只到 32，`MAX_NUM_SEQS=64` 时超过 32 并发会回退 Eager；150 个 BF16 线性层在每步前仍做动态转置；Decode TextGR 的 `FRACTAL_NZ` 路径被 Dynamo 在 M=8192 dummy trace 时静态折叠；需要把 3P+1D 扩到 6P+2D 以抬高整机吞吐。
- 目标：把「图覆盖 → 权重布局 → 动态 NZ 分发 → 多 P/D 扩容」逐段补齐，并用 2,374 题 MME 证明纯 BF16 不丢精度。

## 2. 分步消融与收益记录（均为 `联合改动`，除 2×2 因子外）

| 步骤 | 关键变更（脱敏参数/思路） | 拓扑 / 指标 | 结论 |
| :--- | :--- | :--- | :--- |
| Step 0 | Pure Stock 基线；冻结 3 连测均值 | MME `2186.23 ± 11.85`（`±2σ=[2162.5,2209.9]`）；业务矩阵 online_chat `234.66` / coding `151.54` / rag `74.34 tok/s/card` | 基线 |
| Step 1 | **CG64 `[1..64]` + `F1_MAX_TOKENS=192` + `MAX_NUM_SEQS=64`**；**150 层 BF16 预转置**；`GMU=0.95`、D-SK | 4P+2D 8.0 QPS PASS `195.95 tok/s/card`（总 `1175.69`）；6P+2D 12 QPS PASS `1437.39`（`179.67/card`），13 QPS raw `1692.5`；MME `2187.49`（`+0.11σ`, 0 err/unparsed） | >32 的 ACLGraph 崖消除，150 层 pretrans bit-exact |
| Step 2 | **3P+1D + AscendC TextGR V2 + LMHead Ownership Guard**（v11） | 5.65 QPS PASS `244.30/card`（总 `977.2`）；MME `2187.45`（`+0.10σ`, `unparsed=1`, `errors=0`） | 3P+1D 首次完整 MME 通过 |
| Step 3 | **v12：Dynamo-proof Decode TextGR NZ `max_rows=64` + AscendC v3 Async**（`RunOpApiV2`）；`DECODE_TEXTGR_NZ_PAD=1` | 6.15 QPS PASS `236.18/card`（总 `944.73`）；C=1 TPOT **`9.64 ms`**；5.75 QPS PASS `225.5/card` | Decode TextGR NZ 从被静态折叠变成实测生效；v3 async 降低主机下发 |
| Step 4 | **v13：6P+2D 8-Die scale-out**，复用同一 pure-BF16 栈 | 14.0 QPS PASS **`1804.78 tok/s`**（`225.60/card`）；C=1 TPOT `9.73 ms`；TTFT P95 `1911.8 ms`；TPOT P90 `30.65 ms` | 8-Die 单机近线性扩；`1804.78` 为该栈 14 QPS 好吞吐记录 |
| Step 5 | 业务场景矩阵：v11 3P+1D 对 Pure Stock 1P+1D | online_chat `234.66 -> 281.2`（`+19.8%`）；coding `151.54 -> 194.18`（`+28.1%`）；rag `74.34 -> 75.7`，TTFT P95 `3331 -> 1346 ms`（`-59.6%`） | 场景化收益与 TTFT 改善一致 |

### 2×2 MME 因子（1P+1D，单变量归因，`2,374` 题）

| 组别 | Prefill AscendC | Decode TextGR NZ | MME | errors / unparsed | C=1 / C=8 TPOT |
| :--- | :--- | :--- | ---: | ---: | :--- |
| D（对照） | v2 sync | OFF | `2192.35` | `0 / 2` | `11.86 / 12.70 ms` |
| B | v3_async | OFF | `2201.73` | `0 / 3` | `11.80 / 12.77 ms` |
| A | v2 sync | ON | `2163.74` | `0 / 3` | `10.61 / 10.82 ms` |
| C | v3_async | ON | `2173.71` | `0 / 0` | `10.85 / 11.76 ms` |

四臂都落入 `±2σ=[2162.5,2209.9]`；C 组零 unparsed。Decode NZ 带来的 TPOT 下降约 `-10.5%…-14.8%`，并保留 v3 async 的主机异步收益。

## 3. 无收益 / 负优化 / 失败回滚记录

| 尝试 | 结果 | 观测 | 根因 / 处理 | 是否已反哺 |
| :--- | :--- | :--- | :--- | :--- |
| 同时打开 `LMHEAD_PRETRANS=1` 与 Dense W8A8 | `reverted`（修复后消除） | 192-vCPU MME `2130.52 / 2146.29` | LMHead 被 W8A8 与 pretrans 双重武装；Guard 跳过 pretrans 后回到 `2166.94`（`+0.59%` vs 192 stock，0 err/unparsed） | 已写成 ownership guard |
| >32 并发沿用旧图桶 | `failed`（已修） | 超过 32 回退 Eager，吞吐尖峰 | `decode_cudagraph_capture_sizes` 未覆盖 C=64；用 CG64 + 把 `F1_MAX_TOKENS` 设到 192 | 已修 |
| Dynamo 在 dummy M=8192 trace 时按 `shape[0] <= 256` 折叠 `_can_mix_textgr_nz()` | `failed`（已修） | 预转置 `~726 MiB` NZ 权重但实际走 stock `text_gated_residual` | 图捕获 M=1..64 分支被死代码化；改成 shape-agnostic 动态分发 | 已修（vllm-ascend #26670） |
| 同一 192-vCPU 上两次 MME 方差 | 测量噪声警示 | `+15.77 pts`，`160/2374` 题翻转（temperature=0） | 精度门禁必须多连测 + 分项分布 + 逐题一致率，不能只看单次总分 | 已登记 |

## 4. 可复用规律与反哺清单

- **ACLGraph 桶必须覆盖实际并发上限**：`MAX_NUM_SEQS` 提高后同步扩展 `decode_cudagraph_capture_sizes`（本栈到 64）；图外回退会把吞吐收益全部吃掉。
- **纯 BF16 预转置**：150 个真实 BF16 线性层一次性预转置，数值不变（`maxdiff=0`），消除每 step 的转置开销；LMHead 不应被 dense W8A8 与 pretrans 双重武装。
- **Dynamo 期的 shape 条件不要做静态裁剪**：编译 trace 的形状（M=8192）可能比运行时图桶（M=1..64）大；用动态 shape-agnostic 条件，避免把 NZ 路径折叠掉。
- **Decode TextGR NZ + AscendC v3 Async 要成对做 2×2 MME 归因**：二者都落入无损带，不能只凭单次总分宣称无损。
- **扩展性**：3P+1D（4-Die）→ 6P+2D（8-Die）近线性放大；同为 `6P+2D` 时 12→14 QPS，好吞吐从 `1437` 到 `1804.78 tok/s`，需同时盯 `TTFT P95` 与 `ITL P99`。
- **开放项**：`6P+2D` 的 `v13` 未单独跑全量 MME（精度由 1P+1D 2×2 因子与同栈 v11 全量 MME 支撑）；跨 192-vCPU 的主机未做本栈全套复核。

## 5. 相关条目

- [Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md)
- [35B-A3B 混合 GDN/MoE VLM 三线融合生产推理服务](2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
