---
title: "vLLM Recipes Agent API 与跨硬件配方实证校准"
domain: inference
granularity: L2
accelerator: [gpu, npu]
chip: [910c, 910b, 950, h100]
interconnect: [hccs, nvlink, pcie, any]
bottleneck: [launch-bound, comm, memory-bw]
model_arch: [moe, dense, vlm]
hardware: "NVIDIA GPU (H100 等) vs Ascend NPU (910C Atlas A3 / 910B / 950)"
stack: "vLLM >= 0.36.0 / vLLM-Ascend / CANN"
status: verified
updated: 2026-12-17
tags: [vllm-recipes, llms-txt, cross-hardware, moe, mtp, cudagraph, ascend-910c, h100]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
---

# vLLM Recipes Agent API 与跨硬件配方实证校准

## 一句话结论
> `https://recipes.vllm.ai` 为 Agent 提供了机器可读的 `llms.txt`、`.md` 与 `.json` 配方接口，可快速获取各模型在不同硬件/策略下的 `vllm serve` 起步命令；但**跨平台或非同代配方（如 NVIDIA/AMD 的 `MTP=3 + nvfp4 + VLLM_USE_RUST_FRONTEND=1` 迁至 Ascend 910C A3）只能视作 `hypothesis`**，必须按目标硬件实测校准边界（910C 实测需收紧为 `DP2xTP1+EP2, OMP=4, MTP=1, MB=4096, enable_fused_mc2=3` 等）。

## 适用前提（When to use）
- **主导瓶颈**：新建服务起步选型、多硬件参数基线对齐，以及需要程序化拉取官方模型服务命令、环境变量与已知坑点时。
- **Agent 访问协议**：
  - 全库目录与协议入口：`https://recipes.vllm.ai/llms.txt`（及 `https://recipes.vllm.ai/models.json`、`https://recipes.vllm.ai/api`）；
  - 单模型页面转机器可读格式：在页面 URL 路径后直接追加 `.md` 或 `.json` 并保留查询参数（`hardware`、`strategy`、`variant`、`features`、`preset`），例如：
    - `https://recipes.vllm.ai/<org>/<model>`
    - `https://recipes.vllm.ai/<org>/<model>.md?hardware=ascend_910c&variant=ascend_w4a8&strategy=single_node_tp&preset=a3_single_node`
    - `https://recipes.vllm.ai/<org>/<model>.json?hardware=<target_gpu>`

## 多硬件与平台适配矩阵（Hardware Matrix）
> 以 35B-A3B 混合 GDN/QSA/MoE VLM 为例对比上游 `recipes.vllm.ai` 默认配方与 Ascend 910C 实证边界：

| 平台 / 芯片 | 对应配方 / 关键开关 | 实证状态 | 典型表现与要点 | 平台特有坑点 / 校准边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA GPU (`h100` 等) & AMD (`mi350x / mi355x`) | `VLLM_USE_RUST_FRONTEND=1`、`--kv-cache-dtype nvfp4`、`--attention-config.indexer_kv_dtype fp8`、`MTP=3 + index_share_for_mtp_iteration=true`、`--enable-prefix-caching` | `seed`（上游配方基准） | 支持低精度 FP8/FP4 的 GPU 上游配方开启低比特 KV 压缩长上下文显存，配合 Rust 前端与 3-token MTP | 属 NVIDIA/AMD 硬件路径，**不可直接当作 Ascend 910C 的 `verified` 配置照搬** |
| Ascend NPU (`910c` Atlas A3 双 Die) | 上游 `a3_single_node` 预设为 `TP2+DP1, MTP=3, MB=8192, enable_shared_expert_dp=true, enable_fused_mc2=0`；**实证调优栈 `S6`→`D4_final`** 改用 `DP2xTP1+EP2, OMP=4, MTP=1, MB=2048`（混合场景帕累托最优）, `SuperKernel [1,2,4,8,12,16,32], GDN_INDEX_RACE_FIX=1 + enable_fused_mc2=3 + W8A8_NZ LM Head + cpu_binding/GC_FREEZE/SYNC_OPT/gmu=0.92` | `verified` | `S6` 相对 `S0` `decode_tput +70.7%`、`prof-r3` `WAIT% 66.7% -> 3.35%`；Round 6 **`D4_final`（`MB=2048`）** 相对 `S0` `decode_tput +69.0%`（相对 `B0_mb2048` `+8.9%`），`mixed_interference +25.8%` / `longctx_qsa +31.1%` vs `B0_mb2048`（`ITL P99 -44.1%/-48.4%` vs `B0`），`0.5 QPS` `100%` 单请求 SLA 通过、MME `2168.88/2800`（`+1.16%` PASS）；双机 `1P1D` PD 分离将 `1.0 QPS ITL P99` 压降 6× 至 `33.7–34.4 ms` | 1) `MTP=2/3`、`MB=8192` 反退化，`MB=1024` 因 4× 切分反噬 TTFT/TPOT；2) `MC2=3 + MB=4096` 在混合 chunked prefill 现 `11.8%–23.5%` `early_eos`，须降 `MB=2048`（或 opt-in 开启 Decode-Only MC2 开关折衷 `-7%..-12%` 吞吐）；3) Hybrid `ITL P99` 物理下界 `205.9–233.0 ms`，`<200 ms` 需 PD 分离 |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益与跨平台误套（No-Gain / Regression）
- **照搬 NVIDIA/AMD 的 `MTP=2/3 + index_share_for_mtp_iteration=true` 与 `MB=8192` 到 910C Hybrid `C=16`**：实测 `pos2 < 20%`、ITL P99 恶化 **`+56%`**（Round 1–4 亦实证 `MTP=2/3` 长文本吞吐分别 `-9.72% / -5.37%`，`MB=8192` 相对 `4096` 短 `-6.66%` / 长 `-11.14%`）。应降回 `MTP=1` + `MB=2048`（混合场景帕累托最优，同时修复 `MC2=3` 早停并压低 `ITL P99`；过小至 `MB=1024` 会因 4× chunking 损伤 TTFT/TPOT）。关联实证：[Round 5 复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md)、[Round 6 复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md)。
- **在 EP=2 下沿用 `enable_shared_expert_dp: true`**：Round 1–4 实测相对基线短 `-1.83%` / 长 `-1.32%`；且与 `enable_fused_mc2=3` 互斥。关联实证：[Round 1–4 复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md)。
- **忽略配方中废弃参数兼容与预热并发**：保留旧 `cudagraph_capture_sizes` 会静默钳制 `decode_cudagraph_capture_request_sizes`；Dual-DP 配置若未用 `>= max(C, dp_size*4)` 全并发预热，会出现单次 **`11.1 s`** `ArgSort` rank 冷启动尖刺。

## 关键配置与落地要点
1. **拉取校验**：用 `curl -sSL "https://recipes.vllm.ai/<org>/<model>.md?hardware=...&preset=..."` 拉取配方后，先核对输出顶部的 `Configuration:` 行，防止未知参数静默回退到默认 GPU 配置。
2. **Ascend A3 PD 冒烟差异**：在 `1P+1D` Mooncake 验证中，需设 `ASCEND_ENABLE_USE_FABRIC_MEM=1`、`GBSA_PAGE_SIZE=128`（省略 `--block-size`）、`kv_lease_duration=120`、`--no-enable-prefix-caching`、`engram dp_shared_memory=false`，且当前验证路径须省略 `--chat-template` 与 `--reasoning-parser`/`--tool-call-parser <model_parser>`。

## 验证方式与观测指标（How to verify）
- **必看指标**：跨硬件迁移必须用目标卡全并发预热后对比 `decode_tput`、`mixed_interference`、`ITL P99`、全量精度门禁（如 MME）及 `early_eos` 比例。
- **Profiler 证据**：结合 `msprof` / `torch_npu.profiler` 核对稳态 `WAIT%` 与捕获桶实际命中，确认未被废弃参数截断或发生图外 eager 回退。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [NVIDIA H100 硬件约束档案](../hardware/nvidia-h100.md)
- 关联技术页：[Ascend 1P1D 解码全图捕获、MTP 与 HCCS 调优](npu-ascend-vllm-pd-decode-graph-and-hccs.md)
- 正向与边界实证：[Round 1–4 消融复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md)、[Round 5 消融复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md)、[Round 6 收官复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md)、[三线融合生产推理与双机复核](../../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
- 外部接口：`https://recipes.vllm.ai/llms.txt`、`https://recipes.vllm.ai/models.json`
