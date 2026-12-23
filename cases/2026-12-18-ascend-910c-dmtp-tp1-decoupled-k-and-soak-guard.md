---
title: "Ascend 910C 35B-A3B 单卡 TP=1 DMTP 解耦校验深度 K=2/3、TODO(#59537) FULL 图截断修复、Sim-to-Silicon 验证与混沌长稳复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: single-card
bottleneck: [launch-bound, compute, memory-bw]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3): 1-Die TP=1 on 320-vCPU ARM64 host (Driver 25.5.1) + 8-Die TP8 archive on 192-vCPU ARM64 host"
stack: "vLLM-Ascend (vLLM 65ada0c4) + CANN 9.3.0 + torch_npu 2.10 + Triton-Ascend"
os_env: "Linux ARM64 container (W4A8 46 GB target + open-source Apache-2.0 Piggy12 DFlash2 DMTP draft)"
workload: "35B-A3B W4A8 1-Die TP=1 real-weight Piggy12 DMTP (K=2/3/7) vs MTP=1 (c=1/4/8/12) + Sim-to-Silicon synthetic parity + InferSoak-Guard chaos pulses + 192-vCPU TP8 p10/p11"
outcome: success
status: verified
updated: 2026-12-18
tags: [ascend-910c, dmtp, speculative-decoding, aclgraph, decoupled-k, sim-to-silicon, soak-guard, inferparity]
---

# Ascend 910C 35B-A3B 单卡 TP=1 DMTP 解耦校验深度、FULL 图截断修复与混沌长稳复盘

> **跨机与口径红线**：本页所有 `1-Die TP=1` 数据来自 `320-vCPU` 机台同卡（Die 0，`Qwen4-35B-A3B-w4a8 46 GB` + 开源 `Piggy12` DMTP 草稿，`V15` 服务栈），`p10/p11` 数据来自 `192-vCPU` 机台 TP8 封存基线；同机同组对照，严禁跨机混算。

## 1. 核心实证收益与对账表（Gain：单变量、Profiler 实证与闭环验收）

| 实验项 | 归因级别 | 机台与拓扑 | 对比基线与实测结果（显式分母） | 机理 |
| :--- | :--- | :--- | :--- | :--- |
| **修复上游 `TODO(#59537)` DFlash2 FULL ACLGraph 上限截断 + 解耦校验深度 `K=2/3`**（`5f42dcb2` / `6c312223`） | 单变量 + Profiler SQLite 实证 | 320 核 `1-Die TP=1`（Die 0，开源 `Piggy12` 真权重，`V15` 栈） | 捕获桶 `6/6 → 10/10` FULL ACLGraph；CANN SQLite（`K=2 c=8`）：`npu_busy` **`81.23% → 96.77%`**（`gate_pass=true`），`step_wall_ms` **`35.882 → 30.504 ms (-5.38 ms/step, -15.0%)`**，主机气泡 **`6.73 → 0.99 ms (-85.4%)`** | 保持 8-slot `[A, T1, MASK*6]` 训练态草稿几何不变，仅裁剪 `DMTPTail` walk 为 `K-1` 步并缩小目标校验宽度至 `1+K`；在 `init_cudagraph_manager` 浅拷贝 `compilation_config` 抬升上限至 `max_num_seqs * 8`，消除 `c>=8` 跌回 Eager 的同步气泡 |
| **`1-Die TP=1` 四档并发全对账**（同机同 Prompt 集） | 同口径端到端对照 | 320 核 `1-Die TP=1`（Die 0，`V15` 栈） | `MTP=1`: `c=1 96.60 (10.35 ms)` / `c=4 233.16 (17.16 ms)` / `c=8 514.96 (15.54 ms)`；`DMTP K=7`: `c=1 106.97 (9.35 ms)` / `c=4 265.47 (15.07 ms)` / `c=8 424.11 (18.86 ms)`；**`DMTP K=2` (`5f42dcb2`)**: `c=1 105.68 (9.46 ms)` / **`c=4 305.32 (13.10 ms, 相对修复前 240.3 +27.1%, 相对 MTP=1 +31.0%, 相对 K=7 +15.0%)`** / `c=8 482.70 (16.57 ms)` / **`c=12 611.71 tok/s (19.62 ms)`**；**`DMTP K=3` (`5f42dcb2`)**: **`c=1 108.03 (9.26 ms, 相对 MTP=1 +11.8% 新纪录)`** / `c=4 298.38 (13.41 ms, 相对 MTP=1 +28.0%)` / `c=8 479.67 (16.68 ms)` / `c=12 610.09 (19.67 ms)` | `K=2/3` 避开 `Piggy12` 尾位接受率衰减（`p2..p6 <= 0.184`）造成的目标校验算力浪费，在 `c=1..4` 全面反超 `MTP=1` 与 `K=7`；同时实证 `c=8` 交汇点 `MTP=1 (514.96)` 反超 `DMTP K=2 (482.70)`，为并发防呆护栏提供实测分界 |
| **`Sim-to-Silicon` 训前仿真器真机对账** | 仿真闭环验证 | 320 核 `1-Die TP=1`（Die 0，`Piggy12` 实测 `[0.781,0.474,0.184,0.079,0.035,0.026,0.009]` 喂入 `synthetic_acceptance_rates`） | 相对真权重 `Piggy12 K=7`：`c=1 107.64 vs 106.97 (+0.63%)`、`c=4 274.14 vs 265.47 (+3.27%)`、`c=8 418.68 vs 424.11 (-1.28%)`，全档误差 **`< 3.3%`** | 验证零权重训前仿真可直接反推生产 SOTA 所需的目标接受率门槛 $AL^*(c,K)$，支撑“底层架构先定可行域、再启动训练” |
| **`InferParity L1 V2.1` + `InferSoak-Guard` 混沌长稳真机闭环**（`92f3e2c0` / `5b718b24`） | 精度与可靠性门禁 | 320 核 `1-Die TP=1`（Die 0，`Piggy12` 真权重） | `InferParity L1`: **`gate_pass=true`**、`mean_logit_cos=0.99664`、`decode_top1_agree=94.57%`、`0/0/0`；`InferSoak-Guard` 3 脉冲混沌压测（`96` req + `10%` mid-stream TCP Aborts）：**`error_count=0`**、`zero_return_pass=true`、`kv_cache_usage=0.0%`、Golden `T=0` 探针 `4/4` 逐比特一致 | 15 分钟混沌脉冲即可主动暴露流中断 KV/NPU 显存泄漏与无声精度漂移，结合泊松 `30,000` 零错样本认证单机 `99.99%` 可用率 |
| **`p11` 192 核 TP8 终态封存**（`bccfb6fe`） | 联合对照封存 | 192 核 TP8（`dies 8-15`，真自训 `dmtp-cf` 权重，`c=10`） | W70C 四 lever 相对同机基线：`B1 +0.93%..+1.14%`、`B2 +1.01%..+1.87%`（符号稳定，最后一组 TP8 基线封存） | 证实非生产 TP8 上四 lever 保持正向稳健；随后全面收敛至 `320-vCPU` `1-Die TP=1` 与 `3P+1D` 生产拓扑 |

## 2. 负向排雷、失败回滚与多机硬件边界（四要素齐备）

| 尝试 / 故障 | 结果 | 完整场景与同口径实测现象 | 物理根因与防重踩边界 |
| :--- | :--- | :--- | :--- |
| **解耦 `K<7` 未抬升 `DFlash2` 捕获上限**（上游 `vllm/v1/worker/gpu/cudagraph_utils.py:341 TODO(#59537)`） | `failed`（已修） | `K=2, max_num_seqs=16` 时 target 上限仅 `16*(1+2)=48` tokens，DFlash2（8 slots/req）仅捕获 `6/6` 桶（最高 `c=6`），`c>=8` 静默跌回 Eager；SQLite 实测 `npu_busy=81.23%`、白丢 `6.73 ms/step` 气泡 | `CudaGraphManager` 用目标模型的 `decode_cudagraph_capture_max_tokens` 裁剪多 token drafter；修法须在草稿专属 `compilation_config` 浅拷贝上抬升至 `max_num_seqs * num_query_per_req` |
| **在 `load_model` 前改写 `tail.compilation_config` 或对 `compilation_config` 做 `copy.deepcopy`** | `failed`（已修） | 尝试 1：`ValidationError: max_cudagraph_capture_size(=128) != max(cudagraph_capture_sizes)(=48)`；尝试 2：`TypeError: BasevLLMParameter.__new__()`（经 `static_forward_context` 深拷贝触雷） | 必须在 `init_cudagraph_manager` 中对 `vllm_config` 与 `compilation_config` 使用**浅拷贝 `copy.copy()`** 并同步更新 3 个 cap 字段 |
| **`DFLASH_FA3=1` 用于 `block_size=1152` 混合组 TP8（`p9`/`p10` 隔离）** | `failed`（单开复现） | 192 核 TP8 `dmtp-cf` 权重，`p10` 单变量拆测证实 `SWA/SKIP/REPFC` 全干净，唯 `DFLASH_FA3` 单开启动即崩；`ASCEND_LAUNCH_BLOCKING=1` 同步栈定位于 `input_adapter.py:318 _prepare_lightning` | 与 `block_size=1152` 多缓存组及 `dmtp-cf` 权重张量形状交互冲突；在 `new1`/`new2` 上线 `dmtp-cf` 时须默认 `FA3=0` 并单独复测 |
| **Atlas A3 双行 `npu-smi` 输出导致 `InferSoak-Guard` HBM 解析为 `0.0`** | `failed`（已修 `5b718b24`） | 真机运行 `InferSoak-Guard` 时正则 `(\d+)\s*/\s*(\d+)\s*\|$` 误命中 `Hugepages 0 / 0 \|` 续行并错位 `cur_idx` | Atlas A3 每颗 Die 输出占两行；改用 PCI Bus-Id 行严格锚定 Die HBM 行，零卡 UT `8 passed` |
| **在 `1-Die TP=1`（64 GB HBM）拉起 `106 GB` BF16 权重** | `failed`（架构约束） | 必然 OOM；单 Die 生产拓扑必须统一使用 **`46 GB` W4A8** 权重（BF16 训练的 DMTP 草稿共享同隐空间，实测兼容 `AL=2.65`） | 全集群 `3×320` 生产单 Die 与 `3P+1D` 强制统一 `W4A8 46 GB` 口径 |
| **跨 320 核机群驱动版本差异与 CANN 9.3.0 兼容性** | `verified`（边界确认） | `old`（驱动 `25.5.1`）、`new2`（`26.1.1-1`）、`new1`（`26.1.3`）均共享 `ascendhal_version=7.35.23`，原生兼容 `cann-9.3.0.P253` 镜像；严禁在 A3（`arch22`）误用 A5（`arch35`）镜像 | 跨机驱动均前向兼容 CANN 9.3.0，无需降级驱动即可统一镜像与压测口径 |
