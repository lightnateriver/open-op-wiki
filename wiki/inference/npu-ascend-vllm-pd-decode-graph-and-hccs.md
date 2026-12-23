---
title: "Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优"
domain: inference
granularity: L2
accelerator: npu
chip: [910b, 910c, arm64]
interconnect: [hccs, roce]
bottleneck: [launch-bound, comm, cpu-bound]
model_arch: [moe, dense, vlm]
hardware: "8× Ascend 910B1 (64 GiB, HCCS) / 2–4× Ascend 910C (Atlas A3, HCCS) + ARM64"
stack: "vLLM 0.34.0 / vLLM-Ascend 0.34.0rc1 / CANN 9.3.0 / torch_npu 2.10.0.post7"
os_env: "Linux ARM64 容器"
status: verified
updated: 2026-12-23
tags: [vllm-ascend, 910b, 910c, aclgraph, full-decode-only, mtp, pd-disaggregation, hccs, apc, task-queue, wave710, qsa, first-token]
sources:
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
---

# Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优

## 一句话结论
> 在 8×Ascend 910B1（节点内全互联 HCCS）1P1D TP4 部署混合 GDN/稀疏 Attention MoE + MTP3 解码时，先将 `cudagraph_capture_sizes` 覆盖 `max_num_seqs × (1 + num_speculative_tokens)` 消除 Eager 悬崖，再将图模式从 `PIECEWISE` 切为 **`FULL_DECODE_ONLY`**（纯单变量实测 `16K×C32` TPOT `105.50 → 18.84 ms`，降 **`-82.1%` / `5.60×`**），并关闭 D 端冗余 APC；叠加机内 HCCS/AIV 与布局/重叠组合（联合改动）后，`16K–224K` 全工况 TPOT 稳定在 `8.2–18.5 ms`（相对 `PIECEWISE-32` 基线降 `5.0×–11.7×`）。

## 适用前提（When to use）
- **主导瓶颈**：Decode 阶段处于 **Host Launch-bound**（典型症状：40+ 层混合 GDN/Attention 在 `PIECEWISE` 下切出大量碎片图，单并发即 >50 ms，高并发 >100 ms，AI Core 空隙明显）或 **MTP 投机导致并发过阈值后 TPOT 断崖翻倍**。
- **模型与负载特征**：1P1D 分离架构中的 **Decode 实例**（支持纯 Decode 整图捕获）；含多步投机采样（如 MTP3）或长上下文（16K–224K）并发解码负载。
- **生效前置条件**：
  - Decode 路径所有算子支持 PTA/ACL Graph 整图捕获（无步内 CPU 同步与动态 shape 重编译）；
  - 节点内 TP 组经 `npu-smi info -t topo` 确认为 **HCCS** 全互联/直连拓扑。

## 核心机理与关键配置
1. **MTP 有效批大小与 Graph 档位公式（消除断崖悬崖）**：
   - 开启投机采样 `num_speculative_tokens = k` 时，Decode 单步进入模型的有效 token 数为 `B × (k + 1)`。
   - **硬约束**：`cudagraph_capture_sizes` 最大值必须 `>= max_num_seqs × (k + 1)`；例如 `MTP3 (k=3)` 且 `max_num_seqs=32` 时，上限须设至 **`128`**（如 `[1,2,4,8,16,24,32,48,64,80,96,112,128]`）。若截断在 `32`，超过 `8` 并发即跌回全 Eager（实测 `16K×C16` TPOT `139.94 → 59.04 ms`，相对 B0 降 `-57.8%`）。
2. **`PIECEWISE` → `FULL_DECODE_ONLY` 整图（头号单变量收益，5×–6×）**：
   - 在 30 层 GDN + 10 层稀疏 Attention 的混合架构中，`PIECEWISE` 会在非标准注意力/状态层处反复切图形成 80+ 碎片图，Host 下发成为绝对瓶颈。
   - 保持 `cudagraph_capture_sizes=[1..128]` 与关闭 D 端 APC 不变，**仅切换 `FULL_DECODE_ONLY`**，单变量实测 `16K` TPOT：`C1 58.88 → 8.28 ms`（`-85.9%`）、`C16 59.04 → 14.95 ms`（`-74.7%`）、`C32 105.50 → 18.84 ms`（`-82.1%`, 吞吐 `263.1 → 1,380.7 tok/s`, `5.25×`），D 端仅增 `+0.21 GiB` HBM（`59.63 → 59.85 GiB`）。
3. **1P1D 两侧 APC 不对称配置与 0% 复用验真**：
   - **Prefill 实例**：保持 `--enable-prefix-caching`，加速公共系统提示与长前缀预填充；
   - **Decode 实例**：显式传入 `--no-enable-prefix-caching`，省去无效前缀哈希调度开销，并防止压测中重复前缀在 D 端意外命中把 `peak_kv_perc` 虚压至 `~13%`。
4. **节点内 HCCS 与 A2 后端加速组合（`联合改动`，未逐项拆测）**：
   - 核对拓扑为机内 HCCS 后，**移除启动脚本中强制导出的 `HCCL_INTRA_ROCE_ENABLE=1`**（仅保留跨实例 P→D KV 传输走 RoCE）；
   - 在 `B2` 之上打包启用 `HCCL_OP_EXPANSION_MODE=AIV` + `VLLM_USE_FASTOKENS=1` + `weight_nz_mode=2` + `multistream_engram_overlap=true` 后，`16K×C32` TPOT 再降 **`-8.5% ~ -12.3%`**（`18.84 → 17.23 / 16.53 ms`，吞吐 `1,429–1,504 tok/s`）。**归因边界**：这 5 项为联合实测，其中纯 `HCCL_AIV + HCCS` 与 `weight_nz_mode=2 / Engram / FASTOKENS` 的各自独立贡献尚未单变量拆分，迁移时须逐项复测。

### 场景分界（条件 A vs 条件 B）

- **条件 A，长文本解码**。上面的 MTP3 例按 token 桶覆盖有效批，针对 Decode 单变量切全图。共享长前缀时另查 P 端 APC。
- **条件 B，910B1 多模态 1P1D**。vLLM 0.34.0 V2，35B-A3B W4A8，约 14K 输入、16 图、C1/C16，双端关闭前缀缓存。`decode_cudagraph_capture_request_sizes` 按请求数设置，另核对 K+1 和首步 qlen=1 的实际捕获。示例中首步漏图为 39.41 ms，全图参考约 13.5 ms。不要将 token 的上限直接填到请求数字段。
- **首字交付单变量**。同一 C++ 代理、同一首 token，等待 D 和直接转发 P 的 C1 TTFT 分别为 542.84 和 424.23 ms，但 E2E 仅差 33.49 ms。TTFT、首块等待和整段耗时须同时保留。见[消融与微基准](../../raw/2026-12-23-inference-910b1-wave710-evidence.md)。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 910B1 (`910b`, 64 GiB, 机内 HCCS, CANN 9.3) | `FULL_DECODE_ONLY-[1..128]` + D 端 `--no-enable-prefix-caching`（单变量）；叠加 HCCS/AIV + `weight_nz_mode=2` + Engram + FASTOKENS（联合改动） | `verified`（单变量与组合分列） | `FULL_DECODE_ONLY` 单变量降 TPOT `-74.7% ~ -85.9%`（`16K×C32`: `105.5→18.84 ms`）；叠加联合组合后 `16K–224K` 达 `8.2–18.5 ms`（相对 `PIECEWISE-32` 降 `5.0×–11.7×`） | **`TASK_QUEUE_ENABLE=2` 与 PTA Graph Capture 冲突**（必锁 `1`）；机内 HCCS 误开 `HCCL_INTRA_ROCE_ENABLE=1` 压制 TP 通信；长上下文满 HBM 下并发收缩（`32→16`）使 TPOT 反微降至 `13.5 ms`。16 图场景另查首步 qlen=1、草稿逐位接受率和候选集。独立图、并流、剪枝和小归约均有反例，见[多模态 1P1D 实测](../../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md) |
| Ascend 910C (`910c`, Atlas A3) | Hybrid：`DP2xTP1+EP2` + `MTP=1` + `MB=2048` + `SuperKernel` 裁剪桶 + `enable_fused_mc2=3`；PD：`1P1D / 3P1D` + Mooncake（`ASCEND_ENABLE_USE_FABRIC_MEM=1`） | `verified`（双机 192/320 vCPU 同集复核） | `1P1D`（`MBT=8192`）将 `1.0 QPS ITL P99` 压降 **6×** 至 `33.7–34.4 ms`（`stall_200ms=0%`）；`3P1D_4die` 在 `4.0 QPS` 全点 PASS（`528.8 tok/s`）；Hybrid `MB=2048` 为帕累托最优，`<200 ms ITL P99` 必切 PD | 废弃 `cudagraph_capture_sizes` 静默截断 `decode_cudagraph_capture_request_sizes`；Hybrid `C=16` 下 `MTP=2/3` 退化（`ITL P99 +56%`），PD 下 `MTP=3` 劣于 `MTP=2`；`HCCL_OP_EXPANSION_MODE` 仅支持 `AI_CPU \| AIV`（`MC2=3+MTP1` 选 `AIV`）；`MC2=3+MB=4096` 诱发 `early_eos` |
| NVIDIA GPU (`h100 / 5090`) | vLLM `FULL_DECODE_ONLY` CUDA Graph + `cudagraph_capture_sizes` 覆盖 `B×(1+k)` | `hypothesis`（通用公式可迁移，收益幅度待各卡实测） | MTP 档位公式与 D 端关 APC 逻辑跨硬件成立 | GPU 无 `HCCL_*` / `weight_nz_mode` / `TASK_QUEUE_ENABLE` 参数；扩 `PIECEWISE` 而不覆盖 `FULL` 档位时需实测核验命中 |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 多模态路径的无明显收益与回退（条件 B）

以下均限条件 B。联合试验用于识别风险，单项因果和跨版本收益未确认。逐项对照见[多模态 1P1D 实测](../../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md)及[消融与微基准](../../raw/2026-12-23-inference-910b1-wave710-evidence.md)。

- **图与缓冲**。确认补丁确实导入、首步与稳态均命中，核对分片所有权、异步写回及捕图工作区。14208 桶溢出时 C16 TTFT 从 5986.8 升到 8297.3 ms。静态 ViT 试验 C1 TPOT 从 9.72 升到 15.05 ms/token。独立 QSA 图先漏捕，后捕获仍多约 9.8 ms 设备时间。占位批也须检查槽映射越界。
- **通信与小核**。先比较最慢 rank 和回退路径。双卡探针 29.9 对 53.4 ms，等行不保证等时。独立小归约 P2P 8.41 µs 慢于 AIV HCCL 7.29 µs，不能据此否定与 HC 合并的路径。P2P 单独撤回和整组撤回曾出现不同的融合回退。过大突发、Host 争用与小矩阵量化的对照见上方案例。
- **草稿与精度**。K=4 时第四位仅约 2.6% 被接受，C1 TPOT 7.48→7.88 ms/token。剪枝组合通过冒烟但全量 MME 仅 1755.73，低于 1905.8。D 端缩小候选出现错误 token，P 端短提示通过不能证明长文本等价。多请求 QSA 并流出现精度波动，限新单请求分支并复查多请求回退。

### 负优化与冲突场景（Regression / Pitfalls）
- **`TASK_QUEUE_ENABLE=2` 与 NPU Graph Capture 冲突（实测回滚）**：在 `torch_npu 2.10.0.post7 + CANN 9.3.0 + FULL_DECODE_ONLY` 环境下开启 `TASK_QUEUE_ENABLE=2` 直接导致 Graph 捕获失败，必须保持 `TASK_QUEUE_ENABLE=1`（另在 910B3 非全图动态分配路径上，该开关还会引发 PyTorch 缓存池饿死 `NPUWorkspaceAllocator` OOM，见 [Ascend 910B 硬件档案](../hardware/ascend-910b.md)）。
- **节点内 HCCS 拓扑误设 `HCCL_INTRA_ROCE_ENABLE=1`**：1P1D 中 P→D 跨实例传输走 RoCE 与 TP4 机内集合通信相互独立；误设该变量会迫使机内 HCCS 退化。
- **`HCCL_OP_EXPANSION_MODE=AIV` 并非全场景无代价**：在纯 Decode 下随 `B3+` 组合表现正向，但在 910B3 多模态 DiT+VLM 并发场景中曾因争抢 40 个 AIV 核导致文本编码反慢 `+0.205 s`（见 [Ascend NPU SP 通信与队列治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)），混部/多流满载场景需单独 A/B。
- **存在步内 CPU 同步的自定义卸载路径不可盲开 `FULL_DECODE_ONLY`**：若解码步内仍有 `.item()` / `Event.synchronize()` 或动态分配，整图捕获会报错或静默读旧缓冲，必须先消除步内同步并预分配静态缓冲。

### 归因与测量边界（No-Gain / Attribution Guard）
- **勿将 `B3+` 联合收益拆解归因到单一环境变量**：`B2 → B3+` 的 `-8.5% ~ -12.3%` 是 5 项打包结果；其中 `weight_nz_mode=2` 在其他 910B1 扩散模型格中曾出现局部整网 `-0.49%` 负例（见 [Ascend 三平台 W8A8 GEMM 边界](npu-ascend-w8a8-gemm-layout-and-dispatch.md)），跨模型启用须单独做整网 A/B。
- **禁止在未关 D 端 APC 或未做盐隔离时汇报长上下文容量**：D 端前缀复用会把 `peak_kv_perc` 压低至 `~13%`，导致吞吐与最大 TTFT 严重失真。

## 验证方式与观测指标（How to verify）
- **拓扑与图捕获核验**：
  1. 启动前运行 `npu-smi info -t topo`，确认同 TP 组为 `HCCS`；
  2. 检查 D 端启动日志，确认出现 `Capturing CUDA graphs (FULL): 100%` 且捕获档位覆盖目标 `max_num_seqs × (1 + num_speculative_tokens)`，同时核对 `npu-smi` 物理 HBM 余量。
- **0% D 端复用与成组指标验收**：
  - 压测期间以 0.25 s 轮询引擎 metrics，验证长上下文下 `peak_kv_perc` 达到 `95%–100%` 且 `peak_running` 符合 HBM 块数上限；
  - 同步成组记录 **TTFT（均值/最大）、TPOT（均值/最大）、Decode 吞吐、物理 HBM 占用与 MTP 接受率**（确认优化前后 MTP 接受率持平无精度漂移）。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md)
- 关联通用技术页：[vLLM Recipes 跨硬件配方实证校准](vllm-recipes-api-and-cross-hardware-verification.md) · [Ascend NPU SP 量化 All-to-All 流水、异步队列限流与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界](npu-ascend-w8a8-gemm-layout-and-dispatch.md)
- 正向与回滚实证：[8×Ascend 910B1 1P1D 分离解码基线多步消融复盘](../../cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md) · [910C Round 6 收官复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md) · [35B-A3B 混合 GDN/MoE 三线融合生产服务复盘](../../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
- 诊断入口：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
