---
title: "Ascend 910C 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910c
interconnect: [single-card, hccs, roce]
status: verified
updated: 2027-01-02
tags: [hardware-profile, ascend, npu, 910c, atlas-a3, training, mfu]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-30-ascend910c-moe-training-mfu.md
  - raw/2026-12-30-system-ascend910c-mfu.md
---

# Ascend 910C 硬件约束档案

> **状态说明**：已补充 2×Ascend 910C（Atlas A3 双 Die，HCCS，`DP1xTP2+EP` 与 Same-Die `DP2xTP1+EP2`）vLLM-Ascend 实测约束及 `1P+1D` PD 冒烟记录并维持 `verified`；更大规模跨机/超节点拓扑仍需按对应 CANN / 框架版本持续实测补齐。

## 1. 计算与原生精度特性
- 相对 910B 在算力、片内/显存规模与互联能力上代际升级；注意核对当前 CANN 版本对目标低精度算子（INT8 / FP8 / BF16 等）及融合算子的实际支持成熟度，不要把 910B 的老版本手工规避方案直接套用，也不要默认全部低精度算子已达理论峰值。
- **动态 per-channel `W8A8_NZ` 矩阵规模分界**：`2–25 MB` 小规模稠密 `W8A8_NZ` GEMM 在 910C 上比 BF16 ND **慢 `1.12x–3.00x`**（严禁无差别推广）；而在大尺寸 LM Head（如 4 个 target+draft LM Head）上启用动态 per-channel `W8A8_NZ`（联合 `D1` 组成 `S6`）可稳定兑现正收益（`decode_tput +1.51%` / `mixed_interference +2.27%` vs `D1`，`+7.25%` / `+15.81%` vs `B0`，Full MME `2194.90/2800` 较 Stock `+2.37%`）。
- **`F4_HC` `260->272` NZ 改写边界**：在 SuperKernel 已将原版 `TextGR` 编译至 `40.6 us` 时，再强行改写 NZ 反而退化 **`-2.4% / -7.8%`**。
- **局部 W8A8 自定义 NZ GEMM 实测边界（CANN 9.2.1）**：在实测单机配置 + `CANN 9.2.1 / torch_npu 2.10 post7` 下验证了固定五类 N/K 的 W8A8 合同（28 个实际输入投影回放点 API 降时 `6.49%–15.84%`，7 个完整模型格推理+保存降时 `0.23%–2.40%`，另一最大例多次中断未完成）；该 `CANN 9.2.1/post7` 产物不可跨 ABI 复用，亦不代表全部 910C 规格或其他融合核。

## 2. 显存容量与带宽特征
- 更高显存容量与带宽会改变 Prefill/Decode 瓶颈拐点和最大并发批大小；从 910B 迁移过来的 `max_num_seqs`、`max_num_batched_tokens` 与 KV 预留比例必须重测，不可沿用旧值。
- **异构 MaaS 长上下文分流边界（`seed`）**：在单 Die `64 GiB` HBM 容量约束下，混合异构 MaaS 生产集群常采用按输入长度阈值（典型 **`200K` tokens**）前置分流——`< 200K` 主力流量由 Ascend 910C 池承接以兼顾高并发与性价比，`>= 200K` 超长上下文溢出路由至大显存 GPU 池以隔离 KV 容量墙与超长 Prefill 队头阻塞（详见 [异构 MaaS 集群按输入长度阈值分流](../inference/heterogeneous-maas-length-tiered-routing.md)）。

## 3. 互联拓扑与多卡扩展墙
- 关注机内 HCCS 与超节点/跨机互联拓扑差异（先跑 `npu-smi info -t topo` 确认）；对于 MoE 模型的 EP / TP 组合与通信计算重叠（All2All / AllReduce overlap），需单独实测拐点。
- **Atlas A3 `HCCL_OP_EXPANSION_MODE` 合法枚举与场景分界**：仅支持 `AI_CPU | AIV`；传入 `SDMA` 会在启动期直接报错失败。
  - **条件 A（`DP1xTP2+EP` 无 `MC2=3+MTP1`）**：切换 `AI_CPU` 相对 `overlap` 基线单变量提升短文本 `+1.52%` / 长文本 `+2.30%`。
  - **条件 B（`DP2xTP1+EP2` + `enable_fused_mc2=3` + `MTP1`）**：`AIV` 胜出，而 `AI_CPU` 在长上下文下反降 **`-9.7%`**。
- **MoE 融合通信 `enable_fused_mc2`（EP=2 实测）**：
  - `enable_fused_mc2=3`（与 `=2`）显著优于 `=1`/关闭：单变量相对同卡 `S1_ref_s3` 长文本吞吐 `+17.02%`（`=2` 为 `+15.98%`）；相对同卡 `L0_stock` 短 `+4.53%` / 长 `+11.03%`；在 MTP1 锚点下 `=3` 较 `=2` 再胜 `+4.39%`。Round 5 `DP2xTP1+EP2` 下配合 `GDN_INDEX_RACE_FIX=1`（`D1`）相对 `B0` 提速 `decode_tput +5.65%` / `mixed_interference +13.23%` / `longctx_qsa(16K) +18.07%`。
  - **互斥、平台与 `early_eos` 边界**：`enable_fused_mc2` 在 `ascend_config.py` / `shared_experts.py:280/756` 中会自动禁用共享专家融合（不可叠加）；开启 prefill-side MC2 硬性要求 `HCCL_BUFFSIZE>=1280`（否则初始化失败），且在 EP=2 下设 `1536` 实测反降（短 `-1.08%` / 长 `-0.82%`）；`DECODE_ONLY_MC2=1` 为 910B/A2 专属（`#24290`），在 A3 上会负优化。此外，Round 6 二分隔离（`H6_b0_gdnfix_w8a8`：`MC2=0 + GDN_INDEX_RACE_FIX=1 + DENSE_W8A8=1` 全 4 档 QPS `early_eos 0.00%`）已定位混合 16K chunked prefill `early_eos` 的真正触发源为 `CANN MegaMoe (enable_fused_mc2=3)` 叠加 `MAX_NUM_BATCHED_TOKENS=4096`（`11.8%–23.5%` 早截断；R5 窗口亦见 `8.8%–26.5%`）；两条实证修复路径为：(a) 降至 **`MAX_NUM_BATCHED_TOKENS=2048`**（`D4_final`：`0.5/1.0/3.0 QPS` `0.00%`、`2.0 QPS` `2.94%`，且 `ITL P99` 降 **`-39%..-48%`**），或 (b) 显式开启 **Decode-Only MC2 开关（opt-in）**（`MB=2048` 全 4 档 QPS `0.00%` `early_eos`，Atlas A3 伴随 **`-7%..-12%`** 吞吐折衷）。
- **Atlas A3 `16×910C` (`8P+8D`) `1M` 窗口热点前缀自动扇出与网关极速降级实证（2026-12-23）**：
  - **热点前缀多副本自动扇出（`--hot-prefix-fanout-reqs 1` vs `0`）**：针对全局共享长 System Prompt / Tool Schema 钉死单张 P 卡导致的尾延迟爆炸，在热前缀持续出现时自动向轻载 P 副本复制预热，使 `Auto-B1` 混合流零超时 QPS 由 `46.5` 升至 **`82.88 QPS（+78.2%）`**、短车控 `≤350ms` 达标 QPS 由 `0` 破局至 **`18.84 QPS`**、`conc=64` 短车控 P50 降 `-47.4%`、4/6 路 720P 多图并发 `c=16` TTFT P50 分别降 **`-29.8%`（`888.6→624.1ms`）与 `-36.9%`（`1,047.5→661.2ms`）**（`8/8` P 卡全量均衡点亮）。
  - **工具调用极速档 + 零调用/假完成自动降级思考档**：纯 `thinking_off` 存在无调用假执行幻觉，而纯 `thinking_on` P50 达 `1,540ms`；网关默认强约束 `thinking_off`，当返回无 `tool_calls` 且命中假完成话术（如`已为您/已完成/已设置/已开启/已执行`）或不属于明确拒答/追问词（**切忌把裸词`"安全"`写入拒答白名单，否则`"均在安全范围内"`会压制合法降级**）时自动切 `thinking_on` 重试（后端须开 `--reasoning-parser`），200 题 `Auto-T5` 实测 **`200/200（100.0%）`、0 幻觉、15% 降级率、端到端 P50 `687ms`（`-55%`）**。
- **Atlas A3 HDK `25.5.1` PD 分离（Mooncake 与双机 `1P1D / 3P1D` 实测）**：`ASCEND_ENABLE_USE_FABRIC_MEM=1` 可与 Mooncake 原生协同，暖态 D2D KV 传输实测 **`~58–73 GB/s`**；需设 `GBSA_PAGE_SIZE=128`（省略 `--block-size`）、两端一致 `kv_lease_duration=120`、`--no-enable-prefix-caching`、`engram dp_shared_memory=false`、`--network host`、Proxy `/healthcheck`，并省略 `--chat-template` 与 `--reasoning-parser` / `--tool-call-parser <model_parser>`。在 192/320 vCPU 双机同集复核（`1.0 QPS` 生产混合流）中，**`1P1D`（`MBT=8192`）将 `ITL P99` 压降 6× 至 `33.7–34.4 ms`**（`stall_rate_200ms=0%`，双机误差 `<1%`），扩至 **`3P1D_4die`** 在 `4.0 QPS` 全点通过 SLA（总吞吐 `528.8 tok/s`，`ITL P99 49.6 ms`）；`MTP=3` 在 910C PD 上全面劣于 `MTP=2`。

## 4. 执行模型、图捕获与 Host 耦合特征
- 重点跟踪 CANN / `torch_npu` / `vllm-ascend` 的图捕获（ACL Graph）、算子融合与异步下发特性迭代；同时核查配套 Host CPU（ARM64/x86）的 NUMA 绑核与 Tokenizer/调度进程是否成为新瓶颈。
- **SuperKernel（`enable_static_kernel=true`）与捕获桶裁剪（含废弃参数陷阱）**：按捕获桶逐桶编译静态融合核，默认 7+ 桶（或叠加 MTP 13 桶）编译耗时 `>750–1200 s` 极易触发启动超时；裁剪捕获桶（如 `[1..32]` 5 decode + 5 prefill 桶，冷启动约 `15 min`）后，Round 1 单变量实测无 MTP 提速短 `+3.42%` / 长 `+7.08%`，叠加 MTP1 相对 `L4` 再提短 `+3.03%` / 长 `+5.66%`（TPOT 降 `-5.5%` / `-16.0%`）；Round 5 `DP2xTP1+EP2` 使用 `[1,2,4,8,12,16,32]` 同理稳定。**注意不要保留废弃字段 `cudagraph_capture_sizes`**，否则会静默截断 `decode_cudagraph_capture_request_sizes`。
- **MTP 与 `max_num_batched_tokens` 边界（含 Hybrid `ITL P99` 物理硬底）**：910C 混合架构 `C=16` 下 `MTP=1` 稳定有效，而 `MTP=2/3 + index_share_for_mtp_iteration=true` 及 `MB=8192` 均会明显退化（`pos2 < 20%`，ITL P99 **`+56%`**）。Round 6 `MB=1024/1536/2048/4096` 扫描进一步证实：**`MB=2048`** 为 Hybrid 帕累托最优点（压制 `MC2=3` 早停并降 `ITL P99` `-39%..-48%`）；`MB=1024` 因 4× 切分反噬 TTFT/TPOT；且整个 Hybrid chunked-prefill 扫描区间 `ITL P99` 始终落在 **`205.9–233.0 ms`**，低于 `200 ms` 的严格 `ITL P99` SLA 必须切换 PD 分离。
- **Host 绑核与显存水位联合档位提示**：在 `DP2xTP1+EP2` 上将 `D2` 叠加 `enable_cpu_binding=true + GC_FREEZE=1 + SYNC_OPT=1 + gpu_memory_utilization=0.92`（KV `32.64 GiB`，`D3`）及 `MB=2048`（`D4_final`）属多配置联合档位，具体收益见 Round 6 案例；注意无 `MC2=3+MTP1` 场景中单测微补丁的耦合差异见 Round 1–4 案例。
- **`gdn_attn_builder.py` 异步 H2D 锁页缓冲竞态（`GDN_INDEX_RACE_FIX=1`）**：`AscendGDNAttentionMetadataBuilder._copy_sequence_indices_to_device` 与 `AscendGDNHostMetadataBuilder._build_fused_metadata` 若使用单缓冲 pinned-CPU 张量，Step `T+1` 会在 Step `T` 的 `aclrtMemcpyAsync` 读完前覆写索引，导致长文本下 100% 触发 NPU `507035`（`GatherV3Base` 越界）崩溃；改为 16-slot pinned-CPU + device 环形缓冲可零主机同步彻底消除该竞态，从而安全解锁 `enable_fused_mc2=3`（`D1`）。
- **Dual-DP 全并发预热约束**：`DP>=2` 基准测试必须以 **`>= max(C, dp_size*4)`** 的全目标并发预热，否则正式窗口会触发单次 `11.1 s` `ArgSort` rank 冷启动尖刺。
- **Host 线程配比**：在确认容器 `nr_throttled=0` 后，2 卡部署将 `OMP_NUM_THREADS` 由 `8` 降至 `4` 可单变量提升长文本吞吐 `+3.88%` 并降低短文本 ITL P99 `-25.3%`（详见 [Host CPU/内存/OS 排查决策树](../../playbooks/host-os-triage.md)）。
- **无驱动容器 CPU 单测约束**：在未挂载宿主机 NPU 驱动的容器内运行 `pytest` 单元测试时，`import torch` 自动加载 `torch_npu` 会因缺 `libascend_hal.so` 失败；必须注入 `TORCH_DEVICE_BACKEND_AUTOLOAD=0`。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi`。
- 重点关注：算力提升后 Host 调度/Launch 占比是否反而放大（Compute/BW 变快后常暴露 CPU 瓶颈）。2×910C 混合架构实测（`TorchNPUProfilerWrapper` Level1 + PipeUtilization）显示 Stock 基线 Device WAIT 高达 `66.7%`（HCCL `18.0%`）；`prof-r1` 引入重叠与 MTP1 后 WAIT 降至 `41.33%`（HCCL 非重叠墙钟 `3.20%`），剩余空闲 `43.5%` 为 `0.1–1 ms` 步内/图外 eager 下发空隙（`aclrtLaunchKernelWithHostArgs`）；Round 5 clean `prof-r3`（`S6`：`DP2xTP1+EP2 + D1 + W8A8_NZ LM Head + SuperKernel`）稳态 Decode **`WAIT%` 进一步降至 `3.35%`**（**`96.65%`** NPU 忙碌：`MegaMoe 40.29%`、`SuperKernel 22.52%`、`MatMulV2 14.36%`、`W8A8 LM Head 3.93%`、`_hc_combine 2.57%`）。
- **已测频率观测边界**：910C 在某实测窗口 253 个正式点记录到 `1850/1850 MHz` 且原因码 `0`（与 910B3 随机 INT8 窗口 `1600/1800 MHz` 降频表现不同，不可跨平台套用运行频率分母）；详见 [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)。
- **8 卡 = 16 Die 训练 MFU 计分与带宽分母口径（实训核验）**：单机 8×910C 为 **16 个执行 Die**（每 rank 对应 1 die），核算训练 MFU 必先核对物理卡数与 Die 数及约定峰值——24 层视频扩散 MoE 实训按 `16 × 363.7248 TFLOP/s`（`5.8195968 PFLOP/s`）与单 die 带宽 `1.6 TB/s` 计分，长窗 411–1000 步稳态 MFU `36.376% → 41.448%`（计入存盘与验证全程为 `34.487% → 38.689%`）；若将单 die 峰值切换为 `376 TFLOP/s`，同组 50 步独立复验由 `35.664% / 40.668% / 40.990%` 缩放为 `34.50% / 39.34% / 39.65%`（直接改变 40% 达标判定），跨轮对比须锁定同一峰值分母并同步报告步时与每 die 有效 token/s（见 [910C 训练长窗与精度复验](../../cases/2026-12-30-ascend910c-moe-training-mfu.md)）。

## 6. 关联实证案例与技术页
- 35B-A3B 混合 GDN/MoE 实证案例：[Round 1–4](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md) · [Round 5](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md) · [Round 6](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md) · [三线融合生产服务与双机复核](../../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
- Ascend 通用/GEMM 与训练实证案例：[8×Ascend 910C 视频扩散 MoE 训练整步 MFU、长窗复验与精度边界](../../cases/2026-12-30-ascend910c-moe-training-mfu.md)（附 [910C 计时摘要](../../raw/2026-12-30-system-ascend910c-mfu.md)） · [Ascend 三平台 W8A8 GEMM 边界](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md) · [Ascend 性能测量与工具边界反例](../../cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md)
- 关联技术与运维页：[异构 MaaS 集群按输入长度阈值分流](../inference/heterogeneous-maas-length-tiered-routing.md) · [Ascend 1P1D 解码全图捕获、MTP 与 HCCS 调优](../inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [Ascend 三平台 W8A8 GEMM 布局与分派](../inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 融合算子数值合同与生命周期](../inference/npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md) · [昇腾官方生态与 Agent 工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md) · [vLLM Recipes 跨硬件校准](../inference/vllm-recipes-api-and-cross-hardware-verification.md) · [Atlas A3 HDK 25.5.1 升级与 CANN 9.3.0 对齐 Runbook](../../playbooks/ascend-a3-hdk-upgrade.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 910c`
- 查无收益反例：`python scripts/query_kb.py --chip 910c --outcome no-gain`
