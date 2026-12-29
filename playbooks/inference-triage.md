---
title: "推理延迟与吞吐排查决策树"
domain: inference
granularity: L0
accelerator: [gpu, npu]
chip: any
interconnect: any
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap, cpu-bound, numa-remote, os-sched]
status: seed
updated: 2026-12-29
tags: [playbook, triage, inference, llm-serving, ascend, npu]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
  - cases/2026-12-11-ascend-operator-fusion-numerics-and-consumer-ablation.md
  - cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
  - cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md
---

# 推理延迟与吞吐排查决策树

> **状态说明**：本文件为初始 `seed` 排查骨架，后续随着你在具体框架（vLLM / SGLang / TensorRT-LLM 等）和硬件上的实测沉淀，持续补全阈值、命令和关联的 L1–L4 文档链接。
> **核心铁律**：不要靠直觉直接调参；先收集基线指标，再把问题二分到 **排队 / Prefill / Decode / 通信 / CPU调度 / 显存容量** 中的具体一类，再选最低风险的优化粒度。

## 0. 开查前必收基线信息
> 统一采集口径参见 [`probes/env-topology.sh`](../probes/env-topology.sh) 与 [`probes/inference-profile-checklist.md`](../probes/inference-profile-checklist.md)。

- **硬件与拓扑**：卡型、卡数、NVLink/PCIe 互联、显存容量与 HBM 带宽。
- **软件栈**：推理引擎与精确版本、CUDA/PyTorch/NCCL 版本、完整启动命令与量化配置。
- **负载画像**：输入/输出 Token 长度分布（P50/P95/P99）、并发数/QPS、Prefix 命中率、是否开启流式输出或 Speculative Decoding。
- **基线指标**：TTFT（P50/P99）、TPOT / ITL（P50/P99）、端到端吞吐（tokens/s）、KV Cache 使用率、Queue 排队时长。

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查项 | 若成立，瓶颈大概率是 | 优先查看粒度与方向 |
| :--- | :--- | :--- | :--- |
| **TTFT 高，且队列等待时间占比高** | 看引擎 metrics 的 `time_in_queue` vs `prefill_time` | 请求排队 / 调度阻塞（或 KV Cache 满导致抢占/换出） | **L1/L2**：检查并发上限、KV 显存余量、Chunked Prefill、Prefix Caching、PD 分离 |
| **TTFT 高，队列不长，长 Prompt 下明显** | 看 Prefill 阶段 SM 利用率与算子占比 | **Prefill Compute-bound**（或长序列 Attention 算子慢） | **L2/L3**：Prefix Caching、Chunked Prefill、FlashAttention/FlashInfer 版本、TP 并行度或 PD 分离 |
| **TPOT（ITL）高，单请求就慢** | 看 Decode 阶段 HBM 带宽利用率 vs 加速卡空隙（bubble） | 高带宽占用 → **Decode Memory-BW-bound**；大量空隙 → **CPU Launch-bound / AICPU 同步** | Memory-BW → **L3** 权重量化/KV 量化、提高有效 Batch；Launch-bound → **L2** CUDA Graph / ACL Graph、减少 Python/AICPU 调度开销 |
| **TPOT 正常，但 P99 剧烈抖动（尖刺）** | 对照时间轴看尖刺是否与大 Prefill、GC、KV Preemption 或 Host 限流/THP 重合 | **Prefill 抢占 Decode**、**KV 驱逐重算** 或 **Host OS 抖动（`os-sched`）** | **L2/L1**：Chunked Prefill、控制 `max_num_batched_tokens`、PD 分离；Host 抖动转查 [host-os-triage.md](host-os-triage.md) |
| **多卡扩展效率差（TP=4/8 提速弱）** | 看 Nsight / msprof 中 NCCL / HCCL AllReduce 与 All2All 占比，并查拓扑 | **通信受限（Comm-bound）**（如 5090 纯 PCIe、跨节点或跨非直连拓扑） | **L1/L3**：核对 `wiki/hardware/` 对应芯片互联卡（优先 NVLink/HCCS 域内 TP，纯 PCIe 优先 DP/量化单卡；单请求容量/时延受限的多模态扩散原生 SP 另见第 4 节与 [扩散 packed 通信与分片输出](../wiki/inference/diffusion-packed-communication-and-sharded-output.md)）、通信计算重叠 |
| **吞吐上不去，KV Cache 远未打满** | 检查 `max_num_seqs`、请求到达并发、Tokenizer/API Server CPU | **上游供给/框架调度/CPU 预处理瓶颈** | **L2**：压测发压端、异步 Tokenizer/Detokenizer、多 Worker API 进程 |
| **显存 OOM、频繁 Preemption，或整卡显存尚有 20+ GiB 空闲却突发 5–26 s 单步尖刺** | 检查 `torch.cuda.memory_stats()["num_alloc_retries"]`、单进程 `per_process_memory_fraction`、KV 分配比例与 CUDA Graph 显存 | **显存容量受限（Memory-cap）** 或 **过紧的进程级显存配额触发 `CUDACachingAllocator` 重试风暴** | **L2/L3**：多进程共卡（如 5090）优先调宽 `memory_fraction` 至 `retries==0` 并释放中间张量（详见 [NVIDIA RTX 5090 档案](../wiki/hardware/nvidia-5090.md)）；单服务场景再做 KV/权重量化与捕获档位收敛 |
| **消费级 Blackwell（如 RTX 5090）切 FP16 或 8-bit 量化后端到端几乎无提速** | 确认是否开启 `allow_fp16_accumulation=True`、是否触发 SM90 专属路径报错，以及 VLM 推理是否被同机 NVDEC/NVENC/CPU 掩盖 | **默认 FP16 走 FP32 累加** 或 **多阶段管线已非计算瓶颈（量化收益被重叠稀释）** | **L3**：先做满无损 BF16 优化，再按 [Blackwell 精度与 VLM 量化权衡](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) 评估端到端增量与精度代价 |
| **昇腾 NPU 开 `TASK_QUEUE_ENABLE=2` 后特定形状显存暴涨 `+6–15 GiB` 并跨请求 OOM + `SIGABRT`** | 对比 `torch.npu.max_memory_reserved()` 与 `npu-smi` 物理 HBM，检查是否向动态分配回退路径透传了 `lag=0` 无同步发射或通信缓冲池无限缓存多形状 | **异步队列堆积撑爆 PyTorch 缓存池、饿死底层 `NPUWorkspaceAllocator`（`memory-cap`）** | **L2**：仅静态池快路径用 `lag=0`，动态回退强制 `lag>=1`；多形状池加 LRU 上限；超长负载分级卸载文本编码器。见 [NPU SP 队列限流与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| **单卡微基准算子显著提速（如 `1.26×`），或单卡开次流并发另一模块后，端到端无收益甚至反慢** | 在 `msprof`/`nsys` 跨卡时间轴看该核是否落入通信阴影，以及同卡 AI Core/SM 是否已被主任务打满 | **非关键路径优化被通信掩盖** 或 **单卡满载次流硬件核争抢（实测 910B3 AudioDecode 慢 `12.4×`）** | **L2/L3**：先定位跨卡关键路径再改核；满载卡优先重叠纯 Host CPU 线程而非再启设备次流。见 [910B 屋顶线与反例](../cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md) |
| **昇腾自定义量化核零报错零 NaN 但小块/异形静默出乱码，或换形状后 75% 用例回退慢路径** | 用真实 shape + `±40.0` 尾部 padding 投毒单测扫 `wl=0..4095`、`sb=8/16/32` 与 `S1!=S2`；核对 `copy_ubuf_to_ubuf` 后是否缺 `pipe_barrier(PIPE_V)` 及尾块 padding `scOrig` 清零 | **Ascend C UB 流水线缺栅栏竞态 / K-Group 尾块尺度污染 / 形状准入过严回退慢路径** | **L3**：先过投毒单测再进整网，并用魔数尾掩码解锁全形状快路径。见 [910B INT8-PV 与 Ascend C 算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| **910C Dual-DP（`DP>=2`）正式窗口出现单次 10+ s 尖刺、新解码图桶未生效，或 `enable_fused_mc2=3` 长短混跑早停偏高 / Hybrid `ITL P99` 难破 `200 ms`** | 核查预热并发是否低于 `max(C, dp_size*4)`、配置中是否残留废弃 `cudagraph_capture_sizes`，及混合 chunked prefill 下 `MAX_NUM_BATCHED_TOKENS` 窗长与 `early_eos` 比例 | **Dual-DP 欠并发预热致 `ArgSort` rank 冷编译 / 旧字段静默钳制新图桶 / `MC2=3 + MB=4096` 早停（`11.8%–23.5%`）与 Hybrid 物理底限（`205.9–233.0 ms`）** | **L2/L3**：强制全并发预热；删除废弃 `cudagraph_capture_sizes`；将 `MB` 降至 **`2048`**（`0.5/1.0/3.0 QPS` `0.00%` eos，`ITL P99 -39%..-48%`）或 opt-in 开启 Decode-Only MC2 开关（全 QPS `0.00%` eos，`-7%..-12%` 吞吐）；严格 `<200 ms` `ITL P99` 切 PD 分离（`1P1D` 降 6× 至 `33.7–34.4 ms`）。见 [910C 档案](../wiki/hardware/ascend-910c.md)、[Round 6 复盘](../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md) 与 [三线融合双机复核](../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md) |
| **开启 MTP 投机采样后，并发越过低阈值（如 `>8`）TPOT 突增 2×+，或混合 GDN/Attn 解码单并发即 >50 ms** | 核对 `cudagraph_mode` 是否为 `PIECEWISE`、`max(cudagraph_capture_sizes)` 是否 `< max_num_seqs × (1 + num_speculative_tokens)`，以及 `TASK_QUEUE_ENABLE` 与机内 HCCS 拓扑 | **MTP 放大有效批大小跌回全 Eager / `PIECEWISE` 碎片图 Launch-bound** | **L2**：先将捕获档位扩至 `>= B×(1+k)`，再切 `FULL_DECODE_ONLY`（910B1 实测降 5.6×），并核对 D 端关 APC 与取消误设 `HCCL_INTRA_ROCE_ENABLE=1`。见 [Ascend 910B 1P1D 解码全图与 HCCS](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) |
| **变分辨率视觉 ViT 遇未见尺寸突发高首调尖刺，或 `torch.compile` 推理期触发十余秒级重编译停顿** | 对比新 shape `rep1 vs rep2` 延迟并逐层打点；核查图输入 stride 连续性与 `autocast(cache_enabled)` 编译/推理一致性 | **cuDNN v9 SDPA 首调 Graph JIT / 非连续 stride 击穿图缓存 / `autocast` guard 失配重编译（`launch-bound`）** | **L3**：入图前 `.contiguous()`；主导/Top-K 形状捕获多批次 CUDA Graph；已编译形状须全留在图内；少量绕过形状启动预热 cuDNN，长尾罕见形状切 `SDPBackend.EFFICIENT_ATTENTION`。见 [多形状 ViT 图捕获与 SDPA JIT 治理](../wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md) |
| **多模型共机推理加 ONNX 会话/切 `DEFAULT` 卷积搜索反慢，或 GPU-Util `100%` 但功耗远低于满载** | 查 ONNX `cudnn_conv_algo_search`（`DEFAULT` vs `HEURISTIC`）、同卡会话总数、各算子总 GPU-s 及小 Batch 核 Grid 规模 | **ONNX `DEFAULT` 退化 / 多重模型与过多会话争抢 / 小 Block 串行核假满载（`compute` / `launch-bound`）** | **L2/L3**：变长卷积评估锁定 `HEURISTIC`；控制单卡并发会话数，按总 GPU-s 做重算子独占卡 + 余卡对称均衡；把多组小核合并为单次变长 `<<<B, 512>>>` 发射。见 [多形状 ViT 图捕获与 GPU 聚类](../wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md) 与 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |
| **迁移至 Ascend 950 DT（CANN `9.3.0.P253` / PyTorch 2.13 / `triton-ascend 3.6.0`）遇 `matmul got not support format: (30, 29)`、`dist.broadcast` `NoneType` 崩、切 `npu_fa` 反慢、`npu_bsa` 报 `EZ0019`/错算 `11.9 dB`，或 `tl.dot_scaled` head 0 静默掉精 `33 dB`** | 核对 ① 是否沿用 910B/910C 权重转 `FRACTAL_NZ`（format 29）；② `get_device_capability()` 是否返回 `None`；③ 是否用 `npu_fa` 替代原生 SDPA；④ `npu_bsa` 是否传了 `BNSD`/`bool`；⑤ `tl.dot_scaled` 是否开了 `BM=128, multibuffer=True` | **950 DT 硬件强制 ND 禁 NZ / PyTorch 2.13 能力查询空值 / 旧版 `npu_fa` 负优化（`+3.67%`） / `npu_bsa` 合同违约 / A5 regbase `tl.dot_scaled` 多缓冲竞态** | **L3**：950 DT 全程跳过 format 29 走原生 ND（线性层单算子最优 4-bit 为 MXFP4 UOS `3.70×`，但真实权重视频扩散全层/中段 W4A4 因偏糊已退回原生 ND INT8 `1.91× / mac=99%`，淘汰 Dual-Scale/W4A8）；兜底 `get_device_capability() -> (8,0)`；BF16 稠密保留原生 SDPA，稀疏走 `npu_bsa`（强制 `TND` + `torch.int8` 掩码，达 `1.91×–4.00×`）；`tl.dot_scaled` 收敛 `BM=64` 并逐头对拍（Triton 核受 GM 往返拖累，提速须转 Ascend C Fixpipe→UB）。见 [Ascend 950 档案](../wiki/hardware/ascend-950.md) 与 [950 DT SP=8 消融复盘](../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) |
| **Ascend 950 DT 实权多模态扩散优化后：开 `HCCL AIV` 暴慢 `+27.9%` / 开 `QuantA2A` 反慢、多时间步任务（`I2VA/Ref2VA`）比预期慢 `+50%`、或 8-bit 成片尾段发灰低饱和** | 核对 ① `HCCL_OP_EXPANSION_MODE` 是否误设 `AIV` 与是否残留 910B 的 `QuantA2A`；② Serving `adaln_cache.max_bytes` 是否仍为默认 `256 MiB`；③ 非 BF16 主干是否漏开末层 AdaLN W8A8 | **AIV 通信与 64-AIV 融合核抢核（`+235.9 ms/step`） / 灵衢 2.0 下 `QuantA2A` 反亏（`+17.6 ms/step`） / 3 时间步调制表（`380–905 MiB`）击穿 256 MiB LRU 反复驱逐 / 末层 BF16 调制 `mean(1+scale)≈0.15–0.19` 致对比度与饱和度衰减** | **L2/L3**：950 DT 锁定 `HCCL_OP_EXPANSION_MODE=AI_CPU` 并关 `QuantA2A`；将 `adaln_cache` 扩至 **`2 GiB`**（实测 E2E `-33% ~ -34%`）；非 BF16 统一开启末层 AdaLN W8A8（`0 ms` 开销恢复尾段 `L_std` 与 `CIELAB C*`）。见 [950 档案](../wiki/hardware/ascend-950.md)、[扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md) 与 [950 DT 实权全栈复盘](../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) |
| **1P1D 首字很快，后续却停顿或增大草稿数反慢** | 同步测 P 首 token、D 首块、首步 qlen=1 和稳态图、逐位置接受率 | 首字直出提前交付，KV 拉取或首步分段图仍在后续路径，末位草稿可能很少命中 | 核对副本 TP 选择，分开请求桶与 token 桶。固定代理比较 TTFT、TPOT 和 E2E，见 [910B1 图文 1P1D](../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md) |
| **950DT 升级新镜像（如 `nightly-main-a5`）或在 `containerd` 节点部署报 `bridge` 缺失 / `507033` / `BLHNC ValueError` / Decode `EZ1009`，或潮汐洪峰下 `ipourma0` 超时引发单节点请求黑洞** | 核查 ① `nerdctl` 是否漏 `--net=host` 或设备透传；② `VLLM_KV_CACHE_LAYOUT` 是否仍为已废弃 `BLHNC`；③ `ACLGraph` 捕图是否卡在 `aclnnGenericBlockSparseAttention`；④ 路由 `least_tokens` 是否把 `0` 在途的失联节点当成最空节点 | **`containerd` 无 CNI 桥/设备未透传**、**新镜像 KV 布局变更与 CANN/算子 OpDef 版本失配（Eager 正常但 Decode 捕图崩）**、或 **断链节点缺退避掩码形成黑洞** | **L1/L2**：`nerdctl` 必加 `--net=host` + 全量 `/dev/ub*` 透传，公网大镜像 3 次断点重试拉通后推内网仓复用；新镜像迁 `LBNHC`/`LBHNC` 并先跑单卡 Decode `ACLGraph` 冒烟（`EZ1009` 则退回稳态基线镜像）；路由层强制对 `least_tokens` 叠加热链路退避掩码。见 [Ascend 950 档案](../wiki/hardware/ascend-950.md) 与 [2026-12-26 950DT 实证](../cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md) |
| **RTX 5090（32 GiB）上 vLLM 0.32 跑 MoE 切真 `NVFP4 W4A4` 反慢 `12%–18%`、做静态 FP8 KV Scale 校准精度大崩，或开自适应投机 / `PassConfig` 融合掉分** | 核查 32 GiB 权重膨胀挤掉的 KV tokens、`v_amax` 浅层分布、投机长度 `K` 与 Marlin 归约开关 | **带宽受限 Decode 下 NVFP4 group-16 权重胖 `+0.85 GiB` 挤掉 KV 并发 / 小样本静态 KV Scale 截断离群 Value（`11/14 FAIL`） / 高并发 `K>=3` 算力反超 / `adaptive_verification` 与 `PassConfig` 精度隐患** | **L2/L3**：守 `Marlin MXFP4 W4A8-FP8`（`fp32_reduce=True, bm=64`）+ 默认无截断 `scale=1.0` `FP8 E4M3 KV (bs=64)` + `FULL_DECODE_ONLY` + `unset expandable_segments`；结构化输出用零训练双路 N-gram 固定 `K=2`（`+34%–43%`, `T=0` 无损）+ 单遍 Triton `SiLU+FP8`。见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) 与 [5090 30B-A3B 音频 MoE 消融](../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) |
| **PD 弹性重绑后 TPOT P95 突增 `~6×`（`5→35 ms`）、排空期偶发 HTTP 502、潮汐重 Decode 首段卡死在 `6P+2D` 低分、锁 `MIN_D=3` 后潮汐暴跌 `-18~22` 分，或高并发开 `gdn_ckpt` 峰值反跌 `-19%`** | 核对 ① 所有 `kv_both` 摆动卡启动编图是否统一 `FULL_DECODE_ONLY` 并放流前预热；② 路由连接池 `pool_idle_timeout` 是否大于后端 `uvicorn 5s` keep-alive 且缺响应头前单次重选；③ 原生潮汐 `AUTO_REBIND_D_REQS`、`SWING_COUNT`、`MIN_D` 及重 Decode 首段进入拓扑；④ `gdn_internal_prefill_checkpoints` 是否误开在 `kv_both` 或 `>=14 req/die` 节点；⑤ Profiler 是否含 `aclnnSearchSorted/MaskedFillAiCpu/aclnnSort` 回退 | **引擎编译不对称（Eager 进 D 池）** / **`uvicorn 5s` vs `reqwest 90s` keep-alive 半关闭竞态 502** / **静态 `6P+2D` 首段卡死重 Decode 或锁 `MIN_D=3` 截断 Tier-3 Prefill 产能** / **`gdn_ckpt` 跨角色/高并发 2-pass 反噬** / **隐蔽 AI_CPU 回退** | **L2/L3**：`kv_both` 统一 `FULL_DECODE_ONLY` 并放流前预热清 APC；路由器收紧 `.pool_idle_timeout(3s)` + 响应头前单次健康重选（仅重试连接/读错及 `502/503`，实现 `11,424 req / 16` 重绑 **0×502**）；A3 锁死 `SWING=2`、A5 保留 `MIN_D=2` 且重 Decode 首段采用 `5P+3D` 稳态重力进入（`50.86` vs 静态 `6P+2D` `37.09`, `1.78×`）；`gdn_ckpt` 仅在中低并发纯 P 卡开 `pure_p`；接 `qsa_meta` + `torch.where` + `#29137` CPU 侧免排序单次 H2D（`6feade1e48`）消 AI_CPU。见 [PD 弹性与跨硬件物理定律](../wiki/inference/pd-disaggregation-elastic-mtp-and-chunking-laws.md) |
| **关 MTP 后多模态 SLA 骤崩、传 `num_speculative_tokens=0` 起服失败、2K 短 Prefill 气泡占 `~50%`、`PREFILL_MBT=16384` 短长混跑骤跌、小图多模态 padding 浪费、或 `W4A8+MTP2+GDN` 开 `static_kernel` 报 `ERR00100/507015`** | 核对 ① 无投机 Decode TPOT95 与 `25 ms` 红线裕度及动态 MTP 是否预捕 `q=1` 图；② `PREFILL_MBT` 是否对齐 `640` Mamba 块边界、`ViT` 最小桶是否过大（`1024` 对 `320×180` 浪费 `4.27×`）；③ 2K Prefill `trace_view.json` gap 粒径分布（是否大量 `0.1–1 ms` 碎 gap，并确认 trace 基座版本避免误追已修靶点）；④ `HardwareProfile` 跨代位与是否开启 `#28749` `static_kernel` | **`MTP × HBM` 拐点越界** / **`16K` 车队效应与块截断浪费** / **小图视觉桶 padding 浪费** / **2K Prefill 100% Launch/Dispatch-Bound（`4c69fe449` trace 实测 `794` 个 `0.1–1 ms` 碎 gap 占 `74.5%`，ATen 分配 churn 主导，非 AI_CPU）** / **`static_kernel` `507015` 崩溃** | **L2/L3**：禁 MTP 须省略 `--speculative-config` 且仅在 H800 启用；昇腾双代推荐 **`MTP=1` + `ViT-5B [256,512,1024,4096,8192]` + Prefill 解耦**（A3 `adv_mm +6~+7` 且首达全 8 `conf=high`），A3 锁 **`PREFILL_MBT=6400`（`10×640` 倒 U 峰顶 `69.91 C #1!`）** 与 `ENGRAM_CPU_OFFLOAD=true`；2K 气泡须靠融合降核数/热路径张量预分配/Prefill 入图突破（注意 QSA `masked_fill` AI_CPU 已在 `2af0904187`/`6feade1e48` 消除；Decode 稳态可叠 `QUANT_REUSE=1` 降 MoE `-9.1%` / ITL `-3.5%`、`PLE_PREPACK=1` 降 `Transpose -33%`）；动态 MTP 用 MRV2 启动期预捕含 `q=1` 图实现 0 `KeyError`/0 重捕图税；禁在 `W4A8+MTP2+GDN` 开 `#28749` `static_kernel`。见 [PD 弹性与跨硬件物理定律](../wiki/inference/pd-disaggregation-elastic-mtp-and-chunking-laws.md) |

## 2. 二分排查步骤

### Step 1：把端到端延迟拆开
把一次请求拆成：`上游预处理/网络 + 引擎排队（Queue） + Prefill + Decode + Detokenize/回包`。先确认大头究竟在哪一段，禁止还没拆分就直接改模型量化或并行度。

### Step 2：抓短窗口 Trace（避免全量抓包拖垮）
GPU 用 Nsight Systems（`nsys`），昇腾 NPU 用 `msprof` / `torch_npu.profiler`，抓稳态下 **10–30 个 Decode step + 至少 1 次 Prefill**：
- **Timeline 有大片空白（gaps）**：先查 CPU 调度、Tokenizer、Python 锁、CUDA Graph / ACL Graph 未命中、昇腾 AICPU 回退或同步点（`cudaStreamSynchronize` / `.item()`）；若伴随 CPU/NUMA/容器限流，转查 [host-os-triage.md](host-os-triage.md)。
- **Timeline 很满但算力利用率低、内存带宽高**：典型 Memory-BW-bound，优先减访存量（按芯片原生精度能力选量化、融合 kernel、提升 batch 复用权重）。
- **Timeline 很满且 Tensor Core / AI Core Cube 利用率高**：典型 Compute-bound，优先减计算量（Prefix Cache、低精度计算、切分并行）。

### Step 3：单变量验证并留档
每次只改一个配置或策略，复测同一负载并记录 **TTFT / TPOT / 吞吐 / 显存 / 精度** 五项；有效或踩坑后，按 `kb-ingest` 沉淀成 `cases/` 卡片并回写 `wiki/inference/`。

## 3. 常见误判清单
- **只看 `nvidia-smi` 的 GPU-Util**：该指标反映“一段时间内有 kernel 在跑的比例”，哪怕只有 1 个极小 kernel 或通信等待也能显示 90%+，必须看 Nsight 的 SM Active / Tensor Active / DRAM Throughput。
- **单并发测 TPOT 下结论**：低并发下最容易被 CPU launch 或权重读带宽主导，与高并发稳态瓶颈完全不同。
- **忽略 Prefix Cache 命中导致的测试失真**：压测重复 Prompt 若未区分冷/热缓存，会把 Prefill 延迟测得虚低；在 1P1D 分离架构的 Decode 节点上，若未显式关闭 APC（`--no-enable-prefix-caching`）且未做请求级盐隔离，长上下文实测 KV 占用率可被虚压至 `~13%`，彻底掩盖真实容量墙与排队 TTFT（详见 [Ascend 910B 1P1D 解码全图与 HCCS](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)）。
- **凭孤立 GEMM 微基准盲上低精度量化**：在多引擎流水重叠的异构管线（如 SM + NVDEC + NVENC + CPU 并跑）中，即便 MXFP8 孤立算力达 BF16 的 `2.64×`，端到端增益也可能 `< 2%` 却把精度误差放大数倍；务必先做同口径端到端单变量 A/B。
- **在非关键路径微核或满载卡次流上硬压耗时，或未对照纯 BF16 基准误判量化掉点**：昇腾 910B3 实证非关键路径 `unpack_vq` 提速 `1.26×` 端到端反 `+0.012 s`、满载卡次流并发 Audio/Video VAE 致 Audio 慢 `12.4×`；评估扩散量化精度时应同时对照纯 BF16 参考（避免把原 W8A8/INT8-QK 基线已有偏移误算成新算子退化）。
- **把 `recipes.vllm.ai` 上游 GPU 配方直接当昇腾 910C 最优值**：NVIDIA/AMD 配方常用的 `MTP=2/3 + index_share_for_mtp_iteration=true` 与 `MB=8192` 迁到 910C Hybrid `C=16` 会导致 `pos2 < 20%` 与 ITL P99 `+56%`，`2–25 MB` 小矩阵 `W8A8_NZ` 亦比 BF16 ND 慢 `1.12x–3.00x`，必须走目标卡同口径消融（见 [vLLM Recipes 跨硬件校准](../wiki/inference/vllm-recipes-api-and-cross-hardware-verification.md)）。
- **在深层 ViT 上用 `B<=8` Python eager 替代 `B=1` CUDA Graph，或把 `100%` GPU-Util + 低功耗当真算力满载**：深层 ViT 下 Python eager 逐层下发开销常显著高于 `B=1` CUDA Graph 权重读开销；且大卡跑小批串行核同样会报 `100%` GPU-Util 却远未打满 SM 与功耗，必须结合功耗与 SM 占用率一起判读（详见 [多形状 ViT 图捕获与 GPU 聚类](../wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md)）。
- **不先测未修改基线自跑底噪，就把 FP16 合批或离散聚类阈值跳变误诊为算子错误**：含硬阈值离散分支（如 UPGMA 距离阈值层次聚类）的 FP16/BF16 管线，未修改基线自身连跑两轮即可在紧贴阈值的个别样本上产生离散跳变；精度审计必先标定未修改基线 `r1 vs r2` 底噪，再并列核查有符号均值（偏置检验）、按合批/非合批分辨率分层、多业务阈值翻转率及优化版自身 `r1 vs r2` 复跑稳定性（详见 [多形状 ViT 图捕获与 GPU 聚类](../wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md)）。
- **误将纯 BF16 整网 `whole_compile=True` 当成零漂移，或凭 `SM 95%+` 高功耗误判算力已有效打满**：RTX 5090 2B VLM 实证即使零量化，TorchInductor 跨层 BF16 融合改变累加顺序也会使 2048 维余弦 `cos >= 0.999` 达标率从 `100.00%` 跌至 `91.17%`（`cos_min=0.9916`，宽松 `>=0.990` 门禁可通过、严苛零漂移门禁须关闭 `whole_compile`）；同机静态 `batch=32` CNN 重复假填充可制造 `95.17%` 虚高 SM 与 `495.1 W` 功耗，跨块攒批消假填充后单卡均功耗反降 `-28.0 W` 而有效吞吐反增 `+8.93%`（详见 [Blackwell 精度与无损 BF16 优化](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) 与 [64 卡全非 4K 零损视频管线消融](../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md)）。
- **误把随机权重 H.264 压缩后的 RGB-PSNR 塌陷当成 VAE 算子掉精，或把 Triton-Ascend 量化 Attention 的近无损精度等同于端到端提速**：Ascend 950 DT 实证切 Tiles VAE 后编码前 Video/Audio Latent 与基线逐位一致（`78.89 / 70.75 dB`），但后端内置 H.264 `CRF=10` 压缩随机噪声视频使 `video_rgb` PSNR 虚跌至 `28.14 dB`；同机 Triton-Ascend 3.6.0 K/V-Smooth 7-bit INT8-PV Attention 虽在 1,000 层累积仅损失 `-0.017 dB`，但因 Cube↔Vector GM 往返与向量转型拖累反比 CANN BF16 SDPA 慢 `+19.4%..+78.4%`，精度原型与速度上线须分开裁决（详见 [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md) 与 [950 DT SP=8 消融复盘](../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)）。

- **只用短提示验收候选裁剪**。分别验证 P、D 和草稿路径，覆盖超过候选上限的长提示与多请求并流。冒烟通过后仍有全量 MME 低于门槛的[剪枝反例](../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md)。
- **把跨框架纯 BF16 扩散视频的逐像素 `SSIM ~0.75` 误判为插件精度退化或 seed 错配，或仅凭随机权重 `57.9 dB` 放行 4-bit 扩散量化**：950 DT 实权三路对拍证实，即使同 `seed=42`、同抽噪配方与完全重合的切镜帧，**未启插件的原生 Serving BF16** 对独立 Diffusers BF16 的 10 组均值 `SSIM` 本身即为 `0.751`（与无损插件 `0.749` 重合，色彩 `C*/Sat/L_std 0.996×–1.001×`），源于跨框架 BF16 1–2 ULP 累加顺序在 1,000 层扩散中的蝴蝶效应；验收 Serving 插件须优先对比**同框架原生 BF16**，且低比特量化必须过真实权重多场景主观 + 4 维色彩影调门禁（随机权重通过的 MXFP4 W4A4 在实权泛化中因偏糊全线回滚至纯 8-bit；详见 [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md) 与 [950 DT 实权全栈复盘](../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)）。
- **多模态 Prompt 把媒体占位符放在固定指令前却凭重复集 `pc=1` 估产，或把小样本单次精度 PASS 当成稳定放行**：RTX 5090 30B-A3B 音频 MoE 实证，`<|audio_pad|>` 排在 622-token 固定指令前会使生产唯一音频 Prefix Cache 命中率为 **`0%`**（重复集 `pc=1` 制造 `59.5%–67%` 虚高假增益），且输出方差 `6×` 时固定批有 `46.8%` 墙钟耗在尾拖；另在小样本（如 64 条）多维门禁上，高风险改动（如全压音频塔+INT8 Embed `~8/10`、自适应投机 `1/3`）极易单跑蒙混过关，生产候选须过**多轮连测（如 `>=5` 轮全 PASS）**，并在 Profiler 确认主干已达 85–90% 带宽屋顶线时及时止损转向投机/蒸馏（见 [5090 30B-A3B 音频 MoE 消融](../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md)）。

## 4. 扩散音视频分支：先判条件、DiT、解码和交付边界

| 症状 | 首查/分支 | 避免误判 |
|---|---|---|
| 同秒数T2VA比I2VA慢 | 比较真实packed shape、每peer字节/对齐、FP8调用与padding计数；同机驻留A/B | prompt/条件不同会改变消息几何，不能直接断言少算或attention精度降低；见[通信](../wiki/inference/diffusion-packed-communication-and-sharded-output.md) |
| 多图首请求OOM，尚未DiT | 找视觉位置插值/参考VAE等SP之前的临时量，记录失败申请及rank | “SP8”“之前都回收缓存”不保证所有阶段可分片；见[容量](../wiki/inference/diffusion-capacity-and-measurement.md) |
| 组件明显变快而完整DiT未改善 | ABBA核对最慢rank、占比/重叠、实际命中、同精度累加与真实激活 | 选型组件约13%不等于全网13%；同cubin不重复计时，静态资源不当性能 |
| 预热快/慢差很大 | 分开加载、编译、形状首次触达、完整预热与正式，核对实际step与权重/表指纹 | 第一个shape/JIT不能当稳态；少量正式样本不报p99；8步/20步/50步不能混算 |
| 条件重叠后卡死/峰值增加 | 查两支权重/工作区同时驻留和跨rank collective次序 | 不以“独立组”保证无死锁；联合重叠收益只留[案例](../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)，默认关闭 |

模型build/load/quantize计数与CPU master身份、输出帧数、真实后端kernel必须可观测；技术/逐位/抽帧/人工口型听音独立验收。native-stream组件、离线保存、在线inference、HTTP至轮询完成分别计时，不相加重叠区段、不把跨节点历史提升全归一个开关。外部任务污染后的旧数据保留但不用来认定收益。

## 5. Ascend 算子开发与测量排障分流

| 症状 | 下一检查项 | 参考 |
|---|---|---|
| 融合核更少却慢于已有优化 | 冻结当前两核/子图控制，区分producer、第一消费者和完整请求 | [数值与消费者合同](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) |
| 热缓存快、真实模型无收益 | 对齐缓存轨迹、准备成本、权重所有权和必要offload，不把冲洗当整网 | [GEMM布局与分派](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| 换M/行位置或图复用后静默差异 | 检查完整有效token、原生投影舍入、Ready/Free和下一epoch重写 | [图与生命周期案例](../cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md) |
| Cube busy高或MTE活动大却有差额 | 核对实际运算量、端点、同窗时钟与重叠；未定位差额保持未知 | [测量与证据](../wiki/system/npu-performance-measurement-and-evidence.md) |
| load通过但模型首调用失败 | 在最终路径完成注册/身份预检，再执行代表性native launch | [工具边界案例](../cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md) |
| **950 自定义算子挂死 `507014/507046`、或报 `507015/507035/169/330/334/EE1017`** | 挂死先查 **L1 是否超 `512 KB`**（静默死锁不报溢出）与 MIX 1:2 `Mode 4` 是否漏发 `id+16`；崩溃查 `SetSysWorkspaceForce`、`bisheng --npu-arch=dav-3510`、UB 32B 对齐/SIMT 偏移 `≥8192 B`、`Fixpipe` `quantPre`/`dualDstCtl`（`169`）、BF16 `BN=256` 爆 L0B DB 单槽 `32 KB`（`507015`）；若报 **`errcode 330`** 立刻跑 `llvm-objdump -d device.o \| grep -c "<unknown>"` 查 `ccec 9.3` 大 `__simd_vf__` W-reg 溢出非法指令 `02000586`（拆双 VF + 掩码外提解），结合 `plog` 异常 PC 与独立 ACL demo `mssanitizer` 精确定位 | [Ascend 950 微架构与排障规范](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [950 DT 实权全栈复盘](../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) |
| **950 BF16 GEMM 误差 `1e-6~1e-5` 调不动，或窄 M GEMV 卸载 AIV 后暴慢** | `1e-6~1e-5` 属 BF16 Cube 硬件舍入下界 $\sigma \approx 2.6\times 10^{-6}\sqrt{\lceil K/128\rceil}$，先与官方 `matmul` bit 对拍定性，勿走树状累加/Split-K/双链死路；窄 M 须打包 `G×S_q` 入 Cube `M0=16`，严禁把大权重 GEMV 甩给 AIV 读 GM（AIV 仅 `0.154` vs Cube `0.655 TB/s`，慢 `4.25×`） | [Ascend 950 Attention/MoE/融合模式](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) |
| **950 跨次测速波动 `5%–14%`，或 `mte2_ratio ≈ 1.0` 改大块预搬反慢 `28%–10×`** | 同进程固定热身后 `A-B-A-B` 交替测速并同步核对 `npu-smi info -t common` 负载 `curFreq`（控相对冷态/首轮频率的 950DT `-13.7%` / 950PR `-9.9%` 热降频）；多轴交错 Reduce 仅在碎读 `R1*dtypeSize ≤ 16 B` 才用大块预搬（中等 64 B burst 相对原路径反慢） | [Ascend 性能测量与工具边界](../wiki/system/npu-performance-measurement-and-evidence.md) |
| **950 矩阵乘 Roofline 偏差 `~12.5%`（BF16/TF32 相对仅 Cube 峰值高估）、Scalar 共享 GM 静默覆写/同流水脏数据，或 Triton 融合核卡 GM 墙想加速** | Roofline 须取表 3-1 **仅 Cube 峰值**（勿用 Cube+Vector 合计）；Scalar 跨核写同 64 B Cache Line 须对齐配 `dcci` 或改 `load/store_bypass`，同流水重叠写（WAW）必插单流水屏障；Triton 遇 GM 墙且不想裸写 C++ Ascend C 时，针对 950 系列可选 **`CANNBot-DSL`**（Python→Ascend C，`L0C→UB` 直通与自动同步） | [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md) · [Ascend 950 微架构与排障规范](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 性能测量与工具边界](../wiki/system/npu-performance-measurement-and-evidence.md) |
| **vLLM-Ascend 温备扩容调 `POST /wake_up` 报 HTTP 500（`FRACTAL_NZ mode is enabled`），或自动潮汐 P↔D 在高频抖动下乒乓重绑** | 温备睡眠实例须在 `--additional-config` 中显式设置 `"weight_nz_mode":0`（推理弹性 `level=1` 唤醒不改权重但默认拦截 NZ）；配齐后 `POST /wake_up`（`2.8–3.1s`）→ 1-token 预热（`1.3–1.4s`）→ 路由 `/instances/add`（`1ms`）可实现 **`4.55s` 零错无感扩容**。自动潮汐控制环须设置 `sustain >= 4s` 持续窗（数学级滤除 `3s` 高频抖动）+ 仅在连续高频往返（`reversal_streak >= 2` 且 `<= 15s`）时触发 `>= 24s` 方向反转退避（避免误锁三阶段真实潮汐波 `D→P→D→P`），`4×EMA(T_drain)` 冷却倍增应设为 opt-in 以免拖慢高速集群（如 950DT `~12s` 潮汐波），并将 P+D 同步过载交由温备扩容与 TPOT 感知 `429` 限流闭环；前缀亲和硬队列上限 `max_slack` 具负载拐点（中等并发 `6–8 req/die` 设 `4–5` 可显著降短对话/RAG 尾延迟，满载高偏斜 `12 req/die` 下平滑代价锚定 + Zipf `0.33/0.22` 扇出更保前缀命中） | [vLLM PD 分离与调度](../wiki/inference/vllm-pd-disaggregation-and-routing.md) · [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md) |
| **多 Die `--ipc=host` 容器启动 `EngineCore` 在 `Created EC mmap file /dev/shm/vllm_ec_*_dp0.mmap (2048.00 MiB)` 后数秒无故 SIGTERM/崩溃，或 16 Die PD 出现 `KV lease expired`** | ① 先查 `df -h /dev/shm`：`AscendECCPUConnector` 每 Die 创建 `2 GiB` `/dev/shm/vllm_ec_*.mmap` 且 `docker stop`/`SIGKILL` 后不自动 `unlink`，长期累计可撑爆 `1 TiB` tmpfs（`100%` 满导致 mmap 预填充页写入失败）。排查并扫描 `/proc/*/maps` 确认无活跃映射后安全 `unlink` 孤儿文件，并在 Runner `cleanup()` 中自动按时间戳回收本次新建的孤儿 mmap；② 双 Die 整机 16 Die 弹性 PD 须同步将摇摆池扩至 `SWING=6 (MIN_P=8, MIN_D=4)` 并将 Mooncake `kv_lease_duration` 由 `120s` 提至 `180s`，否则 `12P+4D` 3:1 扇入在长上下文/批量解码下会触发租约过期报错 | [Qwen4 三硬件 PD 扩缩容复盘](../cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md) · [Host OS 排障树](./host-os-triage.md) |
