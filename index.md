# open-op-wiki 总路由索引

> **Agent 检索协议**：先按目标硬件读取对应 `wiki/hardware/` 档案卡，并用本页或 `python scripts/query_kb.py --chip ... --arch ... --outcome ...` 定位 **1–3 篇**最相关文档再读取；跨硬件/跨 OS 迁移未验证结论必须降级为 `hypothesis`。

---

## L0 诊断入口（Symptom → Bottleneck，先定性再优化）

| 文档 | 适用症状 | 状态 |
| :--- | :--- | :--- |
| [推理延迟与吞吐排查决策树](playbooks/inference-triage.md) | GPU/NPU 推理 TTFT 高、TPOT 慢、吞吐低、多卡通信差或 OOM | `seed` |
| [数据管线饥饿排查决策树](playbooks/data-pipeline-triage.md) | 训练/推理卡等数据、DataLoader 慢、CPU 满或磁盘/网络 IO 高 | `seed` |
| [Host CPU、内存、NUMA 与 OS 排查决策树](playbooks/host-os-triage.md) | 跨 NUMA 掉速、ARM64 64KB 页/内存碎片、PRoot 跟踪放大、THP/C-state 尾抖、cgroup 限流 | `seed` |
| [Atlas A3 (910C) HDK 25.5.1 驱动固件升级与 CANN 9.3.0 对齐 Runbook](playbooks/ascend-a3-hdk-upgrade.md) | 老驱动 `C19` 触发 `RunAicpuKfcResInitV2` 挂死、覆盖升级顺序、`exit 2` 三条件门禁、8m18s 重启波形、NFS 掉挂载 | `verified` |

---

## 硬件约束档案（`wiki/hardware/` · 调优与跨卡迁移必读）

> 遇到不在下表中的新硬件（加速卡或 CPU 平台），按 `.agents/rules/placement-and-taxonomy.md` 第 3 节与 `templates/hardware.md` 新建档案卡并登记到本表。

| 硬件档案卡 | 类别 | `chip` 标签 | 互联重点 | 状态 |
| :--- | :--- | :--- | :--- | :--- |
| [Ascend 910B 硬件约束档案](wiki/hardware/ascend-910b.md) | NPU | `910b` | HCCS / RoCE（910B3 实测 128 KB L0C 墙、UB 错位/`PIPE_V`、`dav-2201` `uint8_t repeatTimes`/32B 对齐 `507035`、双池 OOM/`reserved<=53 GiB` 整理线与 `262K` 上限；910B1 1P1D HCCS 与 `TASK_QUEUE_ENABLE=2` 图捕获冲突） | `verified` |
| [Ascend 910C 硬件约束档案](wiki/hardware/ascend-910c.md) | NPU | `910c` | `single-card` / HCCS / RoCE（Atlas A3 实测 `HCCL_OP_EXPANSION_MODE` 分界、`MC2=3+MB=4096` `early_eos` 根因与 `MB=2048`/`DECODE_ONLY_MC2=1` 修复、Hybrid `ITL P99` 物理硬底、SuperKernel 桶裁剪、GDN 16-slot 环、`W8A8_NZ` 分界、`WAIT% 3.35%`、`1P+1D` PD 与 CANN 9.2.1 局部 W8A8/频率观测） | `verified` |
| [Ascend 950 硬件约束档案](wiki/hardware/ascend-950.md) | NPU | `950` | `single-card` / HCCS / RoCE / 灵衢 2.0（950 DT `Ascend950DT_9582` 双线实测 96 GiB / 32 AIC+64 AIV：DiT 禁 `FRACTAL_NZ` 走 ND / MXFP4 UOS `3.70×` vs 实权扩散退回 INT8 / 自研 Ascend C `1:2 MIX` M1–M6 Attention `1.793×–2.38× / 874 TF/s`、`ccec 9.3` `02000586` 门禁、`HCCL AIV` 争核 `+27.9%` / `QuantA2A` 负优化、DLO 锁页 `EL0004`，以及 8–32 卡 35B-A3B `DEVICE_URMA` PD / L2 DRAM / `246K`–`1M` / 自动潮汐；补齐 35 款 SKU `dav-3510` 片上架构与 `CANNBot-DSL` 选项） | `verified` |
| [NVIDIA RTX 5090 硬件约束档案](wiki/hardware/nvidia-5090.md) | GPU | `5090` | 单卡 / PCIe（无 NVLink，32GB，实测 `sm_120` 精度、vLLM 0.32 4-bit MoE 后端矩阵含离线零开销 Per-Expert GPTQ-v2 MXFP4 / `INT4-g32` Marlin vs `NVFP4 W4A4` / `B12X`、`expandable_segments` 推理反转、混合 vs 纯 NVDEC 分档拐点、H.264 Max-DPB 复用与 AV1 OBU 5 边界） | `verified` |
| [鲲鹏 920 多 NUMA 宿主机](wiki/hardware/cpu-arm64-kunpeng.md) | CPU | `arm64`, `kunpeng` | 8 NUMA，核查图像进程与解码线程实际核集、首归约偏斜、8 进程乱序 `mmap` 量化抖动（`342→<5 s` 锁步分片）与共享宿主单步抖动口径 | `seed` |
| [Intel x86_64 Family 6 Model 173（264 vCPU Host）](wiki/hardware/cpu-x86-intel-f6m173.md) | CPU | `x86`, `intel-f6m173` | 单卡 / PCIe / 6 NUMA，区分可见 CPU、240/260 cgroup 配额、KVM `numa_node=-1` 禁盲绑与 8 卡 DP 零重叠绑核/独立 NVMe JIT 缓存隔离 | `seed` |
| [Intel Xeon Platinum 8378C 容器 Worker 约束档案](wiki/hardware/cpu-x86-xeon-8378c.md) | CPU | `x86`, `xeon-8378c` | 单 Worker 60 vCPU / 110 GiB 容器实测，物理 NUMA 待测 | `seed` |
| [Intel Iris Xe QSV 媒体路径](wiki/hardware/intel-iris-xe.md) | GPU | `iris-xe` | 核显单设备，Windows | `seed` |
| [NVIDIA H100 硬件约束档案](wiki/hardware/nvidia-h100.md) | GPU | `h100` | NVLink 4.0 / PCIe / IB | `seed` |

---

## L1 系统与架构级（粗粒度：链路拆分、并行拓扑、数据布局）

### 推理优化（Inference · L1）
- _（待沉淀：PD 分离、TP/PP/EP 并行策略与多硬件通信墙、前缀缓存架构等）_

### 数据管线优化（Data Pipeline · L1）
- [千卡级 DataLake 分布式管线控制面、对象存储限流与防掉零架构治理](wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md) — `verified`（单变量/Profiler 子项实证；联合架构见 L4） · `chip: 5090, x86, intel-f6m173` · 百节点级 `1-Ray-Actor-per-Node + local-mp` 解耦（195 节点负载消 GCS 风暴 `3.29×`、加固热态 `+31.6%`）、`FrozenSourceQueue` + 16B UUID（Head RAM `-7.2×` / 排序 `6.7×` / 1M 冻结 `11.59×`，`208.6→18.0 s`）、`stratified_lpt(16×drain)` + 多桶编织、跨进程分桶对象存储 AIMD + 仅字节压力 `.drain.lock` + 独立下载死线、四级背压 + 进度感知 Watchdog、增量+L3 Bloom（`19.65×`）+单遍 `remaining()`（`1.358 s` 消 `20–25 min` 掉零）+ `self_fragments` 证明，及按 `source_id` 去重崩溃隔离（含 6 项回滚/故障与“表观 GPU% vs 同卷有效产速”边界）。

---

## L2 框架与执行调度级（中粒度：批处理、图捕获、并发预取）

### 推理优化（Inference · L2）
- [Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优](wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) — `verified`（单变量与联合组合分列） · `chip: 910b, 910c, arm64` · MTP `B×(1+k)` 捕获档位消 Eager 悬崖、`PIECEWISE → FULL_DECODE_ONLY` 单变量降 TPOT `-82.1%`（`105.5→18.84 ms`）、1P1D D 端关 APC 0% 复用验真、910C 双机 `1P1D/3P1D`（`ITL P99` 降 6×）与 `AIV`/`AI_CPU` 边界，及 `TASK_QUEUE_ENABLE=2` 图捕获冲突反例。 补充 910B1 多模态首字直出、首步图与 MTP 末位接受率。
- [Ascend NPU 序列并行量化 All-to-All 流水、异步队列限流与显存治理](wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) — `verified` · `chip: 910b, 950, arm64, kunpeng` · Scale 尾部打包消 2,000 次 A2A、`(2,3,2)` 三段流水、482B MoE+SP8 无损异步掩盖 `0%→48.6%`（`630.9 ms/step`）+ Direct H2D 滞留 `2.0–2.1 ms`、SDMA vs AIV、静态池 `lag=0` / 回退或高速融合核 `lag>=1` + `reserved<=52–53 GiB` 防整理与双池 OOM、LRU 池与按序列/容量分级常驻（含 950 DT 96 GiB 全常驻 `11.05×`、`phaa=7` 胜 `phaa=2/4`、灵衢 2.0 关 `QuantA2A` 防 `+17.6 ms/step` 跨代反转及禁 `HCCL AIV` 防 `+235.9 ms/step` 核争抢）、纯 CPU 噪声重叠（含次流争抢 `12.4×` 与 `O`-INT8 无收益反例）。
- [Blackwell 消费卡上 vLLM MoE 量化选型、单核融合与零训练双路 N-gram 无损投机](wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) — `verified`（单变量与 Profiler 实证） · `chip: 5090` · 32 GiB `sm_120` 上 `Marlin MXFP4 W4A8-FP8`（85–90% 带宽 Roofline）胜真 `NVFP4 W4A4`（`-12% ~ -18%`）与 `B12X`（`-24% ~ -51%`）、离线零开销 **Per-Expert GPTQ-v2 MXFP4** + `BF16` vs `FP8 LMHead` 分界（全量 2,249 条仅损 `-2.4%` 速度追平 BF16，较 Full FP8 `TP=2` BF16-KV `4.62×` / FP8-KV `2.50×`）、单遍 Triton `SiLU+FP8`（`+1.3%`, `1,514 GB/s`）、零训练 GPU 双路 N-gram 无损投机 `K=2`（`+34.2%–+43.3%`, 2,249 条三臂 `+35.8% / 0.00 pp` 损）、`FULL_DECODE_ONLY` + `cudagraph_mm_encoder=True`（`+1.1%`）、持续流式消 `46.8%` 尾拖与单卡 Prefill 合并分界、多模态占位符置前 0% PC 陷阱，及保首尾 FP8 混精（`-26.6%`）、退回 BF16/pth KV（`-36%~-62%`）、`expandable_segments:True` 反慢 `-2.35% ~ -4.09%`、`K>=3/5`、`adaptive_verification`、`PassConfig`、`FULL_AND_PIECEWISE` 等边界。
- [扩散链路的容量边界、条件缓存与测量归因](wiki/inference/diffusion-capacity-and-measurement.md) — `verified`限指定单变量/Profiler证据 · `chip: 5090, 910b, 910c, 950` · SP前OOM、FP16存储、组件/整网分母、真实累加策略、编码前 Latent vs 有损 H.264 随机噪声伪 RGB-PSNR 塌陷分界、910B3 482B MoE DiT 流式 `HBM_RESERVE` `14/16 GiB` 余量、5 图并行参考 VAE 卸载、VAE8 HCCS 聚合（`8.46→2.16 s`）与 Step 0 禁 INT8-PV、950 DT 96 GiB 非 DLO 常驻与 AdaLN 缓存 `256 MiB→2 GiB`（`-33%`）、末层 AdaLN W8A8 色彩修复、跨框架纯 BF16 SSIM 蝴蝶效应基线与实权淘汰 4-bit 边界；联合配方只留L4。
- [语音解码常驻的启动检查、缓存边界与批次稳定性](wiki/inference/resident-decoding-and-batch-stability.md) — `verified` · `chip: 5090, x86, intel-f6m173` · vLLM 常驻服务启动期健康检查（热态检查 `10.8→0.03 s`）、分区编码缓存清理、编译缓存同键漂移、`batch_invariant` 权衡与低余量 OOM 退避反例。
- [vLLM Recipes Agent API 与跨硬件配方实证校准](wiki/inference/vllm-recipes-api-and-cross-hardware-verification.md) — `verified` · `chip: 910c, 910b, 950, h100` · `recipes.vllm.ai` `llms.txt`/`.md`/`.json` 接口与 35B-A3B 混合 GDN/MoE 跨平台校准边界（NVIDIA/AMD `MTP=3 + nvfp4` vs Ascend 910C `DP2xTP1+EP2, MTP=1, MB=2048, MC2=3, D4_final`、`early_eos` 修复与 `cudagraph_capture_sizes` 截断坑）。

### 数据管线优化（Data Pipeline · L2）
- [CPU 视频质检的槽位调度、编码尾段与准入诊断](wiki/data-pipeline/cpu-video-qc-slot-scheduling.md) — `verified` · `chip: x86, xeon-8378c` · 同机批次排序缩短编码封装 7.47%，区分冷 PTS、内存预留和编码排空。
- [Ray Data 多阶段流式管线调度、背压与周期冻结治理](wiki/data-pipeline/ray-data-scheduling-and-backpressure.md) — `verified` · `chip: 5090, x86, intel-f6m173` · 单机~数节点根除 40 s `IssueDetector` 冻结、小数 `num_cpus` 解锁 `ResourceBudget`、物理标定代价分片（8 卡极差 `1.58 s`）、Smith's Rule 门控前置、单分片直通、多档离线真 UHD 边界（`min>=1440 & max>1920`）、375 节点 Head 临时 SQLite WAL（尾窗 `2.21×` / 总计 `-49.3%`）及百节点级切换 `1-Ray-Actor-per-Node + local-mp` 分界（含 `tasks_in_flight=1`、块间 `empty_cache()` 与 `8192` 分片冷重编回滚反例）。

---

## L3 算子、量化与底层实现级（细粒度：Kernel、精度、零拷贝）

### 推理优化（Inference · L3）
- [异构多形状视觉 ViT 的多批次 CUDA Graph、SDPA JIT 治理与精确 GPU 层次聚类](wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md) — `seed` · `chip: 5090, h100` · 主导/Top-K 多批次 CUDA Graph 银行与 stride 守卫、`EFFICIENT_ATTENTION` 消 cuDNN v9 SDPA 首调 JIT、变长 `<<<B, 512>>>` 精确 GPU UPGMA 聚类（凸单调剪枝定理）、硬阈值离散聚类分叉与四维法医精度验收（条件 A/B 分界），含 `B<=8` eager、`autocast` 重编译风暴与 `dynamic=True` 数值偏移反例。
- [Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界](wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) — `verified`（限已测五类 N/K、910B3 482B 流式分片量化与 950 DT 实测） · `chip: 910b, 910c, 950` · 910B1/910B3/910C 静态 NZ 权重与动态 M 边界、910B3 单次冷启 304 线性层 `FRACTAL_NZ` `+25.6 s` `tbe` JIT vs 锁步分片 ND W8A8（`342→<5 s`）及 BF16 Attention 未解锁前 MoE W8A8 持平分界、92 API 回放全正 vs 整网负例与 `5.39 GiB` 权重成本、UB `196,608 B` 越界与热缓存冲洗反例，及 950 DT 硬件禁 `FRACTAL_NZ`、单算子 MXFP4 UOS `3.70×` vs 实权视频扩散全层/中段 4-bit 偏糊退回原生 ND INT8（`mac=99%`）及 W4A8 整网反慢 `+58.1 ms/step` 分界。
- [Ascend 融合算子的数值合同、真实消费者与异步生命周期边界](wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) — `verified` · `chip: 910b, 910c, 950` · 量化舍入与真实消费者绑定、910B3 mHC 双项补偿 `W_hi+W_lo` BF16 投影（~15-bit FP32 尾数恢复全绿）、FP32 路由 `ArgSort` 消 AICPU、`async_op=True` All-to-All `_send` 引用保活、非默认流 Ready/Free/重写生命周期、图捕获分层验收、七节点单核反慢 `6.69%/9.91%` 反例，及 950 DT `npu_swiglu` 权重半区置换、`npu_bsa` `TND+int8` 与 `tl.dot_scaled` `BM=128` 静默竞态合同。
- [Ascend 910B 稠密 INT8-PV Attention、全形状泛化与 Ascend C 算子开发](wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) — `verified` · `chip: 910b, 950` · 910B3 双模式 8b/7b INT8-PV + K-4096 + `"SINK"` 融合精确 FP32 Attention Sink（`2.39×`, `cos=0.99972`）、任意尾块 `0..4095` 魔数掩码与 `<=262K` 全形状泛化、5 个 `dav-2201` 融合核（`quant_q_b128 10.18×` / `row_rstd_bf16 5.03×` / `attn_gate_unperm 3.68×` / `mhc_sinkhorn_pre_mix 3.32×` / 稠密 `clipped_swiglu_quant 1.10×` vs `F=2048` 反慢 `0.82×` 须门控 `F>=8192`）、Ascend C UB/`PIPE_V`/`uint8_t repeatTimes`/`507035` 铁律（含 `L0C` 交错 `+39.4%`、融合 QKV `-2.4%`），及 950 DT 原生 `npu_bsa`（`1.91×–4.00×`）与 Triton-Ascend 3.6 K/V-Smooth 分界。
- [Ascend 950（dav-3510）算子微架构、五层 API/DSL 选型、编译接入与排障规范](wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) — `seed` · `chip: 950` · L1 双 256 KB Bank、UB `8×2` Bank Group 广播 `+32 B` pad、单流水 WAW 与 Scalar DCache `bypass`、`L0C→UB`/`UB→L1`、MIX 1:2 `Mode 4 (+16)` 与空半区握手、五层 API 与 **`CANNBot-DSL`（0.8.5，950 专属 Python→Ascend C 加速选项 + 自动同步边界 + AOT/SuperKernel/`disablepipes`）**、Host 持久缓存、`DeepJIT`、`ACLGraph` 7 契约、20 条 SIMT 硅片坑、高频错误码（含 `330`/`ccec 9.3` W-reg `02000586`、`EZ6xxx`）与 BF16 Cube 舍入误差三大死路。
- [Ascend 950 高性能 Attention、MoE GroupedMatmul、高频 Vector 融合与训练反向模式](wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) — `seed`（含 950 DT 本机 M1–M6 实证） · `chip: 950` · 本机 Ascend C `1:2 MIX` DiT Attention 破墙四步法（HiFP8 `qmax=16` + `CO2Layout::NZ BN=512` `733.9 TF/s / 1.793×`，双 `MXFP4_E2M1` `874 TF/s @ 76K / 2.38×`, `Fixpipe 97.4%`）、实权块稀疏 `l4+mr2+ep1024`、64-AIV UB 常驻 `Mod V2+CrossBlk`（气泡 `-18.6×`）、Paged KV+Scale 紧邻排布与元数据复用、MXFP8/HiF8 全量化 FA、GQA `AlignUp(G×S_q, 16)` 打包（禁大权重 GEMV 卸载 AIV 撞 `4.25×` GM 墙）、Split-KV IEEE `-inf` 归约、六大持久 AIV Vector 融合模式（含 `FusedLinearCE`）、MoE `GMMFR`/`KGrouped dW` 空专家清零、Block `32×32` MXFP8 vs `all_hif8` 与 `dgamma` Two-Stage 确定性规约。
- [扩散模型packed通信对齐与分片输出](wiki/inference/diffusion-packed-communication-and-sharded-output.md) — `verified`限5090指定范围；910B迁移为`hypothesis` · 字节对齐同机A/B、局部预测后聚合、CTA/FP8小块归约无收益边界。
- [Blackwell 精度路径选择、VLM 量化离群保护与无损 BF16 优化](wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) — `verified` · `chip: 5090` · `sm_120` BF16/FP16-acc16/FP8/MXFP8 算力实测、VLM 激活离群保护、`batch=32` 消假填充降功耗反提速、纯 BF16 `whole_compile` 严苛余弦漂移分界（`100%→91.17% >=0.999`）、30B-A3B 音频 MoE 前端三件套 100% BF16 护栏（含音频 FFN FP8 多方言淘汰）/ `FP8` vs `BF16 LMHead` 分界 / 4-bit PTQ 谱系（Per-Expert GPTQ-v2 MXFP4 vs AWQ `g32` vs `QuaRot` 对数失配与折叠 LN `2.2×` 激活误差放大）/ 静态 FP8 KV 校准截断 L23 attention sink（`-3.72~-6.04 pp` / 64 条 `11/14 FAIL`）与 `NVFP4/B12X` 反慢边界，及 5090 扩散同精度边界。
- [多模型共驻 TensorRT 显存治理、精度护栏与选择性 CUDA Graph](wiki/inference/gpu-tensorrt-multi-model-vram-and-cuda-graph.md) — `verified` · `chip: 5090` · `USER_MANAGED` 共享工作区削峰（`-3.71 GiB/GPU`）、短/长窗分桶零回退、ViT 浅层 BF16 黑帧护栏、`aux_stream` 双流并发与选择性 CUDA Graph（含 `opt_level=5` + `MAX_B=16` 触发 Myelin `CUDA error 901` 回滚反例）。

### 数据管线优化（Data Pipeline · L3）
- [混合视频解码（NVDEC/CPU）、异步 CUVID、H.265 跳帧与非阻塞 NVENC DMA](wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) — `verified` · `chip: 5090, x86, intel-f6m173, xeon-8378c, iris-xe` · 5090 混合解码 `K=8` vs 零偏差纯 NVDEC 分档拐点（`5B+6E+K11 / 6B+4E+K12 / 6B+5E+K12`，`6B` 饱和墙）、H.264 Max-DPB 4 槽热复用与 Peer-Hot 亲和、去锁异步 `/dev/shm` Pinned Ring（`-97.3%`）、AV1 OBU 5/15 剥离、CUVID 异步 4 槽环与 `40` 槽池、纯 PyAV 头探针、短轨迹锁 `1` 线程（`4×`）与 CPU VP9 窗口复用。
- [视频重编码的编码器、码控、软硬编边界与 x264 档位选择](wiki/data-pipeline/video-encode-codec-and-x264-pareto.md) — `verified` · `chip: 5090, x86, iris-xe, arm64` · CPU 软编 H.264 vs GPU NVENC 场景分界（8×5090 默认整机 8 路 / 解锁 24 路）、严守分母与归因的 x264 CRF 扫描（离线 `veryfast/CRF20` `-23.7%` vs ARM64 在线生成 4 槽 Pinned Ring + `ultrafast/CRF18` `slot_wait 78 µs`）、隐式色彩范围转换回滚与 QSV 跨平台反例。

---

## Host CPU、内存、OS 内核与底层原理（`wiki/system/` & `wiki/concepts/`）

### Host CPU / 内存 / OS 内核 / 工具（`wiki/system/`）
- [ARM64 与多核容器 cgroup NUMA 绑核、跨算子 `/dev/shm` 像素缓存与 GPU 逐位 LUT 预处理](wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) — `seed` · `chip: arm64, kunpeng, x86, 910b` · 容器 `cpuset > cpu.max` 唯一核封顶消 CFS 限流、8 位 PCI 域 NUMA 兼容解析、跨 venv ABI 自检统一 `/dev/shm` RGB 缓存、GPU 256-LUT 卸载、`chunk_size >= 2 × batch_size` 预取对齐与防队列倒置、多算子完工极差收敛与进程内异步早发布削尾，及 ONNX `HEURISTIC` vs `DEFAULT` 反例。 补充鲲鹏 920 与 910B1 的同机 P/D 线程亲和性核对。
- [Ascend 性能测量、工具边界与重叠诊断反例](wiki/system/npu-performance-measurement-and-evidence.md) — `verified`（950 频率及工具调研为 `hypothesis`，另有 910C 实训与 950 DT 回放的整步 MFU 计分、长窗和精度复验） · `chip: 910b, 910c, 950` · `Event.elapsed_time` 计时污染、910B3 `1600/1800 MHz` vs 910C `1850 MHz` 频率口径、Cube busy ≠ 有效算力、AIV 重叠消融反例、工具静默 `0` 样本故障，及 950 动态热降频（DT `-13.7%` / PR `-9.9%` / 跨 Session `~5%`）、表 3-1 仅 Cube 峰值防高估、`disablepipes` 重叠、`npusim`/`[SIM_ONLY]` 隔离与 `mte2_ratio ≈ 1.0` 误导边界。
- [Linux 音视频推理的本地运行时与原生 CPU 准备](wiki/system/os-local-runtime-and-native-preprocessing.md) — `verified` · `chip: 5090, x86, intel-f6m173` · 隔离 PRoot 系统调用跟踪开销（`27.48→8.52 s`）、轻量解析延迟导入框架（`25.6→0.2 s`）与单纯依赖本地化/降并发无收益边界。
- [昇腾 CANN 官方推理配方、Profiling 工具链与 Agent Skills 生态导览](wiki/system/npu-ascend-official-ecosystem-and-agent-tooling.md) — `seed` · `chip: 910b, 910c, 950` · 梳理 `cann-recipes-infer`/`train`、`awesome-ascend-skills`、`Ascend/msprof`、CANNBot 仓群（含 950 专属 Python→Ascend C 加速选项 **`cannbot-dsl` 0.8.5** 及 58 份生产样板）与 Ascend 950 全景开源算子/DSL 生态（`asc-devkit`/`ops-tensor` BLAZE/`ops-transformer`/`catlass` v2.3/`ops-tilelang`/`pypto-gym`/`DeepGEMM`/`FlashMLA`/`DeepEP`/`DeepJIT`/`sgl-kernel-npu`/`AutoKernel`/`RedRSI-Serve`）分工与跨代迁移边界。

### 底层硬原理（`wiki/concepts/`）
- _（待沉淀：Roofline 与算术强度、Prefill Compute-bound vs Decode Memory-BW-bound、排队论与尾延迟等）_

---

## L4 实证案例与压测卡片（Cases）

- [实证案例总表（`cases/index.md`）](cases/index.md) — 按芯片、模型架构、瓶颈与 `outcome`（含 `no-gain`）检索真实 Benchmark、消融与踩坑复盘。

---

## 统一探测工具与自动化脚本（Probes & Scripts）

- [统一基线与 Profiling 探测包（`probes/README.md`）](probes/README.md) — GPU + NPU + Host CPU/NUMA/OS 全栈指纹、短窗口 Nsight/msprof 清单、DataLoader 二分脚本。
- 全栈精确筛选：`python scripts/query_kb.py --help`
- 结构与溯源校验：`python scripts/check_kb.py`
