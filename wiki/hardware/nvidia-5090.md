---
title: "NVIDIA RTX 5090 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: 5090
interconnect: [single-card, pcie]
status: verified
updated: 2027-01-02
tags: [hardware-profile, nvidia, gpu, 5090, blackwell, sm_120, nvdec, nvenc, vllm, mxfp4, gptq]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md
  - cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md
  - cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md
  - cases/2026-12-08-rtx5090-av-pipeline-ablation.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
  - cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md
---

# NVIDIA RTX 5090 硬件约束档案

> **状态说明**：`verified`（已由 1×8 RTX 5090 实机微基准与多阶段视频/VLM 管线全量压测验证）。RTX 5090 是消费级 Blackwell（`sm_120`，170 SMs，`nvidia-smi` 显存总量 `32,607 MiB / 31.84 GiB`，扣除 CUDA 上下文后实测净可用约 `31.36 GiB`）高带宽卡，**与数据中心 SXM/NVLink 卡（如 H100）在精度累加路径、多卡互联与媒体引擎驱动会话上限上差异极大**，切勿直接照搬数据中心结论。

## 1. 计算与原生精度特性（`sm_120` 实测）

基于单卡 RTX 5090（PyTorch `2.10.0+cu128` + CUDA `12.8` + cuDNN `9.10.2` + Triton `3.6.0`），大尺寸线性层 GEMM（`[7777, 2048] @ [2048, 12288]`）单变量实测吞吐如下：

| 精度与实现路径 | 单次耗时 | 实测算力 | 相对 BF16 | `sm_120` 关键约束 |
| :--- | ---: | ---: | ---: | :--- |
| `BF16 F.linear`（默认 / `reduced_precision_reduction=True`） | `1.769 ms` | `221.3 TFLOPS` | `1.00×` | `allow_bf16_reduced_precision_reduction` 开关无加速（`221.3` vs `221.6 TFLOPS`，噪声内） |
| `FP16 F.linear`（`allow_fp16_accumulation=False`，FP32 累加） | `1.772 ms` | `220.9 TFLOPS` | `1.00×` | 默认 FP32 累加下与 BF16 同速，纯切 FP16 无收益 |
| `FP16 F.linear`（`allow_fp16_accumulation=True`，`CUBLAS_COMPUTE_16F`） | `1.299 ms` | `301–304 TFLOPS` | **`1.36×`** | 仅显式开启 FP16 累加才解锁高算力档；需校验模型激活峰值远离 `65,504` |
| `RowWise FP8`（TorchInductor 融合动态量化） | `0.964 ms` | `427.8 TFLOPS` | **`1.93×`** | 融合前序 RMSNorm/GELU/SiLU，实测快于不透明 `custom_op` 约 20% |
| `BlockWise1x128 FP8`（PyTorch 2.10 原生路径） | — | — | **不支持** | PyTorch 2.10 仅支持 Hopper SM90，`sm_120` 直接抛 `NotImplementedError` |
| `BlockWise1x32 MXFP8`（Triton 单遍量化+`SWIZZLE_32_4_4`+`E8M0` `scaled_mm`） | `0.671 ms` | `583.7 TFLOPS` | **`2.64×`** | Blackwell 原生微缩放 FP8 路径，零 Dynamo 图中断，但需保护离群层 |

- **消费卡常见陷阱**：不是硬件不支持低精度，而是特定框架版本对 `sm_120` 存在 SM90 专属 kernel 报错、默认回退至低速累加路径，或在多阶段均衡管线中算子提速被其他硬件引擎（NVDEC/NVENC/CPU）掩盖。此外，纯 FP16 TensorRT 视觉 ViT（如 V-JEPA2）在全黑/过曝极端帧下会出现浅层残差溢出 `NaN`，需将首两块（Block 0/1）锁定 BF16 护栏。详见 [Blackwell 精度与 VLM 量化权衡](../inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) 与 [多模型 TRT 显存与图捕获](../inference/gpu-tensorrt-multi-model-vram-and-cuda-graph.md)。
- **实测持续供电天花板（`575 W` TDP）与“虚高 SM 假填充”辨伪**：实机 `nvidia-smi` 功耗上限 `575.0 W`；8 卡多模型纯 FP16/BF16 TensorRT 满载管线（稳态 SM `91.5%`、峰值 `95.3%`）下，单卡稳态均功耗可达 **`543.1 W`（`94.5%` 供电上限）**，单机算力与供电空间基本触顶，继续提量应转向横向加机。另在 64 卡纯 BF16 离线视频管线实测中，消除静态 `batch=32` CNN 的 ~69% 重复填充算力（2k 单变量最慢节点 `-10.3%`；12k 叠加 `K=11`/聚批窗口的联合改动相对前轮）后，单卡稳态均功耗反降 **`-28.0 W`（`495.1 → 467.1 W`）**、SM 从 `95.17% → 93.52%`，而有效吞吐反增 **`+8.93%`**，提示高 SM/高功耗必须结合有用引擎与真实产速联合判读。
- **`sm_120` vLLM 0.32（CUDA 13.0 + FlashInfer 0.7.6）4-bit MoE 与 Attention 后端兼容矩阵（实测确认）**：
  - **推荐稳态路径**：`Marlin MXFP4 W4A8-FP8`（`VLLM_MARLIN_INPUT_DTYPE=fp8`, 须守 `use_fp32_reduce=True, use_atomic_add=False, block_size_m=64`）+ `fp8_per_channel` Linear + `FP8 E4M3 KV` + FlashInfer 默认 XQA Attention，单卡 30B-A3B Decode 实测达 **85–90% GDDR7 物理带宽**（1,792 GB/s 标称上限）；若全量细粒度评测暴露 4-bit RTN 精度缺口，可直接通过零运行时开销离线 **Per-Expert Block-32 Cholesky GPTQ-v2 MXFP4**（搭配 `BF16 LMHead`）在不改 Marlin 内核、仅损 `-2.4%` 吞吐下追平原生 BF16，亦可通过在线/离线对称 `INT4-g32`（`uint4b8` + BF16 g32 尺度）走同款 `Marlin W4A8-FP8` 内核。
  - **已证伪 / 不可用路径**：真 `NVFP4 W4A4`（`CUTLASS` / `Humming`）因 group-16 scale 比 MXFP4 group-32 翻倍致权重反胖 `+0.85 GiB` 挤掉 `40k–60k` KV 并发，Decode 实测反慢 **`12%–18%`**（投机档 `F2 -17.3% / ST -18.1%`）；解锁的 `B12X` 路径全线落后（`B12X MXFP4 W4A8-MX` 慢 `24%–34%`、`B12X NVFP4 W4A4` 慢 `~32%`、`B12X NVFP4 W4A8-MX` 慢 `~51%`），`Marlin NVFP4 W4A16` 亦慢 `~22%` 且精度均不优于 `Marlin MXFP4 W4A8-FP8`；`FLASHINFER_CUTLASS` Ninja 编译失败；在线 `nvfp4_per_token` 仅支持非消费级数据中心架构；`fp8_per_block` 触发 DeepGEMM CUDA error 719；`mxfp4` Linear 遇维度不可被 32 整除（如 `4304`）报错；关 `use_trtllm_attention` 暴跌 **`-60%`**，`FLASH_ATTN` 与 `use_inductor_graph_partition` 初始化报错；隔离 CUDA Overlay 容器下跑 BF16 `enforce_eager=True` 需显式设 `moe_backend=triton` 并注入 `LIBRARY_PATH` 防 FlashInfer `fused_moe_120` JIT 缺 `-lnvrtc`。详见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md)。

## 2. 显存容量与多进程显存分配特征
- **核心矛盾：GDDR7 带宽高，但单卡物理显存仅 32 GB（`nvidia-smi` 总量 `32,607 MiB`，扣除 CUDA 上下文后净可用约 `31.36 GiB`），极易先撞容量墙**。在严格生产红线（如 `≤ 29 GiB`）下，多进程共卡部署需预留缓冲以防瞬时碎片 OOM。
- **多进程 `per_process_memory_fraction` 过紧陷阱（实测确认）**：在多进程共卡部署 PyTorch 推理时，若把单进程 `torch.cuda.set_per_process_memory_fraction` 压得过低（如 `0.195`），即便整卡 `gpu_free` 仍有 `> 20 GiB`，也会触发 `CUDACachingAllocator` 频繁 `retries`（单 batch 可暴增至 `5–26 s` 尖刺，占单阶段耗时 `71%`）；适当放宽配额（如 `0.225–0.235`）即可使 retries 归零。
- **CUDA MPS 显存膨胀预警（实测确认）**：单卡 6+ 并发进程下开启 CUDA MPS 可明显提升并发吞吐（实测风暴压测 `+15.7%`），但 `nvidia-smi` 统计的物理显存显著上浮（压测曾推高至 `29.8 GiB`）；在 32 GB 显存红线下不可盲目开启，必须同步收紧各角色原生/PyTorch 显存预算。
- **多模型 TensorRT 11.5 `USER_MANAGED` 共享工作区与 Myelin 图捕获坑（实测确认）**：32 GiB 卡共驻十余个 TRT 引擎时，全卡共享工作区由 `max(device_memory_size_v2)` 决定——收紧最高水位引擎的 `max_B` 与 `WORKSPACE` 预算可单卡净省 **`3.71 GiB`**（`6,302.6 → 2,592.0 MiB`）；切忌在 32 GiB 卡上盲目开启 `opt_level=5` + `MAX_B=16`（工作区膨胀 `+2.0–4.7 GiB` 且生成 Myelin `__myl_GathReshTran` 节点触发 `CUDA error 901` 迫使 CUDA Graph 禁用，端到端反慢 `+10.74 s`）。另 TRT 11.5 在 `sm_120` 建上下文时须改用 `ExecutionContextAllocationStrategy.USER_MANAGED` 且临时清除 `NVIDIA_TF32_OVERRIDE`。
- **多模型常驻语音链路低余量 OOM 退避陷阱（实测确认）**：8 卡常驻共卡语音检测与识别链路中，重负载片后 ASR 推理卡显存余量跌至 **`2.3–2.8 GiB`** 即触发语言识别 OOM 与动态拆批，导致最慢分区 `421.8 s` 中高达 **`395 s` 耗在显式退避**（托管端最慢分区亦累计等待 `240 s`）；且仅将同卡分段解码器 KV 预算从 `8 → 4 GiB` 仍无法消除重试，须分别核算各角色活跃期与留足显存余量，绝不用 OOM 重试替代预算规划（详见 [音视频实证](../../cases/2026-12-08-rtx5090-av-pipeline-ablation.md#瓶颈诊断证据)）。
- **多卡扩散 SP 仅分片下游阶段，不省去 SP 前临时峰值（实测确认）**：8×5090 原生 SP 扩散链路中，极端纵图输入在视觉位置插值（序列 split 之前）即单次申请约 **`10.12 GiB`**，即使干净首请求也会在进入 DiT 前 OOM；32 GB 预算必须合并核算 SP 前临时张量、通信、流式 decoder 与 Host 暂存重叠峰值（详见 [扩散容量与测量](../inference/diffusion-capacity-and-measurement.md)）。
- **单卡 vLLM 高并发 KV 容量甜点与 `expandable_segments` 负优化红线（实测确认）**：32 GiB 卡服务 30B-A3B MoE 时，`BF16 KV` 仅约 `82k` tokens（`bs=64` 即抢占倒退），切 `FP8 E4M3 KV (bs=64)` + 在线 `FP8 LMHead`（省 `297 MiB`）可扩至 `~236k` tokens 解锁 `C=256`（安全水位 `mem=0.960–0.962, ws=64MB`；`mem>=0.978` / `ws=32MB` 触发图捕获 OOM，`FULL_AND_PIECEWISE` 多吃 `1.5–2 GiB` KV 反慢 `-2.32%`）；此外在 `FULL_DECODE_ONLY` CUDA Graph 推理下，开启 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 会导致同卡 `F2 -2.35%`、8 卡长稳 **`-4.09%`** 退化，必须显式 `unset`（详见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) 与 [Host 排查树](../../playbooks/host-os-triage.md)）。

## 3. 媒体引擎物理规格与并发墙（NVDEC / NVENC 实测）
- **物理引擎规格**：单卡 RTX 5090 配备 **2 个物理 NVDEC 引擎、3 个物理 NVENC 引擎**（8 卡机物理总计 16 NVDEC / 24 NVENC）。
- **NVDEC 像素验收**：100 个源中 89 个可与同机 CPU 参考按 PTS 配对，88,352 帧像素一致。其余参考有损坏 NAL，单列后复核。[解码初筛](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md)
- **NVDEC 并发拐点场景分界（条件 A 混合软硬解 `K=8` vs 条件 B 严格零偏差纯 NVDEC 分档拐点）**：
  - **条件 A（允许 `≤1080p` 混合 CPU 软解分流，`4B+4..6E`）**：进程级扩展探针（`K=1..10`）与全量 8 卡对照实验证实每卡并发 NVDEC 会话数在 **`K=8`** 达到吞吐拐点；强行推高至 `K=10` 会引发驱动/CUDA 上下文争用（实测 `session_nvdec` 恶化 `+46–60%`、`encoder_startup` 恶化 `+70–90%`、并行解码任务退化 `+10–16%`）。
  - **条件 B（严格零成片偏差、禁止 CPU 软解，多阶段纯 NVDEC 共卡）**：64 卡多档消融证实，在 `4B+8E`（12 路纯 NVDEC）下硬套 `K=8` 会引入 **`6,894.8 s` 信号量空等**并拖慢热复用快车道（`SHORT_HIT 0.40→0.95 s`，活期 `108.7→110.5 s`）；而盲扩至 `6B+6E+K=12` 在 2k 即顶至 `28.00 GiB` 显存且双阶段退化（最慢节点 `92.7→97.3 s`）。按负载特征分档配比达帕累托最优：**短视频 Encode-heavy（`≤10m`）选 `5B(2.0G)+6E+K=11`**（12k/3,000h VRAM `27.16–27.73 GiB`、DEC `74.3–75.0%`）；**中长视频 Basic-heavy（`10–30m / >30m`）选 `6B(1.75G)+4E+K=12`**（T2 较 `5B+6E` 再快 `+4.5%` 且 VRAM `-0.28 GiB`；`6B` 为 NVDEC/RAM 饱和拐点，扩至 `7B+3E+K=13` 总墙钟反慢 `+2.0%` 且每节点 RAM `+34.0 GiB`）；**混合非 4K 选 `6B(1.75G)+5E+K=12`**（3,000h 5 轮落盘峰值 `28.58 GiB < 28.75 GiB`）。
- **`PyNvVideoCodec 2.2.3` 跨视频复用 H.264 DPB 锁与 AV1 元数据崩溃边界（实测确认）**：
  - 跨视频复用同一 `PyNvVideoCodec` 解码器槽时，若首条为 `Baseline (bf=0)` H.264，驱动会锁定低 DPB 深度且后续不扩容，导致同分辨率 `High (bf=4)` B-pyramid 流静默花屏/错帧；新建 H.264 可复用槽时先送 1 帧 Max-DPB（`refs=16, bf=4`, `surfaces=16`）预置包排空，配合 4 槽 `≤295 MiB` LRU、归还前 `cuStreamSynchronize` 与重试禁缓存，在百万级成片核对中达 `0` 花屏、`0` 重试与 100% 比特精确。
  - `PyNvVideoCodec 2.2.3` 直传原始 AV1 packet 给 `libnvcuvid` 时，遇非标准 `OBU_METADATA (type 5, metadata_type=6)` 会在 `pkt=0` 当场 `SIGSEGV (rc=-11)`；入解码器前剥离 `OBU_METADATA (5)` 与 `OBU_PADDING (15)` 即可零回退根治（42,389 帧像素 `max_abs_diff = 0`，较 `libdav1d` 快 `2.03×–4.03×`）。
- **NVDEC 过载突破方法（按条件 A/B 分流）**：**条件 A（允许 `≤ 1080p` 混合 CPU 软解）**保持每卡 NVDEC 并发额度 `≤ 8`，在同机已解锁多路 NVENC（如 6 路 NVENC/卡）时，对低分辨率溢出流采用机会式 CPU 软解分流，并将 NVDEC 保留给 2K–4K / 高码率流；**条件 B（严格零成片偏差、严禁 CPU 软解）**改用 `PyNvVideoCodec` 同几何 4 槽 `≤295 MiB` LRU 热复用（含 H.264 Max-DPB priming）配合按时长分档车道（短视频 `5B+6E+K11` / 中长视频 `6B+4E+K12` / 混合非 4K `6B+5E+K12`）。无论条件 A/B，解码一结束均须立即归还槽位，勿在后续封装阶段占坑。详见 [混合视频解码与非阻塞 NVENC DMA](../data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)。
- **CUVID 软件上下文缓存池 vs 物理引擎（实测确认）**：单卡物理 NVDEC 仅 2 引擎，但软件层缓存的 `CUvideodecoder` 上下文池（按分辨率×编码×位深分桶）在混合分辨率数据集下需高于 `24` 槽（扩至 **`40` 槽**可将反复销毁重配耗时由 `28.89 → 8.84 s`，`-69.4%`）；池内空闲上下文仅静默待命，不争抢硬件，真正活跃并发由解码线程数（如 `7` 线程/卡）控制。配合同流异步 4 槽 unmap 环消除每帧 sync，可将解码线程 CPU 总耗降 **`-45.9%`**。
- **NVENC 消费卡整机并发限制与软硬编选型边界（实测确认）**：
  - **区分物理引擎、驱动会话上限与实验并发**：尽管 8×RTX 5090 物理具备 24 个 NVENC 引擎，但消费级默认驱动存在**整机级并发会话限制——8 卡默认同时只能开 8 路 NVENC**；若要在 8 卡上拉满 24 路物理引擎乃至 6 路/卡高并发，必须采用特定方式/环境配置解除限制。另一次四路编码对照中设置的 2 路 NVENC 仅代表该实验脚本的并发参数，非驱动物理上限。
  - **非阻塞流 DMA 竞态**：高并发使用 `CU_STREAM_NON_BLOCKING` 提交 NVENC 时，复用 pageable 或无同步缓冲会触发静默 UV 撕裂/花屏，需用 8-slot pinned host 环形缓冲 + 异步 2D 显存拷贝。
  - **软硬编分界**：CPU 充裕离线交付默认优先 CPU `libx264`（四路 1.0× 目标档中软编体积比硬编小 `15.1%`，即硬编比软编大 `+17.8%`；注意该轮 CPU 与 NVENC 计时含不同轮次并发负载）；**同机 Host CPU 吃满（80–89%）且已解锁多路 NVENC** 时选 GPU 卸载，2 条 4K 近 60 fps 样本中硬编呈速度候选优势（迁移前需同轮复测）。详见 [视频重编码与码控选型](../data-pipeline/video-encode-codec-and-x264-pareto.md) 与 [编解码配置对照](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md)。

## 4. 互联拓扑与多卡扩展墙
- **最大硬红线：无 NVLink，卡间仅走 PCIe**（常受主板 PCIe 通道拆分、CPU Root Complex 与 PCIe P2P/ACS 配置制约）。
- **并行选型场景分界**：
  - **条件 A（单卡可容纳、DP 吞吐优先）**：能单卡放下的推理或视频流水线优先做 **DP（每卡独立副本 + 负载均衡调度）**；在多卡 5090 上直接照搬 H100 等 NVLink 卡的 `TP=4/TP=8` 极易被 PCIe AllReduce / 细碎量化归约拖垮（30B-A3B MoE 实证：同 64 条集 BF16 `TP=4` 仅 `0.320 c/s/G`、8-bit `TP=2` 被 PCIe AllReduce 锁死在 `0.593 c/s/G`，压入 4-bit 单卡 `TP=1` 纯 DP 同 64 条集即跃升至 `B2 1.025` [`1.73×`] / `F1 2.016 c/s/G` [`3.40×`]，10s `F2/ALL` 口径达 `2.485–4.518 c/s/G`［联合含 4-bit/FP8 KV 与去 PCIe AllReduce］；单变量关 CUDA Graph `--enforce-eager` 反慢 **`4.62×`**；多模态扩散 TP/CP 反例另见 F01/F02）。
  - **条件 B（多模态扩散单请求容量/时延受限）**：8 卡原生 SP（`SP8/PHAA2`）已有指定实测（CUDA 13 / PyTorch 2.12，与本卡既有 CUDA 12.8 / PyTorch 2.10 视觉管线证据按版本独立保存，不抹平栈差异），不可由“PCIe 优先 DP”推断 SP 无效；同机 FP8 wire 按 peer 16 字节对齐与局部输出预测聚合见 [packed 通信与分片输出](../inference/diffusion-packed-communication-and-sharded-output.md)。
- **执行与图捕获**：`torch.compile(fullgraph=True, dynamic=True)` 配合持久化 Inductor/Triton 磁盘缓存可将 8 卡冷启时间减半（如 `~210–354 s → ~115–171 s`）；多进程共卡下严控 CUDA Graph 捕获档位数量以节省 32 GB 显存。

## 5. Profiling 工具链与核心指标
- **主力工具**：`nsys`、`ncu`、`nvidia-smi topo -m`、`nvidia-smi dmon`（同时监控 `SM / DEC / ENC / Mem` 四维）、PyTorch `torch.cuda.memory_stats()`（必盯 `num_alloc_retries`）。
- **必看指标**：四引擎平衡度（SM / NVDEC / NVENC / Host CPU）、峰值显存余量与 OOM/退避事件、卡间负载偏斜度（SM max-min spread / 最慢分区墙钟）、`num_alloc_retries`、PCIe 通信占比。

## 6. 关联实证案例与技术页
- 常驻语音实验及 Host 环境见 [启动检查和批次稳定性](../inference/resident-decoding-and-batch-stability.md) 与 [受测 Intel x86_64 平台](cpu-x86-intel-f6m173.md)。
- 正向多步消融案例：[RTX 5090 30B-A3B 纯音频 MoE 全量 2,249 条 GPTQ-v2 MXFP4 与 QuaRot/B12X 消融复盘](../../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md) · [RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融（4-bit 选型、融合与无损投机）](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) · [1,000–3,000 卡 DataLake 控制面、限流、背压与防掉零治理复盘](../../cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md) · [8×8 RTX 5090 全非 4K 离线视频质检重编码与 2B VLM 零损消融复盘](../../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md) · [8×RTX 5090 视频转码与多模态向量化管线多步消融复盘](../../cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) · [8×RTX 5090 六模型纯 FP16/BF16 TRT 视觉质检管线三轮复盘](../../cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md) · [多模态扩散推理的并行、显存、通信与流式解码多步复盘](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)
- 无收益与选型边界案例：[均衡管线 VLM 量化无收益复盘](../../cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md) · [H.264/H.265 软硬编与 x264 Preset/CRF 帕累托消融复盘](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md)
- 关联技术页：[Blackwell 消费卡 vLLM MoE 量化与零训练双路 N-gram 无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [Blackwell 精度与 VLM 量化权衡](../inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [多模型 TRT 显存与选择性 CUDA Graph](../inference/gpu-tensorrt-multi-model-vram-and-cuda-graph.md) · [扩散 packed 通信与分片输出](../inference/diffusion-packed-communication-and-sharded-output.md) · [扩散容量与测量](../inference/diffusion-capacity-and-measurement.md) · [混合视频解码与非阻塞 NVENC DMA](../data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) · [视频重编码格式与 x264 帕累托选型](../data-pipeline/video-encode-codec-and-x264-pareto.md) · [Ray Data 调度与背压治理](../data-pipeline/ray-data-scheduling-and-backpressure.md) · [千卡级 DataLake 控制面与防掉零架构](../data-pipeline/distributed-datalake-controlplane-and-io-governance.md)
- 检索命令：`python scripts/query_kb.py --chip 5090` / `python scripts/query_kb.py --chip 5090 --outcome no-gain`
