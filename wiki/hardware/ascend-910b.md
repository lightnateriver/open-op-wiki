---
title: "Ascend 910B 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 910b
interconnect: [single-card, hccs, roce]
status: verified
updated: 2027-01-02
tags: [hardware-profile, ascend, npu, 910b, 910b3, hccs, l0c, ub, fractal-nz, ascendc]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
  - cases/2026-12-11-ascend-operator-fusion-numerics-and-consumer-ablation.md
  - cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
  - cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md
---

# Ascend 910B 硬件约束档案

> **状态说明**：**910B3（64 GiB / 20 Cube / 40 AIV，CANN 9.1.0 + `torch_npu 2.10.0.post4`）** 已通过硬件 PMU、40 组多形状压力矩阵与 50 组算子核边界回归实证升格为 `verified`；其余子型号（910B1 / 910B2 / 910B4）规格与速度倍率不可与 910B3 混算，未确认参数仍标待测。

## 1. 计算与原生精度特性
- **核心架构（910B3 实测确认）**：AI Core 采用 **Cube（矩阵，20 核）+ Vector（向量，40 AIV 核）分离** 与 **AICPU** 协同模型；算子调度对 Cube/Vector 流水线重叠与片上缓存极其敏感。
- **精度与原生算力特性**：
  - 无原生 FP8 Tensor 单元，低比特推理围绕 **BF16/FP16、W8A8（INT8）或 W8A16** 展开；实测 `TorchNPU 2.10.0.post4 / CANN 9.1` 扩散主线即为 INT8 线性与 BF16 接口，切勿直接照搬 NVIDIA H100 的 FP8 量化、CUDA FP8 wire、Sage 算子或 SM120 CTA/L2 经验（后端组合联合收益仅保留在 L4 案例）。
  - **大维度 W8A8 `FRACTAL_NZ`（format 29）**：对 `out >= 7168` 的大输出通道线性层将 INT8 权重离线转为 `FRACTAL_NZ` 后，`QuantBatchMatmulV3` 实测可达 **`495–536 TOPS`**（约 910B3 INT8 理论峰值的 84–91%）；但切忌在 20 Cube 核上融合超大输出 QKV（`14,336–21,504` 通道）NZ MatMul，分块与 L2 局部性退化反而导致单卡 `-2.4%` 降速。
  - **910B1 混合 MoE/GDN 精度与类型回退边界**：Router 直出 FP32（消除 40 层 72 次隐式 BF16→FP32 回退，单轮 `-12.17 ms`）；严禁将残差 Norm 对 4 路 Hyper-Connections 共享单缩放因子直出 INT8（虽省 `-2.42 ms` 但全量 MME 暴跌 **`-150.4 pts`** 永久淘汰，详见 [三线融合生产案例](../../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)）。
- **片上缓存硬墙（PMU 实证，写 Ascend C 算子必读）**：
  - **128 KB `L0C` 2-bank Ping-Pong 墙**：在长序列量化 Attention 核内，Cube1（`Q×K`）依赖双 64 KB `L0C` bank 做 `unitFlagMode=3` ping-pong 流水。强行拆出 1 个 bank 给 Cube2（`P×V`）实现 Cube1/Cube2 交错调度，会破坏 ping-pong 并导致 `aic_fixpipe_time` 暴涨（`3.83 → 6.24 ms`），整体 Attention 反慢 **`+39.4%`**。因此 910B3 上长序列 Attention 必须接受顺序 Cube1+Cube2 调度架构下限。
  - **192 KB `UB`（实测平台查询 `196,608 B`）容量硬墙、两阶段缓冲策略与 `PIPE_V` 竞态陷阱**：新建通用矢量融合核默认走标准 `TQue` 防手工多事件死锁；仅当 PMU 明确暴露高 `ResourceConflict` 且冲极限吞吐时，再降级为裸 `TBuf` 按 `mod-1024/2048` 错位排布双缓冲地址，可将 `ResourceConflict` 从 `22.9%` 压至 `0%`（Vector 利用率达 `92.5–94.2%`）；**硬坑**：① 切忌按其他架构 UB 容量放行缓冲——曾有 `230,656 B` 候选在实测 `196,608 B` 910B3 上直接越界，迁移须按真实设备身份重核；② Ascend C 核内 `copy_ubuf_to_ubuf` 后紧接同址 `vmuls` 等矢量计算若漏加 `pipe_barrier(PIPE_V)`，硬件**零报错、零 NaN 却静默输出错误数值（`maxDiff=65536`）**。
  - **UB 尺度表容量上限（实测）**：block-128 量化 Attention 在 UB 分配 `4096 B` scale 缓冲时仅覆盖 `<=131,072` tokens，扩至 `8192 B` 可无痛支持至 **`262,144` tokens**；超过该上限须显式回退至安全路径。
  - **`dav-2201` Ascend C 矢量指令与编译器硬坑（910B3 实测）**：① 硬件矢量重复计数 `repeatTimes` 为 `uint8_t`（上限 `255`），大特征宽度（如 `F=16,384` `reps=256`）直接传入会静默回绕为 `0` 致 `max_q_diff=91`，必须按 `<=128` 分段；② `Muls` 等矢量指令写往非 32B 对齐 UB 偏移会触发硬件异常 `507035 (vector core exception)`，且手工多事件 ping-pong 易死锁，除 PMU 证实高 `ResourceConflict` 的特调路径外应坚持 32B 对齐缓冲与标准 `TQue`；③ `__aicore__` 核内不支持 `static_cast<float>(uint32_t)`，整除倒数应由 Host 预计算 `float invCols` 传入。

- **910B1 小矩阵反例（单卡图回放）**。T=4 时 TextGR 和 GDN 由 BF16 换到 W8A8，分别从 10.65、17.48 µs 升至 27.16、27.26 µs。T=1 输出头则从 BF16 ND 的 147.5 µs 降到 W8A8 的 90.9 µs。另有 TP4 专家中间维 128 在该 A8W4 路径未过对齐检查。按形状、投影和布局复测，见[消融与微基准](../../raw/2026-12-23-inference-910b1-wave710-evidence.md)。

## 2. 显存容量与带宽特征
- 不同子型号存在显存容量差异（常见 32GB / 64GB 档位），做大并发或长上下文部署前必须核对具体 SKU 的 HBM 容量与带宽。
- **子型号证据边界（复用本卡 `chip: 910b`）**：910B1 与 910B3 按真实设备身份区分（业务环境标签不能代替硬件型号）；8×910B3（64 GiB）的三种 VAE 后端组件、VC+融合组合与全形状 40 用例压力矩阵、8×910B1（64 GiB）的共享 FP16 存储配对，以及两者各 32 个实际输入自定义 NZ GEMM 回放点与各 8 个完整模型格（均存在整网负例：910B1 含 `-0.49%`、910B3 含 `-1.98%`，不可由单投影全正外推整网全正，且额外合并权重约占 `5.39 GiB/逻辑设备`）均分别记录在对应 L4 案例中；外部工作簿的 910B2 标签缺完整运行指纹，**禁止混算 910B1 / 910B2 / 910B3 速度倍率**，未确认的 910B1/B2/B4 Host/拓扑/带宽数值留待实测。
- **PyTorch 缓存池 vs CANN `NPUWorkspaceAllocator` 双池饥饿陷阱（910B3 实测）**：
  - `TASK_QUEUE_ENABLE=2` 异步发射队列会提前把大量临时张量压入 `PyTorch NPU CachingAllocator`（`max_memory_reserved` 快速贴近 64 GiB），**直接饿死底层 CANN 算子独立的 `NPUWorkspaceAllocator`** 并引发 OOM + `SIGABRT`。
  - 仅在复用预分配静态缓冲池的快路径允许取消逐块同步（`lag=0`）；动态分配回退路径**或叠加高速自定义 Ascend C 融合核缩短 Host 下发周期后**，必须保留 `lag >= 1` 逐层事件限流（`0 ms` 开销），且在 64 GiB 910B3 流式常驻混排下将 `max_memory_reserved` 压在 `<= 52–53 GiB` 以避开 `53.7–58.2 GiB` 区间触发的 `NPUCachingAllocator` 整理尖刺（`+10–25 s`）；多形状通信缓冲池必须设 LRU 上限（实测 `max=2` 锁在 `0.23–1.05 GiB`）。
  - 请求尾若 `memory_reserved < 54 GiB`，调用 `gc.collect() + empty_cache()` 实测释放 `0 B` 却耗时 `1.20–2.18 s`（解除 ~10 GiB 映射），应按水位门控跳过。
- Decode 阶段同样受 HBM 带宽约束，同时需关注算子下发与小 kernel 碎片开销。

## 3. 互联拓扑与多卡扩展墙
- 机内常见 **HCCS** 全互联/环状拓扑（视整机形态，实测 8×910B3 节点 HCCS 理论域内高带宽 `~392 GB/s` 档位），跨机常见 **RoCE**；通信集合栈为 **HCCL**。
- 实测并行策略时需用 `npu-smi info -t topo` 核对物理互联拓扑，避免跨非直连拓扑盲目拉高 TP。
- **HCCS 域内通信瓶颈形态（910B3 SP8 实测）**：
  - 长序列 `S≈49K` 8 卡序列并行下，对 Attention 输出 `O` 做 INT8 压缩砍掉 `-48.44%` 通信量，20 步 DiT 仅省 **`-0.025 s`**，说明机内 HCCS 暴露通信主因是尾段同步与跨卡计算微差而非线速瓶颈。
  - **有效降通信手段**：① All-to-All 前对 Q/K 做 block-128 INT8 量化并将 per-block scale 打包至张量尾部扩展行（仅增 `+0.19%` 负载），单请求直接消除 **2,000 次**小集合通信；② 3 段头切分流水（如 `(2,3,2)` 替代 `(5,2)`）缩短首/尾段暴露通信（实测首段 `A2A(K0)` 暴露由 `33.7 → 15.2 ms/step`）。
- **`HCCL_OP_EXPANSION_MODE=AIV` vs `SDMA` 权衡（实测确认）**：开启 `AIV` 通信在纯 DiT 阶段省 `-0.391 s`，但与并发 50 层 VLM 文本编码争抢 40 个 AIV 核导致 Text 阶段反慢 **`+0.205 s`**；搭配异步流水切回默认 **SDMA** 可获净收益且零算力争抢。
- **同机 8 卡 TDP / 温控频差偏斜（实测确认）**：长时满载下同机 8 卡存在约 `±1.5%`（`~34 ms/step`）实际频率差，导致集合通信被最慢卡钉住；节点标定非均匀序列切分可将最慢卡单步从 `2,363 → 2,329 ms`，跨机部署时退回均分（省 `1.06 GiB`，需注意 `M` 维变化带来的微小 BF16 舍入轨迹偏移）。
- **8×910B1（64 GiB，全互联 HCCS）1P1D 部署通信边界（实测确认）**：`npu-smi info -t topo` 确认为机内 8 卡全互联 HCCS 时，1P1D 中跨实例 P→D KV 传输走独立传输层 RoCE，**切忌在启动脚本中保留 `HCCL_INTRA_ROCE_ENABLE=1`** 压制机内 TP4 HCCS 集合通信（与 `HCCL_OP_EXPANSION_MODE=AIV` 等 5 项打包启用后，`16K×C32` TPOT 再降 `-8.5% ~ -12.3%`，联合收益边界详见对应 L4 案例）。

## 4. 执行模型、图捕获、资源并发与 Host 耦合特征
- 推理图优化主要涉及 **ACL Graph / GE 图模式 / CANN 算子融合**，注意动态 shape 触发图重编译或回退，以及落回 **AICPU** 导致的整条流水线同步阻塞。
- **vLLM-Ascend Decode 整图捕获与 `TASK_QUEUE_ENABLE=2` 冲突（910B1 / CANN 9.3.0 / `torch_npu 2.10.0.post7` 实测确认）**：
  - 40 层混合 GDN/稀疏 Attention 在 `PIECEWISE` 下切出 80+ 碎片图受 Launch 墙主导；单变量切 `FULL_DECODE_ONLY`（且 `cudagraph_capture_sizes` 覆盖 `max_num_seqs × (1 + num_speculative_tokens)`）后，`16K×C32` TPOT 由 `105.50 → 18.84 ms`（`-82.1%`, 仅 `+0.21 GiB` HBM）。
  - 在该栈下开启 `TASK_QUEUE_ENABLE=2` 与 PTA `FULL_DECODE_ONLY` Graph Capture 冲突导致捕获失败，必须保持 `TASK_QUEUE_ENABLE=1`。
- **严防 `leaf_level` CPU Offload 吞噬算力（910B3 实测）**：50 层 VLM 文本编码器逐层 CPU offload 时，Profiler 实测 **`83.6%`（`3,252 ms`）** 耗在 H2D 搬运空等（纯计算仅 `384 ms`）；常驻 NPU 后压缩至 `~1.0 s`（代价 `~8.5 GiB/卡`，超长序列/多参考高显存负载按需卸载 Text 编码器防 OOM）。
- **请求级 NPU 缓存消除 Host 空隙**：将每步重复的 RoPE / Span / 校验逻辑与隐式 NPU-CPU 同步移至请求级 NPU 缓存，可将 8 卡 `Free` 空隙由 `22–30 ms/step` 压至 **`1.5–2.8 ms/step`（`0.09%`）**。
- **单卡次流争抢反例 vs 纯 CPU 后台线程重叠**：
  - 在已满载 Video VAE 的单卡上用次流并发 Audio VAE 解码，因共享 AI Core 发生严重争抢，导致 Audio 解码从 **`0.13 → 1.61 s`（恶化 `12.4×`）**、Video VAE 从 `2.86 → 3.15 s`；
  - 将纯 Host CPU 任务（多图并发解码、Gaussian Latent 噪声预采样、4 槽 Pinned Ring 异步 MP4 软编）放到后台 CPU 线程与 NPU 重叠，可做到零 NPU 争抢且 100% 比特精确。
- 常见配套 **鲲鹏 ARM64（多 NUMA 节点）**，务必结合 `playbooks/host-os-triage.md` 核查 **NUMA 亲和绑核、64KB vs 4KB 页大小、多线程争抢**；在线生成式视频输出在 ARM64 上配 4 槽 Pinned Ring + `libx264 ultrafast/CRF 18` 可将 `slot_wait` 由 `0.33 s` 压至 `78–89 µs`。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`（硬件 PMU）、`torch_npu.profiler`（Level 1 `PipeUtilization`）、`npu-smi info`。
- 必看指标：
  - 计算与片上核：`aic_mac_ratio`、`aic_fixpipe_time`、`aic_mte2_ratio`、`aiv_vec_ratio`、`ResourceConflict`、`L2 read hit`、AICPU 耗时占比；
  - 流水与同步：Host 下发空隙（`Free` / `Task Wait`）、`Communication (Not Overlapped)`、多卡 `max(Compute) - min(Compute)` TDP 频差；
  - **实际运行频率与测量口径**：910B3 在特定随机 INT8 窗口中实测 `current` 中位 `1600 MHz` 低于额定 `1800 MHz`（同窗读到原因 `mask 8`），不得用额定频率冒充持续运行频率，详见 [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)；
  - **显存与进程观测口径**：driver 物理 HBM、PyTorch `allocated/reserved`（盯防 `reserved` 接近上限饿死 `NPUWorkspaceAllocator`）与进程 `RSS/PSS` 需各自独立核对，worker 退出后非零驱动基线不自动等于显存泄露；不依赖 CUDA 的通用排空与 OOM 诊断见 [扩散容量与测量](../inference/diffusion-capacity-and-measurement.md)。

- **910B1 四卡归约等待**。若同一步只有首个归约显著偏长，对齐各 rank 到达时刻，并核对[鲲鹏宿主线程亲和性](cpu-arm64-kunpeng.md)。见[多模态 1P1D 实测](../../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md)。

## 6. 关联实证案例与技术页
- 多步消融实证：[多模态扩散推理的并行、显存、通信与流式解码多步复盘](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md) · [8×Ascend 910B3 多模态音视频扩散推理全链路消融与全形状泛化复盘](../../cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md) · [8×Ascend 910B3 长序列稠密扩散屋顶线与无收益/回滚尝试复盘](../../cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md) · [8×Ascend 910B3 482B MoE DiT 全栈优化、融合 Sink 与 5 个 Ascend C 算子复盘](../../cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md) · [8×Ascend 910B1 1P1D 分离解码基线多步消融复盘](../../cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md) · [35B-A3B 混合 GDN/MoE 三线融合生产服务复盘](../../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
- 算子/GEMM/测量案例：[Ascend 三平台 W8A8 GEMM 边界](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md) · [Ascend 融合算子数值合同与消费者消融](../../cases/2026-12-11-ascend-operator-fusion-numerics-and-consumer-ablation.md) · [Ascend 图捕获与异步生命周期验收](../../cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md) · [Ascend 性能测量与工具边界反例](../../cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md)
- 关联技术页：[Ascend 910B 稠密 INT8-PV Attention、全形状泛化与 Ascend C 算子开发](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend NPU SP 量化 All-to-All 流水、异步队列限流与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优](../inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [Ascend 三平台 W8A8 GEMM 布局与分派](../inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 融合算子数值合同与生命周期](../inference/npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md) · [扩散容量与测量](../inference/diffusion-capacity-and-measurement.md) · [扩散 packed 通信与分片输出](../inference/diffusion-packed-communication-and-sharded-output.md)（910B 迁移为 `hypothesis`） · [视频重编码编码器与 x264 档位选择](../data-pipeline/video-encode-codec-and-x264-pareto.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 910b`
- 查无收益反例：`python scripts/query_kb.py --chip 910b --outcome no-gain`
