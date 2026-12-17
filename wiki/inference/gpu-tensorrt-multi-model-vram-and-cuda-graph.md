---
title: "多模型共驻 TensorRT 显存治理、精度护栏与选择性 CUDA Graph"
domain: inference
granularity: L3
accelerator: gpu
chip: 5090
interconnect: [single-card, pcie]
bottleneck: [memory-cap, compute, launch-bound]
model_arch: [vlm, dense]
hardware: "8x NVIDIA RTX 5090 (32 GiB GDDR7, sm_120, 575 W TDP, PCIe)"
stack: "TensorRT 11.5.0.63 + PyTorch 2.10.0+cu128 + CUDA 12.8 + Triton 3.6"
os_env: "Ubuntu 22.04.5 LTS / Linux 5.15+ x86_64"
status: verified
updated: 2026-12-08
tags: [tensorrt, workspace, user-managed, cuda-graph, myelin, fp16, bf16, multi-model, vram, aux-stream, 5090]
sources:
  - cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md
---

# 多模型共驻 TensorRT 显存治理、精度护栏与选择性 CUDA Graph

## 一句话结论
> 在 32 GiB 显存卡（如 RTX 5090）上共驻多套视觉/多模态 TensorRT 11.5 纯半精度引擎时，采用 **`USER_MANAGED` 共享临时工作区 + 收紧最高水位引擎的 `max_B`/workspace 上限** 可单卡净省 **`3.71 GiB` VRAM**（`6,302.6 → 2,592.0 MiB`），配合 **短/长动态窗口分桶消回退**、**浅层 Block BF16 溢出护栏**、**双 CUDA 流（`aux_stream`）重叠**与**带显存守卫的选择性 CUDA Graph**，可在零 FP8 下将多模型流水线拉至 `91.5%` 稳态 SM 与 `94.5%` 供电上限；切忌在 32 GiB 卡上盲目开启 `opt_level=5` + 放大 `MAX_B`（会触发工作区膨胀及 Myelin `CUDA error 901` 致 CUDA Graph 失效、端到端反慢）。

## 适用前提（When to use）
- **主导瓶颈**：单卡需同时驻留多个异构视觉/分类/检测模型（5–15+ 个 `.engine`），既受 `memory-cap`（32 GiB 显存墙、频繁 Allocator retries）制约，又存在算子 launch 开销与单流排空波谷（`launch-bound` / `compute`）。
- **模型与负载特征**：业务禁用低比特量化（要求纯 FP16/BF16），输入含多种分辨率/帧数分桶（如视频短视频 `T=4..16` 与长窗 `T=18..64` 混排）。
- **生效前置条件**：TensorRT `11.x`（实测 `11.5.0.63`）+ CUDA `12.8`；多模型在同一 GPU 上按流水线轮流/双流执行。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA RTX 5090 (`5090`, 32 GiB `sm_120`) | `ExecutionContextAllocationStrategy.USER_MANAGED`；收紧 `max_B` + `set_memory_pool_limit(WORKSPACE)`；短/长分桶；`aux_stream`；带 `5.5 GiB` 余量守卫的选择性 CUDA Graph | `verified` | 共享工作区 `6,302.6 → 2,592.0 MiB`（`-3.71 GiB`）；短片回退 `0/17,951`；VideoMAE `-61.8%` / Clarity `-33.1%`；稳态 SM `91.5%` | `opt_level=5` + `MAX_B=16` 膨胀 `+2.0–4.7 GiB` 且生成 Myelin 节点报 `CUDA error 901` 禁 CG（E2E 反慢 `+10.74 s`）；TRT 11.5 建上下文需清 `NVIDIA_TF32_OVERRIDE`；V-JEPA2 纯 FP16 黑帧 NaN |
| 大显存 NVIDIA GPU (`h100 / l40s`, `≥48–80 GiB`) | 同上 `USER_MANAGED` 共享池；`opt_level=5` + 更大 `MAX_B` 可在显存充裕时重评 | `hypothesis` | 显存墙远高于 32 GiB，可保留更高并发与更大批大小 | 仍须实测 TRT `opt_level=5` Myelin 节点是否兼容 CUDA Graph 捕获 |
| Ascend NPU (`910b / 910c / 950`) | CANN MindIE / ACL Graph 静态图与多模型共享 workspace | `hypothesis` | 概念可借鉴（按最大 workspace 定容共享内存 + 跳过易膨胀动态模型的图捕获） | 底层 API、图捕获机制（ACL Graph）与算子精度护栏完全不同，须独立实测 |

## 核心优化机制（单变量与 Profiler 实证）
1. **`USER_MANAGED` 共享工作区按“木桶最高板”削峰（`单变量` + `Profiler实证`）**：
   - 多引擎串行/受控并发执行时，全部引擎使用 `engine.create_execution_context(trt.ExecutionContextAllocationStrategy.USER_MANAGED)` 绑定同一块公共显存池，其容量由 `max(engine.device_memory_size_v2)` 决定。
   - **诊断与治理**：遍历所有 `.engine` 打印 `device_memory_size_v2`，精准锁定拉高水位的单个异常引擎（本例中 6 个长窗 VideoSwin-T 引擎将共享池顶到 `6,302.6 MiB`，而其余 11 个引擎最高仅需 `2,592.0 MiB`）。将这 6 个引擎的 Optimization Profile `max_B` 收紧到真实业务批大小（`max_B=8`）并显式限制 `set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ...)` 重编译，全卡净省 **`3.71 GiB` VRAM** 且精度/速度无损。
2. **动态形状短/长窗分桶消除 Eager 回退（`Profiler实证`）**：
   - 真实数据中短样本（如 `<2 s`、`T=4..16` 帧）若未覆盖在 TRT Profile 范围内会频繁回退 PyTorch eager 执行并加剧显存碎片。单独补编轻量短窗引擎（工作区仅 `384–884 MiB`）即可将回退压至 **`0 / 17,951`**。
3. **浅层残差块 BF16 溢出护栏（`单变量` 实证）**：
   - 纯 FP16 TRT 引擎在 ViT 架构（如 V-JEPA2）处理极端黑帧（全 `0`）或过曝帧（全 `255`）时会触发 `NaN / Inf`；将敏感浅层（Block 0/1）与敏感读出/分类头（如 VideoMAE Head、LIQE LayerNorm、DINOv2 残差路径）锁定为 BF16/FP32，主体 GEMM/FMHA 仍跑 FP16，实现零溢出且保留 FP16 算力收益。
4. **双 CUDA 流并发（`aux_stream`）+ GPU 常驻暂存消除 D2H 回拷（`Profiler实证`，与选择性 CUDA Graph 及异步 CUVID 喂料协同）**：
   - 为后段模型（Clarity、VideoMAE）开辟独立辅助流 `_aux_stream` 与主计算流重叠执行，同时用省出的显存划出 `1.5 GiB` GPU 常驻 RGB 暂存池替代“先 D2H 卸回 CPU 再 H2D 回拷”（D2H 流量 `8.83 → 2.46 GB`，`-72%`）；与下述选择性 CUDA Graph 及异步解码喂料协同下，Span 剖面实测 VideoMAE 阶段提速 **`2.62×`**（`38.03 → 14.52 s/GPU`）、Clarity 提速 **`1.49×`**（`29.70 → 19.87 s/GPU`）。
5. **带显存守卫的选择性 CUDA Graph 捕获（`Profiler实证`）**：
   - 为固定或小桶静态 TRT 引擎开启 CUDA Graph（单引擎上限 `6` 个图、全局上限 `16` 个图、捕获前检查 `≥ 5.5 GiB` 空闲显存守卫），并**显式排除动态多维高显存模型（如 V-JEPA2）**，兼顾去 launch 开销与显存安全。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **已贴近硬件屋顶的大 Batch 稠密引擎盲目调高 TRT `opt_level=5`**：在 RTX 5090 上对 `VideoMAE (B=64)`（`288.07 → 290.07 ms`，`-0.7%`）与 `NSFW (B=128)`（`126.67 ms` 持平）启用 `opt_level=5` 重编几乎零收益，且拉长构建耗时。关联实证：[多模型视觉质检三轮消融复盘](../../cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md)。
- **跨模型真正并发执行时误共享同一块 `USER_MANAGED` 工作区**：若两个引擎在两条并行 CUDA 流上**同时**运行，绝对不可绑定同一块无锁共享 scratch 缓冲（否则发生数据竞态/覆写），必须按流分配独立工作区或仅在同一串行流内共享。

### 负优化与副作用（Regression / Pitfalls）
- **32 GiB 卡上开启 TRT 11.5 `opt_level=5` + 放大 `MAX_B` 导致 CUDA Graph 失效与端到端回退（`单变量` 回滚）**：将 VideoSwin-T `MAX_B` 由 `8 → 16` 并开 `opt_level=5`，单算子虽快 `+5.8%–7.6%`，但工作区暴涨 `+2.0 GiB`（HW 显存冲至 `31.45 GiB`）且 TRT 生成 Myelin `__myl_GathReshTran` 节点在 CUDA Graph 捕获时报 **`CUDA error 901`**，被迫禁用整条管线 CUDA Graph，8 卡端到端反而**变慢 `+10.74 s`**（`231.80 → 242.54 s`，SM `91.5% → 86.0%`）。
- **大动态模型放宽 `MAX_B` 引发 OOM（`单变量` 失败）**：`V-JEPA2` 从 `MAX_B=12` 扩至 `16` 时固定工作区直接暴涨 **`+4.7 GiB`** 触发 OOM，且 `opt_level=5` 在中批 `B=8` 下反而变慢 `-3%`。
- **TensorRT 11.5 API 变更与 `NVIDIA_TF32_OVERRIDE` 冲突**：TRT 11.5 移除了 `create_execution_context_without_device_memory()`（必须改用 `ExecutionContextAllocationStrategy.USER_MANAGED`）；若环境变量残留 `NVIDIA_TF32_OVERRIDE`，在 `sm_120` 上初始化 Myelin 执行上下文会直接失败，需在编译和建上下文期间临时 `pop` 掉该变量。
- **跳过极端帧（全黑/过曝）测试直接上纯 FP16 TRT**：常规自然抽样余弦可能高达 `0.9999`，但遇到全黑/纯白片段时浅层残差直接溢出 `NaN`。

## 关键配置与落地要点
- 上线多模型 TRT 前必跑一行巡检脚本，打印每个 `.engine` 的 `file_size` 与 `engine.device_memory_size_v2`，按降序治理排名前 1–2 的显存大户。
- 编译时务必对每个纯 FP16 引擎跑 `all-zeros (black)` 与 `all-255 (bright)` 合成输入单元测试，有溢出立刻局部锁 BF16。
- 启用 CUDA Graph 前必须验证目标引擎在 `opt_level` 下无不兼容 Myelin 节点，且绑定显存余量守卫与单/全局捕获图数上限。

## 验证方式与观测指标（How to verify）
- **必看指标**：各引擎 `device_memory_size_v2` 分布、8 卡 HW 峰值显存与 PyTorch `num_alloc_retries`（目标 `0`）、CUDA Graph 捕获成功数/失败日志、稳态 SM 与功耗占比、自然样本 + 极端全黑/过曝样本精度对比（必要时以严格 IEEE FP32 `allow_tf32=False` 仲裁边界翻转）。
- **Profiler 证据**：Span 剖面中确认主计算流与 `aux_stream` 存在并发重叠、D2H 拷贝字节数显著下降、以及无 `CUDA error 901` 降级日志。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA RTX 5090 硬件约束档案](../hardware/nvidia-5090.md)
- 关联精度与图捕获页：[Blackwell SM120 精度路径选择与无损优化](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md) · [异构多形状视觉 ViT 的多批次 CUDA Graph 与 SDPA JIT 治理](gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md)（TensorRT 静态/分桶引擎 vs PyTorch 动态多分辨率 ViT 场景分界）
- L0 排查树：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
- 正向与回滚实证：[8×RTX 5090 六模型纯 FP16/BF16 TensorRT 视频视觉质检管线三轮多步消融复盘](../../cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md)
