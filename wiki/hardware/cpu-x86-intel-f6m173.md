---
title: "Intel x86_64 Family 6 Model 173（264 vCPU Host）平台约束档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: [x86, intel-f6m173]
interconnect: [single-card, pcie, numa]
hardware: "Linux 来宾可见 Intel x86_64 CPUID Family 6 Model 173（06_AD），252–264 逻辑 CPU / 6 NUMA 域，配套单机 1x/8x RTX 5090"
stack: "Linux / cgroup v1 / lscpu / FFmpeg 7.0.2 (libx264/libx265) / Ray Data / PyTorch / vLLM"
os_env: "Linux x86_64，受测托管 worker 根 cgroup v1 配额 240 CPU、1 TiB；裸机根控制器对应硬上限未读到；具体物理 SKU 与内核页参数需按机核对"
status: seed
updated: 2026-12-28
tags: [hardware-profile, cpu, x86, intel-f6m173, cpu-quota, numa, video-encode, vllm]
sources:
  - cases/2026-12-08-rtx5090-av-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
---

# Intel x86_64 Family 6 Model 173（264 vCPU Host）平台约束档案

## 1. 识别范围与计算约束
- 实测归档的 CPUID 为 GenuineIntel、family 6、model 173（十六进制 `06_AD`）、stepping 1（系统显示通用处理器名称）。物理 SKU、实际睿频、ISA 快路径吞吐待现场核实。
- 软件视频编码已实测单线程 `libx264`（`veryfast`/`superfast`）与 4 线程 `libx265` 8-bit 4:2:0 路径，具体 CPU ISA 派发效率待单独采样。

## 2. CPU、内存容量与容器配额

| 观测项 | 裸机 | 托管 worker |
| :--- | ---: | ---: |
| 可见逻辑 CPU / 进程 affinity | `264 / 264` | `264 / 264` |
| 来宾拓扑 | `2 socket × 66 core × 2 线程，6 NUMA 域` | `2 socket × 66 core × 2 线程，6 NUMA 域` |
| 内核报告内存总量 | 约 `1.44 TiB` | 约 `1.44 TiB` |
| 根 cgroup v1 CPU 配额 | 记录为无限制的控制器值 | **`240 CPU` 等额** |
| 根 cgroup v1 内存上限 | 记录为无限制的控制器值 | **`1 TiB`** |

- 上述上限来自测试进程可见控制器；实测必须同时检查进程祖先 cgroup、CPU 限流增量（`nr_throttled`）、NUMA 分配与同节点读写争用。
- 离线编码/解码时，冻结参考 YUV 读盘与 MP4 写出占显著墙钟时间；内存带宽、跨 NUMA 代价与本地盘 IOPS 待单独标定。

## 3. 互联拓扑与 GPU 扩展
- 单机八卡实验采用 PCIe 数据并行（DP）。GPU 到 6 个 NUMA 域的精确映射、PCIe 代际/宽度及跨机链路性能需现场用 `nvidia-smi topo -m` + `numactl --hardware` 确认；可见逻辑 CPU 数相同不代表运行配额和实际喂料吞吐相同（部分容器环境配额为 `240` 核 / `1 TiB`，另有机型配额 `260` 核 / `1.4 TiB`）。
- **KVM 虚拟 PCI 桥隐藏 NUMA 实测边界**：在部分 KVM 虚拟化 8×5090 容器节点上，`nvidia-smi topo -m` 与 sysfs 实测 8 张 GPU 全部暴露于同一虚拟 PCI 桥（如 `0000:05:01..08.0`、`PIX`、`numa_node=-1`、`CPU Affinity=0-263`），导致基于 sysfs 的自动绑核逻辑静默返回空映射；**未先经双向 H2D 带宽探针证实物理 GPU↔Socket 对应关系前，严禁按 GPU 序号静态盲绑 Socket 0/1**，否则反而可能引入 100% 跨 Socket 访存劣化。

## 4. 执行模型与 Host 耦合
- **解码线程乘数控制**：FFmpeg / OpenCV 解码器在每条轨迹内部可能默认启多线程，高并发短轨迹场景必须把单路解码线程锁至 `1`（实测 `16→1` 提速 `~4×`），同时监控进程并发 × 线程数。
- **执行路径开销隔离**：PRoot 系统调用跟踪、模型权重跨 CPU/GPU 搬运、cgroup 配额是三类独立开销；高并发子进程解码下 PRoot 可将墙钟放大 `3.2×`，须单独对照原生 CPU 路径。
- **同机软硬编计时纪律**：对比 CPU 软编与 GPU 硬编时应冻结输入、平衡运行顺序并把评分负载移出计时窗口。
- **8×RTX 5090 单卡纯 DP 多进程 vLLM 并行隔离（实测确认）**：在物理 NUMA/核拓扑可辨宿主机上运行 8 路独立 vLLM 实例时，应为每张 GPU 划定零重叠物理核切分（如每卡 `11` 物理核 + `OMP_NUM_THREADS=1` + `VLLM_ENABLE_V1_MULTIPROCESSING=0`）并挂载**每卡独立本地 NVMe JIT 编译缓存**（隔离 Triton / Inductor / FlashInfer 缓存目录），以消除并发文件锁争抢与跨核抖动（30B-A3B MoE 8 卡 5,888 条满载长稳实测整机 `57,016 tok/s`、`0` 截断）；若目标节点属第 3 节所述 KVM `numa_node=-1` 虚拟桥环境，则仅做零重叠隔离与本地盘缓存，不按卡号盲猜 Socket 亲和。

## 5. Profiling 与核心指标
- 取 CPUID、`lscpu`、affinity、进程 cgroup CPU/内存配额与限流计数；用 `nvidia-smi topo -m` 与 NUMA 统计核对亲和性。
- 拆分实际 CPU 秒数（GNU `time` 用户态+内核态）、最长分区墙钟、对象存储暂存、模型服务耗时与重试等待。

## 6. 关联实证案例与技术页
- 实证案例：[RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) · [1,000–3,000 卡 DataLake 控制面与防掉零治理](../../cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md) · [8×8 RTX 5090 全非 4K 离线视频质检重编码与 2B VLM 零损消融](../../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md) · [八卡音视频后处理消融](../../cases/2026-12-08-rtx5090-av-pipeline-ablation.md) · [视频编解码与 x264 消融](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md) · [视频转码与 2B VLM 消融](../../cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) · [六模型 TRT 质检消融](../../cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md)
- 关联技术页：[Blackwell 消费卡 vLLM MoE 量化与无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [Linux 本地运行时与原生 CPU 准备](../system/os-local-runtime-and-native-preprocessing.md) · [视频重编码与码控选型](../data-pipeline/video-encode-codec-and-x264-pareto.md) · [千卡级 DataLake 控制面与防掉零架构](../data-pipeline/distributed-datalake-controlplane-and-io-governance.md) · [Host CPU/内存/NUMA/OS 排查树](../../playbooks/host-os-triage.md)
- 检索命令：`python scripts/query_kb.py --chip x86` / `python scripts/query_kb.py --chip intel-f6m173`
