---
title: "Intel Xeon Platinum 8378C 容器 Worker 约束档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: [x86, xeon-8378c]
interconnect: any
hardware: "Intel Xeon Platinum 8378C，实测云 Worker 暴露 60 vCPU 和 110 GiB"
stack: "Ray Core + Python 3.11 + PyAV/libav + OpenCV + FFmpeg/libx264，部分小版本待测"
os_env: "Linux x86-64 容器，cgroup CPU 与内存约束，内核、页大小和物理 NUMA 待测"
status: seed
updated: 2026-12-08
tags: [hardware-profile, x86, xeon, cgroup, video-qc]
sources:
  - cases/2026-12-08-cpu-video-qc-pipeline-ablation.md
---

# Intel Xeon Platinum 8378C 容器 Worker 约束档案

## 1. 计算与原生精度特性

- 受控视频质检与编码试验的 CPU 型号由 Worker 报告。相关 Worker 观测到 30 个物理核标识、60 个可用逻辑 CPU，槽位按逻辑 CPU 绑核。同配置的其他 Worker 曾只暴露泛化的 CPU 型号。
- 观测负载为 VP9/AV1 软件解码、规则质检和 H.264 软件编码。SIMD 吞吐、精度路径、SMT 开关和频率的影响待测。

## 2. 内存容量与带宽特征

- 实验容器内存硬限 110 GiB，调度采用 88 GiB 工作集预算。工作集、任务估算、cgroup 硬限与暂存空间分别计量。
- 同机编码对照的工作集峰值约 30.0–30.7 GiB。临时卷容量取决于容器配置。相关作业观测到约 60 GiB 临时盘可用，恢复作业使用过 56 GiB 限额的 tmpfs。物理 DIMM、通道与可用带宽未测。

## 3. 互联拓扑与多节点扩展

- 实测为单 Worker，宿主机插槽、NUMA 距离、跨节点互联和网络带宽未测。跨宿主机同比需检查 CPU 型号、亲和集和对象存储路径。

## 4. 执行模型与 Host 耦合

- Ray 启动驱动和 Worker，逻辑 CPU 掩码约束本地任务进程。Ray 资源分配、任务槽位绑定和 cgroup 实际 CPU 使用是不同的计量值。复测时固定各阶段解码库线程数。
- 相同架构和资源额度无法保证分配到同型号宿主。型号不可见时记录实际行为，完整 A/B 优先同一 Worker。其他 x86 代际、ARM64 或多插槽环境需独立验证。

## 5. Profiling 工具链与核心指标

- 读取 CPU 亲和掩码和可见拓扑，核实 Ray 节点实际资源，采集 cgroup CPU 用量、内存工作集、暂存余量、每槽任务间隔和准入阻塞分类。
- 对跨机复核先测相同解码任务的耗时。批次级任务墙钟、进程 CPU 时间与总槽秒共同区分单项变化和排空变化。

## 6. 关联实证案例

- [单节点 x86 离线视频质检与切片复盘](../../cases/2026-12-08-cpu-video-qc-pipeline-ablation.md)
- [CPU 视频管线槽位调度](../data-pipeline/cpu-video-qc-slot-scheduling.md)
