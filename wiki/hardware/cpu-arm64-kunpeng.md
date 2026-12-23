---
title: "鲲鹏 920 多 NUMA 宿主机约束档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: [arm64, kunpeng]
interconnect: numa
status: seed
updated: 2026-12-23
tags: [hardware-profile, kunpeng, numa, cpu-affinity, sidecar]
sources:
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
  - raw/2026-12-23-inference-910b1-wave710-evidence.md
---

# 鲲鹏 920 多 NUMA 宿主机约束档案

仅记录一次 Linux ARM64 容器部署中实际可见的拓扑。其他机器须重新采集 CPU、NUMA、设备归属和配额。

## 1. 计算与原生精度特性

该机宿主可见 192 vCPU、8 个 NUMA 节点。vCPU 数不等于容器可用物理核数。未测 CPU 向量吞吐、特定精度峰值及持续频率。

## 2. 显存 / 内存容量与带宽特征

宿主内存 1.5 TiB，配套 8 张 64 GiB 910B1。共享内存、锁页缓冲与设备显存分别记账。主机本地和跨节点带宽、页大小与容器配额待测。

## 3. 互联拓扑与多卡扩展墙

设备间为全互联 HCCS。CPU 核集合与设备的关系另查 `lscpu -e`、`numactl --hardware` 及 `npu-smi info -t topo`，不能从卡号或 HCCS 拓扑推算 CPU 亲和性。

## 4. 执行模型、图捕获与 Host 耦合特征

图像解码进程、推理 Worker 与 EngineCore 共用宿主资源。记录运行时完成绑核后的实际 CPU 集合，保留协调线程的独立预算。原部署发现图像进程与解码 Worker 有交集，未单独测得隔离核集合的净收益。

## 5. Profiling 工具链与核心指标

对齐多卡时间线中每步首个和其余归约的到达时间，结合 `taskset -apc <pid>`、线程迁移、`cpu.stat` 与实际 cpuset 排查。仅首个归约长时，先分离晚到等待与链路传输。

## 6. 关联实证案例

[910B1 多模态 1P1D](../../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md) · [ARM64 绑核](../system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) · [Host 排查](../../playbooks/host-os-triage.md)
