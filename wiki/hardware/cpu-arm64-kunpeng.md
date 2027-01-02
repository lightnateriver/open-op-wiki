---
title: "鲲鹏 920 多 NUMA 宿主机约束档案"
domain: hardware
granularity: hardware
accelerator: cpu
chip: [arm64, kunpeng]
interconnect: numa
status: seed
updated: 2027-01-02
tags: [hardware-profile, kunpeng, numa, cpu-affinity, sidecar, mmap]
sources:
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
  - raw/2026-12-23-inference-910b1-wave710-evidence.md
  - cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md
---

# 鲲鹏 920 多 NUMA 宿主机约束档案

仅记录一次 Linux ARM64 容器部署中实际可见的拓扑。其他机器须重新采集 CPU、NUMA、设备归属和配额。

## 1. 计算与原生精度特性

该机宿主可见 192 vCPU、8 个 NUMA 节点。vCPU 数不等于容器可用物理核数。未测 CPU 向量吞吐、特定精度峰值及持续频率。

## 2. 显存 / 内存容量与带宽特征

宿主内存 1.5 TiB，配套 8 张 64 GiB 910B1 / 910B3。共享内存、锁页缓冲与设备显存分别记账。主机本地和跨节点带宽、页大小与容器配额待测。实测 8 进程在加载后乱序回读 41 个大型 `mmap` 权重分片做在线量化会引发严重宿主 Page Cache / IO 抖动（耗时暴涨至 **`342 s`**），改为加载循环内锁步逐分片流式量化并即时释放原权重后降至 **`< 5 s`**（`-98.5%+`）；对流式常驻混合推理中首次触达主机权重页的冷缺页停顿，可按阈值（如 `prefault_small_mb=64`）做主机页预触达平滑。

## 3. 互联拓扑与多卡扩展墙

设备间为全互联 HCCS。CPU 核集合与设备的关系另查 `lscpu -e`、`numactl --hardware` 及 `npu-smi info -t topo`，不能从卡号或 HCCS 拓扑推算 CPU 亲和性。

## 4. 执行模型、图捕获与 Host 耦合特征

图像解码进程、推理 Worker 与 EngineCore 共用宿主资源。记录运行时完成绑核后的实际 CPU 集合，保留协调线程的独立预算。原部署发现图像进程与解码 Worker 有交集，未单独测得隔离核集合的净收益。在多租户共享鲲鹏宿主机上，即便已完成 8-NUMA 绑核，单次冷启推理仍可能在个别步骤遭遇宿主 CPU 突刺抖动（实测单步额外 `+10–25 s`），评测须并列记录**稳态步中位数**与冷态端到端耗时，避免误将宿主机噪声归因为算子回退。

## 5. Profiling 工具链与核心指标

对齐多卡时间线中每步首个和其余归约的到达时间，结合 `taskset -apc <pid>`、线程迁移、`cpu.stat` 与实际 cpuset 排查。仅首个归约长时，先分离晚到等待与链路传输。

## 6. 关联实证案例

[910B1 多模态 1P1D](../../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md) · [8×910B3 482B MoE DiT 全栈优化](../../cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md) · [ARM64 绑核](../system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) · [Host 排查](../../playbooks/host-os-triage.md)
