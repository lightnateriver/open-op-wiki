---
title: "<硬件名称，例如：Ascend 910B 硬件约束档案>"
domain: hardware
granularity: hardware
accelerator: npu # gpu | npu | cpu
chip: 910b # 标准化小写标签：910b | 910c | 950 | 5090 | h100 | kunpeng | epyc ...
interconnect: [hccs, roce] # single-card | pcie | nvlink | hccs | roce | ib | numa
status: seed # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: [hardware-profile]
sources: []
---

# <硬件名称> 约束档案

> 本卡只记录**直接决定性能优化选型与防踩坑的硬约束**，不抄营销百科；随着实测持续补充精确 SKU 参数与实证红线。

## 1. 计算与原生精度特性
- 原生高吞吐精度（FP4 / FP8 / INT8 W8A8 / BF16 / FP16）：
- 弱项或回退路径（哪些精度/算子会退化为慢路径或软件模拟）：

## 2. 显存 / 内存容量与带宽特征
- 典型单卡显存容量与带宽定位（容易先撞显存容量墙还是带宽墙）：
- KV Cache / Batch Size 典型拐点规律：

## 3. 互联拓扑与多卡扩展墙
- 机内互联（NVLink / HCCS / PCIe）与跨机互联（IB / RoCE）：
- TP / PP / EP / DP 并行切分建议与反例边界：

## 4. 执行模型、图捕获与 Host 耦合特征
- 图捕获与下沉机制（CUDA Graph vs ACL Graph / GE）：
- 典型调度或 Host 侧耦合坑（如 AICPU 同步、NUMA/PCIe Root 亲和、ARM64 64KB 页大小）：

## 5. Profiling 工具链与核心指标
- 主力工具（`nsys`/`ncu` 或 `msprof`/`torch_npu.profiler`）：
- 首选观测指标与常见误判：

## 6. 关联实证案例
- 可用筛选命令：`python scripts/query_kb.py --chip <chip>`
