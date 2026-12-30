---
title: "<排查主题，例如：推理延迟与吞吐排查决策树>"
domain: inference # inference | data-pipeline | system
granularity: L0
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
status: seed # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: [playbook, triage]
sources: []
---

# <排查主题>

> **定位原则**：先量化现象 → 二分定性瓶颈（切忌没看 Profiler 就盲目调参）→ 按 L1 → L2 → L3 顺序选最低风险高收益方案。

## 0. 开查前必收基线信息
- 硬件与拓扑（卡型、卡数、NVLink/PCIe、CPU 核数、磁盘/网络带宽）
- 框架版本与核心启动参数
- 工作负载特征（输入/输出长度分布、并发、Batch 大小或样本大小）
- 基线指标（P50/P99、吞吐、显存/内存水位）

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查命令 / 指标 | 若成立，瓶颈大概率是 | 跳转粒度与文档 |
| :--- | :--- | :--- | :--- |
| _症状 A_ | _检查项_ | _瓶颈类型_ | _对应 L1/L2/L3 文档_ |

## 2. 二分排查步骤
### Step 1：确认是否处于空转/等待
### Step 2：区分计算受限 vs 带宽/IO 受限
### Step 3：按粒度逐层验证改动（每次只改一个变量）

## 3. 常见误判清单
- 列出最容易看错指标、白忙活的陷阱。
