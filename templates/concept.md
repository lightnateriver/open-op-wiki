---
title: "<原理名称，例如：Roofline 模型与算术强度>"
domain: concepts # concepts | inference | data-pipeline | system
granularity: concept
bottleneck: [compute, memory-bw] # compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound
status: hypothesis # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <原理名称>

## 一句话直觉
> 用 1–2 句话说清底层物理/系统限制是什么，为什么这个规律不随具体框架版本失效。

## 核心机制与定量关系
- 关键公式或数量级估算（例如带宽、算力、字节数、延迟量级）。
- 常见瓶颈转折点（如 Prefill vs Decode 的 batch size 拐点）。

## 对工程优化的指导意义
- 看到什么现象时，应该联想到这个原理？
- 哪些常见优化手段本质上是在改这个公式里的哪一项？

## 常见误区
- 容易搞反的直觉或错误优化方向。

## 关联条目
- 上游/下游相关原理或技术：`[文档名](../path/to/doc.md)`
