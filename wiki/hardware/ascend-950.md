---
title: "Ascend 950 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 950
interconnect: [hccs, roce]
status: seed
updated: 2026-12-08
tags: [hardware-profile, ascend, npu, 950]
sources: []
---

# Ascend 950 硬件约束档案

> **状态说明**：`seed` 种子卡，请以你实际拿到的硬件 SKU、互联形态与配套 CANN/推理框架实测数据为准，逐步替换并升级为 `verified`。

## 1. 计算与原生精度特性
- 新一代昇腾架构需重点核对原生低比特精度支持（如 FP8 / FP4 / MX 格式等具体支持范围）、算子库成熟度与编译器自动融合覆盖率。
- **迁移铁律**：早期 910B 上的大量手工算子拆解或规避方案在 950 上可能失效或变成负优化，迁移前一律按 `hypothesis` 重测。

## 2. 显存容量与带宽特征
- 记录实际 SKU 的显存容量、带宽与片上缓存特征，重新测算目标模型（Dense / MoE / VLM）的 Roofline 拐点。

## 3. 互联拓扑与多卡扩展墙
- 先用 `npu-smi info -t topo` 与 HCCL 集合通信微基准测出实测点对点/全互联带宽，再决定 TP / EP / PD 分离边界。

## 4. 执行模型、图捕获与 Host 耦合特征
- 核对新一代图模式、动态 shape 支持、Host 下发延迟与配套 CPU（ARM64/x86）的 NUMA / OS 配置。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi`。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip 950`
- 查无收益反例：`python scripts/query_kb.py --chip 950 --outcome no-gain`
