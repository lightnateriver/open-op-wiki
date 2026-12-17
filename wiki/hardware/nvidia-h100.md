---
title: "NVIDIA H100 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: h100
interconnect: [nvlink, pcie, ib]
status: seed
updated: 2026-12-08
tags: [hardware-profile, nvidia, gpu, h100, hopper]
sources: []
---

# NVIDIA H100 硬件约束档案

> **状态说明**：`seed` 种子卡。注意区分 **H100 SXM（NVLink 4.0 + 更高 HBM3 带宽）** 与 **H100 PCIe** 两种形态，两者通信墙与算力上限差距显著。

## 1. 计算与原生精度特性
- Hopper 架构拥有成熟的原生态 **FP8 Tensor Core**（W8A8 FP8 / FP8 KV Cache 生态在 vLLM / SGLang / TensorRT-LLM 中最为成熟）及 TMA / Warp Specialization 算子优化（如 FlashAttention-3）。
- 无原生 FP4 Tensor Core（FP4 需反量化为 FP8/BF16 计算，仅在 Decode 极度 Memory-BW-bound 场景测收益，不能直接等同于 Blackwell 原生 FP4）。

## 2. 显存容量与带宽特征
- 单卡 80GB HBM3；70B 级模型在 FP16 下单卡装不下（需 TP>=2 或量化），FP8/INT4 下可大幅释放 KV Cache 并发空间。
- Prefill 阶段容易 Compute-bound，Decode 中小 batch 典型 Memory-BW-bound。

## 3. 互联拓扑与多卡扩展墙
- **SXM 8 卡机内全互联 NVLink**：机内 TP=2/4/8 扩展效率高；跨机走 InfiniBand / RoCE 时，应尽量避免跨机 TP（优先跨机 DP / PP / PD 分离）。
- **PCIe 版本**：通信特征接近无 NVLink 拓扑，高 TP 需谨慎验证。

## 4. 执行模型、图捕获与 Host 耦合特征
- CUDA Graph、Chunked Prefill、Prefix Caching、Speculative Decoding 等主流特性在 H100 上支持最完整，但也需关注极高吞吐下 **API Server / Tokenizer / Python 调度器的 CPU 瓶颈**。

## 5. Profiling 工具链与核心指标
- 主力工具：`nsys`、`ncu`、`nvidia-smi topo -m`。
- 必看指标：Tensor Core Active、DRAM Throughput、NCCL 占比、GPU Timeline 空隙（Launch-bound）。

## 6. 关联实证案例
- 精确筛选命令：`python scripts/query_kb.py --chip h100`
- 查无收益反例：`python scripts/query_kb.py --chip h100 --outcome no-gain`
