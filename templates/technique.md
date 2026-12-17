---
title: "<优化技术名称，例如：Chunked Prefill 与 Continuous Batching>"
domain: inference # inference | data-pipeline | system
granularity: L2 # L1 | L2 | L3
accelerator: [gpu, npu] # gpu | npu | cpu | any
chip: any # 标准化标签，如 [h100, 5090] | [910b, 910c] | [arm64, kunpeng] | any
interconnect: any # single-card | pcie | nvlink | hccs | roce | ib | numa | any
bottleneck: [memory-bw] # compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound | numa-remote | os-sched
model_arch: [dense, moe] # dense | moe | vlm | diffusion | audio | data-only | any
hardware: "通用 GPU/NPU（具体差异见下方矩阵）"
stack: "vLLM >= 0.x / SGLang >= 0.x / vLLM-Ascend >= 0.x"
os_env: "" # 偏 OS/CPU/内存优化时填写，如 "Linux 5.15+ / cgroup v2"
status: hypothesis # verified | seed | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: [] # status=verified 时必须非空，或在正文链接到 cases/ 或 raw/
---

# <优化技术名称>

## 一句话结论
> 解决什么瓶颈、核心原理是什么、典型收益范围（必须附硬件/模型/负载前提）。

## 适用前提（When to use）
- **主导瓶颈**：必须是哪类瓶颈主导时才有效。
- **模型与负载特征**：模型架构/规模、序列长度、Batch Size、并发、数据大小等前提。
- **生效前置条件**：依赖哪些硬件特性、驱动/CANN/CUDA 或 OS 内核版本。

## 多硬件与平台适配矩阵（Hardware Matrix）
> 不同芯片（如 `910b/910c/950` vs `5090/h100`）或 Host 架构（`x86` vs `arm64`）表现差异大时，在此收拢；单平台专属技术可简写。

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA GPU (`5090 / h100`) | | `hypothesis` | | |
| Ascend NPU (`910b / 910c / 950`) | | `hypothesis` | | |
| Host CPU / OS (`x86 / arm64`) | | `hypothesis` | | |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **场景 1（芯片/模型/负载）**：为什么在此场景下没有收益（如瓶颈不在该层、占比太小被稀释、或框架新版本已默认覆盖）。关联实证：`[案例名](../../cases/xxx.md)`。

### 负优化与副作用（Regression / Pitfalls）
- **负优化场景**：什么负载/硬件/互联下开了反而更慢、尾延迟恶化或资源暴涨。
- **常见踩坑**：显存膨胀、精度掉点、多进程 CPU 争抢、`/dev/shm` OOM、动态 shape 重编译等。

## 关键配置与落地要点
- 核心参数/代码改动点与典型起步值（注明框架与工具链版本）。
- 参数之间的联动约束（例如改了 A 往往需要同步调整 B）。

## 验证方式与观测指标（How to verify）
- **必看指标**：优化前后对比哪 2–3 个指标（如 TTFT P99、TPOT、SM/AI Core Active、H2D wait、CPU util）。
- **Profiler 证据**：在 `nsys` / `msprof` / `PyTorch Profiler` / `perf` 中应看到什么具体变化才算真正生效。

## 实证案例与关联条目
- 关联硬件卡：`[硬件卡](../hardware/xxx.md)`
- 关联原理：`[原理名](../concepts/xxx.md)`
- 正向实证：`[成功案例](../../cases/xxx.md)`
- 无收益/反例实证：`[无收益或回滚案例](../../cases/yyy.md)`
- 来源溯源：`raw/YYYY-MM-DD-xxx.md` 或外部链接
