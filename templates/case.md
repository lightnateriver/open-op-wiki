---
title: "<案例标题，例如：910C 上某 14B 模型 2 天多步调优复盘 / 5090 上开启某项无收益复盘>"
domain: inference # inference | data-pipeline | system
granularity: L4
accelerator: npu # gpu | npu | cpu | any
chip: [910c, arm64] # 标准化标签，如 910b | 910c | 950 | 5090 | h100 | x86 | arm64 | kunpeng
interconnect: hccs # single-card | pcie | nvlink | hccs | roce | ib | numa | any
bottleneck: [memory-bw]
model_arch: dense # dense | moe | vlm | diffusion | audio | data-only | any
hardware: "<脱敏后的具体规格，如 8x Ascend 910C (HCCS) + 2x Kunpeng ARM64>"
stack: "<精确框架与版本，如 vLLM-Ascend 0.x + CANN 8.x + torch_npu 2.x>"
os_env: "<可选，如 Linux 5.15 / EulerOS / cgroup v2 / 64KB page>"
workload: "<脱敏后的模型架构/规模与负载，如 14B Dense, in=2k, out=512, concurrency=64>"
outcome: success # success | partial | no-gain | failed | reverted
status: verified # verified | hypothesis | deprecated
updated: YYYY-MM-DD
tags: []
sources: []
---

# <案例标题>

## 背景与优化目标
- 脱敏后的模型/管线画像、硬件与 OS 环境指纹（建议附 `probes/env-topology.sh` 关键摘要）、初始性能痛点与目标指标。

## 瓶颈诊断证据
- 关键 Profiler（`nsys` / `msprof` / `perf` / `py-spy`）或监控摘要（说明为什么判断初始瓶颈在这里，以及调优过程中瓶颈是否发生了转移）。

## 分步消融与收益记录（单项实验只填 Baseline + Step 1）
> 若某一步同时改了多个优化项且未单独拆测，必须在「归因类型」标明 `联合改动`（不得直接升格为单项 `verified` 通用规律）。

| 步骤 | 优化项（粒度） | 归因类型（`单变量` / `Profiler实证` / `联合改动`） | 关键变更（脱敏参数/思路） | 关键指标 1（如 TTFT） | 关键指标 2（如 TPOT/吞吐） | 副作用（显存/精度/CPU） | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 0 | Baseline | 基线 | 初始配置 | | | | 基线 |
| Step 1 | _优化项 A（L2）_ | `单变量` | | | | | 保留 |
| Step 2 | _优化项 B（L3）_ | `联合改动` | | | | | 保留 |

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）
> **同等重要**：记录本次参考知识库或尝试过、但在此硬件/模型/负载下**无提升、负优化或回滚**的项，用来持续校准 `wiki/` 的适用边界与多硬件矩阵。

| 尝试的优化项 | 结果（`no-gain` / `failed` / `reverted`） | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| _例如：TP=4 拆分_ | `failed` | _5090 PCIe 吞吐 -18%_ | _无 NVLink，PCIe AllReduce 通信占比 > 40%_ | `[parallelism](../wiki/inference/xxx.md)` |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：是否新建或补充了 `wiki/hardware/<vendor>-<chip>.md`？
- **正向可复用规律**：哪些单变量/Profiler 实证结论已合并到 `wiki/` 文档与多硬件矩阵？
- **边界校准与反例**：哪些 `no-gain` / `reverted` 结论已补写进对应 `wiki/` 的「何时别用与无收益场景」？
- **L0 排查树更新**：是否有新发现的误判坑点已补进 `playbooks/`？
