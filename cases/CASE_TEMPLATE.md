---
title: "<案例标题：硬件 + 架构类型 + 调优/排雷主题>"
domain: inference
granularity: L4
accelerator: npu
chip: [910c]
interconnect: [hccs]
bottleneck: [compute, memory-bw]
model_arch: moe
hardware: "<脱敏硬件规格，如 16x Ascend 910C + Host CPU>"
stack: "<框架与驱动版本，如 vLLM / vLLM-Ascend / CANN 版本>"
os_env: "<Linux 架构与容器环境>"
workload: "<脱敏负载特征：输入/输出长度分布、并发度、前缀复用特征>"
outcome: success
status: verified
updated: YYYY-MM-DD
tags: []
sources: []
---

# <案例标题>

## 1. 背景、环境指纹与初始瓶颈
- 硬件与软件镜像不可变摘要（`Image ID` / `Git SHA`）；
- 初始基线 SLA / TTFT / TPOT / 聚合吞吐与 Profiler 诊断证据。

## 2. 分步单变量消融记录（严格同机同窗、丢弃首轮、稳态 <= 2%）

| 轮次 | 优化项（L1/L2/L3） | 归因类型（`单变量` / `Profiler实证` / `联合改动`） | 关键变更（脱敏） | 关键指标变化（写清分母） | 精度/稳定性门禁 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| R0 | Baseline | 基线 | 初始配置 | | `errors=0` | 基线 |
| R1 | | `单变量` | | | | 保留/淘汰 |

## 3. 无收益 / 负优化 / 踩坑记录（No-Gain & Reverted）

| 尝试项 | 结果（`no-gain` / `failed` / `reverted`） | 量化退化 | 物理根因 | 反哺目标文档 |
| :--- | :--- | :--- | :--- | :--- |
| | | | | `wiki/system/negative-registry.md` |

## 4. 新规律反哺 `wiki/` 清单
- [ ] 是否补充了硬件档案卡（`wiki/hardware/*.md`）的新拐点？
- [ ] 是否更新了症状决策树（`wiki/system/symptom-decision-tree.md`）或负面清单（`wiki/system/negative-registry.md`）？
- [ ] 全文是否已自检零 IP / 零主机名 / 零凭据 / 零本机绝对路径？
