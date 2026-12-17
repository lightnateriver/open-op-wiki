---
title: "Ascend图捕获、目标布局与异步生命周期的分层验收"
domain: inference
granularity: L4
accelerator: npu
chip: [910b, 910c]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio]
hardware: "Ascend 910B系列与910C，具体测量平台分别列出，不跨平台授予资格"
stack: "Ascend C / PyTorch 2.10 / torch_npu；GEMM三平台CANN9.1或9.2.1，历史子实验版本不统一"
os_env: "Linux aarch64；未记录的宿主/内核字段保持未知"
workload: "多模态扩散中的量化投影、融合、图与生命周期；具体形状和计时端点见证据摘要"
outcome: partial
status: verified
updated: 2026-12-11
tags: [operator-contract, negative-results, provenance, historical-evidence]
sources:
  - raw/2026-12-11-ascend-graph-evidence.md
  - raw/2026-12-11-ascend-operator-evidence.json
---

# Ascend图捕获、目标布局与异步生命周期的分层验收

## 背景、证据与资格

本案例汇总历史本地实测记录，`verified` 仅覆盖下列已测平台与形状范围，不代表全平台或任意形状通用资格；原始私有源码与完整轨迹未入库，摘要与来源登记哈希见 `raw/`。

## 图和通信布局的历史分层证据（含失败与回归记录）

| 来源 | 观测 | 不授予的资格 |
|---|---|---|
| EXP-126/127 | 50层capture OOM与后续缓冲复用成功为不同批次 | eager数值通过不授图容量 |
| EXP-140/A-048/142 | 图内采样污染与独立清洁生产计时分别保留 | 不将新清洁窗口回写旧结果 |
| EXP-144/145/146/147 | 改M/行位置后尾部采样通过，仍可能在原生投影最终字节失败 | 采样不足以证明全部有效token相同 |
| EXP-149/152/154 | 通算组件、capture OOM与模型退化分别记录 | 组件资格不抵消模型负例 |
| EXP-155/157/158 | 跨核流水先失败、首输入修复，再到20输入完整验证 | 首输入通过不自动授完整轨迹 |
| EXP-175 | 新同窗16卡完整DiT wall 274.985232→262.639689ms，相对原控制降时4.489530% | 不是纯拷贝降幅，也不是8→16卡并行效率 |
| EXP-176 | 两代表输入all/none组合模型配对降时中位约4.55%/4.36% | 不分摊到某个kernel，不认证完整业务矩阵或全部媒体质量 |

## 地址与生命周期检查

生产者直接写目标布局时，为所有有效元素、尾padding、rank/peer顺序和stride提供覆盖证明。流水每个epoch分别标记Ready、消费者完成、Free、最终join和close；事件必须按实际发射顺序与读者数量配对。静态地址证明与容量可执行、eager数值与图复用安全、图成功与整网性能分别验收。

## 提炼与反哺

- 数值、地址与异步复用方法见[算子合同](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md)。
- 按症状选择下一检查项见[推理排障](../playbooks/inference-triage.md)。
- [历史证据摘要](../raw/2026-12-11-ascend-graph-evidence.md)保留逐项来源编号及未验范围。
