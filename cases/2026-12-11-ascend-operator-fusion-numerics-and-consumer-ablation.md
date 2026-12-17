---
title: "Ascend融合算子的数值合同、真实消费者与无收益边界"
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
  - raw/2026-12-11-ascend-fusion-evidence.md
  - raw/2026-12-11-ascend-operator-evidence.json
---

# Ascend融合算子的数值合同、真实消费者与无收益边界

## 背景、证据与资格

本案例汇总历史本地实测记录，`verified` 仅覆盖下列已测平台与形状范围，不代表全平台或任意形状通用资格；原始私有源码与完整轨迹未入库，摘要与来源登记哈希见 `raw/`。

## 同范围的历史观测（含无收益与回滚记录）

| 来源 | 对照与结果 | 资格/限制 |
|---|---|---|
| EXP-026 | 七节点单核相对已有两核：device慢6.69%，同步wall慢9.91% | 数值严格通过但性能否决；不能改用更早原生链领取增量 |
| EXP-043 | 4卡50步，端到端配对臂中位322.252→317.222秒，原报告降时1.561% | 全轨迹与匹配成片严格一致；只属该窗口/负载 |
| EXP-050 | producer约降时44%–45%，接真实输出投影后完整子图两窗降时9.75%/9.86% | 单项子图资格，不外推完整模型 |
| EXP-055 | 输出转换同步API两窗约降时57%，完整attention链84.877627→84.947133毫秒 | 组件局部正，完整链近持平，保留负方向 |

## 数值与异步合同

先冻结实际消费者、真实权重、scale顺序、归约与舍入、stride/padding和有效行。非默认流、立即释放、真实地址复用及输入写脏属于依赖验证；相同地址并不证明内容未变化。完整模型的逐位通过和容差/媒体质量通过分别描述。

## 提炼与反哺

- 可复用边界见[对应技术页](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md)。
- 按症状选择下一检查项见[推理排障](../playbooks/inference-triage.md)。
- [历史证据摘要](../raw/2026-12-11-ascend-fusion-evidence.md)保留逐项来源编号及未验范围。
