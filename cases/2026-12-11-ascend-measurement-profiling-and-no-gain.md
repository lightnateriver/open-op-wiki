---
title: "Ascend性能测量、工具边界与重叠诊断反例"
domain: system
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
outcome: no-gain
status: verified
updated: 2026-12-11
tags: [operator-contract, negative-results, provenance, historical-evidence]
sources:
  - raw/2026-12-11-ascend-measurement-evidence.md
  - raw/2026-12-11-ascend-operator-evidence.json
---

# Ascend性能测量、工具边界与重叠诊断反例

## 背景、证据与资格

本案例汇总历史本地实测记录，`verified` 仅覆盖下列已测平台与形状范围，不代表全平台或任意形状通用资格；原始私有源码与完整轨迹未入库，摘要与来源登记哈希见 `raw/`。

## 计时、工具与因果诊断观测（含无收益与工具故障记录）

| 来源 | 直接观测 | 可支持的边界 |
|---|---|---|
| A-009 | 旧wall在Event elapsed_time查询之后截取；修正后查询约5–7微秒 | 查询成本单列，不能解释全部历史反转；保留带Event与无Event两协议 |
| EXP-045 | 冲突比例22.18%→18.64%，但纯task与无Event同步API变慢 | 指标改善不授净时延改善；不猜唯一慢指令 |
| EXP-277 | 完整注册依赖、stdout污染和native首调用曾依次阻止模型启动 | import/load、代表设备调用、真实消费者与整网分别验收；唯一标记+schema解析 |
| EXP-294/296/299 | 最终目录模块遮蔽、嵌套payload和正式入口身份判定错误均产生0正式样本 | 工具失败保留，不记作数值失败；最终路径实际导入 |
| EXP-300 | 910B3对应随机INT8窗口current中位1600MHz、rated1800MHz；同窗原因采样存在mask8 | 仅限该数据分布和实际窗口；不把额定值冒充持续运行频率 |
| EXP-302 | 减少核数的四组候选均慢，2304API及严格门通过 | 原因码不授少核必然更快；分母不随意改小 |
| EXP-305 | 910C该窗口253正式点1850/1850MHz、原因0 | 910B3频率行为不能直接迁移910C |
| EXP-326 | AIV Vector活动约4.2ms，去对应必要输出的诊断API只缩约0.12ms | 大多数工作已重叠，活动时间不能当可回收尾部；诊断版不能交付 |
| EXP-328 | 去中间C0退休同步的同库配对净差仅0.443/3.645/2.962微秒 | 否决其解释约0.93ms差额的主因假设；剩余差额仍未唯一归因 |

## 指标定义

kernel Duration、device Event span、含分配和同步的API wall、完整DiT及媒体端到端分别报告。有效算力以实际运算量/明确端点/明确峰值计算；Cube busy、pipe ratio与有效利用率不同。MTE、FixPipe、Cube和Vector有重叠，不能相加为延迟，也不能由未解释差额认定物理极限。保留采集器/解析器身份、原列名和单位、核类型、任务绑定、实际时钟采样及实际进程终态。

跨端手工回报单列为外部报告，未迁回原件不写成本端复现。工具帮助列出能力、工具exit0和输出文件存在分别不等同采集成功、内部应用成功和实验通过。

## 提炼与反哺

- 可复用边界见[对应技术页](../wiki/system/npu-performance-measurement-and-evidence.md)。
- 按症状选择下一检查项见[推理排障](../playbooks/inference-triage.md)。
- [历史证据摘要](../raw/2026-12-11-ascend-measurement-evidence.md)保留逐项来源编号及未验范围。
