---
title: "Ascend 性能测量、工具边界与重叠诊断反例"
domain: system
granularity: L2
accelerator: npu
chip: [910b, 910c]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio]
hardware: "Ascend 910B系列与910C，已测范围见矩阵"
stack: "Ascend C / PyTorch 2.10 / torch_npu / CANN9.1或9.2.1；各案例独立匹配"
os_env: "Linux aarch64"
status: verified
updated: 2026-12-11
sources:
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
---

# Ascend 性能测量、工具边界与重叠诊断反例

> 适用范围：本页 `verified` 仅限关联案例中 910B3 / 910C 的观测窗口与工具故障边界，跨硬件指标名与频率行为不可直接迁移。

## 一句话结论

先冻结计时端点、实际采集器字段和同窗控制，再解释Ascend瓶颈；活动比例、额定频率及消融差额各有不同含义。

## 适用前提（When to use）

需要比较自定义算子、融合子图、图或完整扩散请求，能够绑定实际调用、核类型、输入/权重和测量范围。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 历史观测 | 边界 |
|---|---|---|
| 910B3 | 特定随机INT8窗口current低于rated且读到原因mask8 | 不转授真实模型、其他数据或其他设备；不自动通过改功率/频率获取结果 |
| 910C | 一个窗口253正式点1850/1850MHz且原因0，另有同窗重叠消融 | 不将其他窗口的时钟或功耗带入当前利用率分母 |
| 950/GPU | 指标名称、工具前端和报告格式不同 | 通用分层方法可参考，具体计数含义和性能不可迁移 |

## 计时与因果检查

1. wall先取终点，再查询elapsed_time；查询另列。Event span含流空隙，API wall可能含分配和同步，kernel Duration来自对应任务，DiT/完整媒体请求另测。
2. 保存采集器与解析器身份、原字段名/单位、AIC/AIV和调用绑定。帮助中的能力清单不是已采集成功；近零活动的带宽异常不算饱和证据。
3. 有效算力按运算量/明确端点/明确峰值计算；Cube busy/pipe ratio不直接等价。工程参考分母与有条件的实际运行频率解释并列保存，不回改旧分母。
4. 正式时延和Profiler/Event诊断分批。交错平衡与顺序重放符号反向时保留两者；没有同窗clock和对照不单因归因。
5. 删除必要输出或同步的消融仅用于检验假设；重叠活动不能相加。未解释差额保持未知，不据此断言物理极限或唯一优化路线。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益

- **代理指标改善不等于端到端变快**：银行/资源冲突比例由 `22.18%` 降至 `18.64%`，但纯 task 与无 Event 同步 API 反而变慢（EXP-045）。
- **重叠区间活动时长不是可回收尾部**：AIV Vector 活动约 `4.2 ms`，去除对应必要输出的诊断版 API 仅缩短约 `0.12 ms`（说明绝大部分已被重叠隐藏，EXP-326）；去掉中间 C0 退休同步的同库配对净差仅 `0.443 / 3.645 / 2.962 µs`，否决其解释约 `0.93 ms` 差额的主因假设（EXP-328）。

### 负优化与副作用

减少核数可能更慢；更换数据分布不算内核提速。stdout末行解析、错误模块名遮蔽、嵌套payload或正式身份判定错误可导致0正式样本，必须保留工具失败。exit0、导入成功和schema加载都不足以证明内部应用或实际设备调用通过。

## 验证方式与观测指标（How to verify）

保留完整顺序与原样本、任务绑定、实际进程退出、跨流/第一消费者、同窗实际时钟及原因码。跨端手工报告明确其保管状态，不补造本端复现；单算子、模型性能、媒体质量和默认状态分别判断。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md)
- 关联排查与容量页：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) · [Host CPU、内存与 OS 排查决策树](../../playbooks/host-os-triage.md) · [扩散链路的容量边界与测量归因](../inference/diffusion-capacity-and-measurement.md) · [昇腾官方生态与 Agent 工具链导览](npu-ascend-official-ecosystem-and-agent-tooling.md)
- 实证案例：[Ascend 性能测量、工具边界与重叠诊断反例](../../cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md)
- 脱敏证据摘要：[measurement 证据摘要](../../raw/2026-12-11-ascend-measurement-evidence.md)
