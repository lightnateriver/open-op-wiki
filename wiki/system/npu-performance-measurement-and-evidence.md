---
title: "Ascend 性能测量、工具边界与重叠诊断反例"
domain: system
granularity: L2
accelerator: npu
chip: [910b, 910c, 950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio, dense, moe]
hardware: "Ascend 910B系列、910C 与 950（950PR/950DT），已测与外部参考范围见矩阵"
stack: "Ascend C / PyTorch 2.10–2.13 / torch_npu / CANN 9.1–9.3 / msprof / npusim；各案例独立匹配"
os_env: "Linux aarch64"
status: verified
updated: 2026-12-30
tags: [ascend, mfu, training, profiling, replay]
sources:
  - cases/2026-12-30-ascend910c-moe-training-mfu.md
  - cases/2026-12-30-ascend950-moe-training-mfu.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
---

# Ascend 性能测量、工具边界与重叠诊断反例

> 适用范围：本页 `verified` 限于 910B3 / 910C 的观测窗口与工具故障边界，以及 910C 实训、950 DT 回放的计分和单项对照。Ascend 950 频率与工具调研来自 2026 官方工具链文档与公开真机调研（`hypothesis` / 待本机单变量复测），跨硬件指标名与频率行为不可直接迁移。

## 一句话结论

先冻结计时端点、实际采集器字段和同窗控制，再解释Ascend瓶颈；活动比例、额定频率及消融差额各有不同含义。

## 适用前提（When to use）

需要比较自定义算子、融合子图、图、完整扩散请求或训练更新，能够绑定实际调用、核类型、输入/权重和测量范围。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 历史观测 | 边界 |
|---|---|---|
| 910B3 | 特定随机INT8窗口current低于rated且读到原因mask8 | 不转授真实模型、其他数据或其他设备；不自动通过改功率/频率获取结果 |
| 910C | 一个窗口253正式点1850/1850MHz且原因0，另有同窗重叠消融。[训练复验](../../cases/2026-12-30-ascend910c-moe-training-mfu.md)使用 8 板、16 die | 不将其他窗口的时钟或功耗带入当前利用率分母。另报存盘和验证时间，保留未过精度检查的结果 |
| 950 (`950PR / 950DT`) | [8 卡 950 DT 训练回放](../../cases/2026-12-30-ascend950-moe-training-mfu.md)按 432 TFLOP/s/卡计 BF16。以下为公开调研 `hypothesis`。满载动态热降频（950DT 稳态降约 `-13.7%`、950PR `-9.9%`、跨 Session 漂移 `~5%`）；双档主频 `1650/1800 MHz`；`msprof --aic-metrics=PipeUtilization`、`npusim`（取代旧 `msopprof simulator`）与 `CANNBot-DSL` `disablepipes` 流水消融 | 训练回放的 50 步窗口与并行布局的三步短测分别记录。对比前后算子必须同进程固定热身后 `A-B-A-B` 交替测速并并行采 `npu-smi info -t common` 负载 `curFreq`；纯矩阵乘 Roofline 须取表 3-1 **仅 Cube 峰值**（误用 Cube+Vector 合计高估 BF16/TF32 `+12.5%`、FP8 `+6.2%`、MXFP4 `+3.1%`）；`disablepipes` 屏蔽单流水时间差因流水重叠不可直当纯搬运耗时；camodel `[SIM_ONLY]` `l2_size`/周期参数严禁等同真机；多轴交错 Reduce 下 `mte2_ratio ≈ 1.0` 会误导（中等 64B burst 改大块预搬反慢 `28%–10×`） |
| GPU | 指标名称、工具前端和报告格式不同 | 通用分层方法可参考，具体计数含义和性能不可迁移 |

## 计时与因果检查

1. wall先取终点，再查询elapsed_time；查询另列。Event span含流空隙，API wall可能含分配和同步，kernel Duration来自对应任务，DiT/完整媒体请求另测。
2. 保存采集器与解析器身份、原字段名/单位、AIC/AIV和调用绑定。帮助中的能力清单不是已采集成功；近零活动的带宽异常不算饱和证据。
3. 有效算力按运算量/明确端点/明确峰值计算；Cube busy/pipe ratio不直接等价。工程参考分母与有条件的实际运行频率解释并列保存，不回改旧分母。
4. 正式时延和Profiler/Event诊断分批。交错平衡与顺序重放符号反向时保留两者；没有同窗clock和对照不单因归因。
5. 删除必要输出或同步的消融仅用于检验假设；重叠活动不能相加。未解释差额保持未知，不据此断言物理极限或唯一优化路线。

## 视频 MoE 训练的整步 MFU

- 用窗口内**有效训练 FLOP 总量**除以**全机同精度峰值 × 各步最慢 rank 耗时之和**。按实际激活专家和有效位置计功，重算、通信与等待只计时。同步报告每执行单元的有效 token/s 和完整步时，避免负载变大后仅凭 MFU 判断提速。
- [910C 实训计时摘要](../../raw/2026-12-30-system-ascend910c-mfu.md)按 16 × 363.7248 TFLOP/s 计分。第 411–1000 步、含预热的 401–1000 步和含存盘与验证的全程分别计算。独立复验按全部 50 步检查数值，第 411–450 步计性能。
- [950 DT 回放复算表](../../raw/2026-12-30-system-ascend950-mfu.md)按 8 × 432 TFLOP/s 计分。四组真实形状、合成输入的 50 步对照按第 11–50 步计性能，另报末 10 步。相同三模态配置两次为 53.269% 和 53.260%，用作复跑波动参照。
- 训练先核对分包、恢复步、实际后端命中和更新次数，再按同一步比较总损失、分模态损失和裁剪前梯度范数。单核通过、梯度范数接近和整条训练轨迹通过是三项独立检查。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益

- [950 DT 十头并行布局短测](../../cases/2026-12-30-ascend950-moe-training-mfu.md)中，按头并行相对八路分片少发 41.09% 的逻辑字节，但第 2–3 步均值从 79.847 增至 80.328 秒。通信事件与计算重叠，尚未分离暴露等待和重排成本。
- [910C 反向门控](../../cases/2026-12-30-ascend910c-moe-training-mfu.md)在 480 包中实际命中 0 次。原反向仍在执行，不能把独立微基准的提速计入训练。

- **代理指标改善不等于端到端变快**：银行/资源冲突比例由 `22.18%` 降至 `18.64%`，但纯 task 与无 Event 同步 API 反而变慢（EXP-045）。
- **重叠区间活动时长不是可回收尾部**：AIV Vector 活动约 `4.2 ms`，去除对应必要输出的诊断版 API 仅缩短约 `0.12 ms`（说明绝大部分已被重叠隐藏，EXP-326）；去掉中间 C0 退休同步的同库配对净差仅 `0.443 / 3.645 / 2.962 µs`，否决其解释约 `0.93 ms` 差额的主因假设（EXP-328）。
- **Ascend 950 `mte2_ratio ≈ 1.0` 误导与未控热降频漂移（公开实证 `hypothesis`）**：多轴交错 Reduce（`ARAR...`）在中等 64 B burst 场景即使 `mte2_ratio ≈ 1.0`，改大块预搬反慢 `28%–10×`（仅 `R1*dtypeSize ≤ 16 B` 碎读病态获益）；950DT `-13.7%` / 950PR `-9.9%` 稳态热降频与跨 Session `~5%` 漂移会完全淹没常规微优化，且 `npusim`/camodel `[SIM_ONLY]` 私有参数不可替代真机标定。
- **Ascend 950 表 3-1 合计峰值高估与 `disablepipes` 流水重叠误判（官方调优指南 `hypothesis`）**：纯矩阵乘仅消耗 Cube 算力，若误用白皮书表 3-1「Cube+Vector 合计峰值」作 Roofline 分母，32 AIC 档会相对仅 Cube 峰值（`432 / 865 / 1730 / 216 T`）分别高估 BF16/TF32 `+12.5%`、FP8 `+6.2%`、MXFP4 `+3.1%`；用 `CANNBot-DSL` `debug_options={"disablepipes": "mte2"}` 屏蔽单流水时，因流水存在并发重叠，屏蔽前后差值仅反映暴露时间，不可直当纯搬运耗时。

### 负优化与副作用

- [910C 四路残差提前回搬](../../cases/2026-12-30-ascend910c-moe-training-mfu.md)在 5 步内出现 17 次分配重试，第 4–5 步均时从按需回搬的 71.615 秒增至 90.885 秒。复验时同时检查显存峰值和回搬时序。另一组 24 层独立复验的候选虽达到 40.990% MFU，50 步最大损失相对差仍超过 0.01% 门槛。

减少核数可能更慢；更换数据分布不算内核提速。stdout末行解析、错误模块名遮蔽、嵌套payload或正式身份判定错误可导致0正式样本，必须保留工具失败。exit0、导入成功和schema加载都不足以证明内部应用或实际设备调用通过。

## 验证方式与观测指标（How to verify）

保留完整顺序与原样本、任务绑定、实际进程退出、跨流/第一消费者、同窗实际时钟及原因码。跨端手工报告明确其保管状态，不补造本端复现；单算子、模型性能、媒体质量和默认状态分别判断。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联排查与容量页：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) · [Host CPU、内存与 OS 排查决策树](../../playbooks/host-os-triage.md) · [扩散链路的容量边界与测量归因](../inference/diffusion-capacity-and-measurement.md) · [昇腾官方生态与 Agent 工具链导览](npu-ascend-official-ecosystem-and-agent-tooling.md) · [Ascend 950 微架构、五层 API 与排障规范](../inference/npu-ascend-950-kernel-architecture-and-dsl.md)
- 实证案例：[8×Ascend 910C 视频扩散 MoE 训练整步 MFU、长窗复验与精度边界](../../cases/2026-12-30-ascend910c-moe-training-mfu.md) · [8×950DT 视频 MoE 训练回放的整步 MFU、分块与并行对照](../../cases/2026-12-30-ascend950-moe-training-mfu.md) · [Ascend 性能测量、工具边界与重叠诊断反例](../../cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md) · [Ascend 950 全生态调研与四桶盘点](../../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md)
- 脱敏证据摘要：[910C 训练计时摘要](../../raw/2026-12-30-system-ascend910c-mfu.md) · [950 DT 训练回放复算表](../../raw/2026-12-30-system-ascend950-mfu.md) · [measurement 证据摘要](../../raw/2026-12-11-ascend-measurement-evidence.md) · [Ascend 950 调研证据登记](../../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md) · [CANNBot-DSL 0.8.5 调研笔记](../../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)
