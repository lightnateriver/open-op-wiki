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
updated: 2026-12-23
---

# Ascend 性能测量、工具边界与重叠诊断反例

> 适用范围：本页 `verified` 仅限关联案例中 910B3 / 910C 的观测窗口与工具故障边界；下方 Ascend 950 补充分界来自 2026 官方工具链文档与公开真机调研（`hypothesis` / 待本机单变量复测），跨硬件指标名与频率行为不可直接迁移。

## 一句话结论

先冻结计时端点、实际采集器字段和同窗控制，再解释Ascend瓶颈；活动比例、额定频率及消融差额各有不同含义。

## 适用前提（When to use）

需要比较自定义算子、融合子图、图或完整扩散请求，能够绑定实际调用、核类型、输入/权重和测量范围。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 历史观测 | 边界 |
|---|---|---|
| 910B3 | 特定随机INT8窗口current低于rated且读到原因mask8 | 不转授真实模型、其他数据或其他设备；不自动通过改功率/频率获取结果 |
| 910C | 一个窗口253正式点1850/1850MHz且原因0，另有同窗重叠消融 | 不将其他窗口的时钟或功耗带入当前利用率分母 |
| 950 (`950PR / 950DT`, 公开调研 `hypothesis`) | 满载动态热降频（950DT 稳态降约 `-13.7%`、950PR `-9.9%`、跨 Session 漂移 `~5%`）；双档主频 `1650/1800 MHz`；`msprof --aic-metrics=PipeUtilization`、`npusim`（取代旧 `msopprof simulator`）与 `CANNBot-DSL` `disablepipes` 流水消融 | 对比前后算子必须同进程固定热身后 `A-B-A-B` 交替测速并并行采 `npu-smi info -t common` 负载 `curFreq`；纯矩阵乘 Roofline 须取表 3-1 **仅 Cube 峰值**（误用 Cube+Vector 合计高估 BF16/TF32 `+12.5%`、FP8 `+6.2%`、MXFP4 `+3.1%`）；`disablepipes` 屏蔽单流水时间差因流水重叠不可直当纯搬运耗时；camodel `[SIM_ONLY]` `l2_size`/周期参数严禁等同真机；多轴交错 Reduce 下 `mte2_ratio ≈ 1.0` 会误导（中等 64B burst 改大块预搬反慢 `28%–10×`） |
| GPU | 指标名称、工具前端和报告格式不同 | 通用分层方法可参考，具体计数含义和性能不可迁移 |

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
- **Ascend 950 `mte2_ratio ≈ 1.0` 误导与未控热降频漂移（公开实证 `hypothesis`）**：多轴交错 Reduce（`ARAR...`）在中等 64 B burst 场景即使 `mte2_ratio ≈ 1.0`，改大块预搬反慢 `28%–10×`（仅 `R1*dtypeSize ≤ 16 B` 碎读病态获益）；950DT `-13.7%` / 950PR `-9.9%` 稳态热降频与跨 Session `~5%` 漂移会完全淹没常规微优化，且 `npusim`/camodel `[SIM_ONLY]` 私有参数不可替代真机标定。
- **Ascend 950 表 3-1 合计峰值高估与 `disablepipes` 流水重叠误判（官方调优指南 `hypothesis`）**：纯矩阵乘仅消耗 Cube 算力，若误用白皮书表 3-1「Cube+Vector 合计峰值」作 Roofline 分母，32 AIC 档会相对仅 Cube 峰值（`432 / 865 / 1730 / 216 T`）分别高估 BF16/TF32 `+12.5%`、FP8 `+6.2%`、MXFP4 `+3.1%`；用 `CANNBot-DSL` `debug_options={"disablepipes": "mte2"}` 屏蔽单流水时，因流水存在并发重叠，屏蔽前后差值仅反映暴露时间，不可直当纯搬运耗时。

### 负优化与副作用

减少核数可能更慢；更换数据分布不算内核提速。stdout末行解析、错误模块名遮蔽、嵌套payload或正式身份判定错误可导致0正式样本，必须保留工具失败。exit0、导入成功和schema加载都不足以证明内部应用或实际设备调用通过。

## 验证方式与观测指标（How to verify）

保留完整顺序与原样本、任务绑定、实际进程退出、跨流/第一消费者、同窗实际时钟及原因码。跨端手工报告明确其保管状态，不补造本端复现；单算子、模型性能、媒体质量和默认状态分别判断。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联排查与容量页：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) · [Host CPU、内存与 OS 排查决策树](../../playbooks/host-os-triage.md) · [扩散链路的容量边界与测量归因](../inference/diffusion-capacity-and-measurement.md) · [昇腾官方生态与 Agent 工具链导览](npu-ascend-official-ecosystem-and-agent-tooling.md) · [Ascend 950 微架构、五层 API 与排障规范](../inference/npu-ascend-950-kernel-architecture-and-dsl.md)

## 在线压测、遥测采样与代理层测量铁律（通用原则）

> 以下 3 条为跨模型、跨多副本推理集群通用的测量与代理物理规律，适用于所有在线 SLA 压测与单变量对比实验：

1. **高频 `npu-smi` 轮询采样干扰（`-15% ~ -25%`）**：以 `0.2s` 级高频持续调用 `npu-smi` 轮询设备状态会与 NPU 驱动/管理通道竞争，可对在线推理吞吐与延迟造成 **`-15% ~ -25%`** 的测量失真；正式压测与计时窗口严禁高频轮询，应将监控采样间隔放宽至 `>= 5s` 或与正式性能采样窗物理隔离。
2. **多副本稳态门禁（首轮丢弃 + 交替 A/B `<= 2%` 收敛）**：多副本在线服务第 1 轮压测必然混入计算图冷启、连接池建连与 KV/前缀缓存预热瞬态；任何跨臂对比必须**强制丢弃第 1 轮**，采用同机同窗交替 A/B（`A-B-A-B`），并要求**连续两轮稳态指标偏差 `<= 2%`** 后方可采信对比结论。
3. **单进程 Python 代理天花板（`~80–100 req/s`）与热点散射拐点（`hotspot_set_gib <= die_kv_gib`）**：单进程 Python 反向代理受 GIL 与大 JSON 请求体序列化开销限制，存在约 **`80–100 req/s`** 的前端准入上限（触顶后瓶颈位于代理层而非后端算力，应切直连、多进程或编译型网关）；在共享前缀路由决策上，当热点前缀工作集小于等于单卡可用 KV 容量（**`hotspot_set_gib <= die_kv_gib`**）时，均匀散射即可在各副本自然命中前缀缓存，强行前缀亲和反而将热点流量集中到少数副本放大排队延迟；仅当 **`hotspot_set_gib > die_kv_gib`**（单卡装不下热点集导致跨卡反复重算）时，带队列上界（`max_slack`）的前缀亲和路由才具备结构性优势。
