---
title: "异构 MaaS 集群按输入长度阈值分流（NPU/GPU 协同隔离超长尾请求）"
domain: inference
granularity: L1
accelerator: [npu, gpu]
chip: [910c, 950, h100]
interconnect: [hccs, nvlink, roce]
bottleneck: [memory-cap, compute, memory-bw]
model_arch: [moe, dense, vlm]
hardware: "混合异构集群：Ascend 910C (Atlas A3, 64 GiB/Die) + 大显存 GPU 池（H100/H200 级别）"
stack: "MaaS 异构路由网关 + vLLM / vLLM-Ascend / SGLang"
status: seed
updated: 2027-01-02
tags: [maas, heterogeneous-routing, long-context, length-threshold, ascend-910c, gpu, kv-cache, sla-isolation]
sources: []
---

# 异构 MaaS 集群按输入长度阈值分流（NPU/GPU 协同隔离超长尾请求）

## 一句话结论
> 在 NPU + GPU 混合 MaaS 推理集群中，按输入长度阈值（典型 **`200K` tokens**）做前置异构分流——`< 200K` 主力流量路由至 Ascend 910C（Atlas A3）NPU 池，`>= 200K` 超长上下文溢出路由至大显存 GPU 池——以隔离超长尾请求的显存容量墙与预填充队头阻塞，兼顾集群综合成本与尾延迟 SLA（生产架构模式，当前标 `seed`）。

## 适用前提（When to use）
- **主导瓶颈**：单池同时承载常规并发与超长上下文请求时，出现 **KV Cache 显存容量塌陷（`memory-cap`）**、并发上限骤降或超长 Prefill 拖垮整池 TTFT/TPOT 尾延迟（`compute` / `memory-bw`）。
- **模型与负载特征**：面向长尾分布的多租户 MaaS 在线服务（如 MoE、稠密 LLM 或长上下文 VLM），绝大多数请求落在中短及中长窗口（`< 200K`），但存在少量 `>= 200K` 超长上下文（长文档、代码库级分析、长多轮会话）长尾流量。
- **生效前置条件**：集群同时具备性价比 NPU 主力池与大显存 GPU 溢出池，且前置路由网关支持在调度前完成输入 token 长度估算/精确计数、按长度分池路由及多池独立监控。

## 核心机理
1. **KV 显存容量与并发塌陷墙**：在单 Die `64 GiB` HBM（如 Ascend 910C）上，权重占用固定显存后，单条 `>= 200K` 请求的 KV Cache（叠加 Prefill 临时激活峰值）会挤占大量剩余 KV 空间，迫使同实例并发数断崖式下滑甚至触发抢占换出，将整张卡从高吞吐 Decode 甜点区推入显存受限态。
2. **超长 Prefill 队头阻塞（HOL Blocking）**：超长上下文 Prefill 计算与带宽占用远高于常规请求；即使启用 Chunked Prefill 或 PD 分离，若与海量短/中请求混排于同一 NPU 资源池，仍会造成 P 池排队堆积、长尾 TTFT 飙升并间接引发 D 池供给抖动。
3. **NPU `< 200K` 甜点区 vs GPU `>= 200K` 兜底池**：`< 200K` 区间覆盖绝大部分线上业务流量，在 NPU 池上叠加 PD 分离、Prefix Caching 与图捕获可获得更优单位算力性价比；`>= 200K` 极少数超长请求隔离至单卡显存更大、高互联带宽（NVLink）的 GPU 溢出池（可按需采用更大 TP/CP），避免长尾污染主力池 SLA。
4. **集群级架构分流 vs 实验室单点摸高的边界**：该策略解决的是**多租户 MaaS 集群级成本与 SLA 隔离问题**，不等同于实验室单卡/单节点上下文长度物理极限测试；单卡上能通过降并发、激进 offload 或长等待跑通 `>= 200K`，不代表混部在线服务下具备经济性与尾延迟可接受性。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应角色或关键策略 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 910C (`Atlas A3`, `64 GiB/Die`, HCCS) | `< 200K` 主力服务池（常规并发 + PD 分离 + Prefix Cache） | `seed` | 规避单条超长请求打穿 64 GiB KV 容量墙，保住主力池高并发与稳态 TTFT/ITL SLA | 跨池切换时若未控好会话粘性，会丢失 NPU 侧前缀缓存；具体阈值随模型 KV 系数（GQA/MLA/混合注意力）浮动 |
| Ascend 950 (`96 GiB` HBM, HCCS / 高速互联) | 有望承担更高分流阈值（`> 200K`）或缩窄溢出池配比 | `hypothesis` | 单 Die 显存提升 `1.5×` 且互联升级，理论上可上移长度拐点，待同口径线上/压测实证 | 尚无跨池分流单变量实测数据，不可直接照搬 910C 的 `200K` 经验值 |
| NVIDIA 大显存 GPU (`H100 / H200` 级别, NVLink) | `>= 200K` 超长上下文溢出兜底池（高显存 + 大 TP/CP） | `seed` | 吸收超长尾 KV 峰值与重 Prefill 算力冲击，隔离主力池队头阻塞 | 溢出池单卡成本高且低峰期利用率易偏低，需合理配比并避免容量不足导致反压雪崩 |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **纯同构集群（仅单一 NPU 池或仅单一 GPU 池）**：不存在跨硬件显存容量与成本梯度差异，无法通过异构分池获取跨芯片性价比红利；此时应在同构池内采用长度分队列（短/长独立实例池）或 PD 分离隔离。
- **实验室卡级单点摸高 / 静态离线吞吐基准**：测试目标为单机极限上下文窗口或固定长度离线批处理，无多租户混流尾延迟 SLA 约束，异构路由层只增加额外转发复杂度而无收益。

### 负优化与副作用（Regression / Pitfalls）
- **溢出池容量不足引发反压雪崩**：若 `>= 200K` 突发流量超过 GPU 溢出池承接上限，且缺乏独立限流/降级策略，溢出池排队将迅速打满网关连接并反向拖垮正常流量。
- **多轮会话跨 `200K` 阈值切池导致 Prefix Cache 100% 失效**：同一多轮对话在前几轮 `< 200K` 命中 NPU 池 Prefix Cache，当历史累积首次越过 `200K` 被硬切至 GPU 池时，NPU 侧已热前缀**完全失效**，GPU 池被迫对整段 `>= 200K` 历史执行全量冷 Prefill，触发严重 TTFT 尖刺与算力浪费。
  - **缓解手段**：① 对长对话启用**会话粘性（Session Affinity）**与**滞回双阈值（Hysteresis，如进入/升级阈值与回落阈值分离）**，或按租户/会话预期长度提前定池；② 结合**跨池分布式 L2 KV 共享**（前提为两端框架与 KV 布局/精度严格兼容）降低切池冷启动代价。

## 关键配置与落地要点
- **精确长度判定口径**：分流阈值应基于模型真实 `prompt_tokens`（含多模态图像/视频占位 token、System Prompt 与 Tool Schema），而非原始字符数粗估，防止长工具定义或高分辨率多图被误判进主力池。
- **阈值与模型 KV 形态联动**：`200K` 为当前典型生产经验分界；实际落地须结合模型 KV 占用特性（MLA、GQA、混合线性注意力与 KV 量化）及单卡可用 KV 预算做容量核算，不可一刀切写死。
- **独立限流与容量规划**：NPU 主力池与 GPU 溢出池须配置独立并发上限、队列超时与弹性扩缩容策略；低峰期可允许 GPU 溢出池承接可抢占离线任务以摊薄闲置成本。

## 验证方式与观测指标（How to verify）
- **必看指标**：
  1. **主力池 SLA 隔离效果**：`< 200K` 流量在有无 `>= 200K` 混流压测下的 **TTFT P99、ITL/TPOT P99、抢占/换出次数（Preemption Count）**与有效 QPS 对比；
  2. **跨阈值切池副作用**：多轮会话跨越阈值时的 **Prefix Cache Hit Rate 跌落幅度**与首跳冷 Prefill TTFT 尖刺；
  3. **集群经济性与利用率**：两池各自的显存水位、算力利用率、溢出池排队深度与单位有效输出吞吐成本。
- **观测证据**：在网关日志与推理引擎指标（Prometheus / `vllm:num_preemptions_total` / `vllm:gpu_prefix_cache_hit_rate`）中核验分流后 NPU 池抢占率归零或显著下降、且 GPU 溢出池无持续队列堆积。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md) · [NVIDIA H100 硬件约束档案](../hardware/nvidia-h100.md)
- 关联技术页：[Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优](npu-ascend-vllm-pd-decode-graph-and-hccs.md)
- 关联诊断树：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
- 实证状态说明：本页沉淀生产级 MaaS 异构分流架构模式（`status: seed`），后续完成同口径单变量集群压测后补充 `cases/` 实证并评估升格 `verified`。
