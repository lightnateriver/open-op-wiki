---
title: "跨硬件推理优化负面清单与红黑排雷表（Negative Registry）"
domain: system
granularity: L2
accelerator: [gpu, npu, cpu]
chip: [910b, 910c, 950, 5090, h100, x86, arm64]
interconnect: [any]
bottleneck: [launch-bound, compute, memory-bw, comm, memory-cap, cpu-bound, os-sched]
model_arch: [any]
hardware: "跨硬件通用（Ascend 910B/910C/950、NVIDIA H100/RTX 5090 及 Host/代理层）"
stack: "vLLM / vLLM-Ascend / CANN / CUDA / Python 代理与路由网关"
os_env: "Linux (x86_64 / aarch64)"
status: seed
updated: 2026-12-30
tags: [negative-registry, no-gain, anti-patterns, pitfalls, serving]
sources:
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
---

# 跨硬件推理优化负面清单与红黑排雷表（Negative Registry）

> 定位：沉淀在多硬件、多模型推理云服务调优中反复踩坑的 **“不要试 / 严禁盲开”硬边界**。在调优预算有限的场景下，避开一条已被证伪的负面禁区，往往比盲试三条新特性更能节省算力与时间。

## 一句话结论

**在启动任何实验或调参前，先过本清单与启动静态 Lint**；凡命中“红线禁区”的组合（如默认 `backlog=5` 代理、空体调 `/reset_prefix_cache`、盲关 APC、超阈值拉大 `max_num_batched_tokens`、与图捕获冲突的队列配置）一律禁止上线。

## 适用前提（When to use）

适用于所有基于 vLLM / vLLM-Ascend / SGLang 及自研网关构建的在线推理集群部署、自动化压测与 AI Agent 调优流程，尤其适合作为启动前静态校验规则（Static Lint）与 Agent 候选剪枝依据。

---

## 一、引擎参数、批处理与缓存禁区

| 编号 | 禁区做法（不要试） | 适用范围 | 实测后果 / 量化退化 | 根因与正确替代 |
| :--- | :--- | :--- | :--- | :--- |
| **N1** | 盲目将 `max-num-batched-tokens` 拉至 `32768` | 通用 LLM / 混合注意力长短混跑（A3/NPU 实证） | `2×16.9K` 预填 TTFT 由 `2.10s` 劣化至 `2.96s`；长短混跑引发严重车队效应 | 单次批预算过大拉长步时、挤占解码与短请求窗口；按模型块边界在 `6400–16384` 区间做倒 U 标定 |
| **N2** | 共享前缀场景盲目开启 `--disable-prefix-caching` | 共享系统提示 / RAG / 长上下文负载 | 共享前缀子集 SLA 从 `100%` 崩盘至 `33%` | 部分混合注意力模型未暴露 `cached_prompt_tokens` 指标（恒报 `0`），误导调优者以为 APC 无效；须以开关 A/B 实测 TTFT/SLA 为准（注：仅在 PD 分离纯 D 端确认 0 复用时才关 APC） |
| **N3** | Ascend 上将 `TASK_QUEUE_ENABLE=2` 与 ACLGraph 捕获混用 | Ascend 910B / 910C + vLLM-Ascend / PyTorch | 图捕获崩溃或特定形状显存暴涨 `+6–15 GiB` 并跨请求 OOM + `SIGABRT` | 二级异步队列与图捕获/动态分配回退路径存在生命周期冲突；图捕获场景关闭或按硬件卡规范限定仅静态池 `lag=0` |
| **N4** | 跳过预热轮直接执行正式多轮压测 | 所有在线推理基准与 SLA 验收 | 首轮 JIT/图冷启使短对话 TTFT p95 飙升至秒级，拉爆轮间极差并击穿置信度门禁 | 正式计分轮前强制执行 1 轮不计分的代表性预热（多模态场景须含图像预热） |
| **N5** | 开启投机解码（MTP）却未放大图捕获档位上限 | GPU / NPU + vLLM 图捕获 | 并发越过低阈值后 TPOT 突增 `2×+` | 投机解码将有效验证批扩大为 `max_num_seqs × (1 + k)`，超出最大捕获档位后全量跌回 Eager；必同步扩图档位 |

---

## 二、代理网关与评测控制面禁区

| 编号 | 禁区做法（不要试） | 适用范围 | 实测后果 / 量化退化 | 根因与正确替代 |
| :--- | :--- | :--- | :--- | :--- |
| **N6** | 用 Python `ThreadingHTTPServer` 默认配置（`request_queue_size=5`）承接高并发 | 高并发（如 `>= 32`）在线压测或代理网关 | 96 并发 TTFT p95 虚高至 `2.8s+` 并出现 `Connection reset by peer` | 内核 SYN/accept 队列溢出触发 `1–3s` TCP 重传台阶；将 `backlog` 调至 `>= 1024` 或改用异步/Rust 网关 |
| **N7** | SSE 流式代理转发使用 `HTTPResponse.read(8192)` | 流式 LLM 网关 / 反向代理 | 首 token 被压在 8 KiB 缓冲中，TTFT p95 额外劣化 `0.6–0.7s`（`1.04s → 0.30s` 差值） | `read(n)` 语义为攒满 `n` 字节才返回；必须改用 `read1()` 或非阻塞逐 chunk 立即 flush |
| **N8** | 未开 dev 模式或发空体调用 `/reset_prefix_cache` | vLLM 多轮压测 / 自动化评测代理 | 接口默认返回 `404` 或空体被静默拒收，逐轮缓存膨胀致后半程 SLA 腰斩 | 启动必配 `VLLM_SERVER_DEV_MODE=1`；调用时必传合法 JSON 体 `{}`，且代理扇出必须强验全副本 HTTP 200 |
| **N9** | 网关连接池 `pool_idle_timeout` 大于后端 keep-alive（如 `90s > 5s`） | Rust/Go/Python 路由网关 + `uvicorn` 后端 | 弹性排空或低峰复用连接时偶发 HTTP 502 | 后端已关闭空闲连接而客户端复用半关闭 socket；将网关 `pool_idle_timeout` 收紧至 `< 后端 keep-alive`（如 `3s`）并加响应头前单次健康重选 |
| **N10** | 在失联/慢节点上裸跑 `least_tokens` 路由且无退避掩码 | 多副本集群路由层 | 失联节点在途计数为 `0` 被当成最空闲节点，持续吸干流量形成黑洞 | 必须为 `least_tokens` 叠加错误链路指数退避掩码（`link-backoff`）与健康探测摘除 |

---

## 三、跨硬件架构、量化与算子禁区

| 编号 | 禁区做法（不要试） | 适用范围 | 实测后果 / 量化退化 | 根因与正确替代 |
| :--- | :--- | :--- | :--- | :--- |
| **N11** | 跨代盲搬内存布局与集合通信模式（如在 950 DT 开 `FRACTAL_NZ` / `QuantA2A` / `HCCL AIV`） | Ascend 910B/910C → Ascend 950 迁移 | 触发 `format: (30, 29)` 报错、`QuantA2A` 反慢 `+17.6 ms/step`、`HCCL AIV` 抢核暴慢 `+235.9 ms/step`（`+27.9%`） | 硬件架构与高速互联代际翻转；迁移前必读目标芯片 `wiki/hardware/` 档案卡，950 DT 走原生 ND + `HCCL_OP_EXPANSION_MODE=AI_CPU` + 关 `QuantA2A` |
| **N12** | 带宽受限消费卡盲切胖权重 4-bit 或在图推理中保留 `expandable_segments:True` | NVIDIA RTX 5090 (32 GiB PCIe) + vLLM | 真 `NVFP4 W4A4` 权重胖 `+0.85 GiB` 挤占 KV 反慢 `-12%–-18%`；`expandable_segments:True` 在 `FULL_DECODE_ONLY` 下反慢 `-2.35%–-4.09%` | Decode 受带宽与有效并发约束；优选紧凑高带宽后端（如 Marlin MXFP4 W4A8）并在图推理前 `unset PYTORCH_CUDA_ALLOC_CONF` 中的 `expandable_segments` |
| **N13** | 满载加速卡开设备次流并发，或凭孤立微基准盲信端到端提速 | GPU / NPU 多模块管线 | 910B3 满载卡次流并发反慢 `12.4×`；通信阴影内的非关键核提速 `1.26×` 端到端反慢 | 满载卡计算核已饱和，次流引发严重核争抢；满载卡优先重叠纯 Host CPU 线程，端到端收益必做同口径 A/B |
| **N14** | 多模态 Prompt 将媒体占位符放在固定系统指令之前 | VLM / 音频多模态在线推理 | 生产唯一输入 Prefix Cache 命中率归 `0%`，重复测试集制造 `59%–67%` 虚高假增益 | Prefix Cache 按最长公共前缀匹配；固定系统指令必须置于变化媒体占位符之前 |

---

## 四、实验方法论与 AI Agent 调优流程禁区

| 编号 | 禁区做法（不要试） | 适用范围 | 实测后果 / 量化退化 | 根因与正确替代 |
| :--- | :--- | :--- | :--- | :--- |
| **N15** | 无 Profile 证据时用静态长文档“放养”弱底座模型，或靠换随机种子盲目重跑 | 自动化调优 / AI Agent 限时优化 | Agent 陷入代理队列微调内卷、回避硬件 Profiling，反复重掷随机种子空耗算力却无法突破算子天花板 | 为 Agent 配备结构化 [症状决策树](symptom-decision-tree.md)、免重启在线 Profile 包装与自动化门禁预检器，强制先诊断再改参 |
| **N16** | 无单变量消融直接联合叠加多开关，或用单次小样本代替多轮与全量精度门禁 | 所有生产推理栈上线前验收 | 联合改动无法归因且掩盖负优化抵消；双峰波动或偶发精度塌陷在单跑中蒙混过关 | 严格执行单变量消融 + 多轮连测置信度门禁 + 全量精度集零回归校验 |

---

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 高频必查红线编号 | 备注 |
| :--- | :--- | :--- |
| **Ascend 910B / 910C** | N1, N2, N3, N4, N5, N13 | 严防 `TASK_QUEUE_ENABLE=2` 图冲突、32K 批预算劣化与盲关 APC |
| **Ascend 950** | N4, N5, N11, N16 | 严防沿用 910B/C 的 `FRACTAL_NZ` / `QuantA2A` / `HCCL AIV` 历史配置 |
| **NVIDIA H100 / RTX 5090** | N4, N5, N12, N14, N16 | 消费卡严防胖权重挤压 KV、`expandable_segments` 图推理负收益与小样本静态 KV 校准崩盘 |
| **全平台代理与评测控制面** | N4, N6, N7, N8, N9, N10, N15 | **与加速卡型号无关**，上线前全部纳入启动静态 Lint 强制拦截 |

## 何时别用与例外边界（When NOT to use / Exceptions）

### 无收益或不可教条套用的例外场景
- **硬件代际或框架大版本跃迁**：负面清单中的量化结论严格绑定当时验证的硬件架构、CANN/CUDA 驱动与框架版本；当底层算子库或图编译器发生代际重构时，原禁区可作为带明确假设（`hypothesis`）与单变量对照的受控复测项，但**严禁未经复测直接默认开启**。
- **特定架构下的定向例外**：例如 N2 禁止在共享前缀节点盲关 APC，但在 PD 分离的纯 Decode 节点若已实测 `0%` 前缀复用，则应显式关闭 APC 以节省元数据开销与避免虚假命中失真（详见 [Ascend 910B/910C 1P1D 解码全图与 HCCS](../inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)）。

### 负优化与副作用
- **把负面清单当成不跑 Profile 的借口**：跳过本清单能省掉已知踩坑，但无法替代对新模型/新负载的短窗口 Profiling；遇到清单外的性能瓶颈应立即转入 [症状决策树](symptom-decision-tree.md) 做二分定性。

## 验证方式与观测指标（How to verify）

1. **启动静态校验（Static Lint）**：将 N1、N3、N5、N6、N7、N8、N9 固化为启动前自动检查项（检查 `backlog`、SSE 读取方式、`VLLM_SERVER_DEV_MODE=1`、图档位覆盖与硬件代际开关），在拉起集群前 `0` 成本拦截已知坏组合；
2. **负结果强制反哺**：凡新踩坑且经单变量确认无收益或负优化的组合，按 `open-op-wiki` 四要素（场景画像、尝试做法、同口径量化对比、根因）追加至本表。

## 关联文档与溯源

- 症状路由：[推理云服务症状 → 诊断 → 处方决策树](symptom-decision-tree.md) · [推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
- 关联技术页：[Ascend 910B/910C 1P1D 解码全图与 HCCS](../inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [Ascend NPU SP 队列限流与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [Blackwell vLLM MoE 量化与无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [vLLM Recipes 跨硬件校准](../inference/vllm-recipes-api-and-cross-hardware-verification.md)
- 实证案例：[910B1 1P1D 解码消融](../../cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md) · [950 DT SP=8 消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [950DT/910C 自动潮汐与防黑洞](../../cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md) · [5090 音频 MoE 消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md)
