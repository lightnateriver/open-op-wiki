---
title: "推理云服务症状 → 诊断 → 处方决策树（Symptom Decision Tree）"
domain: system
granularity: L2
accelerator: [gpu, npu, cpu]
chip: [any]
interconnect: [any]
bottleneck: [launch-bound, compute, memory-bw, comm, memory-cap, cpu-bound, os-sched]
model_arch: [any]
hardware: "跨硬件通用（Ascend 910B/910C/950、NVIDIA H100/RTX 5090 及 Host x86_64/ARM64）"
stack: "vLLM / vLLM-Ascend / SGLang / 反向代理与路由网关 / torch_npu.profiler / msprof / Nsight"
os_env: "Linux (x86_64 / aarch64), Docker / containerd"
status: seed
updated: 2026-12-30
tags: [decision-tree, triage, serving, profiling, router, multi-arm]
---

# 推理云服务症状 → 诊断 → 处方决策树（Symptom Decision Tree）

> 定位：面向在线大模型推理云服务排障与 AI Agent 闭环调优的 **症状直达处方路由表**。先用 1 分钟快检把现象二分到代理层、引擎调度层、图捕获/算子层或实验方法层，再按处方单变量验证，避免盲目调参或用队列绕过算子瓶颈。

## 一句话结论

遇到推理 SLA 跌落或延迟异常时，**先隔离代理层与引擎层，再二分 Launch-bound / Prefill 批效率 / 缓存与路由抖动**；拿到首轮系统级收益后若陷入停滞，必须触发在线 Re-Profile 而不是继续微调排队参数。

## 适用前提（When to use）

适用于高并发在线 LLM / VLM / MoE 推理服务的性能排障、压测门禁未通过（TTFT/TPOT/吞吐/轮间稳定性）以及自动化多臂调优决策。开始前建议先过 [跨硬件负面清单](negative-registry.md) 排除已知禁区，并参考 [推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) 收集基础拓扑与负载画像。

## 快速症状路由总表

| 编号 | 观测症状 | 1 分钟快检手段 | 瓶颈定性 | 首选处方 |
| :--- | :--- | :--- | :--- | :--- |
| **S1** | 单请求 TPOT 慢（如 `>100 ms`），且批大小从 `1→6` 步时几乎不变 | 对比 `c=1` vs `c=5` 单步耗时与引擎日志 tok/s | **Host Launch-bound**（Eager 逐核下发瓶颈） | 切 `FULL_DECODE_ONLY` 图捕获；确认档位覆盖 `max_num_seqs×(1+k)` |
| **S2** | 高并发 TTFT 暴涨（秒级）、偶发 `Connection reset`，但引擎 `Waiting=0` | 同负载单请求直连引擎 vs 经代理层对比 TTFT | **代理/网关层阻塞**（SYN 丢包或流式攒包） | `listen backlog >= 1024`；SSE 转发禁 `read(8192)` 改 `read1()`/异步逐块 flush |
| **S3** | 批式预填总吞吐远低于串行预填（差 `2×–3×`） | 固定 Prompt 长度对比 `c=1` 与 `c=4..6` 聚合 prompt tok/s | **批内算子/同步退化**（非纯排队问题） | 跑在线短窗口 Profile，查 AI_CPU 回退、D2H 同步、核后端与分块预算拐点 |
| **S4** | 多租户 Zipf / 热点负载 SLA 偏低且多轮极差 `> 15%` | 统计各轮首波 APC 命中分布与节点负载偏斜 | **缺前缀亲和路由 / 首波缓存命中双峰抖动** | 启用带负载上界（`max_slack`）的前缀亲和路由或固定波次准入 + 强制预热轮 |
| **S5** | 多轮压测逐轮 SLA 衰减（首轮高、后半程腰斩） | 查压测轮间缓存清理日志、HTTP 状态码与引擎 KV 占用 | **Prefix Cache 未真正清空**（静默失效） | 引擎开 `VLLM_SERVER_DEV_MODE=1`；调用 `/reset_prefix_cache` 必带 `{}` 体并强验全副本 200 |
| **S6** | 整机多副本重启太慢（`>10 min`/次），或单卡装不下多臂消融 | 测算模型最小可运行单元 `min_unit_dies`（如 `TP=1/2`） | **实验迭代吞吐受限** | 按 `min_unit_dies` 切片并发多臂单变量消融与 Roofline 微基准，优胜臂再全机验收 |
| **S7** | 拿到首波 `5×+` 提速后，继续微调代理/调度参数陷入局部停滞 | 核对实测 Prefill/Decode 吞吐与硬件 Roofline 差距 | **外围红利耗尽，进入算子/架构深水区** | 立即止损并触发**二次在线 Re-Profile**，转向算子融合、静态核、量化或 PD 分离 |
| **S8** | 弹性 PD 重绑 / 潮汐转岗后 TPOT 突增 `5×+` 或排空期偶发 502 | 核对摆动卡（`kv_both`）图捕获模式与网关 `pool_idle_timeout` | **摆动卡编译不对称 / Keep-Alive 半关闭竞态** | 摆动卡统一 `FULL_DECODE_ONLY` 并预热；网关 `pool_idle_timeout < 后端 keep-alive` + 响应头前重试 |
| **S9** | 共享前缀场景误判 APC 无效，或多模态小图吞吐异常偏低 | 同负载单变量开关 APC 对照；检查视觉捕获桶最小档位与占位符顺序 | **指标未暴露误判 / 视觉桶 Padding 浪费 / 占位符置前** | 以端到端实测为准勿信恒 `0` 计数器；指令置媒体前；补齐小分辨率视觉桶（如 `256/512`） |
| **S10** | 容器多卡冷启崩溃、`/dev/shm` 爆满或联合改动后无法归因 | 查 `df -h /dev/shm`、孤儿进程、设备透传与配置静态 Lint | **宿主机环境污染 / 无护栏多变量混改** | 启动前执行预检与静态 Lint；孤儿 mmap 安全清理；严守单变量 + 精度门禁 |

---

## 分症状诊断与处方详述

### S1：单请求 TPOT 慢且批增不敏感（Host Launch-bound）
- **典型现象**：单请求解码速度极低（如 5–8 tok/s，单步 `120–180 ms`），并发升至 5–6 时聚合速度几乎线性放大、单步耗时基本不变。
- **快速验证**：对比 `c=1` 与 `c=6` 的单步解码延迟；若 `T_step(c=6) / T_step(c=1) <= 1.2`，即可判定被 Host Python/框架下发延迟主导，而非算力或 HBM 带宽瓶颈。
- **标准处方**：开启图捕获（如 vLLM / vLLM-Ascend 的 `FULL_DECODE_ONLY`），通常可将解码步时压缩 `5×–7×`；若同时启用投机解码（MTP），捕获档位上限必须覆盖 `max_num_seqs × (1 + num_speculative_tokens)`，防止越界跌回 Eager；昇腾侧同时核查是否误开与图捕获冲突的异步队列选项（见 [负面清单](negative-registry.md)）。

### S2：高并发 TTFT 暴涨但引擎 `Waiting=0`（代理与流式阻塞）
- **典型现象**：高并发短请求 TTFT p95 达数秒甚至出现 `Connection reset by peer`，但引擎侧监控 `Waiting=0`、单请求直连引擎 TTFT 仅 `0.2s`。
- **快速验证**：固定引擎配置，仅切换直连引擎与经代理访问，或将并发从 6 逐步拉升至 96，观察是否出现 `1s / 3s` 台阶状延迟（TCP SYN 重传特征）。
- **标准处方**：
  1. 将代理监听队列 `listen backlog` 从默认值（如 Python `ThreadingHTTPServer` 默认 `5`）提升至 `>= 1024`，生产高并发优先采用 `asyncio`/`uvicorn`/Rust 代理；
  2. 流式 SSE 转发严禁使用会攒满缓冲区的 `read(8192)`，必须改用 `read1()` 或逐 chunk 非阻塞 flush；
  3. 同步设置连接重试与超时护栏，避免将建连瞬时抖动放大为整请求失败。

### S3：批式预填吞吐远低于串行预填（批内效率塌陷）
- **典型现象**：单请求长 Prompt 串行预填吞吐可达理论 Roofline 附近，但每副本并发 `4–6` 个长预填时聚合吞吐反跌 `2×–3×`，仅靠代理串行排队虽能缓解部分长上下文 SLA，却无法解决多并发混合场景 TTFT 超时。
- **快速验证**：构造单副本二维标定矩阵（并发 `1/2/4/6` × 长度 `2K/8K/16K`），对比聚合 prompt tok/s；若并发上升导致聚合吞吐显著下降，禁止继续用调度排队“掩耳盗铃”。
- **标准处方**：立即抓取短窗口在线 Profile（1 次 Prefill + 数步 Decode），按优先级排查：① 隐蔽 `AI_CPU` 回退或设备到主机 D2H 同步（`.item()` / `nonzero()`）；② 线性注意力/MoE 预填核是否落入低效实现路径；③ `max_num_batched_tokens` 是否过大触发车队效应或块截断浪费（实测常呈倒 U 曲线，需按模型块边界标定）。

### S4：多租户 Zipf / 热点负载 SLA 低且轮间极差 `> 15%`
- **典型现象**：多轮重复压测中，热点/代码 Agent 等高偏斜租户子集分数在两档间剧烈摇摆（极差 `18%–30%`），导致评测置信度（confidence）不达标；且盲目上简单哈希路由可能因热点扎堆反而放大极差。
- **快速验证**：对比每轮各副本的 Prefix Cache 命中率与队列深度方差，确认是否因首波到达顺序随机导致“同前缀未落同副本”或“热节点排队爆棚”。
- **标准处方**：
  1. 使用带队列上界（bounded-load / `max_slack`）的前缀亲和路由，在保证前缀命中的同时防止单副本热点雪崩；
  2. 正式多轮压测前**强制执行 1 轮不计分的完整预热**，消除首轮冷编译/冷缓存导致的极差爆炸；
  3. 对强确定性要求的基准场景，可结合固定波次准入减少首波竞争随机性。

### S5：逐轮 SLA 衰减（`/reset_prefix_cache` 静默失效）
- **典型现象**：多轮压测第一轮正常，第二、三轮 SLA 逐轮腰斩，但压测框架报告已执行过缓存重置。
- **快速验证**：手工向单个引擎副本发送 `POST /reset_prefix_cache`（分别测空体与 `-H 'Content-Type: application/json' -d '{}'`），观察 HTTP 状态码与返回体。
- **标准处方**：vLLM 必须设置环境变量 `VLLM_SERVER_DEV_MODE=1` 才会注册该管理端点；客户端/代理扇出调用时**必须发送 `{}` JSON 请求体**，并对全部副本强验 `HTTP 200`，任一副本非 200 立即报错中止，绝不静默跳过。

### S6：单卡装不下多臂消融 / 全机重启试错成本过高
- **典型现象**：16 卡/多节点集群每次拓扑或参数试验都要全机重启 + 多轮压测（耗时 15–25 分钟），导致大量有价值的开关/核实验被迫跳过。
- **快速验证**：测算目标模型与量化精度下的最小可运行卡数 `min_unit_dies`（如单卡 `TP=1` 或双卡 `TP=2`）。
- **标准处方**：将整机按 `min_unit_dies` 切分为多个独立试验槽位，**同机同窗并行执行多臂单变量消融与 Roofline 微基准**（4 分钟内完成单臂定性），仅将胜出臂升格到全集群跑正式 SLA 与精度门禁。

### S7：大幅提分后进入局部停滞（触发二次 Re-Profile 破局）
- **典型现象**：修复 Eager 与代理缺陷后获得 `5×–8×` 端到端加速，随后在排队上限、并发分档或重跑随机种子上反复内卷数小时，总分停滞不前。
- **快速验证**：用实测吞吐除以硬件理论 Roofline（区分 Prefill 算力与 Decode 带宽），若差距仍在 `2×` 以上，说明瓶颈已转移至算子/内存布局/并行拓扑。
- **标准处方**：严格执行止损纪律，立即对运行中副本触发**免重启在线短窗口 Re-Profile**（抓 3–10 步 Decode + 1 次 Prefill timeline），针对新暴露热点推进静态核/编译开关（如 `enable_static_kernel` 需先单卡验稳定性）、算子融合、量化或 PD 分离架构改造。

### S8–S10：弹性 PD、多模态与环境护栏速查
- **S8（弹性 PD / 潮汐重绑异常）**：所有可切换为 Decode 的 `kv_both` 摆动节点必须与纯 D 节点统一 `FULL_DECODE_ONLY` 并在接流前预热；路由器设置 `pool_idle_timeout < 后端 keep-alive`（如 `3s < 5s`）并允许响应头前单次健康重选；潮汐扩缩加持续时间窗（`sustain >= 4s`）防高频乒乓。
- **S9（多模态与 APC 误判）**：严禁仅凭引擎日志 `cached_prompt_tokens == 0` 就盲关 APC，必须做同负载开关实测；多模态 Prompt 将固定指令置于媒体占位符前以激活前缀缓存；按实际图片分辨率补齐小尺寸视觉捕获桶（如 `256/512`）避免 `4×+` padding 浪费。
- **S10（容器环境与方法论护栏）**：多卡 `--ipc=host` 节点启动前检查 `df -h /dev/shm` 与孤儿 mmap 文件；所有启动命令先过静态配置 Lint（拦截 `backlog=5`、缺 dev 模式、已知冲突开关）；严禁无单变量对照或无精度验收的联合大改。

---

## 多硬件差异与适配矩阵（Hardware Matrix）

| 硬件/平台 | 决策树重点差异 | 参考约束 |
| :--- | :--- | :--- |
| **Ascend 910B / 910C** | 重点排查 Eager Launch-bound（`FULL_DECODE_ONLY`）、`AI_CPU` 隐蔽回退、`TASK_QUEUE_ENABLE=2` 图冲突与 `max_num_batched_tokens` 倒 U 拐点 | [Ascend 910B](../hardware/ascend-910b.md) · [Ascend 910C](../hardware/ascend-910c.md) |
| **Ascend 950** | 强制原生 ND 禁 `FRACTAL_NZ`；通信锁 `AI_CPU` 禁 `AIV` 争核；跨次测速须控热降频并用同进程 A-B-A-B 交替标定 | [Ascend 950](../hardware/ascend-950.md) · [Ascend 性能测量](npu-performance-measurement-and-evidence.md) |
| **NVIDIA H100 / RTX 5090** | PCIe 消费卡严防 TP 通信墙与胖权重低比特挤占 KV；`FULL_DECODE_ONLY` 下慎用 `expandable_segments:True`；用 `nsys` 核对 SM/DRAM 屋顶线 | [NVIDIA RTX 5090](../hardware/nvidia-5090.md) · [NVIDIA H100](../hardware/nvidia-h100.md) |
| **Host CPU & 代理网关** | 代理 `backlog`、SSE `read1()`、keep-alive 竞态、容器 `cpuset`/CFS 限流与 `/dev/shm` 空间与加速卡型号无关，**所有平台均须优先排查** | [Host OS 排查树](../../playbooks/host-os-triage.md) · [ARM64/多核容器绑核](cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益
- **外围已逼近物理屋顶线仍死磕微调**：当 Profiler 实证 Decode 已达 `85%–90%` HBM 带宽或 Prefill 算力已饱和时，继续调整代理分档或 Python 胶水逻辑无实质收益，应转向投机解码、量化或架构级 PD 分离。
- **跳过基线拆分直接按表套处方**：未测清 `TTFT / TPOT / Queue / Waiting` 即直接改并行度或量化，极易改错非关键路径。

### 负优化与副作用
- **无界前缀亲和路由放大热点**：在极高偏斜 Zipf 负载下若不设队列上界（`max_slack`），前缀亲和会把热租户全部砸向单副本，实测可把轮间极差从 `~19%` 反向放大至 `50%+`。
- **用排队串行化掩盖算子瓶颈**：仅靠限流并发换取单子集 SLA，会牺牲整机吞吐并拖延真正的 Profiler 根因定位。

## 验证方式与观测指标（How to verify）

1. **成组验收**：每次仅改 1 个变量，同步记录 **TTFT（P50/P95/P99）、TPOT（P50/P95）、聚合吞吐、KV 占用率、轮间极差（`<= 15%`）与精度门禁（`errors=0`）**；
2. **闭环回写**：任何新发现的负优化或失效处方，须立即补充到 [跨硬件负面清单](negative-registry.md) 与对应硬件档案卡。

## 关联文档

- 负面排雷表：[跨硬件推理优化负面清单与红黑排雷表](negative-registry.md)
- L0 诊断入口：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md) · [Host CPU、内存与 OS 排查决策树](../../playbooks/host-os-triage.md)
- 探测与测量：[统一基线与 Profiling 探测清单](../../probes/inference-profile-checklist.md) · [Ascend 性能测量与工具边界](npu-performance-measurement-and-evidence.md)
- 相关技术页：[Ascend 910B/910C 1P1D 解码全图与 HCCS](../inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [Blackwell vLLM MoE 量化与无损投机](../inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md)
