---
title: "Ascend 910C / 950DT 双服务定律、ITL 250ms 物理拆解、高 APC RAG 长度不变性与 Benchmark v3 取证复盘"
domain: inference
granularity: L4
accelerator: [npu]
chip: [910c, 950]
interconnect: [hccs, roce]
bottleneck: [queueing, compute, comm, memory-cap]
model_arch: [moe, vlm]
hardware: "Atlas A3 (16x 910C Die / 8 Cards) & Atlas A5 (4x 950DT Die / 4 Cards)"
stack: "vLLM 0.35.x / vLLM-Ascend / MooncakeConnectorV2 / Pure Rust rsi-pd-router / Benchmark v3"
os_env: "Linux aarch64"
workload: "AD/Cockpit Benchmark v3 (PandaSet, COVESA VSS, NHTSA Recalls & Complaints, open-loop SLO frontier)"
outcome: success
status: verified
updated: 2026-12-31
tags: [ascend-910c, ascend-950, pd-disaggregation, dual-serving-law, singleflight-coalescing, itl-stall, apc-length-invariance, loadgen-concurrency-wall, power-telemetry, benchmark-v3]
sources: []
---

# Ascend 910C / 950DT 双服务定律、ITL 250ms 物理拆解、高 APC RAG 长度不变性与 Benchmark v3 取证复盘

## 1. 背景与实验口径

本文沉淀在统一开放语料与开环 SLO 前沿评测框架（**Benchmark v3**，核心指标 `Max Goodput / Card @ SLO`，功耗与在途并发解耦遥测）下，面向 Ascend 910C（16 Die / 8 物理卡）与 Ascend 950DT（4 Die / 4 物理卡）跨代实测得到的 5 条可复用物理机理与取证边界：

- 真实公开语料（零 byte-0 人工盐）：PandaSet 多目道路图像（`vision_surround_4cam`）、COVESA VSS 座舱车控与多轮对话（`short_fc_online`、`multiturn_chat`）、NHTSA 公开召回与车主投诉（`cold_longctx_hol` `~6K / ~16.3K tok`、`hot_manual_rag` `~2.3K / ~10.3K tok`）。
- 统一判定门禁：`enable_thinking=false`，功耗遥测独立输出 `avg_power_w` 与 `tok/MW`，不干预 SLO 达标裁决。

---

## 2. 机理一：双服务定律（混部 DP + v5.9 单飞合并 vs 4P+12D PD 分离）

在同一硬件集群上，不存在"一套拓扑通吃全部业务"的银弹，负载按延迟主约束分化为两条互补定律：

1. **定律 1 · TTFT 主导的多业务混跑（AD-6 综合场景）→ 混部 DP + `v5.9` 事件驱动前缀单飞合并胜出**
   - 保持 `max_num_batched_tokens=16384` + `MTP=1`，在网关/调度层启用 **`v5.9` 事件驱动前缀单飞合并**（`400ms` 合并窗口），将共享前缀的突发到达请求收敛为单次冷预填，避免重复算力冲刷；
   - 实证效果：在 AD-6 多场景综合评估中将综合得分由 **`39.30` 提升至 `49.91`**。
2. **定律 2 · 严格 `ITL <= 120ms` + 重预填 RAG/视觉场景 → `4P+12D` PD 分离压倒性胜出**
   - 在同规格 16 Die（8 卡）910C 上切为 `4P+12D`（`MooncakeConnectorV2` + 纯 Rust `rsi-pd-router`，P/D 双端 `MTP=1`，`max_tokens=512` 保证 `trunc=0.00`）：
     - `hot_manual_rag`（`~2.3K tok`）：从混部 **`0 QPS`**（`SLA 3.2%`，`itl99 250.4ms`）跃升至 **`46.03 QPS`**（`5.754/card`，`SLA 100%`，`itl99 23.8–47.5ms`，`0/1,381 >120ms`，`2.40 kW`，`3.81M tok/MW`）；
     - `hot_manual_rag`（`~10.3K tok`）：从混部 **`0 QPS`**（`SLA 9.4%`，`itl99 236.7ms`）跃升至 `c=256` 压测窗 **`eff 43.73 / ach 44.00 QPS`**（`5.467/card`，`SLA 99.4%`，`itl99 48.1ms`，`0/1,320 >120ms`，`2.30 kW`，`4.06M tok/MW`）；放宽压测端并发上限至 `512` 后进一步冲高至 **`eff 72.03 / ach 73.67 QPS`**（`9.004/card`，`SLA 97.78%`，`itl99 69.1ms`，`2.34 kW`）；
     - 同集群 `short_fc_online` 同步保持 **`3.87 QPS @ SLA 100%`**（`itl99 23.8ms`，混部为 `2.167 QPS`）。
   - **物理机理**：PD 分离彻底阻断长 Prefill 对 Decode 步的抢占；P 侧 `APC 85.1%–93%`（KV 占用仅 `3.8%`），D 侧外部 KV 命中 `99.7%–99.9%`（跨卡传输 `48.5–63.3 MB / 1.05–1.72 ms / 193–314 ranges`），MTP 接受率 `72.5%`（`1.73 tok/step`）。

---

## 3. 机理二：混部 `ITL ~250ms` 物理拆解与负结果排雷

混部架构在重预填场景下触发 `itl99 ~250.4ms` 违约，常被误判为可通过调小 chunked prefill 预算或关闭 MTP 缓解。单变量拆解证伪了两类常见调参直觉：

- **物理拆解公式**：`itl99 ~250.4ms ≈ ~77ms (MTP 步开销) + ~177ms (与 chunk 大小无关的预填步固定停顿)`（实测三组固定停顿稳定落在 `176.8 / 178.9 / 179.0ms`）。
- **负结果 A（缩小 `max_num_batched_tokens`）**：
  - 配置：910C 混部将 `mnbt` 从 `16384 → 4096 → 2048` 逐级压缩；
  - 观测：`itl99` 撞上 **`~190ms` 地板** 无法下探至 `<=120ms` 门禁，同时 `cold_longctx_hol` 有效容量暴跌 **`-30%`**（`2.967 → 2.067 QPS`）；
  - 结论：混部切分 chunk 只能牺牲吞吐，无法消除预填步固定停顿。
- **负结果 B（关闭 MTP `MTP=1 → 0`）**：
  - 配置：同混部集群关闭 MTP 投机解码；
  - 观测：`itl99` 仅从 `250.4ms` 降至 **`173.7ms`**（仍 `32/32 >120ms` 全部违约，因 `~177–179ms` 预填停顿未变），但解码吞吐与尾延迟大幅恶化（`TPOT95` 从 `12.8–19ms` 劣化近 **`2×`** 至 `27.3–31.5ms`）；
  - 结论：严格 ITL 场景严禁以"缩 `mnbt` 或关 MTP"硬抗混部，必须切 PD 分离。

---

## 4. 机理三：高 APC RAG 长度不变性与隐形并发墙纠偏

1. **高 APC 命中下的 RAG 长度不变性（证伪 `1/token` 衰减假设）**：
   - 将共享前缀从 `~2.3K` 扩展至 39 份完整召回公报（`34.2K` 字符共享前缀 → 总输入 `~10.3K tok`），在 `4P+12D` 高 APC 命中（P 侧 `85%–93%`，D 侧外部 KV `99.9%`，KV 传输 `63.3 MB / 1.63–1.72ms`）下，有效吞吐保持近似长度不变（`~2.3K → 46.03 QPS` vs `~10.3K → 43.73 eff / 44.00 ach QPS, 4.06M tok/MW`），因为 APC 几乎完全吸收了共享前缀的重复预填计算。
2. **隐形槽位/并发墙的源码取证与纠偏**：
   - **初测误判**：`~10.3K` RAG 在 `44.00 QPS` 时出现 `in_flight=256` 平台，最初曾被怀疑命中路由编译期常量 `MAX_SLOTS=256`；
   - **源码复核纠偏**：`router` 的 `MAX_SLOTS=256` 实为编译期后端池槽位表（支持 256 dies/pool），并非请求并发上限；真正产生 `256` 钳制的是压测端 `pareto_sweeper.py` 默认值 **`--max-concurrency 256`**（loadgen `Semaphore`）；
   - **解除钳制实测**：将压测端放宽至 `--max-concurrency 512` 后，同集群 `4P+12D` 在 `~10.3K` `hot_manual_rag` 上立即跃升 **`+65%`** 至 **`eff 72.03 / ach 73.67 QPS`**（`9.004/card`，`SLA 97.78%`，`itl99 69.1ms`，首次出现 `14/2,210 = 0.6% >120ms` / `max 141.4ms`，`ttft95 1015.5ms`，`tpot95 30.7ms`，`2.34 kW`；`target 104` 点达 `ach 74.10 / eff 72.97 QPS`，`SLA 98.47%`，`0/2,223 >120ms`），且 `in_flight=512` 再次顶到压测端并发上限，证实瓶颈仍在客户端压测并发配置而非 P/D 硬件算力。

---

## 5. 机理四：Atlas A3 (910C) vs Atlas A5 (950DT) 单卡分化与 `.so` 功耗口径校准

1. **同源语料与 SLO 规则下的跨代单卡分化**（`goodput/card @ SLO`）：

| 场景 | Atlas A3 (910C, 16 Die / 8 卡) | Atlas A5 (950DT, 4 Die / 4 卡) | 优势方与倍率 |
|---|---|---|---|
| `short_fc_online`（短车控 AST） | `2.167 QPS`（`0.271/card`） | **`2.833 QPS`（`0.708/card`）** | **A5 领先 `2.6×`** |
| `vision_surround_4cam`（4 目视觉, 2.5s SLA） | `2.167 QPS`（`0.271/card`） | **`1.500 QPS`（`0.375/card`）** | **A5 领先 `1.4×`** |
| `cold_longctx_hol`（冷长文 ~6K tok） | **`2.967 QPS`（`0.371/card`）** | `1.033 QPS`（`0.258/card`） | **A3 领先 `1.4×`** |
| `multiturn_chat`（多轮持续会话） | **`5.333 QPS`（`0.667/card`）** | `2.067 QPS`（`0.517/card`） | **A3 领先 `1.3×`** |

- **选型含义**：A5（950DT）单卡算力与低延迟响应强，适合短控指令与多图视觉；A3（910C）双 Die/卡合并容量与长上下文持续吞吐占优，适合冷长文与多轮持续会话。
- **跨版配置注意**：不同 A5 Nightly 镜像的 `VLLM_KV_CACHE_LAYOUT` 枚举存在演进差异（旧版 `BLHNC` vs 新版 `LBHNC`），跨版部署须对齐镜像枚举或保持默认自动选择。

2. **`.so` 优先功耗遥测与双 Die / 单 Die 拓扑去重护栏**：
   - 采样优先级：`libdrvdsmi_host.so`（DSMI ioctl）→ `npu-smi info`（布局安全解析）→ `libdcmi.so`（0.1 W C-API，偏差 `>12%` 自动回退 `npu-smi`）；
   - **双 Die 去重 vs 单 Die 防误折半**：通过 `_detect_npu_dies_per_chip()`（`dies / chip_rows`）自动判别物理卡拓扑：
     - **双 Die 卡（910C，`dies_per_chip == 2`）**：对共享整卡封装功耗的 `(even, odd)` Die 对执行去重，与 `npu-smi` 实测比值为 **`1.001×`**；在 `>=32 QPS` 高载下交叉校验自动切 `npu-smi-fallback`，稳定维持 `2.40 kW` 有效读数；
     - **单 Die 卡（950DT，`dies_per_chip == 1`）**：严禁按双 Die 口径折半，实测比值 **`0.9998×`**，杜绝单 Die 卡功耗被误低估 `50%` 导致 `tok/MW` 虚高 `2×`。

---

## 6. 机理五：Benchmark v3 取证卫生原则（反污染、防回绕与截断排雷）

1. **零 byte-0 人工盐（Zero Artificial Salt）**：所有冷长文与热 RAG 语料均直接构建自真实公开数据集（PandaSet / COVESA VSS / NHTSA），严禁在 prompt 头部注入随机盐破坏真实缓存分布或伪造冷命中。
2. **真实段落重排防回绕（`6c9c2d5`）与 PD 跨点 `/reset_prefix_cache` 失效诊断**：
   - **复盘现象**：在 `~16.3K` `cold_longctx_hol`（`1:3` 混跑）压测中，受 64 份文档/120 规格循环回绕与 PD 架构下跨点 `/reset_prefix_cache` 未清空 P 侧 KV 块叠加影响，初测 `4P+12D` 实际运行在 **`68.5%` 块级 APC 复用态**，测出虚高的 `eff 18.83 / ach 19.67 QPS`（`2.354/card`，`SLA 95.8%`，`itl99 35.5ms`）；
   - **根治与真 `0%` APC 锚点**：引入零盐真实段落重排（`6c9c2d5`）+ 逐探针随机种子后，全部 `243/243` 请求确认 `cached_prompt_tokens=0`（真 `0%` APC）；`4P+12D` 实测干净落盘为 **`eff 5.867 QPS`**（`0.733/card`，`in_flight=20`），仍达同口径混部（`2.90 QPS`，`0.363/card`，ITL 毛刺受限）的 **`2.0×`**，且 **`0` 条 `>120ms`**（`itl99 23.5–25.8ms`），瓶颈清晰归位至 P 侧批量冷预填 TTFT（`1544 → 2146ms`，`8.10 QPS` 时 SLA 跌至 `0.8683`）。
3. **短车控 `max_tokens >= 256` 消除假 `75%` 截断**：
   - 在 `1:3` 长短混跑中曾观测到 `trunc=0.75`，逐条取证证实 `16.3K` 长文截断率为 `0%`，全部 `75%` 截断均来自短车控指令 `max_tokens` 设置过紧；放宽短车控 `max_tokens >= 256` 后，`trunc` 稳定归零（`0.00`）。
4. **PD 路由响应字段盲区**：
   - 在 PD 路由模式下，客户端收到的 `usage.cached_prompt_tokens` 可能恒为 `0`（路由未回填该字段，即使 P/D 服务端 APC 实际高达 `85.1% / 99.7%`）；验证缓存真实命中率必须核查引擎侧遥测指标，切勿单凭客户端响应字段误判缓存失效。

---

## 7. 可复用工程自检清单

- [ ] **业务分流**：TTFT 主导多任务混跑选混部 DP + `v5.9`（`400ms` 前缀单飞合并）；严格 `ITL <= 120ms` 重预填直接切 PD 分离，不走缩 `mnbt` 或关 MTP 的负优化弯路。
- [ ] **压测并发上限审计**：当开环吞吐在 `2^n`（`256 / 512`）并发处出现硬平台且 SLA/ITL 未崩时，优先排查压测端 `--max-concurrency` `Semaphore`，而非误归因于路由表或算力天花板。
- [ ] **冷长文防回绕与截断核验**：长文冷测必须启用零盐段落重排 + 引擎侧 KV 命中审计，并确保混跑短指令 `max_tokens >= 256`。
- [ ] **跨代功耗与布局校验**：910C 启用双 Die 去重、950DT 禁用折半，跨镜像检查 `VLLM_KV_CACHE_LAYOUT` 兼容性。
