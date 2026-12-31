---
title: "35B-A3B 多模态 MoE 三硬件（H800 / Ascend 950DT / Ascend 910C）无损视觉基准、ViT Attention、事件单飞亲和路由与 MTP=1（+27.0%）复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, 950, h100]
interconnect: hccs
bottleneck: [queueing, compute, comm]
model_arch: vlm
hardware: "8x NVIDIA H800 / 6x Ascend 950DT (Atlas A5) / 16-Die (8x Card) Ascend 910C (Atlas A3)"
stack: "vLLM 0.35.x / vLLM-Ascend / CANN 9.3.0 / HTTP Lane-Affinity Proxy"
os_env: "Linux / Containerized Serving (zero-interference multi-tenant isolation)"
workload: "35B-A3B Hybrid MoE-VLM, 6-subset AD-6 commercial workload (8 req/physical-card, req=96, rounds=3, discard-first-round, 4x1080P lossless real driving frames)"
outcome: success
status: verified
updated: 2026-12-31
tags: [vlm, moe, 910c, 950, h800, vit-attention, fia, prefix-affinity, lane-isolation, threshold-cliff, ad6, no-gain]
sources:
  - wiki/hardware/ascend-910c.md
  - wiki/hardware/ascend-950.md
---

# 35B-A3B 多模态 MoE 三硬件无损视觉基准、ViT Attention 实测与长短泳道亲和路由复盘

## 背景与优化目标
- 在统一商业多模态车端/云端混合基准（6 子集：`ad_1` 短交互、`ad_2` 长吐字、`ad_3` 4×1080P 无损多路实拍视觉、`ad_4` 长上下文队头阻塞、`ad_5` 热点突刺、`ad_6` 潮汐混合）下，以**每物理卡固定 8 并发**（`req=96`、`rounds=3`、丢弃冷轮、强制轮间全副本 `/reset_prefix_cache`）建立 NVIDIA H800、Ascend 950DT 与 Ascend 910C 三硬件同口径无损基线，并系统定位 910C 的端到端瓶颈与可复现优化边界。
- 严格遵循无损红线：禁止通过降分辨率/缩减 ViT token 数换分，禁止跳过轮间全副本前缀缓存重置。

## 三硬件同口径无损基线（均 `confidence=high, errors=0`）

| 平台（并发口径） | 综合分 | `ad_1` 短交互 | `ad_2` 长吐字 | `ad_3` 4×1080P 视觉 | `ad_4` 长文 HOL | `ad_5` 热点突刺 | `ad_6` 潮汐混合 | 备注 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| NVIDIA H800（8 卡 `c=64`） | **67.88** | 92.47 (`6.64/卡`) | 89.46 (`6.5ms`) | 22.29 (`13.9%`, `2.50s`) | 83.59 (`91.7%`) | 84.94 (`99.3%`) | 66.85 (`69.3%`) | 物理能效 `2.48–2.64M tok/MW` |
| Ascend 950DT（6 卡 `c=48`） | **53.71** | 91.59 (`3.74/卡`) | 88.52 (`12.4ms`) | 1.86 (`1.7%`, `4.93s`) | 74.48 (`81.6%`) | 59.83 (`67.7%`) | 45.21 (`47.7%`) | `ad_1` 达 910C 的 `4.0×` |
| Ascend 910C（16 Die=8 卡 `c=64`） | **39.30** | 81.97 (`0.95/卡`) | 77.31 (`23.6ms`) | 0.00 (`0.0%`, `4.99s`) | 45.21 (`54.9%`) | 31.90 (`40.3%`) | 36.33 (`43.6%`) | 主拓扑 `DP16×TP1` |

## 瓶颈诊断证据
- **无损 4×1080P 视觉物理墙（`ad_3`）**：单张 1080P 图像经 ViT 产生 `8,160` patches，4 路共 `32,640` patches（`8,198` LLM tokens）。910C 上单条冷请求即使在 `c=1` 下 `TP1` 需 `1.46 s`、`TP2` 需 `1.05 s`、`TP4` 仍需 `0.92 s`，均超过 `800 ms` TTFT SLA；连 8×H800 在 `c=64` 下也仅达 `13.9%`（`2.50 s`），证明无损 4×1080P 在 `800 ms` 门槛下属于算力与排队结构墙。
- **ViT Encoder 算子剖析（`mm_encoder_attention.py`，4×27=108 次调用占 `1,543 ms / 33.3%`）**：`head_size=72, TND` 形态下，现有 `npu_fused_infer_attention_score + pad→128`（`14.26 ms`）实测已为 910C 最快实现，且跨请求合批 `32,768`（`14.03 ms`）与 `4×8,192`（`14.27 ms`）几乎无差（Cube 已饱和）。
- **混合长短上下文队头阻塞与门槛凸性（`ad_4` / `ad_5`）**：默认轮询将 16–24K 长文均匀泼洒到 16 个副本，既破坏前缀缓存（APC）命中，又污染全部副本导致 800ms 短指令被长预填充拖死；而将短请求改为 `least-loaded` 时，在 `ad_5` 均值位于 `1.0–1.3 s`（略高于 `800 ms` 门槛）的过载区间内，均匀分摊反而让所有副本集体落在门槛之上，导致 SLA 通过率由 `40.3%` 暴跌至 `21.2%`。

## 分步消融与收益记录（910C 16-Die `DP16×TP1`, `c=64`, 全量 `2,016` 请求 `0` 错）

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏参数/思路） | 综合分 | 关键子集变化 | 副作用 | 结论 |
| :--- | :--- | :--- | :--- | ---: | :--- | :--- | :--- |
| Step 0 | Stock RR Baseline | 基线 | `DP16×TP1` + 标准轮询代理（`backlog=1024`, 流式 `read1`） | 39.30 | `ad_4 54.9% / 4.53`, `ad_5 40.3% / 3.85`, `ad_6 43.6% / 2.99` | 无 | 基线 |
| Step 1 | 长前缀亲和集中 + 短泳道隔离 + 短请求 `least-loaded`（L3） | `联合改动` | `long_chars=30000`, `long_per_die=8`, 短请求优先避开在飞长请求副本后走 `least-loaded` | 43.02 (`+3.72`) | `ad_4` 跃至 **`94.8% / 9.59` (`2.12×`, spread `1.37%`)**；但 `ad_5` 跌至 `21.2% / 1.94` | 过载门槛区 `ad_5` 掉点 | 拆解定位 `ad_5` 根因 |
| Step 2 | 长前缀亲和集中 + 干净短泳道 RR（`lane_affinity_rr`, L3） | `单变量`（仅改短泳道由 `least-loaded`→RR） | 保持长前缀亲和与短泳道隔离不变，干净短泳道改回 Round-Robin | 45.81 (`+6.51` / `+16.6%`) | **`ad_4 94.8% / 9.47` (`2.09×`, spread `1.13%`)**、`ad_5` 恢复 `37.9% / 3.71`、`ad_6` 升至 `46.2% / 2.81` | `0` 错、`confidence=high` | 保留 |
| Step 3 | 叠加固定 350ms 前缀单飞（`v5.7`, L3） | `单变量` | 新前缀第 1 条为 Leader 立即下发，同前缀 Follower 挂起 350ms 后落同副本吃 APC | 49.72 (`+10.42`) | `ad_5` 跃至 `70.5% / 6.56`（`1.77×`，贴近 24 租户理论极限 75%），但轮间 spread `24.3%`（`medium`） | 350ms 过期后遗忘 `PREFIX_MAP` 致后到请求二次打冷 | 升级为事件驱动+粘性 |
| Step 4 | **叠加 `MTP=1` + 事件驱动首字唤醒单飞 + 已热前缀粘性（`v5.9`, 400ms 兜底, `gpu-mem 0.95`, L2+L3）** | `联合改动`（单 Die 冒烟先证 `MTP=1` TPOT `-30%~-34%` / 聚合 `+36%~+50%`） | Leader 首 SSE chunk 立即 `Event.set()` 唤醒 Follower；`>=1000` 字符已热前缀在 `inflight < 6` 时 `0ms` 直奔热副本；`/reset_prefix_cache` 清空状态 | **49.91 (`+10.61` / `+27.0%`)** | **`ad_1 20.84 (+38%)`**、**`ad_2 5.97 (+43%)`**、**`ad_4 94.4% / 11.26 (2.49×)`**、`ad_5 61.5% / 5.02`（spread 压至 **`9.03%`**）、**`ad_6 50.7% / 3.83`** | `0` 错、全 6 子集 spread `1.29%–9.03%`、**`confidence=high`** | **定档保留（opt-in 沉淀）** |

> **跨硬件 A5（6×Ascend 950DT, `c=48`, `errors=0`）复核**：`ad_4+ad_5` 两子集呈现严格单调跃升 `RR 57.77 (C) → v5.6 64.96 (C) → v5.7 80.64 (A)`（`ad_4 60.8%→92.0% / 12.71`，`ad_5 63.9%→85.1% / 11.05`）；完整 6 子集叠加 `MTP=1` 由基线 `53.71 (D, high)` 升至 **`56.0–56.1 (C, medium)`**（`ad_2 +22%`、`ad_4 95.1% / 15.77`、`ad_6 +15%`，因 6 卡拓扑下 `ad_5` 轮间方差 `21.7%–24.0%` 标注 `medium`）。

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| 910C ViT Attention 去 pad（原生 `head_size=72`）或 `pad→80` / 换 `npu_fusion_attention` | `no-gain` | `14.26 ms` → `21.15 ms` (`+48.3%`) / `21.40 ms` / `16.36 ms` (`+14.7%`) | 910C `npu_fused_infer_attention_score + pad→128` 完美契合分形对齐，已是最优路径 | `[ascend-910c.md](../wiki/hardware/ascend-910c.md)` |
| 910C `DP8×TP2` / `DP4×TP4` 换视觉低延迟 | `failed` | 全卷 `39.30 → 36.47` (`-2.83`)，`ad_1` TPOT95 `25.6 → 26.4 ms`；`TP4` `c=1` 仍 `0.92 s > 800 ms` | 跨 Die AllReduce 吞噬小并发解码收益且无法将 4×1080P 压进 `800 ms` | `[ascend-910c.md](../wiki/hardware/ascend-910c.md)` |
| 视觉预填充调大 `max-num-batched-tokens=32768`（对比 `16384`） | `no-gain` | `c=1: 1.41s vs 1.43s`，`c=4: 4.80s vs 4.9–5.3s` | 视觉预填充已算力饱和，增大 batch token 上限无收益且增加混合场景排队风险 | `[ascend-910c.md](../wiki/hardware/ascend-910c.md)` |
| 短泳道过载区采用 `least-loaded` 均衡 | `reverted` | `ad_5` SLA `40.3% → 21.2%`（`-19.1pp`） | 当平均负载略高于 SLA 门槛时，均匀分摊使全部请求集体超时；RR 的方差让低载副本稳定过线（门槛凸性律） | 本案例已单变量证伪 |
| 代理未全副本扇出 `/reset_prefix_cache`（仅重置 1/16） | `failed`（测量失真） | 虚高假分 `58.38`（实测修正后 `43.02 / 45.81`） | 跨轮次前缀泄漏制造伪高命中；已强制代理全副本并行扇出并校验非 200 返回 `502` | 已反哺压测门禁与代理实现 |
| 固定定时单飞窗口（`350ms`）过期后遗忘 `PREFIX_MAP` | `partial`（高方差） | `ad_5` spread `24.3%`（`medium`） | 固定睡眠在 Leader 快时白等、慢时提前撞冷，且窗口过期后将同热点租户后到请求重新打散到冷副本；改为事件首字节唤醒 + 已热前缀粘性后 spread 降至 `6.31%–9.03%`（`high`） | 已反哺事件驱动单飞代理 |
| 调低 `--gpu-memory-utilization`（`0.95 → 0.92`） | `no-gain` | A3 `49.91 (high) → 49.68 (medium)`（`ad_6` spread 升至 `16.9%`）；A5 `56.1 → 56.02` | 减少可用 KV 反而放大潮汐场景轮间波动，定档保持 `0.95` | 本案例已单变量证伪 |
| **910C 16-Die & 950DT 6-Card `Mooncake/DEVICE_URMA` PD 分离（含双向潮汐）对比同构混部 `v5.9`** | `no-gain`（场景边界） | 910C：`10P+6D` `46.28` / `8P+2B+6D` `33.91` / `12P+4D` 双向 `35.71` 均低于混部 **`49.91 (high)`**；950DT：`4P+2D` `48.26` 低于混部 **`56.02 (C)`**（虽 `TPOT95` 压到 `10.0–10.9ms`） | **KV 直传本身非瓶颈**（910C 1,927 次 `p50=2.18ms / p99=96ms`）；根因是中并发预填/TTFT 主导负载（`8 req/card`、长文+预填潮汐）下，固定切出 25–37% 卡专做解码形成零和博弈（`10P+6D` 虽在 `ad_4` 以 `98.3%` 反超混部，但 `ad_6` 饿死掉 20 点；扩到 `12P+4D` 抬 `ad_6` `+8.5` 却让 4D 解码拥堵打穿 `ad_4/ad_5`）；**PD 分离的主场是高并发解码/严格 ITL 负载（如 `c=96–128`），而非中并发预填主导混合负载** | `[ascend-910c.md](../wiki/hardware/ascend-910c.md)` |

## 提炼的可复用规律与反哺清单
- **正向可复用规律**：
  1. **长前缀亲和集中 + 干净短泳道 RR + 事件驱动前缀单飞与已热粘性（`lane_affinity_rr` + `--prefix-coalesce-ms 400`）**：长文集中吃满 APC（`ad_4 54.9%→94.4%`），短请求避开长预填充副本走 RR 并在新前缀首次到达时由 Leader 首 SSE chunk 触发 `Event.set()` 秒级唤醒 Follower，预热完成后对 `>=1000` 字符热点前缀在 `inflight < 6` 内保持 `0ms` 粘性直达（`ad_5` 跃升且 spread 由 `24.3%` 压至 `9.03%`，跨 A3/A5 双平台成立）。
  2. **在线 Profile → `MTP=1` 闭环**：在 910C 算力饱和态（`aicore=100%`）叠加 `MTP=1` 投机解码，单 Die TPOT 降 `-30%~-34%`、聚合增 `+36%~+50%`，整网 16-Die `ad_1 +38%` / `ad_2 +43%` / `ad_4` Goodput 达基线 `2.49×`，综合分定档 **`49.91 (high)`**（`+27.0%`）。
  3. **多模态大请求免全量 JSON 解析键提取**：对超过 `256 KiB` 的多图 base64 请求体直接做固定切片 SHA-1 哈希分类为长请求，避免 Python GIL 下高并发全量 `json.loads` 阻塞代理。
- **边界校准与反例**：
  - **PD 分离 vs 同构混部的负载分水岭律**：高并发解码/严格 ITL 主导负载（`c=96–128`）选 `PD 分离 + 自动潮汐`；中并发预填/TTFT 主导混合负载（`8 req/card`）选 `同构混部 + MTP=1 + lane_affinity_rr + 事件驱动单飞与粘性`；
  - **PD 工程两项必避坑**：① Decode 启用 `MTP=1` 配 `MooncakeConnectorV2` 时，Prefill 侧也必须同时传 `--speculative-config '{"method":"mtp","num_speculative_tokens":1}'`（配合 `VLLM_ASCEND_PREFILL_MTP_KV_ONLY=1`），否则因 KV 层元数据缺失 `mtp.layers.*` 拒收；② 950DT `MooncakeConnectorV2 TP1` 默认 NHD 会报 `requires exactly one KV head per TP rank`，必须显式设 `VLLM_KV_CACHE_LAYOUT=BLHNC`，且起服后须跑 16 条顺序冷建链探针将首次 URMA Jetty 46s 尖刺压至 `~193ms`；
  - 910C 上 ViT `head_size=72` 勿再尝试去 `pad→128` 或回退 `npu_fusion_attention`；主服务拓扑继续锁定 `DP16×TP1` 而非 `DP8×TP2`；
  - 950DT（Atlas A5）容器运行无 `/dev/devmm_svm` 且需 `--privileged`（规避 `507033`），非交互 SSH 会话下 `nohup setsid` 无法保活，长跑须用独立容器或 `tmux`。
