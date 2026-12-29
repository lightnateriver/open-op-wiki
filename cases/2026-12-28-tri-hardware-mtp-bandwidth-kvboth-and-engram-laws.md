---
title: "三硬件 PD 弹性重绑铁律、MTP×HBM 带宽拐点、MBT=8192 与 Engram/ViT/#28749 消融实证复盘"
domain: inference
granularity: L4
accelerator: [gpu, npu]
chip: [h100, 910c, 950]
interconnect: [nvlink, hccs, roce]
bottleneck: [queueing, compute, memory-bw, memory-cap, launch-bound]
model_arch: [moe, vlm]
hardware: "NVIDIA 8×H800 (141GB NVLink) / Atlas A3 (8-Card 16×910C 64GB) / Atlas A5 (8×950DT 96GB)"
stack: "vLLM 0.36.0 / vLLM-Ascend (v0.36.0) / NixlConnector / MooncakeConnectorV2 / MemFabric / Rust SR-BRing Router"
os_env: "Linux x86_64 & aarch64"
workload: "35B-A3B Hybrid GDN/QSA MoE VLM · CC-Bench v2.1 (7-scenario online & 8-scenario archive, 3–6 rounds, c=64/96/112)"
outcome: partial
status: verified
updated: 2026-12-29
tags: [pd-disaggregation, kv-both, full-decode-only, elastic-flap, mtp, hbm-bandwidth, mbt-6400, mbt-8192, engram-offload, vit-5bucket, vit-3bucket, static-kernel-507015, aicpu-fallback, gdn-prefill-checkpoint, pure-p, tidal-inverted-u, cold-rebind-prefill, swing-count, min-d-prefill-floor, sort-free-partition, drain-502-keepalive, dispatch-bound-bubble, moe-quant-reuse, ple-prepack, dynamic-mtp-aclgraph, h800, ascend-910c, ascend-950]
sources: []
---

# 三硬件 PD 弹性重绑铁律、MTP×HBM 带宽拐点、MBT=8192 与 Engram/ViT/#28749 消融实证复盘

## 1. 核心实证矩阵（全部经 `cc_scorecard.py` 独立复算，严格同机单变量对照）

### 1.1 NVIDIA 8×H800（141GB, `3.35 TB/s`）：`kv_both` 铁律、反应式抖振、`MTP=0 × mnbt` 交互与 `c=64` 封板
| 试验臂 | 配置变更（均 `5P+3D` 或 `4P+4D` `NixlConnector`） | 7 场景 | 8 场景 | `conf` | 错 | 关键分项与物理结论 |
| :--- | :--- | ---: | ---: | :---: | ---: | :--- |
| **H1 冷起峰值** (`c=64`) | 单臂全新冷起 `5P+3D` + `MTP=2`（vs 连跑第 3 臂暖机遗迹 `77.99 B`） | **83.38 A** | **83.35 A** | `low` | `0` | 证伪编码器缓存抖动（命中 `98.3–99.0%`）；揭示多臂连跑退化 `+5.4` 分，确立单臂冷起隔离口径 |
| **H2 引擎不对称** (`c=96`) | `4P+4D` 弹性重绑，P 卡 `--enforce-eager` + D 卡 `FULL_DECODE_ONLY` | 70.56 B | 69.41 C | `low` | `0` | Eager P 卡进 D 池后 r3 TPOT95 从 `5–17ms` 飙至 `~35ms`（GPU `43–53°C`/满频/NIXL 0 错排除硬件问题） |
| **H2 静态对照** (`c=96`) | 同配 `4P+4D`，`0` 重绑 | 75.37 B | 74.17 B | `medium` | `0` | r1→r3 TPOT 全稳（`tidal 8.3→6.5ms`），锁定问题为编译配置不对称 |
| **H2v2 反应式低阻尼** (`c=96`) | 全 8 卡统一 `FULL_DECODE_ONLY` + 外置 `1s tick / confirm=2 / cd=6s` | 70.04 B | 68.24 C | `low` | `1` | `~35ms` 退化 100% 消失（TPOT 全稳 `5–6ms`），但 29 次重绑每 `~8s` 振荡致 `tidal 14.3s` + drain 竞态错 |
| **H2v3 反应式强阻尼** (`c=96`) | `5P+3D` 全 `FULL_DECODE_ONLY` + `confirm=5 / cd=30s`（`MTP=2` 基线） | 77.35 B | 76.11 B | `medium` | `0` | `0` 次重绑等效静态；`tidal 46.2%`（`TPOT 9.24ms`），确立 8 卡 Prefill 算力物理边界 |
| **H3 `MTP=0`** (`c=96`) | `5P+3D` 全 `FULL_DECODE_ONLY` + **整体省略 `--speculative-config`**（`mnbt=8192`） | **78.49 B** | **77.05 B** | `medium` | `2` | 省 P 侧草稿税：`tidal 46.2% → 59.4% (+13.2pp)`，TPOT `9.24 → 13.93ms` 仍远低于 `25ms` 红线 |
| **H3 `mnbt=16384/32768`** (`c=96`) | `MTP=2` 调大 `mnbt=16384` / `32768` | 77.15 / 76.17 | 75.96 / 74.53 | `high`/`med` | `0` | `MTP=2` 下 `16384` 对 `tidal` 微益（`49.8%`），`32768` 过冲反降（`43.9%`）；但叠加 `MTP=0` 时 `16384` 因 chunk 头阻反降至 `76.37 B`（`tidal 54.6%`） |
| **H800 收官封板** (`c=64`) | 静态 `5P+3D` 全 `kv_both` `FULL_DECODE_ONLY` + **`MTP=0 + mnbt=8192 + AUTO_SJF`** | **79.90 B** | **78.69 B** | **`high`** | **`0`** | 首个 **`conf=high / 0 错`** 封板锚点；`tidal 70.1%`（TTFT95 `3643ms` / TPOT95 `12.6ms`），`mixed 100%`，`hotspot 79.7%`，r3 GPU 全健康 |
| **H800 统一预热** (`c=64`, `mm_warm=2`) | 静态 `5P+3D` `NixlConnector` **`image-first` + `MTP=0` + `MM_WARMUP_PER_PREFILL=2`**（15 帧 `1.49s` 预热清 APC） | **79.88 B** | **78.51 B** | **`high`** | **`0`** | **全 8/8 子集 `conf=high`**，与双代昇腾进入统一生产预热主榜；`adv_mm 64.27 C (sp=7.9%)`，`longctx_rag` 峰值 P 池 MFU `40.79%`，为智驾多模态 1:1 物理卡对齐基线 |

> **起服坑记录**：禁用 MTP 时若显式设 `num_speculative_tokens=0` 会触发 vLLM pydantic `gt=0` 校验失败，必须整体省略 `--speculative-config`。

### 1.2 Atlas A3 真 8 卡 16-Die（`910C 64GB`, `1.60 TB/s`, `12P+4D SWING=6 @ c=96`, 全 `4,896 reqs / 0 err`）
| 试验臂 | 单变量变更 | 7 场景 (Die / Card) | 8 场景 (Die) | `basic_short` | `adv_mm` | `hotspot` | `mixed` | `tidal` | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S48A** | 升级 TextGR 启动自标定 `R*`（`#28171`） | 65.66 C / 69.53 C | 63.43 C | 83.3% | 82.8% | 41.3% | 87.8% | 46.8% | 0 退化验证；3/16 引擎 `18–21ms` 完成 4 桶扫描（`R=2048` 较 Stock `-40%..-49%`），13/16 因 16 进程冷启墙钟超 `100ms` 回退 `2048`（建议改设备 Event 计时） |
| **S48B** | `fanout=0.25/slack=2` + `lane_iso=4096/SLOTS=2` | 64.58 C / 68.46 C | 62.56 C | 82.3% | 77.8% | 41.0% | 86.8% | 44.4% | 负例（`-1.08`）：硬双槽挤占 12P 致 `mixed TTFT95 2195→3905ms`，过早 fanout 损 `mm -5.0pp` |
| **S48C** | 单变量 **`PREFILL_MBT=16384`** (`conf=medium`) | 60.88 C / 64.70 C | 59.25 C | 83.3% | 83.9% | 41.0% | **60.6%** | 39.0% | 强负例（`-4.78`）：严重 chunk 头阻致 `mixed -27.2pp`、`hotspot TPOT +5.87ms`，**永久锁定 `PREFILL_MBT=8192`** |
| **S49A** | **`v0.36.0` + 3 桶 ViT CG `[1024,4096,8192]` + Prefill 解耦 + `MTP=2`** | 66.17 C / 70.08 B | 63.80 C | 85.2% | 79.3% | 46.0% | 88.2% | 48.4% | `v0.36.0` 起点基座（单卡首破 `B` 级 `70.08`） |
| **S49D（已作废混淆）** | 早期 `MTP=1` 试跑（**事后核查漏传 6 项 S49A 环境变量，非公平单变量**） | 62.79 C / 66.67 C | 60.91 C | 95.3% | 64.8% | 44.6% | 80.7% | 38.7% | **已由同配 `S50D/S50E/S51A/S51B` 修正**：漏传 Auto-SJF/TPOT_DONOR 等致中重载偏低，确立预设+有效环境指纹落盘铁律 |
| **S49B** | 基于 S49A 单变量 **`DISABLE_MTP=1` (`MTP=0`)** | 57.66 C / 61.23 C | 56.33 C | **98.4%** | **3.3%** | **50.2%** | 89.9% | 47.3% | 强负例（`-8.51`）：虽降 P 侧 TTFT，但 **TPOT95 飙至 `29.1–33.6ms` 踩穿 `25ms` 多模态红线** |
| **S49C** | 基于 S49A 单变量 **`ENGRAM_CPU_OFFLOAD=false`** | 64.58 C / 68.49 C | 62.49 C | 88.4% | 82.6% | 46.9% | **79.3%** | **42.5%** | 负例（`-1.59`）：64GB 卡 KV 池缩水触发重 KV 抢占驱逐（`mixed -8.9pp`、`tidal -5.9pp`），锁定 **`ENGRAM_CPU_OFFLOAD=true`** |
| **S50A vs S50B** | 同配单变量对比 **`#26755 state_v_first=False`**（`S50A` 开 vs `S50B` 关） | 62.51 vs 63.06 C | 60.63 vs 61.21 | 84.5 vs 88.0% | 72.9 vs 70.7% | 44.3 vs 47.0% | 79.9 vs 79.3% | 36.7 vs 38.8% | **跨代核函数反转实证（`-0.55` 分）**：A5 (`arch35`) `-31.9%` 在 A3 (`arch22`) 长 Prefill 反为负收益，须经 `HardwareProfile` 分代管控 |
| **S50C** | **100% 精确 S49A 环境 + 纯 `PureMtpOpt`（`KVOnly + W8A8LMH`, `MTP=2`）** (`conf=medium`) | **66.99 C / 70.88 B** | **64.61 C** | 85.8% | **90.8%** | 47.0% | 86.3% | 46.6% | **`+0.82` 首个高分 `medium`**：`adv_multimodal +11.5pp`、`hotspot TTFT -485ms`（`4956→4471ms`） |
| **S50D** | **`PRESET=s49a_champion` + `PureMtpOpt` + 公平 `SPECULATIVE_TOKENS=1` (`MTP=1`)** | **67.59 C / 71.46 B** | **65.07 C** | 92.2% | **97.6%** | 47.2% | 84.4% | 45.8% | **`+0.60` 推翻旧 S49D 误判**：`adv_multimodal 97.6% (786ms)`，确立 A3 同配 `MTP=1 > MTP=2 > MTP=0` |
| **S50E** | `S50D` R2 + **TextGR 设备 Event 自标定（`16/16` 零误回退）** (`conf=medium`) | **67.61 C / 71.47 B** | **65.14 C** | 90.3% | **95.8%** | 46.7% | **88.9%** | 43.6% | **复现误差仅 `0.02`**；16 引擎 **`16/16` 在 `8.5–10.6ms device` 一致选 `R*=1024`**（消除 S48A `13/16` 误回退） |
| **S51A** | **`2026-12-28` 主线镜像（`3f26482b`, `#28881` + `#27719`）+ `S50E` 冠军栈** (`conf=medium`) | **67.58 C / 71.48 B** | **65.17 C** | 90.1% | 90.8% | **47.9%** | 88.2% | **46.4%** | `Tput 44.67 / Eff 70.30` 双新高；`#28881` 压降 `hotspot sp=2.0%`、`mixed sp=2.4%`（降抖 7–15×） |
| **S51B / 6 轮封板** | `3f26482b` 热缓存 R2（**`S51A+S51B` 6 轮 `9,792 req / 0 err`**） | **67.69 C (6r 67.64) / 71.57 B** | **65.27 C (6r 65.22)** | **92.7%** | 92.4% (`r3 100%`) | 46.9% | **88.4%** | 46.0% | Wave-5 基线：7/8 非多模态子集 **`spread <= 6.9%`**（`conf=high` 级稳态） |
| **S52B** | `#25863` L3 冒烟 + 单变量 `tpot_donor=0.68`（vs `0.55`）(`conf=medium`) | 67.22 C / 71.09 B | 64.81 C | 90.4% | 89.2% | 46.5% | 87.2% | 45.1% | 0 错通过 `#25863` 冒烟；`tpot_donor=0.68` 较 `0.55` 略降 `-0.47`，锁死 `0.55` 峰顶 |
| **S53A** | **Wave-6 AI_CPU→AI Core**（`qsa_meta.py` Triton + `torch.where` 替 `masked_fill_`）(`conf=medium`) | **68.17 C / 72.05 B** | **65.67 C** | 91.5% | **97.2%** (`86.72 A`) | 48.1% | 87.6% | 47.6% | **消除两类 AI_CPU 隐蔽回退（0 calls）**：`adv_multimodal +3.44 / sp 34.8%→5.3%`、`max_sp=18.0%` |
| **S53B / S53C (6r)** | `S53A` + **`gdn_internal_prefill_checkpoints=1`**（全 12 张 P+`kv_both` 开启） | 68.00 / 67.48 C (6r 67.74) | 65.60 / 65.13 C (6r 65.37) | 92.2% | 77.7 / 76.3% (`sp 35–55%`) | 49.3% | 89.1% | **58.1% (`53.00`)** | 潮汐暴涨 `+5.7~8.8`、混跑 TTFT95 `-248~-331ms`，但实锤 `kv_both` 开 `gdn_ckpt` 致多模态 `TPOT95 19.1→23.4ms` 抖动 |
| **S54A / S54B (6r)** | **Wave-7 `gdn_internal_prefill_checkpoints=pure_p`（仅纯 P 卡 `p0..p5` 开，`b0..b5` 关）**(`conf=medium`) | **68.82 / 69.31 C (6r 69.06) / 73.24 B** | **66.30 / 66.73 C (6r 66.51)** | **92.2%** | **91.6%** (`sp 9.0%`) | **50.2%** | **90.3%** | **52.2% (`50.06`)** | **`pure_p` 解耦双破纪录（双 `medium`, `max_sp=16.4%`）**：稳拿潮汐/混跑/热点全部正收益且彻底消除 `kv_both` 多模态抖动 |
| **S55A** | `HardwareProfile` `vfirst=0` 零回归验核（`SWING=6`, `pure_p`） | 68.76 C / 72.68 B | 66.23 C | **95.5%** (`81.85 A`) | 88.5% | 49.1% | **91.1%** (`78.09 B`) | 50.2% | 验证 `HardwareProfile` 跨代开关零回归，创 `short_chat 81.85 A` / `mixed 78.09 B` |
| **S55B / S56A (6r)** | **`+ gdn_attn_builder` 免排序分区（`vllm-ascend#29137`）**（R1 `68.93 C med` / R2 `68.50 C` / 6r `68.72 C`） | 68.93 / 68.50 C (6r 68.72) | 66.44 / 66.01 C (6r 66.22) | 94.1 / 95.5% | 90.8 / 89.2% | 49.1 / 47.9% | 88.0 / 88.4% | 53.7 / 52.1% | 单变量净增 **`+0.17`**（`S55B` vs `S55A`），创 `batch_decode 80.89 A` / `code_agent 48.18` |
| **S56B** | 单变量 **`SWING_COUNT=6 → 3`（释放 `9 纯 P + 3 B + 4 D`）** | 68.89 C / 72.81 B | 66.33 C | 95.1% | 85.9% | 47.6% | 89.4% | **57.2% (`52.44 D`)** | 释放 3 张纯 P 卡获 `pure_p gdn_ckpt` + `PureMtpOpt` + `+1.53 GiB` KV，`tidal +3.74`（`+11.8% QPS`） |
| **S57A / S57B (新 6r 总冠)** | 单变量 **`SWING_COUNT=2`（`10 纯 P + 2 B + 4 D`）**（R1 `69.36 C med` / R2 **`69.69 C`** / 6r **`69.53 C`**） | **69.36 / 69.69 C (6r 69.53) / 73.66 B** | **66.81 / 67.13 C (6r 66.97)** | **95.5 / 94.1%** | 86.8 / 81.1% | **50.7 / 51.4%** | **85.9 / 91.0%** | **59.8 / 61.2% (`55.38 C`!)** | **`SWING=6→3→2` 单调 `+0.81` 刷新全系纪录！** `S57B` 8s 首破 `67+`、`tidal` 首升 C 级（`+6.68`, `QPS +22.3%`），全 48 轮 `TPOT95 <= 24.69ms` 零副作用 |
| **S58A（倒 U 右支证伪）** | 单变量 **`SWING_COUNT=1`（`11 纯 P + 1 B + 4 D`）** | 68.93 C / 72.95 B | 66.41 C | 93.6% | 82.3% | 51.2% | 85.2% | **62.5% (`56.26 C`)** | **闭合 4 点倒 U 锁死 `SWING=2` 峰顶（`-0.76` vs `S57B`）**：仅余 1 卡摆动使 `tidal` 微升 `+0.88` 但 `high_mixed` 回撤 `-5.8pp`，证实 `SWING=6→3→2→1` 严格倒 U |
| **S58C / S59A (6r 69.58)** | **`ViT-5B [256,512,1024,4096,8192]`** 小分辨率视觉桶（R2 `69.72 C med` / R3 `69.44 C` / 6r `69.58 C`） | **69.72 / 69.44 C (6r 69.58) / 73.66 B** | **67.14 / 66.90 C (6r 67.02)** | 94.6 / 96.0% | **91.7 / 94.3% (`82.59–84.31 A`, 6r `83.45 A`)** | 49.1 / 48.8% | 88.0 / 82.8% | 59.3 / 60.3% | **消除 `320×180` 240-patch `4.27×` padding 浪费**：`adv_mm` 暴涨 **`+6~+7` 分**（`77.37 → 83.45–84.31 A`），无损刷新 6r 均值 |
| **S59B（首个全 8 `conf=high`）** | `SortFreeZeroCopy (ecca139fd5)` + `ViT-5B`（`PREFILL_MBT=8192`） | **69.33 C / 73.28 B** | **66.80 C** | 95.5% | 87.7% (`sp 4.7%`) | 48.8% | 88.4% | 58.5% | **首次解锁 A3 16-Die 全 8 子集 `conf=high`（`max_sp=11.03%`）**，确立 `MBT=8192` 高置信锚点 |
| **S60A（MBT 上界反例）** | 单变量 **`PREFILL_MBT=16384`**（基于 `S59B`） | 62.99 C / 66.83 C | 61.24 C | 96.5% | 91.1% | 46.7% | **59.2% (`55.84 C`)** | **38.7% (`38.47 D`)** | **16K 强负例（`-6.34` vs `8192` / `-6.92` vs `6400`）**：触发 `~1.5s` 车队效应与 chunk 头阻 |
| **S60B（MBT 左支）** | 单变量 **`PREFILL_MBT=5120`**（`conf=medium`） | 69.42 C / 73.35 B | 66.94 C | 95.3% | 89.4% | 51.4% | 89.4% | 53.4% | `maxTPOT95=22.15 ms` 全系最低，但切块偏细略损潮汐与长文吞吐（`< 6400` `-0.49`） |
| **S61A（全系新王 `#1!`）** | 单变量 **`PREFILL_MBT=6400`（`10×640` 块对齐）**（`conf=medium`） | **69.91 C / 73.84 B** | **67.40 C** | **97.2% (`82.96 A`)** | **90.8% (`82.22 A`)** | **51.6%** | **90.8% (`77.96 B`, `sp 4.6%`)** | 54.5% (`50.40 D`) | **闭合 A3 `PREFILL_MBT` 四点倒 U 峰顶（`5120 < 6400 > 8192 >> 16384`）**：`10×640` 零 Mamba 截断浪费，7s/8s 均创 A3 16-Die 历史新高，`longctx_rag TTFT95 1600.1 ms` |
| **S61B（`#29137` CPU 单次 H2D）** | **`vllm-ascend#29137` CPU 侧免排序单次 H2D（`6feade1e48`）** + `PREFILL_MBT=6400`（`conf=medium`） | **69.68 C / 73.61 B** | **67.19 C** | 93.4% | 89.9% (`81.63 A`) | 50.3% | **90.8% (`77.95 B`)** | **56.1% (`51.57 D`, `+1.17`)** | **跨代免排序终版 4,896 req 0 错验核**：`maxTPOT95 -0.42 ms`（`23.45→23.03 ms`）、`tidal +1.17`，`batch_decode`/`longctx_rag` 双达 `100.0% SLA` |
| **S62A（统一预热基线）** | `S61B` + **`MM_WARMUP_PER_PREFILL=2`**（36 帧 `2.67s` 预热清 APC，`conf=medium`） | 69.59 C / 72.66 B | 67.05 C | 94.3% | 84.7% (`77.71 B`) | 51.0% | 89.2% | 55.2% | 统一生产预热新队列基线（首帧 `1868.9 → 205.8 ms`，零冷刺） |
| **S62B（`QUANT_REUSE=1` + MME 无损）** | `S62A` + 单变量 **`VLLM_ASCEND_MOE_SHARED_ROUTED_QUANT_REUSE=1`** | **69.92 C / 72.99 B** | **67.34 C** | 96.4% | 91.0% (`82.32 A`) | 51.4% | 89.9% | 54.1% | **统一预热主榜 A3 #1（`+0.33`）+ 降整池功耗**；`S63` 全量 2,374 题 **MME `2166.61`（0 错，稳守 G0 `±2σ` 无损带 `[2162.5, 2209.9]`）** |
| **S63A / S63B（`idle_home=12` vs `11`）** | `S62B` + 路由空闲稳态回拉 **`idle_home_p=12/1`**（`S63A`）vs **`11/1`**（`S63B`） | 69.39 / **69.79 C** | 66.90 / **67.34 C** | 94.4 / 96.2% | 81.9 / **92.0% (`83.05 A high`)** | 51.0 / 51.4% | 90.1 / 91.0% | 54.6 / 53.6% | **`idle_home=12` 过激回拉伤多模态（`-0.53`），调松至 `idle_home=11`（`S63B`）8s `67.34` 并列 #1、7/8 子集 `conf=high`、`adv_mm 83.05 A high`** |

### 1.3 Atlas A5 8-Die（`950DT 96GB`, `v0.36.0`, `4P+4D SWING=3 @ c=112`, 全 `5,712–11,424 reqs / 0 err`）
| 试验臂 | 单变量配置 | 7 场景 | 8 场景 | SLA | Tput | Eff | 核心分项与物理结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **S21a+S27 (6 轮)** | 无 ViT CG, `MTP=2`（`S27` 单臂 `75.20 B conf=medium`） | **75.74 B** | **73.73 B** | 78.94 | 73.07 | 67.41 | 通用默认 `medium` 基线（跨臂极差 `0.3%–5.7%`） |
| **S28+S29 (6 轮)** | 3 桶 ViT CG `[1024,4096,8192]` + Prefill 解耦, `MTP=2` | 75.07 B | 72.97 B | 78.13 | 72.33 | 67.30 | `adv_multimodal +2.7pp`（`90.7→93.4%`），但 `hotspot -7.1pp` |
| **S30** | 3 桶 ViT CG + 解耦, **`DISABLE_MTP=1` (`MTP=0`)** | 75.32 B | 72.33 B | **80.52** | 69.91 | 63.52 | **`SLA 80.52` 历史最高**、`adv_multimodal 100.0% (sp=0.5%)`、`TPOT95 14.4–17.1ms`（未踩穿 `25ms` 墙） |
| **S31（冠军）** | 3 桶 ViT CG + 解耦, **`SPECULATIVE_TOKENS=1` (`MTP=1`)** | **76.00 B** | **73.01 B** | 79.19 | **73.22** | **67.86** | **A5 `v0.36.0` `MTP=1` 倒 U 冠军！** `Eff 67.86` 新高、`TPOT95 9.74–11.61ms` 反低于 `MTP=2`；确立 **`MTP=1 [76.00] > MTP=0 [75.32] > MTP=2 [75.07]`** |
| **S33 / S31+S33 (6 轮)** | `S31` 100% 同配 R2（`S33 75.21 B / 8s 73.02 B`；6 轮 `11,424 reqs`） | **75.62 B** | **73.03 B** | 78.78 | 72.72 | **67.81** | 6 轮 `Eff 67.81` 新高，稳胜 `S28+S29` `+0.55`、胜 `S30` `+0.30`；`S33 adv_multimodal 96.7% (789ms, sp=6.7%)` |
| **S32（反向实证）** | 去 3 桶 ViT CG（`S27` 基座）+ **`SPECULATIVE_TOKENS=1` (`MTP=1`)** | 73.35 B | 71.45 B | 75.88 | 71.05 | 67.07 | **同机对照 `-2.65` 分**：去 ViT 图后冷抖骤增（`hotspot -11.52 / sp=106.9%`、`mm -5.0pp / sp=30.8%`），**反向坐实 3 桶 ViT CG 在 `MTP=1` 下的 `+2.65` 净正收益** |
| **S34** | 升级 `2026-12-29` 主线镜像（`cf2214b04` + `#28881`），`D_REQS=24` | 75.95 B | 73.69 B | 79.51 | 72.58 | 67.34 | 1-Die `161 tok/s`；但 `d=24` 过早切 `D` 致 `tidal sp=52.9%` |
| **S35 / S36 (6r 冠军)** | 单变量 **`AUTO_REBIND_D_REQS=36`**（R1 `75.35 B` / R2 **`76.57 B`** / 6r **`75.97 B`**） | **76.57 B (6r 75.97)** | **74.46 B (6r 73.78)** | **80.32** | **72.98** | 67.56 | **A5 `v0.36.0` 全系 7s/8s 与 6 轮双新高**：`tidal sp=1.1%`、`hotspot 55.20 C`、`TPOT95 9.8–12.8ms` |
| **S37（倒 U 上界）** | 单变量 **`AUTO_REBIND_D_REQS=48`**（相对 `S36`） | 70.81 B | 68.37 C | 73.17 | 67.91 | 66.23 | **锁死倒 U 上界（`-5.76`）**：`d_over>=48` 卡死 `2D` 增援且抬高 `d_idle<=19.2`，`tidal` 腰斩至 `33.60 (-16.97)`，实锤 **`d=24 < 36 >> 48`** |
| **S38** | 单变量 **`AUTO_REBIND_MIN_P=5`**（保留 `pd_4p4d` 启动、`d=36`） | 74.56 B | 72.34 B | 77.62 | 71.63 | 67.18 | **破案 `r=1` 离群真凶**：`r=2/r=3` 极强，但初始 `4P+4D` 至 `hotspot/code_agent r=1` 才首次触发 `b1/b2` 冷切 Prefill 导致单轮崖跌 |
| **S39 / S40** | 初始拓扑单变量 **`pd_5p3d` (`72.93 B`) / `pd_6p2d` (`75.94 B`, 8s `74.07 B`)** | 72.93 / 75.94 B | 71.31 / **74.07 B** | 75.84 / 79.31 | 69.81 / **72.87** | 66.47 / **67.57** | **100% 实锤 `kv_both` 冷切 Prefill 根因**：`S40` 全 3 弹性卡预热在 P 池后 `hotspot 56.65` 新高（`sp 34.9%→4.5%`）、`code_agent 60.39` 新高、`mm 91.45 (sp 3.3%)`，仅初始 `2D` 令 `batch_decode r=1` 两跳折返（`sp 31.3%`） |
| **S41（高并发负结果）** | `S36` + AI Core + **`pure_p gdn_ckpt`（A5 `chunk32` 修复版）** | 74.73 B (`-1.84`) | 72.49 B | 77.95 | 71.61 | 67.04 | **高并发密度拐点反证**：1-Die `2.8K` 提速 `-43.4%`，但 8-Die `14 req/die` 下 `_run_fla_prefill` 2-pass+多 span `torch.cat` 致纯 P 峰值 prompt 吞吐 `36,015→29,167 tok/s (-19.0%)` |
| **S42（AI Core 双新高）** | **纯 AI Core（`qsa_meta` Triton + `torch.where`, `gdn_ckpt=0`）** | **76.13 B** | **74.04 B** | 79.40 | **73.24** | **67.88** | **跨代普适净胜！** 7s/8s `Tput (73.24/72.56)` 与 `Eff (67.88/66.69)` 双创 A5 `v0.36` 历史新高，`mm 93.24 S (+10.3% QPS)`、`rag 93.52 S`、`hotspot TTFT95 -1467ms` |
| **S43 vs S44 (S42+S44 6r)** | **`+ gdn_attn_builder` 免排序（`#29137`）** 同窗对照纯 AI Core R2（6r `74.51 B`） | **73.36** vs 72.74 B (6r 74.51) | **71.77** vs 70.71 B (6r 72.44) | 76.26 vs 75.59 | 70.19 vs 69.45 | 67.06 vs 66.78 | **跨代净正收益实证**：同窗背靠背 `S43` 胜 `S44` **`+0.62` (7s) / `+1.06` (8s)**，6/8 子集全面领先，`short_chat 91.71 S (100% SLA)`、`code_agent +4.28` |
| **S46** | `S43` + **`FastTidal ft=6/8`**（`SWING=3`, `MIN_D=2`, 0 错） | 73.38 B | 71.70 B | 75.56 | 71.71 | 67.43 | `RSI_TIDAL` 重绑减半（`16→8`），连创 3 项 A5 `v0.36` 子集新高（`short_chat 91.73 S` / `batch 89.95 A` / `mm 93.32 S`），`tidal +6.68`；但迟滞过慢拖累切回效率（`high_mixed 76.2% SLA`） |
| **S47（证伪 `MIN_D=3`）** | `S43` 单变量 **`MIN_D=2 → 3`**（封死 `6P+2D`，`ft=4/4`, 0 错） | 71.37 B | 70.19 B | 73.69 | 68.53 | 66.82 | **彻底证伪「`6P+2D` 饿死混合负载」假说！** 刷 4 项 Tier-1/2 新高（`batch 90.23 S/20.47 QPS`, `code_agent 61.56`）且 `max_sp` 降 `2.46×`（`78.2→31.8%`），但 `high_mixed` 反降至 `80.32 A`（`-5.6` vs `S43`）且 `high_tidal` 暴跌 `-18~22` 分至 **`28.79 D (22.4% SLA)`**，实证 A5 Tier-3 强依赖 `6P+2D` Prefill 产能 |
| **S50（`ViT-5B` A5 验证）** | `S43` `pd_4p4d ft=4/4` + 单变量 **`ViT-5B [256,512,1024,4096,8192]`**（0 错） | 73.74 B | 71.81 B | 76.63 | 70.77 | 67.14 | 0 错验证 5 桶 ViT 图跨代兼容（`adv_mm 92.57 S, 98.5% SLA, sp=10.9%`），整体稳胜 `S43` `+0.38` 分 |
| **S51 / S52（0×502 + 重力进入律）** | `ViT-5B` + **`.pool_idle_timeout(3s)` + 响应头前单次健康重选** + 非对称迟滞（`S51 d2p=4/4,p2d=6/8`；`S52 p2d=12/16`） | 72.36 / 73.34 B | 71.11 / 71.72 B | 75.28 / 76.40 | 68.88 / 70.08 | 66.48 / 66.55 | **`11,424 req / 16` 次重绑 0×502**（根治 `uvicorn 5s` vs `reqwest 90s` keep-alive 半关闭竞态）；且 `S52`（`rebinds=0` 静态 `6P+2D` 仍仅 **`tidal 37.09 D / 4.79 QPS`**）对比 `5P+3D` 首段进入（`50.86 D / 8.54 QPS`, **`1.78×`**），彻底证伪「误排空拖垮 tidal」，揭示重 Decode 首段需 `5P+3D` 稳态重力进入 |
| **S53（`idle_home=5/1` 冷启对照）** | `S52` + 路由空闲稳态回归 **`--auto-rebind-idle-home-p 5 --auto-rebind-idle-home-ticks 1`**（`mm_warm=0`） | **74.51 B** | **72.64 B** | 77.67 | 71.40 | 67.07 | **较 `S52 +1.17`（5/8 `conf=high`）**：实录 `7` 次 `idle_home` 回归 0 错，`basic_batch_decode +3.17`、`high_hotspot +1.07`、`high_tidal 37.09→40.57 (+3.48)` |
| **S54（统一生产预热新冠军）** | 同机严格单变量 `S53` + **`MM_WARMUP_PER_PREFILL=2`**（18 帧 `5.59s` 预热清 APC） | **75.10 B** | **73.05 B** | **78.12** | **72.45** | **67.42** | **统一预热主榜 A5 跃破 `80.35 A`！** 较 `S53 +0.59` / `S52 +1.76`；**`adv_mm 92.68 S high (sp=0.6%)`**（预热将波动从 `16.3%` 压缩 **27×**），`high_tidal 46.03 (+8.94 vs S52)`，`longctx_rag` 峰值 P 池 MFU `99.02%`、`maxTPOT95=12.32 ms` |
| **Stock mm2（同口径基线）** | `v0.36.0` 原生 `DP=8` + **`MM_WARMUP_PER_PREFILL=2`**（`c=96`, 0 错） | 36.28 D | 34.44 D | 45.77 | 16.59 | 31.12 | 统一预热同口径原生基线锚点；优化栈 `S56B` 相对净胜 **`+38.98` 分（`2.07×`）** |
| **S54-r3（复现）** | `S54` 同配独立复跑（`MM_WARMUP_PER_PREFILL=2`, 0 错） | 75.12 B | 73.46 B | 77.96 | 72.52 | 68.12 | **6/7 `conf=high`**，与 `S54`（`75.10 B`）差仅 `0.02` 分，验证极高可复现性 |
| **S55（Dynamic MTP 负例）** | `S54` + **Dynamic MTP**（`MM_WARMUP_PER_PREFILL=2`, 0 错） | 52.04 D | 51.93 D | 51.02 | 50.65 | 58.47 | **较 `S54` 暴跌 `-23.08` 分**，与 A3 `S64`（`52.39 D`, `-17.40`）跨双代证伪 PD 集群开动态 MTP |
| **S56（`#27902+#29041`）** | `S54` + **`#27902` (GBSA LI Reuse)** + **`#29041` (`gdn_ckpt=1`)**（0 错） | 73.22 B | 71.77 B | 75.95 | 70.68 | 66.52 | 组合较 `S56B` 净亏 **`-2.04` (7s) / `-1.68` (8s)**，精确定位 `#29041` 在线上混压 PD 为负收益 |
| **S56B（全时新高冠军）** | `S54` + **`#27902` ONLY**（`gdn_ckpt=0`, `MM_WARMUP_PER_PREFILL=2`, 0 错） | **75.26 B** | **73.45 B** | **78.47** | **72.09** | 67.70 | **A5 统一预热全时新高（主榜 `80.01 A`）**：纯正收益验证 `#27902`，较 `Stock mm2` **`+38.98` / `2.07×`** |
| **S56B-r3（复跑锁榜）** | `S56B` 同配复跑（`6/7 high`, 0 错） | 74.25 B | 72.30 B | 77.18 | 71.47 | 67.18 | 双跑 6 轮均值 **`74.76 ± 0.51 B` / `8s 72.88 ± 0.58 B`**，稳胜 `S56` `+1.54 / +1.11` |

## 2. 负优化、跨代核反转与稳态降抖实证

### 2.1 `vllm-ascend#28749`（`torch.compile + npugraph_ex + static_kernel`）排雷
- **完整配置**：Atlas A3 `910C 64GB` 单 Die，`vllm-ascend` `v0.36.0`（含 `#26460` 与 3 桶 `encoder_cudagraph_token_budgets`），`W4A8 + MTP=2 + GDN/QSA` 混合架构。
- **Probe 1 对照基线（3 桶 ViT ACLGraph `[1024,4096,8192]` + `FULL_DECODE_ONLY`，无 `#28749`）**：总捕图 `32 s / 2.50 GiB`（`KV=24.87 GiB`，0 OOM / 0 `EZ1009`），672×672 PNG 端到端 `263.5 ms`，125-token 单流 Decode **`13.27 ms/tok`**（较旧基座 `21.2 ms/tok` 降 `~37%`）。
- **Probe 2（`vllm-ascend#28749` 两种模式实测）**：
  1. 开启 `enable_static_kernel=true`：启动阶段通过，但首条真实 128-token 请求直接触发 **AI Core 崩溃 `ERR00100 / EZ9903 (507015)`**，精确报错算子为 `static_kernel_ChunkGatedDeltaRuleFwdPrepare`；
  2. 关闭 `static_kernel` 仅开 `enable_npugraph_ex=true`：0 错跑通，但 125-token 单流 Decode 反慢 **`+9.2%`**（`14.48 ms/tok` vs `13.27 ms/tok`），且日志显式提示上游 `RFC #21081` 拟弃用 `torch.compile` 并跳过含 Triton 图缓存。
- **物理根因与边界**：上游 `#28749` 原验证矩阵仅覆盖 `BF16 + MTP=0`，未覆盖 `W4A8 + MTP=2 + GDN` 路径，静态核生成的 `ChunkGatedDeltaRuleFwdPrepare` 在混合量化/多步投机输入布局下触发 AI Core 非法访存/执行错误（`507015`）。**结论：在 W4A8+MTP2+GDN 栈上禁止启用 `#28749` `static_kernel` 与纯 `npugraph_ex` 替代手工 ACLGraph 快轨**。

### 2.2 跨代核反转（`#26755`）、`#28881` 免重编译降抖与设备 Event 自标定
- **`#26755 state_v_first=False` 跨代核函数反转**：该优化在 Atlas A5 (`arch35`) 上可降 GDN Prefill 耗时 `-31.9%`，但在 Atlas A3 (`arch22`) 16-Die 同配对比（`S50A 62.51 C` vs `S50B 63.06 C`）中因长 Prefill 访存模式差异导致 **`-0.55` 分**净负收益（`hotspot -2.7pp`、`tidal -2.1pp`），必须通过 `HardwareProfile` 分代管控。
- **`#28881` QSA Triton 免重编译降抖**：Atlas A3 16-Die 升级 `2026-12-28` 主线镜像（`3f26482b`, 含 `#28881`）后，单流 Decode 由 `13.27` 降至 `12.21 ms/tok`（`-8.0%`）；16-Die `S51A/S51B` 将 7/8 非多模态子集轮间极差全部压至 **`0.4%–6.9%`**（`batch_decode 0.4%`、`longctx 1.8%`、`tidal 3.7%`、`code_agent 4.2%`、`short_chat 5.0%`、`mixed 5.5%`、`hotspot 6.9%`），彻底消除变 batch 触发的 Triton 重编长尾抖动。
- **TextGR 设备 Event 累时自标定 `16/16` 零误回退**：`S50E` 实测 16 个并发引擎 **`16/16 (100%)`** 在 `8.5–10.6 ms device / 16.9–21.0 ms wall` 内一致自动选出 `R*=1024`（`R=1024` `-15%..-24%`、`R=2048` `-30%..-49%`），完全消除 `S48A` 墙钟超时误回退。

### 2.3 AI_CPU 隐蔽回退消除、GDN Prefill 双拆解耦（`pure_p`）与弹性 `kv_both` 冷切根因
- **AI_CPU 隐蔽回退排雷（含 `ple.py` 负结果证伪）**：
  - `torch_npu.profiler` 调用栈锁定 910C 上 `aclnnSearchSorted (85.5 us)` 与 `aclnnInplaceMaskedFillScalar_MaskedFillAiCpu (79.6 us)` 均源自 `qsa_indexer.py:510` 缺失 `qsa_meta.py` 引发的 Prefill Torch 回退；接入 `qsa_meta.py`（7/7 边缘用例 `torch.equal` + **`13.01×`** 提速 `1496→115 us`）并将 `lightning_indexer.py:178` / `qsa.py:1439,2258` 的 `masked_fill_` 替换为 `torch.where`（`-60%` wall，`int64` `53.6 us AI_CPU → 2.5 us AI_VECTOR_CORE`）后，1-Die Re-Profile 两类 AI_CPU 算子均降为 **0 calls**，16-Die 集群（`S53A`）跃至 `68.17 C (medium)`、`adv_multimodal 86.72 A (+3.44, sp 34.8%→5.3%)`；
  - **负结果排雷**：静态怀疑的 `ple.py:164` 在 `v0.36.0` 实为未挂载死路径，且实机微基准证伪 `repeat_interleave` 替代方案（**反慢 `6.7×`**：`373.4 us` vs `56.1 us`）。
- **`gdn_internal_prefill_checkpoints` 物理机理与 `pure_p` 解耦**：
  - 未开启时，所有 `>640 tok` 请求被调度器在 `640` 块边界强制拆成 **2 次完整 40 层 Eager Prefill**（如 `2158 = 1920 + 238`），白付第 2 次 `~200 ms` 派发税；上游 `gdn_checkpoint.py` 同时误将解耦 ViT CG（`cudagraph_mode=NONE`）与 `kv_both`（`FULL_DECODE_ONLY`）拦在门外。解锁开启后 1-Die 实测 `2,176 tok` `467.1 → 265.6 ms (-43.1%)`、`8,536 tok` `-19.3%`、`17,090 tok` `-11.9%`；
  - **角色解耦铁律**：16-Die 全 12 张 P+`kv_both` 开启（`S53B/C` 6r `67.74 C`）虽使潮汐飙涨 `+5.7~8.8`，但在弹性卡 `kv_both` 上引入多模态 `TPOT95 19.1→23.4 ms` 抖动（`sp=35–55%`）；收窄为 **`pure_p`（仅纯 P 卡 `p0..p5` 开，`b0..b5` 关）** 后，`S54A/S54B` 6 轮达 **`69.06 C (medium)`**（峰值 `69.31 C`, `max_sp=16.4%`），完整兼得潮汐/混跑/热点增益与多模态低抖动。
- **弹性 PD 潮汐倒 U 律与 `kv_both` 首次 `D→P` 冷切 Prefill 根因**：
  - Atlas A5 同配 3 点实测锁死 `AUTO_REBIND_D_REQS` 倒 U 峰值 **`d=24 (75.95) < d=36 (76.57 / 6r 75.97) >> d=48 (70.81)`**；
  - `pd_4p4d (S36)` vs `pd_5p3d (S39)` vs `pd_6p2d (S40)` 实锤：初始在 D 池的 `kv_both` 卡在正式流量中首次 `D→P` 切换执行长 Prefill/ViT 时发生冷态编译/首触崖跌；`pd_6p2d` 让全 3 弹性卡先在 P 池热身彻底消灭重 Prefill 崖跌（`hotspot 56.65`, `sp 34.9%→4.5%`），但初始 `2D` 在纯解码首轮须连切两卡（`sp 31.3%`），指向「保持最优初始拓扑 + 放流前向全部 `kv_both` 卡做长文本/多模态 Prefill 预热并清 APC」的零折中方案。

### 2.4 并发密度拐点、`SWING_COUNT` 四点倒 U / `MIN_D=2` Prefill 产能刚需与免排序跨平台陷阱
- **`gdn_internal_prefill_checkpoints` 单卡并发密度拐点律**：修复 A5 `chunk32` `output_raw_beta` 双重 sigmoid 静默 Bug 并经 `HardwareCapability.FLA_GDN_PREFILL` 放行后，A5 1-Die 冷 Prefill 降 **`-43.4%`**（`2.8K`）/`-28.6%`（`11K`）/`-22.2%`（`22K`）；但 8-Die 高并发（`14 req/die`, `S41 74.73 B`）因 AscendC/FLA 缺单遍原位 checkpoint 触发 2-pass + 多 span `torch.cat`，致纯 P 峰值 prompt 吞吐从 `36,015 → 29,167 tok/s (-19.0%)`；对比之下无 `gdn_ckpt` 的纯 AI Core（`S42`）双破 A5 `v0.36` 吞吐与能效新高。
- **弹性 `SWING_COUNT` 四点倒 U 律与 A5 `S47` 证伪 `MIN_D=3`**：A3 16-Die 并发重绑峰值实测仅 2 卡，单变量收缩 `SWING_COUNT=6→3→2`（释放 `6→9→10` 张纯 P 卡）单调提分 `+0.81` 至新 6 轮总冠 **`S57A+S57B 69.53 C`**（`S57B 69.69 C` / 8s 首破 `67.13 C` / `tidal 55.38 C` 首升 C 级），且全 48 轮 `TPOT95 <= 24.69 ms`；继续缩至 `SWING_COUNT=1`（`S58A`）反跌 `-0.76` 分至 `68.93 C`（`mixed 85.2%`），完整闭合 4 点倒 U 曲线并锁死 **`SWING=2`** 全局峰顶。A5 上单变量 **`S47`（`MIN_D=2→3`）**彻底证伪早先基于 `S46` 提出的「`6P+2D` 饿死混合负载」猜想：封死 `6P+2D` 虽创 4 项 Tier-1/2 新高并压缩方差 `2.46×`（`max_sp 31.8%`），却使 `high_mixed` 反降至 `80.32 A`（`-5.6` vs `S43`）且 `high_tidal` 暴跌 `-18~22` 分至 `28.79 D (22.4% SLA)`，实证 A5 `c=112` 全部 Tier-3 场景均强依赖 `6P+2D` Prefill 产能，必须保留 `MIN_D=2`。
- **`gdn_attn_builder` 免排序分区（`#29137`）跨代收益与 `short_conv_attn` CUDA 陷阱**：在 A3（`+0.17`）与 A5（同窗 `+0.62/+1.06`）双代净胜；1-Die Profiler 捕获剩余唯一 `Sort (156.8 us, 0.031%)` 源自 `vllm/v1/attention/backends/short_conv_attn.py:L415`，但实证若改用设备侧 `3× nonzero()` 会在 CUDA 引入 3 次隐蔽 D2H 同步，不宜盲搬至上游 `vllm` 通用路径。

### 2.5 五期实证增量：`PREFILL_MBT=6400` 四点倒 U、`ViT-5B`、Keep-Alive 502 根治、潮汐重力进入律与 1-Die X-Ray 三大机理
- **Atlas A3 `PREFILL_MBT` 四点倒 U 与 `ViT-5B` 小分辨率桶加速**：在 `SWING=2` + `ViT-5B [256,512,1024,4096,8192]` 同配栈上，补齐 `256/512` 视觉桶消除 `320×180`（240-patch）在 `1024` 最小桶下的 `4.27×` padding 浪费，令 A3 `adv_multimodal` 跃升 **`+6~+7` 分（`82.59–84.31 A`, 6r `83.45 A`）** 并助 `S59B` 首次达成全 8 子集 `conf=high`（`max_sp=11.03%`）；单变量扫描 `PREFILL_MBT` 完整闭合四点倒 U：**`5120 (S60B 69.42 C med) < 6400 (S61A 69.91 C med #1!) > 8192 (S59B 69.33 C high) >> 16384 (S60A 62.99 C)`**——`6400 = 10 × 640` 精确对齐 Mamba/GDN 640-token checkpoint 块边界实现零截断浪费，而 `16384` 触发 `~1.5s` 车队效应与 chunk 头阻。叠加 `vllm-ascend#29137` CPU 侧免排序单次 H2D 终版（`6feade1e48`, `S61B 69.68 C med`, 4,896 req 0 错）后 `maxTPOT95 -0.42 ms`、`high_tidal +1.17`（`50.40→51.57`）。
- **Atlas A5 排空 502 Keep-Alive 竞态根治与重 Decode 首段 `5P+3D` 重力进入律**：诊断臂（`S48/S49` 排空期分别出现 1/2 笔 502，不入正式 0 错榜单）定位根因为路由器默认 `reqwest 90s` 连接池保活与引擎 `uvicorn 5s` keep-alive 形成半关闭竞态；将路由器 `.pool_idle_timeout(3s)` 收紧并增加响应头发送前的单次健康重选（仅重试连接/读错及 `502/503`，绝不重试真实超时与 4xx/500）后，`S51+S52` 合计 **`11,424 req / 16` 次重绑达成 0×502**。同时，`S52` 以极强 P→D 阻尼（`p2d=12/16`）令潮汐段 `rebinds=0` 静态停留 `6P+2D` 却仍仅得 **`37.09 D (4.79 QPS)`**，对照以 `5P+3D` 首段进入潮汐的 `50.86 D (8.54 QPS, 1.78×)`，彻底证伪「误排空拖垮 tidal」，揭示重 Decode 首段需 `5P+3D` 稳态重力进入。
- **Atlas A3 1-Die X-Ray 三大机理解构**：
  1. **2K Prefill `198.2 ms (49.8%)` 气泡为 100% Launch/Dispatch-Bound（非 AI_CPU / 非单点 Stall，溯源基座 `4c69fe449`）**：全量 2K Prefill（`2,388` device kernels + `13` AI_CPU，wall `398.3 ms`，busy `200.1 ms [50.2%]`，bubble `198.2 ms [49.8%]`，`1,927` 个 idle gap）中 **`0` 个 `>10 ms` 停滞**，**`794` 个 `0.1–1 ms` 碎 gap 占气泡 `74.5%`（`147.7 ms`）**，`AI_CPU` 仅占 `1.24 ms`；Host CPU 归因锁定 ATen 张量分配/视图/拷贝 churn（`empty_tensor 134 ms / as_strided 89.5 ms / empty 66.7 ms / copy_ 45 ms / slice 44 ms`），且按 next-kernel family 高度结构性分散（Other `58.2 ms` / MatMul `26.7 ms` / TextGR `12.9 ms` / Transpose `11.4 ms`），GDN Prefill 仅占 busy `~2.8%`。注：该 trace 采自基座 `4c69fe449`，其结构性派发受限定论完全成立，但其中 QSA `masked_fill` AI_CPU 靶点已在 `2af0904187` / `6feade1e48` 中消除（勿误判为 `6feade1e48` 残留缺陷），后续应聚焦融合降核数、热路径缓冲预分配与 Prefill 入图。
  2. **MoE `QUANT_REUSE=1` 与 `PLE_PREPACK=1` 稳态 Decode 实证（55–57 steps，逐字无损一致）**：`QUANT_REUSE=1` 在 fused MoE 内部复用共享/路由动态量化，降 **`GroupedMatmulSwigluQuantV2` 均耗 `-9.1%`**（`106.7→97.0 us`，`4.27→3.88 ms/step`）及 **Decode ITL `-3.5%`**（`13.93→13.44 ms`）；`PLE_PREPACK=1` 降 **`Transpose` `-33%`**（`3.14→2.11 calls/step`，`50.8→32.1 us/step`），同时证伪「PLE prepack 降 `Cast`」（三臂均 `103.4/step` 未变）。
  3. **MRV2 动态 MTP `q=1` 预捕零切换税 FULL ACLGraph**：启动期一次性预捕全部图（CUDA FULL 13/13 + Prefill FULL 13/13 + Decode FULL 21/21，含 `q=1` 回退图，共 `12 s`），1-Die 实机覆盖 `MTP=2`（`k=2→1→0→1→2` 5 相位）与 `MTP=1`（`k=1→0→1` 3 相位），全程 **0 `KeyError` / 0 eager fallback / 0 graph miss / 0 运行时重捕图** 且逐字无损。

### 2.6 六期实证增量：统一生产多模态预热、`idle_home` 稳态重力、多模态双门控与单算子融合负结果排雷
- **三机型统一生产多模态预热（`MM_WARMUP_PER_PREFILL=2`）与 `MIXED_WARMUP_COHORT` 隔离铁律**：在服务就绪后、压测放流前，向每台 Prefill 实例直发 `2` 帧 + 经路由发 `1` 帧 `320×180` 真实图像并执行 `apc_reset=True`，可将首帧编译/加载毛刺从 `1.8–2.0 s` 压降至 `~205 ms` 且不污染前缀缓存。实测 **Atlas A5 `S54`** 将 `adv_multimodal` 波动由 `16.3%` 骤降 **27× 至 `0.6%`**（`92.68 S high`，7s `75.10 B` / 8s `73.05 B`）；**NVIDIA H800**（`5P+3D NixlConnector image-first`, 15 帧 `1.49s`）实现全 8/8 子集 `conf=high`（7s `79.88 B` / 8s `78.51 B`，`adv_mm 64.27 C`），支撑智驾多模态 1:1 物理卡对齐实证；**Atlas A3**（`S62A/S62B/S63A/S63B`）同步消除首轮视觉毛刺并叠合 `QUANT_REUSE=1`（`S62B 69.92 C`，降整池功耗且经 `S63` 全量 2,374 题 MME `2166.61` 无损认证）。预热队列与旧冷启历史跑次必须严格分榜，杜绝 `MIXED_WARMUP_COHORT` 混排。
- **路由空闲稳态重力（`idle_home`）跨代最优靶点**：当弹性潮汐在高压波过后滞留于非最优 P/D 配比时，启用 `--auto-rebind-idle-home-p` 令空闲窗口自动回归稳态主场：Atlas A5 锁定 **`idle_home=5/1`**（`S53` 较 `S52 +1.17`、`S54 tidal +8.94`）；Atlas A3 实证 **`idle_home=12/1`**（`S63A 69.39 C`）回拉过激反伤多模态，调松为 **`idle_home=11/1`**（`S63B 69.79 C / 8s 67.34 C` 并列 #1，7/8 `conf=high`，`adv_mm 83.05 A high`）即兼得低抖动与高多模态得分。
- **动态 MTP 多模态双门控机理与单算子融合负结果排雷**：
  1. **动态 MTP 双门控**：开启 `skip_draft_prefill_on_zero=True`（DP=1）可消除 `k=0` 时的草稿 Prefill 税，使高并发降档后贴近静态 `MTP=0` 零税延迟；在多模态低并发场景若需保留投机红利，仅设 `disable_on_encoder_active=False` 仍会被第二道门 `mm_ratio_threshold=0.5`（`reason=mm_ratio`）强切 `k=0`，须同步将 `mm_ratio_threshold > 1.0` 并交由 `batch_tier + min_accept_rate` 精细控档；
  2. **广谱派发受限下单一算子融合负结果（`+8.2%`）**：针对 2K Prefill `~198 ms` 广谱碎 gap（跨 GDN/QSA/PLE/MoE），单一算子融合（GDN `fused_qkv_norm`）在实测 shape 下暖尾反慢 **`+8.2%`**（排除 JIT 冷抖），坐实广谱 Launch/Dispatch-Bound 必须走 Prefill 图化捕获（ACLGraph / PIECEWISE）而非零散单算子融合。

### 2.7 七期实证增量：A5 完整闭环与饱和包络、双平台 30m 长稳、跨 A3/A5 负结果边界律与三机型物理屋顶线
- **Atlas A5 完整闭环与饱和包络**：
  - 同口径统一预热下，A5 从原生 `Stock mm2`（`36.28 D / 34.44 D`）一路跃升至 **`S56B`（`#27902` ONLY，`75.26 B` 全时新高 / `8s 73.45 B`，`+38.98` 分 / `2.07×`）**，复跑 `S56B-r3`（`74.25 B / 72.30 B`, `6/7 high`）锁定双跑 6 轮均值 `74.76 ± 0.51 B`；
  - 8-Die 饱和包络实测：`adv_multimodal` 在 **`c=344`（43 req/die）** 仍守住 **`SLA 92.30%`**（goodput `9.233/die`，`c=352` 过载跌至 `65.48%`）；`high_mixed_interference` 在 **`c=104`（13 req/die）** 守住 **`SLA 99.04%`**（goodput `3.777/die`，`c=112` 过载跌至 `49.11%`）；
  - 1-Die `c=1..64` 扩展曲线（512→128 tok，0 错）：`c=1` `90.27 tok/s`（`TPOT95 7.78 ms`）→ `c=8` `388.04 tok/s`（`19.84 ms`）→ `c=16` `576.29 tok/s`（`25.88 ms`）→ `c=32` `878.98 tok/s`（`28.03 ms`）→ `c=64` **`1,382.90 tok/s`**（`AICore 85.0%`, `674.1 W`）。
- **双平台 30 分钟快速长稳（零错、零 HBM 泄漏）**：
  - **Atlas A5 `S54`（`1,811.6 s`, 54 脉冲）**：**`28,512 / 28,512` 请求 0 错**、`57` 次弹性重绑 `0×502`，Host RSS 线性斜率 `+5.76 KB/req`（projected TTE **`1,470.7 h`** `>= 168 h` SLA），稳态 HBM 净增 **`+0 MB`**；
  - **Atlas A3 `S63B`（`1,823.4 s`, 45 脉冲）**：**`27,360 / 27,360` 请求 0 错**、`91` 次弹性重绑 `0×502`，Host RSS OLS 斜率 **`-8.96 KB/req`**（projected TTE **`INF`**），稳态 HBM 净增 **`+0 MB`**。
- **跨 A3/A5 三项清晰负结果与硬件守卫边界律**：
  1. **Dynamic MTP 仅利单卡混部高并发，PD 分离生产集群稳守静态 `MTP=1`**：Atlas A3 `S64`（`52.39 D / 51.40 D`, `P_DYN_ACTIVE=0/10`, 较 `S63B` **`-17.40`**）与 Atlas A5 `S55`（`52.04 D / 51.93 D`, 较 `S54` **`-23.08`**）跨双代一致证实，PD 分离集群中 P 池已剥离高并发解码压力、D 池维持稳态中低批，开启动态 MTP 不仅无降档红利反而引入额外判定与切换退化；
  2. **`#29041` (`gdn_internal_prefill_checkpoints=1`) vs `#27902` (Union GBSA LI Block ID Reuse) 精确二分**：`#29041` 利 128K 超长单请求，但在 A5 线上混压 PD 集群（`S56 73.22 B / 71.77 B`）引发 **`-2.04 / -1.68` 分** 退步；剥离 `#29041` 仅留 `#27902` 的 `S56B` 立即刷出 **`75.26 B`** 全时新高，坐实 `#27902` 为纯正收益；
  3. **INT8 `QUANT_REUSE` 跨量化精度安全守卫**：A5 `W4A8MXFP` 权重路径下由三守卫自动静默跳过，0 错且零精度漂移。
- **三机型实测单 Die 物理屋顶线（BF16 GEMM / MoE Grouped GEMM / HBM STREAM / Ridge Point）**：
  - **Atlas A3 (`910C`)**：GEMM **`302.34 TFLOPS`** / MoE **`248.91 TFLOPS`** / STREAM **`1.1913 TB/s`**（理论 `1.60 TB/s`, `74.5%`），Ridge **`253.79 FLOP/B`**；
  - **Atlas A5 (`950DT`)**：GEMM **`397.71 TFLOPS`** / MoE **`362.69 TFLOPS`** / STREAM **`3.1174 TB/s`**，Ridge **`127.58 FLOP/B`**；
  - **NVIDIA H800-141G（HBM3e `4.80 TB/s`）**：GEMM **`704.86 TFLOPS`** / MoE **`632.07 TFLOPS`** / STREAM **`4.2216 TB/s`**（`87.95%`），Ridge **`166.97 FLOP/B`**。

## 3. 关联技术页与排查入口
- 沉淀通用定律：[PD 分离弹性重绑、MTP×HBM 带宽拐点、分块预算与视觉入图跨硬件物理定律](../wiki/inference/pd-disaggregation-elastic-mtp-and-chunking-laws.md)
- 诊断决策树：[推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)
