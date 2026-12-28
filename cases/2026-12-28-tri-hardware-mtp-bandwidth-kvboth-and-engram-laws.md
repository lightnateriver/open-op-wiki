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
updated: 2026-12-28
tags: [pd-disaggregation, kv-both, full-decode-only, elastic-flap, mtp, hbm-bandwidth, mbt-8192, engram-offload, vit-3bucket, static-kernel-507015, h800, ascend-910c, ascend-950]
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

> **起服坑记录**：禁用 MTP 时若显式设 `num_speculative_tokens=0` 会触发 vLLM pydantic `gt=0` 校验失败，必须整体省略 `--speculative-config`。

### 1.2 Atlas A3 真 8 卡 16-Die（`910C 64GB`, `1.60 TB/s`, `12P+4D SWING=6 @ c=96`, 全 `4,896 reqs / 0 err`）
| 试验臂 | 单变量变更 | 7 场景 (Die / Card) | 8 场景 (Die) | `basic_short` | `adv_mm` | `hotspot` | `mixed` | `tidal` | 结论 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **S48A** | 升级 TextGR 启动自标定 `R*`（`#28171`） | 65.66 C / 69.53 C | 63.43 C | 83.3% | 82.8% | 41.3% | 87.8% | 46.8% | 0 退化验证；3/16 引擎 `18–21ms` 完成 4 桶扫描（`R=2048` 较 Stock `-40%..-49%`），13/16 因 16 进程冷启墙钟超 `100ms` 回退 `2048`（建议改设备 Event 计时） |
| **S48B** | `fanout=0.25/slack=2` + `lane_iso=4096/SLOTS=2` | 64.58 C / 68.46 C | 62.56 C | 82.3% | 77.8% | 41.0% | 86.8% | 44.4% | 负例（`-1.08`）：硬双槽挤占 12P 致 `mixed TTFT95 2195→3905ms`，过早 fanout 损 `mm -5.0pp` |
| **S48C** | 单变量 **`PREFILL_MBT=16384`** (`conf=medium`) | 60.88 C / 64.70 C | 59.25 C | 83.3% | 83.9% | 41.0% | **60.6%** | 39.0% | 强负例（`-4.78`）：严重 chunk 头阻致 `mixed -27.2pp`、`hotspot TPOT +5.87ms`，**永久锁定 `PREFILL_MBT=8192`** |
| **S49A（新纪录）** | **`v0.36.0` + 3 桶 ViT CG `[1024,4096,8192]` + Prefill 解耦 + `MTP=2`** | **66.17 C / 70.08 B** | **63.80 C** | 85.2% | 79.3% | **46.0%** | **88.2%** | **48.4%** | **A3 16-Die 新纪录**（单卡分首破 `B` 级 `70.08`），`hotspot +4.7pp`、`tidal 9575ms` |
| **S49D** | 基于 S49A 单变量 **`SPECULATIVE_TOKENS=1` (`MTP=1`)** | 62.79 C / 66.67 C | 60.91 C | **95.3%** | 64.8% | 44.6% | 80.7% | 38.7% | 负例（`-3.38`）：TPOT95 稳守 `19.0–24.1ms` 且短对话 `+10.1pp`，但接受长 `2.05–2.19→1.72–1.80` 致中重载全线回吐（`tidal TTFT +1129ms`） |
| **S49B** | 基于 S49A 单变量 **`DISABLE_MTP=1` (`MTP=0`)** | 57.66 C / 61.23 C | 56.33 C | **98.4%** | **3.3%** | **50.2%** | 89.9% | 47.3% | 强负例（`-8.51`）：虽降 P 侧 TTFT（短对话 `700ms`/热点 `3980ms`/潮汐 `7827ms`），但 **TPOT95 飙至 `29.1–33.6ms` 踩穿 `25ms` 多模态红线**；确立 A3 `MTP=2 > 1 > 0` |
| **S49C** | 基于 S49A 单变量 **`ENGRAM_CPU_OFFLOAD=false`** | 64.58 C / 68.49 C | 62.49 C | 88.4% | 82.6% | 46.9% | **79.3%** | **42.5%** | 负例（`-1.59`）：轻 KV 微益，但 64GB 卡 KV 池缩水触发重 KV 抢占驱逐（`mixed -8.9pp / TPOT +4.25ms`、`tidal -5.9pp / TTFT +984ms`），锁定 **`ENGRAM_CPU_OFFLOAD=true`** |

### 1.3 Atlas A5 8-Die（`950DT 96GB`, `v0.36.0`, `4P+4D SWING=3 @ c=112`, 六轮双复验 `0 err`）
- **通用冠军（`S21a + S27` 六轮均值，`11,424 reqs / 0 err`）**：`S21a`（7 场景 `76.28 B` / 8 场景 `74.02 B`）与同配复验 `S27`（7 场景 `75.20 B` / 8 场景 `73.43 B`, **`conf=medium`**, 全部 8 子集 `spread <= 22.9%`）的 6 轮均值为 **`75.74 B`（8 场景 `73.73 B`）**，跨臂 7 场景极差仅 `0.3%–5.7%`。
- **3 桶 ViT ACLGraph + Prefill 解耦（`S28 + S29` 六轮均值，`11,424 reqs / 0 err`）**：`S28`（`75.89 B`）与 `S29`（`74.22 B`）的 6 轮均值为 **`75.07 B`（8 场景 `72.97 B`）**。逐子集对比揭示明确剪刀差：**`adv_multimodal` 稳定净增 `+2.7pp`**（`90.7% → 93.4%`, TTFT `814.5 → 800.5ms`）、`high_mixed_interference +1.5pp`（`91.4% → 92.9%`），但 `high_hotspot_skew` 回落 **`-7.1pp`**（`52.4% → 45.3%`）、`basic_short_chat -2.0pp`。结论：锁定 `S21a+S27` 栈为通用默认冠军，将 3 桶 ViT CG + 解耦定位为**多模态专优 `opt-in` 选项**。

## 2. 负优化与排雷反例：`vllm-ascend#28749`（`torch.compile + npugraph_ex + static_kernel`）
- **完整配置**：Atlas A3 `910C 64GB` 单 Die，`vllm-ascend` `v0.36.0`（含 `#26460` 与 3 桶 `encoder_cudagraph_token_budgets`），`W4A8 + MTP=2 + GDN/QSA` 混合架构。
- **Probe 1 对照基线（3 桶 ViT ACLGraph `[1024,4096,8192]` + `FULL_DECODE_ONLY`，无 `#28749`）**：总捕图 `32 s / 2.50 GiB`（`KV=24.87 GiB`，0 OOM / 0 `EZ1009`），672×672 PNG 端到端 `263.5 ms`，125-token 单流 Decode **`13.27 ms/tok`**（较旧基座 `21.2 ms/tok` 降 `~37%`）。
- **Probe 2（`vllm-ascend#28749` 两种模式实测）**：
  1. 开启 `enable_static_kernel=true`：启动阶段通过，但首条真实 128-token 请求直接触发 **AI Core 崩溃 `ERR00100 / EZ9903 (507015)`**，精确报错算子为 `static_kernel_ChunkGatedDeltaRuleFwdPrepare`；
  2. 关闭 `static_kernel` 仅开 `enable_npugraph_ex=true`：0 错跑通，但 125-token 单流 Decode 反慢 **`+9.2%`**（`14.48 ms/tok` vs `13.27 ms/tok`），且日志显式提示上游 `RFC #21081` 拟弃用 `torch.compile` 并跳过含 Triton 图缓存。
- **物理根因与边界**：上游 `#28749` 原验证矩阵仅覆盖 `BF16 + MTP=0`，未覆盖 `W4A8 + MTP=2 + GDN` 路径，静态核生成的 `ChunkGatedDeltaRuleFwdPrepare` 在混合量化/多步投机输入布局下触发 AI Core 非法访存/执行错误（`507015`）。**结论：在 W4A8+MTP2+GDN 栈上禁止启用 `#28749` `static_kernel` 与纯 `npugraph_ex` 替代手工 ACLGraph 快轨**。

## 3. 关联技术页与排查入口
- 沉淀通用定律：[PD 分离弹性重绑、MTP×HBM 带宽拐点、分块预算与视觉入图跨硬件物理定律](../wiki/inference/pd-disaggregation-elastic-mtp-and-chunking-laws.md)
- 诊断决策树：[推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)
