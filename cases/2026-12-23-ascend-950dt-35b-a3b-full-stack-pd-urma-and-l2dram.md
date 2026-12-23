---
title: "Ascend 950DT (Atlas A5) 8 卡 35B-A3B 全栈无损加速、DEVICE_URMA PD 帕累托与 L2 DRAM 实证复盘"
domain: inference
granularity: L4
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, memory-cap, comm-bound, launch-bound, cpu-bound]
model_arch: moe
hardware: "1 node × 8× Ascend 950DT (Atlas A5, 96 GiB HBM/Die, 768 GiB HBM, 384 vCPU ARM64, 1.5 TiB RAM, 8× UB/RoCE HCAs)"
stack: "CANN 9.3.0.P253 + vLLM / vLLM-Ascend + MemFabric Hybrid 1.5.0 (DEVICE_URMA) + Qwen4-35B-A3B-w4a8-mxfp"
os_env: "Linux aarch64, --net=host --ipc=host --pid=host"
workload: "Full 2,374-Q MME lossless certification + Single-card/8-card saturation peak & 1s power + Suite 2 (rag_longctx 16K-34K, coding_agent, online_chat) 6-arm 8-card matrix + Native Sleep/Wake + Host DRAM L2 KV offload"
outcome: success
status: verified
updated: 2026-12-23
tags: [ascend-950, 950dt, atlas-a5, qwen4, moe, gdn, pd-disaggregation, urma, memfabric, prefix-affinity, l2-offload, sleep-mode, mme-lossless, no-gain, pareto]
sources: []
---

# Ascend 950DT (Atlas A5) 8 卡 35B-A3B 全栈无损加速、DEVICE_URMA PD 帕累托与 L2 DRAM 实证复盘

## 背景与优化目标
- **硬件代际跃迁**：在单机 `8× Ascend 950DT (96 GiB HBM/Die)` 上系统性完成 `Qwen4-35B-A3B-w4a8-mxfp`（44 GiB）的单卡内核、精度无损门禁、原生弹性休眠、Host DRAM L2 卸载，以及全 8 卡峰值能效与 `DP=8` vs `DEVICE_URMA` PD 分离帕累托边界实证。
- **零妥协精度门禁**：所有主线优化必须在全量 **2,374 题 MME**（`enable_thinking=false`, `errors=0`）上验证 `parsed_match >= 90%`、`first3_match >= 80%` 及 14 类分项 Yes/No 分布无偏移。

## 关键实证发现与量化结果

### 1. 全量 2,374 题 MME 双轮无损认证与单卡内核 5 层叠加
- **5 层无损优化栈**（`PR #26670 max1024 + weight_nz_mode=2 + O29A + O30A + O27F-A5 + enable_npugraph_ex:true`）：
  - **MME 精度认证**：Pure Stock `2,163.47/2,800`；优化栈两轮独立全量复测 **`2,181.37`**（`+0.83%`, `parsed_match=94.98%`, `first3_match=86.85%`）与 **`2,163.05`**（`-0.02%`, `parsed_match=95.74%`, `first3_match=86.60%`），Yes 率 `32.4%–32.5% vs 32.6%–33.0%`，`errors=0`。
  - **单卡吞吐峰值**：`short_c384` 达 **`9,439.37 tok/s/die`**（相对 910C 同模型峰值 **`10.48×`**），对比同卡 `TP=2` over UB（`3,000 tok/s/die`）领先 **`3.15×`** -> 96 GiB A5 上 `TP=1 + DP=N` 全面统治 `TP=2`。
  - **单变量 `O27F-A5`（FLA GDN Prefill `state_v_first=False`）**：`16K c=4` 冷 prefill TTFT P50 降 **`-31.9%`**、输入吞吐提 **`+40.5%`**（`12,539 → 17,622 in_tok/s`）。

### 2. 全 8 卡节点峰值吞吐与连续 1s 实测能效（`DP=8`, `--pid=host`）
- 使用纯异步 `asyncio/aiohttp`（破除 `ThreadPoolExecutor(512)` 客户端瓶颈）+ 每秒 8 卡 `npu-smi` 实测功耗（`parts[4]`）：
  - `c=512`：`30,013 tok/s`（`4,841 W`, `6.20M tok/MW`）
  - `c=1,024`：`50,565 tok/s`（`4,894 W`, `10.33M tok/MW`）
  - `c=2,048`：`65,817 tok/s`（`5,460 W`, `12.05M tok/MW`）
  - `c=2,560`：`68,098 tok/s`（`5,167 W`, **`13.18M tok/MW`**, **`0.0759 J/tok`**）
  - **`c=3,072`**：**`71,598.5 tok/s`**（`8,949.8 tok/s/die`, **`94.8%`** 8 卡线性扩展, `3,072/3,072` `0` 错；功耗同测轮 `71,163.5 tok/s`, 均功 `5,520 W` / 峰功 `6,140 W`, `12.89M tok/MW`）。

### 3. 8 卡 6 臂严格对照矩阵：`DP=8` vs `4P+4D / 6P+2D DEVICE_URMA` PD（Suite 2 全量）

| 臂位（8× Ascend 950DT） | PLE 放置 | 路由策略 & 上下文 | `rag_longctx C=256` (`raw/c` / `TTFT95` / `TPOT95` / `ITL99`) | `coding_agent C=384` (`gp/c` / `TTFT95` / `TPOT95` / `ITL99`) | `online_chat C=768` (`gp/c` / `TTFT95` / `TPOT95`) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Arm 1: `DP=8`** | Host Offload | `least_tokens`, `32K` | `316.2` / `5.3s` / `38.7ms` / `608ms` (FAIL, `err=5`) | `572` (FAIL) / `4.6s` | `877` (FAIL) / `1.86s` |
| **Arm 2: `4P+4D URMA`** | Host Offload | 官方代理, `32K` | `326.4` / `7.77s` / `11.12ms` / **`28.5ms`** (`err=5`) | `477.7` (FAIL) / `5.09s` / `13.11ms` / `35.3ms` | `777.6` (FAIL) / `2.99s` / `16.12ms` |
| **Arm 3: `6P+2D URMA`** | Host Offload | 官方代理, `65K` | `376.7` / `7.61s` / `13.26ms` / `31.5ms` (`err=0`) | `495.8` (FAIL) / `4.86s` / `17.58ms` / `43.9ms` | `694.6` (FAIL) / `2.56s` / `24.32ms` |
| **Arm 4: `4P+4D URMA`** | **In-HBM** | **零锁亲和 `skew=6`, `65K`** | **`465.3` (`+4.4%` vs DP8!)** / `4.50s` / **`12.12ms`** / **`34.3ms` (`16.9×` 低抖!)** | **`626.8` (`5,014/node` PASS!)** / `1.82s` / `13.52ms` / `40.3ms` | `833.8` / `2.01s` / `15.46ms` |
| **Arm 5: `6P+2D URMA`** | **In-HBM** | 零锁亲和 `skew=24`, `65K` | `354.1` / `7.24s` / `13.35ms` / `31.4ms` | `555.3` (PASS) / `1.76s` / `20.14ms` / `52.1ms` | `694.0` / `1.92s` / `22.88ms` |
| **Arm 6: `DP=8`** | **In-HBM** | **零锁亲和 `skew=6`, `65K`** | `445.5` / `4.11s` / `29.27ms` / **`580.0ms`** (FAIL) | **`721.9` (`5,775/node` PASS!)** / **`844ms`** / **`11.54ms`** / `39.9ms` | **`1,040.2` (`8,322/node` PASS!)** / **`1,243ms`** / **`12.16ms`** |

- **核心系统定律**：
  1. **PLE 放 HBM + 前缀亲和 `skew=6`** 是 8 卡解锁 SLA 的双重钥匙：消除 8 进程 Host-DRAM PLE 争抢并将 P 侧前缀命中从 `45%` 推至 `69.7%`（Coding TTFT P95 **`-64.2%`**，RAG 吞吐 **`+42.6%`**）；
  2. **`4P+4D (skew=6)` 全面压制 `6P+2D (skew=24)`**（RAG `+31.4%`、Coding Goodput `+12.9%`、Chat `+20.1%`），大偏斜造成热点单 P 排队且 `2D` 解码饥饿；
  3. **严禁教条化选型**：短/中上下文在线对话与热态代码代理选 **`DP=8` + 亲和**（Chat `8,322 tok/s` PASS、Coding `5,775 tok/s` PASS）；长上下文 RAG（16K–34K）与冷启抖动敏感场景选 **`4P+4D DEVICE_URMA` PD + 亲和**（`ITL P99` 压降 **`16.9×–21.4×`**，解码快 **`2.41×–3.6×`**，且原始吞吐反超 `+4.4%`）。

### 4. 原生休眠唤醒与 Host DRAM L2 二级 KV 卸载
- **原生休眠唤醒（`weight_nz_mode=0`）**：单卡释放 **`82.81 GiB`** HBM，冷睡 `7.427s`、热睡 **`0.631s`**、唤醒 **`1.409s`**、`0 MB` 泄漏、`10/10` 逐字一致。
- **单卡 128 GiB Host DRAM L2 卸载**（`100×24.6K`, `coalesced_1dma + block_size=2560`）：R1 墙钟 `-19.5%`（`138.3 → 111.4s`, P95 `-61.6%`）、R2 墙钟 **`-41.0%`**（`98.7 → 58.3s`, P95 **`-69.9%`**）、外部命中率 `49.2%`（`57.38 GB` 存取，HBM 受 Belady LRU 为 `0.0%`）。
- **8 卡 `1.084 TiB`（`1,110 GiB`）Slab-Packed Host DRAM L2 卸载 + 双上游级 Bug 根治**（`520×26.73K = 13.90M` tokens，超 8 卡 HBM `1.79×`，纯 HBM 命中 `0.0%`，`c=64`，`0` 错）：
  1. **根治 `torch_npu CachingHostAllocator` `2.63×` 锁页内存膨胀**：单卡实测 `10×1.1 GiB` 独立 `pin_memory` 分配消耗 `21.23 GiB`（`1.93×` pow2 取整），叠加混合 QSA+GDN 41 张量 `1.82×` 多组系数导致物理占用达 `~2.63 × cpu_bytes_to_use`（`8×68–128 GiB` 必现 `aclrtMallocHostWithCfg` OOM `207001`）。引入 opt-in 二进制 FFD 整页拼接（`VLLM_ASCEND_PINNED_SLAB_PACK=1`），将 41 张量拼为 5 个 256B 对齐 slab（`138.43 → 138.75 GiB`/卡，仅 `0.23%` 损耗），8 卡立省 **`238 GiB`**（`72 GiB` 档省 `296 GiB`、`96 GiB` 档省 `608 GiB`），余 `293 GiB` RAM 稳态启动。
  2. **根治 vLLM 0.35.0 `blocks_per_chunk=4 (2560)` 下 75% 长度 Turn-2 零命中 Bug**：发现默认稀疏 Mamba 保留（`retention_interval=0`）仅在 `hbm_block_size=640` 对齐处存 checkpoint，导致凡 `(L // 640) % 4 != 0` 的 prompt（如 `26,732 → 26,240`，`26,240 % 2,560 = 640 != 0`）在 Turn-1 被 `OnHandoffStoreHandler` 静默丢弃 Mamba（只存 10 QSA = `540.67 MB`，0 Mamba），Turn-2 查全 QSA 却因缺 Mamba 返回 `0.0%` 命中（直到 Turn-2 才补存 4 Mamba = `33.08 MB`）。引入 opt-in 对齐补丁（`VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`）在 Turn-1 预钉 `round_down(prompt - 1, mamba_align_size)`，100% 长度一次落盘全量 `573.75 MB/req`（`298.35 GB`）。
  3. **端到端严格同源 A/B 实证（`520×26.73K`, `c=64`, `0` 错）**：

| 臂位（8× Ascend 950DT, `520×26.73K = 13.90M tok`） | R1 落盘 | R2 回载 | R2 外部命中率 | R2 墙钟 | R2 TTFT P50 | R2 TTFT P95 | 26.7K 捞针无损 |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Pure HBM Only** | `0 GB` | `0 GB` | `0.0%` | `81.52 s` | `3,682.2 ms` | `8,948.4 ms` | `520 → 518` (`0` 错) |
| **L2 `1.084 TiB` Slab-Packed（未开 Mamba 对齐）** | `281.15 GB` *(缺 Mamba)* | `0.00 GB` | `0.0%` | `84.10 s` | `3,959.9 ms` | `9,201.2 ms` | `519 → 518` (`1` 错) |
| **L2 `1.084 TiB` Slab-Packed + Mamba 对齐** | **`298.35 GB`** *(10 QSA+4 Mamba)* | **`298.35 GB`** *(100%)* | **`95.77%`** *(理论上限)* | **`46.88 s` (`-42.5%`)** | **`1,427.2 ms` (`-61.2%`)** | **`1,752.7 ms` (`-80.4%`, `5.11×`!)** | **`519 → 519`** (`518/520` 逐字一致, `0` 错) |

  - 实测 8 卡聚合 Host↔NPU DMA 带宽：**D2H 写盘 `397.4 GB/s`**（单卡均 `49.7 GB/s`、峰 `58.5 GB/s`），**H2D 回载 `400.6 GB/s`**（单卡均 `50.1 GB/s`、峰 `54.5 GB/s`）。
  - **4 桶全余数（`(ptok//640) % 4 ∈ {0,1,2,3}`）2 卡同源实证**（`64` 租户 = `16`/桶，超单卡 `36` 租户 HBM 容量）：Stock（`ALIGN=0`）仅 `mod4==0`（`26,190 tok`）命中 `97.75%`（`806ms`），其余 3 桶（`mod4 ∈ {1,2,3}`）全部 **`0.0%`**（`6,184–6,871ms`，R2 聚合仅 `24.74%`、墙钟 `51.97s`）；开启 `VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1` 后 **4/4 全桶分别达 `97.75% / 95.42% / 92.49% / 90.18%`（100% 触达各桶理论上限）**，R1/R2 存取完全守恒（`34.99 GB == 34.99 GB`, `0.0 GB` 二次补写），聚合命中跃升至 **`94.01%`（`3.80×`）**、R2 墙钟缩短至 **`14.58s`（`3.56×`）**，单桶 TTFT 加速 **`4.20×–5.83×`**。

### 5. Wave 4B–4H 终极封顶实证（`MTP=2` 无损认证 × 3/3 全 SLA 通关 × `4P+4D URMA+L2` 三跳 × `246K` 单卡 `O(1)` 解码）
- **`MTP=2` + 5 层无损优化栈全量 2,374 题 MME 认证**：直连 0 错全量得分 **`2,170.06 / 2,800`**（`+0.30%` vs Pure Stock `2,163.47`），逐题 **`parsed_match = 94.44%`**（`>=90%`）、首三字 **`86.73%`**（`>=80%`）、Yes 率 `32.65% vs 32.81%`、`0` 错。
- **8 卡 Suite 2 全部 3 大商业场景 3/3 全 SLA 通关冠军榜**：
  - **`online_chat C=1,024`（`DP=8 + MTP=2`）**：**`10,928.6 tok/s`（`1,366.1/card`, PASS!, `+31.3%` vs `MTP=1`）**，`TTFT95 1,410ms`、`TPOT95 13.56ms`（`77.1 tok/s/u`）、`ITL99 99.7ms`；
  - **`coding_agent C=512`（`DP=8 + MTP=2`）**：**`8,832.1 tok/s`（`1,104.0/card`, PASS!, `+52.9%` vs `MTP=1`）**，`TTFT95 1,419ms`、`TPOT95 12.45ms`（`81.9 tok/s/u`）、`ITL99 73.0ms`；
  - **`rag_longctx` 16K–34K `C=256`（`5P+3D DEVICE_URMA + MTP=2 + skew=12`）**：**`3,517.4 tok/s`（`439.7/card` goodput / `468.5 raw/card`, PASS!）**，`TTFT95 3,951ms`、`TPOT95 13.20ms`（`77.0 tok/s/u`、`C=64` 达 `132.5 tok/s/u`）、`ITL99 43.1ms`；同开 `MTP=2` 对比 `DP=8 MTP=2`（全灭、`C=256 raw 377.9/c`、`ITL99 608.1ms`）实现原始吞吐 **`+24.0%`**、解码快 **`2.59×`**、降抖 **`14.1×`**！
- **`MTP=2` vs `MTP=1` 并发交叉点（`~100–120 req/die`）**：在线 SLA（`c=1` `169.4 tok/s/u`、`c=512` `31,693 vs 30,013`）`MTP=2` 全胜；超并发离线洪峰（`c=1,024..3,072`）`MTP=1` 反胜（`71,599 vs 45,174 tok/s`, `13.18M vs 11.05M tok/MW`）。
- **`4P+4D DEVICE_URMA` PD + `555 GiB` Slab L2 + `MAMBA_OFFLOAD_REPLAY_ALIGN` 三跳同源 A/B**（`280×26.73K = 7.48M tok`, `1.94×` P HBM 溢出, `hbm_hit=0%`, 宿主余 `849 GiB free`）：R1/R2 全量存取 `160.65 GB`，**外部命中 `95.77%`（理论上限）**，对比 Pure HBM 实现 R2 墙钟 **`-52.7%`（`71.62 → 33.88s` / `2.11×`）**、TTFT P50 **`-72.2%`（`5,379 → 1,495ms` / `3.60×`）**、**TTFT P95 `-80.1%`（`10,419 → 2,072ms` / `5.03×`）**、`279/280` 三跳逐字无损、`0` 错。
- **单卡 `19K → 246K` (`~256K`) 超长上下文标定**（`MTP=2`）：`19.1K`（`1.06s` / `4.53ms`）→ `76.1K`（`3.41s` / `4.52ms`）→ `126.1K`（`5.92s` / `4.26ms`）→ `188.7K`（`9.33s` / `3.88ms`）→ **`246.1K`（`12.66s` / `4.50ms = 222.2 tok/s/u`）**，全区间近乎恒定 **`O(1)` 解码**与 **`21/21 (100%)` 捞针无损**（同时诚实记录 `c=1` 下 `engram cpu_offload=true` 令 `O27F-A5` 退化为 `~1%`，其 `-31.9%` 主收益集中于 `c>=4` 饱和预填充）。
- **Wave 4J–4M 终局收口（全生产统一栈 + 8 卡 PD 配比帕累托定理 + 上游回流）**：
  - **`5P+3D + MTP=2 + URMA + 694 GiB Slab L2` 全生产统一栈三跳实证**：5 张 Prefill 均以 5-slab 拼入 `134.75 GiB`（余 `725 GiB` RAM），跑 `400×26.73K`（`10.69M` tok，超 5P HBM `1.60×`）实测 R2 墙钟 **`85.47s → 21.17s`（`4.04×`）**、TTFT P50 **`7,902 → 1,866ms`（`4.24×`）**、TTFT P95 **`12,667 → 3,089ms`（`4.10×`）**、`93.61%` 外部命中、`398/400 → 398/400`（`397/400` 逐字一致、`0` 错），活跃整机均功 `5,180 W`。
  - **`4P+4D` vs `5P+3D` vs `6P+2D` 8 卡 PD 配比帕累托定理 & `Sticky-2C` 路由**：实测证实 `4P+4D` 预填充不足；`6P+2D` 在热点前缀数 `< N_P` 时无状态 `hash % 6` 触发 `616` 次冷溢出，切换 **Sticky-2C（Power-of-Two-Choices 粘性双副本）**后溢出暴降 **`-98.9%`（`616 → 7`）**、6P/2D 功算近乎 `1:1`（`694W vs 702W`）且原始吞吐冲至 `495.0 tok/s/c`（`3,960 tok/s`），但 2D 总解码 HBM KV 池仅 `2.71M tok`，`C>=320` 触发解码抢占（`ITL99 303–330ms`）。**`5P+3D`（3D=`4.06M tok` 零抢占）由此被三点实证锁定为 8 卡 950DT 长上下文 RAG 唯一帕累托最优配比**。
  - **上游回流与 Prior Art 归属**：锁页内存整页拼接已以 `NPUOffloadingSpec` 的 `kv_connector_extra_config.pack_pinned_slabs`（opt-in）形态提报上游 PR **`vllm-project/vllm-ascend#27820`**；`blocks_per_chunk > 1` Mamba handoff 丢弃问题同步显式致谢社区先驱 PR `vllm-project/vllm#58413`（`@Lynskylate`/`@orozery` 的 partial-tail 路径），本侧补齐非 partial-tail 场景的 Turn-1 对齐修复与 4 桶 `mod 4` 全硅实证。

### 6. 统一 `1M` 上下文、跨代 `O29A + multistream_overlap` 与智能座舱 `Auto-Bench 1.0` 实证
- **单卡 96 GiB In-HBM `1M` 窗口实测（`engram cpu_offload=false`, `MTP=2`）**：可用 KV 达 **`34.84 GiB`（`1,570,964` tokens = 单卡并发 `1.50×` 1M 上下文）**；`136.5K`（`6.44s` / `5.74ms`）→ `272.9K`（`13.85s` / `5.86ms`）→ `545.7K`（`31.43s` / `6.44ms`）→ **`897K` PD 端到端（`76.04s` / `5.12ms = 195.3 tok/s/u`）** → **`1,027,075` tok (`1M`)（`101.28s`）** 全档 100% 捞针 PASS；超限请求由纯 Rust `rsi-pd-router` V2.14.2 网关 **`12.4 ms`**（引擎 `452 ms`）返回 `HTTP 400` 零崩溃。
- **跨代 `O29A + multistream_overlap_shared_expert=True` 物理边界（含 PR `#27404` BF16 `validate_consistency()` 容差修复）**：同卡严格 A/B 实测在 950DT 上全 5 档并发（`c=1/4/16/32/64`）纯 Decode ITL 一致提速 **`+1.1%`–`+3.8%`**（`c=1` 不开 `static_kernel` 冲至 **`208.8 tok/s/u`**, `4.79ms`；`c=64` `12.03 → 11.68ms` / `+3.0%`），因 Prefill 同步略增 `+31..105ms`，**在 PD 分离中仅对纯 Decode (`D`) 节点开启、Prefill (`P`) 保持关闭**；对照 Atlas A3 (`910C`) Decode 中性（`±1.3%`）。
- **8 卡 `5P+3D DEVICE_URMA + 1M + rsi-pd-router V2.14.2` 智能座舱 `Auto-Bench 1.0` 全套实测**：
  - `Auto-T1`（5 轮中位 720P 环视）：`0/1/2/4/6` 图分别 **`153.4 / 194.7 / 195.6 / 204.5 / 206.8 ms`**（6 路环视较 16 卡 A3 `831.6ms` 快 **`4.02×`**）；
  - `Auto-T2`（4K COVESA 缓存卫生）：置首 `P95 1,753.4ms` → 置尾 **`259.2ms`（`6.76×` 压降）**；
  - `Auto-T3`（`512K` 混压 `c=32` 短流防头阻）：`512K` TTFT `34.1s` 且同池短流 `P95` 仅 **`931.4 ms`**（较 A3 `10,710ms` 低 **`11.5×`**）；
  - `Auto-T5`（200 题车控 FC）：思考档（`mt=1024`）**`200/200 (100%)`**（P50 `1,423ms`）；裸关思考档（`mt=256`）`163/200 (81.5%)` 存在 `36` 例口头“假执行幻觉”，与 A3 结论跨代一致；
  - `Auto-B1`（`60%` 车控 + `25%` TTS + `15%` 720P 多图混合流爬坡）：`c=96` 冲至 **`93.85 QPS`（`512/512` 零错，多图 `img P95 817.8ms` 远低于 `1,500ms` SLA）**，单卡 QPS 密度达 16 卡 A3 的 **`4.75×–5.89×`**。

## 何时别用 / 负优化与反例边界（No-Gain & Caveats）
1. **TextGR FRACTAL_NZ 阈值勿放宽至 `<= 16384`**：`max1024` 为 950DT 甜点，放宽至 `<= 16384` 会导致长文/大批量 prefill 吞吐退化 **`-6%` 至 `-20%`**。
2. **严禁对稠密层再叠在线动态 `W8A8`（`O32-A5`）**：在 `c=1..384` 全区间均劣于原生无损 BF16 + `weight_nz_mode=2`。
3. **`static_kernel + super_kernel` 仅限低/中并发（`c <= 128`）**：`short_c1` 冲至 `200.9 tok/s/u`、`16k_warm_c128` 暴涨 `+33.0%`（`4,070 tok/s`），但 `c=256..384` 触及 HBM/Cube 墙后 **0 收益**（`9,212 vs 9,439 tok/s`）却额外耗费 `~15 min` 冷编，8 卡大批量场景直接跳过。
4. **Engram PLE `cpu_offload=true` 慎用于多卡在线 SLA**：8 进程共享主机 DRAM 会造成严重争抢，仅适用于 `c=320..384`/卡 的单波离线洪峰（需要 `55.3 GiB` 大 KV 避免拆波）。
5. **切勿省略 `--pid=host` 或沿用 `32K max_model_len`**：缺 `--pid=host` 会令 `uvb_poll_window_thread` 绑核失效；`32K` 上限在真实 34K RAG 混合流会触发 HTTP 400 拒单（升 `65536` 零错无 HBM 惩罚）。
