---
title: "PD 分离弹性重绑、MTP×HBM 带宽拐点、分块预算与视觉入图跨硬件物理定律"
domain: inference
granularity: L2
accelerator: [gpu, npu]
chip: [h100, 910c, 950]
interconnect: [nvlink, hccs, roce]
bottleneck: [queueing, compute, memory-bw, memory-cap, launch-bound]
model_arch: [moe, vlm]
hardware: "NVIDIA 8×H800 (141GB NVLink) / Atlas A3 (8-Card 16×910C 64GB HCCS) / Atlas A5 (8×950DT 96GB)"
stack: "vLLM 0.36.0 / vLLM-Ascend (v0.36.0) / NixlConnector / MooncakeConnectorV2 / MemFabric / Rust SR-BRing Router"
os_env: "Linux x86_64 & aarch64"
status: verified
updated: 2026-12-29
tags: [pd-disaggregation, kv-both, full-decode-only, mtp, hbm-bandwidth, chunked-prefill, mbt-6400, engram, vit-cudagraph, vit-5bucket, static-kernel, aicpu-fallback, gdn-prefill-checkpoint, pure-p, tidal-inverted-u, cold-rebind-prefill, swing-count, min-d-prefill-floor, sort-free-partition, drain-502-keepalive, dispatch-bound-bubble, moe-quant-reuse, ple-prepack, dynamic-mtp-aclgraph, cross-hardware]
sources:
  - cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md
  - cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md
---

# PD 分离弹性重绑、MTP×HBM 带宽拐点、分块预算与视觉入图跨硬件物理定律

## 一句话结论
> 跨 NVIDIA H800（`3.35 TB/s`）、Atlas A5（`2.40 TB/s`）与 Atlas A3（`1.60 TB/s`, 64GB）三代硬件同口径实证确立十四条可复用系统律：**① 凡可能重绑为 Decode 的 `kv_both` 摆动卡必统一 `FULL_DECODE_ONLY`（禁 `--enforce-eager`）**；**② 反应式外置扩缩必致高频抖振，原生潮汐阈值服从狭窄倒 U 律（A5 `D_REQS`: `24 < 36 >> 48`），且 8 卡总算力边界下挪卡无法突破 Prefill 天花板**；**③ `MTP × HBM 带宽` 跨硬件拐点与昇腾双代统一 `MTP=1` 黄金甜点**；**④ `PREFILL_MBT` 须对齐 Mamba/GDN 块边界防车队效应（A3 完整四点倒 U `5120 [69.42] < 6400 [69.91 #1!, 10×640] > 8192 [69.33 high] >> 16384 [62.99]`；H800 锁 `8192`），且 64GB A3 必开 `ENGRAM_CPU_OFFLOAD=true`**；**⑤ `ViT-5B [256,512,1024,4096,8192]` 小分辨率视觉桶 + 纯 Prefill 解耦在 `MTP=1` 下消除 `4.27×` padding 浪费**（A3 `adv_mm +6~+7` 至 `83.45–84.31 A` 并首次解锁全 8 子集 `conf=high`）；**⑥ 跨代核函数反转须由 `HardwareProfile` 分代管控**（`#26755` A5 `-31.9%` vs A3 `-0.55`），叠加 `#28881` 免重编译降抖与设备 Event 自标定 `16/16` 零误回退；**⑦ 严查隐蔽 AI_CPU 回退并拒绝静态盲改**（`qsa_meta` Triton + `torch.where` 替 `masked_fill_` 跨代普适净胜，证伪 `ple.py` `repeat_interleave` `-6.7×`）；**⑧ `gdn_internal_prefill_checkpoints` 须遵守 `pure_p` 角色解耦与单卡并发密度拐点律**（A5 1-Die `-43.4%` / A3 `6 req/die` `+1.14` vs A5 `14 req/die` `-19%` 峰值吞吐）；**⑨ 弹性 `SWING_COUNT` 倒 U 律（A3 锁死 `SWING=2`）、`MIN_D=2 / 6P+2D` Prefill 产能刚需律、Keep-Alive 排空 502 根治（`.pool_idle_timeout(3s)` + 响应头前单次健康重选实现 `11,424 req / 16` 重绑 **0×502**）与重 Decode 首段 `5P+3D` 重力进入律**（`S52 rebinds=0` 静态 `6P+2D` 仍 `37.09 D` vs `5P+3D` 首段进入 `50.86 D / 1.78×`）；**⑩ `vllm-ascend#29137` CPU 侧免排序单次 H2D（`6feade1e48`）跨代正收益**（16-Die 4,896 req 0 错，`maxTPOT95 -0.42 ms`、`tidal +1.17`，消除设备侧 `3× nonzero` CUDA D2H 陷阱）；**⑪ `vllm-ascend#28749` `static_kernel` 在 `W4A8 + MTP=2 + GDN` 触发 AI Core `ERR00100/507015` 崩溃，禁直接合入**；**⑫ Atlas A3 2K Prefill `198.2 ms (49.8%)` 气泡 100% 为 Launch/Dispatch-Bound（`794` 个 `0.1–1 ms` 碎 gap 占 `74.5%`，ATen 分配/视图 churn 主导，非 AI_CPU）**；**⑬ 稳态 Decode 融合律：`QUANT_REUSE=1` 降 fused MoE `-9.1%` / ITL `-3.5%`、`PLE_PREPACK=1` 降 `Transpose -33%`（不降 `Cast`）**；**⑭ MRV2 动态 MTP `q=1` 预捕实现 `k=2→1→0→1→2` 0 `KeyError` / 0 重捕图税 100% FULL ACLGraph**。

## 适用前提（When to use）
- **主导瓶颈**：PD 分离弹性集群中重绑后尾延迟突增、长短混跑队头阻塞、潮汐相变 TTFT 激增、多模态 `25 ms` TPOT 红线违约或 64GB 显存受限导致 KV 抢占驱逐。
- **适用架构**：混合 GDN/稀疏 Attention MoE VLM（如 35B-A3B 类多模态模型）在多卡 PD 分离（`NixlConnector` / `MooncakeConnectorV2` / `MemFabric`）与前缀亲和路由（`SR-BRing` + `Auto-SJF`）下的集群部署与调优。

## 十四条跨硬件物理定律与关键配置

### 1. `kv_both` 摆动卡 `FULL_DECODE_ONLY` 铁律（引擎编译配置不对称根因）
- **机理**：PD 弹性重绑（`kv_role=kv_both`）仅动态切换路由角色，**不改变引擎启动时固化的编译图模式**。若初始 P 卡以 `--enforce-eager` 启动而 D 卡用 `FULL_DECODE_ONLY`，一旦 P 卡被重绑入 D 池，即以纯 Eager 模式执行 Decode，拖垮整池 TPOT P95（H800 实测从 `~5–6 ms` 恶化 `~6×` 至 `~35 ms`，综合分跌 `-4.76` 分；全 8 卡统一 `FULL_DECODE_ONLY` 后历经 `29` 次重绑 TPOT 全程稳守 `5–6 ms`）。
- **铁律**：**凡具备重绑为 D 能力的 `kv_both` 摆动卡，跨 H800/A3/A5 必须统一启用 `FULL_DECODE_ONLY`，严禁 `--enforce-eager`**；仅永不转岗的纯静态 P 卡可按需保留 Eager。

### 2. 反应式外置扩缩抖振与 8 卡物理边界
- **机理**：同一子集内请求天然呈 Prefill↔Decode 高频交替。外置脚本按瞬时 P/D 队列比触发 HTTP drain 重绑时，低阻尼（`1s tick / confirm=2 / cooldown=6s`）导致 `29` 次拓扑振荡（每 `~8s` 在 `2P6D↔5P3D` 反复横跳，tidal TTFT 飙至 `14.3 s` 且引入 drain 竞态错，反低于静态 `-5.93` 分）；强阻尼（`cooldown=30s / confirm=5`）则退化为 `0` 次重绑等效静态。同时在 8 卡总规模下，重绑只转移卡数不增总算力，tidal P 相位（12–16K 冷输入）的物理瓶颈仍是 Prefill 算力。
- **铁律**：弹性控制必须内置于原生路由层，采用 **SLO 门控 + 持续 tick 确认 + 硬保底（`MIN_P`/`MIN_D`）**，严禁外置反应式追逐瞬时队列比；评估潮汐收益须计入总卡数物理边界。

### 3. `MTP × HBM 带宽` 跨硬件拐点与昇腾双代统一 `MTP=1` 黄金甜点
- **机理**：MTP 在 Prefill/Decode 阶段引入额外草稿前向与校验开销，同时凭每步多吐 token 缓解 HBM 带宽瓶颈。最优投机步数取决于**无投机 TPOT P95 与业务 SLA 红线（`25 ms`）的裕度**以及**草稿步数带来的边际接受长度 vs 步长膨胀**：
  - **高带宽卡（NVIDIA H800, `3.35 TB/s`）**：关 MTP（`MTP=0`）使 TPOT95 仅从 `9.3 ms` 升至 `12.6–13.9 ms`，仍距 `25 ms` 红线有 `>11 ms` 裕度，省去 P 侧草稿税纯赚 TTFT（`c=96` `tidal 46.2% → 59.4%` `+13.2pp`，综合 `76.11 → 77.05 B`；`c=64` 锁定静态 `5P+3D` 全 `FULL_DECODE_ONLY + MTP=0 + mnbt=8192 + AUTO_SJF` 实现首个 `conf=high / 0 错` 封板锚点：7 场景 `79.90 B` / 8 场景 `78.69 B`，`tidal 70.1%`）。
  - **中带宽卡（Atlas A3 910C, `1.60 TB/s`）**：16-Die 实测 `MTP=0` 虽削减 P 侧 TTFT，但 Decode TPOT95 全线跃升至 `29.05–33.64 ms`，**直接击穿 `adv_multimodal 25 ms` 硬红线**（SLA `79.3% → 3.3%`，7 场景暴跌至 `57.66 C`）；而在消除早期 `S49D` 漏传 6 项环境变量混淆后，100% 精确同配（`PRESET=s49a_champion` + P 侧 `PureMtpOpt`）实证 **`MTP=1` 反超 `MTP=2` 成为绝对甜点**：`S50D/S50E` 达 `67.59 / 67.61 C (medium)`，`S51A/S51B` 升至 **`67.69 C` 新高（6 轮 `67.64 C`）**，稳胜同配 `MTP=2`（`S50C 66.99 C med` **`+0.70`**），完整确立 A3 真实曲线 **`MTP=1 [67.69] > MTP=2 [66.99] > MTP=0 [57.66]`**。
  - **高带宽 NPU（Atlas A5 950DT, `2.40 TB/s`）**：在 `v0.36.0` + 3 桶 ViT CG + Prefill 解耦同配矩阵上同步走出倒 U 甜点——**`MTP=1`（`S31 76.00 B`，`Eff 67.86` 新高，`TPOT95 9.74–11.61 ms` 反低于 `MTP=2`；`S31+S33` 6 轮 `75.62 B`，`Eff 67.81` 六轮新高）> `MTP=0`（`S30 75.32 B`，`SLA 80.52` 历史最高，`adv_multimodal 100.0%`，`TPOT95 14.4–17.1 ms` 未穿墙）> `MTP=2`（`S28+S29 75.07 B`）**。
- **起服红线**：在 vLLM 中禁用 MTP 必须**整体省略 `--speculative-config`**；显式传入 `num_speculative_tokens=0` 会触发 pydantic `gt=0` 校验直接起服失败。

### 4. `PREFILL_MBT` 块对齐四点倒 U 律（A3 锁死 `6400` / H800 锁死 `8192`）与 64GB 卡 `ENGRAM_CPU_OFFLOAD=true`
- **Atlas A3 `PREFILL_MBT` 四点倒 U 与 Mamba 640-block 对齐**：在 H800 上，开启 `MTP=0` 后 `max_num_batched_tokens=16384` 引入 chunk 队头阻塞反降（`77.05 → 76.37 B`），锁死 **`8192`**。在 Atlas A3 16-Die（`SWING=2` + `ViT-5B`）上，四点单变量扫描完整闭合严格倒 U 曲线：**`5120 (S60B 69.42 C med, maxTPOT95 22.15 ms) < 6400 (S61A 69.91 C med #1!, 8s 67.40 C, SLA 79.73) > 8192 (S59B 69.33 C high, max_sp=11.0%) >> 16384 (S60A 62.99 C, mixed 59.2%, tidal 38.7%)`**——物理根因在于 **`6400 = 10 × 640`** 精确整数倍对齐 Mamba/GDN `640-token` checkpoint 块边界、消除末尾跨块截断浪费，而 `16384` 触发 `~1.5s` 车队效应与严重短长混跑头阻。
- **64GB HBM 容量边界（`ENGRAM_CPU_OFFLOAD=true`）**：Atlas A3 16-Die `v0.36.0` 上单变量关闭 Engram CPU 卸载（`ENGRAM_CPU_OFFLOAD=false`）虽在轻 KV 场景小幅受益（`basic_short_chat +3.2pp`、`adv_multimodal +3.3pp`），但挤占 KV HBM 池触发重 KV 场景抢占/驱逐，导致 `high_mixed_interference -8.9pp`（TPOT `+4.25 ms`）、`high_tidal -5.9pp`（TTFT `+984 ms`），7 场景净亏 **`-1.59` 分**（`66.17 → 64.58 C`）。64GB 卡必须锁定 `ENGRAM_CPU_OFFLOAD=true`。

### 5. `ViT-5B [256,512,1024,4096,8192]` 小分辨率视觉桶无损加速律与 Prefill 解耦协同
- **机理与实证**：早期 3 桶 `[1024,4096,8192]` 在 `MTP=1` 下已具强正收益（A5 去 ViT 图 `S32 -2.65` 分、冷抖放大至 `sp=106.9%`），但最小桶 `1024` 对在线常见 `320×180`（仅 `240` patches）造成 **`4.27×` 视觉 padding 算力浪费**。补齐小分辨率视觉桶升级为 **`ViT-5B [256,512,1024,4096,8192]`** 后，无损消除 padding 浪费：① **Atlas A3 16-Die** `adv_multimodal` 暴涨 **`+6~+7` 分**（`S58C 82.59 A` / `S59A 84.31 A` / 6 轮均值 `83.45 A` vs `S57` 6r `77.37 B`），推升 6 轮均值至 `69.58 C`（`S58C 69.72 C med`），并助 `S59B` **首次解锁 A3 16-Die 全 8 子集 `conf=high`（`69.33 C, max_sp=11.03%`）**；② **Atlas A5 8-Die**（`S50`）0 错复核 `adv_multimodal 92.57 S (98.5% SLA, sp=10.9%)`。

### 6. 跨代核函数反转定律（`HardwareProfile` 分代管控）、`#28881` 免重编译降抖与设备 Event 自标定
- **跨代核函数反转定律（`#26755 state_v_first=False`）**：GDN Prefill 消除边界状态转置在 **Atlas A5 (`arch35`)** 上显著提速 **`-31.9%`**，但在 **Atlas A3 (`arch22`)** 16-Die 同配对照（`S50A 62.51` vs `S50B 63.06`）上因长 Prefill 访存/布局特征差异反而产生 **`-0.55` 分**净负收益。**铁律**：任何依赖芯片微架构访存/矢量吞吐比的核函数优化严禁跨代全局硬开，必须通过上游 `HardwareProfile` 能力位分代管控。
- **`#28881` QSA Triton 免重编译降抖**：在 `2026-12-28` 主线镜像（合入 `vllm-ascend#28881` Avoid QSA Triton recompilation when request counts change）上，Atlas A3 16-Die `S51A/S51B` 将 `high_hotspot_skew` 轮间极差压至 `2.0%–6.9%`、`high_mixed_interference` 极差从 `16.8%–36.4%` 骤降 **7–15×** 至 `2.4%–5.5%`，**7/8 非多模态子集全部达成 `spread <= 6.9%`（`conf=high` 级稳态）**。
- **TextGR 设备 Event 累时自标定 `16/16` 零误回退**：将 `#28171` 持久核启动扫描计时由 CPU 墙钟（16 进程并发冷启竞争导致 `S48A` `13/16` 超 `100 ms` 误回退）改为 **NPU 设备 Event 累时**后，16-Die 并发实测 **`16/16 (100%)` 零误回退**，均在 **`8.5–10.6 ms device / 16.9–21.0 ms wall`** 内一致自动选出最优阈值 `R*=1024`。

### 7. AI_CPU 隐蔽回退排雷律（Profiler 调用栈定案 + 微基准反证）
- **机理**：在昇腾 NPU 上，缺失定制 Triton 元数据路径（如 `qsa_indexer.py:510` 漏带 `qsa_meta.py`）或对 `int64` 索引/掩码张量调用 `masked_fill_` 会静默回退到 `AI_CPU`（实测 `aclnnSearchSorted 85.5 us`、`aclnnInplaceMaskedFillScalar_MaskedFillAiCpu 79.6 us`），打断 AI Core 流水线并放大多模态/长文尾抖。
- **实证解法**：接入 `qsa_meta.py`（7/7 边缘用例 `torch.equal`，`13.01×` 提速 `1496→115 us`）并将 `lightning_indexer.py:178` / `qsa.py:1439,2258` 的 `masked_fill_` 改为 `torch.where`（`-60%` wall，`int64` `53.6 us AI_CPU → 2.5 us AI_VECTOR_CORE`），1-Die Re-Profile 实现两类 AI_CPU 算子 **0 calls**；16-Die 集群（`S53A`）综合跃至 **`68.17 C (medium, max_sp=18.0%)`**，`adv_multimodal` 跃升至 `86.72 A (+3.44, sp 34.8%→5.3%)`。

### 8. `gdn_internal_prefill_checkpoints` 的 `pure_p` 解耦与单卡并发密度拐点律
- **机理与 A5 `chunk32` 数值修补**：混合 GDN 架构关闭内部 Prefill Checkpoint 时，调度器会在 `640` 块边界将 `>640 tok` 请求拆成 **2 次完整 40 层 Eager Prefill**；解锁 `gdn_checkpoint.py`（含通过 `HardwareCapability.FLA_GDN_PREFILL` 放行 A5 并修复 `gdn.py` `chunk32` 路径下误置 `output_raw_beta=False` 引发的双重 sigmoid 静默数值 Bug）后，单卡冷 Prefill 显著提速——A3 1-Die `2.2K` `-43.1%`（`467.1→265.6 ms`），A5 1-Die `2.8K` **`-43.4%`**（`281.5→159.2 ms`）、`11K` `-28.6%`、`22K` `-22.2%`。
- **`pure_p` 角色解耦与单卡并发密度拐点铁律**：
  1. **角色解耦**：该开关只能开在永不转岗的纯 Prefill 卡，严禁开在 `kv_both` 摆动卡（A3 全 12P+B 开 `S53B/C 67.74 C` 引发多模态 `TPOT95 19.1→23.4 ms` 抖动，收窄为 `pure_p` 后 `S54A/B` 达 `69.06 C med`）；
  2. **并发密度拐点**：在 **中低并发（A5 1-Die `-43.4%` / A3 `6 req/die` `pure_p` `+1.14`）** 下靠消除第 2 次 40 层整网派发强赢；但在 **高并发（A5 `14 req/die`, `S41 74.73 B`, `-1.84` vs `S36` / `-1.40` vs `S42`）** 下，因 AscendC/FLA 核尚未实现单遍原位输出 checkpoint state，`_run_fla_prefill` 触发 2-pass + 多 span `torch.cat` 额外派发，导致纯 P 卡峰值 prompt 吞吐从 **`36,015 → 29,167 tok/s (-19.0%)`**。**铁律**：高并发场景默认关闭 `gdn_ckpt`（仅保留跨代普适净胜的纯 AI Core `qsa_meta + torch.where` 基座，`S42` 刷出 A5 `v0.36` 7s/8s `Tput 73.24/72.56` & `Eff 67.88/66.69` 双新高），待单遍原位 checkpoint 核落地后再重开评估。

### 9. 弹性 `SWING_COUNT` 倒 U 律、`MIN_D=2 / 6P+2D` 产能刚需律、Keep-Alive 排空 502 根治与重 Decode `5P+3D` 重力进入律
- **潮汐阈值倒 U 律与 `kv_both` 首次 `D→P` 冷切预热**：A5 实证 `AUTO_REBIND_D_REQS` 存在狭窄倒 U 峰顶（`d=24 [75.95] < d=36 [S36 76.57 / 6r 75.97, tidal sp=1.1%] >> d=48 [70.81, -5.76]`）；且初始留在 D 池的 `kv_both` 卡首次 `D→P` 冷切执行长 Prefill/ViT 会引发 `r=1` 崖跌（`S38–S40` 实锤，放流前预热长文本+多模态 Prefill 并清 APC 为零折中解药）。
- **弹性 `SWING_COUNT` 四点倒 U 律（A3 实证锁死 `SWING=2` 全局峰顶）**：16-Die 集群并发 `kv_both` Rebind 峰值实测仅 **2 卡**；单变量收紧 `SWING_COUNT=6 → 3 → 2` 单调强增至 `S57A+S57B 69.53 C`（`S57B 69.69 C`，`tidal 55.38 C`），再叠 `ViT-5B` + `PREFILL_MBT=6400` 跃升至 **`S61A 69.91 C med / 8s 67.40 C`** 全系新王；进一步缩至 `SWING_COUNT=1`（`S58A`）反跌 `-0.76` 分至 `68.93 C`，锁死 **`SWING=2`** 全局峰顶。
- **`MIN_D=2 / 6P+2D` Prefill 产能刚需律（A5 `S47` 单变量证伪 `MIN_D=3` 假说）**：严格单变量 `A5 S47`（`MIN_D=2 → 3`, `5,712/0 err`, `7s=71.37 B`）刷 4 项 Tier-1/2 新高并压缩方差 `2.46×`，却使 `high_mixed` 反降至 `80.32 A`（`-5.6` vs `S43`）且 `high_tidal` 暴跌 `-18~22` 分至 `28.79 D (22.4% SLA)`，实证 A5 `c=112` 全部 Tier-3 重载场景均强依赖 `6P+2D` Prefill 产能，必须保留 `MIN_D=2`。
- **Keep-Alive 排空 502 根治与重 Decode 首段 `5P+3D` 稳态重力进入律**：
  1. **排空 502 根因与零错误闭环**：弹性重绑排空期间，路由器默认 `reqwest 90s` 连接池保活长于引擎后端 `uvicorn 5s` keep-alive，复用到后端刚关闭的半开连接触发偶发 HTTP 502（诊断臂 `S48/S49` 分别出现 `1/2` 笔 502）。将路由器收紧为 **`.pool_idle_timeout(3s)`** 并增加**响应头发送前的单次健康节点重选**（仅重试连接/读错与 `502/503`，绝不重试真实超时与 4xx/500），实测 `S51+S52` 合计 **`11,424 req / 16` 次重绑达成 0×502**；
  2. **重 Decode 首段 `5P+3D` 稳态重力进入律**：非对称迟滞 `S52`（`d2p=4/4, p2d=12/16`, 0 错）令潮汐段 **`rebinds=0` 静态停留在 `6P+2D`**，其 `high_tidal_phase_shift` 仍仅 **`37.09 D (30.6% SLA, 4.79 QPS)`**，对照以 `5P+3D` 首段进入潮汐的诊断臂 `S49`（`50.86 D, 47.2% SLA, 8.54 QPS`, **`1.78×` 有效吞吐**），彻底证伪「误排空拖垮 tidal」，揭示潮汐波重 Decode 首段需以 **`5P+3D` 稳态重力进入**而非静态卡死在 `6P+2D`。

### 10. `vllm-ascend#29137` CPU 侧免排序单次 H2D 拷贝（`6feade1e48`）跨代正收益与 CUDA 移植陷阱
- **机理与跨代实证**：在 GDN Attention 元数据构建中，消除 `torch.argsort(..., stable=True)` 触发的 NPU `aclnnSort` AI_CPU 同步；演进至终版 **CPU 侧免排序分区 + 单次 H2D 拷贝（`6feade1e48`）** 后，在 **Atlas A3** 16-Die 4,896 req 满压 0 错验核（`S61B 69.68 C med / 8s 67.19 C`），相对设备零拷贝版（`S61A`）压降 **`maxTPOT95 -0.42 ms`**（`23.45→23.03 ms`）、提升 **`high_tidal +1.17`**（`50.40→51.57`），`batch_decode` 与 `longctx_rag` 双达 `100.0% SLA`；在 **Atlas A5**（`S43 73.36 B`）同窗背靠背胜 `S44` **`+0.62` (7s) / `+1.06` (8s)**。
- **跨平台排雷**：`short_conv_attn.py:L415` 残留 `Sort (156.8 us, 0.031%)` 严禁在通用 CUDA 路径上改用设备侧 `3× nonzero()`（会引入 **3 次隐蔽 D2H 同步**）；采用 CPU 侧分区 + 单次 H2D 拷贝或保留原生路径方可跨 NPU/CUDA 安全复用。

### 11. `vllm-ascend#28749` `static_kernel` 跨配置边界（`W4A8 + MTP=2 + GDN` 禁入）
- **实证边界**：上游 `#28749` 仅覆盖 `BF16 + MTP=0`；在 Atlas A3 `W4A8 + MTP=2 + GDN` 栈上开启 `enable_static_kernel=true` 会于首条 128-token 请求触发 AI Core 崩溃 `ERR00100 / EZ9903 (507015)`（`static_kernel_ChunkGatedDeltaRuleFwdPrepare`），仅开 `enable_npugraph_ex=true` 亦使单流 Decode 反慢 `+9.2%`（`14.48` vs `13.27 ms/tok`），故混合量化+投机栈坚持原生 ACLGraph 快轨。

### 12. Atlas A3 2K Prefill 气泡 Launch/Dispatch-Bound 机理定律
- **机理与实证（溯源基座 `4c69fe449` 全量 2K Prefill trace，2,388 device kernels + 13 AI_CPU）**：2K Prefill 墙钟 `398.3 ms` 中 busy 仅 `200.1 ms (50.2%)`、bubble 达 **`198.2 ms (49.8%)`**（`1,927` 个 idle gap），但 **`0` 个 `>10 ms` 大停滞**，**`794` 个 `0.1–1 ms` 碎 gap 贡献 `74.5%`（`147.7 ms`）**，`AI_CPU` 在 gap 内仅占 `1.24 ms`。Host 侧归因显示 ATen 张量分配/视图/拷贝 churn（`empty_tensor 134 ms / as_strided 89.5 ms / empty 66.7 ms / copy_ 45 ms`）主导，且按 next-kernel family 高度结构性分散（Other `58.2 ms` / MatMul `26.7 ms` / TextGR `12.9 ms` / Transpose `11.4 ms`），GDN Prefill 仅占 busy `~2.8%`。
- **溯源边界与突破路径**：该 trace 中的 QSA `masked_fill` AI_CPU 靶点已在 `2af0904187` / `6feade1e48` 中消除（勿误判为当前基线残留）；但**结构性派发受限定论完全成立**——突破 2K 短 Prefill 必须靠**算子融合减核数、热路径缓冲预分配减 host churn 或 Prefill 分档入图**，而非单点微调 GDN。

### 13. 稳态 Decode 融合与权重预排布实证律（`QUANT_REUSE=1` & `PLE_PREPACK=1`）
- **实证（Atlas A3 1-Die 稳态 Decode 55–57 steps，逐字无损一致）**：
  1. **MoE 共享/路由动态量化复用（`QUANT_REUSE=1`）**：在 fused MoE 算子内部复用共享与路由动态量化，压降 **`GroupedMatmulSwigluQuantV2` 均耗 `-9.1%`**（`106.7 → 97.0 us`，`4.27 → 3.88 ms/step`）并降端到端 **Decode ITL `-3.5%`**（`13.93 → 13.44 ms`）；收益发生于 fused op 内部而非独立 `DynamicQuant` 调用次数（三臂均为 `10/step`）。
  2. **PLE 卷积权重预排布（`PLE_PREPACK=1`）**：将 **`Transpose` 调用压降 `-33%`**（`3.14 → 2.11 calls/step`，`50.8 → 32.1 us/step`），同时证伪「PLE prepack 可消减 `Cast`」（三臂 `Cast` 均保持 `103.4/step` 未变）。

### 14. MRV2 动态 MTP（`q=1` 预捕）零切换税 FULL ACLGraph 与多模态双门控定律
- **机理与实证**：在 MRV2 架构下，启动期一次性预捕全部档位计算图（含 `q=1` 零投机回退图：CUDA FULL `13/13` + Prefill FULL `13/13` + Decode FULL `21/21`，总耗时 `12 s`），运行时按并发梯队与接受率 EMA 动态升降投机步数 `k`。Atlas A3 1-Die 实机验证覆盖 **`MTP=2`（`k=2→1→0→1→2` 完整 5 相位升降）** 与 **`MTP=1`（`k=1→0→1` 3 相位升降）**，全程达成 **0 `KeyError` / 0 eager fallback / 0 graph miss / 0 运行时重捕图** 零切换税无损运行。
- **零投机免税与多模态双门控**：① 启用 `skip_draft_prefill_on_zero=True`（DP=1）可消除 `k=0` 时的草稿 Prefill 税，令高并发降档贴近纯静态 `MTP=0`；② 多模态低并发若需保留投机红利，仅关 `disable_on_encoder_active=False` 仍会被第二道门 `mm_ratio_threshold=0.5`（`reason=mm_ratio`）强切 `k=0`，须同步将 `mm_ratio_threshold > 1.0` 并交由 `batch_tier + min_accept_rate` 精细控档。

### 15. 统一生产多模态预热（`MM_WARMUP_PER_PREFILL=2`）、`idle_home` 稳态重力与广谱派发受限单算子融合反例
- **统一生产多模态预热律**：放流前对每台 Prefill 直发 `2` 帧 + 经路由 `1` 帧 `320×180` 图像并重置 APC（`apc_reset=True`），消除 `1.8–2.0 s` 首帧编译毛刺而不污染前缀缓存——**Atlas A5 `S54`** 将 `adv_multimodal` 波动由 `16.3%` 压降 **27× 至 `0.6%`**（`92.68 S high`，7s `75.10 B` / 8s `73.05 B`），**NVIDIA H800**（`NixlConnector image-first`）达成全 8/8 `conf=high`（7s `79.88 B` / 8s `78.51 B`，`adv_mm 64.27 C`），**Atlas A3** 叠合 `QUANT_REUSE=1`（`S62B 69.92 C`，降功耗 + `S63` MME `2166.61` 无损）。严禁将预热队列与旧冷启跑次混榜（防 `MIXED_WARMUP_COHORT`）。
- **`idle_home` 稳态重力靶点**：高压波过后路由在空闲窗口按 `--auto-rebind-idle-home-p` 自动回归稳态主场——A5 锁定 **`idle_home=5/1`**（`S53 +1.17`、`S54 tidal +8.94`）；A3 实证 `12/1`（`S63A 69.39`）过激回拉伤多模态，调松至 **`idle_home=11/1`**（`S63B 69.79 / 8s 67.34` 并列 #1，7/8 `conf=high`，`adv_mm 83.05 A high`）为最优平衡点。
- **广谱派发受限下单一算子融合负结果（`+8.2%`）**：在 2K Prefill `~198 ms` 广谱碎 gap（跨 GDN/QSA/PLE/MoE）下，单一算子融合（GDN `fused_qkv_norm`）暖尾实测反慢 **`+8.2%`**（排除 JIT），坐实必须走 Prefill 图化捕获（ACLGraph / PIECEWISE）而非零散单算子融合。

### 16. 双平台 30m 长稳、Dynamic MTP PD 边界、`#27902` vs `#29041` 二分与三机型实测物理屋顶线
- **双平台 30 分钟快速长稳律（0-err / HBM +0 MB）**：生产级弹性 PD 集群在高频重绑下须验证 Host RSS 斜率与 HBM 零归位——实测 **Atlas A5 `S54`** 达成 `28,512/28,512` 0 错、`57` 次重绑 `0×502`、Host RSS TTE **`1,470.7 h`**、HBM `+0 MB`；**Atlas A3 `S63B`** 达成 `27,360/27,360` 0 错、`91` 次重绑 `0×502`、Host RSS OLS **`-8.96 KB/req`**（TTE `INF`）、HBM `+0 MB`。
- **Dynamic MTP 仅利单卡混部，PD 分离生产集群稳守静态 `MTP=1`**：跨双代实测 **Atlas A3 `S64`**（`52.39 D / 51.40 D`, `P_DYN_ACTIVE=0/10`, `-17.40` vs `S63B`）与 **Atlas A5 `S55`**（`52.04 D / 51.93 D`, `-23.08` vs `S54`）一致证明：PD 分离已解耦 P/D 负载，生产集群启用 Dynamic MTP 反致严重 SLA 退化，应锁定静态 `MTP=1`。
- **`#27902` (Union GBSA LI Block ID Reuse) 纯正收益 vs `#29041` (`gdn_ckpt=1`) 线上混压负边界**：A5 精确二分证实 `#29041` 仅利 128K 超长单请求，在线上混压 PD 集群反降 `-2.04 / -1.68` 分（`S56 73.22 B`），而单开 **`#27902` ONLY** 推升 **`S56B`** 至 **`75.26 B`** 全时新高（`S56B-r3 74.25 B`, `6/7 high`；较 `Stock mm2 36.28 D` **`+38.98` / `2.07×`**；饱和拐点 `adv_mm c=344 SLA 92.3%`、`high_mixed c=104 SLA 99.04%`）；另 INT8 `QUANT_REUSE` 在 A5 `W4A8MXFP` 路径由三守卫安全跳过。
- **三机型实测物理屋顶线校准（BF16 GEMM / MoE Grouped GEMM / HBM STREAM / Ridge Point）**：**Atlas A3** `302.3 / 248.9 TFLOPS`, `1.191 TB/s`, Ridge `253.8`；**Atlas A5** `397.7 / 362.7 TFLOPS`, `3.117 TB/s`, Ridge `127.6`；**NVIDIA H800-141G**（HBM3e `4.80 TB/s`）`704.9 / 632.1 TFLOPS`, `4.222 TB/s`, Ridge `167.0`。跨硬件 MFU/MBU 归一必须采用实测屋顶线与 HBM3e 真值分母，杜绝旧 spec 漂移。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | `kv_both` 编图 | `MTP` 最优档位 | `PREFILL_MBT` | `ENGRAM_CPU_OFFLOAD` | 3 桶 ViT CG + 解耦 & 跨代核策略 | 实证状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA H800 (`h100`, `141GB`, HBM3e `4.80 TB/s` / 实测 `4.22 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | `c=96/tidal` 选 **`MTP=0`**（`T-67` 统一预热 8/8 `high` `79.88 B`）；纯峰值 `c=64` `MTP=2`（`83.38 A`） | **`8192`**（`16384/32768` 反降） | `false`（141GB 宽裕） | N/A（CUDA 路径，实测屋顶线 `704.9 / 632.1 TFLOPS`, Ridge `167.0`） | `verified` |
| Atlas A5 (`950`, `96GB`, 实测 `3.12 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` + `.pool_idle_timeout(3s)`+响应头前单次重选（0×502）+ **`MIN_D=2` & `idle_home=5/1`** | **静态 `MTP=1`**（统一预热 `S56B #27902 ONLY 75.26 B` 全时新高；**禁开 Dynamic MTP**, `S55 -23.08`） | **`16384`**（`a5_cc_ladder` 实盘） | 按显存余量评估 | **`MTP=1` 配 `ViT-5B` + `#27902 ONLY`**（线上混压关 `#29041 gdn_ckpt=0`, `-2.04`）；`D_REQS=36`；`EC=0`；纯 AI Core + `#29137` 免排序；INT8 `QUANT_REUSE` 在 `W4A8MXFP` 由三守卫安全跳过；屋顶线 `397.7 / 362.7 TFLOPS`, Ridge `127.6` | `verified` |
| Atlas A3 (`910c`, `64GB×16 Die`, `1.60 TB/s` / 实测 `1.19 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` + **`SWING=2` & `idle_home=11/1`**（`10纯P+2B+4D`，30m 长稳 `91` 重绑 `0×502`） | **静态 `MTP=1`**（`S62B 69.92 C` / `S63B 69.79 C`；**PD 集群禁开 Dynamic MTP**, `S64 -17.40`, `P_DYN_ACTIVE=0/10`） | **`6400`**（`10×640` 四点倒 U 峰顶：`5120 < 6400 > 8192 >> 16384`） | 必锁 **`true`**（`false` `-1.59` 分） | **`ViT-5B [256,512,1024,4096,8192]`** + `#28881` + `qsa_meta`/`torch.where` + `#29137` CPU 侧免排序单次 H2D + **`gdn_ckpt=pure_p`** + Decode `QUANT_REUSE=1`（`S63` MME `2166.61` 无损）；**`#26755` 按 `HardwareProfile` 关**；屋顶线 `302.3 / 248.9 TFLOPS`, Ridge `253.8` | `verified` |

## 何时别用与无收益场景（When NOT to use / No-Gain）
- **严禁在 `W4A8 + MTP=2 + GDN` 上直接开启 `vllm-ascend#28749`（`torch.compile + npugraph_ex + static_kernel`）**：Atlas A3 `v0.36.0` 1-Die 实测开启 `enable_static_kernel=true` 后虽启动通过，但首条真实 128-token 请求立即触发 **AI Core 致命崩溃 `ERR00100 / EZ9903 (507015)`**，精确指向 `static_kernel_ChunkGatedDeltaRuleFwdPrepare`（上游原 PR 仅覆盖 `BF16 + MTP=0`，未覆盖 `W4A8 + MTP=2 + GDN`）；关闭 `static_kernel` 仅开 `enable_npugraph_ex=true` 虽 0 错跑通，但单流 Decode TPOT 反慢 **`+9.2%`**（`14.48` vs `13.27 ms/tok`），且上游 `RFC #21081` 计划弃用 `torch.compile` 并跳过含 Triton 图缓存。
- **严禁将 H800 `MTP=0` 结论直接照搬到低/中 HBM 带宽卡（如 910C）**：不核对无投机 TPOT P95 与业务 SLA 红线裕度即关 MTP，会导致多模态类 `25 ms` 硬红线瞬间雪崩（`79.3% → 3.3%`）。
- **严禁在 12P 小中池叠加激进扇出与硬双槽泳道隔离**：Atlas A3 16-Die `S48B`（`fanout=0.25/slack=2 + lane_iso=4096/SLOTS=2`）硬挤长文 Prefill 并发并打散 Zipf 亲和，致 `high_mixed_interference TTFT95 2195 → 3905 ms`、`adv_multimodal -5.0pp`，综合净亏 `-1.08` 分。
- **严禁把单代架构核函数收益跨代硬推（如 `#26755 state_v_first=False`）**：A5 (`arch35`) `-31.9%` 但在 A3 (`arch22`) 长 Prefill 净亏 `-0.55` 分，必须走 `HardwareProfile` 分代管控；同时严禁以 CPU 墙钟替代设备 Event 做多进程启动自标定（易触发冷启竞争误回退）。
- **严禁未落盘有效环境指纹即做多变量消融**：A3 早期 `S49D` 因漏传 6 项基座环境变量曾误判 `MTP=1` 为 `-3.38` 负例，经固化预设 + 有效环境指纹复验后证实公平 `MTP=1` 实际净胜 `MTP=2` `+0.70` 分。
- **严禁凭静态代码猜测直接替换“疑似 AI_CPU 算子”而不跑 Profiler 与微基准**：Atlas A3 `v0.36.0` 上 `ple.py:164` 实为未挂载死路径，且实机微基准证伪 `repeat_interleave` 替代（**反慢 `6.7×`**：`373.4 us` vs `56.1 us`）；真正热路径 AI_CPU 回退必须由 `torch_npu.profiler` 调用栈精确定位。
- **严禁在 `kv_both` 弹性摆动卡或高并发（`>=14 req/die`）无单遍原位核的卡上盲开 `gdn_internal_prefill_checkpoints`**：A3 全 12P+B 开启引入多模态 `TPOT95 19.1→23.4 ms` 抖动（`sp=35–55%`），A5 `14 req/die`（`S41`）因 2-pass + 多 span `torch.cat` 反噬纯 P 峰值吞吐 `-19%`（`-1.84` 分）；仅在中低并发纯 P 卡（如 A3 `6 req/die` `pure_p`）开启。
- **严禁把 `AUTO_REBIND_D_REQS` 盲目拉大（`36→48`）、偏离 `SWING_COUNT` 倒 U 峰顶，或在 A5 `c=112` 下强锁 `MIN_D=3` 截断 `6P+2D` Prefill 产能**：A3 实证 `SWING=6→3→2→1` 严格倒 U 峰顶在 `SWING=2`（多余摆动卡挤占纯 P 优化，过缩至 `SWING=1` 亦跌 `-0.76`）；A5 `S47` 单变量实锤强锁 `MIN_D=3` 虽压低稳态方差却令 `high_tidal` 暴跌 `-18~22` 分（`28.79 D`）且 `high_mixed` 反降 `-5.6` 分（`80.32 A`）；未预热 `kv_both` 首次 `D→P` 冷切会制造 `r=1` 热点/代码崖跌。
- **严禁将依赖设备侧 `3× nonzero()` 的免排序改写盲搬至上游 `vllm` 通用 CUDA 路径**：在 `short_conv_attn` 等路径上，CUDA `nonzero` 动态输出形状会引入 3 次隐蔽 D2H 同步。
- **严禁在弹性重绑集群中将路由器连接池 `pool_idle_timeout` 设为长于后端 `uvicorn 5s` keep-alive 且缺失响应头前健康重选**：默认 `reqwest 90s` 会触发排空期半关闭 502（实测收紧为 `3s` + 单次重选后实现 `11,424 req / 16` 次重绑 **0×502**）；亦严禁将重 Decode 首段静态卡死在 `6P+2D`（`S52 rebinds=0` 仍仅 `37.09 D` vs `5P+3D` 重力进入 `50.86 D, 1.78×`）。
- **严禁将旧基座 trace 中的已修靶点误判为当前基线残留缺陷，或把 `PLE_PREPACK` 误判为可降 `Cast`**：`4c69fe449` 2K Prefill trace 证实结构性派发受限（`74.5%` 碎 gap / ATen churn），但其中 QSA `masked_fill` AI_CPU 已由 `2af0904187` / `6feade1e48` 消除；`PLE_PREPACK=1` 仅降 `Transpose -33%`，`Cast`（`103.4/step`）完全不变。
- **严禁外置脚本追瞬时 P/D 队列比做弹性重绑**：要么低阻尼抖振反伤且引发 drain 竞态错，要么强阻尼 `0` 重绑徒增复杂度。
- **严禁在广谱 Launch/Dispatch-Bound 2K Prefill 路径上盲堆单一算子融合，或混排冷启/预热榜单**：GDN `fused_qkv_norm` 单算子融合在 2K Prefill 暖尾反慢 **`+8.2%`**；多模态动态 MTP 若只关 `disable_on_encoder_active` 而忽略 `mm_ratio_threshold=0.5` 会被第二道门静默锁死 `k=0`；冷启跑次与 `MM_WARMUP_PER_PREFILL=2` 预热跑次严禁混榜（`MIXED_WARMUP_COHORT`）。
- **严禁在 PD 分离生产集群中盲开 Dynamic MTP 或在 A5 线上混压 PD 栈开启 `#29041` (`gdn_internal_prefill_checkpoints=1`)**：Dynamic MTP 仅利单卡混部高并发，在 A3 16-Die PD（`S64 52.39 D`, `-17.40`, `P_DYN_ACTIVE=0/10`）与 A5 8-Die PD（`S55 52.04 D`, `-23.08`）跨双代均呈大幅退步，PD 集群须稳守静态 `MTP=1`；A5 上 `#29041` 仅利 128K 单请求而损线上混压 PD（`S56 -2.04 / -1.68` vs `S56B #27902 ONLY 75.26 B`）。

## 验证方式与观测指标（How to verify）
1. **摆动卡图一致性**：启动前核对所有 `kv_both` 实例 `compilation_config.cudagraph_mode == FULL_DECODE_ONLY`，压测后核查第 3 轮 TPOT P95 相对第 1 轮无阶跃抬升（`<= 1.2×`）。
2. **`MTP × HBM` 准入探针**：在关闭 MTP 前先做单卡/小集群多模态 `TPOT P95` 探针，仅当 `TPOT95(MTP=0) <= 0.75 × SLA_TPOT` 时才允许进入全量评估。
3. **跨硬件回归门禁**：所有对比须同构同并发 `0 errors`，同步记录 7/8 场景综合分、`adv_multimodal`、`high_mixed_interference`、`high_hotspot_skew`、`high_tidal_phase_shift` 五大关键子集与置信度（`conf`）。

## 实证案例与关联条目
- 核心实证案例：[三硬件 MTP×带宽拐点、kv_both 铁律、Engram 边界与 #28749 排雷实证复盘](../../cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md) · [三硬件 PD 扩缩容与反过时复盘](../../cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md)
- 关联技术页：[Ascend 910B 1P1D 解码全图与 HCCS](npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [vLLM Recipes 跨硬件配方实证校准](vllm-recipes-api-and-cross-hardware-verification.md)
- 诊断入口：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
