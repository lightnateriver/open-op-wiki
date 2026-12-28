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
updated: 2026-12-28
tags: [pd-disaggregation, kv-both, full-decode-only, mtp, hbm-bandwidth, chunked-prefill, engram, vit-cudagraph, static-kernel, cross-hardware]
sources:
  - cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md
  - cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md
---

# PD 分离弹性重绑、MTP×HBM 带宽拐点、分块预算与视觉入图跨硬件物理定律

## 一句话结论
> 跨 NVIDIA H800（`3.35 TB/s`）、Atlas A5（`2.40 TB/s`）与 Atlas A3（`1.60 TB/s`, 64GB）三代硬件同口径实证确立七条可复用系统律：**① 凡可能重绑为 Decode 的 `kv_both` 摆动卡必统一 `FULL_DECODE_ONLY`（禁 `--enforce-eager`）**；**② 反应式外置扩缩必致高频抖振，且 8 卡总算力边界下挪卡无法突破 Prefill 物理天花板**；**③ `MTP × HBM 带宽` 跨硬件拐点与昇腾双代统一 `MTP=1` 黄金甜点**（H800 `MTP=0` 省草稿税净胜；昇腾双代同配实证统一收敛至 **`MTP=1`**：A3 `MTP=1 [67.69] > MTP=2 [66.99] > MTP=0 [57.66]`、A5 `MTP=1 [76.00] > MTP=0 [75.32, SLA 80.52] > MTP=2 [75.07]`）；**④ `PREFILL_MBT=8192` 跨硬件锁死防分块头阻，且 64GB A3 必开 `ENGRAM_CPU_OFFLOAD=true`**；**⑤ 3 桶 ViT ACLGraph（`[1024,4096,8192]`）+ 纯 Prefill 解耦在 `MTP=1` 下具强正收益**（A5 去 ViT 图 `S32 -2.65` 反向实锤）；**⑥ 跨代核函数反转须由 `HardwareProfile` 分代管控**（`#26755 state_v_first=False` A5 `-31.9%` vs A3 `-0.55` 分），且 `#28881` QSA Triton 免重编译可将 7/8 非多模态子集极差压至 `0.4%–6.9%`、设备 Event 自标定实现 `16/16` 零误回退；**⑦ `vllm-ascend#28749` `static_kernel` 在 `W4A8 + MTP=2 + GDN` 触发 AI Core `ERR00100/507015` 崩溃，禁直接合入**。

## 适用前提（When to use）
- **主导瓶颈**：PD 分离弹性集群中重绑后尾延迟突增、长短混跑队头阻塞、潮汐相变 TTFT 激增、多模态 `25 ms` TPOT 红线违约或 64GB 显存受限导致 KV 抢占驱逐。
- **适用架构**：混合 GDN/稀疏 Attention MoE VLM（如 35B-A3B 类多模态模型）在多卡 PD 分离（`NixlConnector` / `MooncakeConnectorV2` / `MemFabric`）与前缀亲和路由（`SR-BRing` + `Auto-SJF`）下的集群部署与调优。

## 七大跨硬件物理定律与关键配置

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

### 4. `PREFILL_MBT=8192` 跨硬件锁死与 64GB 卡 `ENGRAM_CPU_OFFLOAD=true` 边界
- **分块预算跨硬件统一（`PREFILL_MBT=8192`）**：在 H800 上，开启 `MTP=0` 省去草稿税后，将 `max_num_batched_tokens` 扩至 `16384` 会引入 chunk 队头阻塞反降（`77.05 → 76.37 B`, `tidal 59.4% → 54.6%`），`32768` 进一步过冲至 `74.53 B`；在 Atlas A3 16-Die 上，`PREFILL_MBT=16384` 单变量导致 `high_mixed_interference` 暴跌 **`-27.2pp`**（`87.8% → 60.6%`）、`high_tidal -7.8pp`、7 场景综合大跌 **`-4.78` 分**（`65.66 → 60.88 C`, `conf=medium`）。跨 H800/A3 均锁定 **`PREFILL_MBT=8192`**。
- **64GB HBM 容量边界（`ENGRAM_CPU_OFFLOAD=true`）**：Atlas A3 16-Die `v0.36.0` 上单变量关闭 Engram CPU 卸载（`ENGRAM_CPU_OFFLOAD=false`）虽在轻 KV 场景小幅受益（`basic_short_chat +3.2pp`、`adv_multimodal +3.3pp`），但挤占 KV HBM 池触发重 KV 场景抢占/驱逐，导致 `high_mixed_interference -8.9pp`（TPOT `+4.25 ms`）、`high_tidal -5.9pp`（TTFT `+984 ms`），7 场景净亏 **`-1.59` 分**（`66.17 → 64.58 C`）。64GB 卡必须锁定 `ENGRAM_CPU_OFFLOAD=true`。

### 5. 3 桶 ViT ACLGraph（`[1024,4096,8192]`）+ Prefill 解耦在 `MTP=1` 下的正向协同
- **机理与实证**：将全尺寸 ViT 图收敛为 3 桶 `[1024,4096,8192]` 并将纯 Prefill 视觉编码入图与 Decode 侧解耦后，在 Atlas A3 64GB `v0.36.0` 上总捕图仅 `32 s / 2.50 GiB`（消除全量 ViT 图 OOM 与 `EZ1009`），助 16-Die 叠加 `PureMtpOpt + MTP=1` 推至 `67.69 C` 新高（`adv_multimodal` `r3=100.0% / 755 ms`）；在 Atlas A5 96GB `v0.36.0` 上，虽然 `MTP=2` 下 3 桶 ViT + 解耦在热点存在剪刀差（`S28+S29 75.07 B` vs `S21a+S27 75.74 B`），但**在 `MTP=1` 下同机对照去 ViT 图（`S32 73.35 B` vs `S31 76.00 B`）导致首轮冷抖剧烈放大（`hotspot -11.52` 分 / `sp=106.9%`、`adv_multimodal -5.0pp` / `sp=30.8%`），反向坐实 3 桶 ViT CG + 解耦在 `MTP=1` 下的净正收益达 `+2.65` 分**。

### 6. 跨代核函数反转定律（`HardwareProfile` 分代管控）、`#28881` 免重编译降抖与设备 Event 自标定
- **跨代核函数反转定律（`#26755 state_v_first=False`）**：GDN Prefill 消除边界状态转置在 **Atlas A5 (`arch35`)** 上显著提速 **`-31.9%`**，但在 **Atlas A3 (`arch22`)** 16-Die 同配对照（`S50A 62.51` vs `S50B 63.06`）上因长 Prefill 访存/布局特征差异反而产生 **`-0.55` 分**净负收益。**铁律**：任何依赖芯片微架构访存/矢量吞吐比的核函数优化严禁跨代全局硬开，必须通过上游 `HardwareProfile` 能力位分代管控。
- **`#28881` QSA Triton 免重编译降抖**：在 `2026-12-28` 主线镜像（合入 `vllm-ascend#28881` Avoid QSA Triton recompilation when request counts change）上，Atlas A3 16-Die `S51A/S51B` 将 `high_hotspot_skew` 轮间极差压至 `2.0%–6.9%`、`high_mixed_interference` 极差从 `16.8%–36.4%` 骤降 **7–15×** 至 `2.4%–5.5%`，**7/8 非多模态子集全部达成 `spread <= 6.9%`（`conf=high` 级稳态）**。
- **TextGR 设备 Event 累时自标定 `16/16` 零误回退**：将 `#28171` 持久核启动扫描计时由 CPU 墙钟（16 进程并发冷启竞争导致 `S48A` `13/16` 超 `100 ms` 误回退）改为 **NPU 设备 Event 累时**后，16-Die 并发实测 **`16/16 (100%)` 零误回退**，均在 **`8.5–10.6 ms device / 16.9–21.0 ms wall`** 内一致自动选出最优阈值 `R*=1024`。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | `kv_both` 编图 | `MTP` 最优档位 | `PREFILL_MBT` | `ENGRAM_CPU_OFFLOAD` | 3 桶 ViT CG + 解耦 & 跨代核策略 | 实证状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA H800 (`h100`, `141GB`, `3.35 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | `c=96/tidal` 选 **`MTP=0`**（`conf=high` 封板 `79.90 B`）；纯峰值 `c=64` `MTP=2`（`83.38 A`） | **`8192`**（`16384/32768` 反降） | `false`（141GB 宽裕） | N/A（CUDA 路径） | `verified` |
| Atlas A5 (`950`, `96GB`, `2.40 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | **`MTP=1 [76.00] > MTP=0 [75.32, SLA 80.52] > MTP=2 [75.07]`**（`S31+S33` 6 轮 `75.62 B`） | **`8192`** | 按显存余量评估 | **`MTP=1` 必配 3 桶 ViT CG（去图 `-2.65`）**；`#26755 vfirst=False` 开启（`-31.9%`） | `verified` |
| Atlas A3 (`910c`, `64GB×16 Die`, `1.60 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | **`MTP=1 [67.69] > MTP=2 [66.99] > MTP=0 [57.66]`**（配合 P 侧 `PureMtpOpt`） | **`8192`**（`16384` `mixed -27.2pp`） | 必锁 **`true`**（`false` `-1.59` 分） | 3 桶 ViT CG（`2.50 GiB`）+ `#28881` + 设备 Event 自标定 `16/16`；**`#26755` 按 `HardwareProfile` 关闭（`-0.55`）** | `verified` |

## 何时别用与无收益场景（When NOT to use / No-Gain）
- **严禁在 `W4A8 + MTP=2 + GDN` 上直接开启 `vllm-ascend#28749`（`torch.compile + npugraph_ex + static_kernel`）**：Atlas A3 `v0.36.0` 1-Die 实测开启 `enable_static_kernel=true` 后虽启动通过，但首条真实 128-token 请求立即触发 **AI Core 致命崩溃 `ERR00100 / EZ9903 (507015)`**，精确指向 `static_kernel_ChunkGatedDeltaRuleFwdPrepare`（上游原 PR 仅覆盖 `BF16 + MTP=0`，未覆盖 `W4A8 + MTP=2 + GDN`）；关闭 `static_kernel` 仅开 `enable_npugraph_ex=true` 虽 0 错跑通，但单流 Decode TPOT 反慢 **`+9.2%`**（`14.48` vs `13.27 ms/tok`），且上游 `RFC #21081` 计划弃用 `torch.compile` 并跳过含 Triton 图缓存。
- **严禁将 H800 `MTP=0` 结论直接照搬到低/中 HBM 带宽卡（如 910C）**：不核对无投机 TPOT P95 与业务 SLA 红线裕度即关 MTP，会导致多模态类 `25 ms` 硬红线瞬间雪崩（`79.3% → 3.3%`）。
- **严禁在 12P 小中池叠加激进扇出与硬双槽泳道隔离**：Atlas A3 16-Die `S48B`（`fanout=0.25/slack=2 + lane_iso=4096/SLOTS=2`）硬挤长文 Prefill 并发并打散 Zipf 亲和，致 `high_mixed_interference TTFT95 2195 → 3905 ms`、`adv_multimodal -5.0pp`，综合净亏 `-1.08` 分。
- **严禁把单代架构核函数收益跨代硬推（如 `#26755 state_v_first=False`）**：A5 (`arch35`) `-31.9%` 但在 A3 (`arch22`) 长 Prefill 净亏 `-0.55` 分，必须走 `HardwareProfile` 分代管控；同时严禁以 CPU 墙钟替代设备 Event 做多进程启动自标定（易触发冷启竞争误回退）。
- **严禁未落盘有效环境指纹即做多变量消融**：A3 早期 `S49D` 因漏传 6 项基座环境变量曾误判 `MTP=1` 为 `-3.38` 负例，经固化预设 + 有效环境指纹复验后证实公平 `MTP=1` 实际净胜 `MTP=2` `+0.70` 分。
- **严禁外置脚本追瞬时 P/D 队列比做弹性重绑**：要么低阻尼抖振反伤且引发 drain 竞态错，要么强阻尼 `0` 重绑徒增复杂度。

## 验证方式与观测指标（How to verify）
1. **摆动卡图一致性**：启动前核对所有 `kv_both` 实例 `compilation_config.cudagraph_mode == FULL_DECODE_ONLY`，压测后核查第 3 轮 TPOT P95 相对第 1 轮无阶跃抬升（`<= 1.2×`）。
2. **`MTP × HBM` 准入探针**：在关闭 MTP 前先做单卡/小集群多模态 `TPOT P95` 探针，仅当 `TPOT95(MTP=0) <= 0.75 × SLA_TPOT` 时才允许进入全量评估。
3. **跨硬件回归门禁**：所有对比须同构同并发 `0 errors`，同步记录 7/8 场景综合分、`adv_multimodal`、`high_mixed_interference`、`high_hotspot_skew`、`high_tidal_phase_shift` 五大关键子集与置信度（`conf`）。

## 实证案例与关联条目
- 核心实证案例：[三硬件 MTP×带宽拐点、kv_both 铁律、Engram 边界与 #28749 排雷实证复盘](../../cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md) · [三硬件 PD 扩缩容与反过时复盘](../../cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md)
- 关联技术页：[Ascend 910B 1P1D 解码全图与 HCCS](npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [vLLM Recipes 跨硬件配方实证校准](vllm-recipes-api-and-cross-hardware-verification.md)
- 诊断入口：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
