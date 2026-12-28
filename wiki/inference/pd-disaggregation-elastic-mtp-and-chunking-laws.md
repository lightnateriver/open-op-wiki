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
> 跨 NVIDIA H800（`3.35 TB/s`）、Atlas A5（`2.40 TB/s`）与 Atlas A3（`1.60 TB/s`, 64GB）三代硬件同口径实证确立六条可复用系统律：**① 凡可能重绑为 Decode 的 `kv_both` 摆动卡必统一 `FULL_DECODE_ONLY`（禁 `--enforce-eager`）**；**② 反应式外置扩缩必致高频抖振，且 8 卡总算力边界下挪卡无法突破 Prefill 物理天花板**；**③ `MTP` 存在显著 `MTP × HBM 带宽` 跨硬件拐点**（H800 `MTP=0` 省 P 侧草稿税净胜；A3 `MTP=0` 踩穿 `25 ms` 多模态 TPOT 红线，严格锁定 `MTP=2 > 1 > 0`）；**④ `PREFILL_MBT=8192` 跨硬件锁死防分块头阻，且 64GB A3 必开 `ENGRAM_CPU_OFFLOAD=true`**；**⑤ 3 桶 ViT ACLGraph（`[1024,4096,8192]`）+ 纯 Prefill 解耦可稳提多模态并控显存，但存在热点剪刀差须保持 `opt-in`**；**⑥ `vllm-ascend#28749` `static_kernel` 在 `W4A8 + MTP=2 + GDN` 触发 AI Core `ERR00100/507015` 崩溃，禁直接合入**。

## 适用前提（When to use）
- **主导瓶颈**：PD 分离弹性集群中重绑后尾延迟突增、长短混跑队头阻塞、潮汐相变 TTFT 激增、多模态 `25 ms` TPOT 红线违约或 64GB 显存受限导致 KV 抢占驱逐。
- **适用架构**：混合 GDN/稀疏 Attention MoE VLM（如 35B-A3B 类多模态模型）在多卡 PD 分离（`NixlConnector` / `MooncakeConnectorV2` / `MemFabric`）与前缀亲和路由（`SR-BRing` + `Auto-SJF`）下的集群部署与调优。

## 六大跨硬件物理定律与关键配置

### 1. `kv_both` 摆动卡 `FULL_DECODE_ONLY` 铁律（引擎编译配置不对称根因）
- **机理**：PD 弹性重绑（`kv_role=kv_both`）仅动态切换路由角色，**不改变引擎启动时固化的编译图模式**。若初始 P 卡以 `--enforce-eager` 启动而 D 卡用 `FULL_DECODE_ONLY`，一旦 P 卡被重绑入 D 池，即以纯 Eager 模式执行 Decode，拖垮整池 TPOT P95（H800 实测从 `~5–6 ms` 恶化 `~6×` 至 `~35 ms`，综合分跌 `-4.76` 分；全 8 卡统一 `FULL_DECODE_ONLY` 后历经 `29` 次重绑 TPOT 全程稳守 `5–6 ms`）。
- **铁律**：**凡具备重绑为 D 能力的 `kv_both` 摆动卡，跨 H800/A3/A5 必须统一启用 `FULL_DECODE_ONLY`，严禁 `--enforce-eager`**；仅永不转岗的纯静态 P 卡可按需保留 Eager。

### 2. 反应式外置扩缩抖振与 8 卡物理边界
- **机理**：同一子集内请求天然呈 Prefill↔Decode 高频交替。外置脚本按瞬时 P/D 队列比触发 HTTP drain 重绑时，低阻尼（`1s tick / confirm=2 / cooldown=6s`）导致 `29` 次拓扑振荡（每 `~8s` 在 `2P6D↔5P3D` 反复横跳，tidal TTFT 飙至 `14.3 s` 且引入 drain 竞态错，反低于静态 `-5.93` 分）；强阻尼（`cooldown=30s / confirm=5`）则退化为 `0` 次重绑等效静态。同时在 8 卡总规模下，重绑只转移卡数不增总算力，tidal P 相位（12–16K 冷输入）的物理瓶颈仍是 Prefill 算力。
- **铁律**：弹性控制必须内置于原生路由层，采用 **SLO 门控 + 持续 tick 确认 + 硬保底（`MIN_P`/`MIN_D`）**，严禁外置反应式追逐瞬时队列比；评估潮汐收益须计入总卡数物理边界。

### 3. `MTP × HBM 带宽` 跨硬件拐点（P 侧草稿税 vs `25 ms` Decode SLA 墙）
- **机理**：MTP 在 Prefill 阶段引入额外草稿前向开销（Draft Prefill Tax），在 Decode 阶段凭每步多吐 token 缓解 HBM 带宽瓶颈。是否关闭 MTP 取决于**无投机时单步 Decode TPOT P95 与业务 SLA 红线（如多模态 `25 ms`）的余量**：
  - **高带宽卡（NVIDIA H800, `3.35 TB/s`）**：关 MTP（`MTP=0`）使 TPOT95 仅从 `9.3 ms` 升至 `12.6–13.9 ms`，仍距 `25 ms` 红线有 `>11 ms` 裕度，省去 P 侧草稿税纯赚 TTFT（`c=96` `tidal 46.2% → 59.4%` `+13.2pp`，综合 `76.11 → 77.05 B`；`c=64` 锁定静态 `5P+3D` 全 `FULL_DECODE_ONLY + MTP=0 + mnbt=8192 + AUTO_SJF` 实现首个 `conf=high / 0 错` 封板锚点：7 场景 `79.90 B` / 8 场景 `78.69 B`，`tidal 70.1%`）。
  - **中带宽卡（Atlas A3 910C, `1.60 TB/s`）**：16-Die 实测 `MTP=0` 虽同样削减 P 侧 TTFT（`basic_short_chat 909 → 700 ms`、`hotspot 4956 → 3980 ms`、`tidal 9575 → 7827 ms`），但 Decode TPOT95 全线跃升至 `29.05–33.64 ms`，**直接击穿 `adv_multimodal 25 ms` 硬红线**（SLA `79.3% → 3.3%`，7 场景综合暴跌 `-8.51` 分至 `57.66 C`）；折中 `MTP=1` 虽守住 `18.99–24.05 ms` 并提速短对话（`+10.1pp`），但平均接受长度由 `2.05–2.19` 降至 `1.72–1.80`（`-18%..-21%`）而 P 侧固定开销未减半，中重载全线回吐（7 场景 `62.79 C`, `-3.38`）。故 A3 严格锁定 **`MTP=2 > MTP=1 > MTP=0`**，削减 P 侧税必须改用**纯 P 侧非对称剪枝**（`O31: PREFILL_MTP_KV_ONLY + PREFILL_MTP_ATTN_ONLY`）而非全局关 MTP。
- **起服红线**：在 vLLM 中禁用 MTP 必须**整体省略 `--speculative-config`**；显式传入 `num_speculative_tokens=0` 会触发 pydantic `gt=0` 校验直接起服失败。

### 4. `PREFILL_MBT=8192` 跨硬件锁死与 64GB 卡 `ENGRAM_CPU_OFFLOAD=true` 边界
- **分块预算跨硬件统一（`PREFILL_MBT=8192`）**：在 H800 上，开启 `MTP=0` 省去草稿税后，将 `max_num_batched_tokens` 扩至 `16384` 会引入 chunk 队头阻塞反降（`77.05 → 76.37 B`, `tidal 59.4% → 54.6%`），`32768` 进一步过冲至 `74.53 B`；在 Atlas A3 16-Die 上，`PREFILL_MBT=16384` 单变量导致 `high_mixed_interference` 暴跌 **`-27.2pp`**（`87.8% → 60.6%`）、`high_tidal -7.8pp`、7 场景综合大跌 **`-4.78` 分**（`65.66 → 60.88 C`, `conf=medium`）。跨 H800/A3 均锁定 **`PREFILL_MBT=8192`**。
- **64GB HBM 容量边界（`ENGRAM_CPU_OFFLOAD=true`）**：Atlas A3 16-Die `v0.36.0` 上单变量关闭 Engram CPU 卸载（`ENGRAM_CPU_OFFLOAD=false`）虽在轻 KV 场景小幅受益（`basic_short_chat +3.2pp`、`adv_multimodal +3.3pp`），但挤占 KV HBM 池触发重 KV 场景抢占/驱逐，导致 `high_mixed_interference -8.9pp`（TPOT `+4.25 ms`）、`high_tidal -5.9pp`（TTFT `+984 ms`），7 场景净亏 **`-1.59` 分**（`66.17 → 64.58 C`）。64GB 卡必须锁定 `ENGRAM_CPU_OFFLOAD=true`。

### 5. 3 桶 ViT ACLGraph（`[1024,4096,8192]`）+ Prefill 解耦的跨代定位
- **机理与实证**：将全尺寸 ViT 图收敛为 3 桶 `[1024,4096,8192]` 并将纯 Prefill 视觉编码入图与 Decode 侧解耦后，在 Atlas A3 64GB `v0.36.0` 上总捕图仅 `32 s / 2.50 GiB`（彻底消除全量 ViT 图 OOM 与 `EZ1009`，单流 125-tok Decode 达 `13.27 ms/tok`），助 16-Die `S49A` 刷新纪录（7 场景 `66.17 C` / 单物理卡 `70.08 B`，8 场景 `63.80 C`，`0` 错）；但在 Atlas A5 96GB `v0.36.0` 上，6 轮双节点均值对比显示 3 桶 ViT + 解耦使 `adv_multimodal` 稳升 **`+2.7pp`**（`90.7% → 93.4%`）且 `high_mixed_interference +1.5pp`，但 `high_hotspot_skew` 存在 **`-7.1pp`** 剪刀差，导致通用综合分略低于默认无 ViT 图基线（`75.07 B` vs `75.74 B`）。因此**通用默认推荐保持关闭，仅作为多模态专优 `opt-in` 开关提供**。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | `kv_both` 编图 | `MTP` 最优档位 | `PREFILL_MBT` | `ENGRAM_CPU_OFFLOAD` | 3 桶 ViT CG + 解耦 | 实证状态 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| NVIDIA H800 (`h100`, `141GB`, `3.35 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | `c=96/tidal` 选 **`MTP=0`**（`conf=high` 封板 `79.90 B`）；纯峰值 `c=64` `MTP=2`（`83.38 A`） | **`8192`**（`16384/32768` 反降） | `false`（141GB 宽裕） | N/A（CUDA 路径） | `verified` |
| Atlas A5 (`950`, `96GB`, `2.40 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | `MTP=2`（`v0.36.0` 6 轮均值 `75.74 B`，`MTP=0` 待跨硬件单测验证） | **`8192`** | 按显存余量评估 | **`opt-in`**（多模态 `+2.7pp`，hotspot `-7.1pp`） | `verified` |
| Atlas A3 (`910c`, `64GB×16 Die`, `1.60 TB/s`) | 全摆动卡 `FULL_DECODE_ONLY` | 严格 **`MTP=2 > 1 > 0`**（`MTP=0` 踩穿 `25ms` 红线，须配合 P 侧 `O31` 剪枝） | **`8192`**（`16384` `mixed -27.2pp`） | 必锁 **`true`**（`false` `-1.59` 分） | `v0.36.0` 仅占 `2.50 GiB`，助 `S49A` 达 `66.17 C` | `verified` |

## 何时别用与无收益场景（When NOT to use / No-Gain）
- **严禁在 `W4A8 + MTP=2 + GDN` 上直接开启 `vllm-ascend#28749`（`torch.compile + npugraph_ex + static_kernel`）**：Atlas A3 `v0.36.0` 1-Die 实测开启 `enable_static_kernel=true` 后虽启动通过，但首条真实 128-token 请求立即触发 **AI Core 致命崩溃 `ERR00100 / EZ9903 (507015)`**，精确指向 `static_kernel_ChunkGatedDeltaRuleFwdPrepare`（上游原 PR 仅覆盖 `BF16 + MTP=0`，未覆盖 `W4A8 + MTP=2 + GDN`）；关闭 `static_kernel` 仅开 `enable_npugraph_ex=true` 虽 0 错跑通，但单流 Decode TPOT 反慢 **`+9.2%`**（`14.48` vs `13.27 ms/tok`），且上游 `RFC #21081` 计划弃用 `torch.compile` 并跳过含 Triton 图缓存。
- **严禁将 H800 `MTP=0` 结论直接照搬到低/中 HBM 带宽卡（如 910C）**：不核对无投机 TPOT P95 与业务 SLA 红线裕度即关 MTP，会导致多模态类 `25 ms` 硬红线瞬间雪崩（`79.3% → 3.3%`）。
- **严禁在 12P 小中池叠加激进扇出与硬双槽泳道隔离**：Atlas A3 16-Die `S48B`（`fanout=0.25/slack=2 + lane_iso=4096/SLOTS=2`）硬挤长文 Prefill 并发并打散 Zipf 亲和，致 `high_mixed_interference TTFT95 2195 → 3905 ms`、`adv_multimodal -5.0pp`，综合净亏 `-1.08` 分。
- **严禁外置脚本追瞬时 P/D 队列比做弹性重绑**：要么低阻尼抖振反伤且引发 drain 竞态错，要么强阻尼 `0` 重绑徒增复杂度。

## 验证方式与观测指标（How to verify）
1. **摆动卡图一致性**：启动前核对所有 `kv_both` 实例 `compilation_config.cudagraph_mode == FULL_DECODE_ONLY`，压测后核查第 3 轮 TPOT P95 相对第 1 轮无阶跃抬升（`<= 1.2×`）。
2. **`MTP × HBM` 准入探针**：在关闭 MTP 前先做单卡/小集群多模态 `TPOT P95` 探针，仅当 `TPOT95(MTP=0) <= 0.75 × SLA_TPOT` 时才允许进入全量评估。
3. **跨硬件回归门禁**：所有对比须同构同并发 `0 errors`，同步记录 7/8 场景综合分、`adv_multimodal`、`high_mixed_interference`、`high_hotspot_skew`、`high_tidal_phase_shift` 五大关键子集与置信度（`conf`）。

## 实证案例与关联条目
- 核心实证案例：[三硬件 MTP×带宽拐点、kv_both 铁律、Engram 边界与 #28749 排雷实证复盘](../../cases/2026-12-28-tri-hardware-mtp-bandwidth-kvboth-and-engram-laws.md) · [三硬件 PD 扩缩容与反过时复盘](../../cases/2026-12-27-qwen4-35b-a3b-tri-hardware-pd-scaling-and-anti-obsolescence.md)
- 关联技术页：[Ascend 910B 1P1D 解码全图与 HCCS](npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [vLLM Recipes 跨硬件配方实证校准](vllm-recipes-api-and-cross-hardware-verification.md)
- 诊断入口：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
