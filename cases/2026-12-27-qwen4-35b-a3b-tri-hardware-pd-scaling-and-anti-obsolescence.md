---
title: "Qwen4-35B-A3B 三硬件 PD 扩缩容、H800 NixlConnector 排雷、A5/A3 TPOT 捐赠标定律与双向泳道隔离反例复盘"
domain: inference
granularity: L4
accelerator: [npu, gpu]
chip: [910c, 950, h100]
interconnect: [hccs, nvlink, roce]
bottleneck: [queueing, compute, memory-cap, comm]
model_arch: [moe, vlm]
hardware: "Atlas A3 (8x 910C 64GB) / Atlas A5 (8x 950DT 96GB) / NVIDIA H800 (8x 141GB NVLink)"
stack: "vLLM 0.35.0 / vLLM-Ascend (12-25 & 12-27) / MooncakeConnectorV2 / NixlConnector / Pure Rust rsi-pd-router"
os_env: "Linux aarch64 & x86_64"
workload: "Qwen4-35B-A3B-W4A8/FP8 CC-Bench v2.1 (8 subsets x 3 rounds, c=48..128, MTP=2)"
outcome: partial
status: verified
updated: 2026-12-28
tags: [qwen4, pd-disaggregation, nixl, h800, ascend-950, ascend-910c, lane-isolation, tpot-donor, saturation-envelope, anti-obsolescence, textgr-nz]
sources: []
---

# Qwen4-35B-A3B 三硬件 PD 扩缩容、H800 NixlConnector 排雷与负向边界复盘

## 1. 核心实证结论

1. **NVIDIA H800 `5P+3D` (`NixlConnector`) 全 6 臂 (`c=64/96/112 x Stock/SR-BRing`) 与 `DP=8` 帕累托对比**：
   - 8x H800 141GB 上 `5P+3D` 的真正综合拐点为 **`c=64`**（Step 2 `77.25 B` -> Step 4 Rust `SR-BRing` **`79.48 B`**，`+2.23` 分，较 `DP=8 c=64` `66.08 C` 领先 **`+13.40` 分**；距 `DP=8 c=112` `83.25 A` 仅差 `3.77` 分）；
   - 当并发升至 `c=96/112` 时，3 卡 Decode 池在 `high_tidal_phase_shift` 率先饱和（SLA `83.1% -> 75.0% -> 71.9%`），但 `5P+3D c=96` 在吞吐（`78.8 vs 70.2`）与能效（`92.0 vs 75.3`）上反超同并发 `DP=8 c=96`。
   - **H800 VLM PD 必踩 3 项排雷**：(a) `vLLM 0.1.dev26393` `qwen3_vl.py` 在 PD 模式下遇到 `text-first` 多模态请求会触发张量维度崩溃，统一为 `image-first` 后 `60/60 HTTP 200`（NIXL 实测 `5,806 MB/s`，MTP 接受长度 `2.64`）；(b) PD Prefill 请求必须注入 `min_tokens=1` 且路由侧处理 `kv_transfer_params: null` 短路，否则首 token 即 `EOS` 时不导出 KV 导致 Decode 报错；(c) 换臂清场必须加 `pkill -9 -f 'VLLM::'` 清理孤儿 `EngineCore` 子进程防止显存残留。

2. **Atlas A5 vs Atlas A3 的 `TPOT-Donor` 跨代标定律与三点饱和包络**：
   - `AUTO_REBIND_TPOT_DONOR_RATIO=0.55` 在 Atlas A3（实测 `TPOT ~19–22ms` vs `35ms SLO`，阈值 `19.25ms`）上精准触发余量捐赠，助 A3 首破 `A` 级（`80.75 A`）；但在 Atlas A5（实测 `TPOT ~10.5ms` vs `25ms SLO`，阈值 `13.75ms`）上因 Decode 始终低于阈值而过度将 Decode 捐给 Prefill，**A5 必须将 `TPOT_DONOR` 置为 `0`**。
   - 修正 `TPOT_DONOR=0` 后，A5 在 `c=96 / 112 / 128` 完成三点饱和包络实证（`saturation_probe v1.1.0`，`bracket_gap=2 req/die`，`ceiling_verified=true`）：
     - `c=96` (`12/die`): `SLA 77.4%`, `goodput/die=2.99`；
     - `c=112` (`14/die`, **Goodput Peak**): `80.50 A`, `goodput/die=3.45`（`adv_longctx_rag 31.00 QPS 100%`, `adv_multimodal 49.33 QPS 97.5%`, `basic_short_chat 51.73 QPS`）；
     - `c=128` (`16/die`, **Overload Cliff**): `marginal_gain=-0.515`，短对话 SLA 掉 `-19pp`（`96.0% -> 77.0%`），多模态掉 `-37pp`（`97.5% -> 60.6%`）。

3. **Atlas A3 Nightly `12-27` 反过时复验与 `--enforce-eager` Prefill `TextGR FRACTAL_NZ` 死显存**：
   - 社区 `nightly-releases-v0.35.0rc-a3-20261227`（`07fc5979f170`）仍缺失 `#28296` QSA draft decode metadata、`QSA-META-TRITON`、`GDN_PREFILL_VFIRST_FALSE` 与 `MTP_BUF_OUTSIDE_COMPILE`，未移植前综合分回退 `-7.14` 分；移植后 Decode 吞吐与多模态（`79.9% / 10.73 QPS`）优于 `12-25` 基线。
   - 在社区上游 `main`（尚未合入 `#28171` 持久 TextGR Prefill 前），`hc_fused.py::prepare_textgr_nz_weights()` 在 `--enforce-eager` Prefill 实例上为 81 个 TextGR 模块转换并驻留 `700,448,768 bytes`（`668 MiB`）未使用 `FRACTAL_NZ` 副本（已向上游提交 `vllm-ascend#28854`）；**关键护栏**：一旦启用 `#28171` 持久 TextGR Prefill（`prefill_min_rows=2048`），eager Prefill **会直接消费** `_textgr_nz_down/_up`，若此时盲目跳过 NZ 转换会反向导致 A5 掉 **`-7.13` 分**（`84.98 A -> 77.85 B`）、A3 掉 **`-8.78` 分**（`81.57 A -> 72.79 B`），同时给出了 `#28171` 核内优化在完整 8 场景商用负载下的最强端到端净收益证明。


4. **跨代硬件三大物理分岔规律与官方社区 `v0.35.0rc1-a5` 锚点**：
   - **`ECCPUConnector` 跨代反向拐点**：在 Atlas A5（950DT，ViT 极快）上关闭 `EC=0` 带来 `+3.85` 分净收益（`81.08 A -> 85.29 A`）；但在 Atlas A3（910C，ViT 约为 A5 的 1/3 速度）上关闭 `EC=0`（`S15`）反而使多模态从 `70.8%` 降至 `65.1%`、综合分大跌 **`-9.06` 分**（`81.57 A -> 72.51 B`）。结论：**A3 必须保留 `EC=2GB`，A5 必须关闭 `EC=0`**。
   - **Atlas A3 `PREFILL_MBT=8192` 防队头阻塞定律**：在 910C（376 TFLOPS）上，`PREFILL_MBT=16384` 让单条 12K 长文独占整批 Prefill 导致短流被长文阻塞（`high_mixed_interference 59.0%`）；改为 `PREFILL_MBT=8192` 后 12K 被拆为两段，配合 `Auto-SJF` 优先级调度允许短流插队，直接将 `high_mixed_interference` 拉升 `+26.1pp`（`85.1%`）、综合分提升 **`+7.53` 分**（`74.05 B -> 81.58 A`）。
   - **纯 Prefill 死 MTP 剪枝（`O31`）激活前置条件**：`VLLM_ASCEND_PREFILL_MTP_KV_ONLY=1` 必须与 `VLLM_ASCEND_PREFILL_MTP_ATTN_ONLY=1` 同时开启才会在 `kv_producer` 触发剪枝（实机验证在 A3 与 A5 均释放 **`1,634.7 MB`** 死 MTP MLP/`o_proj` 权重且 KV-cache 比特一致；仅传 `KV_ONLY=1` 为静默空操作）。
   - **官方社区 `v0.35.0rc1-a5` 实测对照与 `HYBM` 排雷**：在 Atlas A5 上该社区镜像 `device_urma` PD 触发 `HYBM ConnectRank ret=-101` 建链失败，且默认 `enable_npugraph_ex=true` 会在 Decode 侧触发 `EngineDeadError`；关闭 `enable_npugraph_ex=false` 后 `DP=8 Stock (c=96)` 0 错收口得分 **`29.02 (D)`**（对比我方完整栈 `S14c 84.21 A`，纯软件附加值 **`+55.19` 分 / `2.90x` 综合 / `6.57x` 单卡有效承载**）。

5. **Atlas A3 `#28171` Persistent TextGR 首次校准、A5 `FastTidal (4,4,d=24)` 吞吐反超 H800 与弹性边界定律**：
   - **Atlas A3（910C）首次校准 `#28171` Persistent 2D-burst TextGR（`prefill_min_rows=2048, max_rows=1024`）**：单变量开启后将 A3 `c=48` 综合分由 `78.77 (B)` 拉升至 `80.71 (A)`（`+1.94` 分，7/8 子集提速）；叠加 `O31` 并关闭 `PR #26460`（见反例 D）后 **`S25` 达 `80.53 (A)`**（全场唯一 A 级，较 `S9 79.25 B` 净增 `+1.28` 分；`adv_multimodal` 从 `70.8% / 9.46 QPS` 跃升至 **`87.2% / 11.58 QPS`**、单轮峰值 `100.0% / 13.27 QPS`，`high_tidal` 达 `51.4% / 3.12 QPS`）。
   - **Atlas A5 `FastTidal (sustain=4, cooldown=4, d_reqs=24)` + `O31` 吞吐反超 H800**：将潮汐响应窗口由 `8/10` 减半至 `4/4` 并将 Decode 过载阈值锁定在 `d_reqs=24` 甜点（`d=18` 过早切 P 损潮汐、`d=32` 偏慢），使 A5 `S13c @ c=112` 在跨硬件全局总榜上单卡有效吞吐（**`85.6 A`**）首次正式反超 `NVIDIA 8x H800 DP=8 Stock`（`84.9 A`），且 `S14c @ c=120` 零错达 `84.21 (A)`（`Eff=98.9`）。
   - **弹性摇摆池宽度定律（`SWING_COUNT=3` vs `4`）**：在 8 卡 A5 池中扩至 `SWING_COUNT=4`（`3P+4B+1D`）虽将单点 `high_tidal` 推至 `58.9% / 11.34 QPS`（r3 `66.4%`），但 `MIN_D=1` 导致 `basic_short_chat` 跌至 `84.5% / 38.4 QPS`、`MIN_P=3` 导致 `adv_multimodal` 跌至 `85.0%`；**8 卡集群最优弹性边界锁定为 `SWING_COUNT=3, MIN_P=4, MIN_D=2`**。
   - **多模态 ViT ACLGraph（`cudagraph_mm_encoder=true`）与 `MTP_W8A8_MOE=1`**：A5 开启 `cudagraph_mm_encoder` 刷新多模态纪录（`98.2% / 52.65 QPS / TPOT95 9.82ms`）；`MTP_W8A8_MOE=1` 释放 `~804 MB` KV 显存并提速 `batch_decode`（A5 r3 `100% / 19.45 QPS`、A3 多模态 `81.9% / 11.04 QPS`），但在高复杂度热点/潮汐下略微降低草稿接受率，保持 `opt-in` 供显存受限或批量解码场景选用。
   - **Atlas A3（910C）四点并发包络与全量 2,374 题 MME 无损认证**：在 `S25/S26r` 栈上完成 `c=48/56/64/72` 四点实测（`bracket_gap=1 req/die, ceiling_verified=true`）及 3 连 A 级复验：`c=48` SLA 最优（`S26r 81.90 A`，`S30 prefill_min=1024 80.92 A medium` 为 A3 首例高置信度 A 级）；`c=64` 有效吞吐拐点（`S29 79.01 B medium`，较旧榜 `+4.40` 分，短对话 `15.54 QPS`、长文 RAG `100% / 10.31 QPS`，全局能效 `75.5` 领先 A5 `55.6`）；`c=72` 步入多模态悬崖（`38.4% @ TTFT95 1030ms`）。同栈 `S31` 全量 2,374 题 MME（`enable_thinking=false`）实测 **`2191.74 / 2800`**（`Perception=1533.88, Cognition=657.86, macro_acc=85.26%, errors=0`），高于冻结 `G0` Pure Stock 三连均值（`2186.23 ± 11.85`）`+0.46σ`，稳居 `±2σ [2162.5, 2209.9]` 无损带中心，14 项分项全健康。

6. **Phase-2 上游最新镜像（`v0.36.0` / `12-27`）反过时审计与最小外科叠加定律（2026-12-28）**：
   - **上游最新镜像吸收边界（严格区分社区前人成果与我方在审增量）**：对 `quay.io/ascend/vllm-ascend:nightly-main-a5`（`vLLM 0.36.0`, `86f638ed2`）与 `nightly-releases-v0.35.0rc-a3`（`b8491f6bd`）做逐文件源码审计确认：上游已合入社区作者 `@qjgggsse` 的 `#26460`、上游版 `build_qsa_metadata_triton`、`_forward_prefill_rows`（Prefill 尾部 MTP 裁剪）及 `#28024` 锁修复；但上游仍**未合入**我方在审的 `#28171`（持久 2D 突发 TextGR）、`#28296`（QSA 原地 Draft Decode 元数据更新，`supports_draft_decode_metadata_update` 仍为 `False`）、`O31`（`PREFILL_MTP_KV_ONLY` 剪枝 `1.63GB`）与 `MooncakeConnectorV2 kv_both`（`DualRoleMemfabricBackend`）。
   - **`v0.36.0` 上游兼容红线与 13 文件最小外科叠加阶梯（Atlas A5 实测 0 错）**：(a) `v0.36.0` 废弃 `VLLM_KV_CACHE_LAYOUT=BLHNC`（仅支持 `LBNHC/LBHNC`），启动必须留空由引擎自动选择（`auto`）；(b) 严禁整文件覆写 `qsa.py / hardware_profile.py / connector.py / mtp.py`（会破坏上游 17 参算子签名或 `_forward_prefill_rows`），必须基于新镜像原文件做最小外科补丁；(c) Atlas A5 `v0.36.0` 逐阶实测：`S18` DP=8 Stock (`29.04 D`) -> `S19` Static `5P+3D` Rust `SR-BRing` (`75.09 B`, `device_urma` 原生打通) -> `S20` 11 文件外科叠加（`#28171 + O31 + MTP_W8A8_LM_HEAD + kv_both + FastTidal @ c=112, ngex=false`）跃升至 **`80.34 (A)`（`+5.25` 分）** -> `S21a` 单变量追加 **`#28296` 原地 Draft Decode 更新**再涨 **`+1.24` 分至 `81.58 (A, 0 错)`**（`basic_short_chat 98.4% / 54.73 gQPS`, `basic_batch_decode 100.0% / 18.84 gQPS`, `high_hotspot_skew 52.4%`）；在 `v0.36.0` 上 `enable_npugraph_ex=true` 虽在单轮热态刷出 `basic_short_chat 64.22 QPS / 9.43ms`、`basic_batch_decode 21.01 QPS / 9.28ms`、`adv_code_agent 9.79ms` 等极限峰值，但综合稳态略低于 `ngex=false`（`80.72/80.59 A` vs `81.58 A`），且 `v0.36.0` 并发甜蜜点锁定 `c=112`（`c=120` 回落至 `78.35 B`）。
   - **Atlas A3 `12-27`（`b8491f6bd`）单变量验证 `#28296 + O28` 收益**：未带 `#28296 + O28` 时 `S36s` 每步 MTP Decode 触发 PyTorch 侧重建 QSA 元数据（`78.13 B`）；外科注入 `#28296 + O28_QSA_META_TRITON` 后 `S37` 单变量回升 **`+1.38` 分（`79.51 B`）**，`basic_batch_decode TPOT95` 从 `21.9ms` 骤降至 **`19.0ms（-2.9ms）`**、`basic_short_chat` 跃升至 **`91.3%`**、`adv_multimodal` 达 **`84.7% / 11.24 gQPS`**。

7. **双 Die 整机 8 物理卡（16 Die）线性扩展律、A5 `v0.36.0` 全量 MME-2374 无损认证与 `/dev/shm` 泄漏治理（2026-12-28）**：
   - **Atlas A3 8 物理卡（16 Die）整机扩缩容与物理卡口径对齐**：Atlas A3 单卡为双 Die 封装，跨机型按物理卡数对齐（8 卡 A5 vs 8 卡 H800 vs 8 卡 16 Die A3）时，16 Die 弹性 PD 必须同步按比例放大摇摆池与租约窗口——实测旧 `SWING=3 + kv_lease_duration=120s` 在 `12P+4D` 3:1 扇入下触发 Mooncake `KV lease expired` 报错；修正为 **`SWING=6 (MIN_P=8, MIN_D=4) + kv_lease_duration=180s`** 后，`10P+6D (c=96)` 与 `12P+4D (c=96/112)` 连续实现 `4,896/4,896` 与 `5,712/5,712` **零错完赛**。对比 4 卡 8 Die 基线，`12P+4D (c=96)` 实测达成 **`97.4%–103.5%` 单物理卡线性扩展**（`high_mixed_interference 103.5%`、`adv_code_agent 102.6%`、`adv_multimodal 100.7% / 2.79 gQPS/card` 直接领先 8 卡 H800 DP=8 `2.43/card` 达 **`+14.8%`**，`high_tidal 98.6% / 0.71/card` 领先 `+14.5%`，单卡功耗仅 `249–381 W`）；`c=112`（`14 req/card`）零错刷新单卡吞吐与能效纪录（`basic_short_chat 27.06 QPS`、`adv_longctx_rag 17.73 QPS / SLA 99.9%`）。
   - **Atlas A5 `v0.36.0` 全量 2,374 题 MME 同镜像无损认证**：在 `nightly-main-a5 (v0.36.0)` 上，全套优化 `4P+4D`（`#28296 + #28171 + O31 + kv_both + ngex=false + EC=0 + Auto-SJF`）实测 **`2161.21 / 2800`**（`0` 错、`0` 未解析、`0` 截断、`yes=778/no=1596`，耗时 `176.05s`），同镜像纯 Stock `DP=8` 实测 `2153.74 / 2800`（`c=32` 出现 `22` 次超时、耗时 `470.35s`）：优化栈得分高 `+7.47` 分（`+0.35%`）且端到端快 **`2.67×`**，2,352 共同有效题逐题 `parsed` 一致率 **`93.20%`**（全量 `92.33%`，严过 `>=90%`）、首三字一致率 **`84.57%`**（全量 `83.78%`，严过 `>=80%` 且高于纯 Stock 自比底噪 `~84.2%`）。
   - **多 Die `--ipc=host` 容器 `/dev/shm/vllm_ec_*.mmap` 泄漏隐患与安全回收**：`AscendECCPUConnector` 每 Die 会在宿主机 `/dev/shm/` 创建 `2 GiB` mmap 文件（16 Die 单轮即占 `32 GiB`），容器 `docker stop -t 15` / `SIGKILL` 退出后不会自动 `unlink`，长期累计可将 `1 TiB` tmpfs 撑满至 `100%`（实测残留 `447` 个文件合计 `894 GiB`），导致新引擎初始化阶段 `EngineCore` 写入共享内存时直接崩溃。治理方法：Runner `cleanup()` 必须扫描 `/proc/*/maps` 确认无活跃映射后自动回收本次运行生成的孤儿 `vllm_ec_*.mmap`。

## 2. 负优化与无收益反例（必录 4 要素）

### 反例 A：6P+2D 小池硬泳道隔离（单向 / 双向存在门控 `LONG_REQUEST_TOKEN_THRESHOLD=10000`）
- **完整配置**：Atlas A3 8x 910C，`6P+2D`，`Qwen4-35B-A3B-W4A8`，`CC-Bench v2.1 c=48`，在 Rust 路由器中为 `>10K` 长请求预留 `2` 个专用 Prefill 槽位（先测单向预留 `S10`，再升级为仅在短/长请求同时在途时触发的双向门控 `S11`）。
- **观测结果**：单向隔离虽将 `high_mixed_interference` 推至 `88.5%`，但令纯长请求场景 `high_hotspot_skew` 暴跌至 `6–19%`、`high_tidal` TTFT 恶化至 `22.6s`；升级为双向存在门控（`short_lane_active > 0 && long_lane_active > 0`）后纯长饥饿明显缓解（`high_hotspot -> 40.6%`、`high_tidal -> 9.79s`），但综合分仍较基线 `S9` 净亏 **`-6.86` 分**（`73.89 B` vs `80.75 A`），`high_hotspot_skew` 均值仍仅 `31.2%` vs `47.2%`。
- **物理根因**：6 卡 Prefill 池规模偏小，硬划分出 2–3 卡专用槽后，只要出现零星并发短请求即把长请求吞吐砍半，**统计复用损失超过消除队头阻塞的收益**。
- **工程边界**：硬泳道隔离在 `P <= 6` 的中小池保持默认关闭（`LONG_REQUEST_TOKEN_THRESHOLD=0`），仅建议在 `P >= 16` 的超大规模集群且确认存在 `>64K` 极端长尾混合流量时按需开启。

### 反例 B：在 Atlas A5 上照搬 A3 的 `AUTO_SJF_PRIORITY=0` (`FCFS`) 替代 `priority`
- **完整配置**：Atlas A5 8x 950DT，`5P+3D + EC(2GB)`，`c=96 / 112`，对比 `sched_policy=priority + AUTO_SJF_PRIORITY=1`（`S6v2`）与 `sched_policy=fcfs + AUTO_SJF_PRIORITY=0`（`S6v3`）。
- **观测结果**：切回 `FCFS` 虽将 `basic_batch_decode` TTFT95 从 `1455ms` 降至 `1073ms`、`basic_short_chat` 提升至 `53.31 QPS`，但 `high_mixed_interference` 剧烈回退（`c=112: 83.3% -> 77.2%`；`c=96: 78.8% -> 58.7%`），综合分分别净亏 **`-2.86` 分**（`80.47 -> 77.61`）与 **`-4.35` 分**（`76.76 -> 72.41`）。
- **结论**：A5 在高并发混合场景下仍需保留 Rust `Auto-SJF` 优先级调度。

### 反例 C：Atlas A5 (`950DT`) 上盲套 `ECCPUConnector` (`ec_cpu_bytes=2GB`) 导致 TPOT 恶化与 `-3.86` 分回退
- **完整配置**：Atlas A5 8x 950DT，`5P+3D + Auto-SJF + Zipf(0.33/0.22) + TPOT_DONOR=0`，`c=112`，严格单变量对比 `ec_cpu_bytes=2147483648`（`S6v2`）与 `ec_cpu_bytes=0`（`S6v4`）。
- **观测结果**：关闭 `ECCPUConnector` 后，A5 内部综合分从 `80.41 (A)` 跃升至 **`84.27 (A, medium)`（`+3.86` 分）**，跨硬件总榜首破 `B` 级（`69.87 C -> 72.15 B`）：
  - `high_mixed_interference`: `83.3% / 28.36 QPS / TTFT95 2158ms` -> **`93.3% / 33.13 QPS / TTFT95 1642ms`**（`+10.0pp` SLA、`+16.8%` QPS）；
  - `high_hotspot_skew`: `45.2% / 13.96 QPS / TPOT95 18.2ms` -> **`53.1% / 18.60 QPS / TPOT95 11.5ms`**（`+33.2%` QPS、TPOT 骤降 `-6.7ms`）；
  - `adv_multimodal`: `97.5% / 49.33 QPS` vs **`97.6% / 48.72 QPS`**（零损持平）。
- **物理根因**：Ascend 950DT 的 ViT 编码器本身极快，引入 `ECCPUConnector` 反而制造了额外的 CPU 序列化与 H2D/D2H 拷贝争抢，拖慢 Decode 主循环（`TPOT 11.5ms -> 18.2ms`）。**跨代铁律：A5 必须关闭 `ECCPUConnector`（`ec_cpu_bytes=0`）**，保留 `Auto-SJF + Zipf(0.33) + TPOT_DONOR=0`。

### 反例 D：Atlas A3（910C）盲开 `PR #26460`（`gdn_internal_prefill_checkpoints`）与 `multistream_overlap`（`kv_both`）导致综合分倒退
- **完整配置**：Atlas A3 8x 910C，`6P+2D + O31 + #28171 Persistent TextGR (2048/1024) + MBT=8192 + EC=2GB`，`c=48`，分别做严格单变量对比：(1) `gdn_internal_prefill_checkpoints=true`（`S22`）vs `false`（`S25`）；(2) `multistream_overlap_shared_expert=true`（`S23`）vs `false`（`S22`）。
- **观测结果**：(1) 开启 `gdn_internal_prefill_checkpoints` 虽小幅拉升纯潮汐，但令 `high_mixed_interference` 与 `high_hotspot_skew` 双双掉点 `-5.9pp`，关闭后 `S25` 立即净涨 **`+1.75` 分**（`78.77 B -> 80.53 A`）；(2) 在 `kv_both` 摇摆卡上开启 `multistream_overlap` 虽压低 Decode TPOT（`batch_decode 18.04ms`），但 Prefill 分块期间引发流争用导致综合分掉 **`-2.16` 分**（`80.49 A -> 78.33 B`）。
- **物理根因**：(1) 重复前缀混跑场景下每块写入内部 GDN checkpoint 的带宽写放大抵消了回放收益；(2) `kv_both` 卡在 Prefill 阶段算力已饱和，共享专家双流并行反而放大竞争。
- **工程边界**：Atlas A3 默认保持 `gdn_internal_prefill_checkpoints=false` 与 `multistream_overlap_shared_expert=false`（均留作 `opt-in`）。

### 反例 E：Atlas A3（910C）`MIN_D=1 (SWING=4)` 与 `WEIGHT_NZ_MODE=2` 及 Stage-1 Profile 物理天花板定位
- **完整配置**：Atlas A3 8x 910C，`6P+2D + O31 + #28171 Persistent TextGR + MBT=8192 + EC=2GB`，`c=48`，分别实测：(1) `WEIGHT_NZ_MODE=2`（`S32`）vs 默认 `1`（`S26r/S30`）；(2) `SWING_COUNT=4, MIN_D=1` 允许扩出 `7P+1D`（`S34`）vs `SWING_COUNT=3, MIN_D=2`（`S26r`）；(3) 单卡 3 工况真流量 NPU Profile（`S33`，`r1_c1 / r2_c32 / r4_c4_prefill_16k`）。
- **观测结果**：(1) `WEIGHT_NZ_MODE=2` 综合 `81.32 (A)`（vs `81.59 A / 81.49 A medium` 持平略低 `-0.27` 分，文本微涨但多模态回撤 `-4.1pp`），保持默认 `1`；(2) 放开 `MIN_D=1` 虽将 `high_tidal` 从 `48.4% / 10.38s` 推至 `50.7% / 9.12s`，但单 Decode 卡令 `basic_short_chat` 跌 `-19.4pp`（`89.9% -> 70.5%`）、多模态跌 `-15.2pp`（`82.6% -> 67.4%`），综合净亏 **`-4.37` 分**（`77.22 B`），与 A5 `S16a` 共同确立**8 卡集群跨代铁律：`SWING_COUNT=3, MIN_P=4, MIN_D=2`**；(3) `S33` Profile 实证当前 12-25 CANN `9.3.0` 栈在 A3 上 `in_proj_qkvz` 已达 `84.5%` Cube MAC 物理天花板，其余主体为 CANN 二进制融合核（`MoE GMM 25–34%`、`QSA 11–22%`、`GDN Phase-6 15–18%`）与自有 `#28171` 持久核（`8.8–9.2%`），5 连测稳居 `80.78–81.59 (A)`（含两例 `medium` 置信度 A 级 `S30 81.49 A` / `S35 81.03 A`）。

### 反例 F：Atlas A3（64GB）`kv_both` 叠加 `CUDAGRAPH_MM_ENCODER=1` 显存越界与 `c=64` 下 `d_reqs=24` 过灵敏抽调
- **完整配置**：Atlas A3 8x 910C（单卡可用 HBM `61.28 GiB`，`gpu_memory_utilization=0.90`），在 `S29`（`c=64` 冠军栈）上分别测试：(1) `FastTidal(4,4,d_reqs=24)`（`S39`）vs `sustain=8, cd=10, d_reqs=32`（`S29`）；(2) 开启 `CUDAGRAPH_MM_ENCODER=1`（`S40`）。
- **观测结果**：(1) `S39` 在 `c=64` 下 `d_reqs=24` 依然过于灵敏地将 Prefill 卡翻给 Decode，导致综合分从 `77.09 (B, medium)` 回落至 `75.50 (B)`（`-1.59` 分，`adv_code_agent 49.5% -> 43.8%`、`adv_multimodal 55.7% -> 48.2%`），二次证实 A3 必须锁定 `d_reqs=32`；(2) `S40` 在 `b0/b1/b2`（`kv_both` + `FULL_DECODE_ONLY` ACLGraph）启动阶段捕获 ViT 图时触发 `NPU out of memory (Tried to allocate 274.00 MiB; 59.94/61.28 GiB allocated)`。
- **工程边界**：A3 64GB `kv_both` 节点在 `gpu_memory_utilization=0.90` 下必须保持 `cudagraph_mm_encoder=false`（或在显式调低 `gpu_memory_utilization<=0.84` 权衡 KV 容量后再开）；潮汐触发阈值按跨代标定锁定 A3 `d_reqs=32`、A5 `d_reqs=24`。

### 反例 G：Atlas A5 `v0.36.0`（`EC=0`）单变量开启 `cudagraph_mm_encoder=1` 导致 `6.13 GiB` 图显存挤占与多模态 `-44%` 回退
- **完整配置**：Atlas A5 8x 950DT，`v0.36.0` `4P+4D Elastic (SWING=3)` + `EC=0` + `ngex=false` + `#28296` + `Auto-SJF`，`c=112`，严格单变量开启 `cudagraph_mm_encoder=true`。
- **观测结果**：`kv_both` 节点启动日志捕获 `36` 张编码器图（`Encoder CUDA graph capture complete. Captured 36 graphs across 1 paths`），额外占用 **`6.13 GiB`** NPU 图显存，直接将单卡 KV Cache 由 `32.53 GiB` 压缩至 **`26.12 GiB`（`-20%`）**；而 `--enforce-eager` 的纯 Prefill 实例完全跳过编码器图捕获（`0.0 GiB`）。即使在完全无外部干扰的 `r=1/3`（`basic_short_chat 100.0% SLA / 61.80 QPS`），`adv_multimodal` 仍由 `92.7% / 46.77 QPS` 骤降至 **`52.2% / 26.17 QPS`（`-44%`）**。
- **工程边界**：Atlas A5 `v0.36.0` 在 `EC=0` + `kv_both` 架构下保持 `cudagraph_mm_encoder=false`（`opt-in`），避免为 `kv_both` 引入 `6+ GiB` 图显存税与变分辨率图桶回退开销。

## 3. 验证与复现

- 饱和度三点包络校验：`python3 -m infer_rsi.bench.saturation_probe --hardware atlas_a5_950dt_8die_5p3d --model qwen4_35b_a3b --from-scorecards <c96.json> <c112.json> <c128.json>` -> 输出 `ceiling_verified: true, bracket_gap_per_die: 2.0`。
- TextGR NZ 跳过验证：Prefill 日志不再出现 `Prepared TextGR FRACTAL_NZ copies for 81 modules (700448768 bytes)`，Decode 正常保留该行。
