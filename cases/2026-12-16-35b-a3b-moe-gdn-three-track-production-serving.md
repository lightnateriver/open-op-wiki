---
title: "35B-A3B 混合 GDN/MoE VLM 三线融合生产推理服务：场景 SLA 边界、双机复核与可复用方法论"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, 910b, a800, arm64]
interconnect: [hccs, roce, nvlink]
bottleneck: [launch-bound, comm, memory-bw, os-sched, memory-cap]
model_arch: [moe, vlm]
hardware: "Ascend 910C (320-vCPU & 192-vCPU Atlas A3 Dual-Host), Ascend 910B1 (8-Card 4P+4D), NVIDIA A800 (DFlash/DMTP)"
stack: "vLLM-Ascend (Atlas A3 / v0.34.0rc1 / nightly-main) + CANN (HDK 25.5.1) + PD 调度代理"
os_env: "Linux / ARM64 container (dual-host 320-vCPU & 192-vCPU, zero cross-host delta mixing)"
workload: "35B-A3B W4A8 混合 GDN/QSA/256E-top8 MoE/ViT VLM；覆盖 10K+16 图重多模态、16K 纯文本解码、生产混合流（45% 对话+30% 代码+25% 12K RAG）及图文深度思考投机解码"
outcome: success
status: verified
updated: 2026-12-16
tags: [ascend-910c, ascend-910b, moe, gdn, pd-disaggregation, chunked-prefill, multimodal-ttft, speculative-decoding, dflash, dual-host]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md
  - cases/2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md
---

# 35B-A3B 混合 GDN/MoE VLM 三线融合生产推理服务：场景 SLA 边界、双机复核与可复用方法论

> **知识定位与归因边界**：本文收口 35B-A3B 混合 GDN/QSA/稀疏 MoE/ViT 架构的三条研发主线（910B1 多模态 TTFT/TPOT、910C 吞吐与 PD 稳定性、A800 DFlash/DMTP 以训助推）的**通用系统规律、跨机双宿复核证据与反面排雷账本**。其中第 1 节为 910C 双机严格同口径配对实测；第 2 节中的 910B1 `Exp 51–53` 全链路汇总与 A800 复合 DMTP 属跨线汇总 / 联合改动参考（A800 暂未单建硬件卡），不直接拆解为单项通用 `verified` 倍率。

---

## 1. 核心物理定律：混部 Chunked-Prefill 帕累托墙 vs PD 分离破局

在昇腾 A3 910C 上，我们对混部 `dp2_1die`（启用基础并发/图捕获补丁栈）在两台异构核数宿主（`320vcpu_a3_910c` 与 `192vcpu_a3_910c`）上完成了严格同集独立复核（`Suite 2 1.0 QPS`，均值输入 `5,968` token，输出 `368` token，门禁 `TTFT P95 ≤ 3000 ms`、`TPOT P95 ≤ 35 ms`、`ITL P99 ≤ 250 ms`）：

| 配置 / 拓扑 | 宿主核数 | 单 Die 吞吐 (`tok/s/die`) | `ITL P95` | `ITL P99` | `TTFT P95` | `TPOT P95` | SLA |
|---|---|---:|---:|---:|---:|---:|---|
| 混部 `MBT=2048` | `192vcpu` (6 轮) | `159.6–165.3` | `176.7–207.8 ms` | **`197.1–220.1 ms`** | `2049–2151 ms` | `25.6–27.5 ms` | **6/6 PASS** |
| 混部 `MBT=2048` | `320vcpu` (2 轮) | `165.2–165.7` | `173.7 ms` | **`198.3–212.5 ms`** | `2068–2078 ms` | `25.8–26.4 ms` | **2/2 PASS** |
| 混部 `MBT=8192` | `192vcpu` (2 轮) | `165.4–166.8` | **`39.7–44.7 ms`** | **`469.8–479.3 ms`** | **`1701–1709 ms`** | `24.8–25.0 ms` | **0/2 FAIL** |
| 混部 `MBT=8192` | `320vcpu` (2 轮) | `164.7–164.7` | — | **`492.8–496.3 ms`** | **`1695–1704 ms`** | `25.1–25.2 ms` | **0/2 FAIL** |
| 混部 `MBT=8192 + thr=2048` | `192vcpu` (2 轮) | 落回 2048 包络 | `176–178 ms` | `225 ms` | 落回 2048 包络 | 落回 2048 包络 | PASS（无净收益） |
| **PD `1P1D` (`MBT=8192`)** | `192vcpu` (2 轮) | `163.2–164.1` | **`33.1–33.6 ms`** | **`34.0–34.4 ms`** | `1754–1923 ms` | **`16.6–18.4 ms`** | **PASS（P99 降 6×）** |
| **PD `1P1D` Python (`MBT=8192`)** | `320vcpu` | `163.8` | — | **`33.7 ms`** | `1918.0 ms` | **`16.2 ms`** | **PASS（双机误差 <1%）** |
| **PD `3P1D_4die` (`4.0 QPS`)** | `192vcpu` | `132.2`（总 **`528.8`**） | — | **`49.6 ms`** | **`1614.5 ms`** | `28.7 ms` | **全点 PASS（总吞吐 1.62×）** |

- **可复用机理结论**：
  1. 混部调参无法同时买到低 `ITL P95` 与低 `ITL P99`：`--long-prefill-token-threshold 2048` 作用于 **Step** 而非单条 Prompt，所有在途 Decode（含 550 token 短对话）仍须排队等待长 Prompt 切片，因此退回 `MBT=2048` 包络；
  2. **PD 分离从架构上消除共享预算**，`1P1D` 将 `ITL P99` 压降 **6×**（`stall_rate_200ms = 0.00%`），且高负载下瓶颈转移至 Prefill 队列（`1P1D` 死于 `TTFT P95 3670 ms`，而非 Decode）；扩至 `3P1D_4die` 即可在 `4.0 QPS` 全点达标；
  3. **P:D 配比推演**：`3P1D` 在 `4.0 QPS` 时 `TTFT` 仅用 54% 预算而单 D 的 `TPOT` 已达 82%，预示 **`2P1D`（3 Die）** 为单 Die SLA 吞吐甜点。

---

## 2. 跨平台可复用核心优化成果（三线收口）

1. **910B1 重多模态 TTFT（V0 → Exp 51–53）与纯文本整图解码（B0 → B3）**：
   - `10K 文本 + 16 图` 经 53 轮迭代（六维归因：框架/调度/图 `49.8%` `753.4 ms`、多模态预处理/访存 `24.3%` `368.6 ms`、分布式均衡 `11.0%` `166.1 ms`、通信/重叠 `7.2%` `108.5 ms`、C++ 运行时/异步下发 `4.3%` `65.6 ms`、AscendC/Triton 专核 `3.4%` `52.0 ms`），`C=1 TTFT` **`1,938.23 → 425.68 ms（-78.04%，净省 1,512.55 ms）`**，`C=16 TTFT -68.37%`，`C=16` 输出吞吐 **`+79.26%`（`523.02 tok/s`）**；
   - **关键深水区机理（`Exp 17/21/26/30/31/38/43/45/51–53`）**：异步 MTP 覆写前 `Event` 同步修复 C16 接受率坍塌（`1.5% → 50.1%`）；逐卡本地 INT8 量化 + 接收端 `Σ(q_i·s_i)` 省去 82 次全局同步屏障；256 行交替 QSA Query 分片将卡对不均压至 `0.32 ms`；4 槽设备侧 Epoch 计数器将 163 次 P2P-HCCS 通信收入整图；3 路并行仿射 GDN 递推使 `ChunkFwdH` 减半（`30.6 → 15.3 ms`）+ 恒等填充（`g=0, β=0`）解锁 30 层 GDN 全入图；**Router 直出 FP32（`Exp 45` 单轮 `-12.17 ms`）消除 40 层 72 次隐式 BF16→FP32 回退**；3 路 MoE 入口 GEMM 合并（`Exp 43`）；63 处算子 `RunOpApiV2` 异步入队与常驻 GDN 工作区（`Exp 51–52`）；全序列 LPT-v2 专家重排（`Exp 53`，校准分布相关）。
   - `16K` 纯文本解码发现 `MTP-3` 下 `C × 4` 超出旧捕图上限 `32` 退回 Eager 的悬崖；将上限扩至 `128` + 切换 **`FULL_DECODE_ONLY` 整图** + `HCCS/AIV/NZ/Engram` 重叠（`B3`），`C=1 TPOT` 降至 **`8.74 ms`**，`C=16` 提速 **`9.86×`（`139.9 → 14.19 ms`）**，`C=32` 吞吐达 **`1,567.6 tok/s`**。
   - **TTFT/TPOT 边界守恒定理（910B1 与 910C 首字复用联合实证）**：P 端首字直出把 P→D 交接时间（`~116 ms` @ 910B1 / `~152 ms` @ 910C）从 `TTFT` 挪入首字后的 `M-1` 个间隔（摊入 `+0.23 ms/tok` @ 512 out、`+2.41 ms/tok` @ 64 out），属于计时边界重标定而非解码变慢，净 `E2E` 在 512 输出下缩短 `1.38–1.56 s`。
2. **910C 吞吐主线与开源反哺（`vllm-project/vllm-ascend`）**：
   - **GDN 16 槽异步环缓冲（`#25863`）** 根治 50% 越界崩溃；**W4A8 `EP=False` 精度修复（`#25901`）** 挽回全量 MME 至 `2178.31`；**ACLGraph 权重常驻热重捕获（`#25894` / `#26135`，借鉴社区权重常驻热重捕获方案）** 将单轮实验周期从 **`403 s` 压降至 `8.1 s`（~50×）**；
   - 自研 **无共享全专家单卡（`N×1-Die`）+ Token 感知代理** 在 910C 上将 8 并发单卡吞吐提升 **`+54%..+62%`**（`317.7–318.8 tok/s/die`），并落地代码级分层自动退让补丁注册表。
3. **A800 DFlash/DMTP 以训助推（跨线汇总参考）**：
   - 基于 44,800 位置视觉依赖诊断（前段 `Q1 46.4%` vs 后段 `Q4 16.4%` 的 2.8× 坍塌），采用**复合 DMTP（原生首字直连 × 轻量并行尾部）+ 多目标联合损失函数**，在图文 10 并发深度思考评测集上将 7 步接受率提升至 **`22.82%（+3.68pp）`**，吞吐提升至 **`707.8 tok/s（+11.8%` vs 原生 7 步、`+25.7%` vs 开源 DFlash）**。

---

## 3. 反面排雷与测量卫生账本（Do-Not-Repeat）

- **已证伪路径与精度红线**：
  - 910C：`MBT=1024`（吞吐 `-16.3%`、TTFT/TPOT 全面爆表）；`MBT=8192 + --long-prefill-token-threshold 2048`（退回 2048 包络）；PD 混合代理进程并非 `1.0 QPS` CPU 瓶颈（实测仅占 `2.99%` 单核 vs `EngineCore 121–126%`）；`MTP=3` 在 910C PD 上全面劣于 `MTP=2`；
  - 910B1（实测反例 / Exp 15 / Exp 50）：**残差 Norm 直出 INT8**（76 处对 4 路 HC `[T, 8192]` 共享单缩放因子，虽省 `-2.42 ms` / `6.7 GB` BF16 读写，但全量 MME 暴跌 **`-150.4 pts`** `1,921.86 → 1,771.44` → 永久淘汰）；**QSA KV 4KB 对齐**（修正 `lcm(16,...)` 造成的 `offset%512=192` 偏移与 `2.22× aic_mte2` 停顿，10 层 GBSA 省 `12.38 ms`，但合包版 MME 跌至 `1,850.65–1,897.76 < 1,905.8` 未获隔离确认 → 未采纳，可作 910C 单变量复测候选）；**`Exp 15` 激活+元数据合包**破坏 512B 对齐（`2080/2144 B`）拖慢 AllGather `+11.5 ms`；**`Exp 50` 懒捕获 ViT 图**导致 MTP 接受率跌至 `19.22%`。
- **工程避坑**：
  - 首字复用必须明确 **Single-Owner 账本契约**：由 D 端 SSE 首字 usage 调整回调统一负责 `prompt_tokens - 1 / completion_tokens + 1`（代理严禁重复 `+1`），且代理仅在 `has_prompt_ids && (pd_mm_features || no image_url) && max_tokens != 1` 时启用首字复用；P 端 PD 多模态预处理钩子须同时覆盖 `process_inputs` + `process_inputs_async` + `Scheduler._free_request` 兜底，避免多模态 `pd_mm_features` 丢失导致 `--strip-d-messages` 失效或首字重复；
  - `vllm-rs` 前端拒收显式 `--mm-processor-cache-gb`（须置空省略）；`v0.34` 跨版本须对补丁模块做签名与符号级 Auto-Yield；
  - 严禁将 `stall_rate_200ms` 悬崖指标当作单调趋势，尾延迟一律以 `itl_ms.{p50,p95,p99}` 联合判读；严禁跨镜像代际或跨宿主核数混算增量。

## 关联条目
- 硬件档案：[Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md) · [Ascend 910B 硬件约束档案](../wiki/hardware/ascend-910b.md)
- 关联技术与运维页：[Ascend 1P1D 解码全图捕获、MTP 与 HCCS 调优](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md) · [vLLM Recipes 跨硬件校准](../wiki/inference/vllm-recipes-api-and-cross-hardware-verification.md) · [Atlas A3 HDK 25.5.1 升级 Runbook](../playbooks/ascend-a3-hdk-upgrade.md)
- 关联消融案例：[910C Round 6 收官复盘](2026-12-11-35b-a3b-moe-gdn-ascend-910c-r6-hybrid-opt.md) · [8×Ascend 910B1 1P1D 解码基线消融](2026-12-11-ascend-910b1-1p1d-decode-baseline-ablation.md)
