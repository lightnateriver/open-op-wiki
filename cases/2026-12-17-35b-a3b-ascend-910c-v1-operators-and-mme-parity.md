---
title: "Ascend 910C 35B-A3B V1.0 里程碑：48-AIV AscendC TextGR V2、GDN W8A8 精度归因与双机多维能效收口"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce]
bottleneck: [compute, memory-bw, launch-bound, os-sched]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, dav-2201, 320-vCPU & 192-vCPU Dual-Host)"
stack: "vLLM-Ascend (Atlas A3 / CANN 9.3.0 / HDK 25.5.1) + AscendC (bisheng dav-2201) + C++17 PD Proxy"
os_env: "Linux / ARM64 container (dual-host 320-vCPU & 192-vCPU, strict zero cross-host delta mixing)"
workload: "35B-A3B W4A8 混合 GDN/QSA/MoE/ViT VLM：10K+16 图重多模态、生产混合流（含真实板级功耗采样）及全量 2,374 题 MME 多信号精度门禁"
outcome: success
status: verified
updated: 2026-12-17
tags: [ascend-910c, ascendc, dav-2201, textgr, gdn-w8a8, quantization-attribution, mme-parity, energy-efficiency, dual-host]
sources:
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
---

# Ascend 910C 35B-A3B V1.0 里程碑：48-AIV AscendC TextGR V2、GDN W8A8 精度归因与双机多维能效收口

> **归因边界与测量卫生**：本文汇总 Ascend 910C（`dav-2201`）上 12 组单变量消融（`arm0–arm11`）、30 层逐层量化误差探针、`2P+1D` 配对合体实测与 `192vcpu` 双机复核。第 1–2 节均为严格单变量控制对照（同镜像、同权重、同宿主机），第 3 节为联合合体场景实测；所有精度均以冻结基座 **3 连测 Pure Stock 统计均值 `2186.23 ± 11.85`（中位数 `2186.80`，无损带 `±2σ = [2162.5, 2209.9]`）**联合 14 类 Yes/No 分布、parsed 一致率（`>=90%`）与首三字一致率（`>=80%`，Stock 自比 `84.46%`）为唯一准绳。

---

## 1. 48-AIV AscendC `TextGatedResidual` V1 → V2（`dav-2201`, `192 KB` UB）

原生 `aclnnTextGatedResidual`（`59.15 ms`）+ `_hc_combine_final_rowpair`（`20.50 ms`）合计占 Prefill 设备时间 `21.0%`（`79.65 / 378.79 ms`）。在开源社区 [xiaonaiping114/qwen4-1p1d-ttft](https://github.com/xiaonaiping114/qwen4-1p1d-ttft)（Apache-2.0, @xiaonaiping114）的 48-AIV 双缓冲基线（V1）之上，针对 Atlas A3（`dav-2201`, `192 KB` UB）实施 5 项单核微架构升级形成 V2：
1. **整行 `16 KB` 连续 MTE2/MTE3 突发 + 跨行双缓冲预取**：将 `hc=4 × groupDim=2048` 由 4 次 `4 KB` 小块搬运合并为单次 `16 KB` 整行突发，并跨行预取 `inQueRes_` 与 `inQueBlk_`（`outQueComb_` 深度 `1` 与 RMSNorm 天然重叠，总 UB `174 KB < 192 KB`）；
2. **融合 `Axpy` 替代 `Muls+Add`**，将 combine 向量指令减半；
3. **4 通道批量 RMSNorm 单屏障（`1× V_S` 替代 `4× V_S`）**：以 32B 对齐步长写 `scalarUb[c*8]`，一次性 32-float 向量化 `Muls/Adds/Rsqrt`，仅执行 1 次 `V_S` 流水同步；
4. **UB 内直读 BF16 `injection` 并转换**：彻底消除每步 164 次主机侧 `aclnnCast` 核函数下发；
5. **`GateMix` 整行 `16 KB` 突发 + 1-shot 8192 元素树形归约**（`136 KB` UB，`4096+2048` 两步完成 4 通道归约）。

| 验证层级与指标 | 原生 Stock（`arm0`） | AscendC V1（`arm4`） | **AscendC V2（`arm11`）** | V2 相对 Stock / V1 |
|---|---:|---:|---:|---|
| 单 Die 微基准 `M=2048`（含 combine） | `668.7 us` | `248.1 us` | **`199.0 us`** | **`3.36×`** / **`1.25×`**（`cos=0.999995, v1v2=1.000000`） |
| 单 Die 微基准 `M=8192`（`hc_combine_norm`） | `2592.5 us`（总） | `461.4 us`（CN） | **`362.4 us`（CN）** | 贴合 `~370 us` HBM 屋顶线（总 `947.9 us`, **`2.73×`**） |
| 端到端 Prefill Trace 总设备时间（`files=7`） | `378.79 ms` | `348.63 ms` | **`340.26 ms`** | **`-10.2% (-38.53 ms)`** / **`-8.37 ms`** |
| `qwen4_hc_combine_norm` / `gate_mix` 耗时 | `79.65 ms`（合） | `24.04 / 12.71 ms` | **`18.61 / <10.9 ms`** | CN **`-22.6%` vs V1**，GM 掉出 Top-10 |
| `1P+1D` `1.5 QPS` SLA / `2.5 QPS` 原始吞吐 | PASS / `~191/die` | PASS / `194.12/die` | **PASS `148.62` / `195.66/die`** | `1.5 QPS` P90 交互 **`60.30 tok/s`**，`2.5 QPS` TTFT P95 **`7508.3 ms`** |
| 全量 `2,374` 题 MME 总分（相对 `2186.23±11.85`） | `2186.23 ± 11.85` | `2181.72 (-0.38σ)` | **`2198.12 (+1.00σ)`** | **100% 无损**（`errors=0, Yes/No=907/1467`） |

- **负例 / 无收益边界（Do-Not-Repeat）**：
  - `w_up`（`[8192, 256]` 瘦高矩阵，`K=256`）转 `FRACTAL_NZ`（`arm9`：`UP_NZ=1`）在单 Die 微基准（`206.8 vs 199.0 us` @ `M=2048`、`1009.6 vs 947.9 us` @ `M=8192`）与端到端 Trace（`352.95 vs 348.63 ms`）均慢于 ND，应仅对 `w_down`（`[272, 8192]`）启用 NZ、`w_up` 保持 ND；
  - 冻结镜像已原生内建 FP32 Router 直出（`AscendGateLinear` Tier-4 `torch.mm(..., out_dtype=torch.float32)`），无须重复打补丁（`arm3` 充当对照 #2，MME `2182.46`）。

---

## 2. 30 层 GDN 动态 W8A8 量化精度因果归因与修复

全量 3 投影动态 W8A8（`in_proj_qkvz + in_proj_ba + out_proj`，`MIN_TOKENS=1536`）虽降 Prefill 延迟，但全量 MME 跌至 `2158.01`（`-2.38σ`，落出 `-2σ` 无损警戒带）。两阶段归因彻底锁定根因：
1. **2,101 题全一致 Stock 逐题 Diff**：仅 **`14 / 2101`（`0.67%`）** 为严格 W8A8 系统性翻转，全部集中于细粒度视觉感知（`artwork:5, celebrity:3, scene:3, color:1, posters:1, landmark:1`）；
2. **30 层真实权重+激活敏感度探针（单 Die 14 秒）**：`in_proj_b`（`mean rel_l2 = 4.49%`, L36 **`7.90%`**, 离群比 **`279.3×`**）与 `in_proj_a`（`3.74%`, L34 `5.28%`）指数衰减门控投影误差最高，而仅占 GDN 线性 FLOPs `0.62%`；同时 `out_proj`（`[2048, 4096]`）位于状态读出后直入 4 路 HC 残差流；
3. **四组全量 MME 因果消融**：

| 消融组 | 量化投影 | BF16 保护投影 | 全量 MME（`2,374` 题） | 相对 Stock 均值（`2186.23±11.85`） | 结论 |
|---|---|---|---:|---|---|
| `arm2`（全量 W8A8） | `qkvz + ba + out` | 无 | `2158.01` | `-28.22 (-2.38σ)` | 落出无损带（不作为默认） |
| `arm10`（保护 `ba`） | `qkvz + out` | `in_proj_ba` | `2171.03` | `-15.20 (-1.28σ)` | 挽回 `+13.0 pts`，回到 `±2σ` 内 |
| **`arm8`（保护 `out`）** | `qkvz + ba` | **`out_proj`** | **`2185.49`** | **`-0.74 (-0.06σ)`** | **挽回 `+27.5 pts`，与原生无损齐平** |

- **可复用工程规则**：GDN W8A8 默认仅量化占 `71%` FLOPs 且激活平滑的 `in_proj_qkvz`（`[10240, 2048]`），**同时将 `in_proj_ba` 与 `out_proj` 默认保在 BF16（`BA=0, OUT=0`）**；若追求极限速度开启 `OUT=1`，必须标注默认关闭与约 `-0.7%..-1.3%` 细粒度视觉精度风险。

---

## 3. 联合合体实测、双机 `192vcpu` 收口与能效对标

- **精简无损 `Pre-Forward Opt`**（`arm6`：关闭 `VIT_PRELAUNCH`，保留 zero-sync QSA union + `PIN_MEMORY=False` + `MTP_CACHE_ONLY` + `GDN_META_REUSE`）：`1P+1D 10K+16图` `C=16` TTFT P50 **`-18.9%`** / P95 **`-22.2%（-2.86 s）`**，纯 `PRE_FWD_OPT` MME **`2189.55 (+0.28σ)`**；
- **`320vcpu` `2P+1D`（3 Die）配对合体（真实板级功耗采样）**：
  - **纯 BF16 无损合体（TextGR + Pre-Forward Lean）**：全量 MME **`2192.28 (+0.28% / +0.51σ)`**，`10K+16图 C=16` P95 较同机对照降 **`-25.4%（10493.6 → 7828.6 ms）`**，`mixed_prod_hybrid` `4.0 QPS` 达 **`0.544 J/tok` / `1.838M tok/MW`**；
  - **终极合体（TextGR V2 + Pre-Forward Lean + `GDN qkvz-only W8A8`）**：`5.0 QPS` 全量 SLA PASS 且 **`TTFT P95 2635.8 → 2109.0 ms（-20.0% / -527 ms）`**，`4.0 QPS` `0.546 J/tok` / `1.831M tok/MW`，`5.0 QPS` `0.591 J/tok` / `1.691M tok/MW`，`10K+16图 C=1` 降至 **`1254.1 ms`**，全量 MME **`2166.45 (-1.67σ)`** 位于 `±2σ` 内；
- **`192vcpu` 同源复核与 `v0.34` 边界**：`1P+1D (SK=0)` `1.0 QPS` 全量 SLA PASS（`166.58 goodput/card`, `TTFT P95 1749.6 ms`, `TPOT P95 17.41 ms`, `ITL P99 40.06 ms`, `157.5 W/card`, `0.946 J/tok` / `1.058M tok/MW`）；在 `v0.34` 容器中无条件传 `--engram-config` 会触发 `EngramConfig` 非空 n-gram 层校验拒绝，跨版本启动器须按模型能力条件注入；
- **4-Die A3 独立双发射基准一致性（37/37 权重全量 SHA-256）**：两轮独立启动（`PP2 Prefill + DP2 Decode`）在 `C=16`（`4K in / 1K out`）测得 `783.73 vs 773.24 tok/s`（`1.3%` 方差，`tpot_p95 18.47 vs 18.58 ms`，`6/6` Needle 召回，`99.975%` 外部 KV 命中率，`0` 抢占）；同时暴露 SSE 粘包下 `chunk_itl_median_ms` 失真至 `0.016 ms`，应以 `tpot_p90_ms`（`1000/tpot_p90` 交互度）+ `chunk_itl_p99_ms` + 板级功耗 `J/tok` 联合评估。

## 关联条目
- 硬件档案：[Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md)
- 关联消融案例：[35B-A3B 三线融合生产推理服务](2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md) · [Ascend 三平台 W8A8 GEMM 边界](2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md)
