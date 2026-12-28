---
title: "8×Ascend 950 DT 真实权重多模态音视频扩散全栈优化：自研 Ascend C 1:2 MIX Attention（M1–M6）、实权色彩修复、无源码侵入 Serving 插件与 192 组八路实测复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 950 DT (Ascend950DT_9582, 96 GiB HBM/card, 32 AIC + 64 AIV, HCCS / 灵衢 2.0)"
stack: "PyTorch 2.13.0 + torch_npu 2.13.0 + CANN 9.3.0.P253 + bisheng (dav-3510) + Triton-Ascend 3.6.0 + vLLM-Omni 0.35.0rc2 + HCCL"
os_env: "Linux aarch64 (containerized, HCCL_NPU_SOCKET_PORT_RANGE unset)"
workload: "真实权重 50 层多模态音视频 DiT（H=5376, 56H×128D）+ 50 层多模态文本编码器 TP=8 + ViT Video VAE + Audio VAE；4 任务族（T2VA / I2VA / Ref2VA-1img / Ref2VA-5img）× 3 时长（5/10/15s，124/243/362 帧，1344×768 @ 24 fps）× 2 参考图分辨率集（768p 1.03 MP vs 2K 3.69 MP）= 24 格 × 8 路线（192 次 1-step warmup + 1×20-step 实测）+ 单卡 38K–76K Attention 算子瀑布"
outcome: success
status: verified
updated: 2026-12-28
tags: [950, 950dt, diffusion, ascendc, hif8, mxfp4, block-sparse, triton-ascend, adaln-cache, color-fidelity, vllm-omni, residency, no-gain, reverted]
sources:
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
---

# 8×Ascend 950 DT 真实权重多模态音视频扩散全栈优化：自研 Ascend C 1:2 MIX Attention（M1–M6）、实权色彩修复、无源码侵入 Serving 插件与 192 组八路实测复盘

## 背景与优化目标
- **承接关系**：在前序 [2026-12-23 确定性随机权重 18 组消融复盘](2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) 验证了 Ascend 950 DT（`Ascend950DT_9582`，96 GiB HBM，32 AIC + 64 AIV）硬件基础约束与原生 MXFP4/BSA/Triton 精度原型后，本轮切换至**真实预训练权重**完成全栈生产收官：
  1. **单算子突破**：用 Ascend C（`dav-3510` `1:2 MIX` Cube→UB 直通）打破 `triton-ascend 3.6.0` 的 Cube↔Vector GM 落盘墙，沿 `M0(BF16) → M1(BF16) → M3(FP8) → M4.1/M4.2/M4.3(HiF8 稠密/块稀疏) → M5(MXFP4×HiF8) → M6(双 MXFP4+Prefix-FP8)` 逐代压榨至 Fixpipe 硬件屋顶线；
  2. **真实权重泛化与色彩精度门禁**：覆盖 2 套场景参考分辨率（参考集 A：768p `1344×768` / `1.03 MP`；参考集 B：2K `2560×1440` / `3.69 MP`，单图像素 `3.57×`）× 4 任务族 × 3 时长 = 24 格，引入 `float64` 潜空间 PSNR、SSIM、锐度与 4 维色彩影调指标（`CIELAB C*`、`HSV Sat`、`L_std`、黑位/高光 `Δp02/Δp98`）及多模态盲评，**淘汰随机权重看似可行但真实权重发糊的 4-bit 方案**，定位并修复 8-bit 方案色彩发灰根因；
  3. **零源码侵入通用 Serving 接入**：在 **不修改 vLLM-Omni 源码** 前提下，通过插件实现 950 DT 三档（BF16 无损加速 / 稠密 8-bit / 块稀疏 8-bit）8 卡常驻服务，并完成 8 路线 × 24 格 = **192 次**端到端基准与 **120 组**量化/色彩审计。
- **硬性范围约束**：全程 **不开扩散步缓存（DiT Cache）、不开轻量 VAE**，所有性能测试统一执行 **1-step Warmup + 1×20-step 正式测速**（独立版计生成与 MP4 落盘，Serving 版计本地 HTTP 发起至完整 MP4 落盘）。

---

## 瓶颈诊断证据（`torch_npu.profiler` + `msprof PipeUtilization`）

### 1. 单卡 Attention 硬件管道演进（`msprof`，`[1, 7, 38000, 128]`，对比 CANN 9.3 BF16 SDPA `12.647 ms`）
- **M0 基线（CANN BF16 `12.647 ms / 409.2 TF/s`）**：`MAC=98.8% / Fixpipe=95.3% / AIV=86.3%`，Cube 算力打满。
- **M3（FP8 `BN=256`，`9.207 ms`）**：Cube MAC 降至 `74.4%`，**AIV FP32 Softmax 冲至 `94.3% (8.68 ms)` 成为新瓶颈**。
- **M4.1（128 宽 FP16 Softmax + `QF322F16_PRE` + HiFP8 `qmax=16`，`8.750 ms`）**：AIV 压降至 `73.2% (6.41 ms < MAC 6.53 ms)` 彻底打穿 Vector 墙，**瓶颈转移至 Fixpipe `85.0% (7.44 ms)`**（`CO2Layout::ROW_MAJOR` L0C 读口 NZ→ND 转置受 `~128 B/cyc` 锁死）。
- **M4.2（`CO2Layout::NZ` + `BN=512` L0C 双段累加，`7.052 ms / 733.9 TF/s`）**：Fixpipe 骤降至 `5.87 ms (83.3%)`，Cube MAC 冲至 `89.3%`。
- **M6 v9f（双 MXFP4_E2M1 + 1-Block Prefix-FP8，`5.945–6.187 ms / 837–871 TF/s`）**：`Fixpipe` 达到 **`97.4% (5.79 ms)` 硬件物理屋顶线**（`S=76K` 实测 `874 TF/s`，相对 CANN BF16 **`2.38×`**）。

### 2. 8 卡 SP=8 稠密 8-bit DiT 单步剖析（`torch_npu.profiler Level1`，5s 768p 单参考图热态，单步 `832.08 ms`）
- **时间线闭合**：纯计算 `812.33 ms`（**`97.63%`**）+ 暴露通信 `17.04 ms`（**`2.05%`**，总 HCCL `85.88 ms` 中 `80.2%` 被计算掩盖）+ **NPU Free 仅 `2.71 ms (0.33%)`**（较无融合前 `50.32 ms / 5.72%` 压缩 **`18.6×`**）。
- **算子占比拆解（分母 `832.08 ms`）**：
  1. 自研 M4.2 HiF8 Attention（`×350`）：**`429.53 ms (51.62%)`**（`mac=88% / fix=82% / vec=80% / mte2=73%`）→ **核心主战场**，直接催生 M4.3 融合预处理与 M4.3-BSA 块稀疏；
  2. INT8 GEMM（`QuantBatchMatmulV3 ×300` `238.73 ms`，`mac=99%` 已贴屋顶线）+ BF16 AdaLN（`10.37 ms`）：**`249.10 ms (29.94%)`**；
  3. M4.2 前后校准碎核（`~5,650` 次小算子）：**`58.13 ms (6.99%)`** → 融合为 M4.3 单预处理核直接收复；
  4. Layout/PHAA 搬运 `21.74 ms (2.61%)`；Triton `Mod V2 + CrossBlk` `20.11 ms (2.42%)`；暴露通信 `17.04 ms (2.05%)`；Triton QK-RoPE `15.84 ms (1.90%)`；DynamicQuant `10.81 ms (1.30%)`；SwiGLU `6.62 ms (0.80%)`。

---

## 分步消融与收益记录

### A. 单算子 Ascend C `1:2 MIX` Attention 瀑布（`单变量` + `msprof Profiler实证`，单卡 `[1, 7, 38000, 128]`）
> **同温测速铁律**：950 DT 单卡持续满载触发 ~394 W TDP 热降频（约 `-13%`，CANN BF16 冷态 `12.65 ms →` 稳态 `14.65–14.93 ms`），所有对比均附同循环交替热稳态倍率，分母统一为同温 CANN 9.3 原生 BF16 SDPA。

| 阶段 | 算子方案（`QK / Softmax / PV`） | 归因类型 | 冷突发耗时 / 算力（相对 M0） | 热稳态交替（相对同温 M0） | `msprof` (`MAC / Fix / AIV`) | D2 SQNR / PSNR (`S=8192`) | 结论 |
| :--- | :--- | :--- | ---: | ---: | :--- | ---: | :--- |
| **M0** | CANN 9.3 原生 BF16 SDPA | 基线 | `12.647 ms` / `409.2 TF/s` (`1.000×`) | `14.65–14.93 ms` (`1.000×`) | `98.8% / 95.3% / 86.3%` | `55.63 / 73.64 dB` | 基线 |
| **M1** | Ascend C `BF16 / FP32 / BF16` (`BM=128, BN=128`, L0C 4-buff + Host tiling cache) | `单变量` | **`12.457 ms`** / `415.5 TF/s` (**`1.015×`**) | — | `98.9% / 95.2% / 85.8%` | `55.45 / 79.40 dB` (位级 `240 dB`) | **保留（BF16 插件基线）** |
| **M3** | `FP8 E4M3 / FP32 / FP8` (`BN=256`, `pScale=256`, `K/V-Smooth + H_128`) | `单变量` | **`9.207 ms`** / `562.1 TF/s` (**`1.374×`**) | `10.205 ms` (**`1.463×`**) | `74.4% / 90.3% / 94.3%` | **`34.85 / 58.80 dB`** | 保留（中间里程碑） |
| **M4.1** | `HiFP8(qmax=16) / 128w FP16 DN / HiFP8` (`QF322F16_PRE`) | `单变量` | **`8.750 ms`** / `591.5 TF/s` (**`1.445×`**) | `9.949 ms` (**`1.469×`**) | `74.6% / 85.0% / 73.2%` | **`34.62 / 58.57 dB`** | 保留（打穿 Vector 墙） |
| **M4.2** | `HiFP8(qmax=16) / 128w FP16 NZ-512` (`CO2Layout::NZ + BN=512` L0C 双段累加) | `单变量` | **`7.052 ms`** / **`733.9 TF/s`** (**`1.793×`**) | `7.42–8.02 ms` (**`1.73–1.79×`**) | `89.3% / 83.3% / 81.5%` | **`34.62 / 58.57 dB`** (`PadLeak=0`) | **保留（8-bit 稠密冠军）** |
| **M5.3c** | `MXFP4_E2M1 UOS+1-Blk Pref-FP8 / Spec1W-NZ512 / HiFP8` | `单变量` | **`6.655–6.679 ms`** / `778 TF/s` (**`1.90×`**) | `6.78–7.17 ms` (**`1.94–1.96×`**, `76K 2.05×`) | `75.9% / 84.9% / 72.3%` | **`27.18 / 51.13 dB`** (`PadLeak=0`) | 单算子保留（4b×8b 冠军） |
| **M6 v7** | `Dual MXFP4_E2M1+Pref-FP8 / Exact-NoVselr`（精确双趟） | `单变量` | **`6.984–7.026 ms`** / `741 TF/s` (**`1.81×`**) | — | `54.6% / 82.0% / 92.6%` | **`25.41 / 49.36 dB`** | 单算子精确备选 |
| **M6 v9f** | `Dual MXFP4_E2M1+Pref-FP8 / Spec1W-NoVselr` | `单变量` | **`5.945–6.187 ms`** / `871 TF/s` (**`2.04–2.13×`**) | **`6.04–6.20 ms`** (**`2.15–2.30×`**, `76K 874 TF/s / 2.38×`) | `64.4% / 97.4% / 81.4%` | **`24.62 / 48.57 dB`** | **单算子屋顶线冠军** |

### B. 8 卡真实权重整网迭代与色彩修复（单样例 5s 单图 2K 参考图主线 + 7 组色彩对照）

| 阶段 / 配置 | 优化项（粒度） | 归因类型 | 关键耗时（含对比分母） | 精度与色彩指标（相对独立 BF16） | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| `Step 0 (S0_base)` | 纯 BF16 + Tiles VAE + `phaa=7` + 末层 AdaLN BF16 | 基线 | 5s 2K 单图 `38.39 s`；7 组均值 `58.56 s`（`1.00×`） | 基准 (`1.000×`) | 锁定基线 |
| `Step 1 (Step1_m43_fused)` | INT8 ND GEMM + M4.3 融合预处理/HiF8 FA + 64-AIV Triton `Mod V2`/`CrossBlk`/`QK-RoPE`/`SwiGLU` + `AudioVAE BF16`（L3） | `联合改动`（Profiler 实证气泡 `-18.6×`） | 5s 2K 单图 **`21.80 s`**（相对 `S0` `1.76×`）；7 组均值 `32.51 s`（`1.80×`） | `vLat 27.14 / aLat 29.44 dB`，但低饱和场景尾段 `L_std=0.978×`、`Δp98=-0.008` 偏淡 | 演进为 `Step1_adaln_int8` |
| `Step 2a–2f`（调度拐点扫频） | 固定前 2 步 + **末 4 步（`l4`）稠密** + 中段原生 BSA `sp=0.50–0.55` + `mask_reuse=2`（L3） | `单变量`（扫 `l3/l4/l5`、`mr2/4`） | 5s 2K 单图 `20.03 s`（`l3` `20.80 s` 虽略快但触发 `CLEARLY_SOFTER`） | 证实 **`l4` 是去糊精确拐点**、`mr=2` 为锐度上限 | 锁定 `e2+l4+mr2` |
| `Step 3a–3g`（自研 M4.3-BSA） | 自研 Ascend C Round-Robin HiF8 块稀疏 NZ-512（`sp=0.55–0.60`）替代原生 BF16 BSA（L3） | `单变量`（vs `Step2f` `19.90 s`） | 5s 2K 单图 **`17.64–17.82 s`**（较同调度原生 BF16 BSA 省 **`-2.26 s` / `-11.4%`** 且省 **`-3.8 GiB`** 显存） | `vLat 24.24 dB`，视觉锐度通过 | **保留** |
| `Step 5a3`（纯 8-bit 稀疏冠军） | INT8 + M4.3-BSA `sp=0.70` + `e2+l4` + **`prefix_extra=1024`** + `mr=2`（L3） | `单变量`（对比 `sp65/70/75`, `ep0/1024`） | 5s 2K 单图 **`16.82 s`**（DiT `658.1 ms/step`，较 `S0` **`2.28×`**）；7 组均值 `23.31 s`（相对 `S0` 均值比 `2.51×`） | 8/8 盲评全绿，但未修末层前低饱和尾段 `L_std=0.972×`、`Δp02=+0.0076 / Δp98=-0.0311` | 演进为 `Step5a3_adaln_int8` |
| **色彩统一修复（`*_adaln_int8`）** | 21 点 AdaLN 缓存 + **末层 AdaLN W8A8 投影（`final_adaln=int8`）**（L3/L2） | **`单变量`**（7 组实权 A/B） | **`0 ms` 额外开销**（`Step5a3` 7 组均值 `23.31 → 23.23 s`，`Step1` `32.51 → 33.08 s` 同档） | 低饱和 5 组尾段 `L_std` **`0.972× → 1.037×`**、`C*` `1.047× → 1.058×`、黑位/高光偏移 `Δp02/Δp98` 由 **`+0.0076 / -0.0311 → -0.0052 / +0.0192`**；2 组亮色对照无过冲 | **保留（生产默认）** |
| **Serving 插件缓存扩容** | `adaln_cache.max_bytes` 由 **`256 MiB → 2 GiB`** + 非 DLO 直接常驻 + 惰性 CPU `adaln_proj`（`~26 GiB`）卸载（L2） | **`单变量`**（缓存扩容）；`联合改动`（插件整栈） | 5s 单图 `Step1` **`33.24 → 21.95 s`（`-34.0%`）**；5s `I2VA` `S0_base` **`48.47 → 32.35 s`（`-33.3%`）**；规避 Host 锁页 OOM `EL0004` | 72/72 请求零原生回退，色彩 `C*/Sat/L_std` 与独立版严格对齐 | **保留（生产默认）** |

### C. 8 卡 24 格 × 8 路线完整端到端汇总（192 次正式实测，1-step Warmup + 1×20-step）
> **参考图分辨率对性能的显著影响**：参考集 A 全部参考图为 `1344×768`（`1.03 MP`），参考集 B 为 `2560×1440`（`3.69 MP`，单图像素 `3.57×`）；两者 `T2VA/I2VA` 耗时在 `±2%` 内一致，但参考集 B 的 `Ref2VA-1img` 约慢 `+22%`、`Ref2VA-5img` 约慢 `1.9×–2.0×`。原生 Serving 严格零源码修改（BF16 选实测更快的 `USP8 + DLO allgather` `32.89 s` vs `TP8` `35.04 s`；8-bit 选 `INT8 USP8` 无 DLO `26.22 s` vs `MXFP8` `26.52 s`）。

| 路线 | 档位 | 参考集 A（768p 参考 · 12 格合计） | 参考集 B（2K 参考 · 12 格合计） | 相对同栈基线加速 | 相对原生 Serving INT8 加速 | 12 格量化色彩均值（参考集 A / B，`CIELAB C*` · `L_std`） |
| :--- | :--- | ---: | ---: | :--- | :--- | :--- |
| **独立推理框架** | `S0_base` (BF16) | `1176.50 s` | `1375.86 s` | `1.00×` | `0.92× / 0.93×` | `1.000× · 1.000×` (ref) |
| **独立推理框架** | `Step1_adaln_int8` | `652.01 s` | `757.81 s` | **`1.80× / 1.82×`**（vs 独立 `S0`） | `1.65× / 1.69×` | `1.054× · 1.082×` / `1.067× · 1.050×`（vLat `26.82 / 24.16 dB`） |
| **独立推理框架** | `Step5a3_adaln_int8` | **`440.53 s`** | **`517.45 s`** | **`2.67× / 2.66×`**（vs 独立 `S0`） | **`2.44× / 2.47×`** | `1.056× · 1.070×` / `1.049× · 1.053×`（vLat `25.79 / 23.60 dB`） |
| **原生 vLLM-Omni（零改码）** | `BF16` (`USP8+DLO`) | `1219.05 s` | `1429.68 s` | `1.00×` (Omni BF16) | — | 10 组代表对照独立 `S0`：`SSIM 0.751`，`C* 0.999×` |
| **原生 vLLM-Omni（零改码）** | `INT8` (`USP8`) | `1076.90 s` | `1278.04 s` | `1.00×` (Omni INT8) | `1.00×` | — |
| **vLLM-Omni + 插件** | `950_s0_base` (BF16) | **`1188.14 s`** | **`1400.88 s`** | **`1.03× / 1.02×`**（vs 原生 BF16） | — | **`0.996× · 0.999×`** / **`1.001× · 0.998×`**（10 组 vs 原生 BF16 `SSIM 0.803`，最高 `0.969 / 36.44 dB`） |
| **vLLM-Omni + 插件** | `950_step1` (稠密 8b) | **`719.47 s`** | **`840.59 s`** | **`1.50× / 1.52×`**（vs 原生 INT8） | **`1.50× / 1.52×`** | `1.061× · 1.076×` / `1.081× · 1.046×` |
| **vLLM-Omni + 插件** | `950_step5a3` (稀疏 8b) | **`508.85 s`** | **`616.50 s`** | **`2.12× / 2.07×`**（vs 原生 INT8） | **`2.12× / 2.07×`** | `1.060× · 1.065×` / `1.057× · 1.031×` |

---

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测指标变化（显式对比分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| **真实权重全层 / 中段 4-bit MXFP4 W4A4 DiT 量化**（`Step5d1/5d2` 全层 & `Step5b2` 中段 40 层 FFN） | `reverted` | 全层 W4A4 5s 2K 单图 `18.70 / 15.61 s`、中段 40 层 `Step5b2` `15.95 s`（较 `S0` `2.41×`，较 `Step5a3` `16.82 s` 快 `-5.2%`），但真实权重多场景主观评审大面积偏糊淘汰 | 随机权重下 57.9 dB 掩盖了真实图像高频纹理对 4-bit 截断的极端敏感性；首尾层 4-bit 直接触发 `CLEARLY_SOFTER`，即便仅中段 40 层 FFN W4A4 在 36 格跨场景盲评中人工通过率仍不达生产标准，最终全线退回纯 8-bit | [ascend-950.md](../wiki/hardware/ascend-950.md) · [diffusion-capacity-and-measurement.md](../wiki/inference/diffusion-capacity-and-measurement.md) |
| **`Step4b1–4b6` 真实权重 W4A8 混合精度线性层** | `reverted` | 相对同配置 INT8（`17.82 s / 709.4 ms`），FFN W4A8 反慢 **`+58.1 ms/step`**（`18.95 s / 767.5 ms`，`+6.3%` E2E）、全层 W4A8 更慢至 `19.77 s / 811.8 ms`，且 `vLat` 跌 `-2.25 dB`（`24.24 → 21.99 dB`） | 950 DT W4A8 走 865 T FP8 MAC 并额外承担 4→8-bit 解包开销，在计算受限大矩阵下速度与精度均劣于原生 ND INT8 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-w8a8-gemm-layout-and-dispatch.md](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| **`Step4c7/4c8` `HCCL_OP_EXPANSION_MODE=AIV` 替代 `AI_CPU`** | `reverted` | 相对同配置 `AI_CPU`（`17.82 s / 709.4 ms`），单步暴慢 **`+235.9 ms/step`**（`945.3 ms`，E2E `22.79 s`，**`+27.9%`**） | 950 DT 的 64-AIV 已被自研 M4.3-BSA 与 Triton 持久化融合核打满，HCCL 切 AIV 触发严重 AIV 算力争抢；必须锁定 `AI_CPU` | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| **`Step4a3` SP=8 通信量化 `QuantA2A`（FP8 All-to-All）** | `reverted` | 相对同配置 BF16 All-to-All（`730.6 ms/step`）反慢 **`+17.6 ms/step`**（`748.2 ms/step`，`+2.4%`） | **910B→950 跨代反转**：950 DT 灵衢 2.0 互联带宽充足，FP8 通信量化/反量化开销超过传输字节缩减收益（与 910B3 HCCS 相反） | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| **`Step4a4` Video VAE 解码降精度至 BF16** | `reverted` | 仅省 `-0.08 s` E2E（`-0.4%`），但 `vLat` 骤降 `-1.24 dB`（`24.11 → 22.87 dB`） | 收益可忽略却显著损伤视觉保真度，回滚保持原高精度解码合同 | [diffusion-capacity-and-measurement.md](../wiki/inference/diffusion-capacity-and-measurement.md) |
| **`Step4a5` SP 头分段 `phaa_num=4` 对比 `phaa_num=7`** | `no-gain` | `18.11 s` 相对 `phaa=7` 无净加速且显存增 `+2.8 GiB` | 重叠粒度变粗且扩大单段通信缓冲，确认 `phaa=7` 为 950 DT SP8 最优 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| **`Step3f / Step4c5` 块稀疏掩码复用 `mask_reuse=3/4` & `Step2b / Step4c4` 末 3 步稠密（`l3`）** | `no-gain` / `reverted` | `mr=3/4`（`17.94 / 17.92 s`）较 `mr=2`（`17.82 s`）无加速且微纹理发软；`l3` 触发 `CLEARLY_SOFTER` | 掩码构建耗时占比极低，过度复用或缩短末尾稠密步（`<4` 步）得不偿失 | [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) |
| **BF16 50 层常驻开启 DLO `--dlo-no-use-allgather`** | `failed` | 启动即触发宿主机锁页内存 OOM：**`aclrtMallocHostWithCfg` `EL0004`** | 8 worker 各自锁页完整 50 层 BF16 权重（`8 × ~38.5 GiB`）打爆宿主机锁页 DMA 池；96 GiB 950 DT 应关闭 DLO 改用普通 CPU 惰性卸载 `adaln_proj`（`~26 GiB`） | [ascend-950.md](../wiki/hardware/ascend-950.md) · [diffusion-capacity-and-measurement.md](../wiki/inference/diffusion-capacity-and-measurement.md) · [host-os-triage.md](../playbooks/host-os-triage.md) |
| **原生 Serving 8-bit `MXFP8` 对比 `INT8`（均 `USP8` 常驻）** | `no-gain` | 5s 单图 `MXFP8` `26.52 s` vs `INT8` `26.22 s`（`+1.1%` 噪声内无净胜出） | 950 DT 上原生 ND INT8 已达计算屋顶线，Serving 8-bit 基线优先选更稳的 INT8 | [npu-ascend-w8a8-gemm-layout-and-dispatch.md](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| **Ascend C Attention 研制期 5 项硬件/编译器死路**：① `M1 BN=256` BF16 爆 L0B；② `M3` `2×QF322F32_PRE` 串行发 FP32；③ `HiFP8 qmax=32768` 线性缩放；④ `M4.2` 大 `__simd_vf__` 触发 `ccec 9.3` W-reg 溢出；⑤ `P = MXFP4_E1M2` | `failed` / `reverted` | ① 报 `507015`（`64 KB > 32 KB` L0B DB 单槽）；② 反慢 **`+2.93 ms`**（`9.21→12.13 ms`）；③ SQNR 暴跌 **`-12 dB`**（`22.77 dB`）；④ 运行报非法指令 `02000586 <unknown>`（`errcode 330`）；⑤ 比 `E2M1` 低 `-0.70 ~ -1.26 dB` | ① BF16 仅 `BN=128`、8-bit 才可用 `BN=256`；② Fixpipe `dualDstCtl!=0` 禁开 `quantPre`（`169`），仅减半字节的 `QF322F16_PRE` 或 `CO2Layout::NZ BN=512` 才正收益；③ HiFP8 变长尾数黄金区为 `qmax=16, pScale=16`（3-bit 尾数）；④ 须拆双精简 VF + 掩码外提 + `llvm-objdump` 检 `<unknown> == 0`；⑤ 块内指数衰减权重需 `E2M1` `12×` 动态范围而非 `E1M2` `7×` | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| **跨框架（vLLM-Omni vs Diffusers）纯 BF16 逐像素 SSIM 误判** | `no-gain`（诊断边界） | 10 组代表样例中，**未启插件的原生 Omni BF16** 对独立 BF16 均值 `SSIM=0.751`（与 `950_s0_base` `0.749` 重合），但色彩 `C*/Sat/L_std = 0.996×–1.001×`、强约束 5s 达 `0.946`（vs 原生 Omni `0.969 / 36.44 dB`） | 两边 `seed=42` 与抽噪/帧数完全一致，但跨框架 BF16 浮点累加顺序 `1–2 ULP` 差异在 1,000 层扩散中放大为弱约束镜头后段构图分支或 2–5 帧切镜偏移；插件无损验收须以同框架原生 BF16 为第一对拍基线并叠加色彩影调指标 | [diffusion-capacity-and-measurement.md](../wiki/inference/diffusion-capacity-and-measurement.md) · [inference-triage.md](../playbooks/inference-triage.md) |

---

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：增量合并至既有 [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md)（未建重复卡、零 `model_arch`），补齐 Ascend C `1:2 MIX` M1–M6 实机算力阶梯与 `97.4%` Fixpipe 屋顶线、HiFP8 `qmax=16` 黄金尾数区、`MXFP4_E2M1 > E1M2`、`ccec 9.3` W-reg 非法指令 `02000586` 校验门禁、`HCCL_OP_EXPANSION_MODE=AI_CPU` 必选、`QuantA2A` 跨代反转及 DLO 宿主机锁页 `EL0004` 边界。
- **正向与边界反哺 `wiki/`**：
  - [Ascend 950 Attention/MoE/Vector 融合模式](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md)：将本机单算子 M1–M6、M4.3-BSA 调度拐点（`l4/mr2/ep1024`）及 64-AIV `Mod V2`+CrossBlk 融合实证并入 950 矩阵行与正文，同时记录 5 项核级死路与真实权重 4-bit 发糊边界；
  - [扩散链路的容量边界、条件缓存与测量归因](../wiki/inference/diffusion-capacity-and-measurement.md)：补齐 96 GiB 非 DLO 常驻、AdaLN 缓存 `256 MiB → 2 GiB`（`-33%` E2E）、末层 AdaLN W8A8 色彩/对比度修复、4 维色彩评测口径、跨框架 BF16 SSIM 蝴蝶效应及真实权重淘汰 4-bit 实证；
  - [Ascend NPU 序列并行通信流水与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)：就地合并 950 矩阵行，建立「910B3 HCCS 开 QuantA2A 正收益 vs 950 DT 灵衢 2.0 关 QuantA2A（防 `+17.6 ms/step` 负优化）与禁 AIV HCCL（防 `+235.9 ms/step` 核争抢）」跨代场景分界；
  - [Ascend 三平台 W8A8 GEMM 布局与分派](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md)：补充 950 DT 真实权重下 W4A8 整网反慢 `+58 ms/step`、原生 Serving 8-bit `INT8` 胜 `MXFP8` 以及全层/中段 4-bit W4A4 在真实多模态扩散画质上退回纯 8-bit 的场景分界。
- **L0 决策树反哺**：同步更新 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md) 与 [Host CPU/内存/NUMA/OS 排查决策树](../playbooks/host-os-triage.md)（新增 DLO Host 锁页 `EL0004` OOM、AdaLN 缓存 LRU 抖动、末层 AdaLN 色彩发淡、HCCL AIV 争抢、`ccec 9.3` `errcode 330` 与跨框架 BF16 SSIM 误判条目）。
