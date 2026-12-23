---
title: "8×Ascend 950 DT 多模态音视频扩散推理 SP=8 分步消融、原生 MXFP4/BSA 加速与类 7-bit INT8-PV / MXFP8 Attention 复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 950 DT (Ascend950DT_9582, 96 GiB HBM/card, 32 AIC + 64 AIV, HCCS)"
stack: "PyTorch 2.13.0 + torch_npu 2.13.0.post1 + CANN 9.3.0.P253 + triton-ascend 3.6.0 + HCCL"
os_env: "Linux (containerized, HCCL_DETERMINISTIC=true)"
workload: "50 层多模态音视频 DiT + 50 层多模态文本编码器 + ViT Video VAE + Audio VAE；Ref2VA 单参考图，1344×768 (768p)，124 帧 / 24 fps，SP=8 + text_encoder_tp=8；1-step Warmup + 20-step 实测（确定性随机权重基准）"
outcome: success
status: verified
updated: 2026-12-23
tags: [950, 950dt, diffusion, sp8, mxfp8, mxfp4, uos, npu-bsa, triton-ascend, dot-scaled, int8-pv, kv-smooth, tiles-vae, no-gain]
sources: []
---

# 8×Ascend 950 DT 多模态音视频扩散推理 SP=8 分步消融、原生 MXFP4/BSA 加速与类 7-bit INT8-PV / MXFP8 Attention 复盘

## 背景与优化目标
- **场景画像**：在单机 8× Ascend 950 DT（`Ascend950DT_9582`，每卡 96 GiB HBM，32 AIC + 64 AIV，机内 HCCS）上，对多模态音视频扩散推理链路（50 层 DiT + 50 层多模态文本编码器 TP=8 + ViT Video VAE + Audio VAE）执行从零拉起到全链路优化，严格按 **P0 纯 BF16 基线 → P1 无损融合与 Tiles VAE → P2 8-bit/4-bit GEMM 量化 → P3 原生块稀疏 Attention → 加餐：片上融合近无损 MXFP8 / FP8 / 7-bit INT8-PV Attention** 逐项消融。
- **硬性范围约束**：全程 **不开扩散 Cache、不开轻量 VAE、不动图像独立分支**。
- **测量与精度契约（重要边界声明）**：
  - 因真实预训练权重尚未就位，所有 SP=8 端到端压测采用**确定性逐参数随机权重 + 固定合成单参考图 + 固定推理种子 + `HCCL_DETERMINISTIC=true`**，统一执行 **1-step Warmup + 20-step × 1 实测**；所有变体在 `float64` 下与锁定的纯 BF16 基线参考张量计算 Video/Audio Latent PSNR 与 CosSim；
  - **可验证边界**：本轮严格实证了 950 DT 硬件/CANN 9.3/Triton-Ascend 3.6 的**算子耗时、显存水位、API 约束、编译器竞态与相对 BF16 基线的数值一致度**；**真实权重下的感知画质（口型/纹理/时序连贯性）与生产块稀疏度上限仍须在真实权重就位后独立签核**（单算子量化 Attention 已额外使用 3.0σ K / 2.5σ V 重离群值分布专项压测）。

## 瓶颈诊断与单算子微基准证据
1. **基线阶段拆分（`S0_base_stages`，E2E `41.723 s`）**：
   - 20 步 DiT 去噪块：`28.075 s`（含 `0.030 s` 阶段外围开销，20 步内核累和 `28.045 s`；占 E2E **`67.3%`**，DiT 中位 `1400.68 ms/step`）；
   - Video VAE 解码（legacy）：`10.679 s`（占 E2E **`25.6%`**）；
   - 50 层文本编码器（非驻留）：`1.678 s`（`4.0%`）；Audio VAE 解码：`0.955 s`（`2.3%`）；参考图编码：`0.095 s`。
2. **950 DT 单层 GEMM 微基准（`单变量`，FFN up `5120×5376→28672`，对比 BF16 `3.661 ms`）**：
   - INT8 W8A8 ND：**`1.91×`**（`53.3 dB`）；
   - MXFP8（`float8_e4m3fn`）：**`1.96×`**（`42.8 dB`）；原生融合 `npu_swiglu_mx_quant` + MXFP8 Down 相对分离 BF16 SwiGLU+Down 为 **`2.05×`**（`2.177 → 1.061 ms`）；
   - MXFP4 UOS（`scale_alg=2`，W4A4）：**`3.70×`**（`3.661 → 0.989 ms`），较 MXFP4 OCP 同耗时且高 `+0.34 dB`；
   - MXFP4 Dual-Scale：`3.01×`（`1.215 ms`，较 UOS 慢 `+22.9%`）；MXFP4 W4A8：仅 `1.42×`。
3. **950 DT 单算子 Attention 微基准（`单变量`，`[1, 7, 38000, 128]`，对比 CANN 原生 BF16 SDPA `12.63 ms`）**：
   - CANN 9.3 原生 `npu_block_sparse_attention`（`TND` + `int8` 128×128 块掩码）：`sp=0.0` `12.35 ms`（`108.9–109.7 dB` 无损）、`sp=0.5` `6.61 ms`（**`1.91×`**）、`sp=0.7` `4.32 ms`（**`2.92×`**）、`sp=0.8` `3.16 ms`（**`4.00×`**）；
   - 自研 Triton-Ascend 3.6.0 片上融合 K/V-Smooth 量化 Attention（3.0σ K / 2.5σ V 重离群值）：
     - K-Smooth（$K - \bar{K}$）+ V-Smooth（$V - \bar{V}$）数学等价平滑带来 **`+24.8 dB`** 精度跃升（`56.72 → 81.51 dB`）；
     - `mxfp8`（原生 `tl.dot_scaled(e4m3)` QK + BF16 PV）：**`75.99 dB`**（单头 `72.94 dB`，`max_diff=0.01562` = 1 BF16 ULP），`18.4 ms`（慢于 CANN BF16 SDPA `12.64 ms`，受 Triton Cube↔Vector GM 落盘约 `+4 ms` 限制；与 Triton BF16 `18.30 ms` 持平，128×256 配置可达 `16.09–16.86 ms`）；
     - `fp8`（块-128 FP8 QK + per-channel FP8 PV）：**`80.77 dB`**（单头 `79.21 dB`，1 BF16 ULP）；
     - `vc_int8pv7`（块-128 INT8 QK + 7-bit 无符号 INT8-PV `P ∈ [0, 125]` 零 V-bias）：**`82.68 dB`**（单头 `80.56 dB`，1 BF16 ULP）。

## 分步消融与收益记录（基线 + 17 组消融，共 18 组 SP=8 768p 20-step 实测）
> **分母与归因说明**：下表「相对前序变化」以各步紧邻父对照为分母，「相对 `S0` 累计」统一以 `S0_base_stages`（E2E `41.723 s`、DiT 20-step `28.045 s`、DiT 中位 `1400.68 ms/step`、Video VAE `10.679 s`、Peak Alloc `69.84 GiB`）为分母；表内 DiT 列括号百分比按 20-step 总耗时计算、毫秒差按单步中位数计算（二者差异 `<0.25 pp`，下方 No-Gain 表与关联页引用单步中位百分比处均显式标明 `中位`）；因全表为 `1-step warmup + 20-step × 1` 单次实测，个别步骤存在单次微抖（如 `S3_4` 相对 `S3_2b` DiT 单次微抖 `+0.438 s / +4.65%`，但文本编码省 `-1.487 s` 仍实现净 E2E `-6.75%`）；未拆测的多项同改明确标为 `联合改动`，不升格为单项 `verified` 规律。

| 步骤 / Tag | 优化项（粒度） | 归因类型 | E2E (s)（相对 `S0`） | DiT 20-step (s) / 中位 (ms) | Video VAE (s) | 峰值 Alloc / Resv (GiB) | Video / Audio Latent PSNR (dB) | 结论 |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| `S0_base_stages` | 纯 BF16 SDPA + BF16 GEMM，未融合 RMSNorm，legacy VAE | 基线 | `41.723` (`1.00×`) | `28.045` / `1400.68` | `10.679` | `69.84 / 73.62` | `120.00 / 120.00` (ref) | 锁定基线 |
| `S1_1_rmsnorm_rope` | `npu_rms_norm` + 64-AIV Triton QK-RMS/Partial-RoPE + RoPE 缓存（L3/L2） | `联合改动`（单核 RoPE `单变量 2.29×`） | `41.227` (`1.01×`, `-1.19%`) | `27.576` / `1377.81`（较 `S0` `-1.67%`） | `10.694` | `69.84 / 73.62` | `79.98 / 73.18` (`cos 1.000000`) | 保留 |
| `S1_2_swiglu_modulation` | `S1_1` + 权重预置换 `npu_swiglu` + 64-AIV Triton RMS+AdaLN / GateResidual（L3） | `联合改动` | `41.415` (`1.01×`) | `27.119` / `1354.83`（较 `S1_1` `-1.66%`；较 `S0` `-3.30%`） | `10.726` | `69.84 / 73.60` | `78.89 / 70.75` (`cos 0.999999`) | 保留 |
| `S1_3_atten_npu_fa` | `S1_2` + 显式 `npu_fusion_attention`（L3） | `单变量`（vs `S1_2`） | `41.773` (`1.00×`) | `28.109` / `1404.57`（较 `S1_2` **`+3.65%` / `+49.74 ms`**） | `10.650` | `69.84 / 73.60` | `78.89 / 70.73` | **淘汰（负优化）** |
| `S1_4_phaa7_aicpu` | `S1_2` + SP 头分段 `phaa_num=7` + `HCCL_OP_EXPANSION_MODE=AI_CPU` + 设备端同步（L2） | `联合改动`（vs `S1_2`） | `40.583` (`1.03×`, 较 `S1_2` `-2.01%`) | `26.931` / `1344.53`（较 `S1_2` `-0.69%`） | `10.589` | `69.84 / 77.31` | `78.89 / 70.75`（与 `S1_2` 位一致） | 保留 |
| `S1_4b_phaa2_aicpu` | 同 `S1_4` 仅改 `phaa_num=2`（L2） | `单变量`（vs `S1_4`） | `40.143` (`1.04×`) | `27.033` / `1350.46`（较 `S1_4` `+5.93 ms`） | `10.550` | `69.84 / 82.69`（**`+5.37 GiB`**） | `78.89 / 70.75` | **淘汰（劣于 `phaa=7`）** |
| `S1_5_vae_tiles` | `S1_4` + Tile 化 ViT Video VAE 后端（含 950 跳过 `FRACTAL_NZ` 走原生 ND）（L2/L3） | `单变量`（vs `S1_4`） | **`31.034`** (**`1.34×`**, 较 `S1_4` `-23.53%`) | `26.876` / `1342.66` | **`1.033`**（较 `S1_4` **`10.25×`** / 较 `S0` **`10.34×`**） | `68.39 / 77.30` | `78.89 / 70.75`（与 `S1_4` 位一致） | **保留** |
| `S2_1_int8` | `S1_5` + INT8 W8A8 ND GEMM + 共享 QKV 输入量化（L3） | `联合改动`（vs `S1_5`；单层 `1.91×` 单变量） | **`27.698`** (**`1.51×`**, 较 `S1_5` `-10.75%`) | `23.099` / `1155.17`（较 `S1_5` **`-14.05%`**） | `0.972` | `50.45 / 59.49`（较 `S1_5` `-17.93 GiB` Alloc） | **`73.51 / 60.25`** (`cos 0.999998`) | **保留（最高精度 8-bit）** |
| `S2_2_mxfp8` | `S1_5` + 原生 MXFP8 GEMM + 共享 QKV + `npu_swiglu`（L3） | `联合改动`（vs `S1_5`；单层 `1.96×` 单变量） | `27.316` (`1.53×`, 较 `S1_5` `-11.98%`) | `23.117` / `1156.12`（较 `S1_5` `-13.99%`） | `1.071` | `51.00 / 60.24` | `67.94 / 51.05` (`cos 0.999992`) | 保留 |
| `S2_2b_mxfp8_swiglu_mx` | `S2_2` + CANN 9.3 原生融合 `npu_swiglu_mx_quant`（50 blocks）（L3） | `单变量`（vs `S2_2`） | `27.410` (`1.52×`) | **`23.059` / `1152.68`**（较 `S2_2` `-3.44 ms/step`） | `1.122` | `51.00 / 60.32` | `67.93 / 51.05` (`cos 0.999992`) | **保留（8-bit 最快 DiT）** |
| `S2_3_mxfp4_uos` | `S1_5` + 原生 MXFP4 UOS（`scale_alg=2`，全 300 线性层）（L3） | `单变量`（vs `S1_5`；单层 `3.70×` 单变量） | **`24.655`** (**`1.69×`**, 较 `S1_5` `-20.55%`) | **`20.613` / `1029.37`**（较 `S1_5` **`-23.30%`**；较 `S0` **`1.36×`**） | `1.165` | **`42.03 / 51.26`**（较 `S0` **`-27.81 GiB`** Alloc） | **`57.92 / 40.14`** (`cos 0.999921`) | **保留（最优 4-bit GEMM）** |
| `S2_4_mxfp4_dual` | `S1_5` + MXFP4 Dual-Scale（L3） | `单变量`（vs `S2_3`） | `26.098` (`1.60×`) | `21.969` / `1097.92`（较 `S2_3` **`+6.58%` / `+68.55 ms`**） | `1.054` | `42.18 / 51.68` | `57.43 / 39.63`（较 `S2_3` `-0.49 dB`） | **淘汰（速度精度双输）** |
| `S3_2_bsa_sp50` | `S2_3` + 原生 `npu_block_sparse_attention`（`sp=0.50`，稠密多模态前缀+局部对角+Top-K）（L3） | `单变量`（vs `S2_3`） | **`16.884`** (**`2.47×`**, 较 `S2_3` `-31.52%`) | **`12.626` / `629.17`**（较 `S2_3` **`-38.75%`**；较 `S0` **`2.22×`**） | `1.046` | `42.03 / 49.05` | **`57.82 / 40.00`**（较 `S2_3` 仅 **`-0.10 dB`**） | **保留** |
| `S3_2b_bsa_sp70` | `S2_3` + 原生 `npu_block_sparse_attention`（`sp=0.70`）（L3） | `单变量`（vs `S2_3`） | **`13.221`** (**`3.16×`**, 较 `S2_3` `-46.38%`) | **`9.426` / `468.69`**（较 `S2_3` **`-54.27%`**；较 `S0` **`2.98×`**） | `0.982` | **`42.03 / 45.99`** | **`57.54 / 39.65`**（较 `S2_3` 仅 `-0.38 dB`） | **保留（实测最快 DiT）** |
| `S3_4_speed_champion` | `S3_2b` + 50 层文本编码器 NPU 常驻（`text_encode_s 1.635→0.148 s`, `11.05×`）（L2） | `单变量`（vs `S3_2b`） | **`12.329`** (**`3.38×`**, 较 `S3_2b` `-6.75%`, 较 `S0` **`-70.45%`**) | `9.864` / `493.57`（单次微抖） | `1.126` | `51.72 / 54.95`（`+9.68 GiB` Alloc，96 GiB 充裕） | `57.54 / 39.65`（与 `S3_2b` 位一致） | **保留（E2E 速度冠军）** |
| `S3_3a_vc_mxfp8_attn` | `S1_5`（BF16 GEMM）+ Triton-Ascend 3.6 `tl.dot_scaled` MXFP8 + K/V-Smooth Attention（L3） | `单变量`（vs `S1_5`） | `36.464` (`1.14×`) | `32.111` / `1603.52`（较 `S1_5` **`+19.48%` / `+260.86 ms`**） | `0.982` | `68.39 / 76.55` | **`66.05 / 46.98`** (`cos 0.999988`) | **精度达标、Triton 测速未达（opt-in）** |
| `S3_3b_vc_mxfp8_allmx` | `S2_2b`（MXFP8 GEMM）+ Triton-Ascend `tl.dot_scaled` MXFP8 Attention（全链路 MXFP8）（L3） | `单变量`（vs `S2_2b`） | `32.561` (`1.28×`) | `27.708` / `1383.40`（较 `S2_2b` **`+20.16%` / `+230.72 ms`**） | `1.222` | `51.00 / 59.60` | **`64.16 / 45.64`** (`cos 0.999981`) | **全链路 MXFP8 精度闭环（opt-in）** |
| `S3_3c_vc_int8pv7_attn` | `S2_1`（INT8 GEMM）+ Triton-Ascend 7-bit 无符号 INT8-PV (`P∈[0,125]`) + K/V-Smooth（L3） | `单变量`（vs `S2_1`） | `45.486` (`0.92×`) | `41.254` / `2060.38`（较 `S2_1` **`+78.60%` / `+905.21 ms`**） | `1.185` | `50.45 / 55.86` | **`73.50 / 60.24`**（较 `S2_1` 1,000 层仅 **`-0.017 dB`**！） | **近无损精度冠军、待转 Ascend C 提速** |

> **测量陷阱注释（`S1_5` 起 `video_rgb` PSNR 显示 `28.14 dB`）**：`S1_5` 相对 `S1_4` 的 Video/Audio Latent 完全逐位一致（`78.8939 dB` / `70.7453 dB`），但 `video_rgb` PSNR 由 `65.05 dB` 骤降至 `28.14 dB`，原因是 Tiles VAE 后端内部将视频经 H.264 `CRF=10` 有损编码后再解码回 RGB，对“随机权重产生的纯高频噪声画面”造成巨大有损压缩误差。跨 VAE 后端数值对拍必须以编码前 `float64` Latent 为准。

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测指标变化（含对比分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| `S1_3` 显式切换 `npu_fusion_attention` 替代 BF16 SDPA | `reverted` | 相对 `S1_2` DiT 中位 `1354.83 → 1404.57 ms/step`（**反慢 `+3.67%` / `+49.74 ms`**） | 950 DT 上 PyTorch 原生 SDPA 已走更优 CANN FlashAttention 路径，显式调旧版 `npu_fusion_attention` 引入额外布局/旧核开销 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 沿用 910B/910C 权重转 `FRACTAL_NZ`（format 29） | `failed` | ViT VAE 批 Tile 路径 `F.linear` 直接崩：`matmul got not support format in current device: (30, 29)` | 950 DT 硬件强制 `allow_internal_format=False`，ND 即为最优原生布局；跳过 NZ 后原生 ND 跑出 `10.34×` VAE 提速 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-w8a8-gemm-layout-and-dispatch.md](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| `S1_4b` 粗粒度 SP 头分段 `phaa_num=2` 对比 `phaa_num=7` | `no-gain` | 相对 `S1_4` DiT 中位 `+5.93 ms`（`+0.44%`），峰值 Reserved 显存 **`+5.37 GiB`**（`77.31 → 82.69 GiB`） | 分段过粗削弱 All-to-All 与计算重叠，并扩大单段通信缓冲占用 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| `S2_4` MXFP4 Dual-Scale 对比 `S2_3` MXFP4 UOS | `reverted` | 单层比 UOS 慢 `+22.9%`（`1.215` vs `0.989 ms`）；整网 DiT 中位比 `S2_3` 慢 **`+6.66%`**（`+68.55 ms`）且 Video PSNR 反低 `-0.49 dB` | 双级缩放增加额外量化/反量化开销且在 950 硬件 UOS (`scale_alg=2`) 面前精度无优势 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-w8a8-gemm-layout-and-dispatch.md](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| MXFP4 W4A8 线性层微基准 | `no-gain` | 单层 `5120×5376→28672` 仅 `1.42×` vs BF16（低于 INT8 `1.91×` 与 MXFP4 UOS `3.70×`） | 混合 4/8-bit 解包开销大，速度和精度均被 INT8 与 MXFP4 W4A4 UOS 夹击 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-w8a8-gemm-layout-and-dispatch.md](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| CANN `9.3.0.P253` `npu_swiglu_mx_quant` 配 MXFP4 UOS | `failed` | 运行时报 ACL 错误 `561002` | 当前 CANN 版本该融合算子仅支持 `float8_e4m3fn` MXFP8，不支持 `float4_e2m1fn_x2` UOS | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-operator-numerics-and-async-contracts.md](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) |
| CANN `9.3.0.P253` 调 `aclnnQuantFlashAttentionScore` / `npu_fused_infer_attention_score_v2` 全量化 | `failed` | 符号缺失 / 形态受限（仅 MLA `D=512, Q_S<=16`） | CANN `9.3.0.P253` `libopapi.so` 尚未提供通用长序列 DiT 全量化 FlashAttention | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| `npu_block_sparse_attention` 传 `BNSD` 布局或 `bool` 掩码 | `failed` | `bool` 报 `EZ0019`；`BNSD` 静默输出错误数值（`PSNR 11.9 dB`） | 算子硬合同要求 `TND` 布局 + `torch.int8` 块掩码（修正后 `sp=0` 达 `109.7 dB`） | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-operator-numerics-and-async-contracts.md](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) |
| `triton-ascend 3.6.0` `tl.dot_scaled` 用 `BM=128, multibuffer=True` 或混用 `dot_scaled+fp8_pv` | `failed` | 零报错零 NaN 但 head 0 静默掉精至 `33.0 dB`（`max_diff=2.105`） | A5 regbase 编译器在 `BM=128` 多缓冲下存在 scale 缓冲区竞态；收敛至 `BM=64` 并拆核后恢复 `72.9–82.7 dB` | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-operator-numerics-and-async-contracts.md](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) |
| `S3_3a / S3_3b / S3_3c` Triton-Ascend 量化 Attention 用于默认加速链 | `reverted`（留作 opt-in 精度原型） | 相对同 GEMM + CANN BF16 SDPA，DiT 中位分别反慢 **`+19.4%`**（`S3_3a` vs `S1_5`）、**`+20.0%`**（`S3_3b` vs `S2_2b`）、**`+78.4%`**（`S3_3c` vs `S2_1`） | Triton-Ascend Cube↔Vector 经 GM workspace 中转（~4 ms/层）+ 核内 FP32→INT8/FP8 向量转换（+10–13 ms/层）；精度已近无损（`S3_3c` 1,000 层仅 `-0.017 dB`），但提速需转 Ascend C (`bisheng`) Fixpipe→UB 直通 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：就地升格既有 [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md)（`seed → verified`，无 `model_arch`、不建重复卡），补齐 `Ascend950DT_9582` 32 AIC/64 AIV、96 GiB HBM、ND 强制禁 NZ、INT8/MXFP8/MXFP4 UOS 算力阶梯、CANN `9.3.0.P253` 算子现实、Triton-Ascend `3.6.0` `tl.dot_scaled` `BM=128` 编译器竞态与 PyTorch 2.13 `get_device_capability` 空值兜底。
- **正向可复用规律与多硬件矩阵**：增量合并至 [Ascend W8A8/低比特 GEMM 布局与分派](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md)、[Ascend 低比特/块稀疏 Attention 与核融合](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)、[Ascend 融合算子数值合同与生命周期](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md)、[Ascend NPU SP 通信流水与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) 及 [扩散容量边界与测量归因](../wiki/inference/diffusion-capacity-and-measurement.md)（严守同芯片不重复行、保留既有边界与 `sources`）。
- **L0 排查树更新**：将 950 DT `FRACTAL_NZ` 报错、`get_device_capability` 空值崩溃、`npu_fa` 负优化、`npu_bsa` `BNSD`/`bool` 错、`tl.dot_scaled` `BM=128` 静默掉精，以及 H.264 `CRF=10` 随机噪声伪 RGB-PSNR 塌陷反哺至 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)。
