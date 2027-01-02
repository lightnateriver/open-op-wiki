---
title: "8×Ascend 910B3 上 482B 多模态音视频 MoE DiT 全栈优化：稠密 INT8-PV 融合 FP32 Sink、48.6% 通信掩盖、5 个 Ascend C 算子与双场景精度门禁复盘"
domain: inference
granularity: L4
accelerator: [npu, cpu]
chip: [910b, arm64, kunpeng]
interconnect: [hccs, numa]
bottleneck: [compute, memory-bw, comm, memory-cap, launch-bound, cpu-bound]
model_arch: [diffusion, moe, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, HCCS) + 192-vCPU / 8-NUMA / 1.5 TiB Kunpeng 920 ARM64 Host"
stack: "PyTorch 2.10 + torch_npu 2.10 + CANN 9.1 + HCCL + Ascend C (dav-2201)"
os_env: "Linux aarch64 (containerized, TASK_QUEUE_ENABLE=2, COMBINED_ENABLE=1, expandable_segments:True)"
workload: "482B 多模态音视频 MoE DiT（40 层：4 稠密 + 36 层 256E Top-8 EP8 MoE + 4 路 mHC 残差 + 8-KV GQA SP8 + FP32 Attention Sink；27B 64 层多模态文本编码器 + 双视频 VAE + 44.1 kHz FP32 音频 VAE）；540p (896×512) · 25 fps · 10.0s (250 帧) · 16 steps · seed=42；Phase 1 T2VA (114,983 tokens) & Phase 2 5 图参考 R2VA (135,039 tokens)"
outcome: success
status: verified
updated: 2027-01-02
tags: [910b, 910b3, kunpeng, arm64, moe, diffusion, audio, vlm, sp8, ep8, int8-pv, attention-sink, w8a8, ascendc, mhc, async-overlap, block-prefetch, hbm-compaction]
sources: []
---

# 8×Ascend 910B3 上 482B 多模态音视频 MoE DiT 全栈优化：稠密 INT8-PV 融合 FP32 Sink、48.6% 通信掩盖、5 个 Ascend C 算子与双场景精度门禁复盘

## 背景与优化目标
- **模型与硬件画像**：482B 多模态音视频 MoE DiT（40 层：层 0/1/38/39 为稠密层，层 2–37 为 256 专家 Top-8 / 16-head EP8 MoE + 共享/模态 MLP，每层含 4 路 mHC 残差流与 20 步 Sinkhorn 投影，Attention 采用 8-KV GQA SP8 + 逐头 FP32 Attention Sink；外围含 27B 64 层多模态文本编码器、参考视频编码 VAE、时间切片快速视频解码器及 44.1 kHz FP32 音频 VAE），部署于单机 **8× Ascend 910B3（64 GiB HBM/卡，全互联 HCCS）+ 192-vCPU / 8-NUMA / 1.5 TiB 鲲鹏 920 ARM64 宿主机**。
- **三条不可违背约束**：① 禁止 DiT Cache / 跳步；② 禁止稀疏注意力（100% 稠密计算）；③ 音频 VAE 及 DiT 内音频相关切片（`AUDIO` 线性层切片、音频前后适配器、门控投影、Attention Sink、mHC 与 Router）全程保持 FP32/BF16。
- **精度双门禁**：每项优化均过 11 项定量 Gate-1 门禁（编码前 `float64` `vLat/aLat PSNR`、像素 `SSIM`、`Sharp/HF`、时序闪烁与切镜熔融 `Melt`、色彩影调 `CIELAB C* / HSV Sat / L_std / Δp02`、44.1 kHz 音频中频谱相关 `mid_corr` 与高频比）+ Gate-2 盲测 1:1 裁切图与 0–12 kHz 音频频谱图复核。
- **初始基线**：纯无损 BF16 SP8 + 双缓冲块预取（仅 4 稠密层常驻、36 MoE 层逐层流式）下，10s `540p 25fps` **T2VA（`114,983` tokens）为 `877.25 s`**（稳态 `52.5 s/step`，峰值 `25.07 / 26.70 GiB`；同机对照另一开源框架无损 BF16 实测为 `2,344 s`）；10s **5 图参考 R2VA（`135,039` tokens）为 `977.87 s`**（稳态 `56.1 s/step`，27B 5 图流式编码 `57.62 s`，峰值 `28.92 / 30.93 GiB`）。

## 瓶颈诊断证据（两轮硬件 Profiler 演进）
1. **阶段 1 瓶颈转移（`S0 → S5b`）**：
   - `S0` 阶段受 Python/小核碎发射（MoE int64 `ArgSort` 回退 AICPU、未融合 mHC/SwiGLU）与 CPU 双拷贝 H2D 拖累（`52.5 s/step`）；经 `S1–S3` 融合与直通 H2D 压至 `24.1 s/step` 后，**BF16 Attention 计算墙**占据主导（此时单独量化 MoE `S4a` 虽将单请求总 H2D 由 `1.97 TB → 0.94 TB`，但稳态 `24.16 s/step` 几乎不变）。
   - 切入稠密双模式 INT8-PV Attention + 融合 FP32 Sink 后（`S5a`），Attention 算力墙崩塌，瓶颈瞬间转移至 **BF16 MoE PCIe H2D 墙**（稳态封顶 `18.6 s/step`）；叠加在线 `W8A8 MoE`（`S5b`）扩大常驻层至 18/40 层后彻底解封 H2D 墙，稳态跌至 `14.58 s/step`（单请求总 H2D `830.7 GB`）。
2. **第一轮 `torch_npu.profiler` Level-1（`S5c`，T2VA `114,983` tokens）**：
   - 单步 `Total 14,096 ms` = `Compute 12,743 ms` + `Communication (Not Overlapped) 1,333.4 ms`（**`Overlapped = 0.0 ms`, 0%**）+ `Free 19.4 ms`；`h2d_wait_stall` 仅 **`2.0 ms`**（18 流式层 PCIe H2D 已被 100% 掩盖）。
   - 逐段热点：`attn.core_total 6,396.3 ms`、`moe.routed_total 4,842.6 ms`、`mhc.pre_mix 1,175.6 ms` + `mhc.sinkhorn20 270.3 ms`（80 层触发 ~10,000 次碎小核）、`mhc.norm_proj 565.2 ms`（含 `1.41 GiB` FP32 缓冲）、`attn.quant_q 256.8 ms`、`attn.gate_unperm 93.8 ms`。
3. **第二轮 `torch_npu.profiler` Level-1（`R1` 叠加异步掩盖 + 4 融合算子后，R2VA `135,039` tokens）**：
   - `Computing = 15,490.6 ms`，`Communication = 1,298.2 ms` 中 **`Overlapped = 630.9 ms`（掩盖率由 `0% → 48.6%`）**、未掩盖仅 `667.4 ms`，`Free = 62.1 ms`，`h2d_wait_stall = 2.08 ms`（`0.01%`）。
   - `mhc_sinkhorn_pre_mix_kernel`（80 次仅 `127.2 ms`）消除 ~9,800 次/步碎小 Sinkhorn 核；`quant_q_b128_kernel`（40 次仅 `31.3 ms`，设备测段 `37.6 ms`）较 `S5c`（`256.8 ms`）在更大序列上仍降 **`-85.3%`**；`attn_gate_unperm_kernel` 40 次仅 `28.4 ms`。
   - 同步暴露两项 R2VA 残余瓶颈：① `135,039 = 4×32,768 + 3,967` 产生极小第 5 MoE 尾块，令 `GroupedMatmul` 暴增至 `720` 次（`360` 次/分支）；② 80 次 FP32 `mhc.norm_proj` 仍占 `~550 ms` 并多吃 `~1.66 GiB` 显存。

## 分步消融与收益记录

### Phase 1：10s T2VA（`540p 25fps · 114,983 tokens · SP8 · seed=42`）

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏） | E2E 耗时（相对分母） | 稳态单步（相对 `S0`） | 显存 Alloc/Res & 精度 Gate-1/2 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `S0` | Baseline（BF16 SP8） | 基线 | 4 稠密常驻 + 36 MoE 双缓冲流式，27B 单卡流式，快速视频解码 R0 | `877.25 s`（同机对照另一开源框架为 `2,344 s`） | `52.5 s`（`1.00×`） | `25.07 / 26.70 GiB` · Golden Ref | 基线 |
| `S1` | CANN 9.1 融合核 + FP32 路由排序（L3） | `联合改动` | `npu_moe_token_permute`+`histc`+`npu_clipped_swiglu`+`npu_moe_token_unpermute(fp32)`（`chunk=32768`）、FP32 路由 `ArgSort` 消 AICPU、`npu_mhc_post`/`mhc.pre`/`npu_rms_norm`/缓存 `npu_rotary_mul` | `744.11 s`（相对 `S0` `-15.18%` / `1.18×`） | `44.1 s`（`-16.0%`） | `23.49 / 24.24 GiB` · `vL 36.63 / aL 45.29 dB`, `SSIM 0.9530`, `11/11 G`, Gate-2 PASS | 保留 |
| `S2` | 直通 H2D + 自动常驻 + NUMA + 异步队列（L2） | `联合改动` | `DirectBlockPrefetch` 消 CPU 双拷贝、常驻扩至 9/40 层、8-NUMA 绑核、`TASK_QUEUE_ENABLE=2`、`COMBINED_ENABLE=1`、`HCCL_BUFFSIZE=512` | `425.10 s`（相对 `S1` `-42.87%` / 相对 `S0` `-51.54%` `2.06×`） | `24.3 s`（`-53.7%`） | `41.94 / 42.89 GiB` · 与 `S1` 逐位一致，`11/11 G` | 保留 |
| `S3` | 文本 TP8 + VAE8 + FFmpeg `faster`（L1/L2） | `联合改动`（子阶段可拆） | 27B 文本 `TP8`（单阶段 `22.3→6.51 s`, `3.42×`）、时间切片 `VAE8`（初版 pickle 聚合 `8.46 s`，`S4a` 改 HCCS 张量聚合 `2.16 s`）、FFmpeg `faster -crf 17` | `408.46 s`（相对 `S2` `-3.91%` / 相对 `S0` `2.15×`） | `24.1 s`（`-54.1%`） | `41.75 / 42.71 GiB` · `vL 38.40 / aL 60.04 dB`, `SSIM 0.9629`, `11/11 G` | 保留 |
| `S4a` | 流式分片在线 W8A8 MoE + VAE8 HCCS（L3） | `单变量`（DiT 稳态；E2E 含 VAE8 改 HCCS） | 41 分片锁步在线 W8A8 MoE（常驻 15/40 层，H2D `1.97→0.94 TB` `-52.3%`）+ VAE8 改 `all_gather_into_tensor`（`8.46→2.16 s`） | `425.77 s`（冷缺页首步 `44 s`，相对 `S3` `+4.24%`） | `24.16 s`（与 `S3` 持平） | `44.46 / 45.59 GiB` · `vL 34.65 / aL 39.74 dB`, `SSIM 0.9404`, `11/11 G` | 作为使能项保留 |
| `S5a` | 稠密 INT8-PV Attention + 融合 FP32 Sink（L3） | `单变量`（叠加 `S3`） | 双模式 8b/7b INT8-PV + K-4096 融合 `"SINK"` 精确 FP32 Sink（单核 `412.1→172.3 ms` `2.39×`, `cos=0.99972`；100% 稠密、`MIN_STEP=1, PV7>=3, KG=32`）于 BF16 MoE | `326.72 s`（相对 `S3` `-20.01%` / 相对 `S0` `2.69×`） | `18.6 s`（被 BF16 H2D 封顶） | `42.09 / 43.65 GiB` · `vL 32.61 / aL 58.77 dB`, `SSIM 0.9182`, `mid_corr 0.997+`, 0 alerts | 保留 |
| `S5b` | 稠密 INT8-PV Sink + W8A8 MoE + `HBM_RES=14`（L2/L3） | `单变量`（`S5a` + `S4a`） | 解锁 `S5a` 的 BF16 H2D 墙（常驻 18/40 层，总 H2D `830.7 GB`） | `262.82 s`（相对 `S5a` `-19.56%` / 相对 `S0` `-70.04%` `3.34×`） | `14.58 s`（`-72.2%`） | `51.40 / 53.17 GiB` · `vL 33.13 / aL 39.54 dB`, `SSIM 0.9229`, **`11/11 G`**, Gate-2 PASS | 保留 |
| `S5c` | + 304 非音频线性层 W8A8 + `FRACTAL_NZ`（L3） | `单变量`（叠加 `S5b`） | 锁步分片内在线量化 304 个非音频线性层（音频切片保 BF16；常驻 22/40 层，H2D `585.5 GB`）；开 NZ 触发 Step 1 `+25.6 s` 冷 `tbe` JIT | `282.48 s` 冷（热估 `~238 s`；冷态相对 `S5b` `+7.48%`） | `13.88 s`（相对 `S5b` `-4.80%`） | `51.01 / 52.93 GiB` · `vL 32.05 / aL 44.71 dB`, `SSIM 0.9075`, `mid_corr 0.9959`, 0 alerts | 保留线性量化、下步关 NZ |
| `S6` | 无损异步通信-计算掩盖 + ND 消 NZ JIT（L2） | `联合改动` + `Profiler实证` | MoE `a2a_in/out` \|\| `shared/modality` MLP、Attn `a2a_v/k` \|\| `q_norm+rope`、KV 准备 \|\| `a2a_q`、`4+4` 分块 `head_to_seq_async` + 关 NZ 走 ND 消 `+25.6 s` 冷 JIT | **`250.72 s`**（相对 `S0` `-71.42%` **`3.50×`** / 相对另一框架 `9.35×`） | `13.55 s`（相对 `S5c` `-2.38%`） | `51.18 / 52.75 GiB` · `vL 30.57 / aL 44.40 dB`, `SSIM 0.8813`, `mid_corr 0.9959`, 0 alerts | 保留 |
| `S7` | 4 个自研 Ascend C 融合算子 + `QUEUE_LAG=2`（L3） | `单核单变量` + `整网组合` | `mhc_sinkhorn_pre_mix` (`3.32×`), `quant_q_b128` (`10.18×`), `attn_gate_unperm` (`3.68×` 位精确), 稠密 `clipped_swiglu_quant` (`1.10×`, 门控 `F>=8192`) + `QUEUE_LAG=2`（Step 1 因 `58.2 GiB` 整理达 `54.6 s`） | `269.00 s` 冷（热估 `~225 s`） | `13.28 s`（相对 `S6` `-1.99%`） | `53.05 / 54.24 GiB` · **`vL 32.88 / aL 44.27 dB`**, `SSIM 0.9217`, **`11/11 G`**, Gate-2 PASS | 保留 |
| `S8a` | `row_rstd_bf16` + `LAG=1` + `MIN_STEP=0`（L3） | `联合改动` | 第 5 个 Ascend C 核 `row_rstd_bf16`（`mhc.norm_proj` 单核 `6.65→1.32 ms` `5.03×`, 省 `1.41 GiB`）+ `LAG=1` + 试探 `MIN_STEP=0` | `265.35 s` 冷（热估 `~214 s`） | `12.75 s`（最低 `12.62 s`） | `51.62 / 53.10 GiB` · `vL 29.69 (-3.19 dB) / aL 39.28 (-4.99 dB)`, `SSIM 0.8572` | **回滚 `MIN_STEP=0`**, 保留 `row_rstd`+`LAG=1` |
| `S8b` | 1-term `row_rstd_bf16` + `MIN_STEP=1` + `HBM_RES=12`（L2/L3） | `联合改动` | 恢复 `MIN_STEP=1`、常驻 23/40 层、`prefault_small_mb=64` | **`254.25 s`** 冷（热估 `~228 s`；相对 `S0` `-71.02%` `3.45×`） | `12.88 s`（`12.66–12.95 s`，相对 `S0` `4.08×`） | `53.51 / 55.13 GiB` · `vL 30.97 / aL 39.68 dB`, `SSIM 0.8862`, 色彩 `B` (`L_std 0.969×`) | 保留并升级双项补偿 |
| `S9` | **统一终版**：双项补偿 `W_hi+W_lo` `row_rstd` + 自动均衡 MoE + `HBM_RES=14`（L2/L3） | `单变量精度修复` + `全栈收口` | 将 `mhc.norm_proj` 升为双项补偿 BF16 拆分 $W = W_{\text{hi}} + W_{\text{lo}}$（单次 `[48,24576]` Cube 矩阵乘达 ~15-bit FP32 尾数）+ `HBM_RES=14`（常驻 22/40 层） | **`288.05 s`** 冷实测（相对 `S0` `3.05×`，含宿主机波动 s1/s2/s9；同系列最佳实测冷态为 `S6 250.72 s / 3.50×`；由稳态步推算的热态估算 `~228 s`，非实测热态 E2E，跨冷基线对照 `S0` `3.85×` / 另一框架 `10.3×` 仅供参考） | **`12.98 s`**（最低 **`12.71 s`**, 相对 `S0` **`4.04–4.13×`**） | `51.62 / 53.00 GiB` · **`vL 31.45 (+0.48 dB) / aL 37.48 dB`**, **`SSIM 0.8956`**, `C* 0.978× / L_std 0.970× CLEAN`, `Melt=0f`, **`11/11 G`**, Gate-2 PASS | **最终统一保留** |

### Phase 2：10s 5 图参考 R2VA（`540p 25fps · 135,039 tokens · SP8 · seed=42`）

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏） | E2E 耗时（相对 `R0`） | 稳态单步（相对 `R0`） | 显存 Alloc/Res & 精度 Gate-1/2 | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `R0` | Baseline（BF16 SP8） | 基线 | 4 稠密常驻 + 36 MoE 流式；27B 5 图流式 `57.62 s`；参考 VAE R0 串行 | `977.87 s`（`1.00×`） | `56.1 s`（`1.00×`） | `28.92 / 30.93 GiB` · Golden Ref | 基线 |
| `R1` | 复用 Phase 1 栈 + **并行 5 图参考 VAE + CPU 卸载**（L1/L2/L3） | `联合改动`（子阶段可拆） | 27B TP8+5 图 DP ViT（`57.62→15.86 s`, `3.63×`）+ 5 静态参考图分散多卡并行编码后即刻卸载至普通 CPU 内存（`4.62 s`）+ `VAE8 2.27 s` + `HBM_RES=16`（常驻 21/40 层） | **`305.22 s`**（相对 `R0` **`-68.79%` / `3.20×`**，省 `672.7 s`） | `16.35 s`（`-70.9%`） | `50.32 / 51.95 GiB` · **`vL 32.38 / aL 40.59 dB`**, `SSIM 0.8163`, `C* 0.982× / L_std 1.002×`, `mid_corr 0.9893`, **`11/11 G`**, Gate-2 PASS | 保留 |
| `R2a` | + 双项补偿 `W_hi+W_lo` `row_rstd` + 自动均衡 4 块 MoE（`HBM_RES=14`）（L2/L3） | `联合改动`（Profiler 驱动） | 消除 `3,967` 行第 5 MoE 碎尾块（`33,760` 行×4，`720→576` 次 GMM `-20%`）+ 补偿 `row_rstd`（省 `1.66 GiB`）；`HBM_RES=14` 令 `reserved` 触 `53.73 GiB` 引发 s1/s6 整理尖刺 | `325.79 s` 冷（热估 `~289 s`） | **`15.72 s`**（`15.61–15.83 s`, 相对 `R1` `-3.85%` / 相对 `R0` `3.57×`） | `52.30 / 53.73 GiB` · `vL 32.16 / aL 40.55 dB`, `L_std 1.000×`, `mid_corr 0.9920`, **`11/11 G`** | 保留算法、提 `HBM_RES=16` |
| `R2b` | **统一终版**（`R2a` + `HBM_RES=16 GiB`）（L2） | `单变量`（调显存余量） | 常驻 21/40 层，安全锁定 `reserved <= 52 GiB` | **`329.46 s`** 冷实测（相对 `R0` `2.97×`，含宿主机波动 s1/s4；同系列最佳实测冷态为 `R1 305.22 s / 3.20×`；由稳态步推算的热态估算 `~288 s`，非实测热态 E2E，跨冷基线对照 `R0` `3.40×` 仅供参考） | **`15.77 s`**（`15.61–15.90 s`, 相对 `R0` **`-71.89%` / `3.56×`**） | `50.41 / 51.95 GiB` · **`vL 32.21 / aL 43.49 dB`**, `SSIM 0.8069`, `C* 0.981× / L_std 0.998×`, `mid_corr 0.992+`, `Melt=0f`, **`11/11 G`**, Gate-2 PASS | **最终统一保留** |

### 自研 Ascend C（`dav-2201`）融合算子单卡微基准（真实 482B MoE DiT 尺寸，1×910B3）

| 融合算子 | 真实输入尺寸 | 参考实现（ms） | 融合核（ms） | 加速比 | 数值对拍 | 上线门控 |
| :--- | :--- | ---: | ---: | ---: | :--- | :--- |
| `quant_q_b128` | `S=114,983, H=8, D=128` | `6.20` | **`0.61`** | **`10.18×`** | `max_q_diff=1`, `max_s_rel=0.00e+00` | 全开 |
| `row_rstd_bf16` (+ `W_hi+W_lo` Cube) | `T=14,373, D=24,576` | `6.65` | **`1.32`** | **`5.03×`** | `cos=0.999998`（双项拆分等效 ~15-bit FP32） | 全开 |
| `attn_gate_unperm` | `T=14,373, H=64, D=128` | `2.25` | **`0.61`** | **`3.68×`** | `max_diff=0.0000`, `cos=1.000000`（逐位精确） | 全开 |
| `mhc_sinkhorn_pre_mix` | `T=14,373, 4×6144, 20 iter` | `4.68` | **`1.41`** | **`3.32×`** | `post=1.19e-7`, `resT=2.98e-7`, `cos=0.999995` | 全开 |
| `clipped_swiglu_quant`（稠密） | `M=14,373, F=16,384` | `2.21` | **`2.00`** | **`1.10×`** | `cos=0.999960`, `max_q_diff=1` | 仅 `F >= 8192` |
| `clipped_swiglu_quant`（窄 MoE 反例） | `M=131,072, F=2,048` | `2.26` | `2.75` | **`0.82×`**（反慢 `+21.7%`） | `cos=0.999965` | **关闭（走内置两核）** |

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| BF16 Attention 下单开 MoE W8A8（`S4a` vs `S3`） | `no-gain`（前置使能） | 稳态 `24.1 → 24.16 s/step`（`+0.25%` 持平）；冷态总墙钟 `408.46 → 425.77 s`（`+4.24%`） | H2D 虽减 `-52.3%`（`1.97→0.94 TB`），但当前主导瓶颈为 BF16 Attention 计算墙；直到 `S5a` 切入稠密 INT8-PV 压穿 H2D 墙（`18.6 s/step`）后，MoE W8A8 才在 `S5b` 兑现 `-4.02 s/step`（`-21.6%`） | [W8A8 GEMM 边界](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| 自研 `clipped_swiglu_quant` 用于窄特征 MoE（`F=2048`） | `no-gain` / 负优化 | 单核 `2.26 → 2.75 ms`（`0.82×`，相对内置两核反慢 `+21.7%`） | 窄 `F=2048` 下 CANN 内置 `npu_clipped_swiglu + npu_dynamic_quant` 矢量流水高度贴近带宽，通用 TQue 分块调度开销反超 GM 访存节约；改为按 `F >= 8192` 门控仅用于稠密层（`1.10×`） | [910B INT8-PV 与算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 单次冷启推理开启 304 非音频线性层 `FRACTAL_NZ`（`S5c` vs `S6`） | `reverted`（单次冷启） | Step 1 增加 `+25.6 s` 冷 `tbe` JIT，冷 E2E `262.82 → 282.48 s`（`+7.48%`）；关 NZ 切 ND 后 `S6` 压至 `250.72 s` | 304 个不同形状线性层首次 NZ 触发在线 `tbe` 编译税，仅常驻多请求热服务可摊销；单次冷启应默认关闭 NZ 走 ND W8A8 | [W8A8 GEMM 边界](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) |
| 扩散 Step 0 启用稠密 INT8-PV（`MIN_STEP=0`, `S8a` vs `S7`） | `reverted` | 稳态仅快 `-0.53 s/step`（`13.28→12.75 s`），但 `vLat` 骤降 `-3.19 dB`（`32.88→29.69`）、`aLat` 骤降 `-4.99 dB`（`44.27→39.28`）、`SSIM` 降 `-0.0645` | 扩散第 0 步决定全局构图与音频基调，低比特误差被后续 15 步持续放大；硬锁 `MIN_STEP=1`（Step 0 全精确 BF16 FA） | [910B INT8-PV 与算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md) |
| 1-term BF16 `row_rstd_bf16` 替换 FP32 `mhc.norm_proj`（`S8b` vs `S7`/`S9`） | `partial` → 升级替换 | 单核 `5.03×` 省 `1.41 GiB`，但 `vLat` 相对 `S7` 降 `-1.91 dB`（`32.88→30.97`）、色彩 `L_std` 降至 `B`（`0.969×`） | 4 路 mHC 混合投影权重对 7-bit BF16 截断敏感；升级为双项补偿 $W = W_{\text{hi}} + W_{\text{lo}}$ 单次 Cube 矩阵乘（~15-bit FP32 尾数）后，T2VA (`S9`) 与 R2VA (`R2b`) 均恢复 `11/11 G` | [融合算子数值合同](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) |
| `TASK_QUEUE_ENABLE=2` 叠高速融合核未限流（`Opt-7` 初版）及 `reserved > 53.5 GiB`（`R2a`） | `failed` → 限流修复 | 初版直接触发 `NPUWorkspaceAllocator` OOM；`reserved` 达 `53.7–58.2 GiB` 时 `NPUCachingAllocator` 整理停顿拉长单步 `+10–25 s` | 高速融合核加速 Host 发射，异步队列提前占满 PyTorch 缓存池饿死 CANN 工作区；加 `QUEUE_LAG=1` 逐层事件限流并留足 `HBM_RESERVE`（115K `14 GiB` / 135K `16 GiB`，锁 `reserved <= 53.0 GiB`）彻底消除 | [NPU SP 队列与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [910B 硬件档案](../wiki/hardware/ascend-910b.md) |
| 8 Rank 加载后乱序回读 `mmap` Safetensors 量化 304 线性层 | `failed` → 重构 | 量化阶段暴涨至 **`342 s`**；改为加载循环内锁步逐分片量化后降至 **`< 5 s`**（`-98.5%+`） | 8 进程跨 41 个大型权重文件并发随机读触发宿主 Page Cache/IO 剧烈抖动；须按分片顺序流式单遍量化并立即释放原 BF16 权重 | [鲲鹏 920 硬件档案](../wiki/hardware/cpu-arm64-kunpeng.md) · [Host OS L0](../playbooks/host-os-triage.md) |
| `VAE8` 采用 `dist.all_gather_object` Pickle 聚合 250 帧（`S3` 初版） | `reverted` | 聚合耗时 **`8.46 s`**；改 HCCS `dist.all_gather_into_tensor` 后降至 **`2.16–2.52 s`**（`-70.2% ~ -74.5%`） | 大尺寸视频帧经 CPU Pickle 序列化与 Socket 传输吞没 8 卡并行解码收益，须走设备侧张量集合通信 | [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md) |
| Ascend C 核 `reps=256` 溢出 `uint8_t repeatTimes` / 非 32B 对齐 `Muls` 报 `507035` / 手工多事件死锁 / `__aicore__` `uint32→float` | `failed` → 核单测修复 | `F=16384` 时 `max_q_diff=91`；非对齐触发硬件异常 `507035` | `dav-2201` 矢量指令 `repeatTimes` 为 `uint8_t`（上限 255，需按 `<=128` 分段）；矢量目的地址必 32B 对齐且优先用 `TQue` 防手工事件死锁；整数倒数由 Host 预计算 `float invCols` 传入 | [910B 硬件档案](../wiki/hardware/ascend-910b.md) · [910B INT8-PV 与算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新（复用无新建、无 `model_arch`）**：已增量合并至 [Ascend 910B 硬件档案](../wiki/hardware/ascend-910b.md) 与 [鲲鹏 920 多 NUMA 宿主机档案](../wiki/hardware/cpu-arm64-kunpeng.md)。
- **正向可复用规律**：已按单变量与 Profiler 实证增量合入 [910B INT8-PV 与 Ascend C 算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)、[NPU SP 流水/异步限流与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)、[Ascend W8A8 GEMM 边界](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md)、[Ascend 融合算子数值合同](../wiki/inference/npu-ascend-operator-numerics-and-async-contracts.md) 与 [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md)（联合端到端步骤仅保留在本 L4 案例）。
- **边界校准与 L0 反哺**：所有 `No-Gain` 与 `Reverted` 根因已同步反哺至对应技术页「何时别用与无收益场景」及 [推理排查 L0](../playbooks/inference-triage.md)、[Host OS 排查 L0](../playbooks/host-os-triage.md)。
