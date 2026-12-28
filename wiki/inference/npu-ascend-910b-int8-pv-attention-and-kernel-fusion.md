---
title: "Ascend 910B 稠密 INT8-PV Attention、全形状泛化与 Ascend C 算子开发"
domain: inference
granularity: L3
accelerator: [npu]
chip: [910b, 950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, 128 KB L0C, 192 KB UB) / 8x Ascend 950 DT (Ascend950DT_9582, 96 GiB HBM/card, 32 AIC / 64 AIV)"
stack: "910B3: PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + Ascend C；950 DT: PyTorch 2.13.0 + torch_npu 2.13.0.post1 + CANN 9.3.0.P253 + triton-ascend 3.6.0"
os_env: "Linux aarch64 (910B3) / Linux (950 DT)"
status: verified
updated: 2026-12-28
tags: [910b, 910b3, 950, 950dt, ascendc, triton-ascend, attention, int8-pv, mxfp8, bsa, kv-smooth, k-group, window-mask, fractal-nz, ub-bank, l0c, diffusion]
sources:
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
---

# Ascend 910B 稠密 INT8-PV Attention、全形状泛化与 Ascend C 算子开发

## 一句话结论
> 在无原生 FP8 单元的 Ascend 910B3（20 Cube / 40 AIV）长序列稠密扩散模型（`S=38K–234K`）上，将块级量化 Attention 的 Cube2 `P×V` 从 FP16 升级为 **双模式 INT8×INT8（8-bit 移位 + 7-bit 无符号 `P`）**，并配套 **融合 K-Group（K-4096）尺度共享重缩放**、**按步分层精度保护** 与 **任意尾块 `windowLen (0..4095)` 精确掩码泛化**，可在 5s 768p 基准单变量压减 **`-9.15 s`**（相对 Round 1 FP16-PV `52.367 s` 降 **`-17.5%`**，DiT 降 **`-19.4%`**；相对纯 BF16 基准 PSNR `26.81 dB` 与初始量化基线 `27.01 dB` 仅差 `-0.20 dB`），在 23/24 组多条件泛化矩阵相对初始基线平均降 **`-30.7%`**（`-24.3% ~ -39.6%`）；但禁止在 128 KB `L0C` 上交错 Cube1+Cube2（反慢 `+39.4%`）或在 UB 矢量核漏 `pipe_barrier(PIPE_V)`（静默产出乱码）。

## 适用前提（When to use）
- **主导瓶颈**：长序列（`S >= 16K`）稠密 Attention 占端到端计算 `> 50%`（`compute` 主导），且外围线性层与 Vector 融合已接近硬件带宽上限。
- **模型与负载特征**：无原生 FP8 硬件的多步迭代扩散模型（DiT，允许按去噪步梯度配精）或长序列多模态 Transformer。
- **生效前置条件**：
  - `S_kv_pad = ceil(S_real / 4096) * 4096` 满足 **`S_kv_pad <= 262,144`**（对应 UB 内 `8192 B` block-128 尺度表上限）；超过 `262,144` tokens 须自动安全回退 FP16-PV；
  - `V` 的零均值 INT8 量化、128×128 转置与元数据打包必须在**单次融合 Ascend C 核**内完成（实测 `0.48 ms` 替代 `7.5 ms` 框架打包并省去 `84 MB` FP16 中间张量）；
  - 启动前必须校验自定义覆盖算子版本已实际加载，严禁在未升级的旧 FP16-PV 核上注入扩展魔数标签。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 910B3 (`910b`, 20 Cube / 40 AIV, 128 KB `L0C`) | 双模式 INT8-PV（8b `P∈[-125,125]` + 7b `P∈[0,125]`）+ K-4096 重缩放 + `0..4095` 尾块魔数掩码（`S1!=S2`, `<=262K`）+ `FRACTAL_NZ` 大输出线性层 + 裸 `TBuf` UB 错位 Vector 核 | `verified` | `S=49K` 基准：INT8-PV 8b 单变量 **`-6.42 s`** + 7b/K-4096 再 **`-2.73 s`**（`H=2` Attn `10.1→6.72 ms`）；放开全形状泛化后 9/12 原回退用例净降 **`-16.5% ~ -25.7%`**，23/24 矩阵相对基线均降 **`-30.7%`**；`FRACTAL_NZ` 线性层达 `495–536 TOPS` | **128 KB `L0C` 禁止交错 Cube1+Cube2**（`FIXPIPE 3.83→6.24 ms`，反慢 **`+39.4%`**）；融合大 QKV NZ 反慢 `-2.4%`；`copy_ubuf_to_ubuf→vmuls` 漏 `pipe_barrier(PIPE_V)` 致 `sb=8/16` 静默输出 `65536` 乱码；尾 padding `scOrig=1.0` 污染 K-4096；`>262,144` tokens 须回退 FP16-PV |
| Ascend 910C (`910c`) | 同类 INT8/低比特 Attention + Ascend C 融合核思路 | `hypothesis` | 核数、片上 `L0C`/UB 容量及新精度支持不同于 910B3，Cube1/Cube2 交错、UB 尺度表上限与 K-Group 拐点须实机重测 | 禁止直接照搬 910B3 的 `L0C` 调度结论或 `sb=32` 参数 |
| Ascend 950 DT (`950`, 32 AIC / 64 AIV, CANN `9.3.0.P253` + `triton-ascend 3.6.0`) | 原生 **`npu_block_sparse_attention`**（`TND` + `int8` 128×128 掩码，保留稠密多模态前缀）；Triton-Ascend `K/V-Smooth + tl.dot_scaled(MXFP8) / 7-bit INT8-PV` 精度原型 | `verified`（`npu_bsa` 单变量提速与 Triton 精度闭环；Triton 测速未达标） | **`npu_bsa`** 单算子相对 BF16 SDPA（`12.63 ms`）：`sp=0.5` **`1.91×`**、`sp=0.7` **`2.92×`**、`sp=0.8` **`4.00×`**，SP=8 整网较稠密 `S2_3` DiT 降 `-38.75% / -54.27%`；**K/V-Smooth + 7-bit INT8-PV** 重离群值单算子达 `82.68 dB`（`mxfp8` `75.99 dB`），SP=8 1,000 层累积较同 INT8 GEMM + BF16 SDPA 仅差 **`-0.017 dB`** | CANN `9.3.0.P253` 缺通用 `aclnnQuantFlashAttentionScore`（`v2` 全量化限 MLA）；`npu_fa` 较原生 BF16 SDPA 反慢 **`+3.67%`**；`npu_bsa` 禁 `BNSD`（错算 `11.9 dB`）与 `bool`（`EZ0019`）；Triton 量化核受 Cube↔Vector GM 往返（`~4 ms`）与向量转型（`+10–13 ms`）限制，单步反慢 `+19.4%..+78.4%`；`tl.dot_scaled` `BM=128` 多缓冲静默掉精至 `33.0 dB` |
| NVIDIA GPU (`5090 / h100`) | 原生 FP8/FP4 Tensor Core（FlashAttention-3/4、SageAttention FP8 PV、MXFP8 `scaled_mm`） | `hypothesis` | 具备原生 FP8/FP4 路径，无需手写 INT8 移位/7-bit 无符号 `P` 核（24 矩阵跨机旁证中 910B3 INT8-PV 在多图高密度场景快于 5090 Sage FP8，长视频及 `>262K` 场景 5090 占优） | 切勿将昇腾 `FRACTAL_NZ` / INT8-PV 核策略照搬至原生 FP8 GPU |

## 核心优化机制（单变量、PMU 与单卡核实证）

### 1. 双模式稠密 INT8-PV + 单核融合解包/量化/转置（单变量 `-6.420 s`）
- 将 Cube2 `P×V` 升级为 INT8×INT8：8-bit 模式将归一化概率移位至 `[-125, 125]`（配 `v_bias` 补偿），7-bit 模式直接用无符号 `[0, 125]` 彻底省去 `vadds(-125)` 与 `v_bias` 读写，并将 32 KB `p_s8` MTE3 写回隐藏在规约后段。
- 对 `V` 先减按子段统计的 per-channel 均值再量化转置，并把 `v_scale/v_mean` 元数据紧贴打包在 `V` 张量后半段，零额外张量传递。

### 2. 融合 K-Group（K-4096）尺度共享与尾块隔离（单变量再 `-2.551 s → -2.730 s`）
- 块级量化 Attention 每 128 tokens 切换一次 K scale 会频繁触发 Cube1 `set_quant_pre` 导致大量 `PIPE_FIX` 停顿。在解包核内直接跨 32 块（`4096` tokens）求 `max(k_scale)` 并在 UB 内 `vconv_s82f16 → vmuls → vconv_f162s8r` 原地重缩放（单核仅 `0.059 ms`，bit-exact），消除 ~97% 的 `PIPE_FIX` 停顿。
- **尾块尺度隔离防投毒（全形状泛化必做）**：当 `S_real` 非 `4096` 整数倍时，前端核若对纯 padding block 写入占位 `scale=1.0`，会污染尾组 4096-token 的 `max(k_scale)` 导致真实尾 token 精度塌陷；必须在解包核传入 `s_real` 对纯 padding block 的 `scOrig` 显式清零。

### 3. 零开销任意尾块 `windowLen (0..4095)` 掩码与 `S1 != S2` 解耦
- 早期按 `S_padded % 4096 == 0` 且 `pad < 256` 设门槛，导致 12 组标准 768p 负载中有 9 组回退到旧 FP16-PV 慢路径。
- **泛化设计**：保持 `S1 = S_padded` 不变，仅将 `K/V` 的 `S2` 向上补齐至 `S_kv_pad = ceil(S_real / 4096) * 4096`，并通过未使用的 `k_scale` 保留槽位传入魔数 `0x574C0000 | (S_kv_pad - S_real)`，使底层 `tiling_data->windowLen` 仍为 `0`（100% 保留 dense `Cube/AddressMapping` 快路径），同时在 Softmax 尾段用无 UB 边界循环精确屏蔽任意 `0..4095` 个尾 padding token（注意修正 `valid_cols == 64` 移位 UB 与掩码传参顺序）。
- 同步将 UB scale 缓冲由 `4096 B` 扩至 `8192 B`（支持上限翻倍至 `262,144` tokens），9/12 原回退用例单变量净降 **`-16.5% ~ -25.7%`**。

### 4. 扩散按步/按层梯度配精与纯 BF16 基准归因
- 扩散去噪步敏感度递减：**Step 0 必须保 FP16**（锚定全局构图）→ **Steps 1–2 用 8-bit + K-128** → **Steps 3–19 全 50 层切 7-bit + K-4096**，稳态 `1.891 s/step`（相对 Round 1 FP16-PV 锁定基准 `PSNR 30.95 dB / SSIM 0.9435`；保底档 `Steps 4–19, L00..47` 可达 `31.31 dB`，仅慢 `+0.18 s`）。
- **相对纯 BF16 SDPA + BF16 GEMM 基准（`149.70 s`）的同口径归因**：初始 W8A8+INT8-QK 基线（`68.435 s`）本身即为 `27.01 dB`（非确定性 3 次自身波动 `26.22–28.60 dB`），Round 1 FP16-PV（`52.367 s`）为 `26.38 dB`（`crf=10` 为 `26.41 dB`），Round 2 稠密 INT8-PV + K-4096（`43.177 s`）为 **`26.81 dB`**（`crf=10` 为 `26.84 dB`）——证明相对 BF16 的主要误差来自原模型 W8A8/INT8-QK 基线，稠密 INT8-PV + K-4096 相对初始基线仅差 `-0.17 ~ -0.20 dB`。

### 5. Ascend C 910B3 自定义算子编写与验证铁律（PMU & 工程实证）
1. **头文件驱动 + 现成脚手架扩展**：先直接核对目标 CANN 版本 `/usr/local/Ascend/ascend-toolkit` 头文件真实 API 签名，避免凭记忆混用不同 CANN 版本接口。
2. **UB Bank 错位与裸 `TBuf` 替代 `TQue`**：双缓冲按 `mod-1024/2048` 错位并减少多余 `pipe_barrier`（实测 Attention `ResourceConflict 22.9% → 0%`，`Residual+Norm+Affine+Quant` 与 `SwiGLU+Quant` Vector 利用率 `92.5–94.2%`，单核提速 `1.32–1.38×`）。
3. **DMA 32B 对齐防静默越界**：SP8 均匀切分当单卡序列长度非 `1024` 对齐时，不得走假定 32B 整块对齐的固定 stride 解包核，应统一路由至非均匀安全核。
4. **先小形状“投毒单测”再进整网**：上整网前必须用真实 shape 构造单卡微测，覆盖 `wl ∈ [0, 4095]`、`S1 != S2`、`sb ∈ {8, 16, 32} × {7b, 8b}`、`K-4096` 并**向尾部 padding 注入 `±40.0` 极值投毒**（50/50 PASS，`cos 0.9990–0.9998`，零 NaN/Inf/泄露），专门捕获 `PIPE_V` 缺栅栏、尾块尺度污染与掩码越界。

### 6. 场景分界：Ascend 950 DT 原生块稀疏 vs Triton-Ascend 3.6.0 K/V-Smooth 低比特 Attention（单变量实证）
- **条件 A（910B3 手写 Ascend C Fixpipe→UB 直通）vs 条件 B（950 DT `triton-ascend 3.6.0` 片上融合原型）**：
  - 在 950 DT（CANN `9.3.0.P253`，当前 `libopapi.so` 尚无通用 `aclnnQuantFlashAttentionScore`）上，将数学等价 **K-Smooth（$K-\bar{K}$）+ V-Smooth（$V-\bar{V}$）**（重 3.0σ K / 2.5σ V 离群值下单算子净增 **`+24.8 dB`**，`56.72 → 81.51 dB`）结合 `tl.dot_scaled(e4m3)` MXFP8 或 7-bit 无符号 INT8-PV（$P \in [0, 125]$ 零 V-bias）实现于 Triton-Ascend 3.6.0：单算子 `[1,7,38000,128]` 精度达 **`75.99 dB`（`mxfp8`）/ `80.77 dB`（`fp8`）/ `82.68 dB`（`vc_int8pv7`）**（`max_diff = 1 BF16 ULP`），SP=8 20-step（1,000 次 Attention 累积）中 `vc_int8pv7` 较同 INT8 GEMM + BF16 SDPA 仅差 **`-0.017 dB`**（`73.512 → 73.495 dB`）。
  - 但由于 `triton-ascend 3.6.0` 在 Cube↔Vector 交界处必须经 GM workspace 中转（单层约 `+4 ms`）且核内 FP32→INT8/FP8 向量转换慢于 `vconv_f322bf16`（`+10–13 ms`），三种模式单步较 CANN 闭源 BF16 SDPA（`12.64 ms`）分别反慢 **`+19.4% / +20.0% / +78.4%`**；若要在 950 DT 稠密低比特 Attention 上超越原生 BF16 SDPA，须沿用该无损算法配方改写为 **Ascend C（`bisheng`）Fixpipe→UB 直通核**——后续已在本机 950 DT 实证落地（`M4.2` HiFP8 `qmax=16` + `CO2Layout::NZ BN=512` 达 `7.052 ms / 733.9 TF/s` = `1.793×`，双 `MXFP4_E2M1` `M6 v9f` 达 `5.945–6.187 ms / 874 TF/s @ 76K` = `2.04–2.38×`，`Fixpipe 97.4%`，详见 [Ascend 950 Attention/MoE 融合模式](npu-ascend-950-attention-moe-and-fusion-patterns.md) 与 [2026-12-28 实权全栈复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)）。
- **950 DT 当前生产速度路径（原生 `npu_block_sparse_attention`）**：在保留多模态前缀（文本/参考图/音频）全稠密与局部对角块的前提下，采用 **`TND` 布局 + `torch.int8` 128×128 块掩码**调用 CANN 9.3 原生 `npu_block_sparse_attention`，`sp=0` 与 BF16 SDPA 误差达 `109.7 dB`（无损），`sp=0.5 / 0.7` 使 SP=8 20-step DiT 相对稠密 MXFP4 基线 `S2_3`（`20.613 s`）降 **`-38.75% / -54.27%`**（真实权重感知稀疏上限须在真实权重就位后复核）。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **对处于非关键路径的微核做极致优化**：两阶段消尾波解包核单卡提速 **`1.26×`**（`0.423→0.337 ms`，`915 GB/s`），但 8 卡端到端 DiT 反增 `+0.012 s`，因其完全落在异步 `K0` All-to-All 等待阴影内；同理 `kgroup` 预取重构净变化仅 `-0.001 ms`。关联实证：[910B3 屋顶线与无收益复盘](../../cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md)。
- **超 `262,144` tokens 强行启用当前 INT8-PV 核**：超过 `8192 B` UB 尺度表容量（如多参考 15s 超长序列 `S>262K`），必须干净回退 FP16-PV（实测 `+1.3%` vs 基线，0 OOM），不可静默越界或强行拆小块降效。

### 负优化与副作用（Regression / Pitfalls）
- **在 910B3 上交错调度 Cube1 + Cube2**：破坏 128 KB `L0C` 双 bank ping-pong（`unitFlagMode=3`），`aic_fixpipe_time` 从 `3.83 → 6.24 ms`，`H=2` Attention 反慢 **`+39.4%`**（`6.72 → 9.37 ms`）。
- **在 20 Cube 核上融合超大输出 QKV `FRACTAL_NZ` W8A8 MatMul**：合并 `14,336–21,504` 通道后分块与 L2 局部性退化，单卡反慢 `+0.058 / +0.084 ms`（`415.6` vs `425.9 TOPS`，`-2.4%`）。
- **Ascend C Vector 核中 `copy_ubuf_to_ubuf → vmuls` 漏 `pipe_barrier(PIPE_V)`**：7-bit 通用分支（`sb=8/16`）在缺 barrier 时**零报错、零 NaN** 却静默产出 `maxDiff=65536, cos=0.01–0.23` 乱码；任何 `copy_ubuf_to_ubuf` 后紧接同址矢量操作均须显式插入 `pipe_barrier(PIPE_V)`。
- **扩散早期步激进量化、VLM W8A8 与 80% 无训练块稀疏**：Step 0 切 8b（`PSNR 29.43 dB`）、Steps 1–2 启 K-4096（`28.66 dB`）、50L VLM TP8 W8A8（省 `3.48 GiB/卡` 但 `27.45 dB`）及 80% 块稀疏（提速 `-13.27 s` 至 `39.10 s` 但 `25.36 dB`）均跌破 `>30 dB` 高保真门控，仅适合明确放宽画质或低显存备选档。
- **Ascend 950 DT Attention 选型与编译器硬坑**：① 显式用旧版 `npu_fusion_attention` 替代 PyTorch 原生 BF16 SDPA 反慢 **`+3.67%`**（`+49.74 ms/step`）；② `triton-ascend 3.6.0` `tl.dot_scaled` 开 `BM=128, multibuffer=True` 或同核混用 `dot_scaled + fp8_pv` 会触发 scale 多缓冲竞态致 head 0 静默掉精至 `33.0 dB`（必须改用 `BM=64` 并拆核）；③ Triton 量化 Attention 虽精度近无损但受 GM 往返拖累反慢 `+19.4%..+78.4%`，不可直接替代默认速度路径。

## 验证方式与观测指标（How to verify）
- **单卡算子与投毒单测**：覆盖 `wl=0..4095`、`S1!=S2`、`sb=8/16/32 × 7b/8b`、`K-4096`、`±40.0` padding 投毒及 `143K–262K` 生产边界，核对 `max_diff`、`cos > 0.995` 与零 NaN/Inf。
- **端到端与 Profiler 证据**：`REPEATS=3` 确定性中位耗时、DiT 稳态单步、Peak HBM、相对纯 BF16 与相对锁定基线双口径 PSNR/SSIM；`msprof` / Level 1 核对 `aic_mac_ratio`（`>74%`）、`aic_fixpipe_time`、`ResourceConflict`（`0.0`）、`L2 read hit`（`>99%`）及关键路径归属。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联调度与显存页：[Ascend NPU SP 量化 All-to-All 流水、异步队列限流与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [Ascend 融合算子数值合同与生命周期](npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 三平台 W8A8 GEMM 布局与分派](npu-ascend-w8a8-gemm-layout-and-dispatch.md)（与本页原生 `QuantBatchMatmulV3` 合并 QKV 负例构成场景分界） · [Ascend 950 微架构、五层 API/DSL 与排障规范](npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 950 Attention / MoE / Vector 融合与训练反向模式](npu-ascend-950-attention-moe-and-fusion-patterns.md) · [昇腾官方生态与 Agent 工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md)
- 正向实证：[8×Ascend 910B3 多模态音视频扩散推理全链路消融与全形状泛化复盘](../../cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md) · [8×Ascend 950 DT 多模态扩散 SP=8 消融与 MXFP8/INT8-PV Attention 复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [8×Ascend 950 DT 实权全栈优化与 Ascend C M1–M6 Attention 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)
- 无收益/反例实证：[8×Ascend 910B3 长序列稠密扩散屋顶线与无收益/回滚尝试复盘](../../cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md)
