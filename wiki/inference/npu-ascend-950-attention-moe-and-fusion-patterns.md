---
title: "Ascend 950 高性能 Attention、MoE GroupedMatmul、高频 Vector 融合与训练反向模式"
domain: inference
granularity: L3
accelerator: npu
chip: [950]
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap]
model_arch: [dense, moe, diffusion, vlm]
hardware: "Ascend 950 系列（950PR / 950DT / Atlas 350，4–36 AIC，AIC:AIV=1:2，灵衢 2.0 / HCCS / RoCE）"
stack: "CANN 9.2–9.3 / Ascend C / CANNBot-DSL 0.8.5 / CCE / CATLASS v2.3 / ops-tilelang / Triton-Ascend 3.6 / DeepGEMM-Ascend / FlashMLA / DeepEP-Ascend / TorchTitan-NPU"
os_env: "Linux"
status: seed
updated: 2026-12-30
tags: [950, cannbot-dsl, attention, paged-attention, split-kv, gqa, moe, grouped-matmul, mc2, vector-fusion, mxfp8, hif8, mxfp4, backward, ascendc, block-sparse, training]
sources:
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
  - raw/2026-12-30-system-ascend950-mfu.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2026-12-30-ascend950-moe-training-mfu.md
---

# Ascend 950 高性能 Attention、MoE GroupedMatmul、高频 Vector 融合与训练反向模式

> **证据与适用说明**：本页提炼自 `CANNBot-DSL`（0.8.5，58 个 950 生产算子源码）、`FlashMLA`、`DeepGEMM-Ascend`、`DeepEP-Ascend`、`sgl-kernel-npu`、`ops-tensor`（BLAZE）、`ops-transformer`、`ops-tilelang`、`cann-samples`、`cann-recipes-train`、`RedRSI-Serve` 与 `AutoKernel` 的 950 一手源码与公开技术报告（`status: seed`）；文中引用的外部公开性能指标均注明外部对比基线与来源，迁入具体业务模型前须做本机同口径单变量验证。针对 950 系列开发下列融合算子时，可将 **`CANNBot-DSL`**（Python→Ascend C + 自动片上同步）作为免手写裸 C++ 同步的实用加速选项。

## 一句话结论
> 在 Ascend 950 上设计 Attention / MoE / Vector 融合与训练反向算子，核心围绕五条物理杠杆：**① Decode 将 GQA `G×(1+k)` 打包入 Cube `M0=16` 并令 KV+Scale 同 token 紧邻（128 B 粒度）；② Split-KV 与 Online Softmax 严格用 IEEE `-INFINITY` 防 `NaN`；③ MoE 反向 `KGrouped dW` 必清零空专家并采用 Block `32×32` MXFP8 或 `all_hif8` 保前反向一致；④ Vector 融合走全 AIV 持久网格 + 216 KB UB 零溢出 + 寄存器常驻规约；⑤ Norm 权重梯度 `dgamma/dbeta` 必用 Two-Stage 确定性规约、严禁多核 `GM AtomicAdd`**。

## 适用前提（When to use）
- **主导瓶颈**：LLM / VLM / DiT 在 950 上的长上下文 Prefill/Decode Attention、MoE GroupedMatmul 与 EP 通信（MC²）、高频非矩阵 Vector 融合（RMSNorm / SwiGLU / RoPE / Router / AdaLN）及大模型低精度预训练反向。
- **生效前置条件**：CANN `≥ 9.2/9.3`；量化维满足硬件对齐（MXFP8/MXFP4 `K % 64 == 0`）；已按 [Ascend 950 微架构与排障规范](npu-ascend-950-kernel-architecture-and-dsl.md) 锁定 1C2V 同步与 UB/L1 预算。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | Attention / Decode 模式 | MoE / 通信 / 训练反向模式 | 实证状态 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 950 (`950`, 950DT / 950PR) | Prefill/Decode `L0C→UB` + `UB→L1` 直通（FlashMLA 外部公开报 950DT Prefill `425 TF`（98.5%）/ Decode `372 TF`（86.1%，均相对其测试机型对应精度理论峰值 `~432 TF`））；Paged KV+Scale 同 token 紧邻（FP8 `528 B` / FP4 `288 B`）+ `gather2` + AIV UB `vsstb` `+1` pad ND2NZ；GQA `AlignUp(G×S_q, 16)`；Split-KV IEEE `-inf` 归约；**本机实测 Ascend C `1:2 MIX` DiT Dense/BSA（`[1,7,38000,128]` 相对 CANN BF16 `12.647 ms`）：HiFP8 `qmax=16` + 128w FP16 Softmax + `CO2Layout::NZ BN=512` 达 `7.052 ms / 733.9 TF/s`（`1.793×`），双 `MXFP4_E2M1 + 1-Blk Prefix-FP8` 达 `5.945–6.187 ms / 871 TF/s`（`2.04–2.13×`，`76K 874 TF/s / 2.38×`，`Fixpipe 97.4%`）；实权块稀疏须保末 4 步稠密（`l4`）+ `mr=2` + `prefix_extra=1024`** | MGrouped（前向/`dX`）+ KGrouped（`dW` + `aiv_zero_empty_groups`）；Block `32×32` MXFP8 权重（950 SuperPoD 公开报 `1.2×` vs BF16）vs `all_hif8` 标量转置不变（`1.3×`）；MC² Local 前/后置调度；EP8 `373–375 GB/s`；`dgamma` Two-Stage 规约；**64-AIV UB 常驻 `Mod V2 + CrossBlk` 实权压 NPU Free 气泡 `18.6×`（`50.32 → 2.71 ms`）** | `seed`（外部源码与公开报告；本机已验 DiT MXFP4/BSA/64-AIV 持久化 Triton 与实权 Ascend C M1–M6 Attention 见 [2026-12-23 随机权重案例](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) 与 [2026-12-28 实权全栈案例](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)） | **严禁把大权重 GEMV 整体甩给 AIV 读 GM**（950 实测 Cube DMA `0.655` vs AIV `0.154 TB/s` = **`4.25×`**）；`KGrouped dW` `!kWithAccumulation` 漏清 0-token 专家会污染优化器；多核直接对 `dgamma` 做 `GM AtomicAdd` 撞 **`~16,900 cy`** RTT 墙；**本机 950 DT 实证**：`HiFP8` 禁线性 `qmax=32768`（暴跌 `-12 dB`）；`MXFP4_E1M2` 劣于 `E2M1`（`-0.70 ~ -1.26 dB`）；Fixpipe `2×QF322F32` 反慢 `+2.93 ms`；`ccec 9.3` 大 `__simd_vf__` W-reg 溢出生成非法指令 `02000586`（`errcode 330`）；实权 20 步 DiT 块稀疏末步 `<4`（`l3`）或 `mr>=3` 发糊 |
| Ascend 910B / 910C (`910b`, `910c`) | 无原生 FP8/FP4 与 `UB→L1`，长稠密走双模式 INT8-PV + K-4096 | 无原生 MXFP8/HiF8/MXFP4 与灵衢 URMA | `verified`（见既有 910B/910C 页） | 950 的 MX/HiF8/URMA/KGrouped 路径不可下迁 910B/910C |
| NVIDIA GPU (`5090 / h100` 等) | FlashAttention-3/4 / FlashInfer / CUTLASS | FP8/NVFP4 Grouped GEMM + NVLink/NVSHMEM | `hypothesis`（跨平台对照） | 无需处理 Cube `M0=16` / L1 双 Bank / 1C2V 跨核同步，但 Split-KV `-inf` 防 `NaN` 与 Block FP8 一致原理相通 |

## 关键算子模式与落地要点

### 1. Decode / PagedAttention / GQA 打包与 Split-KV Flash-Decoding
- **Paged KV 访存与元数据复用**：对齐 128 B 访存粒度；低比特 KV+Scale 同 token 紧邻打包避免 MTE2 随机请求翻倍；`gather2` 合并双页/双 token 突破 16-entry DMA 队列；AIV 在 UB 用 `vsstb`（`+1` 行 pad 消 Bank 冲突）做 ND→NZ 后经 `UB→L1` 直供 Cube；同步跨层复用 Paged/GBSA 调度元数据（`RedRSI-Serve` 公开实测相对逐层重构降构建开销 **`2.5–3.8×`**）。
- **GQA 打包入 Cube M 维**：950 Cube 最小分形 `M0 = 16`，单 head `S_q = 1` 浪费 `93.75%` 算力；将同 KV head 的 `G = H_q/H_kv` 个 Query heads 与 MTP 步长 `S_q = 1+k` 合并进 M 维 $M_{\text{cube}} = \text{AlignUp}(G \cdot S_q, 16)$（MLA 吸收后 $H_q=64$ 天然打满 4 块分形）。
- **全量化 Attention 与块稀疏实现要点（`CANNBot-DSL` 950 官方样板实证）**：
  - **MXFP8 全量化 FA（`flash_attn_mxfp8_fullquant`）**：Q/K scale 沿头维分组、**V scale 沿 KV token 轴分组**（每 32 元素共享 1 个 E8M0，相邻 2 个打包为末维 `2`），配 AICPU 异步调度 metadata 跨调用缓存（`metadata_state` + `lengths_epoch`）覆盖 Prefill/Decode 与 `PA_BNBD`/`PA_BBND`/`PA_NZ`；
  - **HiF8 全量化 FA（`flash_attn_hif8_fullquant`）**：将 `p_scale` 通过偏移最大值 $m = m_0 - \ln(p_{\text{scale}})$ 折入在线 Softmax，分母 $l$ 使用量化前指数和使 `p_scale` 在 $O = \text{acc}/l$ 中精确抵消；概率块经四槽寄存器打包成 HiF8 NZ 经共享 L1 喂入 PV；
  - **FP8 块稀疏 FA（`quant_block_sparse_attn`）**：两块 128-token 稀疏 KV 拼为 256-wide 宏块 + AICPU 同流生成任务表（零 Host 读回）。
- **本机 950 DT 实证：Ascend C `1:2 MIX` 长序列 DiT Attention 破墙四步法（单算子 `[1,7,38000,128]` 实测）**：
  1. **打穿 FP32 Softmax Vector 墙**：BMM1 Fixpipe 改用 **`QF322F16_PRE`**（单次 UB 传量 `128 → 64 KB` 且免费融合 `dQ*dK*scale`，释放 64 KB 升级 BMM2 双缓冲）+ 128 宽 FP16 DN Softmax 裸 `Exp<half, PRECISION_1ULP_FTZ_TRUE>` + 1 步 `Cast<hifloat8_t, half>`，实测 AIV 由 `8.68 → 6.41 ms`（低于 MAC `6.53 ms`）；HiFP8 必选 **`qmax=16, pScale=16`** 落入 3-bit 尾数黄金区（`D2 = 34.62 dB`，避免 `qmax=32768` 暴跌 `-12 dB`）；
  2. **打穿 Fixpipe NZ→ND 转置墙**：将 `CO2Layout::ROW_MAJOR` 改为 **`CO2Layout::NZ` + `BN=512`**，BMM2 在 L0C 内分两段 `256` 累加后单次写回 UB（Fixpipe 与 Vec2 同步减半，L1 `480 KB ≤ 512 KB`、UB `232 KB ≤ 256 KB`），单算子由 `8.750 → 7.052 ms`（`733.9 TF/s`, **`1.793×`** vs CANN BF16）；
  3. **单算子 4-bit 冲至 `97.4%` Fixpipe 屋顶线**：`MXFP4_E2M1` 配合 **1-Block Prefix-FP8**（仅第 0 个 KV 块走 HiFP8 保护多模态 Attention Sink，算力成本 `<1%` 换 `+3.95 dB`），双 4-bit `M6 v9f` 达 `5.945–6.187 ms / 837–871 TF/s`（相对同温 CANN BF16 SDPA 热稳态 `2.15–2.30×`，`S=76K 874 TF/s / 2.38×`）；
  4. **实权多模态 20 步块稀疏防糊安全边界**：Round-Robin HiF8 块稀疏 NZ-512 在 `sp=0.70` 下必须保持**首 2 步 + 末 4 步（`l4`）稠密**、`mask_reuse=2` 与 **`prefix_extra=1024`**（实测 `l3` 触发明显偏糊、`mr=3/4` 无净提速反发软）。
- **Split-KV 两阶段防 `NaN` 归约**：长序列小 Batch（$B \cdot H_{kv} \ll \text{num\_aic}$）沿 $S_{kv}$ 切 $P$ 片（配贪心负载均衡降尾部不均），Stage 1 输出 FP32 $(O_p, \text{lse}_p)$ 至 512 B 对齐 workspace（空分片严格置 IEEE **`-INFINITY`**，**严禁有限底 `-1e6`**）；Stage 2 先判 `isfinite(m_global)`（全空直接写 0，彻底杜绝 `exp(-inf - (-inf)) = NaN`），再算 $w_p = \exp(\text{lse}_p - m_{\text{global}})$ 与归一化输出。

### 2. LLM / DiT 六大高频 Vector 融合模式（持久化 AIV 网格 + UB ≤ 216 KB）
1. **`Add + RMSNorm + Dynamic(MX)Quant`**：单遍写残差并常驻 FP32 副本，预加载 `gamma` 至 UB（`PRC-MEM-001`），4 路独立 FP32 VReg 累加 `ssq`（`PRC-VF-007` 相对单路累加 `+51.9%`），同 `__VEC_SCOPE__` 接 `shared-exponent-pack` 写 `qdata+scale`；注意 `ReduceRepeat` `dstRepStride` 为元素数、MX `K%64==0` 且搬入前尾部 256 B 补零。
2. **`SwiGLU / SiTU + MX Quant`**：CCE 核首尾保存恢复 `GetCtrlSpr<60,60>()` 溢出控制位，`tanh(x)=2*sigmoid(2x)-1`，EP 空分片首行 `shape[0]==0` 早退；CANN `9.3.0.P253` `npu_swiglu_mx_quant` 仅支持 MXFP8（传 MXFP4 报 `561002`）。
3. **`QK-RMSNorm + Partial / Rotate-Half RoPE`**：全 AIV 持久网格按连续切片拆开旋转与透传段（如 `D=128, rotary=96` 拆 `[0:48],[48:96],[96:128]` 零 gather，且同 token 下全部 heads 共享 `cos/sin`；本机 950DT 相对非融合 PyTorch 基线单变量实测 **`2.29×`**）；通用偶维度在 RegBase 可用 `DIST_UNPACK_B16` 零 UB 临时张量完成旋转。
4. **`MoE TopK Router + EPLB 映射`（`ops-tilelang` 范式）**：用 7 个 FP32 VReg（`7×64=448` 专家）单次寄存器常驻平衡归约树（`'ge'` 保并列小下标）；`int64` 专家索引经双倍长 `int32` UB 缓冲清零高 32 位后只写偶数槽，再用 `T.view(..., int64)` 零拷贝整块回写 GM。
5. **`Residual + Gated AdaLN Modulation`**：全 AIV 持久网格 + 2 的幂列切块（`TILE=2048` 严格压在 216 KB UB 零溢出），V2 升级版在行循环外预加载 `RMSNorm` 权重并令整行 FP32 副本（如 `H=5376` 仅 `21.5 KB`）常驻 UB，彻底消除 Pass-2 GM 重读，并支持**跨块融合（上块 `gate_ff` + 下块 `norm1 + AdaLN + Dynamic INT8 Quant`）**砍掉每步 49 次残差 HBM 往返（本机 950 DT 实权 `torch_npu.profiler` 验证单步 NPU Free 气泡由 `50.32 → 2.71 ms`、降幅 **`18.6×`**）。
6. **`ChunkLoss` / `FusedLinearCrossEntropy`（大词表训练）**：沿 Token 维切 chunk（`1024–2048`）或用 950 `L0C→UB` 128 KiB 双缓冲交接环直接片上算 `LogSumExp + NLL` 避免物化 `[B*S, Vocab]` FP32 logits（`CANNBot-DSL` `fused_linear_cross_entropy` 在 950PR `(512,1024,155648)` 相对仓内分离基线省 **`-957.4 µs` / `-33.8%`**），反向本地 FP32 累加 `dW_vocab` 将 $K$ 次 ReduceScatter 合并为 **1 次**。

### 3. MoE 反向、低精度前反向一致与 Vector 反向准则
- **MoE 融合与 GroupedMatmul 三核分工**：推理侧 `grouped_matmul_finalize_routing`（MXFP8 + `L0C→UB` split-M + 共享专家融合，`CANNBot-DSL` 公开报告相对内置 `aclnnGroupedMatmulFinalizeRoutingV3` 几何均值快 **`1.23×`**、最高 **`1.58×`**，极端不均场景 `0.83×`）与 `mega_moe`/`moonep`（动态冗余专家确定性 `dispatch`/`prefetch_weight`/`combine`/`reduce_grad`）均可作为 950 参考样板；训练侧前向 `Y = XW` 与激活梯度 `dX = dY W^T` 走 `MGroupedContiguousWithPsumLayout`；权重梯度 `dW = X^T dY` 走 `KGroupedContiguousWithPsumLayout`（变长 `eff_shape_k`），覆盖写模式（`!kWithAccumulation`）入口**必调 `epilogue.aiv_zero_empty_groups` 清零 0-token 专家**。需要 bit-exact 确定性 `dW` 时用 StreamK + 固定树 AIV 规约（`schedule mode 1`），规避浮点 `SetAtomicAdd` 顺序漂移。**本机 8×950 DT BF16 训练回放单变量实证**：将专家排序派发切换为 `npu_moe_init_routing_v2 + npu_moe_token_unpermute`（反向保留输入与门控概率梯度）使双流 800/896 宽稳态单卡吞吐分别提升 **`+8.76% / +8.96%`**（MFU `47.901%→52.097%` / `48.336%→52.667%`，50 步数值全过）；固定四路并发下将专家分块由 `65,536 → 24,576` 行在独立前反向复测同工作量提速 **`+2.52%`**（`113.165→110.378 ms`，详见 [950 DT 训练回放案例](../../cases/2026-12-30-ascend950-moe-training-mfu.md)）。
- **低精训练前反向一致（950 SuperPoD 公开实证）**：
  - **Block `32×32` MXFP8 权重 + 双轴激活量化（`all_block_fp8`/`mix`，公开报 `1.2×` vs BF16）**：权重单次按 `32×32` 块量化并广播 `s1`/`s2` 两套尺度，保证前向 $W$ 与反向 $W^T$ 数值 100% 一致；激活前向一次双轴量化出沿 $K$ 与沿 $M$ 视图，反向仅需量化 `dY` 一次；路由专家 MXFP4 QAT 走 `MXFP4 → Block MXFP8` 一步融合转换。
  - **`all_hif8` Per-Tensor Current Scaling（公开报 `1.3×` vs BF16）**：HiF8 锥形精度覆盖 38 档指数（`[-22, 15]`），标量 scale 转置不变，省双轴量化（暂不支持 FSDP 预量化与 MXFP4 QAT）。
- **MC² 与 Vector 反向**：MC² 通信后计算（AG/A2A+MM）采用 **Local Matmul 前置**隐藏首块通信，计算后通信（MM+AR/A2A）采用 **Local 后置**；RMSNorm/LayerNorm `dgamma`/`dbeta` 必用 **Two-Stage Workspace Reduction**（Stage 1 每核 UB 累加全部行，末尾单次写 `[core_id, AlignUp(H,128)]` 至 512 B 对齐 workspace → Stage 2 确定性跨核归约）；950DT 高带宽 HBM（公开参考 `~3.46–4.0 TB/s`）下 SwiGLU 反向（重算 `sigmoid`）与 RoPE 反向（`sin → -sin` 共轭复用前向核）一律重算不存中间激活。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **窄 M 场景把大权重/长 KV GEMV 整体甩给 AIV 读 GM**：仅片上已有数据的极窄局部点积可用空闲 AIV 分担；直接让 AIV 读 GM 带宽仅 `0.154 TB/s` vs Cube DMA `0.655 TB/s`（慢 **`4.25×`**，`sgl-kernel-npu` `Compressor` 950 实测）。
- **盲信 `mte2_ratio ≈ 1.0` 对多轴交错 Reduce（`ARAR...`）强行改大块预搬**：仅在碎读病态（`R1*dtypeSize ≤ 16 B`）获益；中等 64 B burst 相对原 Reduce 路径实测反而变慢 **`28% ~ 10×`**。
- **极端路由不均 MoE 场景盲目替换内置 `aclnnGroupedMatmulFinalizeRoutingV3`**：`CANNBot-DSL` `grouped_matmul_finalize_routing` 公开报告几何均值快 `1.23×`（最高 `1.58×`），但在极端路由不均分布下相对内置算子仅 **`0.83×`**（反慢），须按实际 token 分布同口径单变量复测再决策。
- **950 DT 20 步 DiT 块稀疏掩码过度复用（`mask_reuse=3/4`）**：相对 `mask_reuse=2`（`17.82 s`）无净提速（`17.94 / 17.92 s`）且微纹理发软，掩码计算本身占比极低不应过度拉长复用周期。
- **950 DT 独立十头 32.8B MoE 训练中用按头 2 路并行替代全八路分片，或逐槽发送全部 12 份专家输入（3 步短测实证）**：按头并行虽相对全八路分片少发 **`-41.09%`** 逻辑字节并省 **`4.80 GiB`** 显存，但因通信事件已与计算重叠，第 2–3 步均值反由 `79.847 → 80.328 s`（MFU `35.798%→35.583%`）；逐槽发送全部 12 份专家输入每步触发 `18,480` 次交换暴慢至 `111.157 s/步`（按头去重降至 `1,056` 次回落到 `79.972 s/步`，仍未超过全八路分片，详见 [950 DT 训练回放案例](../../cases/2026-12-30-ascend950-moe-training-mfu.md)）。

### 负优化与副作用（Regression / Pitfalls）
- **多核直接对 `dgamma`/`dbeta` 调用 `GM AtomicAdd`**：950 实测 `ATOMIC_GM` 单次往返延迟约 **`16,900 cycles`**，64 AIV 并发抢写同一 `[H]` 向量会引发原子拥塞雪崩并破坏确定性。
- **`KGrouped dW` 漏清空专家 & Split-KV 用 `-1e6` 替代 `-INFINITY`**：前者令未命中专家残留历史脏梯度污染 Adam/Muon 状态；后者在全掩码行或极端 logit 下导致 Softmax 权重偏移或 `NaN`。
- **950 DT Ascend C Attention 五项研制期硬坑（本机实证）**：① BF16 `BN=256` 爆 L0B DB 单槽 `32 KB`（报 `507015`）；② `2×subBlock QF322F32_PRE` 串行发 FP32 反慢 **`+2.93 ms`**，`dualDstCtl != 0` 禁开 `quantPre != NoQuant`（`169`）；③ HiFP8 误用 `qmax=32768` 暴跌 **`-12 dB`**；④ `ccec 9.3` 大 `__simd_vf__` W-reg 溢出静默生成非法指令 `02000586 <unknown>`（`errcode 330`，须拆双 VF 并 `llvm-objdump` 检 0）；⑤ Attention `P` 用 `MXFP4_E1M2` 劣于 `E2M1`（`-0.70 ~ -1.26 dB`）。
- **块稀疏末尾稠密步数缩减至 `l3`（`<4` 步）**：实权多模态 DiT 单变量验证 `l3` 触发主观明显偏糊（`CLEARLY_SOFTER`），末尾至少保留 4 步稠密。

## 验证方式与观测指标（How to verify）
- 算子级单变量对比 `msprof PipeUtilization`（`aic_mac_ratio`、`aic_fixpipe_ratio`、`aiv_vec_ratio`、`aiv_mte2_ratio`），按 GQA 打包后有效 Cube 分形利用率与 HBM 有效带宽对照本机 Roofline；反向与低精度路径必须覆盖 0-token 专家、全掩码行与确定性复跑 bit-exact 验收。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联技术页：[Ascend 950 微架构、五层 API 与排障规范](npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 稠密低比特 Attention 与片上融合](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 三平台 GEMM 布局与分派](npu-ascend-w8a8-gemm-layout-and-dispatch.md)
- 关联案例与溯源：[8×950DT 视频 MoE 训练回放的整步 MFU、分块与并行对照](../../cases/2026-12-30-ascend950-moe-training-mfu.md) · [8×950 DT 实权全栈优化与 Ascend C M1–M6 Attention 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) · [Ascend 950 全生态调研与四桶盘点](../../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md) · [8×950 DT SP=8 多模态消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [950DT 训练复算表](../../raw/2026-12-30-system-ascend950-mfu.md) · [调研证据登记](../../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md) · [CANNBot-DSL 0.8.5 调研笔记](../../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)
