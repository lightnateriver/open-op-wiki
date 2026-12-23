---
title: "Ascend 950 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
status: verified
updated: 2026-12-23
tags: [hardware-profile, ascend, npu, 950, 950dt, mxfp8, mxfp4, uos, triton-ascend, bsa, nd-only]
sources:
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
---

# Ascend 950 硬件约束档案

> **状态说明**：**Ascend 950 DT（`Ascend950DT_9582`，单卡 96 GiB HBM、32 AIC + 64 AIV，CANN `9.3.0.P253` + `torch 2.13.0` + `torch_npu 2.13.0.post1` + `triton-ascend 3.6.0`）** 已通过 8 卡 SP=8 端到端多步消融、单算子微基准与低比特精度验证升格为 `verified`；其余未实测 950 系列子型号、片上 L0C/UB 精确上限、理论峰值算力与物理互联带宽仍标注待测，禁止混算或外推。

## 1. 计算与原生精度特性
- **实测核配比（`Ascend950DT_9582`）**：每卡 **32 AIC（Cube）+ 64 AIV（Vector）**（相比 910B3 的 20 AIC + 40 AIV，AIV 持久化 Triton 核与融合调度须按 `64 AIV` 对齐网格）。
- **原生低比特 GEMM 算力阶梯（单层大矩阵 `5120×5376→28672` 实测，对比同形状 BF16 `3.661 ms`）**：
  - **INT8 W8A8（ND 原生）**：**`1.91×`**（单层 `53.3 dB`，整网 20 步 DiT 最高精度 8-bit 路径）；
  - **MXFP8（`float8_e4m3fn` + Block-32 E8M0 scale）**：**`1.96×`**（单层 `42.8 dB`）；搭配 CANN 9.3 原生融合 **`npu_swiglu_mx_quant` + MXFP8 Down** 单层达 **`2.05×`**（`2.177 → 1.061 ms`）；
  - **MXFP4 UOS（`scale_alg=2`，W4A4）**：**`3.70×`**（`3.661 → 0.989 ms`），相比 MXFP4 OCP 同耗时且白赚 **`+0.34 dB`**，为 950 DT 线性层最优 4-bit 路径；
  - **MXFP4 Dual-Scale**：`3.01×`（`1.215 ms`），单层比 UOS 慢 `+22.9%` 且整网精度反低 `-0.49 dB`，无采用价值；
  - **MXFP4 W4A8**：仅 `1.42×`，速度远逊 W4A4 UOS、精度不如 INT8，无性价比。
- **硬件强制 ND 格式（禁用 `FRACTAL_NZ` format 29）**：
  - 950 DT 硬件层面强制 `allow_internal_format=False`，ND 格式即为 INT8/MXFP8/MXFP4 与 BF16 最优路径；
  - **迁移硬坑**：沿用 910B/910C 习惯调用 `npu_format_cast(..., 29)` 转 `FRACTAL_NZ` 会在 `F.linear` 直接报错 `matmul got not support format in current device: (30, 29)`，迁移旧代码时必须按设备型号跳过所有 NZ 转换。
- **CANN `9.3.0.P253` 关键算子约束与接口形态**：
  - `npu_dynamic_mx_quant` 直接返回 **3D `(N, ceil(K/64), 2)` uint8 scale**（而非 2D），下游喂给 `npu_quant_matmul` 须按 3D 维度规范化；
  - `npu_swiglu_mx_quant` 仅支持 **MXFP8（`float8_e4m3fn`）**，传 MXFP4 UOS（`float4_e2m1fn_x2`）报 ACL 错误 `561002`，4-bit 路线须用权重半区预置换 `npu_swiglu` + `npu_dynamic_mx_quant`；
  - `npu_swiglu` 的门控/上投影切分顺序与常规 gate-first 实现相反，离线交换权重前后半区即可零拷贝对齐；
  - **Attention 算子现实**：① PyTorch 原生 BF16 SDPA 在 950 DT 已走最优 CANN 融合路径，显式切换旧版 `npu_fusion_attention` 反慢 **`+3.67%`**（`+49.7 ms/step`）；② `aclnnQuantFlashAttentionScore` 尚未合入 `9.3.0.P253` `libopapi.so`，`npu_fused_infer_attention_score_v2` 全量化仅支持 MLA 形态（`D=512, Q_S<=16`）；③ 原生 **`npu_block_sparse_attention`** 要求 **`TND` 布局 + `torch.int8` 块掩码（`block_shape=[128, 128]`）**（`bool` 掩码报 `EZ0019`，`BNSD` 布局静默错算 `11.9 dB`），合规范调用时 `sp=0` 达 `109.7 dB` 无损，`sp=0.5/0.7/0.8` 分别提速 **`1.91× / 2.92× / 4.00×`**。
- **Triton-Ascend `3.6.0`（A5 regbase）编译器边界**：
  - 原生支持 `tl.dot(int8)`、`tl.dot(float8e4nv)` 与 **`tl.dot_scaled(a, a_s, "e4m3", b, b_s, "e4m3")`**（实测 `tl.dot_scaled` 与 CANN `npu_quant_matmul` MXFP8 逐位一致 `max_diff = 0.00000`）；
  - **静默编译器竞态硬坑**：`tl.dot_scaled` 在 `BM=128, multibuffer=True` 或同核混用 `tl.dot_scaled + tl.dot(fp8)` 时会触发 scale 缓冲区多缓冲竞态，无报错无 NaN 但 head 0 静默掉精至 `33.0 dB`（`max_diff=2.105`）；将 `mxfp8` 核收敛至 `BM=64` 并拆分独立内核后恢复 `72.9–82.7 dB`（1 BF16 ULP）；
  - **性能墙**：当前 `triton-ascend 3.6.0` 在 Cube↔Vector 交界处经 GM workspace 落盘（长序列 Attention 单层增 ~4 ms），且核内 FP32→INT8/FP8 向量转换额外增加 10–13 ms，致使 Triton 量化 Attention 精度近无损但速度慢于 CANN 闭源 BF16 SDPA（`12.64 ms`）；打穿稠密 BF16 SDPA 须用 Ascend C (`bisheng`) 实现 Fixpipe→UB 直通。
- **迁移铁律**：早期 910B 上的 `FRACTAL_NZ` 离线重排、`npu_fusion_attention` 手工替换或固定 `20/40` 核分块策略在 950 上会直接报错或变成负优化，迁移前一律按 `hypothesis` 重测。

## 2. 显存容量与带宽特征
- **实测容量（`Ascend950DT_9582`）**：单卡 **`96 GiB` HBM（`98,304 MiB`）**（实测 HBM 带宽与片上缓存精确字节上限待 `msprof` 标定）。
- **容量红利对多子模型常驻的影响**：相比 64 GiB 910B3，96 GiB HBM 显著缓解多模态扩散推理的显存容量墙——在 8 卡 SP=8 下，开启 MXFP4 UOS + 块稀疏后单卡峰值显存可压至 `42.03 GiB Alloc / 45.99 GiB Resv`（相对 BF16 基线 `69.84 / 73.62 GiB` 降 **`-27.81 GiB` Alloc**）；即便叠加 50 层多模态大文本编码器全常驻（`+9.68 GiB` Alloc，峰 `51.72 / 54.95 GiB`）仍留有 `>40 GiB` 余量，可直接将文本编码耗时压缩 `11.05×`（`1.635 → 0.148 s`）。

## 3. 互联拓扑与多卡扩展墙
- 机内支持 **HCCS** 高速域互联、跨机支持 **RoCE**，集合通信栈为 **HCCL**；具体点对点/全互联物理带宽实测前须用 `npu-smi info -t topo` 与 HCCL 微基准标定。
- **SP=8 头分段通信重叠实测**：在 8 卡 HCCS 序列并行下，采用细粒度头分段 `phaa_num=7` + `HCCL_OP_EXPANSION_MODE=AI_CPU` + 设备端同步较 `phaa_num=2` 更优（DiT 单步快 `-5.93 ms` 且 reserved 显存省 **`-5.37 GiB`**，`77.31` vs `82.69 GiB`）。

## 4. 执行模型、图捕获与 Host 耦合特征
- **PyTorch 2.13 + `torch_npu 2.13.0.post1` 分布式初始化坑**：`torch_npu.npu.get_device_capability` 在 950 DT 上返回 `None`，会触发 PyTorch 2.13 `dist.broadcast`（`distributed_c10d.py`）抛出 `TypeError: 'NoneType' object is not subscriptable`；运行时初始化须对返回 `None` 做兜底（如返回 `(8, 0)`）。
- 64-AIV 持久化 Triton 小算子融合（QK-RMS+Partial-RoPE、`TILE=2048` RMS+AdaLN / GateResidual）与请求级 RoPE 缓存在 950 DT 上可稳定削减逐层 Launch 与访存开销（BF16 DiT 累计 `-45.85 ms/step`）。
- 新一代 ACL Graph 捕获上限、动态 shape 重编译成本及配套 Host（ARM64/x86）NUMA 实测待后续 LLM/Serving 压测补齐。

## 5. Profiling 工具链与核心指标
- 主力工具：`msprof`、`torch_npu.profiler`、`npu-smi`（实测 `npu-smi 25.1.rc3.2` 满载压测后稳态温度 `45–52°C`）。
- 量化/Triton 算子必看指标：核内 `tl.dot_scaled` 须逐头（尤其 head 0）核对 `max_diff` 与 `PSNR`，防止多缓冲竞态在零 NaN 条件下静默损精；端到端扩散对拍须优先读编码前 `float64` Latent PSNR/CosSim，避免 H.264 压缩掩盖真实算子差异。

## 6. 关联实证案例与技术页
- 实证案例：[8×Ascend 950 DT 多模态音视频扩散 SP=8 全链路分步消融与近无损 MXFP8/INT8-PV Attention 复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)
- 关联技术页：[Ascend 多平台低比特 GEMM 布局、动态 M 与整网收益边界](../inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 稠密低比特 Attention、块稀疏与片上融合算子开发](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 融合算子数值合同与异步生命周期边界](../inference/npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend NPU 序列并行通信流水与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [扩散链路的容量边界、条件缓存与测量归因](../inference/diffusion-capacity-and-measurement.md) · [昇腾 CANN 官方推理配方与工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 950`
- 查无收益反例：`python scripts/query_kb.py --chip 950 --outcome no-gain`
