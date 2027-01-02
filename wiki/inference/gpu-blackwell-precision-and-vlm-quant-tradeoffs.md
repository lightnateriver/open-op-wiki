---
title: "Blackwell 精度路径选择、VLM 量化离群保护与无损 BF16 优化"
domain: inference
granularity: L3
accelerator: gpu
chip: 5090
interconnect: [single-card, pcie]
bottleneck: [compute, memory-cap, launch-bound]
model_arch: [vlm, dense, diffusion, moe, audio]
hardware: "8x NVIDIA RTX 5090 (32GB GDDR7, sm_120, PCIe)"
stack: "PyTorch 2.10.0+cu128 / 2.12.0–2.13+cu130 + CUDA 12.8 / 13.0 + cuDNN 9.10+ + Triton 3.6–3.7 / vLLM 0.32.0 + FlashInfer 0.7.6 (5090)"
os_env: "Linux x86_64 容器"
status: verified
updated: 2027-01-02
tags: [blackwell, sm_120, 5090, diffusion, moe, audio, bf16, fp16, fp8, mxfp8, mxfp4, nvfp4, int4, gptq, quarot, awq, fp8-kv, fp8-lm-head, vlm, outliers, torch-compile]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md
  - cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-multi-model-video-qc-trt-pipeline.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
  - cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md
---

# Blackwell 精度路径选择、VLM 量化离群保护与无损 BF16 优化

## 一句话结论
> 在 RTX 5090（Blackwell `sm_120`）上，线性层原生算力呈阶梯分化：**BF16 / 默认 FP16（`221 TFLOPS`）→ 开启 `CUBLAS_COMPUTE_16F` 的 FP16（`301–304 TFLOPS`, `1.36×`）→ Inductor 融合 RowWise FP8（`428 TFLOPS`, `1.93×`）→ Triton 原生 `BlockWise1x32` MXFP8（`584 TFLOPS`, `2.64×`）**；但在多引擎均衡的异构视频管线中，做好无损 BF16 优化后，8-bit/FP16 端到端收益可骤降至 **`< 2%`**，此时保留纯 BF16 可兼得近满吞吐与 `4.5×` 更低精度误差。

## 适用前提（When to use）
- **主导瓶颈**：模型前向确为端到端关键路径上的 **`Compute-bound`**（SM Tensor Active 长期打满，且无上游数据饥饿、无同步/拷贝阻塞）。
- **模型与负载特征**：2B 级多模态视频编码器（ViT + 28 层 Transformer LLM）或同类大矩阵 GEMM 密集的视觉/语言前向推理。
- **生效前置条件**：Blackwell `sm_120` + PyTorch `2.10+cu128` + Triton `3.6+`（需支持 `tl.dot_scaled` 与 `E8M0` `SWIZZLE_32_4_4`）。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应实现或关键开关 | 实证状态 | 典型收益与拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| NVIDIA RTX 5090 (`5090`, `sm_120`) | 2B VLM：无损 BF16 融合 + `whole_compile`（条件 A `>=0.990` 门禁可用；条件 B 严格 `100% >=0.999` 门禁须关 `whole_compile`），需低精度时用 `allow_fp16_accumulation=True` 或 `BlockWise1x32` MXFP8；30B-A3B 音频 MoE（vLLM 0.32）：`Marlin MXFP4 W4A8-FP8`（全量细粒度高精度用离线 **Per-Expert GPTQ-v2 MXFP4 + `BF16 LMHead`**；纯吞吐粗门禁用在线 RTN + `FP8 LMHead`）+ `fp8_per_channel` Attn + 默认 `scale=1.0` `FP8 E4M3 KV` + 锁死 `audio_tower*/embed/*mlp.gate` 100% BF16 | `verified` | 单 GEMM：FP16-acc16 `1.36×`，RowWise FP8 `1.93×`，MXFP8 `2.64×`；均衡管线 E2E 仅 `+0.18%` / `+1.88%`；`batch=32` 跨块零填充 2k 单变量最慢节点 `-10.3%`；30B-A3B MoE 在线 `FP8 LMHead` 单算子 `1.78×` / 省 `297 MiB`（64 条 `14/14 PASS`）；离线 **Per-Expert GPTQ-v2 MXFP4（各层成对 MSE `-87% ~ -92%`, 0% 速度税）+ `BF16 LMHead`（`-2.4%` 速度）** 在 2,249 条 5 套件全面追平 BF16（相对 RTN 基线方言 `dur +4.19pp / cnt +5.58pp`、音效 `+1.78pp`） | `BlockWise1x128` 报 `NotImplementedError`（SM90 专属）；`allow_bf16_reduced_precision_reduction` 与默认 FP16 无加速；纯 BF16 `whole_compile=True` 令 2B VLM `cos>=0.999` 达标率跌至 `91.17%`；30B-A3B MoE 真 `NVFP4 W4A4` 反慢 `-12% ~ -18%`、`B12X` 慢 `-24% ~ -51%`、静态 FP8 KV 校准（含 `p99.95` / `max` / `3×`）截断 L23 attention sink 致方言掉 `-3.72 ~ -6.04 pp`（64 条 `11/14 FAIL`）、`audio_tower` FFN FP8 多方言退化、AWQ `g32` 无收益、`QuaRot + MXFP4/RTN` 分别因对数失配与折叠 LN 误差放大 `1.8×–2.2×` 回退；`fp8_per_tensor` 与 `NVFP4/TurboQuant/fp8_e5m2` KV 全 FAIL；扩散同精度原型无稳定整步收益，见下方场景分界 |
| NVIDIA H100 (`h100`, `sm_90`) | `BlockWise1x128` / `RowWise` FP8；FP16/BF16 Tensor Core 同速 | `hypothesis` | SM90 原生支持 `BlockWise1x128` FP8 | 不支持 Blackwell 原生 `BlockWise1x32` MXFP8（`E8M0`）硬件指令 |
| Ascend NPU (`910b / 910c / 950`) | CANN 权重/激活量化（W8A8 / W4A8 等） | `hypothesis` | 算子路径与精度枚举完全不同 | 禁止迁移 CUDA/Triton MXFP8 结论 |

## 核心优化机制（单变量与 Profiler 实证）
1. **先做满无损纯 BF16 优化（零精度风险，优先于任何量化）**：
   - **非重叠 `Conv3d` Patch 投影改写为 BF16 `F.linear` GEMM**：单算子实测 **`13.25×`** 提速，数学无损。
   - **BF16 融合 QKV 与 Gate+Up 线性层** + **`torch.compile(fullgraph=True, dynamic=True)`**：全量推理仅生成 3 个动态图，`eager_calls = 0`；开启持久化编译缓存可将冷启耗时减半（如 `~210–354 s → ~115–171 s`）。
   - **双缓冲异步 Pinned Ring + 高优先级 Copy Stream H2D 预取**：消除同步 `pin_memory` 停顿（单批由 `214 ms → 0.001 s`，根除生产 `16.6%` 宿主拷贝空等）。
   - **消除同卡质检 CNN/信号算子同步与填充浪费**：单遍零同步 GPU FFT 微基准 **`2.27×`**（`5.868 → 2.589 ms`，比特精确）；将稀疏 1-fps 采样跨块攒满静态 `batch=32` 再送入编译模型，消除 `~69%` 无效 padding 算力——64 卡 2k 单变量实测活期 `92.0→87.8 s`（最慢节点 `103.4→92.7 s`, `-10.3%`）、4 表零误差 PASS，在 12k 叠加 `K=11`/聚批窗口的联合改动相对前轮使单卡均功耗反降 **`-28.0 W`（`495.1→467.1 W`）**、VRAM `-0.36 GiB` 的同时净吞吐提升 **`+8.93%`**。
2. **VLM 激活离群值定位与分层量化护栏（仅在纯 Compute-bound 时启用）**：
   - 2B VLM 实测存在极端激活离群：`llm.2.mlp.down_proj` 达 **`18,432`（`15,941×` 中位数）**，`vit.23.mlp.linear_fc2` 达 `1,136`（`80.8×`），以及首尾敏感层（`vit.0/26`、`llm.0/1/2/4/5/26/27`）。
   - **性价比最优分层策略**：严格保护首尾层与全部 `down_proj` 为 BF16；优先对占 LLM 线性 FLOPs `50%` 的中段 `GateUp`（如 `L11..L24`）采用单遍 Triton 量化+`SWIZZLE_32_4_4`+原生 `scaled_mm`（`E8M0`）MXFP8，使单次激活量化服务超大合并矩阵。
   - **TorchInductor 融合优先于不透明 `custom_op`**：纯 PyTorch 动态 RowWise FP8 可被 Inductor 自动融合进前序 RMSNorm/GELU/SiLU，实测比不透明 `custom_op` 快 **`~20%`** 且无额外显存开销。
3. **多进程共卡 `per_process_memory_fraction` 防 Allocator 重试风暴（`Profiler实证`）**：
   - 在多进程共享 32 GB 显存时，若单进程 `torch.cuda.set_per_process_memory_fraction` 过紧（如 `0.195`），即便整卡 `gpu_free > 21 GiB`，也会触发 `CUDACachingAllocator` 频繁 `retries`（单 batch `5–26 s` 尖刺，占 ViT 总耗时 `71.4%`）；调至 `0.225–0.235` 后 retries 归零、ViT 耗时直降 **`-61.8%`**。
4. **5090 / 30B-A3B 多模态纯音频 MoE 量化护栏、`LMHead` 分界与 4-bit PTQ 算法谱系（vLLM 0.32 · `单变量` + `Profiler实证`）**：
   - **敏感前端三件套 100% BF16 护栏**：将 `audio_tower*`、`embed_tokens` 与 `*mlp.gate` 全部锁定 BF16（Backbone `QKV/O` 用 `fp8_per_channel` 省 `0.85 GiB` 消峰值 OOM），官方 64 条多维精度门禁达 **`14/14 = 100% PASS`**；若把整座 `audio_tower` 转 FP8 且 `embed_tokens` 转 INT8，通过率跌至 `~8/10`（偶发声学边界擦边）。此前 64 条快验单变量 `ALL +1.43%` 且 `2/2 PASS` 的仅压音频编码器 FFN 候选（音频编码器 FFN 单独 FP8 补丁），在全量多方言评测下仍出现精度退化，故多语种/方言生产环境严禁量化 `audio_tower` 任何层。
   - **大词表输出头精度分界（条件 A 64 条快验吞吐优先 vs 条件 B 全量细粒度高精度）**：条件 A 下 152k `lm_head` 在线 `FP8 per-channel` 提速 `1.78×` / 省 `297 MiB` / cuBLAS BF16 降 `22.1×`（余弦 `0.9993`，64 条 `14/14 PASS`）；条件 B 下（2,249 条全量 5 套件，同 Per-Expert GPTQ-v2 MXFP4 权重单变量对照），`ParallelLMHead` 退回 **BF16** 仅损 `-2.4%` 吞吐（`4.12 → 4.02 c/s`），却单变量追回方言 `dur +2.79 pp / cnt +3.25 pp` 与声学边界 `+1.21 ~ +1.68 pp`（与多模态细粒度分类任务对输出头 logits 量化敏感的机理一致）。
   - **4-bit MoE 离线 PTQ 算法选型谱系（`group_size=32` 单变量实证）**：
     - 在线 RTN MXFP4（尤其 vLLM 默认 `floor(log2(amax))-2` 块尺度存在 25% 区间硬截断，改为 `{ceil(log2(amax/6)), ceil-1}` L2 MSE 选优可单变量追回方言 `dur +2.32pp / tag +3.72pp`）在全量细粒度评测上仍相对同机 `TP=4` BF16 掉 `-3.72 ~ -6.05 pp`；
     - 纯通道缩放 AWQ 在 `g32` 下各层 `w13` MSE 降幅仅 `0.3%–1.1%`（`w2` `0.0%–0.5%`），因 `g32` 细块缩放已吸收通道幅值偏斜；`QuaRot`（$H_{2048}$）把重尾权重打匀为高斯，与对数网格 MXFP4 E2M1 严重失配（掉 `-4.18 ~ -8.37 pp`）；即使改配均匀 `INT4-g32`，因旋转前将跨度 `2,400×` 的 `post_attention_layernorm` 折叠进 `w13`，无旋转域 GPTQ 的 RTN 虽让权重 MSE 微降（`0.0894→0.0883`），却把**激活加权 `w13` 输出相对误差反放大 `1.8×–2.2×`**（L10 `0.0835→0.1787`），致混语/多人掉点（扩至 `g64/g128` 或去 MSE 裁切方言同步崩至 `70.2%–73.5%`）；单语种 48 条 2K tok 校准更令 128 选 8 MoE 每层 `53–60/128` 专家 `<64` tok 大面积退回 RTN；
     - 唯一零速度税追平原生 BF16 的方案是**多语种+声学事件零泄露 9.6K prefill+decode 混合激活（`<64` 专家压至 `4–18/128`）的 Per-Expert Empirical-Bayes Shrunk-Hessian Block-32 Cholesky GPTQ-v2 MXFP4**（`H_13[e]=0.90*H_e+0.10*H_global, damp=0.02` + MSE-E8M0 块选尺 + 逐专家单调 MSE 护栏，`w13` 相对误差 `0.055–0.092 → 0.016–0.035`，各层成对 MSE 降 **`-87% ~ -92%`**，8 卡 148.6 s 算完 48 层）。服务端加载与吞吐选档见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](gpu-blackwell-vllm-moe-quant-and-spec-decode.md)。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景（No-Gain）
- **均衡多阶段异构管线或 NVDEC 受限负载中对 VLM 做 8-bit / FP16 量化**：单变量全量 A/B（53,373 条真实切片）证实，尽管 MXFP8 孤立 GEMM 快 `2.64×`、FP16-acc16 快 `1.36×`，但当管线四引擎（SM/NVDEC/NVENC/CPU）均衡重叠后，端到端 Warm 仅从 `929.33 s`（纯 BF16）微降至 `927.69 s`（FP16-acc16，**`+0.18%`**）与 `912.14 s`（MXFP8，**`+1.88%`**），而 MXFP8 使余弦误差放大 **`4.5×`**（`0.9969` vs `0.9993`）；在 2K–4K（`NVDEC=95.8%`）负载下更几乎无收益。关联实证：[VLM 量化均衡管线无收益复盘](../../cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md)。
- **RTX 5090 开启 `allow_bf16_reduced_precision_reduction=True`**：实测 `221.3` vs `221.6 TFLOPS`（`±0.1%` 噪声内），消费级 Blackwell 无双倍速 BF16 累加路径。
- **RTX 5090 仅切 `torch.float16` 而不开 `allow_fp16_accumulation=True`**：实测 `1.772 ms`（`220.9 TFLOPS`）与 BF16 `1.769 ms`（`221.3 TFLOPS`）完全同速。

### 负优化与副作用（Regression / Pitfalls）
- **严格零漂移门禁下开启纯 BF16 整网 `whole_compile=True`（`单变量` 实证 · 条件 A vs 条件 B 分界）**：条件 A（`100% >= 0.990` / `mean >= 0.999` 门禁）下 `whole_compile=True` 可通过验收（`mean=0.999309, min=0.991936`）；但在条件 B（要求 **`100% >= 0.999` / `mean >= 0.9999`** 的严格零漂移门禁）下，即便完全不做量化，RTX 5090 2B VLM 启用 TorchInductor 整网跨层 BF16 融合仍会改变累加/归约顺序，2k 单变量实测使 2048 维余弦均值从 `0.999943→0.999367`、**`cos >= 0.999` 达标率从 `100.00%` 暴跌至 `91.17%`（`cos_min = 0.9916`）**，须保持 `whole_compile=False`（仅保留逐块编译与 BF16 融合 QKV/GateUp）。关联实证：[64 卡全非 4K 零损视频管线消融](../../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md)。
- **朴素 PTQ `NVFP4` 量化 2B VLM**：推理提速 `1.61×`，但受 `18,432` 级激活离群值冲击，全量余弦暴跌至 **`0.8895–0.9019`**，彻底不可用。
- **在 `sm_120` 上调用 PyTorch 2.10 `BlockWise1x128` FP8**：直接抛出 `NotImplementedError`（SM90 专属）。
- **FP16 累加与纯 FP16 TRT 极端帧溢出风险**：开启 `allow_fp16_accumulation=True` 前必须全量抽检真实数据的残差激活峰值（本例 2B VLM 实测峰值 `14,912`，距 FP16 上限 `65,504` 仍有 `4.4×` 余量故 `0` 溢出）；在视觉 ViT（如 V-JEPA2）编译纯 FP16 TensorRT 引擎时，实测全黑（全 `0`）或过曝（`255`）帧会直接引发浅层 `NaN/Inf` 溢出，必须将敏感浅层（如 Block 0/1）锁为 BF16 护栏（详见 [多模型 TRT 显存与选择性 CUDA Graph](gpu-tensorrt-multi-model-vram-and-cuda-graph.md)）。
- **5090 30B-A3B 音频 MoE 量化与静态 KV Scale 校准回滚（`单变量` 实证）**：
  - **48 层离线静态 FP8 KV Scale 校准（含 `p99.95` / `max` / `3×` 裕度全线失败）**：64 条门禁 **`11/14 FAIL`**（词袋 F1 跌 `-3.2 ~ -4.3 pp`）；全量方言 445 上 48 条 BF16 实采的 `p99.95` 静态缩放使 `dur` 暴跌 **`-3.72 ~ -6.04 pp`（`69.77%`）**，`max` 缩放仍跌 `-3.25 pp`（`72.56%`），即使放宽 `3×` 裕度仍低于无缩放基线（`74.42%` vs `75.35%`）且零速度收益。根因：前 12 层正常 Value 极小（`v_max0 = 0.05–0.10`）而中深层（如 L23）存在尖锐 Value attention sink（全网 `V_max ∈ [0.10, 13.62]` 远超 `V_p9995`），任何静态缩放都会在长音频/方言未见离群帧截断；必须保持默认无截断 `scale=1.0` 的 `FP8 E4M3 KV`。
  - **通道缩放 AWQ（`g32`）、`QuaRot + MXFP4/RTN` 与单语种 2K tok GPTQ**：AWQ 在 `g32` 下 MSE 降幅仅 `0.3%–1.1%`；`QuaRot + MXFP4` 失配暴跌至 `67.4%–71.6%`；`QuaRot + RTN INT4` 因折叠 `2,400×` LN 使激活加权 `w13` 误差放大 `1.8×–2.2×` 导致混语/多人回退（仅叠旋转域 GPTQ-v2 方可消解）；48 条纯英文 2K tok GPTQ 致每层 `53–60/128` 稀疏专家欠校准。
  - **Linear `fp8_per_tensor`、`audio_tower` FFN FP8、`NVFP4/B12X` 与 `NVFP4 / TurboQuant / fp8_e5m2` KV**：通道动态范围差异、方言声学前端敏感与长音频跨段注意力尾数敏感均触发精度回退；真 `NVFP4 W4A4` / `B12X` 服务端退化（`-12% ~ -51%`）详见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](gpu-blackwell-vllm-moe-quant-and-spec-decode.md)。关联实证：[2026-12-28 消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) · [2027-01-02 全量 GPTQ-v2 复盘](../../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md)。

### 5090 扩散模型的同精度候选：与 2B VLM 管线分开
- **场景分界**：上文 5090 2B VLM 均衡管线保持各自结论；多模态扩散场景为 8×5090、PyTorch 2.12 / CUDA 13、SP8 五图推理。主 GEMM 实际 `fast_accum=False` 且 A/B 各有独立 FP32 scale，不能拿硬编码 `fast_accum=True` 或合并 scale 的库封装冒充等配置。
- **No-Gain / 单变量**：同精度 cuBLASLt 的 FFN down 组件 `3.903 → 3.387 ms`，但完整 DiT `5850.175 → 5805.991 ms`（相对原 `5850.175 ms` 仅降 `0.755%`）；另一 shape 也不足 `1%`，未证明稳定整网收益。SwiGLU/FP8 打包与消除补齐复制亦为局部变快、整步收益不足；保持权重量化、BF16 舍入、全局 scale 和有效 FP8 字节再测试，详见 [四桶 N01–N04](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)。
- **Failed/Reverted / 单变量系列与 Profiler 实证**：CTA/寄存器封顶、TMA、warp 分工、exp 近似、分母低精度、FP32x2、shared spilling、L2 政策等候选覆盖数值失败、实际更慢或未执行；“spill 归零”“指令更少”“编译通过”都不足以采纳。各项实测与已知/未知根因在 [四桶 F07–F16](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)，统一诊断见 [容量与测量](diffusion-capacity-and-measurement.md)。
- Sage3 / 稀疏 / FP4 改变 attention 精度配方，质量门禁已排除；不得作为保持原 dense Sage 精度的优化。上述扩散结论不改变上文其他任务的 NVFP4 / MXFP8 适用边界。

## 关键配置与落地要点
- 先跑逐层激活 `max_abs` 统计与单变量 BF16 vs 低精度端到端 A/B，再决定是否引入量化。
- 仅在纯计算主导且端到端可观测收益显著（如 `> 5%`，例：在线 MPS 模式下 MXFP8 较纯 BF16 实测 `+6.3%`）时考虑离群保护 MXFP8。
- 若多进程共享 5090 显存，上线必监控 `torch.cuda.memory_stats()["num_alloc_retries"]`，一旦非零立刻上调对应进程 `memory_fraction` 并释放中间张量。

## 验证方式与观测指标（How to verify）
- **必看指标**：孤立 GEMM `TFLOPS` + 端到端吞吐增量 + 全量真实样本余弦分布（`mean / p05 / p01 / min`）+ `num_alloc_retries` + 峰值物理显存。
- **Profiler 证据**：`torch.compile` 统计 `eager_calls == 0` 且无重编译；`nsys` 中 H2D `cudaMemcpyAsync` 与计算 kernel 完全重叠，不再出现数百毫秒的宿主 `pin_memory` 空隙。

## 实证案例与关联条目
- 关联硬件卡：[NVIDIA RTX 5090 硬件约束档案](../hardware/nvidia-5090.md)
- L0 排查树：[推理延迟与吞吐排查决策树](../../playbooks/inference-triage.md)
- 关联技术页：[Blackwell 消费卡 vLLM MoE 量化与无损投机](gpu-blackwell-vllm-moe-quant-and-spec-decode.md) · [扩散容量与测量](diffusion-capacity-and-measurement.md) · [扩散 packed 通信与分片输出](diffusion-packed-communication-and-sharded-output.md)
- 实证案例：[RTX 5090 30B-A3B 纯音频 MoE 全量 2,249 条 GPTQ-v2 MXFP4 与 QuaRot/B12X 复盘](../../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md) · [RTX 5090 上 30B-A3B 多模态纯音频 MoE 推理全链路消融](../../cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md) · [8×8 RTX 5090 全非 4K 离线视频质检重编码与 2B VLM 零损消融](../../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md) · [8×RTX 5090 视频转码与 2B 级 VLM 向量化管线多步消融复盘](../../cases/2026-12-08-rtx5090-video-vlm-pipeline-ablation.md) · [多模态扩散推理的并行、显存、通信与流式解码多步复盘](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)
- 无收益反例：[8×RTX 5090 均衡多阶段管线中 VLM 8-bit/FP16 量化无显著端到端收益复盘](../../cases/2026-12-08-rtx5090-vlm-quant-balanced-pipeline-no-gain.md)
