---
title: "Ascend 950DT (Atlas A5) 硬件约束档案"
domain: hardware
granularity: hardware
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
status: verified
updated: 2026-12-30
tags: [hardware-profile, ascend, npu, 950, 950dt, 950pr, atlas-a5, arch35, dav-3510, lingqu, cannbot-dsl, mxfp8, mxfp4, hif8, uos, triton-ascend, bsa, nd-only, urma, simt, ascendc, mix-1c2v, el0004, training, mfu]
sources:
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2026-12-30-ascend950-moe-training-mfu.md
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
  - raw/2026-12-30-system-ascend950-mfu.md
---

# Ascend 950DT (Atlas A5) 硬件约束档案

> **状态说明**：**三层证据边界**：① **本机双线已实证（`verified`）**：**Ascend 950 DT（`Ascend950DT_9582`，单卡 `96 GiB` HBM、32 AIC + 64 AIV，CANN `9.3.0.P253` + PyTorch 2.13 + `torch_npu 2.13.0.post1` + `triton-ascend 3.6.0` + `vLLM-Ascend` + `MemFabric DEVICE_URMA`）** 已同时通过 **8 卡 SP=8 多模态 DiT 扩散推理消融** 与 **8 卡 35B-A3B 在线 LLM/VLM 服务全栈（MME 无损认证、峰值/能效、PD 分离、246K 与 L2 DRAM）** 双线实测，正式升级为 `verified`；② **官方架构与参数库补全**：以下标注 `白皮书 / CANN .ini` 的恒定片上参数与 35 款 SKU 区间核验自 2026《昇腾950架构白皮书》PDF 与 CANN 9.2/9.3 `Ascend950*.ini`（68 份）；③ **未测子型号与模拟器隔离**：其余未在本机实测的子型号实际算力/带宽及外部开源仓报告数字须按本机 Day-1 标定复核，所有 camodel 私有参数标 `[SIM_ONLY]` 严禁与真机混算。

## 1. 计算与原生精度特性
- **实测核配比（`Ascend950DT_9582`）**：每卡 **32 AIC（Cube）+ 64 AIV（Vector）**（AIV 持久化 Triton 核与融合调度须按 `64 AIV` 对齐网格）。
- **DiT 扩散原生低比特 ND GEMM 算力阶梯（单层 `5120×5376→28672` vs BF16 `3.661 ms`）**：
  - **INT8 W8A8（ND 原生）**：**`1.91×`**（`53.3 dB`）；**MXFP8**（`float8_e4m3fn` + Block-32 E8M0）：**`1.96×`**（配 `npu_swiglu_mx_quant` 达 **`2.05×`**）；
  - **MXFP4 UOS（`scale_alg=2`, W4A4）**：**`3.70×`**（`0.989 ms`，较 OCP 白赚 `+0.34 dB`），为线性层单算子最优 4-bit 路径（**实权多模态视频扩散边界**：全层及中段 40 层 FFN W4A4 在真实权重多场景盲评中因偏糊不达标已全线退回原生 ND INT8，`mac=99%`）；Dual-Scale（`3.01×`）与 MXFP4 W4A8（`1.42×`，实权整网反慢 `+58.1 ms/step`）无性价比；
  - **手写 PyTorch `F.linear` 禁强转 NZ**：950 DT 原生 `F.linear` 强行 `npu_format_cast(..., 29)` 会报 `(30, 29)` 不支持；而在 `vLLM-Ascend` 内部 `weight_nz_mode=2` 量化/MoE 路径下，MoE TextGR FRACTAL_NZ 动态分派甜点为 **`<= 1024` tokens**（放宽至 `<= 16384` 会令长文/大批量 prefill 倒退 `-6%..-20%`）。
- **LLM/VLM 在线推理实测（35B-A3B W4A8-MXFP）**：
  - 单卡 `TP=1` 峰值 **`9,439.4 tok/s/die`**（`10.48×` 910C），`8×950DT` `DP=8` 峰值 **`71,598.5 tok/s`**（`8,949.8/die`, `94.8%` 线性扩展，1s 功耗 `5,167–5,520 W`，峰值能效 **`13.18M tok/MW` / `0.0759 J/tok`**）；
  - **无损 BF16 `weight_nz_mode=2` 压倒在线 W8A8**：对稠密层再叠在线动态 W8A8 在 `c=1..384` 全区间劣化；
  - **FLA GDN Prefill `state_v_first=False`（`O27F-A5`）**：满足 `num_chunks >= 8 && num_chunks > 2 * num_seqs` 时，16K `c=4` 饱和 prefill TTFT P50 **`-31.9%`**、输入吞吐 **`+40.5%`**。
- **CANN `9.3.0.P253` 与 Triton-Ascend `3.6.0` 算子边界**：
  - `npu_dynamic_mx_quant` 返回 3D `(N, ceil(K/64), 2)` uint8 scale；`npu_swiglu_mx_quant` 仅支持 MXFP8（传 FP4 报 `561002`）；`npu_swiglu` 门控/上投影切分顺序需离线交换半区；
  - **Attention 算子**：原生 BF16 SDPA 优于旧版 `npu_fusion_attention`（切换反慢 `+3.67%`）；`npu_block_sparse_attention` 须用 `TND + int8` 掩码（`BNSD` 静默错算），合规调用 `sp=0.5/0.7/0.8` 加速 `1.91× / 2.92× / 4.00×`；
  - **Triton `tl.dot_scaled` 竞态坑与 `triton-ascend 3.6.0.post2` 谓词读坑**：`BM=128, multibuffer=True` 会触发 head 0 静默掉精（`33.0 dB`），收敛至 `BM=64` 并拆核恢复 `72.9–82.7 dB`；Cube↔Vector 经 GM 落盘使 Triton 量化 Attention 慢于 CANN BF16 SDPA，打穿须用 Ascend C 或 950 专属 Python DSL **`CANNBot-DSL`（`cannbot-dsl 0.8.5`，CANN 9.3.0 随附）** 实现 `Fixpipe→UB` 直通。另据上游 `fla-org/flash-linear-attention#2294` 实证，`triton-ascend 3.6.0.post2` 在 950 上的 predicated masked-load 会丢弃 `other=0` 导致 `T%64!=0` 尾块读入脏内存出 `NaN`（`post3` 已修，部署包为 `post2` 时须显式归零或规避），且 GPU 宽 K-tile 在 `fused_recurrent` GDN 核易触发 `bishengir UB overflow`（须拆小 K tile）。
- **自研 Ascend C `1:2 MIX` Cube→UB Attention 实机物理边界（`Ascend950DT_9582`，`[1, 7, 38000, 128]` 对比 CANN BF16 `12.647 ms / 409.2 TF/s`）**：
  - **算力阶梯实测**：M1 BF16 `12.457 ms`（`1.015×`）→ M3 FP8 `BN=256` `9.207 ms`（`1.374×`，热稳态 `1.463×`）→ M4.1 128 宽 FP16 Softmax + `QF322F16_PRE` `8.750 ms`（`1.445×`，AIV 压低于 Cube MAC 打穿 Vector 墙）→ **M4.2 `CO2Layout::NZ` + `BN=512` L0C 双段累加 `7.052 ms / 733.9 TF/s`（`1.793×`）** → M5.3c `MXFP4_E2M1×HiFP8` `6.655–6.679 ms`（`1.90×`）→ **M6 v9f `Dual MXFP4_E2M1 + 1-Blk Prefix-FP8` `5.945–6.187 ms / 837–871 TF/s`（`2.04–2.13×`，热稳态 `2.15–2.30×`，`S=76K 874 TF/s / 2.38×`，`Fixpipe 97.4%` 贴近硬件屋顶线）**；
  - **关键芯片级数值与编译器硬坑（本机踩坑实证）**：
    1. **HiFP8 变长尾数黄金区**：`HiFP8` 不可按线性 `qmax=32768` 缩放（落入 1-bit 尾数区暴跌 `-12 dB` 至 `22.77 dB`），必须采用 **`qmax=16, pScale=16`**（落入 3-bit 尾数黄金区，实测 `D2 = 34.62 dB` 反超 FP8 E4M3）；
    2. **A5 4-bit ISA 与块动态范围**：`dav-3510` 无 `HiFP4` 且单条 `asc_mmad_mx` 不支持 `FP8×FP4` 跨位宽混算；实测 Attention 概率块 `MXFP4_E2M1` 全面优于 `MXFP4_E1M2`（`+0.70 ~ +1.26 dB`，因 32-token 块内指数衰减需 `E2M1` 的 `12×` 动态范围而非 `E1M2` 的 `7×`）；
    3. **L0B / Fixpipe 硬件约束**：BF16 仅支持 `BN=128`（`BN=256` 占 `64 KB` 爆 L0B DB 单槽 `32 KB` 报 `507015`）；Fixpipe `dualDstCtl != 0` 禁开 `quantPre != NoQuant`（`errcode 169`），且拆 2 次 `QF322F32_PRE` 串行发 FP32 反慢 `+2.93 ms`；
    4. **`ccec 9.3` W-reg 溢出非法指令门禁**：大 `__simd_vf__` 会触发 W-reg 溢出静默生成非法指令 `02000586 <unknown>`（运行报 `errcode 330`），须拆精简双 VF + 尾块掩码外提，且每次编译后必执行 `llvm-objdump -d device.o | grep -c "<unknown>"` 验 `0`。
- **全系 35 款 SKU 恒定 vs 可变架构约束（白皮书 / CANN 9.2–9.3 `.ini` 核验）**：
  - **架构代号与宏陷阱**：`NpuArch=3510`、`AIC_version=AIC-C-310`、`--npu-arch=dav-3510`、恒定 **`AIC : AIV = 1 : 2`**、Cube 最小分形 **`M0 = 16`**；编译器宏 `__NPU_ARCH__=3510`、`__CCE_AICORE__=310`、`__DAV_C310__=1`（**注意 `#if __CCE_AICORE__ == 310` 在 950 上为真，切勿误判为旧 310P！**）；
  - **跨 SKU 可变参数（严禁硬编码，`PRC-ARCH-002`）**：35 款 SKU（9 款 950PR + 26 款 950DT）中 AIC 核数横跨 **`4 / 8 / 28 / 32 / 36`**，主频存在 **`1650 MHz` 与 `1800 MHz` 双档**（PR 与 DT 均有两档），所有 Kernel 须运行时调 `PlatformAscendC::GetCoreNumAic()/GetCoreNumAiv()` 查询；
  - **A5 新增关键算子通路、寄存器配额与原生数值格式**：原生新增 **`L0C→UB` 直通**、**`UB→L1` 直通**、**`SSBuffer`（同 Block 内 AIC↔AIV 少量标量片上传输）**、**RegBase 256 B VReg 双发 Vector**（架构可见 **32 个 × 256 B 矢量数据寄存器 + 8 个 × 32 B 掩码寄存器 + 各 4 个 × 32 B 非对齐搬入/出寄存器**；OOO 物理重命名池 68 VReg / 32 PReg）、**原生 SIMT（32 线程 Warp，≤2048 线程/核，直访 GM）**，支持 BF16 / FP16 / FP8 / **HiFloat8（`torch_npu.hifloat8`，38 档指数 `[-22, 15]`）** / MXFP8 / MXFP4；
  - **白皮书表 3-1 Roofline 防高估红线（`cannbot-dsl` 官方调优指南核验 + 本机 950 DT 实证印证）**：表 3-1 标称总 TFLOPS 含 Cube+Vector 合计，纯矩阵乘 Roofline 须取**仅 Cube 峰值**（32 AIC 档仅 Cube 为 BF16 `432` / FP8 `865` / MXFP4 `1730` / TF32 `216 T`，若误用合计峰值会分别高估 **`+12.5% / +6.2% / +3.1% / +12.5%`**；36 AIC 档仅 Cube 为 `486 / 973 / 1946 / 243 T`）。**本机 `Ascend950DT_9582`（32 AIC）BF16 训练回放实测印证该仅 Cube 峰值**：单卡中档视频 QKV 前向达 `432 TFLOP/s` 峰值的 **`99.50%`**（专家升维 `91.07%`、注意力前/反向 `83.79% / 87.21%`），8 卡 50 步 BF16 MoE 合成回放稳态 MFU 达 **`50.157%–53.260%`**（切换 `npu_moe_init_routing_v2 + npu_moe_token_unpermute` 单变量增单卡吞吐 **`+8.76% / +8.96%`**，详见 [950 DT 训练回放案例](../../cases/2026-12-30-ascend950-moe-training-mfu.md)）；
  - **ISA 缺口与 BF16 Cube 舍入边界**：`dav-3510` 屏蔽 `f8e4m3→f16` 指令、`f32→int8` 须经 `half`、FP16 Subnormal FTZ 最小正规数为 `6.10e-5`（`eps < 6.10e-5` 须升 FP32 计算防 `NaN`）；BF16 Cube 硬件 `mmad k=256` 物理拆 `2×128`，硬件舍入误差模型 $\sigma \approx 2.6\times 10^{-6}\sqrt{\lceil K/128\rceil}$（与实现 Bug 分离）；
  - **动态热降频特征（多机公开实证）**：持续满载触发温控降频（950DT 稳态约 **`-13.7%`**、950PR 约 **`-9.9%`**、跨 Session 漂移约 **`~5%`**），测速须同进程固定热身后 `A-B-A-B` 交替并同步读 `npu-smi info -t common` 负载 `curFreq`。

## 2. 显存容量与带宽特征（`96 GiB` HBM / Die，全系 35 SKU 覆盖 `96–144 GB`）
- **跨 SKU 显存与片上存储层次（白皮书 / CANN `.ini` 核验）**：
  - **HBM 型号区间**：950PR 搭 **HiBL 1.0**（公开实测有效带宽参考 `~1.4–1.6 TB/s`），950DT 搭 **HiZQ 2.0**（公开实测参考 `~3.46–4.0 TB/s`，本机精确带宽须 Day-1 微基准标定）；
  - **L1 Buffer = `512 KB`（`524,288 B`）**：物理拆为 **两个独立 256 KB Bank**（`[0, 256 KB)` 与 `[256 KB, 512 KB)`，1R 2W 写优先，同 Bank 写会打断 MTE1/MMAD）；**超 `512 KB` 不报溢出错而是静默全挂 `507014`**；
  - **L0A / L0B = 各 `64 KB` + 各 `4 KB` MX Scale 缓冲**（匹配 64 KB MXFP4 = 131,072 个 4-bit 元素，按 Block-32 需 131,072 ÷ 32 = 4,096 B E8M0 scale）；
  - **L0C Accumulator = `256 KB`（32 Banks，2× A2/A3）**，支持 `256×256` FP32 单块或 `l0CStages=2` 双缓冲；
  - **UB = `256 KiB`（8 Bank Groups × 2 Banks × 16 KiB，每 Bank 4 个 8 B Subbanks；32 B 交织）**：组号 `(addr // 32) % 8`、组内 Bank `(addr // 256) % 2`、相隔 `512 B` 撞同 Bank，同 Group 两 Bank 可并行 `2R` 或 `1R+1W` 但 **`2W`（双写）同组必冲突**；默认 SIMD 可用 **`248 KiB`（`253,952 B` = 256 − 6 KiB VF 溢出栈 − 2 KiB Ascend C 接口预留）**，SIMT SharedMem 上限 `221,184 B`（超报 `EE1017`），手写 CCE 加 `--cce-disable-vf-stack-reserved-ubuf` 可解锁满 `256 KiB`；
  - **Scalar DCache 共享行覆写约束**：各核拥有独立 Scalar DCache，跨核经 DCache 写同一 64 B Cache Line 不同字节时整行回写会互相覆盖，且核间同步不保证缓存可见性；须按行对齐配 `dcci`/`dci`，无法对齐则用 `load_bypass` / `store_bypass` 绕过 DCache；
  - **L2 Cache（跨 SKU 可变）**：`112 / 128 / 192 MiB`（随具体 SKU 与切分档位变化，严禁拿 camodel `[SIM_ONLY]` `l2_size` 外推真机）；
  - **GM 读带宽不对称（外部真机实测）**：`sgl-kernel-npu` 实测 Cube MTE2 读 GM 达 `0.655 TB/s`，而 AIV 直接读 GM 仅 `0.154 TB/s`（**相差 `4.25×`**），大权重 GEMV 禁甩给 AIV。
- **多模态 DiT 常驻红利**：8 卡 SP=8 开启 MXFP4 UOS + BSA 后单卡 Alloc 压至 `42.03 GiB`（较 BF16 `-27.81 GiB`），叠加 50 层大文本编码器全常驻仍余 `>40 GiB`，文本编码提速 **`11.05×`**。
- **LLM 单卡 `TP=1` 全面碾压 `TP=2`**：96 GiB HBM 单卡轻松承载 44 GiB 权重 + 大 KV；`TP=1` 达 `9,439 tok/s/die`（vs `TP=2` `3,000 tok/s/die` = **`3.15×`**），应优先 `TP=1 + DP=N` 或 `TP=1` PD 分离。
- **Engram PLE 共享内存重叠新实证（`8×950DT DP=8 + MTP=2 + 1M`）**：开启 `cpu_offload=true + dp_shared_memory=true + multistream_engram_overlap=true` 相对 In-HBM（`cpu_offload=false`）将单卡可用 KV 显存由 `43.53` 提至 **`62.60 GiB/die（+19.07 GiB/die = +43.8% KV，整机 +152.6 GiB）`**、启动耗时由 `450s` 降至 **`286s（-36.4%）`**，且 **`c=1..128` 全区间零延迟税**（`c=1` `12.71→12.66ms`、`c=64` `45.49→45.67ms`、`c=128` 反快 `+5.5%` `1,910.5→2,015.6 tok/s`、`cold_16k c=8` ITL `-34.5%`），仅在 `c=256` 触发主机带宽饱和（`-19.4%`）；因此 `DP=8` 在线服务（`c<=128`）推荐启用共享重叠 Engram，而 `c>=256` 极高并发或独立 PD 单进程仍保留 In-HBM。
- **原生休眠唤醒**：须设 `weight_nz_mode=0`，单卡释放 **`82.81 GiB`** HBM（冷睡 `7.43s`、热睡 **`0.631s`**、唤醒 **`1.409s`**、`0 MB` 泄漏、`10/10` 一致）。

## 3. 互联拓扑、SP=8、PD 分离（`DEVICE_URMA`）与 `MTP=2` 交叉点
- **SP=8 序列并行（HCCS/HCCL）与两项跨代反转红线**：细粒度头分段 `phaa_num=7` + `HCCL_OP_EXPANSION_MODE=AI_CPU` 较 `phaa_num=2`（`+5.93 ms/step`, 显存 `+5.37 GiB`）及 `phaa_num=4`（无加速, 显存 `+2.8 GiB`）均更优；① **严禁设 `HCCL_OP_EXPANSION_MODE=AIV`**（64-AIV 被融合核打满时触发剧烈核争抢，实测单步暴慢 **`+235.9 ms/step`** / E2E **`+27.9%`**，必须锁定 `AI_CPU`）；② **灵衢 2.0 互联下关闭 `QuantA2A`（FP8 通信量化）**（与 910B3 HCCS 相反，量化开销超过字节节省，实测反慢 **`+17.6 ms/step`**）。
- **灵衢 2.0（UB / URMA `Jetty` / UBMEM / ACL SHMEM）与双域陷阱（公开生态核验）**：
  - 950 机内除 HCCS/RoCE 语义外，新一代节点引入 **灵衢 2.0 互联**（支持片上 URMA `Jetty` 与 `ACL SHMEM` `aclshmem_ptr` / `mte_put` / UDMA 热迁移）；不同机箱存在单层 **`1DMESH`（Layer0 UBMEM）**、**CLOS（Layer1）** 及 **双 4-NPU 独立 UB 域（`0–3` / `4–7`）** 三类拓扑，须先跑 `npu-smi info -t topo` 识别；
  - **双域 HCCL 必避坑**：8 卡双 4-NPU 域若误设 `HCCL_NPU_SOCKET_PORT_RANGE=auto` 会触发 **`EI0006`** 建链失败，必须 `unset HCCL_NPU_SOCKET_PORT_RANGE`；
  - **外部公开实测参考**（迁入本机须重测）：`AutoKernel` 报 950DT 灵衢 4 路 P2P 4K-token 交接 **`0.75 ms`**（相对共享内存 `22.43 ms` 快 `29.9×`）；`DeepEP-Ascend` 报 EP8 All-to-All 达 **`373–375 GB/s`**。
- **8 卡 LLM 全场景 3/3 SLA 通关帕累托律（`In-HBM PLE + 65K`，`MTP=2` 经 2,374 题 MME 无损认证 `2,170.06` / `parsed 94.44%` / `0` 错）**：
  - `online_chat C=1,024`（`DP=8 + MTP=2`）：**`10,928.6 tok/s`**（`1,366.1/card`, PASS, `+31.3%` vs `MTP=1`），`TTFT95 1,410ms`、`TPOT95 13.56ms`、`ITL99 99.7ms`；
  - `coding_agent C=512`（`DP=8 + MTP=2`）：**`8,832.1 tok/s`**（`1,104.0/card`, PASS, `+52.9%` vs `MTP=1`），`TTFT95 1,419ms`、`TPOT95 12.45ms`、`ITL99 73.0ms`；
  - `rag_longctx` 16K–34K `C=256`（**`5P+3D DEVICE_URMA + MTP=2`**）：**`3,517.4 tok/s`**（`439.7/card` goodput / `468.5 raw/card`, PASS），`TTFT95 3,951ms`、`TPOT95 13.20ms`、`ITL99 43.1ms`（同开 `MTP=2` 对比 `DP=8` 原始 `+24.0%`、解码 `2.59×`、降抖 **`14.1×`**）。
- **`MTP=2` vs `MTP=1` 并发交叉点（`~100–120 req/die`）**：在线 SLA（`<=96–110 req/die`）`MTP=2` 全胜（`c=1 169.4 tok/s/u`）；超并发离线洪峰（`c=1,024..3,072`）`MTP=1` 反胜（`71,599 vs 45,174 tok/s`, `13.18M vs 11.05M tok/MW`）。
- **8 卡 PD 配比帕累托定理 & `Sticky-2C` 路由**：三点实证锁定 **`5P+3D`** 为长文 RAG 最优（`4P+4D` 预填充受限；`6P+2D` 虽借 Sticky-2C 将热点溢出由 `616→7` `-98.9%` 并打平 `694W/702W` 功耗，但 2D 解码 KV 池仅 `2.71M tok`，`C>=320` 触发解码抢占）；`5P+3D + MTP=2 + 694 GiB Slab L2` 统一栈 `400×26.73K` 三跳达 **`4.04×` 墙钟 / `4.24×` TTFT P50 / `4.10×` TTFT P95 / `93.61%` 命中 / `398/400` 零错**（`4P+4D` 同步达 `95.77%` / `5.03×` TTFT P95）。
- **单卡 `19K → 246K` (`~256K`) 及 `1M` 超长上下文**：线性预填充（`246K` TTFT `12.66s`、`897K` PD `76.0s`/ITL `5.12ms`、`1.027M` `101.3s`）+ 近恒定 **`O(1)` 解码 `195–258 tok/s/u`** + **`100%` 捞针无损**。
- **跨机多节点 UB/RoCE `DEVICE_URMA` PD（`5P+4D` 与 `16 卡 10P+6D` 双机实证）**：各节点显式设 `VLLM_HOST_IP=<节点内网管理IP>` + `--host 0.0.0.0`，`MooncakeConnectorV2` 自动建立跨机 `DEVICE_URMA` 传输（`0` 错）；9 卡 `5P+4D` 开热点扇出后 `HVAC c=4` **`3.75×` QPS / `15.6×` P95**、`MIX c=32` **`2.32×` QPS / `img P95 -6.66×`**；**16 卡 `10P+6D` 实测暴露仅 P 侧扇出仍会被 `D` 侧单卡亲和（`d_affinity_max_slack=16`）把流量钉死在 `d0`（`3.05×` 偏斜）**，升级 **对称 `P+D` 热点扇出（V2.16）** 后 `6/6` D 卡均衡度达 `±4.6%`（`[543..596]`），`Auto-B1 c=64` QPS 暴涨 **`2.38×`（`38.07→90.79 QPS`）**、`hvac/img TTFT95` 分别降 **`4.56× / 5.82×`**、`c=256` 峰值冲至 **`162.69 QPS`（`img TTFT95 1,236ms`）**、4/6 路 720P `c=16` 达 **`22.54 / 22.93 QPS`（`TTFT P50 488ms`）**。
- **生产 Go `RouteServer` `pipeline` 上下文坑与 `sr-bring` 单机 8 卡 & 跨机 16 卡实证（`0/4,496` 错）**：`RouteServer` `pipeline/context.go:208` 固定 `needContent=false` 且 `InitTextRequestLoad` 未回填 `subCtx.Content`，导致 `pipeline` 下全部调用 `GetChat()` 的调度插件静默拿到空串；修复 `subCtx.Content = &content` 并优先按 `GetChat()` 计算前缀指纹后：
  - **单机 8 卡 `4P+4D`（`0/1,840` 错）**：Go `sr-bring` 较原生 `apc+abc6` 将 Zipf 突发 P-Hit 提至 **`99.21%`（`+7.25pp`）**、TTFT P95 降 **`-35.8%`（`-54.1%` vs `least-total-load`）**、D-Skew 压至 **`1.02×`**，座舱共享前缀 TPOT P50/P95 降 **`-26.7% / -15.2%`**；
  - **跨机 16 卡 `8P+8D DEVICE_URMA`（`0/2,656` 错，32 租户 `c=128`）**：优势进一步放大——Zipf 突发吞吐达 **`72.34 QPS / 4,168 tok/s`（`+13.9%` vs `apc+abc6`、`+84.1%` vs `ltl+abc6`）**、TTFT P95 压降 **`-30.9% / -85.0%`**、回落 Snapback 达 **`44.76 QPS`（`+28.8%`）且 8P/8D 均精确 `1.00×`**；V2 均衡副本热点扇出在 16 卡 4K 座舱共享前缀上全面击败 `apc+abc6`（**`161.43 vs 149.83 QPS` `+7.7%`**、`TTFT P95 -14.6%`、`TPOT P50 32.84 vs 39.91ms -17.7%`、8D 精确 `1.00×`）；
  - **V3 零旋钮在线集中度滞回门控（`W=32, arm=0.70, disarm=0.50`，8 卡 `4P+4D` 实时三阶段相变 `0/2,560` 错）**：单套默认配置统一多租户与共享前缀两极——Phase 1（16 租户 Zipf）达 **`62.69 QPS`（`+33.4%` vs `apc+abc6`、`+31.5%` vs 静态 `f1`）/ 稳态 TTFT95 `774.3ms`（`-57.7%`）/ P-Hit `89.81%`**；Phase 2（切入 4K 共享座舱）~22 请求自动武装扇出，较静态 `f0` 提速 **`+14.5% QPS` / `-18.5%` 稳态 TTFT95** 并追平静态 `f1`；Phase 3（切回 Zipf）自动滞回撤防，达 **`39.17 QPS`（4 臂最高）/ 稳态 TTFT95 `537.0ms`（`-26.1%` vs `apc`）/ P-Hit `97.04%` / 精确 `1.00×` 均衡**。
- **`MooncakeConnectorV2` `kv_both` 在 `MemFabric` `DEVICE_URMA` 下的角色标签陷阱、双引擎共存破局与冷/热建链潮汐实证（A5 实机闭环）**：与 A3 HCCS 双向对等不同，A5 `memfabric_hybrid` C++ 底层严格校验 `role ∈ {'Prefill','Decode'}`，导致原 `transport.py:21` 二元 `is_kv_consumer` 判角色把 `kv_both` 标为 `Decode` 并在远端拉取时触发 **`ret=-2000 session not found`**；实测证明同进程内 `TransferEngine('Prefill')` 与 `TransferEngine('Decode')` 可在同一 NPU 上共存并共享注册同一 HBM KV 指针（裸 IP 自动分配双临时 RPC 端口，`ret=0`）。实现 **`DualRoleMemfabricBackend`**（上游 PR `vllm-project/vllm-ascend#28075`）后：
  - **3 卡双向活切闭环（`48/48` 零错）**：`2P+1D (16/16) → rebind P→D (1.025 ms) → 1P+2D (16/16) → rebind D→P (0.768 ms) → 2P+1D (16/16)`；
  - **首次 `P→D` 冷 `DEVICE_URMA` 建链风暴（`5,440×` 差距）**：未预热建链的 `kv_both` 首次拉取 49 MB KV 耗时 **`1,628–3,265 ms`**，而启动阶段对全部 `(P_i, B_j)` 做 1 条最小探针预热后降至 **`0.60–0.87 ms`（`81.6 GB/s`）**；
  - **6 卡同池 `2P+2B(kv_both)+2D` 全预热潮汐对照（`0/430` 错，修复 `RouteServer` `rebind_role.go` `Available` 状态与同步 `doStatsSync` 后）**：同批 6 热引擎对比静态 `3P+3D` vs 弹性 `4P+2D ↔ 2P+4D`——亚毫秒活切 **`0.343–0.443 ms`**；早高峰 8K Prefill 洪峰 `4P+2D` 达 **`12.66 vs 9.88 QPS（+28.1%）`**、TTFT P50 **`1,109.9 vs 1,507.8 ms（-26.4%）`**、P95 **`1,705.0 vs 1,973.6 ms（-13.6%）`**、4P 精确 `[9,9,9,9]`；晚高峰 256-tok Decode 洪峰 `2P+4D` 达 **`24.13 vs 22.74 QPS（+6.1%）`**、TTFT P95 **`929.1 vs 942.4 ms`**（消除冷建链 `3,826 ms` 尾刺 `-75.7%`）、TPOT `20.16 vs 20.56 ms`、4D 均衡 `[35,37,35,37]`（`1.03×`）；回弹 `4P+2D` 16/16 精确 `[4,4,4,4]`；
  - **8 卡不停流高压“带火热切”三臂对照（`3P+2B+3D` 同批 8 热引擎，`3,345` 连续流请求，`RouteServer` `v4` 两阶段优雅排空）**：在 `c=20` 8K Prefill → `c=96` 256-tok Decode → `c=20` 8K Prefill 连续 48s 潮汐流下严格对比三臂：
    - **Arm 1 静态 `4P+4D`**：总计 `1,060` 请求（`0` 错；P1 `16.43` / P2 `32.78` / P3 `15.00 QPS`，P3 TTFT95 `1,481.4 ms`）；
    - **Arm 2 裸即时强切（`drain_timeout_ms=0`）**：总计 `1,086` 请求，复现两类生产隐患——① `P→D` 微秒自配对空流 **`1` 错（`no_tok`）**；② `D→P` 在 `96` 路在途 Decode 下强切引发队头阻塞（P2 Max TTFT 飙至 **`5,387.4 ms`**、P3 Max TTFT **`4,746.6 ms`**，P3 吞吐反跌至 `13.56 QPS` 落后静态 `-9.6%`）；
    - **Arm 3 两阶段优雅排空热切（`drain_timeout_ms=15000`：`QuiesceInstanceForRebind` `<0.5ms` 围栏禁新流 → 无锁并行 `40ms` 轮询 `/metrics` 在途归零 → `CommitRebindInstanceRole` `<0.5ms` 零黑窗激活）**：总计 **`1,199` 请求（`0/1,199 = 0.00%` 错，`+13.1%` 聚合吞吐）**——`P→D` 并行排空 **`391/393 ms`**（`rem=0`）、`D→P` 在 `96` 路在途下并行错峰排空 **`1,737/1,839 ms`**（`rem=0`）；三阶段全胜静态（P1 **`19.50 QPS (+18.7%)` / TTFT50 `-18.8%` / TTFT95 `-12.9%`**；P2 **`35.33 QPS (+7.8%)` / TPOT95 `-9.7%` / Max TTFT `-75.3%` vs 即时强切**；P3 **`18.12 QPS (+20.8% vs 静态, +33.6% vs 即时强切)` / TTFT95 `1,160.7 ms (-21.7%)` / Max TTFT `1,418.3 ms (-70.1% vs 4,746.6ms)`**），比 40s 容器冷重建快 `22×–100×` 且零丢包。
  - **16 卡跨物理机 `8P+8D` `DEVICE_URMA` 零旋钮在线三阶段相变实证（`RouteServer V4` · `3,840/3,840` 零错）**：
    - **跨机冷建链防摘除红线**：跨两台 950DT 启动 `8P+8D` `DEVICE_URMA` 后，若跳过顺序预热直接 `32` 路并发轰击冷建链，多张 Decode 卡会因并发冷 URMA Jetty 建链超过 `60s` 被 `RouteServer hang_checker` 误摘除；生产启动必须在就绪后执行 **`32` 条顺序探针预热**再切入高并发流；
    - **全 16 卡三阶段相变实测（`32` 租户 10K Zipf `c=128` → 4K 共享座舱 `c=128` → Zipf 回弹 `c=64`）**：单一零旋钮 `RouteServer V4` 在 **P1 Zipf** 达 **`119.35 vs 36.24 QPS（3.29× vs apc+abc6）`**、稳态 TTFT95 **`1,021.5 vs 11,455.2 ms（11.21× / -91.1%）`**、P-Hit **`89.62% (+8.90pp)`**、D-Skew **`1.02×`**；**P2 共享座舱** 自动武装扇出达 **`136.01 QPS`（`+7.7%` vs 静态 `f=0`）**、稳态 TTFT95 **`819.8 ms`**（三臂最快）、TPOT50 **`15.49 ms`（`-7.2%` vs `apc`）**、8D 均衡 `[64,66,66,63,64,63,62,64]`（`1.03×`）；**P3 回弹** 自动撤防达 **`76.55 QPS`（`+20.3%` vs `apc`、`+10.7%` vs `f=0`）**、TTFT95 **`561.8 ms（-41.1%` vs `apc`）**、P-Hit **`97.03%`**、精确 **`1.00×` `[32×8]`**。
- **跨三代架构旗舰模型谱系验证（8×950DT）**：
  - **第二架构 552B `DeepSeek-V4.1-Flash-1214`（`DP8/TP1/EP8`，MoE+CSA2+FP4-KV+Engram+DSpark MTP=5）**：全链路零报错（须设 `VLLM_ENGINE_READY_TIMEOUT_S=3600` 避开 476 GB 权重冷加载 `600s` 默认超时）：`Auto-T1` 4K 座舱单流 TTFT P50 **`344.65 ms`**（达标 `<=350ms`）、`c=32` 达 **`15.42 QPS`（96/96 零错，TTFT P50/P95 `581.7/853.0 ms`）**；`Auto-T2` 原生 4/6 路 720P 视觉 TTFT **`649.5 / 770.5 ms`**；`Auto-T3` 30K 冷启动 `3,584 ms`；`Auto-T5` 40 题车控工具调用在 `thinking=False` 下即达 **`40/40 (100%, 0 幻觉)`**；同时暴露单机无感知 `DP8` 轮询导致 16K 重复前缀仅 1/8 命中（`min=1,315.6 ms` vs `P50=1,948.3 ms`）；
  - **第三架构 744B `GLM-5.3-w4a4c4-mxfp4`（`TP8/EP8`，纯 MLA + DSA 稀疏注意力 MoE，零循环状态/零 Engram，权重 `51.44 GiB/卡`）**：同机全零错实测——16K 冷/热不对称比 **`9.69×`（`2,666.4 vs 275.2 ms`）**、256-tok Decode 占用/热 Prefill 比 **`20.79×`（`5,721.5 ms`, TPOT `22.91 ms`）**；30K 车书冷/热提速高达 **`62.63×`（`9,376.0 → 149.7 ms`）**；`Auto-T1` 4K 单流 **`237.24 ms`**（`<=350ms` PASS）、`c=16` 达 **`12.53 QPS`（48/48 零错，TTFT P95 `531.3 ms`）**；`Auto-T5` 40 题车控关思考直出 **`40/40 (100%, 0 幻觉)`**，跨 GDN 混合 / CSA2+Engram / 纯 MLA+DSA 三大架构全线印证状态不对称定律与前缀亲和路由普适性。
- **低中并发 Eager 算子与纯无损多模态边界（4 卡/单卡同源实测）**：
  - `vllm-ascend#27951`（延迟 MoE 残差加，`VLLM_ASCEND_HC_DELAYED_MOE_ADD=1`，opt-in）：A5 Eager 实测 `c=1` **`+11.0%`**（TPOT `13.60→12.25ms`）、`c=16` **`+6.5%`**、`c=64` **`+9.7%`**（TPOT `154.3→130.0ms`），但短文饱和 `c=128` 微降 `-4.2%`，须按低中并发 opt-in 启用；
  - `RedRSI-Serve` 纯文本跳过多模态深拷贝（opt-in，Apache-2.0 归属）：A5 `c=16` 降 TTFT P95 **`-31.9%`**、3.5K 长文 `c=8` 降 TPOT P50 **`-53.5%`**；
  - MRV2 纯无损多模态三件套（Base64 SHA-256 预解码缓存 + 连续跨度嵌入合并 + 独立非阻塞 H2D 流，禁用有损 `IDAR`）：单卡独特 6 路 720P `c=1` 稳定快 **`-5.5%`（`703.4→665.0ms`）**、4 路 720P `c=1` 快 **`-33.8%`**、75% 重复 `c=16` P95 降 **`-5.5%`**；饱和 `c=8` 因 vLLM v0.35.0 原生 `mm_processor_cache` 在 192 核 A5 上已覆盖重复解码而呈中性。
- **PyTorch `direct_register_custom_op` + `from __future__ import annotations` 模块作用域坑**：在启用 PEP 563 延迟注解的自定义算子模块中若将 `import torch` 延后至函数内部，`torch._library.infer_schema` 解析 `torch.Tensor` 注解会在真机启动时报 `Unsupported type annotation torch.Tensor (name 'torch' is not defined)`；须在模块顶层绑定 `try: import torch except ImportError: torch = None`。

## 4. 执行模型、图捕获与 Host 耦合特征
- **950 容器灵衢设备透传红线**：启动 950 容器必须挂载 `/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}` 并授予 `--cap-add=IPC_LOCK/SYS_NICE/SYS_RESOURCE`，同时**去除旧 910B 模板的 `/dev/devmm_svm`**，否则触发 **`507033 (TsdOpen failed)`**。
- **`containerd` / `nerdctl` 集群与新镜像（`nightly-main-a5`）上手排雷清单**：
  - **无 Docker 守护进程集群**：部分 950 裸机默认仅预装 `containerd`（无 `dockerd`）且未装 CNI bridge 插件；使用静态 `nerdctl`（对接 `/run/containerd/containerd.sock`）时**必须显式传 `--net=host`**（否则报 `stat /opt/cni/bin/bridge: no such file`），并配 `--privileged` 或全量挂载 `/dev/davinci*` + `/dev/ub*` 避免单卡探针报 `507033`。
  - **公网 SNAT 断点续传与单点转存**：拉取 `10+ GiB` 社区镜像经 SNAT 出口易在末端遇 `connection reset by peer`；用 3 次幂等循环拉取可自动复用 `containerd` 已落盘层完成断点续传，拉通后**立即单点推送至内网私有镜像仓**，其余节点百兆级内网秒拉，避免多机重复撞公网出口。
  - **升级社区 `nightly-main-a5` 必检两项破坏性变更**：① `VLLM_KV_CACHE_LAYOUT` 已废弃 `BLHNC`（直接抛 `ValueError`），须改为 `LBNHC` / `LBHNC`（或由脚本参数化切换）；② 若镜像内 CANN 补丁包与新合入 `ops-transformer` 算子 OpDef 不对齐（实测 `2026-12-25` 镜像 `CANN 9.3.0.P036`），Eager Prefill 虽可启动 `200 OK`，但 Decode `ACLGraph` 捕图会在 `aclnnGenericBlockSparseAttention` 报 **`EZ1009`**（`LBNHC`/`LBHNC` 均复现）——**升级基座镜像前必做 1 张 Decode 卡 `ACLGraph` 捕图冒烟**，未通过则继续锁定已验证稳态基线镜像。
  - **极端潮汐 URMA 洪峰与路由反黑洞防御**：高并发持续 `P↔D` 潮汐切换压满灵衢传输队列时，内核偶发 `ipourma0: NETDEV WATCHDOG: transmit queue 0 timed out` 致单引擎闪退；上游路由器（尤其是 `least_tokens` 策略）**必须叠加断链退避健康掩码（如 `--link-backoff-secs=15`）**，防止将“在途令牌为 `0` 的故障/重启节点”误判为最空节点而造成 `90%+` 请求黑洞。
- **PyTorch 2.13 初始化坑**：`torch_npu.npu.get_device_capability` 在 950 DT 返回 `None`，`dist.broadcast` 须做 `(8, 0)` 兜底；容器需带 **`--pid=host`** 以绑核 `uvb_poll_window_thread`；在线长文需开 `--max-model-len 65536`。
- **图捕获与小算子融合**：64-AIV 持久化 Triton 融合（含预加载权重 + 全行 UB 常驻 `Mod V2` + 跨块残差融合 `CrossBlk`）在 BF16 DiT 省 `-45.85 ms/step`，实权 8-bit 整网 `torch_npu.profiler` 单步 NPU Free 气泡压降 **`18.6×`**（`50.32 → 2.71 ms / 0.33%`）；LLM 栈下 **`enable_npugraph_ex: true`** 为默认高性能路径；`static_kernel + super_kernel` 仅对 `c <= 128` 收益大（`short_c1 200.9 tok/s/u`, `16k_warm_c128 +33.0%`），`c >= 256` 收益归零；**自研算子进 `ACLGraph`/`NPUGraph` 7 契约**：捕图前预编译预加载、图内零 Host↔Device 同步、预热并固定 `workspace`/`tiling_dev` 地址、注册 `torch.library.register_fake`、设 `autocast(cache_enabled=False)`，且**严禁与 `TASK_QUEUE_ENABLE=2` 或 `ASCEND_LAUNCH_BLOCKING=1` 同开**。
- **多卡 BF16 服务 Host 锁页内存池上限（`aclrtMallocHostWithCfg` `EL0004`）**：8 卡 950 DT 上若对 50 层全常驻 BF16 模型开启分布式分层卸载并关闭 allgather（每 rank 独立锁页 `~38.5 GiB`、8 rank 合计 `~308 GiB`），会直接触发宿主机锁页 DMA 池 OOM（`EL0004`）；96 GiB 950 DT 应关闭 DLO 改用全常驻 HBM + 仅将超大静态投影（如 `~26 GiB` 宽 AdaLN 权重）惰性卸载至普通非锁页 CPU 内存。
- **Host DRAM L2 卸载双跨代定律**：
  - **锁页内存膨胀与整页拼接（上游 PR `vllm-project/vllm-ascend#27820`）**：`torch_npu CachingHostAllocator` pow2 取整令 41–43 张量物理占用膨胀至 `~2.63× cpu_bytes_to_use`；二进制 FFD 整页拼接压入 5 个 256B 对齐 slab（浪费 `0.23%–0.26%`），8 卡立省 **`238–608 GiB`**；
  - **稀疏 Mamba `bpc=4` 对齐修复**：4 桶 `mod 4` 同源实证将 Turn-2 外部命中由 `24.74%` 提至 **`94.01% (3.80×)`**、R2 墙钟提速 **`3.56×`**；8 卡 `1.084 TiB` `520×26.73K`（`13.90M` tok, `1.79×` 超 HBM）达 **`95.77%` 理论上限命中、400.6 GB/s H2D DMA、TTFT P95 `-80.4% (5.11×)`**。

## 5. Profiling 工具链与核心指标
- 主力工具：`npu-smi info`（`25.1.rc3.2` 支持 1s 功耗采点，满载稳态 `45–52°C`；压测期间须同步跑 `npu-smi info -t common` 确认真实负载 `curFreq`）、`msprof`（`--aic-metrics=PipeUtilization --task-time=on --ai-core=on`）、`torch_npu.profiler`、**`npusim`**（950 周期仿真，替代旧 `msopprof simulator`）、**`mssanitizer --tool=memcheck`**（建议用独立 ACL demo 绕开 PyTorch 内存池漏报）、**`tool-npu-objdump`**（反汇编 `plog` 异常 PC）及 A5 新增的 **L1 `DumpTensor`** / `__simd_vf__` 内 `printf` 与寄存器 dump。
- **Day-1 快速探针**：上新机必查 `npu-smi info -t topo`、`/dev/ub*`、`bisheng -x cce --npu-arch=dav-3510 -dM -E - </dev/null` 与 `nm -D $ASCEND_HOME_PATH/.../libopapi.so` 确认目标补丁包实际导出符号。
- 精度验收：扩散侧优先核对编码前 `float64` Latent PSNR/CosSim 与逐头 `max_diff`；LLM/VLM 侧以全量 2,374 题 MME 为硬门禁（950DT W4A8-MXFP Pure Stock `2,163.47`；5 层优化栈 `MTP=1 2,181.37/2,163.05`、`MTP=2 2,170.06`，`parsed 94.4%–95.7%`）。

## 6. 关联实证案例与技术页
- 实证案例（DiT 扩散与训练回放）：[8×950DT 视频 MoE 训练回放的整步 MFU、分块与并行对照](../../cases/2026-12-30-ascend950-moe-training-mfu.md)（附 [复算表](../../raw/2026-12-30-system-ascend950-mfu.md)） · [8×Ascend 950 DT 真实权重多模态扩散全栈优化、Ascend C M1–M6 Attention 与 192 组 Serving 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) · [8×Ascend 950 DT 多模态音视频扩散 SP=8 全链路分步消融与近无损 MXFP8/INT8-PV Attention 复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)
- 实证案例（LLM/VLM 服务）：[Ascend 950DT 8 卡全栈优化、DEVICE_URMA PD 与 L2 DRAM 实证复盘](../../cases/2026-12-23-ascend-950dt-35b-a3b-full-stack-pd-urma-and-l2dram.md) · [Ascend 950DT / 910C 闭环自动潮汐重绑、反黑洞路由与 `nightly-main-a5` 新镜像排雷实证](../../cases/2026-12-26-ascend-950dt-910c-ccv21-rust-autotidal-and-anti-blackhole.md)
- 跨生态架构审计：[Ascend 950 全生态源码与架构规范审计及四桶盘点](../../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md) · [调研证据登记](../../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md) · [CANNBot-DSL 0.8.5 调研笔记](../../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)
- 关联技术页：[Ascend 950 微架构、五层 API/DSL 与排障规范](../inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 950 Attention / MoE / Vector 融合与训练反向模式](../inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) · [Ascend 多平台低比特 GEMM 布局、动态 M 与整网收益边界](../inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 稠密低比特 Attention、块稀疏与片上融合算子开发](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 融合算子数值合同与异步生命周期边界](../inference/npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend NPU 序列并行通信流水与显存治理](../inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [扩散链路的容量边界、条件缓存与测量归因](../inference/diffusion-capacity-and-measurement.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md) · [昇腾 CANN 官方推理配方与工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md)
- 精确筛选命令：`python scripts/query_kb.py --chip 950`
- 查无收益反例：`python scripts/query_kb.py --chip 950 --outcome no-gain`
