---
title: "Ascend 950（A5 / dav-3510 / AIC-C-310）全生态一手源码与架构规范调研证据登记"
domain: inference
compiled: true
targets:
  - wiki/hardware/ascend-950.md
  - wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md
  - wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md
  - wiki/system/npu-ascend-official-ecosystem-and-agent-tooling.md
  - wiki/system/npu-performance-measurement-and-evidence.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
updated: 2026-12-23
---

# Ascend 950（A5 / `dav-3510` / `AIC-C-310`）全生态一手调研证据登记（脱敏版）

> **证据纪律说明**：本登记整理了 2026 年公开权威架构文档、CANN 9.2/9.3 芯片参数库及全网 20+ 开源 Ascend 950 算子/推理/训练仓的一手源码交叉核验结果。严格区分三类证据边界：① **本机实测已证**（关联既有 `cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md`）；② **官方架构白皮书与 CANN `.ini` / 规范文档**；③ **开源社区公开实测与源码实现**（迁入本机具体机型前按 `seed` / `hypothesis` 单变量复测）。所有模拟器 camodel 私有参数标记为 `[SIM_ONLY]`，严禁与真机硅片混用。

## 1. 一手核验来源清单（公开资料与开源仓库）

| 类别 | 一手来源 | 核验提取的核心事实与机制 |
| :--- | :--- | :--- |
| **官方硬件架构与参数库** | 2026《昇腾950 NPU架构白皮书》官方 PDF；CANN 9.2/9.3 `platform_config/Ascend950*.ini`（35 款 SKU / 68 份 `.ini`） | 恒定片上参数（`NpuArch=3510`、`AIC-C-310`、`AIC:AIV=1:2`、L1 `512 KB` 双 256 KB Bank、L0A/L0B `64+4 KB`、L0C `256 KB` 32 Banks、UB `256 KB` 32 Banks）与跨 SKU 可变项（`4/8/28/32/36 AIC`、`1650/1800 MHz` 双档主频、L2 `112/128/192 MiB`、950PR HiBL 1.0 vs 950DT HiZQ 2.0）；灵衢 2.0（UB/URMA/UBMEM）互联形态 |
| **CANN 官方开发与审查规范** | `cann/cannbot`、`cann/cannbot-skills`、`cann/cannbot-knowledge`、`cann/asc-devkit` | 53 条 `PRC-*` 静态评审规则、13 条 `ascendc_static_check.py` 规则、20 条 950PR SIMT 硅片 Bug、13,437 行头文件核验的 `isa_matrix.md`、`FixpipeParamsC310`、MIX 1:2 `Mode 4` 同步、L1 Bank/MTE2 Preload/Scale 合并/FullLoad/K-Tail/MC²/Reduce/Scan/Tail/RegBase 10 套专项指南、五层 API 原语字典、崩溃/运行时排障与 BF16 Cube 舍入误差模型 |
| **DeepSeek 950 算子与 JIT 生态** | `deepseek-ai/DeepGEMM-Ascend`、`FlashMLA`、`DeepEP-Ascend`、`DeepSelect`、`DeepJIT`、`DeepInfer` | 950DT FP8/FP4/FP8×FP4 Dense & MGrouped/KGrouped GEMM（`aiv_zero_empty_groups` 空专家清零）、片上 URMA `Jetty`、FlashMLA Prefill/Decode 与 `--cce-disable-vf-stack-reserved-ubuf` 开满 256 KB UB、KV+Scale 同 token 紧邻排布（FP8 `528 B/tok` / FP4 `288 B/tok`）、EP8 `373–375 GB/s`、EPLB UDMA 热迁移、`DeepJIT` C++20/AICPU 运行时编译 |
| **950DT 推理与补丁实战仓** | `autokernel-sz/autokernel-deepseek-v4.1-flash-4p4d`、`redai-studio/RedRSI-Serve`、`thu-pacman/chitu`、`vllm-project/vllm-ascend` | 28C 950DT 分档补丁、CLOS Layer1 → `1DMESH` Layer0 UBMEM 动态探测、`dcci` UB 缓存失效原语、灵衢 4 路 P2P 4K-token `0.75 ms` vs 共享内存 `22.43 ms`、容器灵衢设备透传清单（`/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}`）、双 4-NPU 域 `unset HCCL_NPU_SOCKET_PORT_RANGE`、跨层复用 GBSA/Paged 元数据（`2.5–3.8×`） |
| **原生 CCE / 官方算子 / DSL / 预训练配方** | `sgl-project/sgl-kernel-npu`、`cann/ops-tensor`（BLAZE）、`cann/ops-transformer`、`cann/catlass` v2.3、`cann/cann-samples`、`cann/cann-recipes-infer`、`cann/cann-recipes-train`、`cann/cann-recipes-docs`、`cann/ops-tilelang`、`tile-ai/tilelang-ascend`、`cann/pypto-gym`、`cann/cann-bench` | `dav-3510` 原生 CCE 与 `507015` 7 步排查、`looplm_dual_bank_sfa`、`situ_mxfp8_quant`、`Compressor`（Cube DMA `0.655` vs AIV `0.154 TB/s` = `4.25×` 实证）、`ops-tensor` BLAZE（`BF16×9` FP32 仿真、GM→L1 PreAllocate）、`ops-transformer` 950 反向单 tile `L0C→UB`、`catlass` Python `@tla.kernel`、`ops-tilelang` MoE TopK 7-VReg 平衡归约树 + `int32` 视图零开销写 `int64` & Split-KV IEEE `-inf` 保护、950 SuperPoD 预训练低精（Block `32×32` MXFP8 `1.2×` vs `all_hif8` `1.3×` vs BF16、MXFP4 QAT 一步融合、ChunkLoss 合并 ReduceScatter） |
| **不可访问项（明确留痕）** | `cann/cannbot-corpus`（`KernelRelay`） | 调研当日 GitCode 返回 HTTP 403 尚未公开代码，仅参考公开文章阐述的方法论，未采信未核验实现 |

## 2. 跨生态数值与归因边界总控
1. **外部公开实测倍率一律标注外部对比基线分母与来源**，不在未做本机同口径单变量实测前直接标为本库 `verified` 通用规律；
2. **热降频测速纪律**：多份真机记录证实 950DT 持续满载存在约 `-13.7%` 稳态降频、950PR 约 `-9.9%`、跨 Session 漂移约 `5%`，本机验收新算子须坚持同进程热身后 `A-B-A-B` 交替测速并同步记录 `npu-smi info -t common` 负载 `curFreq`；
3. **本机已验证项衔接**：`Ascend950DT_9582` 96 GiB 32C/64V 实测（禁 `FRACTAL_NZ` 走 ND、INT8 `1.91×` / MXFP8 `1.96×` / MXFP4 UOS `3.70×`、`npu_bsa` `TND+int8`、`tl.dot_scaled` `BM=128` 竞态、64-AIV 持久化 Triton 小算子融合）已完整沉淀于既有 `cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md`，本轮严禁重复建案或覆盖旧边界。
