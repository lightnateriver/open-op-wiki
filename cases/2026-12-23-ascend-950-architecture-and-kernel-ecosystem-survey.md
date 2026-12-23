---
title: "Ascend 950（A5 / dav-3510）全生态源码与架构规范跨仓审计及算子工程四桶盘点"
domain: inference
granularity: L4
accelerator: npu
chip: [950]
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap]
model_arch: [dense, moe, diffusion, vlm]
hardware: "Ascend 950 全系列（950PR / 950DT / Atlas 350，35 款 SKU：4–36 AIC、AIC:AIV=1:2、1650/1800 MHz、灵衢 2.0）"
stack: "CANN 9.2–9.3 / bisheng (dav-3510) / Ascend C (5-layer) / CANNBot-DSL 0.8.5 / CATLASS v2.3 / ops-tilelang / PyPTO / Triton-Ascend 3.6 / DeepGEMM / FlashMLA / DeepEP / DeepJIT / TorchTitan-NPU"
os_env: "Linux (Ascend 950 容器环境，透传 /dev/ubcore /dev/uburma /dev/ubagg /dev/ummu)"
workload: "面向 LLM/MoE/MLA/DiT 推理与预训练算子开发的跨生态一手源码、白皮书、芯片参数库与真机排障规范全量审计（非新跑本机消融实验）"
outcome: partial
status: hypothesis
updated: 2026-12-23
tags: [950, arch35, dav-3510, cannbot-dsl, ecosystem-survey, ascendc, cce, simt, attention, moe, backward, debugging, no-gain]
sources:
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
---

# Ascend 950（`A5 / dav-3510`）全生态源码与架构规范跨仓审计及算子工程四桶盘点

## 背景与证据边界声明
- **工作性质（诚实归因）**：本轮并非执行新的本机端到端多步消融（本机 8×950 DT SP=8 18 组实测已独立沉淀于 [2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md](2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)），而是面向后续在 Ascend 950 上开发高性能 Attention、MoE、Vector 融合与训练反向算子，对 **2026《昇腾950架构白皮书》PDF、CANN 9.2/9.3 35 款 SKU `.ini` 参数库、华为 CANNBot 53 条 `PRC-*` / 13 条静态检查 / 20 条 SIMT 硅片 Bug 及全网 20+ 开源 950 算子仓**做了一次零跳转一手源码级交叉核验（详见 [raw 证据登记](../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md)）。
- **状态降级契约**：因外部开源仓报告的提速数字与技巧尚未在本机同型号卡做单变量复测，本案例标记 `status: hypothesis`、`outcome: partial`，对应拆解的新增 `wiki/` 技术页统一标记 `status: seed`，仅将权威硬件参数与本机已有实证分层归位到 `wiki/hardware/ascend-950.md`，严禁将外部公开数字冒充本机 `verified` 实测。

## 一、有效保留项（Bucket 1 — Gain / 可复用硬件与算子规律）

| 主题域 | 提炼项（粒度） | 归因与溯源类型 | 核心机制与显式对比基准分母 | 落位状态 |
| :--- | :--- | :--- | :--- | :--- |
| **硬件架构与 SKU 边界** | 35 款 950 SKU 恒定 vs 可变硬件参数表 + 灵衢 2.0 互联特征（Hardware） | `权威架构文档 + CANN .ini` | 恒定 `NpuArch=3510 / AIC-C-310 / 1C2V`、L1 `512 KB` 双 256 KB Bank、L0A/B `64+4 KB`、L0C `256 KB`（2× A2/A3）、UB `256 KB`；可变 `4/8/28/32/36 AIC`、`1650/1800 MHz`、L2 `112–192 MiB`、950PR HiBL 1.0 vs 950DT HiZQ 2.0；外部微基准报灵衢 4 路 P2P 4K-token `0.75 ms`（相对共享内存 `22.43 ms` 快 `29.9×`）、EP8 `373–375 GB/s` | 增量合并至 [ascend-950.md](../wiki/hardware/ascend-950.md) |
| **片上微架构与同步** | L1 双 Bank 分离 + MTE2 Preload/`gather2` + `L0C→UB`/`UB→L1` + MIX 1:2 `Mode 4 (+16)` + 5 层 API 选型（L3） | `官方规范 + 开源源码` | 规避 L1 写优先打断 MTE1/MMAD 与 16-entry MTE2 队列墙（CANN 专项指南报 MTE2 Preload 相对未预载降延迟 `-22%`）；RegBase 4 路 VReg 独立累加打破 FMA 链（`PRC-VF-007` 报相对单路累加 `+51.9%`） | 新增 [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md)（`seed`） |
| **工程接入与图捕契约** | `ascendc_library`+Host 持久 `workspace/tiling` 缓存、`DeepJIT` 与 `ACLGraph` 7 契约（L3/L2） | `工程源码实证（单算子对照）` | Host `FNV-1a(tiling)^ws_size` 复用设备张量消除每步 `~34 µs` 分配/H2D 拷贝（相对每步重分配降 wall time `-36%~-73%`）；锁定 `SetSysWorkspaceForce`、图内零同步及 `TASK_QUEUE_ENABLE != 2` | 同上 |
| **Decode & Attention** | Paged KV+Scale 紧邻排布（`528/288 B`）+ GQA `AlignUp(G×S_q, 16)` 打包 + Split-KV IEEE `-inf` 归约 + 跨层复用元数据（L3） | `开源源码 + 外部公开实测` | 凑满 Cube `M0=16` 避免 `S_q=1` 浪费 `93.75%` 算力；`RedRSI-Serve` 公开实测跨层复用 GBSA/Paged 元数据相对逐层重构提速 `2.5–3.8×`；`FlashMLA` 外部公开报告 950DT Prefill `425 TF`（98.5%）/ Decode `372 TF`（86.1%，均相对其测试机型对应精度理论峰值 `~432 TF`） | 新增 [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md)（`seed`） |
| **高频 Vector 融合** | 6 大持久 AIV Vector 融合卡（RMSNorm+MX / SwiGLU+MX / QK-RMS+Partial-RoPE / MoE TopK 7-VReg / Gated AdaLN / ChunkLoss）（L3） | `本机单核 + 开源源码` | 本机 950DT 64-AIV 连续 3 切片 QK-RMS+Partial-RoPE 单变量提速 `2.29×`（相对非融合基线）；`ops-tilelang` 7-VReg（448 专家）平衡归约树 + `int32` 视图零开销写 `int64`；`ChunkLoss` 将 $K$ 次 ReduceScatter 压为 `1` 次 | 同上 |
| **MoE 反向与低精训练** | `MGrouped`（`Y`/`dX`）+ `KGrouped`（`dW` + 空专家清零）+ Block `32×32` MXFP8 / `all_hif8` 前反向一致 + `dgamma` Two-Stage 规约（L3） | `开源源码 + 公开预训练报告` | 950 SuperPoD 公开报告相对 BF16 预训练基线：Block `32×32` MXFP8 端到端 `1.2×`、`all_hif8` Per-Tensor `1.3×`；Two-Stage 规约消除 `dgamma` 原子冲突并保 bit-exact 确定性 | 同上 |
| **950 专属 Python DSL 加速路径与硬件细粒度纠偏** | `CANNBot-DSL`（v0.8.5，58 份 950 样板）+ UB `8×2` Bank Group / `248+6+2 KiB` / 32 VReg / 表 3-1 仅 Cube 峰值 / 广播 `+32 B` pad / `SSBuffer`（Hardware / L3） | `官方文档 + 开源源码实测` | 针对 950 系列提供免手写裸同步的 Python→Ascend C 加速选项（支持 `L0C→UB`、`RingBuffer` 自动同步、AOT Wheel 与 `SuperKernel+EarlyStart`）；公开对比 `grouped_matmul_finalize_routing` 相对内置 `aclnnGroupedMatmulFinalizeRoutingV3` 几何均值快 `1.23×`（最高 `1.58×`），`fused_linear_cross_entropy` 在 950PR `(512,1024,155648)` 相对分离基线省 `-957.4 µs`（`-33.8%`） | 增量合并至 [ascend-950.md](../wiki/hardware/ascend-950.md) 与 2 篇 950 L3 页 |

## 二、无收益项（Bucket 2 — No-Gain Attempts / 死路与测量陷阱）

| 尝试方向 / 误区 | 结果 | 实测 / 核验变化（显式分母） | 为什么没收益（根因） | 是否已反哺 Wiki / L0 |
| :--- | :--- | :--- | :--- | :--- |
| 遇 `1e-6 ~ 1e-5` BF16 GEMM 误差时尝试纯 Cube 树状累加 / Split-K / 双链修复 | `no-gain` / `failed` | 精度不降反升（Split-K 经 GM 走 HF32 丢 5 位尾数误差更大） | BF16 Cube 硬件 `mmad k=256` 物理拆 `2×128`，硬件舍入下界为 $\sigma \approx 2.6\times 10^{-6}\sqrt{\lceil K/128\rceil}$，应先与官方 `matmul` bit 对拍定性 | [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 窄 M 场景把大权重/长 KV GEMV 整体卸载给 AIV 直接读 GM | `no-gain` / `failed` | `sgl-kernel-npu` `Compressor` 950 实测 AIV 读 GM 仅 `0.154 TB/s` vs Cube DMA `0.655 TB/s`（相对 Cube 慢 **`4.25×`**） | AIV 面向 GM 的内存读通道带宽远低于 Cube MTE2，仅片上已有数据的极窄局部点积适合借空闲 AIV | [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 仅凭 `mte2_ratio ≈ 1.0` 对多轴交错 Reduce（`ARAR...`）强改大块预搬 | `no-gain` / `reverted` | CANN 专项指南实测中等 64 B burst 场景相对原路径反慢 **`28% ~ 10×`**（仅碎读 `R1*dtypeSize ≤ 16 B` 获益） | `mte2_ratio` 高在中等 burst 下会误导，大块预搬引入额外 UB 重排与同步开销 | [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) · [npu-performance-measurement-and-evidence.md](../wiki/system/npu-performance-measurement-and-evidence.md) |
| 跨 Session 或未控热降频直接对比 950 单算子耗时，或拿模拟器 `[SIM_ONLY]` 参数外推真机 | `no-gain`（测量失真） | 多机记录证实 950DT 稳态降频约 **`-13.7%`**、950PR 约 **`-9.9%`**、跨 Session 漂移约 **`~5%`**（相对冷态/首轮基准） | 动态温控频率回落幅度大于常见微优化收益，且 camodel 私有 `l2_size`/周期模型不等同真机硅片；必须同进程热身后 `A-B-A-B` 交替测速并同步录 `curFreq` | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-performance-measurement-and-evidence.md](../wiki/system/npu-performance-measurement-and-evidence.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 纯矩阵乘 Roofline 误用白皮书表 3-1「Cube+Vector 合计峰值」或 `disablepipes` 差值直当搬运纯耗时 | `no-gain`（估算失真） | 32 AIC 档误用合计峰值相对仅 Cube 峰值高估 **BF16/TF32 `+12.5%`、FP8 `+6.2%`、MXFP4 `+3.1%`** | 矩阵乘仅消耗 Cube 算力；且流水存在重叠，屏蔽单流水时间差不能直接等同纯搬运耗时 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-performance-measurement-and-evidence.md](../wiki/system/npu-performance-measurement-and-evidence.md) · [inference-triage.md](../playbooks/inference-triage.md) |

## 三、负优化 / 崩溃 / 硅片 Bug 回滚项（Bucket 3 — Failed & Reverted Pitfalls）

| 踩坑 / 负优化项 | 结果 | 故障表现 / 退化幅度 | 根因与必守修法 | 是否已反哺 Wiki / L0 |
| :--- | :--- | :--- | :--- | :--- |
| L1 静态/动态缓冲超过 `512 KB` 或 MIX 1:2 `Mode 4` 漏发 `id+16` | `failed` | 不报溢出错而是静默全挂，超时报 **`507014` / `507046`** | L1 物理上限 `524,288 B` 越界死锁；MIX 1:2 下 AIC 须同时发 `id` 与 `id+16` 且禁与 `MatmulImpl` 混用 | [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 950 SIMT 指针传参 UB 偏移 `≥ 0x2000 (8192 B)` / SharedMem `>216 KB` / 写 OPP `workspace` | `failed` | 分别触发硬件异常 **`507035`** / **`EE1017`** / **`334`** | 950PR/950 SIMT 硅片硬限制（20 条 SIMT Bug 清单）；严控 UB 偏移与 SharedMem，OPP `workspace` 仅置 0 不写业务数据 | [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) |
| 裸 `<<<>>>` 漏 `SetSysWorkspaceForce` / 误用 `ccec` / `FixpipeParamsC310` 写 FP16/BF16 漏设 `quantPre` | `failed` | 触发 AICore 异常 **`507015`** 或 FixPipe 硬件错 **`169`** | `dav-3510` 必用 `bisheng`，入口必调 `SetSysWorkspaceForce(workspace)`，FP32 L0C 写低精必设 `quantPre` | 同上 |
| 950 容器沿用旧 `/dev/devmm_svm` 漏挂灵衢设备，或 8 卡双 4-NPU 域误设 `HCCL_NPU_SOCKET_PORT_RANGE=auto` | `failed` | 容器初始化报 **`507033 (TsdOpen failed)`** 或 HCCL 建链报 **`EI0006`** | 950 需透传 `/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}` + `IPC_LOCK/SYS_NICE/SYS_RESOURCE`；双域拓扑须 `unset HCCL_NPU_SOCKET_PORT_RANGE` | [ascend-950.md](../wiki/hardware/ascend-950.md) · [host-os-triage.md](../playbooks/host-os-triage.md) |
| 多核对 Norm `dgamma` 直接调 `GM AtomicAdd` / `KGrouped dW` 漏清空专家 / Scan 段长取 2 的幂 | `reverted` / `failed` | `ATOMIC_GM` RTT **`~16,900 cy`** 拥塞雪崩；空专家残留脏梯度污染优化器；Scan 撞 UB Bank 冲突（512 B 周期）实测慢 **`5.5×`** | `dgamma` 改 Two-Stage 确定性规约；`KGrouped` 覆盖写必调 `aiv_zero_empty_groups`；Scan 段长避开 2 的幂 | [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) |
| Split-KV 用有限底 `-1e6` 替代 IEEE `-INFINITY` / FP16 `eps < 6.10e-5` 撞 FTZ / 尾块减法取负 | `failed` | 全掩码行偏移或 `NaN`；单跑 PASS 但 `msprof` 多 launch 炸越界 mismatch | Split-KV 严格用 `-INFINITY` + `isfinite` 保护；Norm `eps` 全程 FP32；尾块按全局 `[start, end)` `clamp` | [npu-ascend-950-attention-moe-and-fusion-patterns.md](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md) · [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) |
| Scalar 跨核写共享 GM 同 64 B Cache Line / 同流水 WAW 重叠漏屏障 / AIV 空半区漏 Ring 握手 / PyPI `cannbot-dsl` 缺 `_comm_native` | `failed` | 整行回写互相覆盖、清零反杀有效数据、跨核 Ring 永久死锁或 MC² 通信导入失败 | 按行对齐配 `dcci`/`dci` 或改用 `load/store_bypass`；同流水重叠写插单流水屏障；AIV 恒遍历完整半区握手；通信融合核须挂 CANN Toolkit 自带 `cannbotdsl` 目录 | [ascend-950.md](../wiki/hardware/ascend-950.md) · [npu-ascend-950-kernel-architecture-and-dsl.md](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [inference-triage.md](../playbooks/inference-triage.md) |

## 四、过滤丢弃的噪音项（Bucket 4 — Dropped Noise，不入库）
1. 本地临时调研抓取脚本、HTML/JSON 中间缓存与浏览器抓取残片；
2. 内部项目工程目录、私有代码仓库代号与私有模型命名（已彻底泛化清洗）；
3. 与已合入的 [950 DT SP=8 多模态消融复盘](2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) 重复的 18 组实测表格（改为双向互链，绝不重复建案）；
4. 不可访问的 403 闭源链接内部实现猜测（仅客观记录 `cann/cannbot-corpus` 当前 403 状态）与外部宣传性无基线倍率口号。

## 提炼的可复用规律与反哺清单
- **硬件档案卡增量更新**：复用既有 [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md)（未新建重复卡、无 `model_arch`，完整保留既有 950 DT 本机实证与 `sources`，分层补齐 35 款 SKU 参数、片上存储、灵衢 2.0、容器设备与热降频口径）；
- **新增 L3 技术页（`status: seed`）**：[Ascend 950 微架构、五层 API 与排障规范](../wiki/inference/npu-ascend-950-kernel-architecture-and-dsl.md)、[Ascend 950 Attention / MoE / Vector 融合与反向模式](../wiki/inference/npu-ascend-950-attention-moe-and-fusion-patterns.md)；
- **既有 System 技术页增量合并**：[昇腾官方生态与 Agent 工具链导览](../wiki/system/npu-ascend-official-ecosystem-and-agent-tooling.md)（就地合并 950 矩阵行、`CANNBot-DSL` 0.8.5 与 20+ 生态仓）、[Ascend 性能测量与工具边界](../wiki/system/npu-performance-measurement-and-evidence.md)（就地合并 950 矩阵行，补热降频、`npusim`、表 3-1 仅 Cube 峰值防高估与 `disablepipes` 流水重叠边界）；
- **L0 排查树与底稿反哺**：[playbooks/inference-triage.md](../playbooks/inference-triage.md)（950 算子崩溃/死锁、BF16 Cube 舍入边界、热降频、AIV 读 GM 墙、表 3-1 Roofline/DCache/WAW 与 `CANNBot-DSL` 入口）、[playbooks/host-os-triage.md](../playbooks/host-os-triage.md)（950 容器灵衢设备透传 `507033` 与双 4-NPU 域 `EI0006`）与 [CANNBot-DSL 0.8.5 调研笔记](../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)。
