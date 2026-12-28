---
title: "Ascend 950（dav-3510）算子微架构、五层 API/DSL 选型、编译接入与排障规范"
domain: inference
granularity: L3
accelerator: npu
chip: [950]
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, launch-bound, memory-cap]
model_arch: any
hardware: "Ascend 950 系列（950PR / 950DT / Atlas 350，NpuArch=3510 / AIC-C-310，4–36 AIC，AIC:AIV=1:2）"
stack: "CANN 9.2–9.3 / bisheng (--npu-arch=dav-3510) / Ascend C (5-layer API) / CANNBot-DSL 0.8.5 / CATLASS v2.3 / TileLang-Ascend / Triton-Ascend 3.6 / PyPTO / DeepJIT"
os_env: "Linux (Ascend 950 容器，需透传 /dev/ubcore /dev/uburma /dev/ubagg /dev/ummu)"
status: seed
updated: 2026-12-28
tags: [950, arch35, dav-3510, ascendc, cannbot-dsl, cce, simt, regbase, fixpipe, mte2, aclgraph, deepjit, debugging, prc-rules]
sources:
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
---

# Ascend 950（`dav-3510`）算子微架构、五层 API/DSL 选型、编译接入与排障规范

> **证据与适用说明**：本页综合 2026《昇腾950架构白皮书》、CANN 9.2/9.3 芯片参数库、CANNBot 53 条 `PRC-*` 评审规范与 20+ 公开 950 算子仓的一手源码沉淀（`status: seed`）；具体到本机 SKU 的算子提速倍率须通过单变量微基准与 `msprof` 复测后升格 `verified`。

## 一句话结论
> 在 Ascend 950（`NpuArch=3510`、`AIC-C-310`、`AIC:AIV=1:2`）上编写高性能自定义算子，必须围绕 **512 KB 双 Bank L1 分离、256 KB L0C + `L0C→UB`/`UB→L1` 直通、256 B VReg 双发 RegBase 与原生 SIMT 32 线程 Warp** 选对五层 API/DSL，并以运行时核数查询（禁硬编码）、`Mode 4 (+16)` 跨核同步、Host 持久 `workspace/tiling` 缓存、`ACLGraph` 7 契约与错误码/精度分级诊断兜底。

## 适用前提（When to use）
- **主导瓶颈**：通用框架/内置 `aclnn` 算子缺失或无法打通片上直通（如 `triton-ascend 3.6.0` 在 Cube↔Vector 交界处被迫经 GM workspace 落盘导致 Attention 相对 CANN 闭源 BF16 SDPA（`12.64 ms`）反慢 `+19.4%..+78.4%`），需在 Ascend 950 上自研融合核或底层排障时——**除裸写 `Ascend C / CCE` 外，针对 950PR/950DT 可优先将 `CANNBot-DSL`（`cannbot-dsl 0.8.5`，CANN 9.3.0 随附）作为 Python→Ascend C 算子加速选项**（配合 `CATLASS` / `ops-tilelang` / `PyPTO` 选型）。
- **生效前置条件**：使用 `bisheng --npu-arch=dav-3510`（非旧 `ccec`）及 CANN 9.2/9.3 工具链；容器已挂载灵衢设备（`/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}`，无 `/dev/devmm_svm`）；Kernel 严禁硬编码核数（须经 `PlatformAscendC::GetCoreNumAic()/GetCoreNumAiv()` 或 `cbd.get_platform_info()` 动态获取）。

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 核心微架构与编程栈差异 | 实证状态 | 关键性能机制 / 拐点 | 平台特有坑点 / 无收益边界 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend 950 (`950`, `dav-3510` / `AIC-C-310`) | 恒定 `1C2V`、`L1 512 KB`（双 256 KB Bank）、`L0C 256 KB`（2× 前代）、`UB 256 KiB`（8×2 Bank Group，SIMD 默认 `248 KiB` / SIMT `216 KiB`，`--cce-disable-vf-stack-reserved-ubuf` 开满）；新增 `L0C→UB`、`UB→L1`、RegBase 双发与原生 SIMT（32 线程 Warp） | `seed`（架构/API 来自官方规范与开源源码；本机已验部分见 [ascend-950.md](../hardware/ascend-950.md)） | L1 双 Bank 消写打断；MTE2 Preload（公开报相对未预载基线降延迟 `-22%`）+ `gather2` 破 16-entry DMA 队列墙；Host `workspace+tiling` 持久缓存消 `~34 µs/call` 下发开销（相对每步重分配+H2D 拷贝降 wall `-36%~-73%`）；RegBase 4 路 VReg 累加（`PRC-VF-007` 相对单路累加 `+51.9%`） | `#if __CCE_AICORE__ == 310` 在 950 为真（切勿误判 310P！）；**L1 超 `512 KB` 不报溢出而是静默挂死 `507014`**；SIMT UB 偏移 `≥8192 B` 报 `507035`；C API 事件 ID 禁 `6/7`；`triton-ascend 3.6` Cube↔Vector 经 GM 落盘 |
| Ascend 910B / 910C (`910b`, `910c`) | `128 KB L0C`、`192 KB UB`、无原生 SIMT 与 `UB→L1` 直通、依赖 `FRACTAL_NZ` 权重与旧 `Fixpipe` 接口 | `verified`（见既有 910B/910C 算子页） | 见 [910B INT8-PV 与 Ascend C](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) | 910B/910C 的 `FRACTAL_NZ` 重排、固定 `20/40` 核分块、旧 `ccec`/`__cce_set_flag` 与 `128 KB L0C` 约束不可盲迁 950 |
| NVIDIA GPU (`5090 / h100` 等) | CUDA SIMT + Tensor Core + Shared Memory / TMA | `hypothesis`（跨平台对照） | SIMT 线程级自由访问无需区分 1C2V 显式 DMA 流水线 | 不可把 GPU 线程级随机访存直接照搬到 950 Vector（须归类为 SIMT 或改连续大 burst + UB 复用） |

## 关键架构机制与落地要点

### 1. Ascend C 五层 API 与 DSL 选型边界（`asc-devkit` 9.x）
| 层级 / DSL | 入口与抽象 | 950 适用场景 | 严禁越界 / 混用约束 |
| :--- | :--- | :--- | :--- |
| **Basic API** | `AscendC::` + `TPipe`/`TQue` | 通用算子、原型与标准 Custom OPP | `TPipe` 须在入口函数外置（`PRC-SCA-008`）；高密度融合开销偏大 |
| **Tensor API** | `asc::te::`（旧 `AscendC::Te` 已淘汰） | 高性能可移植 Cube/Matmul/GMM（BLAZE 底座） | 禁直接 `#include impl/`；`make_mem_ptr` 偏移单位是**字节** |
| **Reg / MicroAPI** | `AscendC::Reg::`（`__VEC_SCOPE__`） | **950 独占**高密度双发 Vector 融合链（≥3 算子必用） | 保持 4 路独立 VReg 累加器打破 10-cy FMA 链 |
| **SIMD C / 原生 CCE** | `asc_*` / `bisheng` 内建指令 | 极致性能压榨（FlashMLA / DeepGEMM / SFA） | 入口必 `asc_init()`，事件 ID 仅用 `0~5`（禁 `6/7`），禁旧 `__cce_set_flag` |
| **SIMT API** | `AscendC::Simt::`（≤2048 线程/核） | **950 独占**离散小包 Gather/Scatter/Histogram/强分支 | `SyncAll<true>()` 不序列化 SIMT VF；禁写 OPP `workspace`（报 `334`）；SharedMem `≤221,184 B`（超报 `EE1017`） |
| **高层 DSL（950 加速选项）** | **`CANNBot-DSL`（`cannbot-dsl 0.8.5`，950PR/DT 专属）** / `CATLASS` Python `@tla.kernel` / `ops-tilelang` / `PyPTO` Pro / `Triton-Ascend 3.6` | **针对 950 写 Cube+Vector/通信/SIMT 融合核，可选 `CANNBot-DSL` 用 Python 直编 Ascend C**（原生打通 `L0C→UB`/`UB→L1`、`Buffer`/`RingBuffer` 自动同步、SIMD+SIMT 混编、AICPU、UBMEM/URMA/RoCE、`SuperKernel+EarlyStart`、`npugraph_ex` 入图与 AOT Wheel，仓内含 58 份 950 样板）；纯 Vector 小核可用 Triton | `CANNBot-DSL` 仅支持 950 + CANN `≥9.2.0`（PyPI wheel 缺 `_comm_native`/`libaiv_comm`，跑通信融合核须挂 Toolkit 目录）；自动同步不覆盖 GM workspace/手动重叠地址/单流水 WAW/VF 内重叠 UB（`vmem_bar`）；`triton-ascend 3.6` Cube↔Vector 必经 GM 中转；`ops-tilelang` 需 CANN `≥9.3.0` |

### 2. 核心片上机制与同步红线
- **L1 双 Bank 分离、UB 冲突与单流水/DCache 铁律**：
  - 512 KB L1 拆为 `[0, 256 KB)` 与 `[256 KB, 512 KB)` 两独立 Bank（1R 2W，写优先会打断 MTE1/MMAD），Ping/Pong 必须分 Bank 排布；MTE2 队列仅 16 entries，用 `gather2`/大 burst 合并发射，并按 `PRC-MEM-001` 将只读权重常驻 UB；
  - UB 按 8 Bank Groups × 2 Banks 32 B 交织（同组禁双写 `2W`），连续广播加载 `1024 B` 系数表须每份副本末尾 pad **`+32 B`** 打散至组 0/1/2/3；同一流水连续写重叠区（WAW，如 MTE2 清零后局部写入）必插单流水屏障；Scalar 跨核共享 GM 禁跨核写同一 64 B Cache Line（整行回写互覆），须按行对齐配 `dcci`/`dci` 或用 `load_bypass`/`store_bypass`。
- **MIX 1:2（AIC:AIV）跨核同步与 `FixpipeParamsC310`**：
  - AIC 通知其绑定的 2 个 AIV 子核须用 **`CrossCoreSetFlag<4, PIPE>(id)` 且同时发 `id` 与 `id+16`**（严禁 `MODE=2` 替代或漏发 `+16`，严禁混用 `MatmulImpl` 自动同步与手动 `CrossCoreSetFlag`）；跨核 `L0C→UB` Ring 交接时，**AIV 即使空半区也须遍历完整半区完成消费握手，否则死锁**；同 Block 少量标量传递可用片上 **`SSBuffer`**；
  - `FixpipeParamsC310` 从 FP32 L0C 写 `half`/`bfloat16_t` 必须显式设置 `quantPre = F322F16/F322BF16`（否则硬件报 **`169`**）；`dstStride` 单位为**元素数**；开 `dualDstCtl=1` 禁 quant/relu 且多 tile M 偏移须 `>> 1`。
- **工程接入、`CANNBot-DSL` / `DeepJIT` 与 `ACLGraph` 捕图 7 条硬契约**：
  1. 选 `CANNBot-DSL` 时可用 `cbd.aot.build` 打预编译 wheel（`CANNBOTDSL_BINARY_MODE=require`）、`CANNBOTDSL_DUMP_ASCENDC=1` 导出 `.asc` 源码、`debug_options={"disablepipes": "mte2"}` 做硬件流水消融（注意流水重叠不可直减耗时），并配 `superkernel={"enabled": True, "early_start": True}` + `npugraph_ex`（纯 SIMT 与 AI CPU 不参与 SuperKernel）；选原生 C++ 时用 `ascendc_library` + `pybind11` 或 `DeepJIT`（`bisheng + ld.lld -m aicorelinux`，支持 AICPU 核与 `DJ_JIT_DUMP_ASM=1`）；裸 `<<<>>>` 启动且用 `GetUserWorkspace` 时设备入口首行必调 **`AscendC::SetSysWorkspaceForce(workspace)`**（否则 `507015`）；`TORCH_LIBRARY` 64 位整数 schema 必写 `int`（禁写 `int64`）。
  2. Host 侧以 `FNV-1a(tiling_bytes) ^ ws_size`（多流须混入 stream 句柄）缓存持久 `workspace + tiling_dev` 设备张量，消除每步 `~34 µs` 分配/H2D 拷贝。
  3. **进 `ACLGraph`/`NPUGraph` 7 契约**：捕图前完成预编译预加载；图内零 `.item()`/`.cpu()`/流同步；固定已预热的 `workspace`/`tiling_dev` 设备地址且图内禁改入参与 Tiling 内容；注册 `@torch.library.register_fake`；图内 `torch.autocast(..., cache_enabled=False)`；**禁同时设 `TASK_QUEUE_ENABLE=2` 或 `ASCEND_LAUNCH_BLOCKING=1`**。

### 3. 崩溃 / 死锁 / 掉精法医级速查与精度分级模型
- **高频错误码第一嫌疑**：`507035`（UB 非 32B 对齐 / `DataCopyPad` pad `>32 B` / SIMT pointer-passed UB 偏移 `≥8192 B` / UB 溢出）；`507015`（漏 `SetSysWorkspaceForce` / 误用 `ccec` / BF16 `BN=256` 占 `64 KB` 爆 L0B DB 单槽 `32 KB` / `copy_*_align_v2` 步长反序 / `LoopLM` FP8 scale 未 32B 对齐）；`507014/507046`（**L1 `>512 KB` 静默挂死** / MIX 1:2 `Mode 4` 漏 `+16` / AIV 空半区漏 Ring 握手 / `SyncAll` 传入 `blockDim > num_aic` / `Alloc/Free` 或 `EnQue/DeQue` 不配对）；`169`（`Fixpipe` 漏 `quantPre` 或 `dualDstCtl != 0` 与 `quantPre != NoQuant` 冲突）；**`330`**（`ccec 9.3` 大 `__simd_vf__` W-reg 溢出静默生成非法指令 `02000586 <unknown>`，拆精简双 VF + 尾块掩码外提）；`334`（SIMT 写 OPP `workspace`）；`EE1017`（SIMT SharedMem `>216 KB`）；`EZ1001`（SIMT VF 调非内联外部函数或自定义 OPP 晚于 CANN 快照加载）；`107000`（`dynUBufSize > 248 KB`）；`CANNBot-DSL` 专属诊断码 `EZ6xxx`（`EZ6204` 片上溢出、`EZ6401` 缺预编译产物、`EZ6502` 设备/通信异常）。
- **抓虫工具链**：`ASCEND_SLOG_PRINT_TO_STDOUT=1` 抓 `plog` 异常 PC → `tool-npu-objdump` 反汇编定位崩溃指令；每次编译含大 `__simd_vf__` 的 950 核后必跑 **`llvm-objdump -d device.o | grep -c "<unknown>"` 验 `0`** 防 `ccec 9.3` `02000586`（`errcode 330`）；`mssanitizer --tool=memcheck`（编译加 `-g`，独立 ACL demo 绕开 PyTorch 内存池漏报）；A5 支持 **L1 `DumpTensor`** 与 `__simd_vf__` 内 `printf`/`reg dump`；SIMT 编译加 `--cce-res-usage` 确认 `spill == 0` 且 `nm -C kernel.o | grep -c simt_` 非零；`npusim` 替代旧 `msopprof simulator`。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益与死路场景（No-Gain）
- **遇 `1e-6 ~ 1e-5` 误差时死磕纯 Cube 改造（三大死路）**：BF16 Cube 硬件误差遵循 $\sigma \approx 2.6\times 10^{-6}\sqrt{\lceil K/128\rceil}$（硬件 `mmad k=256` 物理拆 `2×128`）。① L0C 树状累加受单 tile 限制；② Split-K 经 GM 走 HF32 丢 5 位尾数误差更大；③ 拆双链不降 $\sigma$。此类误差须先与 `torch_npu` 官方 `matmul` bit 对拍定性，仅 `1e-1 ~ 1e1` 量级才属实现 Bug（同步/偏移/静态 UB>192K/布局）。
- **在 `triton-ascend 3.6.0` 上强写 Cube+Vector 融合 Attention 追速度**：受限于当前编译器在 Cube↔Vector 间强制走 GM workspace 中转，精度可近无损但相对 CANN 闭源 BF16 SDPA（`12.64 ms`）实测反慢 `+19.4%..+78.4%`（见 [950 DT 消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)），应转 **CANNBot-DSL** / Ascend C / CCE / CATLASS `Fixpipe→UB` 直通。

### 负优化与硅片/编译坑点（Regression / Pitfalls）
- **20 条 950 SIMT 高危硅片坑（节选红线）**：SIMT 指针传参 UB 偏移 `≥ 0x2000 (8192 B)` 崩 `507035`；非 `fp32/int64` `__ubuf__` 配 `asc_syncthreads()` 异常；`grid ≥ 65536` 或 `dim3(0)` 崩；自定义 OPP 重装未清 `dist/*.run` 与 vendor 旧 `.o` 导致哈希跳过“改代码零效果”（须 `md5sum` 核验）。
- **尾块减法取负隐蔽越界 & Scan/Reduce Bank 冲突**：尾块长度严禁用无 `CeilDiv` 保证的 `upper - (n-1)*former` 反推（易取负越界写相邻 GM，单跑 PASS 但 `msprof` 多 launch 炸 mismatch），须按全局 `[start, end)` 做 `clamp`；Scan/Reduce 段长取 2 的幂撞 UB Bank 冲突（512 B / Bank Group 周期）相对非 2 的幂安全段长实测慢 **`5.5×`**；FP16 `eps < 6.10e-5` 撞 Subnormal FTZ 被硬件冲零致 `NaN`（须升 FP32 计算）。
- **Scalar DCache 同行覆写、同流水 WAW 与 AIV 空半区 Ring 死锁**：跨核经 Scalar DCache 写同一 64 B Cache Line 不同字节会因整行回写静默互覆（须按行对齐配 `dcci`/`dci` 或改 `load_bypass`/`store_bypass`）；同流水重叠写（如 MTE2 清零后局部写入）漏单流水屏障会清零反杀有效数据；MIX 1:2 `L0C→UB` 跨核 Ring 下 AIV 跳过空半区握手直接永久死锁。
- **`CANNBot-DSL` 适用边界与同步盲区**：仅支持 Ascend 950 + CANN `≥9.2.0`；PyPI wheel 缺 `_comm_native`/`libaiv_comm`（通信融合核须挂 CANN Toolkit 目录）；`Buffer`/`RingBuffer` 自动同步**不覆盖** GM workspace、手动重叠地址、特殊寄存器、同流水 WAW 及 VF 内重叠 UB（`vmem_bar`）；纯 SIMT 与 AI CPU 不参与 `SuperKernel` 融合；`disablepipes` 屏蔽单流水差值因重叠不可直当搬运纯耗时。
- **本机 950 DT Ascend C 编译与 L0B/Fixpipe 硬坑（单变量实证）**：大 `__simd_vf__` 触发 `ccec 9.3` W-reg 溢出静默生成非法指令 `02000586 <unknown>`（运行报 `errcode 330`，须拆精简双 VF + 外提尾块掩码并经 `llvm-objdump` 门禁验 `0`）；BF16 `BN=256` 占 `64 KB` 超 L0B DB 单槽 `32 KB` 报 `507015`（8-bit 才可用 `BN=256`）；Fixpipe `dualDstCtl != 0` 禁开 `quantPre != NoQuant`（`169`），且拆 2 次 `QF322F32_PRE` 串行发 FP32 反慢 **`+2.93 ms`**（见 [2026-12-28 实权全栈复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)）。

## 验证方式与观测指标（How to verify）
- **静态门禁**：过 CANNBot `ascendc_static_check.py` 13 规则与 `PRC-*` 检查，核验 `--cce-res-usage` `spill == 0`、`VLOOP` 硬件循环未退化为 `RV_SJUMPI` 软循环、L1 静态总占用 `≤ 512 KB`。
- **动态验证**：独立 ACL demo 跑 `mssanitizer --tool=memcheck` 零越界；Demo 链路与 `torch_npu` 链路输出 bit-exact 一致；同进程热身后 `A-B-A-B` 交替测速并同步核验 `msprof PipeUtilization` 与 `curFreq`。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联技术页：[Ascend 950 Attention / MoE / Vector 融合与反向模式](npu-ascend-950-attention-moe-and-fusion-patterns.md) · [Ascend 融合算子数值合同与生命周期](npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md) · [昇腾官方生态与 Agent 工具链导览](../system/npu-ascend-official-ecosystem-and-agent-tooling.md)
- 关联案例与溯源：[8×950 DT 实权全栈优化与 Ascend C M1–M6 Attention 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) · [Ascend 950 全生态调研与四桶盘点](../../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md) · [8×950 DT SP=8 多模态消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [调研证据登记](../../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md) · [CANNBot-DSL 0.8.5 调研笔记](../../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)
