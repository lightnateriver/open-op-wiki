---
title: "Ascend 910C 35B-A3B 复合投机解码（DMTP）零同步、MegaMoe 收敛、BF16 融合与四项硬件边界复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: hccs
bottleneck: [launch-bound, comm, compute, memory-bw]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3): 4-Die TP4/EP4 on 320-vCPU ARM64 host & 8-Die TP8 on 192-vCPU ARM64 host"
stack: "vLLM-Ascend (vLLM 65ada0c4) + CANN 9.3.0 + torch_npu 2.x + Triton-Ascend"
os_env: "Linux ARM64 container"
workload: "35B-A3B hybrid GDN/QSA MoE W4A8 with composite DMTP (k=7); 320 TP4 synthetic AL=4.00 + real-weight TP2 L1 parity; 192 TP8 real-weight AL=2.580"
outcome: success
status: verified
updated: 2026-12-18
tags: [ascend-910c, dmtp, speculative-decoding, megamoe, hccl-floor, superkernel, inferparity, analysis-db]
---

# Ascend 910C 35B-A3B 复合投机解码（DMTP）零同步、MegaMoe 收敛与硬件边界复盘

> **跨机同源红线**：本页严格区分 `320-vCPU`（4-Die TP4/EP4 `AL=4.00` 固定接受长度压测与 TP2 真权重 L1 精度门禁）与 `192-vCPU`（8-Die TP8 真权重 `AL=2.580`），所有增减幅均显式标注同机对照基线，严禁跨机混算。

## 1. 核心实证收益（Gain：单变量与联合改动分列）

| 实验项 | 归因级别 | 机台与拓扑 | 对比基线与实测结果 | 机理 |
| :--- | :--- | :--- | :--- | :--- |
| 零同步 DMTP 全栈 + `enable_fused_mc2=3`（`FA3 + SWA_MERGE + REPLICATED_MTP_FC + SKIP_CPU_LENGTH_SYNC + F1 + DENSE_W8A8 + QSA_INDEXER_META`） | 联合改动 | 320 核 TP4/EP4（独享 4 Die，`AL=4.00`） | 相对 Ctrl（`c=1 98.41` / `c=8 r2 651.87 tok/s`）：**`c=1 150.24 tok/s (+52.67%, TPOT 6.656 ms, 26.62 ms/step)`**，**`c=8 r2 896.70 (+37.56%)`**，**`c=8 512-tok 992.33 tok/s (8.062 ms)`**；盈亏平衡门限 $AL^*$ 由 `4.16` 压降至 **`2.74 (-34.1%)`** | 消除草稿步内 `aclrtSynchronizeStream`（`20 -> 0`）、复制小矩阵 `fc_embedding/fc_hidden` 消除 `2×` TP `AllGather`，并收敛至 `MegaMoe` |
| `enable_fused_mc2=3` vs `=0` | 单变量 | 320 核 TP4/EP4（同全栈） | 相对 `mc2=0`（`c=1 144.98` / `c=8 512-tok 911.27`）：**`+3.63% (c=1)` / `+8.89% (c=8 512-tok)`** | 910C 上 `MegaMoe` 显著优于回退常规 MoE（注意 `mc2=3` 在带 `expert_gate` 的共享专家上自动保留独立前向，与 `F1`/`F1-3way` 完全正交） |
| `F1-3way`（MoE `router + shared_gate_up + expert_gate` 合并为单 ND `[528,2048]`）+ `GDN in_proj_qkvz+ba` 单矩阵 `[3088,2048]` NZ + 扩展 `PRETRANS` | 联合改动 + 微基准单变量 | 320 核 TP4/EP4（独享 4 Die） | 单卡 NPUGraph 微基准：`MoE 3-way ND` 较 `router+2way` 省 **`-242 us (M=8) / -279 us (M=64)`**（`5.8/7.4 us` 优于 NZ `6.9/7.8 us`）；`GDN` 单矩阵 `mmNZ` 较 30 层多流 fork-join 省 **`-114 us (M=64)`**；`(2048,128)` pretrans 省 `-50 us`。端到端 `c=1` 刷至 **`151.24 tok/s (+53.68% vs Ctrl, 6.612 ms TPOT)`** | 消除 41 层 `router+shared` 拆分与 30 层 GDN `in_proj_ba` 多流事件同步（`record_event/wait_event`）及 `759 us/step` 瘦矩阵碎片 |
| 真实权重 `InferParity L1 V2.1`（`c=1` 确定性，64 题 `535` decode 步） | 精度门禁 | 320 核 TP2 真权重 `MTP=1` | Stock 自比本征噪声 `mean_top20_kl=0.1530, hi_flips=2/46`；单测 `REPLICATED_MTP_FC`：`0.1134 KL (excess=0.0)`；Wave 65 全栈：`0.1213 KL (excess=0.0)`；Wave 69C 三融合：`0.1420 KL (excess=0.0), top1=93.75%, hi_flips=1/46, 0/0/0`，全部 `gate_pass=true` | 噪声标定 `excess_over_ref_noise` 精准消除真权重 W4A8 本征随机性引起的误报 |
| `FAST_TAIL_META + CLEAN_TAIL_HOTPATH` | 单变量 | 192 核 TP8 真权重（`c=10`, `AL=2.580`） | 相对 192 基线 `297.61 tok/s (24.75 ms)` 提升至 **`314.81 tok/s (23.25 ms, +4.9%..+6.5%)`** | 清理 Tail 热路径 Python 元数据与冗余分支 |

## 2. 无收益 / 负优化 / 失败回滚记录（四要素齐备）

| 尝试 | 结果 | 完整场景与同口径实测对比 | 物理根因与防重踩边界 |
| :--- | :--- | :--- | :--- |
| **`enable_static_kernel=true` + SuperKernel 叠加 DMTP** | `no-gain` / `reverted` | 320 核 TP4/EP4 独享 4 Die，同全栈仅切换 `enable_static_kernel`：`c=1 150.24 -> 145.78 (-2.97%)`、`c=8 r2 896.70 -> 849.47 (-5.27%)`、`c=8 512-tok 992.33 -> 920.84 (-7.20%)`，另增 `+5 min` 冷编译 | `static_kernel.py` 默认注入 `dcci_after_kernel_end=[".*"]`，且 DMTP 图中 `QuantBatchMatmulV3`/`GBSA` 在黑名单、`MegaMoe`/Triton/DFlash2 在 SuperKernel 外部，频繁核间缓存刷盘与图切分反噬收益；**DMTP 场景必须关闭 `enable_static_kernel`**（与非 DMTP 稠密图正收益构成明确场景分界） |
| **小 Batch 下启用 `NATIVE_LOCAL_ARGMAX` 替换全词表 `AllGather`** | `no-gain` / `reverted` | 320 核 TP4 `c=8` 基本持平（`148.73 vs 150.24`）；192 核 TP8 `c=10` 倒退 **`-1.4%..-2.4%`**；320 16 秒 4 卡 HCCL 微基准：`all_gather(f32 [8,2]) = 107.09 us` vs `all_gather(bf16 [8,62080]) = 109.39 us` | **Atlas A3 HCCS 存在 `~107 us` 集合通信延迟地板**：小 batch 下 64 B 与 1 MB 的 `AllGather` 耗时几乎相等，局部 `ArgMax` 多出 1 次二次规约与 `allgatherAicpuKernel`（`257–521 us`）反而变慢；仅在 `B >= 32` 或显存紧缺时启用 |
| **`DECODE_TEXTGR_NZ_PAD=1` 搭配 `MAX_ROWS=16/32` 跑 `M>=64`** | `no-gain` / `reverted` | 320 核 TP4 四点扫描（`0/16/32/64`）：`PAD=0`（原生 CANN）`c=8 512-tok 950.38`（省 `726 MiB/rank`）；`MAX_ROWS=16/32` 在 `M=64` 跌至 `924.39 / 905.23 (-26..-45 tok/s)` | 自定义不透明 op wrapper 在 `M > MAX_ROWS` 时触发额外回退路径开销；192 核 `c=10`（`M=80`）应直接置 `PAD=0` |
| **`enable_fused_mc2=1` 用于 DMTP** | `reverted` | 320 核 TP4/EP4：相对 `mc2=0` 步长增加 **`+3.95 ms/step`** | `mc2=1` 在 DMTP 小批多步模式下调度/同步开销高于收益；应直接选用 `enable_fused_mc2=3` |
| **非零卡槽（`/dev/davinci8..15`，无 `davinci0`）在插件加载期提前 `import` GDN/FLA** | `failed`（已修） | 320 核 dies `8–9` 容器启动 52 s 报错 `DrvMngGetConsoleLogLevel failed (ret=4)` + `triton.get_arch() returned NULL` | 无头 APIServer 尚未初始化 ACL 即触发 `cann_get_soc_name()` 默认探测 `davinci0`；修复为将类补丁延迟至 Worker 权重后处理阶段安装 |
| **以固定阈值（无自噪标定）做真权重 `L1` 精度验收** | `failed`（已修） | 320 核 TP2 真权重 Stock 两次 `c=1` 确定性自比：`mean_top20_kl=0.1530, hi_flips=2/46` | 910C W4A8 + TP 通信浮点归约顺序存在本征微噪，固定阈值必然误杀无损优化；须采用 `excess_over_ref_noise` 双基线标定 |

## 3. Profiling 与自动化体检沉淀（模式 1 直读官方 DB）

- `torch_npu.profiler.analyse()` 在 CANN 9.3.0 容器内已原生产出 `analysis.db`（`StepTraceTime`/`CommAnalyzerTime`/`CommAnalyzerMatrix`）与 `ascend_pytorch_profiler_*.db`（`TASK`/`COMPUTE_TASK_INFO`/`STRING_IDS`）。
- 直接通过只读 SQLite 消费官方 DB 可在 O(1) 内存下完成多卡体检，避免多 GB `trace_view.json` 解析爆内存；跨卡 `CommAnalyzerTime.wait_time` 中**等待时间最小的秩**即为集合通信慢卡（Straggler），可快速定位 TP4/TP8 偶发单卡抖动。
