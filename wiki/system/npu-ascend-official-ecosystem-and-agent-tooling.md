---
title: "昇腾 CANN 官方推理配方、Profiling 工具链与 Agent Skills 生态导览"
domain: system
granularity: L2
accelerator: npu
chip: [910b, 910c, 950]
interconnect: [hccs, roce, any]
bottleneck: [compute, memory-bw, launch-bound, comm]
model_arch: any
hardware: "Ascend 910B / 910C (Atlas A3) / 950 系列 NPU"
stack: "CANN / MindStudio (msprof) / vLLM-Ascend / CANNBot Ecosystem"
status: seed
updated: 2026-12-23
tags: [ascend, cann, msprof, cann-recipes-infer, cann-recipes-train, awesome-ascend-skills, cannbot, cannbot-dsl, deepgemm, flashmla, ops-tilelang, catlass, ecosystem]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md
  - raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md
---

# 昇腾 CANN 官方推理配方、Profiling 工具链与 Agent Skills 生态导览

## 一句话结论
> 梳理昇腾 NPU（`910b / 910c / 950`）官方推理配方库、性能剖析工具 `msprof` 与 CANNBot/Agent Skills 开源仓群的定位分工；可用于检索算子/推理调优起点与采集 Trace，但任何外部配方/技能建议迁入具体机型前，仍须按本库 `cases/` 单变量/Profiler 口径实测定界。

## 适用前提（When to use）
- **适用场景**：在昇腾 NPU 上开展新模型推理适配、Ascend C/PyPTO/Triton 算子开发、多流重叠调优或 `msprof` 瓶颈诊断，需要快速对接官方样例、评测基准与 Agent Skills 时。
- **生态仓库分工总览**：

| 组件 / 仓库 | 托管地址 | 核心定位与用途 |
| :--- | :--- | :--- |
| **`cann-recipes-infer`** | `https://gitcode.com/cann/cann-recipes-infer` | CANN 官方大模型与多模态推理优化配方库（TP/PP、KVCache、量化与多流加速样例） |
| **`awesome-ascend-skills`** | `https://github.com/ascend-ai-coding/awesome-ascend-skills` | 昇腾开发经验与调优方法论的 Agent Skills 聚合分发仓（面向各类编程 Agent） |
| **`Ascend/msprof`** | `https://gitcode.com/Ascend/msprof` | MindStudio 核心性能数据采集与离线解析工具（`msprof` CLI，配合 `msprof-analyze` / `torch_npu.profiler` 定位 AI Core、HCCL 与 Host 同步瓶颈） |
| **`cannbot-skills`** | `https://gitcode.com/cann/cannbot-skills` | CANNBot 可复用技能模块（涵盖 Ascend C / PyPTO / TileLang / Triton 算子开发、图模式与多流推理优化等） |
| **`cannbot`** | `https://gitcode.com/cann/cannbot` | CANNBot 主应用与插件编排入口，对接主流 AI 编码客户端 |
| **`cannbot-knowledge`** | `https://gitcode.com/cann/cannbot-knowledge` | CANN 全领域只读结构化知识底座（OKF 风格 Markdown 卡片，Ascend C/Triton API 语义与排错指南） |
| **`cannbot-dsl`** | `https://gitcode.com/cann/cannbot-dsl` | **Ascend 950PR/950DT 专属 Python→Ascend C 算子 DSL 加速选项**（v0.8.5，CANN 9.3.0 随附 / `pip install cannbot-dsl`）：公开仓含 `npu_3510` 完整文档站、58 个 950 生产算子源码（全量化 MXFP8/FP8/HiF8 FA、块稀疏、稀疏 MLA 正反向、GMMFR、MegaMoE/MoonEP、FusedLinearCE）、pytest 测试集与 AOT Wheel 打包工具 |
| **`cann-bench`** | `https://gitcode.com/cann/cann-bench` | 算子生成与优化评测基准体系（Benchmark Harness 与真实 NPU 硬件合规约束） |
| **`cannbot-sentry`** | `https://gitcode.com/cann/cannbot-sentry` | Agent 工作流执行的可观测性监控、质量审计与评测组件 |
| **`asc-devkit` / `ops-tensor`（BLAZE）/ `ops-transformer` / `catlass` v2.3 / `cann-samples`** | `https://gitcode.com/cann/{asc-devkit,ops-tensor,ops-transformer,catlass,cann-samples}` | CANN 9.x 官方底层算子与模板仓群：`asc-devkit` 含五层 Ascend C API、`ops-tensor`（BLAZE）专攻 950 Cube/GMM/MX、`ops-transformer` 含 950 反向 `L0C→UB`、`catlass` Python `@tla.kernel`、`cann-samples` 含 4 篇 950 调优教程 |
| **`ops-tilelang` / `tilelang-ascend` / `pypto-gym`** | `https://gitcode.com/cann/{ops-tilelang,pypto-gym}` · `https://github.com/tile-ai/tilelang-ascend` | 新一代 950 高性能算子 DSL（`ops-tilelang` 需 CANN `≥9.3.0`，含 MoE TopK 7-VReg 与 Sparse MLA；`pypto-gym` Pro 覆盖 950PR/DT） |
| **`DeepGEMM-Ascend` / `FlashMLA` / `DeepEP-Ascend` / `DeepSelect` / `DeepJIT` / `DeepInfer`** | `https://github.com/deepseek-ai/{DeepGEMM-Ascend,FlashMLA,DeepEP-Ascend,DeepSelect,DeepJIT,DeepInfer}` | 950DT 生产级 FP8/FP4 GEMM/MegaMoE/URMA `Jetty`、稀疏 MLA、EP All-to-All、TopK、C++20/AICPU 运行时 JIT 与大规模推理实现 |
| **`sgl-kernel-npu` / `AutoKernel 4P+4D` / `RedRSI-Serve` / `chitu` / `cann-recipes-train`** | GitHub 社区与 `gitcode.com/cann/cann-recipes-train` | `dav-3510` 原生 CCE 与 `507015` 排查指南、28C 950DT 补丁与灵衢 `1DMESH` 微基准、16×950DT 推理优化补丁、950 容器透传清单及 950 SuperPoD 低精预训练配方 |

## 多硬件与平台适配矩阵（Hardware Matrix）

| 平台 / 芯片 | 对应工具链与配方用法 | 实证状态 | 典型作用与边界 | 平台特有坑点 |
| :--- | :--- | :--- | :--- | :--- |
| Ascend NPU (`910b`) | `msprof` + `cann-recipes-infer` + Ascend C 算子开发经验 | `verified`（`msprof` 实测路径） | 结合 `msprof` 跨卡时间轴与 PMU 定位稠密屋顶线与 `L0C`/UB 流水线问题 | 910B 专属标志（如 `DECODE_ONLY_MC2=1`）不可盲迁 910C A3 |
| Ascend NPU (`910c` Atlas A3) | `torch_npu.profiler` / `msprof` 短窗口（如 `prof-r1`、`prof-r3`）+ `cann-recipes-infer` 参考对照 | `verified`（Profiler 实测路径） | `prof-r3` 清晰验证 `S6` 将稳态 Decode `WAIT%` 由 `66.7%` 压至 `3.35%`（`MegaMoe 40.29%`、`SuperKernel 22.52%`） | A3 与 A2 在 `HCCL_OP_EXPANSION_MODE`、MC2 通信与 `W8A8_NZ` 矩阵拐点上存在显著代际差异 |
| Ascend NPU (`950`) | **`cannbot-dsl`（v0.8.5，950 专属 Python→Ascend C 算子加速选项，含 58 份生产样板）** / `cann-bench`（Season 2 60 算子）/ `cannbot-skills`（53 条 `PRC-*` + 20 条 SIMT Bug）/ `asc-devkit` / `ops-tensor`（BLAZE）/ `catlass` v2.3 / `ops-tilelang` / `DeepGEMM` / `FlashMLA` / `sgl-kernel-npu` / `npusim` / `recipes.vllm.ai` `a5_*` 预设 | `seed`（外部生态一手源码核验；本机已验项见 [ascend-950.md](../hardware/ascend-950.md)） | 覆盖 `dav-3510` 5 层 API、`L0C→UB`/`UB→L1`、SIMD+SIMT 混编、AICPU、UBMEM/URMA、`SuperKernel+EarlyStart`、MXFP8/HiF8/MXFP4 与 `W4A8-MXFP` 参考配置 | 外部生态倍率迁入本机须控热降频（950DT `-13.7%`）做同口径单变量复测；PyPI `cannbot-dsl` wheel 缺 `_comm_native`/`libaiv_comm`（通信核须挂 Toolkit 目录）；`cann/cannbot-corpus`（`KernelRelay`）调研时返回 HTTP 403 暂未开源；`pyasc` 尚未支持 950 |

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益与误用边界（No-Gain / Pitfalls）
- **跨代直接照搬配方或技能结论**：`cann-recipes-infer` 或社区技能中针对 A2（`910b`）的有效策略（如 `DECODE_ONLY_MC2=1`）在 Atlas A3（`910c`）上会直接产生负优化；同理，小矩阵 `2–25 MB` 稠密 `W8A8_NZ` 在 `910c` 上比 BF16 ND 慢 `1.12x–3.00x`，不能因官方支持某量化格式就全网套用。关联实证：[910C Round 5 复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md)。
- **用长期全量 `msprof` 或带污染窗口评估稳态吞吐**：全量抓包会显著放大 Host/设备开销；且 Dual-DP 下若预热并发不足（`< max(C, dp_size*4)`），会采入单次 `11.1 s` `ArgSort` 冷启动尖刺，必须先全并发预热再抓稳态短窗口（参见 `probes/inference-profile-checklist.md`）。

## 关键配置与落地要点
1. **研究与开发闭环**：先用 `msprof` / `torch_npu.profiler` 抓稳态短窗口定性瓶颈（如区分 `WAIT%` vs `MegaMoe`/HCCL 占比），再检索 `cann-recipes-infer` / `cannbot-knowledge` 获取对应优化范式，最后通过 `cann-bench` 或同卡单变量 A/B 验收。
2. **与 `open-op-wiki` 门禁协同**：外部生态提取的技巧在未经本库目标芯片同口径单变量或 Profiler 实证前，一律记为 `seed` / `hypothesis`。

## 验证方式与观测指标（How to verify）
- **必看指标**：`msprof` / `torch_npu.profiler` 中的 Device `WAIT%`、AI Core Cube/Vector 利用率、HCCL 非重叠墙钟占比及 Host API 下发间隙。

## 实证案例与关联条目
- 关联硬件卡：[Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联测量与算子页：[Ascend 性能测量、工具边界与重叠诊断反例](npu-performance-measurement-and-evidence.md) · [Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子开发](../inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 950 微架构、五层 API 与排障规范](../inference/npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 950 Attention / MoE / Vector 融合与训练反向模式](../inference/npu-ascend-950-attention-moe-and-fusion-patterns.md)
- 正向与边界实证：[910C Round 1–4 消融复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md) · [910C Round 5 消融复盘](../../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-r5-hybrid-opt.md) · [Ascend 950 全生态调研与四桶盘点](../../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md) · [调研证据登记](../../raw/2026-12-23-inference-ascend950-ecosystem-and-kernel-survey.md) · [CANNBot-DSL 0.8.5 调研笔记](../../raw/2026-12-23-inference-ascend950-cannbot-dsl-notes.md)
