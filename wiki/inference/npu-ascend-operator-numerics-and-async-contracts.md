---
title: "Ascend 融合算子的数值合同、真实消费者与异步生命周期边界"
domain: inference
granularity: L3
accelerator: npu
chip: [910b, 910c, 950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio]
hardware: "Ascend 910B系列、910C 与 950 DT（Ascend950DT_9582），已测范围见矩阵"
stack: "Ascend C / Triton-Ascend 3.6.0 / PyTorch 2.10–2.13 / torch_npu / CANN 9.1–9.3.0.P253；各案例独立匹配"
os_env: "Linux aarch64 (910B/910C) / Linux (950 DT)"
status: verified
updated: 2026-12-23
sources:
  - cases/2026-12-11-ascend-operator-fusion-numerics-and-consumer-ablation.md
  - cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
---

# Ascend 融合算子的数值合同、真实消费者与异步生命周期边界

> 适用范围：本页 `verified` 仅限关联案例中已测的单变量/诊断范围，未测形状与跨架构迁移按 `hypothesis` 处理。

## 一句话结论

在Ascend融合中先固定真实消费者、舍入与归约、布局及异步读写完成条件，再与当前最优控制比较；只有完整目标范围的净收益支持采用。

## 适用前提（When to use）

真实量化投影、SwiGLU、Norm、部分RoPE、布局生产者与消费者均可绑定到匹配输入和权重。已知oracle的数值顺序，能区分字节一致、容差和完整媒体质量。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 历史已验范围 | 迁移限制 |
|---|---|---|
| 910B系列 | 单核/真实投影链、非默认流/释放、图布局和部分匹配模型窗口 | 子型号/SDK不同需重查容量、事件与原生归约；不能套用统一UB预算 |
| 910C | 固定GEMM合同及已验模型投影；其他融合需匹配本机记录 | 不能继承910B全部融合精度或性能 |
| 950 (`Ascend950DT_9582`, CANN `9.3.0.P253` + `triton-ascend 3.6.0`) | `npu_swiglu` 权重半区置换、`npu_swiglu_mx_quant`（MXFP8）、`npu_dynamic_mx_quant` 3D scale、`npu_block_sparse_attention` (`TND+int8`)、`tl.dot_scaled` 与 64-AIV 持久化 Triton 融合 | 禁 `FRACTAL_NZ`；`npu_swiglu_mx_quant` 传 MXFP4 UOS 报 ACL `561002`；`npu_bsa` `BNSD` 静默错算 `11.9 dB`；`tl.dot_scaled` `BM=128` 多缓冲致 head 0 静默掉精 `33.0 dB` |
| GPU | 仅作方法参考 | 上游源码/外部报告不授本地资格，适配为hypothesis |

## 核心检查

1. 数值：逐项固定INT32→FP32、通道scale→独立token scale→BF16 RINT；Norm归约、RoPE非FMA路径和透传维度不能由数学等价替代。
2. 消费者：producer的q/scale、列映射、真实权重和第一个消费者一起验；先减少重复量化，再评估更大的融合边界。
3. 生命周期：Ready仅表示可读；另证明读完、Free、下一epoch重写、最后join和close。非默认stream、立即释放、写脏与实际地址复用分别压测。
4. 图与地址：有效行/padding/peer顺序覆盖证明和资源预算分别验；eager、首输入、全轨迹、capture容量和完整模型各自晋级。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益

- **局部组件提速被完整链稀释**：输出转换同步 API 两窗约降时 `57%`，但接入完整 Attention 链后实测 `84.877627 → 84.947133 ms` 近持平（微负，EXP-055）；
- **整网组合收益不可倒推单核归因**：两代表输入 `all/none` 组合配对降时约 `4.55% / 4.36%`，不能分摊为其中单个融合核的独立收益（EXP-176）。

### 负优化与副作用

- **过度融合反慢于既有最优双核**：七节点单核融合虽然数值严格通过，但相对已有两核优化版 device 反慢 **`6.69%`**、同步 wall 反慢 **`9.91%`**（EXP-026）；不得改用更早的未优化原生链作分母领取增量。
- **改 `M` / 全局行位置后局部抽样漏检**：尾部抽样通过仍可能在原生投影的最终字节验收失败（EXP-144/145）；遗漏 DMA 依赖、图复用等待或图捕获容量证明均不可用性能掩盖。
- **Ascend 950 DT CANN 9.3 / Triton-Ascend 3.6 静默数值合同与运行时错误（单变量实证）**：
  - **`tl.dot_scaled` `BM=128, multibuffer=True` 静默多缓冲竞态**：`triton-ascend 3.6.0`（A5 regbase）在 `BM=128` 多缓冲或混用 `dot_scaled + fp8_pv` 时零报错零 NaN 却令 head 0 掉精至 `33.0 dB`（`max_diff=2.105`），必须逐头（含 head 0）对拍并收敛至 `BM=64` + 拆核（恢复 `72.9–82.7 dB`）；
  - **`npu_block_sparse_attention` 布局/掩码合同违约**：传 `bool` 掩码报 `EZ0019`，传 `BNSD` 布局零报错静默错算至 `11.9 dB`；必须严格走 `TND` + `torch.int8`（`sp=0` 达 `109.7 dB`）；
  - **CANN 9.3 量化融合接口边界**：`npu_swiglu` 门控/上投影切分顺序需离线交换权重前后半区；`npu_dynamic_mx_quant` 直接返回 3D `(N, ceil(K/64), 2)` uint8 scale；`npu_swiglu_mx_quant` 仅支持 MXFP8（传 MXFP4 UOS 报 ACL `561002`）。

## 验证方式与观测指标（How to verify）

按实际风险选择完整输出oracle、首个消费者、跨流释放复用、图容量及真实模型；分别报告kernel/Event/API/DiT/媒体端点、实际命中与fallback、峰值及失败。测试覆盖和质量门来自当前合同，历史次数不变成通用强制阈值。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联技术页：[Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子开发](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend NPU SP 量化 All-to-All 流水与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [Ascend 三平台 W8A8 GEMM 布局与分派](npu-ascend-w8a8-gemm-layout-and-dispatch.md) · [Ascend 950 微架构、五层 API/DSL 与排障规范](npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 950 Attention / MoE / Vector 融合与训练反向模式](npu-ascend-950-attention-moe-and-fusion-patterns.md)
- 实证案例：[融合算子数值与消费者消融](../../cases/2026-12-11-ascend-operator-fusion-numerics-and-consumer-ablation.md) · [图捕获、目标布局与异步生命周期分层验收](../../cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md) · [8×Ascend 950 DT 多模态扩散 SP=8 消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md)
- 脱敏证据摘要：[fusion 证据摘要](../../raw/2026-12-11-ascend-fusion-evidence.md) · [graph 证据摘要](../../raw/2026-12-11-ascend-graph-evidence.md)
