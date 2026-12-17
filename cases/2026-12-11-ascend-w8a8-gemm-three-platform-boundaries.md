---
title: "Ascend三平台W8A8 GEMM的布局、动态M与整网收益边界"
domain: inference
granularity: L4
accelerator: npu
chip: [910b, 910c]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio]
hardware: "Ascend 910B系列与910C，具体测量平台分别列出，不跨平台授予资格"
stack: "Ascend C / PyTorch 2.10 / torch_npu；GEMM三平台CANN9.1或9.2.1，历史子实验版本不统一"
os_env: "Linux aarch64；未记录的宿主/内核字段保持未知"
workload: "多模态扩散中的量化投影、融合、图与生命周期；具体形状和计时端点见证据摘要"
outcome: partial
status: verified
updated: 2026-12-11
tags: [operator-contract, negative-results, provenance, historical-evidence]
sources:
  - raw/2026-12-11-ascend-gemm-evidence.md
  - raw/2026-12-11-ascend-operator-evidence.json
---

# Ascend三平台W8A8 GEMM的布局、动态M与整网收益边界

## 背景、证据与资格

本案例汇总历史本地实测记录，`verified` 仅覆盖下列已测平台与形状范围，不代表全平台或任意形状通用资格；原始私有源码与完整轨迹未入库，摘要与来源登记哈希见 `raw/`。

## 三平台同窗结果摘要（来自 EXP-318 及其冻结总结）

| 实测平台 | 实际输入投影回放点 | 对冻结V1的API降时范围 | 已完成整网例数 | 完整推理+保存降时范围 |
|---|---:|---:|---:|---:|
| 910B1 | 32 | 2.70%–14.56% | 8 | -0.49%–1.98% |
| 910B3 | 32 | 3.64%–13.17% | 8 | -1.98%–1.39% |
| 910C（实测单机配置） | 28 | 6.49%–15.84% | 7 | 0.23%–2.40% |

正降时表示相对各自匹配V1控制更快，负值表示更慢。92个实际投影回放点与另96个合成尺寸点属于不同输入资格，不能写成完整DiT全部GEMM时长。23/24整网格完成，21格点估计更快，保留2格负收益；最后一格多次中断未完成。每例仅两对AB/BA，微小正值不证明稳定提升。20步、1344×768、24fps、seed42、batch1、SP8/文本TP8及融合配置匹配；冷加载在外，必要的每请求权重准备在内。新结果仅使用同一连续完整八卡组；旧拆奇偶SP8结果不作为当前资格。

## 明确的负例和适用边界

- EXP-257：UP尾块调度三fresh对当时五槽控制降时0.638%，热任务降时0.667%，768MiB冲洗后反慢2.525%；冷热联合门失败，没有进入消费者/模型。冲洗也不等同真实模型缓存轨迹。
- EXP-272：最初按其他架构容量放行的230656B局部缓冲实际越界；实际平台查询UB为196608B。缩至173312B后严格门通过，但仍没有净API增量。
- EXP-308：两平台72M×三进程各11664API相对native均正，对已有最佳却分别出现41/17个负观测，涉及29/10个M。动态输入和权重地址复用已验不等于全形状有新增收益。
- EXP-310：单AIV资源/实际核配比和完整数值通过，2646API仍未过九M通用替换联合门；局部小M正值只提供后续候选线索。
- 额外合并投影缓存约5.39GiB/逻辑设备，属于空间代价；默认仍为冻结V1，未因整理改变。

## 精度、缓存与ABI合同

INT8输入与INT8静态NZ权重做INT32累加，依次FP32通道scale、独立FP32 token scale，再BF16 RINT。M动态，不合并两次乘法，不缓存激活或token scale。静态权重/scale缓存按所有权和内容身份失效；原地修改、适配权重切换或设备迁移前退休并重建。仅固定五类N/K及其已验调用链有资格，不推广到任意N/K或MoE grouped GEMM。910B1/B3使用CANN9.1、torch2.10/torch_npu post4；910C使用CANN9.2.1/post7，各自匹配ABI。重参考offload在H2D完成后进入缓存租约，CPU迁移前退休，必要准备计入完整请求。

局部严格投影门、整网重复性和媒体质量分开：910B1/B3连V1自身最终latent也未逐bit复现；910C七例正式请求的最终latent哈希一致，不能将其转授所有平台。

## 提炼与反哺

- 可复用边界见[对应技术页](../wiki/inference/npu-ascend-w8a8-gemm-layout-and-dispatch.md)，以及旧路线融合 QKV 负例所在的 [Ascend 910B 稠密 INT8-PV 与算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)。
- 按症状选择下一检查项见[推理排障](../playbooks/inference-triage.md)。
- [历史证据摘要](../raw/2026-12-11-ascend-gemm-evidence.md)保留逐项来源编号及未验范围。

## 固定投影族与旧结论的场景分界

| 接口族 | N×K | 本轮回放统计 |
|---|---:|---|
| 合并QKV | 21504×5376 | 纳入92实际输入投影点 |
| 单Q/K/V | 7168×5376 | 直接接口有前阶段资格，本轮92点未单列 |
| FFN up/gate | 28672×5376 | 纳入92实际输入投影点 |
| Attention output | 5376×7168 | 纳入92实际输入投影点 |
| FFN down | 5376×14336 | 纳入92实际输入投影点 |

原库910B3原生QuantBatchMatmulV3路线合并QKV的负例保持有效。本批自定义NZ GEMM、静态合并权重、遍历和分派是不同实现组合，以各自V1/nativeNZ和实际M作对照；不据新的API正值否定旧路线。合并权重本身的整网贡献未在本次组合中单独拆测，不升格为单项通用收益。
