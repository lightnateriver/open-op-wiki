---
title: "Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界"
domain: inference
granularity: L3
accelerator: npu
chip: [910b, 910c]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, audio]
hardware: "Ascend 910B系列与910C，已测范围见矩阵"
stack: "Ascend C / PyTorch 2.10 / torch_npu / CANN9.1或9.2.1；各案例独立匹配"
os_env: "Linux aarch64"
status: verified
updated: 2026-12-11
sources:
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
---

# Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界

> 适用范围：本页 `verified` 仅限关联案例中 910B1 / 910B3 / 910C 已测五类 N/K 与固定合同范围，未测形状与跨架构迁移按 `hypothesis` 处理。

## 一句话结论

静态NZ权重、动态M与几何分派可以改善匹配Ascend W8A8投影，但准备成本、额外权重存储、缓存所有权和真实消费者决定整网是否受益。

## 适用前提（When to use）

INT8 ND输入、静态INT8 NZ权重、FP32通道与token scale，INT32累加后保持两次独立FP32乘法与BF16 RINT。具体五类N/K见案例；动态M支持不代表任意N/K或MoE grouped GEMM性能保证。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 已测范围 | 边界 |
|---|---|---|
| 910B1 | 32实际输入API回放、8个完整模型格 | 模型降时范围含-0.49%，不能声称全正 |
| 910B3 | 32实际输入API回放、8个完整模型格 | 模型降时范围含-1.98%；新stage布局有M负区域 |
| 910C | 28实际输入API回放、7个完整模型格 | 另一最大例未完成；CANN9.2.1/post7库不跨ABI使用 |
| 950/GPU | 本页无直接实测资格 | 布局、容量、原生精度与调度重新建模 |

## 布局、缓存与分派

- q、M和token scale每次读取，静态权重布局按权重/scale内容身份保留；不能只按data_ptr缓存。原地修改、适配权重切换或设备迁移前close并重建。
- 先证明任务映射覆盖与真实平台容量，再评估尾块相位、核心数和列步长；使用连续几何规则与未见尺寸验证，不能拟合逐case的M白名单。
- 保留原最佳控制与同库重编译控制；广M扫描、独立fresh和实际消费者各有范围。小M负值与跨平台不同负区域全部保留。
- 常驻准备与每请求offload路径分开：H2D完成后持有缓存租约、迁移前退休，必要准备计入完整请求。约5.39GiB/逻辑设备额外合并权重是成本。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益

92实际输入API回放点全正不授完整模型全正；23/24模型格中2格为负，且每例仅两对。默认保持既有V1。UP尾块调度热缓存改善而冲洗反慢2.525%，没有进入消费者或模型。

### 负优化与副作用

- **单 AIV 通用替换未过联合门 & 跨架构 UB 容量误判越界**：单 AIV 资源与数值通过仍未过 9-M 通用替换联合门（EXP-310）；按其他架构放行的 `230,656 B` 局部缓冲在实测 `196,608 B` UB 平台直接越界（EXP-272），不能从静态地址置换证明推断资源可执行。修改 scale 乘法顺序或为回避小 M 误差更换 oracle 会破坏数值合同。
- **与旧路线合并 QKV 负例的场景分界**：原库 910B3 原生 `QuantBatchMatmulV3` 路线合并 QKV 的负例继续保留（见 [Ascend 910B 稠密 INT8-PV 与算子开发](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)）；当前自定义 NZ 内核/缓存/分派属于不同实现组合，未单拆的合并权重整网收益只留案例。

## 验证方式与观测指标（How to verify）

固定真实输入/权重、N/K/M、ABI和oracle。分别验证canonical INT32/BF16、动态内容/新地址、跨流释放、第一消费者、同配置完整轨迹和媒体；正式计时与诊断分开。保存所有pair、顺序、负数和中断，按预声明端点与联合门作决定。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md)
- 关联技术页：[Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子开发](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 融合算子数值合同与生命周期](npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)
- 实证案例：[Ascend 三平台 W8A8 GEMM 实证](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md)
- 脱敏证据摘要：[gemm 证据摘要](../../raw/2026-12-11-ascend-gemm-evidence.md)
