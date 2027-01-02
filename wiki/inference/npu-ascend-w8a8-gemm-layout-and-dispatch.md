---
title: "Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界"
domain: inference
granularity: L3
accelerator: npu
chip: [910b, 910c, 950]
interconnect: [single-card, hccs]
bottleneck: [compute, memory-bw, launch-bound, comm, memory-cap]
model_arch: [diffusion, moe, audio]
hardware: "Ascend 910B系列、910C 与 950 DT（Ascend950DT_9582），已测范围见矩阵"
stack: "Ascend C / PyTorch 2.10–2.13 / torch_npu / CANN 9.1、9.2.1 或 9.3.0.P253；各案例独立匹配"
os_env: "Linux aarch64 (910B/910C) / Linux (950 DT)"
status: verified
updated: 2027-01-02
sources:
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md
---

# Ascend 三平台 W8A8 GEMM 的布局、动态 M 与整网收益边界

> 适用范围：本页 `verified` 仅限关联案例中 910B1 / 910B3 / 910C 已测五类 N/K 静态 NZ 合同范围，以及 **Ascend 950 DT（`Ascend950DT_9582`，CANN `9.3.0.P253`）原生 ND 低比特（INT8 / MXFP8 / MXFP4 UOS）单层与 SP=8 确定性随机权重实测范围**；未测形状与跨架构迁移按 `hypothesis` 处理。

## 一句话结论

静态NZ权重、动态M与几何分派可以改善匹配Ascend 910B/910C W8A8投影，但准备成本、额外权重存储、缓存所有权和真实消费者决定整网是否受益；在 Ascend 950 DT（硬件强制 ND、禁用 `FRACTAL_NZ`）上，则须跳过 NZ 转换直接走原生 ND 低比特（INT8 / MXFP8 / MXFP4 UOS）。

## 适用前提（When to use）

INT8 ND输入、静态INT8 NZ权重、FP32通道与token scale，INT32累加后保持两次独立FP32乘法与BF16 RINT（条件 A：910B/910C）。具体五类N/K见案例；动态M支持不代表任意N/K或MoE grouped GEMM性能保证。条件 B（Ascend 950 DT）无需静态 NZ，直接走原生 ND 低比特与 3D `(N, ceil(K/64), 2)` uint8 scale，详见下方场景分界。

## 多硬件差异与适配矩阵（Hardware Matrix）

| 平台 | 已测范围 | 边界 |
|---|---|---|
| 910B1 | 32实际输入API回放、8个完整模型格 | 模型降时范围含-0.49%，不能声称全正 |
| 910B3 | 32实际输入API回放、8个完整模型格 + 482B MoE DiT 36 层 MoE & 304 非音频线性层流式分片 W8A8 | 模型降时范围含-1.98%；新stage布局有M负区域；**单次冷启推理对 304 个不同形状线性层开 `FRACTAL_NZ` 触发 Step 1 `+25.6 s` `tbe` JIT（冷 E2E 反慢 `+7.48%`），须关 NZ 走 ND W8A8（仅长驻多请求服务可摊销）**；BF16 Attention 计算墙未解除前单开 MoE W8A8 稳态持平（`24.1→24.16 s/step`），仅在稠密 INT8-PV 解锁后才兑现 `-4.02 s/step`；音频切片强制保 BF16 |
| 910C | 28实际输入API回放、7个完整模型格 | 另一最大例未完成；CANN9.2.1/post7库不跨ABI使用 |
| 950 (`Ascend950DT_9582`, CANN `9.3.0.P253`) | 单层 `5120×5376→28672` 微基准（vs BF16 `3.661 ms`）+ 8 卡 SP=8 768p 随机权重 + **真实权重 24 格全量消融与 Serving 对照** | **硬件强制 ND（`allow_internal_format=False`，禁 `FRACTAL_NZ` format 29）**：原生 ND 单层 INT8 `1.91×`（`53.3 dB`，实权整网 `QuantBatchMatmulV3` `mac=99%` 已贴屋顶线，Serving 8-bit 优于 MXFP8 `26.22` vs `26.52 s`）、MXFP8 `1.96×`（`npu_swiglu_mx_quant`+Down `2.05×`）、**MXFP4 UOS（`scale_alg=2`）`3.70×`**（相对 `S1_5` 随机权重 DiT 降 `-23.30%`，**但实权多模态扩散下全层/中段 40 层 W4A4 因偏糊画质不达标退回纯 INT8**）；MXFP4 Dual-Scale 较 UOS 整网反慢 `+6.58%` 且降 `-0.49 dB`；**实权 W4A8 较 INT8 整网反慢 `+58.1 ms/step`（FFN `18.95` vs `17.82 s`）且 `vLat -2.25 dB`**；`npu_dynamic_mx_quant` 返回 3D `(N, ceil(K/64), 2)` uint8 scale |
| GPU | 本页无直接实测资格 | 布局、容量、原生精度与调度重新建模 |

## 布局、缓存与分派

- q、M和token scale每次读取，静态权重布局按权重/scale内容身份保留；不能只按data_ptr缓存。原地修改、适配权重切换或设备迁移前close并重建。
- 先证明任务映射覆盖与真实平台容量，再评估尾块相位、核心数和列步长；使用连续几何规则与未见尺寸验证，不能拟合逐case的M白名单。
- 保留原最佳控制与同库重编译控制；广M扫描、独立fresh和实际消费者各有范围。小M负值与跨平台不同负区域全部保留。
- 常驻准备与每请求offload路径分开：H2D完成后持有缓存租约、迁移前退休，必要准备计入完整请求。约5.39GiB/逻辑设备额外合并权重是成本。
- **场景分界（条件 A：910B/910C 静态 `FRACTAL_NZ` 长驻热服务 vs 条件 A2：910B3 单次冷启/流式超大模型在线 W8A8 vs 条件 B：950 DT 原生 ND 低比特）**：
  - **条件 A（910B/910C 长驻多请求热服务）**：依赖静态 `FRACTAL_NZ` 权重布局与额外合并缓存以逼近 INT8 屋顶线；
  - **条件 A2（910B3 单次冷启推理或超大规模多模态 MoE 流式加载）**：对 304 个非音频线性层开启 `FRACTAL_NZ` 虽使稳态微降（`14.58→13.88 s/step`），但首次 `tbe` 在线 JIT 编译在 Step 1 增加 **`+25.6 s`**（冷 E2E 反慢 `+7.48%`），单次冷启应默认关闭 NZ 走 ND W8A8；此外，482B 级模型在线量化**严禁加载后由 8 rank 乱序回读 `mmap` 分片**（宿主 IO 抖动致量化耗时 **`342 s`**），必须在加载循环内锁步逐分片一次性完成 MoE + 非音频线性层量化并即时释放原 BF16 权重（压至 **`< 5 s`**，同时音频切片严格保 BF16、Router/mHC/Sink/Adapter 严格保 FP32）；
  - **条件 B（Ascend 950 DT，`Ascend950DT_9582`）**：硬件强制 `allow_internal_format=False`，严禁调用 `npu_format_cast(..., 29)`（`F.linear` 直接报 `matmul got not support format in current device: (30, 29)`）。原生 ND 即可跑出 INT8 `1.91×`（最高精度 8-bit，SP=8 20-step Video Latent `73.51 dB`）、MXFP8 `1.96×`（配 `npu_swiglu_mx_quant` 达 `2.05×`）与 MXFP4 UOS `3.70×`（较 `S1_5` BF16 DiT 降 `-23.30%`），零 NZ 重排成本。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益

92实际输入API回放点全正不授完整模型全正；23/24模型格中2格为负，且每例仅两对。默认保持既有V1。UP尾块调度热缓存改善而冲洗反慢2.525%，没有进入消费者或模型。
- **瓶颈未转移前单开 MoE W8A8 无稳态提速（910B3 482B MoE DiT 实证）**：在 BF16 Attention 计算墙主导下（`S3`, `24.1 s/step`），单独对 36 层 MoE 开在线 W8A8（`S4a`）虽将单请求总 H2D 由 `1.97 TB → 0.94 TB`（`-52.3%`）并将常驻层扩至 15/40 层，但稳态 `24.16 s/step` 无收益（冷缺页反令 E2E `408.46 → 425.77 s`, `+4.24%`）；仅在叠加稠密 INT8-PV Attention 把瓶颈转到 H2D 墙（`S5a`, `18.6 s/step`）后，MoE W8A8 才兑现 `-4.02 s/step`（`-21.6%`）与 `-63.9 s` E2E 收益。
- **单次冷启推理强开 `FRACTAL_NZ` 得不偿失（910B3 实证）**：304 个非音频线性层首次 `FRACTAL_NZ` 触发 CANN `tbe` 在线 JIT 编译在 Step 1 增加 `+25.6 s`，导致单次冷启 E2E 由 `262.82 → 282.48 s`（`+7.48%`）；关闭 NZ 走 ND W8A8 消除编译税并刷新冷启至 `250.72 s`。

### 负优化与副作用

- **单 AIV 通用替换未过联合门 & 跨架构 UB 容量误判越界**：单 AIV 资源与数值通过仍未过 9-M 通用替换联合门（EXP-310）；按其他架构放行的 `230,656 B` 局部缓冲在实测 `196,608 B` UB 平台直接越界（EXP-272），不能从静态地址置换证明推断资源可执行。修改 scale 乘法顺序或为回避小 M 误差更换 oracle 会破坏数值合同。
- **与旧路线合并 QKV 负例的场景分界**：原库 910B3 原生 `QuantBatchMatmulV3` 路线合并 QKV 的负例继续保留（见 [Ascend 910B 稠密 INT8-PV 与算子开发](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md)）；当前自定义 NZ 内核/缓存/分派属于不同实现组合，未单拆的合并权重整网收益只留案例。
- **Ascend 950 DT 低比特 GEMM 选型反例（CANN `9.3.0.P253` 单变量实证）**：
  - **强转 `FRACTAL_NZ`（format 29）直接崩溃**：在 950 DT 上沿用 910B/910C 的 format 29 权重转换会在 `F.linear` 报错退出，必须按设备型号跳过；
  - **MXFP4 Dual-Scale 全面劣于 MXFP4 UOS（`scale_alg=2`）**：单层较 UOS 慢 `+22.9%`（`1.215` vs `0.989 ms`），整网 20 步 DiT 中位慢 `+6.66%`（`+68.55 ms/step`）且 Video Latent PSNR 反低 `-0.49 dB`；
  - **MXFP4 W4A8 无性价比（微基准 + 实权整网双证）**：单层仅 `1.42×` vs BF16，实权整网相对同配置 INT8（`17.82 s / 709.4 ms`）FFN W4A8 反慢 **`+58.1 ms/step`**（`18.95 s / 767.5 ms`）、全层 W4A8 更慢至 `19.77 s / 811.8 ms` 且 `vLat` 降 `-2.25 dB`（走 865 T FP8 MAC + 权重解包开销大）；
  - **真实权重多模态扩散 4-bit W4A4 画质边界**：虽算子层 `MXFP4 UOS` 达 `3.70×`，但在真实权重视频扩散泛化中全层 4-bit 直接触发主观明显偏糊，即便仅中段 40 层 FFN W4A4 人工通过率仍不达标，生产默认退回原生 ND INT8 W8A8（实测 `mac=99%`）+ 低比特 Attention；
  - **`npu_swiglu_mx_quant` 不支持 MXFP4 UOS**：传 `float4_e2m1fn_x2` 触发 ACL 错误 `561002`，仅可用于 MXFP8（`float8_e4m3fn`）路径。

## 验证方式与观测指标（How to verify）

固定真实输入/权重、N/K/M、ABI和oracle。分别验证canonical INT32/BF16、动态内容/新地址、跨流释放、第一消费者、同配置完整轨迹和媒体；正式计时与诊断分开。保存所有pair、顺序、负数和中断，按预声明端点与联合门作决定。

## 实证与来源

- 关联硬件卡：[Ascend 910B 硬件约束档案](../hardware/ascend-910b.md) · [Ascend 910C 硬件约束档案](../hardware/ascend-910c.md) · [Ascend 950 硬件约束档案](../hardware/ascend-950.md)
- 关联技术页：[Ascend 910B 稠密 INT8-PV Attention 与 Ascend C 算子开发](npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend 融合算子数值合同与生命周期](npu-ascend-operator-numerics-and-async-contracts.md) · [Ascend 950 微架构、五层 API/DSL 与排障规范](npu-ascend-950-kernel-architecture-and-dsl.md) · [Ascend 950 Attention / MoE / Vector 融合与训练反向模式](npu-ascend-950-attention-moe-and-fusion-patterns.md) · [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)
- 实证案例：[Ascend 三平台 W8A8 GEMM 实证](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md) · [8×Ascend 910B3 482B MoE DiT 全栈优化复盘](../../cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md) · [8×Ascend 950 DT 多模态扩散 SP=8 消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [8×Ascend 950 DT 实权全栈优化与 192 组 Serving 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)
- 脱敏证据摘要：[gemm 证据摘要](../../raw/2026-12-11-ascend-gemm-evidence.md)
