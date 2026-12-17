---
title: "8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘"
domain: inference
granularity: L4
accelerator: [npu, cpu]
chip: [910b, arm64]
interconnect: hccs
bottleneck: [compute, memory-bw, comm, memory-cap]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, 128 KB L0C, 192 KB UB, HCCS)"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + Ascend C + HCCL"
os_env: "Linux aarch64 (containerized)"
workload: "50-layer multimodal audio-video DiT (56 heads x D=128), 5x 1344x768 refs -> 5s 768p 124f (S_real=48,957, 20 dense steps, 0 DiT Cache, SP=8, W8A8 linears, INT8-PV Attention), plus >262K-token extreme multi-ref stress case"
outcome: no-gain
status: verified
updated: 2026-12-09
tags: [910b, 910b3, roofline, no-gain, reverted, l0c, hccs, ascendc, aiv-contention, stream-contention, sparse-attention]
sources: []
---

# 8×Ascend 910B3 长序列稠密扩散推理屋顶线与无收益/回滚尝试复盘

## 场景画像与核心问题
- **目标问题**：在 8× Ascend 910B3（20 Cube / 40 AIV，128 KB `L0C`，192 KB `UB`，HCCS 域内互联）上完成 50 层多模态音视频扩散（5 图 5s 768p，`S≈49K`，20 步稠密、0 DiT Cache）从 `68.435 s → 43.177 s` 后，尝试进一步把纯稠密推理压入 `< 30 s`；同时验证多类常见 GPU/NPU 优化手法在 910B3 上的真实边界。
- **核心结论**：Level 1 硬件 PMU 证实 **`43.0–43.2 s` 已贴近 8×910B3 稠密 20 步物理架构屋顶线**（仅稠密 Attention 架构下限 `23.5 s` + W8A8 线性层 `10.0 s` + 非 DiT `4.4 s` 即达 `37.9 s`，尚未计任何 Vector 核与通信），物理上无法在不引入稀疏 Attention 或步数/算法缩减下进入 `< 30 s`；并汇总 **10 类经单变量或 PMU 实证的无收益/失败/回滚尝试** 以收紧知识库适用边界。

## 8× Ascend 910B3 稠密 20 步物理屋顶线拆解（Level 1 PMU 实证）
基于最终确定性稠密版（Rank 0 稳态单步 `1.891 s`，8 卡全核满载，相对总耗时 `43.18 s`）：

| 模块 / 阶段 | 20 步实测耗时 | 占 E2E 比例 | 910B3 硬件极限与实测利用率 |
| :--- |---:|---:| :--- |
| 1. 稠密 Attention（7b/8b INT8-PV + K-4096） | **`24.28 s`** | `56.3%` | 受 **128 KB `L0C` 顺序 Cube1+Cube2 架构硬底**约束（理想零开销 MAC 理论底 `15.4 s`，含 Softmax/FIXPIPE 架构底 `~23.5 s`） |
| 2. DiT W8A8 线性层（6× `QuantBatchMatmulV3`） | **`10.04 s`** | `23.3%` | `FRACTAL_NZ` 实测 `495–536 TOPS`（84–91% 峰值，100% 峰值理论硬底 `~8.7 s`） |
| 3. DiT 融合 Ascend C Vector 核（10 核） | **`3.22 s`** | `7.5%` | 裸 `TBuf` + UB 错位后达 70–90% HBM 带宽（Vector 利用率 `92.5–94.2%`） |
| 4. HCCL `alltoallv` 暴露同步（尾段 + 跨卡步调） | **`~0.95 s`** | `2.2%` | 非线速瓶颈，由 `O2` 尾段与跨卡核微差决定 |
| 5. 非 DiT 全链路（Text/Ref + Prepare + Audio + Video VAE + MP4） | **`~4.4–4.6 s`** | `10.5%` | Text `1.23 s` + Prepare `0.11 s` + Audio `0.11 s` + Video VAE+MP4 `2.80–2.93 s`（约束不改 VAE/并行参数） |
| **合计** | **`43.03–43.18 s`** | `100%` | **前三项底线之和已 `37.9 s`** → 不破稠密/步数约束无法进入 `< 30 s`（可行路线：在 INT8-PV 上叠加 55–65% 块稀疏可望落入 `~28–29 s`） |

## 10 类无收益 / 负优化 / 回滚尝试全量盘点（单变量与 PMU 实证）

| 编号 | 尝试项 | 归因类型 | 同口径实测变化（显式分母） | 失败 / 无收益根因 |
| :--- | :--- | :--- | :--- | :--- |
| NG-1 | **量化 Attention 内交错调度 Cube1 + Cube2** | `单变量` + `PMU实证` | `H=2` Attention `6.72 → 9.37 ms`（相对 `6.72 ms` 反慢 **`+39.4%`**），`aic_fixpipe_time 3.83 → 6.24 ms` | 910B3 `L0C` 总量仅 128 KB；拆出 1 个 64 KB bank 给 Cube2 直接破坏 Cube1 的 2-bank ping-pong（`unitFlagMode=3`），流水停顿暴增。 |
| NG-2 | **Attention 输出 `O` 做 INT8 All-to-All 通信压缩** | `单变量` | 通信字节 `-48.44%`，但 20 步 DiT 仅省 **`-0.025 s`**（相对 `43.236 s` 降 `-0.06%`），PSNR 反降 `-0.73 dB`（单独测 `27.70 dB`） | 8×910B3 机内 HCCS（`392 GB/s`）已非线速瓶颈，暴露耗时来自尾段同步与跨卡微差；仅跨机弱互联/RDMA 集群才具备候选价值。 |
| NG-3 | **非关键路径解包核两阶段消尾波（`unpack_vq`）与 `kgroup` 预取重构** | `单变量` + `Profiler实证` | `unpack_vq` 单卡微测 **`0.423 → 0.337 ms`（`1.26×`、`915 GB/s`）**，但 8 卡 E2E DiT 反 **`+0.012 s`**；`kgroup` 预取重构净变化仅 `-0.001 ms` | 跨卡时间线证实 `unpack_vq` 完全落在异步 `K0` All-to-All 等待阴影中，处于非关键路径，单核再快也无法转化为端到端收益。 |
| NG-4 | **融合 `to_q+to_k` / `to_q+to_k+to_v` `FRACTAL_NZ` W8A8 MatMul** | `单变量` | 单卡 `2.316 → 2.374 / 2.400 ms`（反慢 `+0.058 / +0.084 ms`），算力 `425.9 → 415.6 TOPS`（相对分离降 **`-2.4%`**） | 20 Cube 核上将输出通道合并至 `14,336–21,504` 后，分块与 L2 缓存局部性劣于 3 次独立高利用率 MatMul。 |
| NG-5 | **单卡次流并发 Audio VAE ∥ Video VAE 解码** | `单变量` | AudioDecode **`0.13 → 1.61 s`（恶化 `12.4×`）**，Video VAE `2.86 → 3.15 s`，E2E 反慢 `+0.057 s`（虽 bit-exact） | Rank 0 单卡 AI Core 已被 Video VAE 打满，次流提交引发严重硬件核争抢；反观纯 Host CPU 线程重叠噪声预采样可省 `-0.152 s` 且零争抢。 |
| NG-6 | **拆分 `to_out` 矩阵重叠最后一段 `O2` A2A & M1 二次重调非均匀切分** | `单变量` | `to_out` 拆分 E2E `52.367 → 52.203 s`（DiT `-0.065 s`，落入波动）；二次重调 splits `45.947 → 45.951 s`（`+0.004 s`） | 拆小大矩阵的降效与额外核开销抵消通信重叠收益；INT8-PV 后卡间偏斜特征收窄，二次手调无净益。 |
| NG-7 | **全局开启 `HCCL_OP_EXPANSION_MODE=AIV` 通信模式** | `单变量` | 纯 DiT 省 `-0.391 s`，但并发 50L VLM 文本编码反慢 **`+0.205 s`** | AIV 通信与 VLM 算子争抢 40 个 AIV 核；在引入 `V→Q→K` 异步流水后切回默认 **SDMA** 消除争抢获净收益。 |
| NG-8 | **VAE Tile 批大小拉满（`B=4→7`）、P2P FP16/异步流与 `(2,4,1)` 三段切分** | `单变量` | `B=7` Decode `+0.08 s` 且 HBM 暴涨 **`+5.44 GiB`**（`58.42 GiB`）；P2P FP16/异步流 `+50 ms`；`(2,4,1)` E2E `+0.195 s` 且 PSNR `28.98 dB` | `B=7` 超出片上/激活平衡点引发显存骤增；`(2,4,1)` 破坏 20 Cube 核尾波均衡且损失精度。 |
| NG-9 | **扩散早期步激进量化、50L VLM W8A8 与 80% 无训练块稀疏 Attention** | `单变量` | Step 0 8b `-0.377 s`（PSNR `29.43 dB`）；Steps 1–2 K-4096 `-0.182 s`（`28.66 dB`）；VLM W8A8 `-0.146 s` & **省 `3.48 GiB/卡`**（`27.45 dB`）；80% BSA 直降 **`-13.267 s`**（`39.10 s`）但 PSNR **`25.36 dB`** / SSIM `0.8514` | 扩散首步锚定全局构图不可量化，Steps 1–2 对 K-4096 敏感，80% 无训练稀疏过激；其中 VLM W8A8 可作低显存备选，55–65% 稀疏+INT8-PV 是破 30 s 唯一算子路线。 |
| NG-10 | **超 `262,144` tokens 极端多参考负载（9 图 + 15s 视频 + 10s 音频 → 15s）** | `单变量`（边界实测） | 触发 UB 尺度表（`8192 B`）上限自动回退 FP16-PV，E2E `1453.70 → 1472.31 s`（相对基线 **`+1.3%`**），Peak `56.60 GiB`（0 OOM） | 显式定义当前 INT8-PV 核的有效序列长度上界为 `262,144` tokens；超出该边界回退保安全，不冒静默越界风险。 |

## 尝试但无收益 / 失败回滚记录（反哺索引）

| 尝试的优化项 | 结果 | 实测指标变化 | 根因摘要 | 已反哺文档 |
| :--- | :--- | :--- | :--- | :--- |
| Cube1+Cube2 `L0C` 交错调度 | `failed` | `H=2` `+39.4%` (`FIXPIPE 3.83→6.24 ms`) | 128 KB `L0C` 2-bank ping-pong 硬件墙 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) · [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| `O` INT8 A2A / `to_out` 拆分 / 二次重调 splits | `no-gain` | `-0.025 s` / `-0.065 s` / `+0.004 s` | HCCS `392 GB/s` 非线速瓶颈与拆矩阵降效 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 非关键路径 `unpack_vq` 提速 `1.26×` | `no-gain` | 单核 `915 GB/s`，8 卡 DiT 反 `+0.012 s` | 被 `K0` A2A 等待完全掩盖 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 融合 QKV `FRACTAL_NZ` W8A8 MatMul | `failed` | 单卡 `-2.4%`（`+0.058–0.084 ms`） | 20 Cube 核大输出通道分块/L2 退化 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) · [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| 单卡次流并发 Audio/Video VAE | `reverted` | AudioDecode 慢 `12.4×`，E2E `+0.057 s` | 单卡满载下 AI Core 算力争抢 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) · [inference-triage.md](../playbooks/inference-triage.md) |
| 全局 `HCCL AIV` / VAE `B=7` / `(2,4,1)` | `reverted` | Text `+0.205 s` / HBM `+5.44 GiB` / `+0.195 s` | AIV 核争抢、激活暴涨、20 Cube 尾波失衡 | [npu-ascend-sp-quanta2a-comm-overlap-and-memory.md](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| 早期步量化 / VLM W8A8 / 80% 块稀疏 | `reverted` | 提速 `0.15–13.27 s`，但 PSNR `25.4–29.4 dB` | 跌破 `>30 dB` 高保真门控 | [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
| `S > 262,144` 极端序列回退 | `no-gain` | 相对基线 `+1.3%`（0 OOM） | UB 尺度表 `8192 B` 容量硬边界 | [ascend-910b.md](../wiki/hardware/ascend-910b.md) · [npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) |
