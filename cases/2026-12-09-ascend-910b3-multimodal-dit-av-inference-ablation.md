---
title: "8×Ascend 910B3 多模态音视频扩散推理全链路多步消融与全形状泛化复盘"
domain: inference
granularity: L4
accelerator: [npu, cpu]
chip: [910b, arm64]
interconnect: hccs
bottleneck: [compute, memory-bw, comm, launch-bound, memory-cap, cpu-bound]
model_arch: [diffusion, audio, vlm]
hardware: "8x Ascend 910B3 (64 GiB HBM/card, 20 Cube / 40 AIV, HCCS) + ARM64 Linux Host"
stack: "PyTorch 2.10.0 + torch_npu 2.10.0.post4 + CANN 9.1.0 + triton-ascend 3.2.2 + PyAV (libx264)"
os_env: "Linux aarch64 (containerized)"
workload: "50-layer multimodal audio-video DiT (56 heads x D=128) ref-to-video-audio / T2VA / I2VA / FL2VA generation: primary benchmark 5x 1344x768 refs -> 1344x768x124f (5s @ 24fps) + synced audio (S_real=48,957, 20 dense steps, 0 DiT Cache, SP=8, 50L VLM TP=8, W8A8 linears, tiled video VAE + FP32 audio VAE); plus 33-case 1-step boundary regression, 50-case kernel poison test, 12-case 768p matrix, 4-case protocol max-load (up to 12 refs / 234K tokens), and 24-case multi-condition matrix (38K to >262K tokens)"
outcome: success
status: verified
updated: 2026-12-09
tags: [910b, 910b3, ascendc, diffusion, dit, int8-pv, k-group, quanta2a, fractal-nz, hccs, generalization, ablation, psnr]
sources: []
---

# 8×Ascend 910B3 多模态音视频扩散推理全链路多步消融与全形状泛化复盘

## 背景与优化目标
- **脱敏负载画像**：单机 8× Ascend 910B3（64 GiB HBM/卡，20 Cube / 40 AIV，HCCS 域内互联）+ ARM64 Linux 宿主机上的多模态音视频联合扩散推理服务。完整链路依次包含：多参考图/视频/音频解码 → 50 层多模态 VLM 文本编码（TP8）与参考 Video VAE 编码 → Latent/Condition 准备 → 50 层音视频联合 DiT（56 头 × `D=128`，W8A8 线性层 + 块级量化 Attention，SP=8，20 步全稠密去噪）→ FP32 Audio VAE 解码 + Tiled Video VAE 并行解码 + MP4 异步封装。
- **硬性约束与验收门控**：
  - **0 DiT Cache、无稀疏 Attention**（20 步完整稠密去噪，不改 VAE/并行核心参数）；
  - 每次主线迭代执行 `1-step` 预热 + `20-step` 确定性评测（`HCCL_DETERMINISTIC=true`、`REPEATS=3` 取中位数），卡控 `ffmpeg -xerror`、视频 **PSNR > 30 dB**（相对锁定基线）与纯 BF16 参考归因、音频一致性及人工抽帧听检；
  - 最终完成 **33 组 1-step 边界全回归**、**50 组单卡算子核投毒单测** 与 **40 组全形状 20-step 端到端实测（12 标准 + 4 协议满载 + 24 多条件矩阵）**。
- **主基准起点**：5 图参考 5s 768p（`S_real=48,957`）初始量化基线端到端中位数 **`68.435 s`**（DiT `54.874 s` / `2.738 s/step`，Peak HBM `37.544 GiB`）；同期纯 BF16 SDPA + BF16 GEMM 参考为 `149.70 s`（DiT `96.62 s`）。

## 瓶颈诊断与阶段演进（`68.435 s → 52.367 s → 43.177 s`）
1. **阶段 1（基线全链路拆解，`68.435 s`）**：`torch_npu.profiler` Level 1 显示非 DiT 环节（`~13.5 s`，`19.8%`）中，文本编码 `3.965 s` 有 **`83.6%`（`3,252 ms`）** 耗在 `leaf_level` CPU offload H2D 空等（纯计算仅 `384 ms`）；请求尾 `gc.collect + empty_cache` 释放 `0 B` 却耗 **`1.20–2.18 s`**；2-slot MP4 环形缓冲 `slot_wait = 0.33 s`。DiT 单步（`2,738 ms`）中量化 Attention 占 `1,739 ms`（**`61.2%`**）、W8A8 线性层 `499 ms`（大输出层 `mte2=0.95`）、暴露 HCCL All-to-All `176–246 ms`、未融合 Vector `~271 ms`、Host `Free` 空隙 `44–124 ms/step`。
2. **阶段 2（Round 1 确定性里程碑，`52.367 s`，相对 `68.435 s` 降 `-23.48%`）**：非 DiT 压至 `~4.4 s`，8 卡 `Free` 空隙压至 **`1.5–2.8 ms/step`（`0.09%`）**，W8A8 线性层达 `84–91%` 峰值，FP16-PV 量化 Attention 消除 `22.9%` UB bank 冲突后达 `L2 hit 99.71% / MAC 74.4%`（`398.3 TFLOPS`）；但 FP16-PV Attention 仍占 DiT 的 `68%`（`~33 s`）。
3. **阶段 3（Round 2 稠密 INT8-PV + K-Group + 全形状泛化，`43.177 s` 中位 / `42.982 s` 泛化版，相对 `68.435 s` 降 `-36.91%` / `1.585×`）**：稳态单步 `1.891 s`，Level 1 Profiling 证实已逼近 8×910B3 稠密物理屋顶线（详细证明见 [屋顶线与无收益专案](2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md)）。

## 分步消融与收益记录（5 图 5s 768p 20-step，显式分母与归因）

| 阶段 / 改动项 | 归因类型 | 端到端 / 阶段实测变化（显式分母） | 峰值 HBM / 精度说明 |
| :--- | :--- | :--- | :--- |
| **Round 1-A：子模型常驻 + 水位跳过释放 + 并行参考解码 + 4-slot Pinned MP4** | `联合改动`（Profiler 拆解各段） | E2E `68.435 → ~59.40 s`（相对 `68.435 s` 降 **`-13.2%`**）；Text `3.965→~1.0 s`、释放 `1.5 s→0.001 s`、`slot_wait 0.33 s→78–89 µs` | Peak HBM `37.54 → ~47.8 GiB`（Text `+8.5 GiB` + VAE `+2–3 GiB`）；bit-exact |
| **Round 1-B：选择性 `FRACTAL_NZ` (`out>=7168`) + 先量化后 QuantA2A + `lag=1`** | `联合改动` | DiT `-1.031 s`（E2E `59.40 → 58.69 s`，相对 `59.40 s` 降 `-1.20%`）；大输出 W8A8 达 `495–536 TOPS` | `lag=1` 防异步队列 OOM；Peak `47.84 GiB` |
| **Round 1-C：Text∥Ref VAE 双流重叠 + VAE 成对批解码 (`B=4`) + P2P 收集** | `联合改动` | 条件编码 `1.67→1.40 s`；Decode `4.40→3.33 s`（相对 `4.40 s` 降 **`-24.3%`**） | Peak `47.84 → 52.85 GiB`（`+5.0 GiB`） |
| **Round 1-D：跨 Block 融合 `Residual+Norm+Affine+Quant` + `SwiGLU+Quant`（裸 `TBuf` + UB 错位）** | `单变量` / `PMU实证` | 多代累计 `-0.82 s`（Residual/Norm）+ `-0.155 s`（SwiGLU `1.32×`）；Vector 利用率 `92.5–94.2%`，`ResourceConflict=0.0` | `~0 GiB`；bit-exact |
| **Round 1-E：SP8 QuantA2A 融合算子库 + 910B3 Attention 核 UB 冲突消除 + VAE ViT 融合** | `联合改动` + `PMU实证` | QuantA2A 核 `-1.95 s`；Attention 核（`ResourceConflict 22.9%→0%`）累计 `-0.58 s`；VAE ViT `3.56→2.61 s`（`1.364×`） | 零额外 HBM；bit-exact |
| **Round 1-F：`V→Q→K` 异步流水 + 切回 SDMA + 请求级 NPU 缓存** | `联合改动` + `Profiler实证` | 异步流水 + 消 AIV 争抢 `-0.71 s`；NPU 缓存压 `Free 22–30→1.5–2.8 ms/step`（`-0.40 s`） | Peak **`-1.918 GiB`**（`53.08 → 51.16 GiB`） |
| **Round 1-G：Scale 尾部打包 (`+0.19%` 消 2,000 次 A2A) + 3 段 `(2,3,2)` 流水 + TDP 切分** | `单变量`（逐项迭代） | Scale 打包单次 A2A `0.577→0.443 ms`（`-0.202 s`）且 HBM **`-1.06 GiB`**；`(2,3,2)` 暴露 `K0 33.7→15.2 ms/step`（均分 `52.717 s`）；TDP 切分最慢卡 `2363→2329 ms/step` | 均分省 `1.06 GiB`；TDP 切分 + `ultrafast/CRF 18` 锁定 Round 1 确定性基准 **`52.367 s`**（Peak `51.049 GiB`） |
| **Round 1-H：`libx264` 在线编码 `fast/CRF10 → ultrafast/CRF10 → ultrafast/CRF18`** | `单变量` | `preset→ultrafast` 省 `-0.35 s`；`CRF 10→18` 再省 `-64 ms`（Decode+MP4 `2.849→2.785 s`），E2E `52.511→52.258 s` | MP4 体积 `25.0→8.8 MB`（`-64.5%`）；同视频 `ultrafast/18` vs `fast/10` 自比 PSNR `44.30–44.33 dB` |
| **Round 2-1：双模式稠密 INT8-PV Attention 核 + 单核融合 `V` 解包/量化/转置** | `单变量` | **`52.367 → 45.947 s`**（相对 `52.367 s` 降 **`-6.420 s / -12.26%`**）；`0.48 ms` 替代 `7.5 ms` 打包 | `+0.02 GiB`（`51.069 GiB`）；PSNR `30.75 dB` / SSIM `0.9488` |
| **Round 2-2：融合 `K-4096` 尺度共享核 (`0.059 ms`) + 梯度调度 (Step0 FP16 / 1–2 8b / 3–19 7b K-4096)** | `单变量` | **`45.947 → 43.065 s`**（相对 `45.947 s` 降 **`-2.882 s / -6.27%`**，稳态 `1.891 s/step`） | `~0 GiB`；相对 `52.367 s` 基准 PSNR **`30.95 dB`**, SSIM **`0.9435`** |
| **Round 2-3：CPU 后台线程 Latent 噪声预采样与 Text 编码重叠** | `单变量` | Prepare `0.167 → 0.042 s`，E2E `43.396 → 43.244 s`（`-0.152 s`） | `+0.12 GiB`；100% bit-exact（`999.0 dB`） |
| **Round 2-4：静态池 `lag=0` 消 1,000 次宿主同步 + 热循环去冗余派发** | `单变量` | `43.065 → 42.989 s`（`-0.076 s`）；`REPEATS=3` 稳定 **`43.030 / 43.177 / 43.227 s`**（中位 **`43.177 s`**） | Peak **`51.229 GiB`**；bit-exact；相对 `68.435 s` 累计降 **`-36.91%` (`1.585×`)** |
| **Round 2-5：全形状快路径泛化（`0..4095` 魔数掩码 + `S1!=S2` + `K-4096` 尾块隔离 + `<=262K` UB 扩容）** | `单变量`（同机 A/B 12 形状） | 5 图 5s 持平（`42.996 → 42.982 s`），**9/12 原回退标准 768p 形状单变量净降 `-16.5% ~ -25.7%`**（如 5 图 15s `260.03 → 194.03 s`，`-25.4%`） | 50/50 算子投毒单测 PASS（`cos 0.9990–0.9998`）；12/12 0 OOM |

## 相对纯 BF16 基准的三版本精度归因审计（同场景 5 图 5s 768p，确定性）

| 版本（相对纯 BF16 SDPA + BF16 GEMM `149.70 s`） | 稳态 E2E | 编码参数 | PSNR (vs BF16) | SSIM (vs BF16) | 音频一致性 (`raw/env/spec`) | MP4 体积 |
| :--- |---:|---|---:|---:|---:|---:|
| 初始量化基线（W8A8 + INT8-QK FP16-PV） | `68.435 s` | `fast + crf=10` | **`27.01 dB`** *(非确定性 3 次 `26.22–28.60 dB`)* | `0.9185` | `0.439 / 0.917 / 0.771` | `13.14 MB` |
| Round 1 里程碑（FP16-PV 常驻+融合） | `52.367 s` | `ultrafast + crf=18` *(同 `crf=10`)* | `26.38 dB` *(`26.41 dB`)* | `0.9110` *(`0.9182`)* | `0.744 / 0.995 / 0.957` | `9.20 MB` *(`13.04 MB`)* |
| Round 2 稠密主线（INT8-PV 8b/7b + K-4096） | **`43.177 s`** | `ultrafast + crf=18` *(同 `crf=10`)* | **`26.81 dB`** *(`26.84 dB`)* | `0.9055` *(`0.9120`)* | `0.434 / 0.917 / 0.785` | `9.16 MB` *(`12.98 MB`)* |

- **结论**：相对纯 BF16 的主要偏移在初始量化基线（`27.01 dB`）即已产生；稠密 INT8-PV + K-4096（`26.81 dB`）距初始基线仅差 `-0.17 ~ -0.20 dB` 且比 Round 1 还高 `+0.43 dB`；`ultrafast+crf=18` 仅影响 `-0.03 dB`（自身 `44.33 dB`）。

## 全形状泛化实测摘要（40 组 20-step + 33 组 1-step 边界全绿）
1. **12 组标准 768p 矩阵（T2VA / I2VA / Ref2VA 1 图 & 5 图 × 5s/10s/15s）**：全 `full-res` **12/12 0 OOM**、全部命中快路径；9 组原回退用例相对泛化前净降 **`-16.5% ~ -25.7%`**（T2VA 5s `37.58→30.57 s` `-18.7%`；T2VA 15s `219.89→163.27 s` `-25.7%`；Ref 5 图 15s `260.03→194.03 s` `-25.4%`，Peak `61.03 GiB`）。
2. **24 组多条件官方矩阵（38K → >262K tokens，含 1–9 图、音视频参考与 5s–15s）**：**24/24 0 OOM** 且 `ffmpeg -xerror` 全过；**23/24 命中全套快路径**，相对同机初始基线降低 **`-24.3% ~ -39.6%`**（23 组均值 **`-30.7%`**，如 T2VA 5s `49.11→30.44 s` `-38.0%`、I2VA 5s `53.66→32.42 s` `-39.6%`、9 图 5s `221.96→157.88 s` `-28.9%`、9 图 15s `551.46→388.64 s` `-29.5%`）；仅第 24 组（9 图 + 15s 视频 + 10s 音频 → 15s，`S > 262,144`）触发 UB 尺度表上限安全回退 FP16-PV（`1453.70 → 1472.31 s`，**`+1.3%`**，Peak `56.60 GiB`，0 OOM）。
   - **跨平台参考旁证（外部 8× RTX 5090 Sage FP8 历史矩阵，不同节点/软件栈，仅作趋势观察）**：在 24 组同输入矩阵中，8×910B3 稠密 INT8-PV 在 **12/24 组** 端到端快于该 5090 参考（多图 Ref2VA 优势最明显，如 9 图 5s `157.88` vs `310.59 s` 相对 5090 少 `-49.2%`，9 图 15s `-38.0%`，5 图 5s `-33.4%`），而在纯长视频与 `>262K` 回退场景下 5090 参考占优（如 15s 视频→15s `670.73` vs `483.16 s`）。
3. **4 组协议满载极限（`no-text-resident` 卸载 50L VLM 防 OOM）**：`5×2560×1440→5s`（`111K` tokens）`182.36 s`（相对同素材旧基线 `251.10 s` 降 `-27.4%`，Peak `54.05 GiB`）；`9 图→15s`（`128K`）`224.54 s`（`53.15 GiB`）；`6 图+3 视频+3 音频→5s`（`163K`）`357.21 s`（`59.52 GiB`）；`12 参考→15s`（`234K`）无 OOM 稳定跑至 `14/20` 步（单步 `50.92→39.64 s`，`-22.1%`）时被同机另一容器作业发送 `SIGTERM` 中断，保留记录不混入完整统计。
4. **33 组 1-step 边界全回归捕获并修复的通用基础设施缺陷（全部已修后 33/33 PASS）**：
   - `TASK_QUEUE_ENABLE=2` 动态回退路径用 `lag=0` 引发 `+6–15.4 GiB` 显存暴涨与跨请求 `NPUWorkspaceAllocator` OOM + `SIGABRT` → 回退路径强制 `lag=max(1,lag)`；
   - Ascend C 7-bit 核 `copy_ubuf_to_ubuf→vmuls` 漏 `pipe_barrier(PIPE_V)` 致 `sb=8/16` 静默产出 `65536` 乱码 → 补栅栏后 10/10 恢复 `cos 0.9953–0.9997`；
   - 多帧参考视频触发 VAE 空间批编码 OOM → 限制 `T == 1`；
   - 多形状静态 A2A 池无限驻留 → 改有界 LRU（`max=2`）。

## 尝试但无收益 / 失败回滚记录（详见独立专案）
全部 **10 类无收益 / 失败回滚项**（含 `L0C` 交错 `+39.4%`、`O` INT8 A2A `-0.025 s`、非关键路径 `unpack_vq` `1.26×/+0.012 s`、融合 QKV NZ `-2.4%`、单卡次流争抢 `12.4×`、全局 `HCCL AIV` `+0.205 s`、早期步/VLM 量化与 80% 块稀疏精度不达标、`>262K` 回退边界）及完整屋顶线拆解，已单独成卡至 [8×Ascend 910B3 长序列稠密扩散屋顶线与无收益/回滚尝试复盘](2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md)。

## 提炼的可复用规律与反哺清单
- **硬件卡升级**：[Ascend 910B 硬件约束档案](../wiki/hardware/ascend-910b.md)（升格 910B3 为 `verified`，保留子型号边界）。
- **新增 L3/L2 技术页**：[Ascend 910B 稠密 INT8-PV Attention、全形状泛化与 Ascend C 算子开发](../wiki/inference/npu-ascend-910b-int8-pv-attention-and-kernel-fusion.md) · [Ascend NPU SP 量化 All-to-All 流水、异步队列限流与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)。
- **既有页与 L0 反哺**：增量补充 [视频重编码与 x264 档位](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md)（ARM64 在线封装场景分界）、[扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md)、[扩散 packed 通信](../wiki/inference/diffusion-packed-communication-and-sharded-output.md)、[inference-triage.md](../playbooks/inference-triage.md) 与 [host-os-triage.md](../playbooks/host-os-triage.md)。
- **已过滤的纯业务噪音（不入库）**：内部评测网页 HTML 构建与全屏按钮调整、Git 分支推送与凭证脚本、跨请求业务状态字典清理、具体文件名/参数映射胶水。
