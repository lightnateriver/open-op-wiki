---
title: "Ascend 950DT (Atlas A5) TextGR [260->272] 双态持久化融合、Fused Sampling 21 点验证与 32 卡 RouteServer V5 超线性相变复盘"
domain: inference
granularity: L4
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, launch-bound, comm-bound, cpu-bound]
model_arch: moe
hardware: "1–4 nodes × 8× Ascend 950DT (Atlas A5, 96 GiB HBM/Die, 64 AIV/Die, 3.34 TB/s measured D2D HBM BW, 2×96c Kunpeng 950 7592C @ 2.3GHz = 192 vCPU ARM64, HDK 25.1.rc3.2, UB/RoCE DEVICE_URMA)"
stack: "CANN 9.3.0.P253 + vLLM 0.35.0 / vLLM-Ascend (2026-12-24 main) + MemFabric DEVICE_URMA + RouteServer V5/V6 (sr-bring + HOL + Priority SJF + closed-loop tidal)"
os_env: "Linux aarch64, --net=host --ipc=host --pid=host"
workload: "Qwen4-35B-A3B-w4a8-mxfp 4-regime Re-Profile + L1 InferParity-Bench (64-prompt Top-20 KL + 32-QA) + N=1..16384 microbench + 21-point Fused Categorical Sampling + 8-die closed-loop tidal & 32-die cross-node Zipf/Cockpit stress"
outcome: success
status: verified
updated: 2026-12-24
tags: [ascend-950, 950dt, atlas-a5, qwen4, textgr, fractal-nz, triton-ascend, persistent-kernel, fused-sampling, routeserver, sr-bring, tidal-elasticity, playbook, no-gain]
sources: []
---

# Ascend 950DT (Atlas A5) TextGR `[260→272]` 双态持久化融合、Fused Sampling 21 点验证与 32 卡 RouteServer V5 超线性相变复盘

## 背景与核心问题
- 在 Ascend 950DT（Atlas A5，`64 AIV / Die`）上对混合 GDN/QSA 35B-A3B 模型执行 Profile→Optimize→Re-Profile 闭环，定位到 **3 大系统性瓶颈** 并逐一闭环实证：
  1. **单卡内核头号热点 `TextGatedResidual`（占总 NPU 算时 `25.4%–26.3%`）**：Qwen4Exp 合并 `down+gate` 权重形状为 `[260, 8192]`（`260 % 16 != 0`），导致 `FRACTAL_NZ` 预处理静默 fail-closed 回退至低 Cube 利用率（`mac=20.9%`）的 stock `aclnnTextGatedResidual`；且大 batch Prefill 分解路径中 `_hc_combine_final_norm_segmented` 每行重载 32 KiB `gamma` 导致 640 MiB 冗余 HBM 读，`_hc_down_silu_inject` 单行 grid 引起 18× 启动开销。
  2. **跨机群调度 convoy-collapse（车队坍塌）**：当集群从 8 卡扩至 32 卡（`16P+16D DEVICE_URMA`）面对 Zipf-64 长文多租户风暴与热点前缀突增时，原生 `apc+abc6` 前缀硬吸附在热 P 节点上形成排队雪崩。
  3. **多机多引擎工程排障边界**：跨容器共享 `TORCH_EXTENSIONS_DIR` 锁死锁、容器覆盖源码误删 `_build_info.py`/`.so`、单节点 `UBC_CTP ret=15` 硬件端点故障与同机多端口 `collect_from_uniq_ip` 指标丢失。

---

## 一、TextGR `[260→272]` `FRACTAL_NZ` 对齐与双态持久化 Triton-Ascend 交叉律

### 1.1 `[260→272]` 零填充对齐 + `FORCE_SMALL_BATCH=0` 黄金门控（ACLGraph-Only）
- **根因**：`input_mix_weight_down_block_inject` 形状 `[260, 8192]` 不满足 `FRACTAL_NZ` 的 16 行对齐要求，对末尾零填充 12 行至 `[272, 8192]`（切片读取严格保持 `[:256]` 与 `[256:260]`，绝不触碰填充行）即可恢复 `FRACTAL_NZ` 路径。
- **关键反例（`FORCE_SMALL_BATCH=1` 陷阱）**：强制小 batch Eager 走分解路径会导致 `N=1..2048` 承受 5 次 Python/Triton 启动开销，微基准实测 Eager 下 `N=1..2048` 反慢 **`0.34×–0.73×`**，实测 `c=32` ITL99 恶化 `+44%`、`16K` Prefill TTFT 恶化 `+3.9%`。
- **黄金配置（`FORCE_SMALL_BATCH=0`, `ACLGRAPH=1`, `MAX_ROWS=1024`）端到端实测（同机 A/B，`0` 错）**：
  - **L1 `InferParity-Bench`（64 题 Top-20 Logit-KL + 32 题多 Token QA）**：Top-1 一致率 **`64/64 (100.0%)`**、高边际翻转 **`0/39 (0.0%)`**、`Sym-KL = 0.000000`、`Max |Δlogprob| = 0.000000`、32 题 QA 精确匹配 **`32/32 (100.0%)`**。
  - `r1_c1_decode_4k`：TPOT50 `10.49 → 9.30 ms` (**`-11.3%`**)、ITL50 `10.62 → 9.43 ms` (**`-11.2%`**)、ITL99 `10.85 → 9.65 ms` (**`-11.1%`**)、QPS `+5.6%`，`TextGatedResidual` 算时 `90.54 ms (26.31%, n=1386) → 52.70 ms (16.11%, n=168)`。
  - `r2_c32_decode_2k`：ITL50 `21.43 → 19.88 ms` (**`-7.2%`**)、ITL99 `287.35 → 286.43 ms`（彻底消除尾刺）。
  - `r3_c64_decode_1k`：ITL50 `27.57 → 25.64 ms` (**`-7.0%`**)。
  - `r4_c4_prefill_16k`：TTFT50 `2028.92 → 2017.27 ms` (`-0.6%`)，零 Prefill 回退。
- **平滑 Rebase 至 `2026-12-24` 上游 `main`（合入 `#26603/#26605/#27003`）叠加实测**：L1 继续保持 `64/64` / `0.000000 KL` / `32/32` 精确一致，`c=1` QPS `+8.6%` / TPOT50 `-10.6%` / TTFT95 `-13.5%`，`c=32` TTFT50 `-15.5%` / ITL50 `-6.0%`，`16K` TTFT50 `-5.2%` / TTFT95 `-6.0%`。

### 1.2 64-AIV 连续切片持久化内核突破大 Batch Prefill 与中大 Batch ACLGraph Decode
- **物理定位**：拆解 `N=8192` 分解总耗时 `1,047.8 µs` 发现两个 GEMM 合计仅 **`182.7 µs`**（`mm_d=95.6 µs`, `mm_u=87.1 µs`），而 `_hc_combine_final_norm_segmented` 独占 **`588.7 µs`**（8,192 个程序每行重载 32 KiB `gamma` 产生 256 MiB 额外 HBM 读），`_hc_down_silu_inject` 独占 **`89.8 µs`**（单行 `num_warps=1` 启动开销 18× 于屋顶线）。
- **持久化连续切片设计（`NUM_PROGS = min(64, rows)`）**：每 AIV 核启动一次常驻程序，将 4 路 `gamma`（32 KiB）一次性钉入片上 UB 并按连续行切片扫描（消除跨行步长引起的 DRAM row-miss），同步将 `down_silu_inject` 按精确 256+4 列分块（`ROWS_STEP=16`）、`gate_mix` 改为连续持久化扫描（实测达 **`2.58–2.69 TB/s`** HBM 有效带宽）。
- **Atlas A5 (`64 AIV`) 实测微基准（全部 `max_abs_diff = 0.0000` 比特等价）**：
  - **Eager 大 Batch Prefill（`N >= 2048` 启用，避开 `N < 2048` Eager 启动开销谷）**：
    - `N=2048`：`CN 258.1→66.0 µs (3.91×)`、`SI 104.8→4.9 µs (21.4×)`、`GM 166.5→63.8 µs (2.61×)`，端到端 `354.2 → 241.0 µs` (**`1.47×`**)；
    - `N=4096`：端到端 `588.1 → 385.4 µs` (**`1.53×`**)；
    - `N=8192`：端到端 `1052.6 → 765.6 µs` (**`1.37×`**)；
    - `N=16384`：端到端 `1956.9 → 1507.0 µs` (**`1.30×`**)。
  - **`NPUGraph` Decode（零宿主发射开销）**：
    - `N=1 / 4`：保持分流多核 `CurDecNZ`（`28.3→18.8 µs 1.50×`, `33.4→20.8 µs 1.60×`；避免 `NewPersNZ` 在 `N=4` 仅用 4/64 核降至 `0.62×`）；
    - `N=16 / 32 / 64 / 128 / 256`：`NewPersNZ` 相对 Stock 达 **`1.44× / 1.35× / 1.38× / 1.44× / 1.76×`**（较 `CurDecNZ` 再提 `+8% ~ +20%`）。
- **2D `[4, 2048]` 连续突发升级（`v2_2d`，上游 `vllm-project/vllm-ascend#28171`）**：首轮 `v1` 实机 Re-Profile 显示 `for s in static_range(4)` 逐流存储导致 `_hc_combine_final_norm_persistent_kernel` 仅用到 `59% MTE2`（`N=8192` 耗时 `412.7 µs`）；改为单次 2D `[4, GROUP_DIM]` 连续加载/规约/写出后，单卡微基准提速 **`2.15×–2.87×`**（`N=2048: 67.0→31.1 µs`, `N=4096: 222.8→80.2 µs`, `N=8192: 439.5→153.3 µs`，达 **`2.78 TB/s`** 有效 HBM 带宽）。端到端单变量 A/B（`PERSISTENT=1, PREFILL_MIN_ROWS=2048`, `--gpu-memory-utilization 0.85`）实测：
  - **L1 一致性**：`64/64 (100.0%)` Top-1、`0/39` 高边际翻转、`Sym-KL = 0.000000`、`32/32 (100.0%)` QA 精确匹配、`4/4` 长文精确一致；
  - **四档 Re-Profile（`0` 错，全模型 NPU 计算耗时直降 `-8.18% ~ -15.96%`）**：`r1_c1` `dev_ms -8.18%` / `TTFT50 -1.6%` / `ITL99 -6.3%`；`r2_c32` `dev_ms -15.72%` / `TTFT50 -3.1%` / `TTFT95 -5.3%` / `ITL50 -2.1%`；`r3_c64` `dev_ms -15.18%` / **`QPS +9.7% (12.90→14.15)`** / **`TPOT50 -11.2%`**；`r4_c4_16k` `dev_ms -15.96%` / **`QPS +9.9%`** / **`TTFT95 -9.8%`**；`TextGatedResidual` 热点占比从 `28.2%`（`770.9 ms`）骤降至 `8.5%`（`195.1 ms`，`_hc_combine_final_norm_persistent_kernel` 实机 `135.5 µs`、`mte2=88.5%`、`vec=78.2%`）。
- **互斥反例（`#27951` vs `FUSED_SHARED_GATE + multistream_overlap_shared_expert`）**：`TP=1` 下已开启共享专家多流重叠与融合门控时，叠加单流 `#27951` 会破坏并行重叠产生负收益，应互斥使用。

---

## 二、Atlas A5 `FUSED_CATEGORICAL_SAMPLING` 21 点硬件实证
- 在 Ascend 950DT（`64 AIV`）上对 `_categorical_sample_main` 的两核回退 vs 单核 `_fused_sample_kernel` 完成全覆盖验证（`Vocab ∈ {151936, 152064, 248320}` × `B ∈ {1, 4, 16, 32, 64, 128, 256}`）：
  - **输出一致性**：21 组 **`1,002 / 1,002 (100.0%)`** 采样 token ID 逐位一致；
  - **性能收益（零回退）**：`1.07× – 1.97×`（`Vocab=248,320` Qwen4 词表下 `B=1: 1.85×`, `B=4: 1.97×`, `B=32: 1.79×`, `B=128: 1.14×`, `B=256: 1.10×`），可安全在 A5 `HardwareProfile` 中启用。

---

## 三、32 卡跨机 `RouteServer V5` 超线性相变与 8 卡无人值守闭环潮汐

### 3.1 32 卡跨 4 机（`16P + 16D DEVICE_URMA`）`apc+abc6` vs `sr-bring`（`2,560/2,560`, `0` 错）
| 阶段（并发/请求数） | 原生 `apc+abc6` | RouteServer V5 `sr-bring`（零旋钮） | 提升幅度 |
| :--- | :--- | :--- | :--- |
| **P1 Zipf-64 10K 风暴** (`c=256`, 512 req) | `16.06 QPS`, TTFT95 `27,925.8 ms` (稳态 `22,703.6`), TPOT95 `18.81 ms` | **`176.00 QPS`**, TTFT95 **`1,712.4 ms`** (稳态 **`1,617.2`**), TPOT95 **`15.66 ms`** | **QPS `10.96×`**, TTFT95 **`16.31×` 更低**, TPOT95 `-16.7%` |
| **P2 座舱 4K 热点前缀** (`c=256`, 512 req) | `114.15 QPS`, TTFT95 `2,649.8 ms` (稳态 `2,591.3`), TPOT95 `21.62 ms` | **`222.09 QPS`**, TTFT95 **`1,229.0 ms`** (稳态 **`1,111.5`**), TPOT95 **`17.56 ms`** | **QPS `1.95×`**, 稳态 TTFT95 **`2.33×` 更低**, TPOT95 `-18.8%` |
| **P3 回落快照** (`c=128`, 256 req) | `107.89 QPS`, 稳态 TTFT95 `1,404.5 ms`, TPOT95 `15.79 ms` | **`139.84 QPS`**, 稳态 TTFT95 **`864.0 ms`**, TPOT95 **`14.27 ms`** | **QPS `+29.6%`**, 稳态 TTFT95 `-38.5%`, TPOT95 `-9.6%` |

- **超线性规模律**：随着规模从 8 卡 → 16 卡（`3.29×`）→ 32 卡（**`10.96×`**），纯前缀亲和调度在 Zipf 长尾分布下的热节点排队雪崩呈超线性恶化，而有界不对称度（`max-slack`）+ 在线 `auto-fanout` 保持近线性扩展。

### 3.2 8 卡与 16 卡跨双机无人值守闭环潮汐 + 真实故障自愈
- **8 卡单机无人值守闭环潮汐（`1,673/1,673`, `0` 错）**：60 秒无中断三段潮汐波（`P1 249 ok 15.56 QPS → P2 1,068 ok 44.50 QPS → P3 356 ok 17.80 QPS TTFT95 1,713.54 ms TPOT95 11.18 ms`），自主执行 `2× P→D`（`6 ms`, `rem=0`）与 `2× D→P`（`5–52 ms`, `rem=0`）。
- **16 卡跨双机（`6P+2B` + `2B+6D DEVICE_URMA`）闭环潮汐 + 真实条件摘除故障自愈（`5,924/5,924`, `0` 错）**：四阶段全程不停流（`P1 348 ok 18.23 QPS → P2 2,992 ok 119.20 QPS TTFT95 743.4 ms → P3 800 ok 38.23 QPS TPOT95 10.28 ms → P4 1,784 ok 107.55 QPS TTFT95 711.4 ms`），无人值守完成 **`20/20` 次跨机优雅排空热切**（`12× P→D` + `8× D→P`，`5–571 ms`，`remaining_inflight=0`）；线上调用 `POST /cluster/instance/leave/conditional` 摘除故障 Decode 节点 `d5` 仅 **`2.7 ms` 返回 `HTTP 200`**，跨机 4 张 `kv_both` 弹性卡在 **`52–100 ms`** 内自动补位完成零错自愈。
- **跨厂商复现 · NVIDIA H800 141GB 单机 `2P+2D`（`Qwen4-35B-A3B-FP8`, `NixlConnector` NVLink, `0` 错）**：同炉对比 `Arm1 (apc+abc6)` vs `Arm2 (RouteServer V5 sr-bring)` 叠加 `nvidia-smi` 1s 物理功耗采样，验证调度相变红利 100% 跨芯片复现且在满血水位进一步放大：
  - **H800-P0 (`--enforce-eager`)**：P1 Zipf-32 10K (`c=64`) QPS `15.26 → 20.76` (**`+36.0%`**)、`out tok/s +38.5%`、物理能效 `208.6K → 277.4K tok/MW` (**`+32.9%`**)、TTFT P95 `3,140 → 1,619 ms` (**`-48.4%`**)、TPOT P95 `171 → 105 ms` (**`-38.6%`**)；P2 座舱 4K TTFT P95 `-23.7%` / TPOT P95 `-17.6%`；P3 `d1` 条件离场 **`3.5 ms` 零丢包**。
  - **H800-P1 (`P` eager + `D` `FULL_DECODE_ONLY` CUDA Graph)**：Decode CUDA Graph 直接让同调度 QPS 翻倍（P1 `20.76 → 43.33, +108.7%`；P2 `20.21 → 42.22, +108.9%`），同时将 `sr-bring` 相对 `apc+abc6` 的调度红利进一步放大至 **P1 Zipf-32 `c=64` QPS `25.28 → 43.33`（`+71.4%`）、`out tok/s +69.2%`、物理能效 `270.2K → 440.5K tok/MW`（`+63.0%`）、TTFT P95 `4,023 → 1,486 ms`（`-63.1%`）、TPOT P95 `76.7 → 57.4 ms`（`-25.1%`）**；P2 座舱 4K 达 `504.2K tok/MW (+5.9%)`、TTFT P95 `-17.4%`、TPOT P95 `-24.0%`；P3 `d1` 条件离场仅 **`0.9 ms` `HTTP 200` 零丢包**。
  - **负例证伪 · H800-P2A（在 P1 上叠加双端 `MTP=2`）**：实测 `D0` 接受率仅 `56.8%–74.5%`（第 2 草稿 token `0.43–0.63`），导致相对 P1 无 MTP 组合 **P1 QPS 持平（`43.33 → 43.91, +1.3%`）但 TPOT P95 恶化 `+59.7%`（`57.4 → 91.7 ms`）、`tok/MW` 腰斩 `-49.3%`（`440.5K → 223.2K`）**，P2 座舱 TPOT P95 恶化 `+75.0%`、`tok/MW -51.6%`（且 NIXL KV region 配对迫使 Prefill 也须承载 MTP 层承担额外 TTFT 税）；同期 `sr-bring` 相对 `apc+abc6` 仍保持 **`+109.7%` QPS / `-70.9%` TTFT95** 稳健优势。**定论**：H800 满血最优为 **P1（`FULL_DECODE_ONLY` CG + `sr-bring`，无 MTP）**；另沉淀 `NIXL` + MTP 三坑（`enforce_handshake_compat:false`、双端开 MTP、`probe.readiness=0`）及 `abc6` 冷启动黑名单级联修复（压测前 6–8 条顺序 prewarm）。
  - **27 轮完整原始 JSON 复测定论（取代早期单轮与两轮转录口径）**：使用 `gpu_fair_sweep@724dda3` 在 4 张活跃 GPU `[0,1,4,5]` 上完成 5 组配置 × 3 轮（共 27 份完整原始 JSON，全轮次 `0` 错）：汇总 6 轮满血 CUDA Graph（`P1 CG` 3 轮 + `P3-control` 3 轮，Zipf-32 10K `c=64`），`sr-bring` 相对 `apc+abc6` 有效吞吐 **`+32.9%`**（`31.34 → 41.65 QPS`，区间 `36.20–47.41`）、TTFT P95 **`-41.8%`**（`2,685 → 1,563 ms`）、TPOT P95 **`-21.9%`**（`72.6 → 56.7 ms`）、物理能效 **`+26.9%`**（`418.3K → 531.0K tok/MW`）；共享座舱 4K 热点基本持平（`47.9 → 47.1 QPS`，TTFT95 `1,487 → 1,364 ms`）；3 轮 `P3-leave` 在线条件离场均在 **`1.4–3.0 ms`** 返回 `HTTP 200 accepted` 且 `0` 丢包（单 D 留存仍扛住 `27.95 QPS`）；3 轮 `P2A MTP=2` 彻底证伪乘数假设（相对 P1 CG：TPOT95 恶化 `+65.7%`、`tok/MW -46.3%`）。**定论**：H800 满血最优为 **CUDA Graph + `sr-bring`（无 MTP）**，且任何 H800 结论均需 ≥3 轮原始 JSON 归档与区间披露。

### 3.3 Loop #3 / #4 算子深水区与 8 卡 `DP=8 EP=8` MegaMoE 实证（Atlas A5 950DT）
- **胜出 · QSA/Qwen3-VL/Qwen3.5 通用 `split_qkv_rmsnorm_mrope_kernel` 向量化重构（[`vllm-ascend#28175`](https://github.com/vllm-project/vllm-ascend/pull/28175)）**：循环外提升 mRoPE 掩码与权重 FP32 转换 + Gate 原生 BF16 2D 直读直写（零 FP32 往返与 UB 挤占）+ 纯文本 `t==h==w` 两路无掩码快路径 + 直接半宽旋转（净删 123 行）。A5 `NPUGraph` 纯设备实测：**纯文本 `N=1..192` 加速 `1.06×–1.47×`、`N=2048..8192` 加速 `2.42×–2.54×`（`397.0 → 157.0 us`）**，**纯多模态加速 `1.02×–1.24×`**，`54/54` 上游 NPU 算子单测通过；全模型 E2E Re-Profile：`64/64 (100.0%, 0.0000 Sym-KL)` L1 比特级一致，该算子从四态 Top-20 热点彻底消失（`r4` 16K TTFT P50 `-4.6%`，`r3` c=64 TTFT P50 `-3.4%`，`r2` c=32 QPS `+7.0%`）。
- **胜出 · QSA 压缩缓存 `qsa_compressed_cache.py` 64 核持久化 + 2D 4-tap 突发读（[`vllm-ascend#28176`](https://github.com/vllm-project/vllm-ascend/pull/28176)，`bit_diffs=0`）**：原核按 `(rows,)` 启动（8K chunk 启 8,192 核且 `COMPRESS_RATIO=4` 下 75% 空转、每行重读 `norm_weight` 且 12 次分段 load），重构为 `<= 64` 核持久化 + 权重常驻 UB + 连续 `[4, 128]` 2D 突发加载 + 保持 `(1, 128)` `axis=1` 归约序。A5 `NPUGraph` 实测：**BF16 `1.49×–5.06×`（`177.4 → 35.1 us`）**、**FP8 E4M3 `1.17×–5.30×`（`242.5 → 45.8 us`）**，全 10 点 `bit_diffs=0 / scale_err=0.000000`，通过上游全部 `30/30` 严格 `rtol=0, atol=0` 测试；全模型 2 卡 E2E 实测 `64/64 (100%, 0.0000 KL)`，`r4` 16K 总算时 `-1.25%`（目标核掉出 Top-20），`r2` c=32 QPS `+2.8%` / TPOT50 `-13.2%`。
- **胜出 · GDN 混批零拷贝切片 + 直写 Split-Norm（[`vllm-ascend#28183`](https://github.com/vllm-project/vllm-ascend/pull/28183)，跨 A2/A3/A5 通用，`0` bit diff）**：MTP 混批场景中，原路径每步执行设备侧 `repeat_interleave + argsort`，且 30 层 GDN 每层触发 8 次 `GatherV2`（含 `num_decodes==0` 下 2 次死读）+ 临时 `merged_out` 分配 + 2 次低效 `IndexPutV2`（`mte2=2.1%`）。新增宿主侧连续区间探测 `_contiguous_spec_token_slices`（对非连续/自适应验证 fail-closed 回退），零拷贝切片 `mixed_qkv/a/b/g/beta` 并直接对两半段调用行独立 `self.norm.forward_oot(..., out=core_attn_out[slice])`。A5 微基准 **`3.10×–3.14×`**（`259.1 → 82.7 us/layer`，每 30 层步省 **`5.29 ms`**，`0` bit diff）；2 卡 E2E 实测：`64/64 (100%, 0.0000 KL)` L1 比特一致，**`r2_c32` 总算时 `-2.33%` (`-54.7 ms`, `-2,430` kernels)**、**`r3_c64` 总算时 `-2.37%` (`-59.2 ms`, `-2,431` kernels, `GatherV2` 掉出 Top-20, QPS `+4.6%`, `out_tok/s +7.0%`, `TPOT95 -8.8%`)**。
- **胜出（带拐点边界）· 8 卡单机 `DP=8 EP=8` CANN MegaMoE MXFP（`enable_fused_mc2=2` vs `0`）**：在 Qwen4-35B-A3B-w4a8-mxfp（`ep_world_size=8`，32 experts/die）上全量实测 `0` 错，确定性贪婪输出 **`16/16 (100%)` 逐字一致**：中低到中高并发全面胜出——`c8_short` QPS **`+29.1%`**（TPOT95 `-24.2%`）、`c64_4k_warm`（座舱/共享 4K）QPS **`+23.9%`**（`11.94 → 14.80`, TTFT50 `-16.1%`, TPOT95 `-15.0%`）、稳态 `prof_c64` QPS **`+32.3%`**（`42.09 → 55.69`, TTFT50 `-40.8%`, TPOT95 `-28.5%`）；但在极端饱和 `c256_short` 出现 `-8.6%`（`128.4 → 117.4 QPS`），且在混合长 Prefill 商业负载（`CC-Bench v1`）下 `enable_fused_mc2=2` 会使整体吞吐反跌 `-18%`，根因是 `enable_fused_mc2=2` 自动关闭 `multistream_overlap_shared_expert` 且全局 EP 栅栏阻塞未在 prefill 的 7 张解码卡。去掉 `enable_fused_mc2=2`（`mc2=0`）后，`S1_kernel_opt_dp8` 相对 Pure Stock `B0_dp8` 立即翻正（`c=32` offered `1.78→1.93 +8.4%`, goodput `0.03→0.10 3.3×`, TTFT95 `14,176→7,995 ms -43.6%`, tok/MW `80.0K→90.4K +13.0%`；`c=128` goodput `0.18→0.28 +55.6%`），但共置 `DP=8 EP=8` 仍受限于全局 EP 同步硬天花板（SLA 仅 `5.0%`, TPOT95 `122.9–179.4 ms`）。
- **干净否决 · Shared Expert BF16 `SwiGlu [M, 1024] -> [M, 512]` 独立 Triton 替换**：原生 `torch_npu.npu_swiglu` 在 `M=1..8192` 全段处于 `11.9–13.3 us` 启动底噪，独立持久化 Triton 核需 `17.0–18.0 us`（`0.69×–0.77×`），验证单算子替换无收益，须依赖算子融合或图级优化消解。

### 3.4 Loop #6 / #7 / #8 算子持久化、上游边界验真与 `CC-Bench v1.1` P/D 优先级调度（Atlas A5 950DT）
- **胜出 · Loop #6 共享专家 Gate+Add + GDN 融合准备持久化（[`vllm-ascend#28188`](https://github.com/vllm-project/vllm-ascend/pull/28188)）**：在 A5 `64 AIV` 下持久化融合 `fused_gdn_prepare` 与 `moe_gate_add`（`VLLM_ASCEND_FUSED_SHARED_GATE=1`），并在同炉对比中证实其已完全覆盖单流 `PR #27951`（`VLLM_ASCEND_HC_DELAYED_MOE_ADD` 叠加实测全四态 NPU 算时 `-0.08% ~ -0.22%` 持平，`64/64` L1 比特一致，属已被取代的冗余开关）。
- **胜出 · Loop #7 `layernorm_gated.py` 分块持久化 RMSNorm（[`vllm-ascend#28194`](https://github.com/vllm-project/vllm-ascend/pull/28194)）**：消除 `layer_norm_fwd_npu` 按行发射开销与 `weight` 重复 HBM 读，同机 2 卡 Re-Profile `64/64 (100%, 0.0000 KL)`，`r1/r2/r3/r4` QPS 均正增益（`r3 c=64 QPS 14.79→15.87 +7.3%`, `TTFT50 1,131→1,048 ms -7.3%`, `TPOT50 103.9→97.2 ms -6.4%`）。
- **胜出 · Loop #8 `triton_ple.py` 64 核持久化 + 3-Tap 移位寄存器 Prefill Conv（[`vllm-ascend#28220`](https://github.com/vllm-project/vllm-ascend/pull/28220)）**：对 `K=4, dilation=1` 因果卷积采用寄存器 3-tap 滑窗（消除 4× 重复 `x` HBM 读），单算子提速 **`4.47×–6.77×`**；2 卡 E2E Re-Profile `64/64 (100%, 0.0000 KL)`，`_ple_conv_kernel` 从 `17.252 ms` 彻底跌出 Top-20，`r1/r2/r3` 总 NPU 算时全部下降（`-0.25% / -0.56% / -0.28%`），`r4` 16K `TTFT50` `1,658→1,453 ms` (**`-12.4%`**)。
- **胜出 · `AscendQSAMetadataBuilder.supports_draft_decode_metadata_update` 全闭环（[`vllm-ascend#28296`](https://github.com/vllm-project/vllm-ascend/pull/28296)，关闭 RFC `#28166`）**：首轮仅开启草稿图内原地刷新 `prepare_qsa_lengths` 时虽消除回退告警并削减 `1,995–3,655` 碎片核，但逐核 CSV 溯源定位到跳过步骤 1 急切重建同时遗漏了 `LightningIndexerV2Metadata`（`15→0`）与 `GenericBlockSparseAttentionMetadata`（`51→36`），导致 4 条长文出现 `1/4` 尾字差异。补全方案在 `AscendQSAMetadataBuilder.__init__` 内仅对非 DCP/非 PCP/非 HiSparse 标准实例启用原地更新（子类保持 fail-closed），并在 `AscendTargetDependentARSpeculator._update_draft_decode_metadata()` 尾部追加 `self.model_state.qsa_prepared_input_adapter.prepare_attention_metadata(attn_metadata, full_graph=True)` 同步刷新片上 QLI/GBSA 持久缓冲。A5 2 卡实测：**`MTP=2` 与 `MTP=3` 双档合计 `16/16`（`4,553/4,553` + `4,438/4,438` 字符长文 + 贪婪）`100%` 比特级精确一致**；`MTP=2` `1k_c16` QPS **`+10.25%`** / TTFT95 **`-44.4%`**；`MTP=3` 全三档 `ITL P50` 均提速（`c=1`: `-3.00%`, `TPOT50 -2.95%`, `tok/s +3.22%`；`c=32`: **`QPS +8.16%`**, **`TPOT50 -16.41%`**, `ITL50 -1.59%`；`c=64`: `ITL50 -0.99%`），零卡 CPU 单测 `31/31` 通过。
- **胜出 + 公平性避坑 + 跨代拐点律 · 商业综合基准 `CC-Bench v1.1` 双机型同源阶梯（Atlas A5 `648228eb5ba7` & Atlas A3 `d773baee928a`，统一单分支 `92b59f88ac`，冷隔离种子 `20261224+c` + 32 请求公平热身 + Run-Manifest 归档）**：
  - **关键公平性避坑（同种子热缓存污染反例）**：早期同机热态测试复用了 `seed=42` 且 `/reset_prefix_cache` 在未设 `VLLM_SERVER_DEV_MODE=1` 时返回 `404`，使后测的引擎侧 `--scheduling-policy priority`（SJF）意外跑在 `100%` 预热前缀缓存上（虚报 `c=64` `22.32 QPS / 92.8% SLA`）。改用 `cc_fair_sweep.py` 强制不重叠冷种子后彻底还原物理真相：引擎侧静态优先级抢占（`a5_s4_pd_v6_sjf`）在冷饱和 `c=128` 反将 `Slice B` 饿死至 `0%`（有效吞吐跌至 `7.90 QPS`），**反证路由侧软快车道（`RouteServer V6`）在冷饱和下以 `15.61 vs 7.90 QPS (+97.6%)` 碾压引擎侧静态抢占**。
  - **Atlas A5 (`950DT`, 8 卡，全阶 `0` 错，除 `B0 c=128` 崩溃)**：
    - `a5_b0_stock`（Pure Stock `DP=8 EP=8`）：`c=32` `0.08 QPS (3.8%)`、`c=64` `0.49 QPS (14.0%, TPOT95 139.7ms)`、`c=128` 崩溃（`240/240`）；
    - `a5_s1_clean`（Clean `92b59f88ac`, `HardwareProfile=2048` 自动解析）：`c=32/64/128` 达 `0.07 / 0.13 / 0.22 QPS`（`c=128` 零错存活，但共址 `DP=8` 下 `TPOT95 120–218ms` 无法突破 SLA 墙）；
    - `a5_s2_pd_apc`（`5P+3D DEVICE_URMA` + Stock `apc+abc6`）：`c=32/64/128` 跃升至 **`7.52 / 14.64 / 10.82 QPS`**（`TPOT95 8.1–11.2ms`，`1.01M tok/MW`）；
    - `a5_s3_pd_v6`（**`RouteServer V6 sr-bring + Soft Express Lane`**，上游 `InferTurbo/RouteServer#31`）：`c=32` **`9.08 QPS (+20.7%)`**、`c=128` **`15.61 QPS (+44.3% vs S2, 71× vs S1)`**、**`TTFT95 7,272 → 1,957 ms (-73.1%)`**、**`1.237M tok/MW (+22.7%)`**；
    - `a5_s3_ec_cpu`（`S3 + AscendECCPUConnector 2 GiB` + 泊松 `18 QPS` 实时热切，上游 `InferTurbo/RouteServer#32`）：`c=64` 座舱分片 `Slice C` SLA **`54% → 68% (+14pp)`**；泊松 `18 QPS` 达 **`12.22 QPS (80.5% SLA, 0 错)`**，盘中实时 `b1` `prefill→decode` 热切仅 **`53 ms` 排空、`0` 在途丢包**。
  - **Atlas A3 (`910C`, 8 卡，全阶 `0` 错) 与跨代 `sr-bring` 饱和拐点律**：
    - `a3_b0_stock` / `a3_s1_clean`（共址 `DP=8 EP=8`）：`c=32/64` 仅 `0.06 / 0.06–0.07 QPS`（`1.9%–3.3%` SLA，`TPOT95 123–162ms`；`S1` 令 `c=64 TTFT95` 降 `-16.6%`）；
    - `a3_s2_pd_apc`（`5P+3D MooncakeConnectorV2` + `apc+abc6`）：`c=32` **`4.44 QPS (64.2% SLA, 74× vs Stock, TPOT95 19.6ms, 1.12M tok/MW)`**、`c=64` **`5.46 QPS (52.5% SLA, 91× vs Stock, TTFT95 1,673ms, 1.81M tok/MW)`**；
    - **跨代饱和拐点负例（`a3_s3_pd_v6` / `a3_s3b_pd_v6_a3tuned`）**：在未达 `c=128` 饱和的冷种子 5-P 池上（`apc` 本身 `TTFT95=1.67s` 未过载），`sr-bring` 预留 20%–40% P 卡给软快车道或容忍 `max-slack` 反会削减冷 Prefill 可用槽位（`c=64` 有效吞吐 `5.46 → 3.85 / 2.73 QPS`），同时 Decode 侧 `sr-bring` 仍稳定压低 `TPOT95`（`25.1 → 24.1 ms` / `19.6 → 19.2 ms`）。**定论**：`sr-bring` 软快车道应保持 opt-in，在 Prefill 过载或高偏斜 Zipf 洪峰时启用（A5 `c=128` `+44.3%`、32 卡 Zipf `10.96×`），未饱和小池冷流直接用 `apc` 即可。
- **Atlas A5 `950DT` 硬件指纹实测基线**：双路 `Kunpeng 950 7592C @ 2.3GHz`（`192 vCPU`）、`HDK 25.1.rc3.2`、单 Die `96 GiB HBM` / `64 AIV`、实测设备内 HBM D2D 带宽 **`3.34 TB/s`**。
- **NVIDIA H800 `141GB` 跨厂商节点实测指纹基线（修正早期 `~3.23 TB/s` 估算）**：`nvidia-smi` 品牌为 `NVIDIA H800`（中国区 vBIOS），`torch.cuda.get_device_name()` 识别为 `NVIDIA H200`（PCI `0x233510DE / 0x18BE10DE`，Driver `580.126.20` / CUDA `13.0`，`700 W`），显存 **`143,771 MiB (≈141 GB HBM3e @ 3201 MHz)`**、实测单卡 HBM 有效带宽 **`4.242 TB/s`**（PyTorch 2GB BF16 `dst.copy_(src)` 50 次中位 `1.013 ms`，约为标准 H200 `4.8 TB/s` 的 `88%`，非标准 H800 `3.35 TB/s`），机内 NVLink 为 H800 出口缩减级 **`18 × 26.562 ≈ 478 GB/s`（NV18 NVSwitch 全互联）**，宿主双路 Intel Xeon Platinum `8458P`（`176` 逻辑核，2 NUMA，`2.0 TiB` RAM）。跨硬件归一须按 `4.242 TB/s HBM + 478 GB/s NV18` 实测口径对标。

### 3.5 Atlas A5 全量 `2,374` 题 MME 6 臂（`14,244` 次评测）精度法医与标量 `tl.sigmoid` 避坑铁律
- **实验设置**：同机 8 卡 Atlas A5、冻结镜像与模型（`Qwen4-35B-A3B-w4a8-mxfp`, `enable_thinking=false`, `max_tokens=2048`, 全 6 臂 `errors=0, unparsed=0`），先复测确认满配栈跌出 `G0 ±2σ`（`[2162.5, 2209.9]`）后执行二元逐项剥离：
  - **Pure Stock `B0`**：**`2,174.55`**（Perception `1,548.48` / Cognition `626.07`，全题正确 **`1,863/2,374 (78.48%)`**）。
  - **满配 `Loop #2–#8 + weight_nz_mode=2`（关闭 `VLLM_ASCEND_FUSED_SHARED_GATE`）**：**`2,158.66`**（Perception **`1,549.01 > Stock`**，全题正确 **`1,861/2,374 (78.39%)`**，逐题净差仅 **`-2 / 2,374` (`73 胜 vs 75 负`, `-0.08%` 零系统偏差)**，中位时延 `1,120.0 ms`）。
  - **纯 `Loop #2–#8`（`nz=0, FUSED_SHARED_GATE=0`）**：**`2,154.16`**（全题正确 **`1,861/2,374 (78.39%)`**，逐题净差 **`-2 / 2,374` (`62 胜 vs 64 负`)**，中位时延 `1,236.6 ms`）——证明全部 8 个上游算子 PR（`#28171/#28175/#28176/#28183/#28188/#28194/#28220`）与 `weight_nz_mode=2` 均无系统精度偏移。
  - **反例捕获 · 单独开启 `VLLM_ASCEND_FUSED_SHARED_GATE=1`（`fused_shared_expert_gate.py`）**：三连实测均稳定掉点 **`-20.5 ~ -38.9` 分**——`gate_only = 2,138.19`（`1,850/2,374`, 净掉 **`-13` 题**）、`cand1 = 2,137.58`（`-14` 题）、`rep2 = 2,135.66`（`-21` 题），且中位时延反慢 `+57 ms`（`1,177.2 vs 1,120.0 ms`）。
- **物理根因（通用 Triton-Ascend 避坑铁律）**：`fused_shared_expert_gate.py` 中 `logit = tl.sum(x * w, axis=0)` 触发 0-D 标量 `tl.sigmoid(logit)` 降低路径，绕过矢量 `BLOCK_M=8` BF16 中间舍入保留（即上游 `moe_gate_add.py` 注释所警示的标量 lowering 丢舍入隐患），在 40 层 MoE 累积放大导致多模态 MME 净掉 `13–21` 题，同时因等待 `routed_output` 破坏共享专家与路由专家的双流重叠。**定论**：永久弃用 `VLLM_ASCEND_FUSED_SHARED_GATE=1`，一律采用 `PR #28188` 矢量持久化 `moe_gate_add.py`（`BLOCK_M=8`）。

---

## 四、可复用工程排障 Playbook（已踩坑定论）
1. **共享 `TORCH_EXTENSIONS_DIR` 的 `_FileBaton` 死锁**：容器在 JIT 编译 CANN C++ 扩展（如 `union_sparse_gen_launch`）中途被杀后，会在缓存目录遗留空 `*/lock` 文件及无 `.so` 的残缺目录，导致后续共享该目录的容器在 `hrtimer_nanosleep` 永久挂死。**修复**：容器启动前强制清理 `rm -f "$TORCH_EXTENSIONS_DIR"/*/lock` 并删除不含 `.so` 的残缺子目录。
2. **共享宿主机容器严禁 `--pid=host` + `sleep infinity`**：共享节点上他人清理脚本常执行 `pkill -f "sleep infinity"`，若容器开启 `--pid=host` 会令 PID 1 暴露在宿主机命名空间并被静默 `SIGTERM (Exit 143)`。**修复**：去掉 `--pid=host`，常驻入口改用 `--entrypoint tail <img_id> -f /dev/null`。
3. **预构建容器覆盖 `vllm_ascend` 源码禁忌**：严禁 `rm -rf vllm_ascend` 后再解压源码包，否则会误删容器预编的 `_build_info.py` 与 `vllm_ascend_C*.so` 导致 `ImportError`；必须使用就地覆盖解压（`tar -xzf ... vllm_ascend`）。
4. **跨机 `DEVICE_URMA` 单节点硬件端点异常**：若特定节点初始化报 `HcommEndpointCreate failed, ret: 15 (protocol=UBC_CTP)`，属该机 UB 端点状态异常，应将其从跨机 URMA 拓扑隔离（单卡本地推理不受影响），直至驱动/端点重置。
5. **RouteServer 跨厂商 PD（NVIDIA `NixlConnector` & Ascend `MooncakeConnectorV2`）与同机多端口必配项**：
   - 多引擎共用同 IP 不同端口时，必须设 `collect_from_uniq_ip: false`；条件摘除接口请求体必须携带 `expected_routes`（含 `ip`/`port`/`role`）。
   - **NVIDIA `NixlConnector` 同样必须在 `pd_separate.yaml` 中加入 `- vllm_ascend_prepare_request`**：原生 `prefill_prepare_request` 会清除 `kv_transfer_params`，缺失该钩子会导致 `kv_producer` 不返回 `remote_block_ids`（流式直接 500 `kv transfer params is null`，非流式静默退化为 Decode 重算）。
   - **NVIDIA H800 + Qwen4 混合模型 + `NixlConnector` 容器四连护栏**：① `VLLM_SSM_CONV_STATE_LAYOUT=DS`（满足 NIXL Mamba 3-read `dim-first` 断言）；② `--engram-config '{"cpu_offload":false,"dp_shared_memory":false}'`（将单引擎宿主 `shmem` 从 `~40 GiB` 直降至 **`3 GiB (-92%)`**）；③ `--shm-size=16g` + `UCX_TLS=self,cuda_copy,cuda_ipc,tcp`（排除 UCX `mm` transport 规避默认 64MB `/dev/shm` 下 `uct_mm_iface` 段错误）；④ `UCX_RCACHE_MAX_UNRELEASED=1024`。
6. **共享多卡节点防启动风暴**：同机冷启动 8 路大模型+编译时，应设 `OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=4 TORCHINDUCTOR_COMPILE_THREADS=4` 并先单卡热身落盘共享编译缓存，再错峰扩卡；在平台已预留大页内存（如 HugePages 1.85 TB）导致宿主 `MemAvailable` 受限的节点上，应串行 1-by-1 启动并设 `MemAvailable >= 30 GiB` 硬门槛保护同机平台服务。
