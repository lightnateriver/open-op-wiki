---
title: "Ascend 950DT (Atlas A5) TextGR [260->272] 双态持久化融合、Fused Sampling 21 点验证与 32 卡 RouteServer V5 超线性相变复盘"
domain: inference
granularity: L4
accelerator: npu
chip: 950
interconnect: [single-card, hccs, roce]
bottleneck: [compute, memory-bw, launch-bound, comm-bound, cpu-bound]
model_arch: moe
hardware: "1–4 nodes × 8× Ascend 950DT (Atlas A5, 96 GiB HBM/Die, 64 AIV/Die, 384 vCPU ARM64, 1.5 TiB RAM, UB/RoCE DEVICE_URMA)"
stack: "CANN 9.3.0.P253 + vLLM 0.35.0 / vLLM-Ascend (2026-12-24 main) + MemFabric DEVICE_URMA + RouteServer V5 (sr-bring + closed-loop tidal)"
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

### 3.2 8 卡无人值守闭环潮汐自动变身（`1,673/1,673`, `0` 错）
- 60 秒无中断三段潮汐波（`P1 249 ok 15.56 QPS TPOT95 11.38 ms → P2 1,068 ok 44.50 QPS TPOT95 24.00 ms → P3 356 ok 17.80 QPS TTFT95 1,713.54 ms TPOT95 11.18 ms`），零人工 API 干预，控制器自主执行 `2× P→D`（排空耗时 `6 ms`, `rem=0`）与 `2× D→P`（`5 ms / 52 ms`, `rem=0`）全无损切换。

---

## 四、可复用工程排障 Playbook（已踩坑定论）
1. **共享 `TORCH_EXTENSIONS_DIR` 的 `_FileBaton` 死锁**：容器在 JIT 编译 CANN C++ 扩展（如 `union_sparse_gen_launch`）中途被杀后，会在缓存目录遗留空 `*/lock` 文件及无 `.so` 的残缺目录，导致后续共享该目录的容器在 `hrtimer_nanosleep` 永久挂死。**修复**：容器启动前强制清理 `rm -f "$TORCH_EXTENSIONS_DIR"/*/lock` 并删除不含 `.so` 的残缺子目录。
2. **预构建容器覆盖 `vllm_ascend` 源码禁忌**：严禁 `rm -rf vllm_ascend` 后再解压源码包，否则会误删容器预编的 `_build_info.py` 与 `vllm_ascend_C*.so` 导致 `ImportError`；必须使用就地覆盖解压（`tar -xzf ... vllm_ascend`）。
3. **跨机 `DEVICE_URMA` 单节点硬件端点异常**：若特定节点初始化报 `HcommEndpointCreate failed, ret: 15 (protocol=UBC_CTP)`，属该机 UB 端点状态异常，应将其从跨机 URMA 拓扑隔离（单卡本地推理不受影响），直至驱动/端点重置。
4. **RouteServer 同机多引擎配置陷阱**：多引擎共用同一 IP 不同端口时，必须将 `metrics_config_vllm_0.11.0.yaml` 中 `collect_from_uniq_ip: true` 改为 **`false`**，否则仅采集单端口；调用 `/cluster/instance/leave/conditional` 时请求体必须携带 `expected_routes` 映射（含 `ip`/`port`/`role`），否则返回 HTTP 400。
5. **共享多卡节点防启动风暴**：同机冷启动 8 路大模型+编译时，应设 `OMP_NUM_THREADS=4 MALLOC_ARENA_MAX=4 TORCHINDUCTOR_COMPILE_THREADS=4` 并先单卡热身落盘共享编译缓存，再错峰扩卡，防止宿主 CPU/内存 thrashing 阻断 SSH 与同机常驻服务。
