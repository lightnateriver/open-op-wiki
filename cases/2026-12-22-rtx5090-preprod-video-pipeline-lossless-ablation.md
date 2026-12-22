---
title: "8×8 RTX 5090 全非 4K 离线视频质检、重编码与 2B VLM 向量化管线严格零损多轮消融复盘"
domain: data-pipeline
granularity: L4
accelerator: [gpu, cpu]
chip: [5090, x86, intel-f6m173]
interconnect: [pcie, numa]
bottleneck: [compute, cpu-bound, io-bound, memory-cap, launch-bound, os-sched]
model_arch: [vlm, dense, data-only]
hardware: "8 nodes × 8×NVIDIA RTX 5090 (64 GPUs, 32GB GDDR7, PCIe, 2 NVDEC / 3 NVENC per GPU) + 264 vCPU Intel x86_64 Family 6 Model 173 (cgroup quota 260 cores, 1.4 TiB RAM/shm)"
stack: "Ray Cluster / local-mp + PyTorch 2.10.0+cu128 + CUDA 12.8 + Driver 580.126 + PyNvVideoCodec 2.2.3 + PyAV + 常驻 NVENC C++ 库 + SQLite + Lance"
os_env: "Linux x86_64 KVM 虚拟化容器（cgroup v1/v2 配额 260 核，虚拟 PCI 桥暴露 GPU numa_node=-1）"
workload: "多档冻结非 4K 离线视频集：短视频 T1（≤10m）12k（597.73h）/ 24k（1,196.40h）/ 3,000h（74,695 源 / 201.5 万 clips）；中视频 T2（10–30m，334.67h）；长视频 T3（>30m 含 >60m，412.95h）；混合非 4K（T1+T2+T3+方屏/4:3 ≤1920）498.14h 与 3,000.04h（47,380 源 / 259.5 万 clips）；另含 2k 诊断子集与 375 节点 Head Checkpoint 压测"
outcome: success
status: verified
updated: 2026-12-22
tags: [rtx5090, video-pipeline, nvdec, nvenc, dpb-reuse, shm-cache, peer-hot-affinity, batch32, multi-tier, sqlite-wal, lossless, vlm, no-gain, kvm-numa]
sources: []
---

# 8×8 RTX 5090 全非 4K 离线视频质检、重编码与 2B VLM 向量化管线严格零损多轮消融复盘

## 背景与优化目标
- **管线画像**：8 节点 × 8 卡 RTX 5090（64 卡纯 DP，每卡独立承载 `Basic 质检 + Encode 重编码 + 2B VLM 向量化` 多进程）离线多阶段视频预处理流水线：`对象存储拉流 → 视觉质检（NVDEC + CNN/FFT/Temporal）→ 黑边裁切与自适应码控规划 → 同机纯 NVDEC+NVENC 重编码（HEVC）→ CPU 抽帧缩放 → 2B 级多模态 VLM（纯 BF16）向量化 → 回写对象存储与 4 表 Lance Checkpoint 提交`。
- **硬件与大规模（3,000 卡 / 375 节点）防过拟合护栏**：
  - 单机 `264 vCPU`（2 Socket × 66 核 × 2 HT，6 NUMA 域，cgroup 配额 `260` 核），但 KVM 虚拟 PCI 桥将 8 张 GPU 暴露为同一虚拟桥（`PIX`、`numa_node=-1`、`CPU Affinity=0-263`）。
  - 严格锁定大规模扩展护栏：单节点对象存储并发上限（`16R / 24W`）、固定 `600 s` 异步 Checkpoint、单卡物理 VRAM 峰值 `< 28.75 GiB`、跑后残留 GPU PID `= 0`、`/dev/shm` 净泄漏 `= 0.00 GiB`。
- **严格零损精度门禁（每轮强制 4 表双基线核对）**：禁止量化、稀疏、降码控质量、或改变成片比特流的 CPU 软解替换；每轮相对稳定基线与独立生产参照库同时验收：成片元数据全 25 非路径列（含 MP4 `sha256`、`video_size_bytes`、`video_bit_rate`）比特一致、裁切框表 `2/2` 全一致、基础质检表 `25/25` 离散判定列 `100.0000%` 一致（4 个 BF16 logit `<= 0.02`、0 翻转）、2048 维视觉向量 **`100.00% >= 0.999` 且 `cos_mean >= 0.9999`**，且 8/8 节点零掉线、零重启完赛。
- **初始基线痛点**：12k 短视频原版基线总墙钟 `1,057.2 s`（含 `213.7 s` 冷编译，净活跃 `843.5 s`），稳态 SM 仅 `62.47%`、NVDEC `37.92%`、NVENC `29.31%`、CPU `33.07%`、VLM 均批 `3.43/16`，并伴随 `32` 次解码 Worker `SIGSEGV` 重启；混合非 4K 档位因自动分档将方屏/4:3（`1440×1440 / 1920×1440 / 1920×1920`）误判为超高清（UHD）而回退保守 `4B+6E` 并误开 `reclaim_idle_nvenc=True`。

## 瓶颈诊断证据（随迭代发生五次转移）
1. **第一波瓶颈（Encode 短组冷建/毁解码器饥饿下游）**：2k 冻结子集设 `checkpoint=0` 获取全量 Span 证实，`Encode` 累计耗时 `47,169.2 s`、累计排队 **`227,248.2 s`**（为 `Basic` 的 `5.5×`），出口队列 `100%` 为空、饿死下游 VLM（均批 `3.40/16`）。切桶显示 **`74.7%` 的 Encode 耗时（`35,215.2 s`）耗在 `8,870` 个均值仅 `160` 帧的短组反复冷建/销毁 `PyNvVideoCodec` 解码器上**——真实 NVENC 硬件编码仅 `0.15 s/组`，6 并发进程争抢驱动锁将 `encoder_startup` 拖成 **`2.69 s/组`（慢 `18×`）**。
2. **第二波瓶颈（上游 `Basic` `/dev/shm` 全局锁串行写盘）**：在 Round 1b 用同几何热复用击穿 Encode 瓶颈（排队 `-94.9%`）后，新 #1 瓶颈转移至上游 `Basic`（排队升至 `54,108.7 s`，为 Encode 的 `4.6×`）。拆解定位：共享内存 NV12 帧缓存写入器在全局 `fcntl.flock('/dev/shm', LOCK_EX)` 内同步执行 `os.posix_fallocate()` 与同步 GPU→CPU `tofile()`，8 节点有效写速仅 `0.41 GiB/s`，2k 子集即耗 `4,938.2 s`（占 `Basic` 总耗时 `19.8%`）。
3. **第三波瓶颈（静态 `batch=32` CNN 假填充 + VLM 碎包）**：Round 3 异步化写盘并重配 `5B+6E+K10` 后，64 卡稳态 SM 达 `95.17%`（均功耗 `495.1 W`），但 `Basic` 静态 `batch=32` CNN 约 `69%` 算力在空跑重复填充帧，且 VLM 均批停留在 `8.79/16`。消除假填充并配 `K=11 + pack 80/300ms` 后，四引擎同步高载（SM `93.52%` / DEC `74.96%` / ENC `56.53%` / CPU `70.67%`），单卡均功耗反降 `-28.0 W` 至 `467.1 W`、吞吐反增 `+8.93%`。
4. **第四波瓶颈（中长视频 Basic-heavy 车道错配 + 混合波误判 UHD）**：将 T1 冠军 `5B+6E+K11` 直接迁至中长视频（T2/T3，ENC 利用率仅 `1.5%–13.0%`）后，6 路 Encode 严重闲置而 5 路 Basic 成为瓶颈；同时多波真实混合数据中 `1440×1440 / 1920×1440`（`min>=1440, max<=1920`）误触发 UHD 分支导致回退 `4B+6E` 且反复驱逐常驻 NVENC 会话。按时长与负载重配车道（T2/T3 `6B+4E+K12`、混合非 4K `6B+5E+K12`）并收紧真 UHD 判定为 `min(w,h)>=1440 and max(w,h)>1920` 后，全非 4K 五档均达帕累托最优。
5. **第五波隐患（375 节点 2× 吞吐下的 Head SQLite Checkpoint 尾延迟）**：单机模拟 375 节点 × 15 窗口 × 375k 源（`5.625M` 行，`317.7 MB` 临时 SQLite 日志）压测显示，原默认日志模式 + `4 MiB` 缓存使尾窗写入从 `1.331 s` 退化至 `2.647 s`（总 `29.58 s`）；切换临时盘 `WAL + synchronous=OFF + 128 MiB cache`（保留 `IntegrityError` 事务回滚）后尾窗降至 `1.198 s`（`2.21×`）、总耗时 `-49.3%`，并在 3,000h 5 轮 600s 实跑中保持 `0` 落盘掉坑。

## 分步消融与收益记录

> **统一分母与归因口径**：所有同考卷对比均在 8 节点 64 卡满员口径下计算；净活跃时长 = `Release Wall - 平均节点启动耗时`（剔除冷编译差异）。未单独拆测的复合改动严格标为 `联合改动`（仅留 L4，不直接升格为单项 `wiki/` `verified` 规律）。

### A. 短视频主力档（T1 `≤10m`，12k 冻结考卷 `597.73 h` + 2k 单变量拆测 + 24k/3,000h 扩展验证）

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏参数/思路） | 净活耗时 / 总墙钟 | 有效吞吐（显式对比分母） | 四引擎稳态（SM / DEC / ENC / CPU）& 功耗 / 显存 | 结论与 4 表精度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 0 | 原版基线 (`12k`) | 基线 | `4B(2.5G)+6E+K10`，无热复用，同步 `flock` 写盘 | `843.5 s` / `1,057.2 s` *(含冷编213.7s)* | `106.7 src/m/n` / `7,653 h/d/n` | `62.5% / 37.9% / 29.3% / 33.1%`；`24.6G`；**`32` 次重启** | 基线锁定 |
| Step 1 | AV1 元数据 OBU 预过滤（L3） | `单变量` | 入 `PyNvVideoCodec 2.2.3` 前剥离 `OBU_METADATA (5)` 与 `OBU_PADDING (15)`（根治非标 `metadata_type=6` `SIGSEGV`） | `847.3 s` / `900.8 s` *(热启53.5s)* | `106.22 src/m/n` / `7,618.9 h/d/n` / `2,286.8 clips/m/n`（**后续稳定基准**） | `61.1% / 37.1% / 28.7% / 32.7%`；`334.0 W`；`24.14G`；**`0` 重启** | **保留**（崩溃 `32→0`，42,389 帧像素 `max_abs=0`，较 `libdav1d` 快 `2.03×–4.03×`） |
| Step 2 | 同几何 NVDEC 热复用 + H.264 Max-DPB 预置 + 亲和 + Direct 传输 + 融合图防失效（L2+L3） | `联合改动` *(微基准 6 路复用 `3.41×`；2k `SHORT_HIT` `9.5×`、排队 `-94.9%`)* | 按 `(codec,w,h,8)` 每进程 4 槽 `295 MiB` LRU（`surfaces=16` + H.264 Max-DPB priming 消 `bf=0→bf=4` 错帧 + 归还 `cuStreamSynchronize` + 重试禁复用）+ 几何亲和 + `direct` 传输 + `4B+8E+K12` + 融合路径跳过不安全子图捕获 | **`625.9 s`** / `853.9 s` *(含冷编228.0s)*；相对 Step 1 **`-26.13%`** | **`143.79 src/m/n`** / `10,313.9 h/d/n`（相对 Step 1 **`+35.37%`**） | `82.6% / 54.4% / 41.5% / 49.8%`；`432.6 W`；`27.86G`；VLM `7.19/16`；**`0` 重试 / 8/8** | **保留**（4 表 100% PASS，25/25 比特一致，救回 `+317` 源） |
| Step 3a | 需求比例 Peer-Hot 亲和 + 非驱逐编码热键防误清（2k, L2） | `单变量` | 跟踪同行热几何 `_hot_owners`（积压 `<=peers` 礼让、`>peers` 协同）+ `max_skips 32/64` + 仅宽片驱逐时清热键 | 2k 活期 `108.7→108.3 s` | Basic 亲和命中 **`+25.1%`**、`forced_head -61.2%` | 0 额外显存 | **保留**（合入 Step 3） |
| Step 3b | `5B(2.0G)+6E+K10` 车道重配（2k, L2） | `单变量` | Basic 总 PyTorch 预算恒定 `10 GiB`（`4×2.5→5×2.0`），Encode `8→6` 减驱动锁争抢 | 2k 活期 `108.3→101.7 s` (`-6.1%`) | Encode `encoder_startup` **`-43.4%`** | VRAM 下降 | **保留**（合入 Step 3） |
| Step 3c | 去全局锁异步 Pinned Ring `/dev/shm` 帧缓存写入（2k, L3） | `单变量` | 去全局 `flock(LOCK_EX)` 内 `posix_fallocate`/`tofile()`；改 `<0.1 ms` 轻量租约 + 2 槽 Pinned Host Ring + 后台写线程 + `cudaEvent` 围栏 | 2k 活期 `101.7→92.4 s` (`-9.1%`) | **`cache_write` `4,938.2→135.7 s` (`-97.3%`, `36.4×`)** | `.nv12` 100% SHA-256 比特一致 | **保留**（合入 Step 3） |
| Step 3 | Round 3 完整 12k 验收（3a+3b+3c） | `联合改动` *(子项 3a/3b/3c 已 2k 单变量拆测)* | 同上 3a + 3b + 3c（0 编缓存失效） | **`524.7 s`** / `588.1 s` *(热启63.4s)*；相对 Step 1 **`-38.07%`**（相对 Step 2 `-16.2%`） | **`171.53 src/m/n`** / `12,303.2 h/d/n`（相对 Step 1 **`+61.49%`**） | **`95.17%` / `67.99%` / `51.23%` / `64.37%`**；`495.1 W`；**`27.52G`** (`-0.34G`)；VLM `8.79/16` | **保留**（8/8 满员，4 表 100% PASS） |
| Step 4a | `nvdec_credits=11` + VLM 聚批窗口 `80/300ms`（2k, L2） | `联合改动` | 在 `5B+6E` 11 路纯 NVDEC 下放开第 11 槽消信号量空等，放宽聚批窗口减少碎包 | 2k Wall `181.3→172.5 s` (`-4.9%`) | `nvdec_wait 685→4.1 s`；VLM 均批 `7.92→11.61/16` | VRAM `26.04G`，45,556 clips 精确一致 | **保留**（合入 Step 4） |
| Step 4b | 质检 CNN 静态 `batch=32` 跨块零填充攒批（2k, L2/L3） | `单变量` | 开启 `batch=32` 跨块累积，消除 ~69% 重复帧假填充 FLOPs | 2k 活期 `92.0→87.8 s`（最慢节点 `103.4→92.7 s`, `-10.3%`） | Basic/Encode/VLM 三段齐降，VLM 均批 `12.25/16` | 2k 4 表 PASS（`1,210/1,210` exact、向量 `cos=0.999943`） | **保留**（合入 Step 4） |
| Step 4 | **T1 冠军 Round 4 12k 验收（4a+4b）** | `联合改动` *(基于 Step 3 叠加 4a+4b)* | `5B(2.0G)+6E+K11` + `batch=32` 攒批 + `pack 80/300ms` + `295 MiB/4 槽` LRU + 异步无锁写盘 | **`481.7 s`** / **`542.5 s`** *(热启60.8s)*；相对 Step 1 **`-43.15%`**（相对 Step 3 `-8.19%`；总墙钟相对 Step 0 `-48.68%`） | **`186.84 src/m/n`** / **`13,401.5 h/d/n`**（`1,675.2 h/d/GPU`，相对 Step 1 **`+75.90%`**、相对 Step 3 `+8.93%`） | **`93.52%` / `74.96%` / `56.53%` / `70.67%`**；**`467.1 W`**（相对 Step 3 **`-28.0 W`**）；**`27.16G`**；VLM **`13.20/16`**；`0` 重启/`0` 限流 | **采纳**（4 表双基线 PASS：`25/25` exact、向量 `cos=0.999939`、`100%>=0.999`） |
| Step 5a | T1 2× 翻倍规模验证（`24k / 1,196.4h`, 跨越 600s Ckpt） | `联合改动` *(原生 Step 4 预设零改动)* | 同 Step 4，跨 `checkpoint_sequence=2` | **`889.4 s`** / `948.4 s` *(热启59.0s)* | **`202.38 src/m/n`** / **`14,527.9 h/d/n`**（相对 Step 1 12k `+90.53%`；相对 Step 4 12k `+8.32%`） | `93.56% / 74.47% / 56.04% / 70.15%`；`470.1 W`；`27.44G`；600s 落盘 SM `93.6%` 零掉坑 | **PASS**（1,298 参照源 4 表 PASS，向量 `cos=0.999938`） |
| Step 5b | T1 3,000h 高密度长稳（`74,695 源 / 201.5 万 clips`, 5 轮 Ckpt） | `联合改动` *(原生 Step 4 预设；`671.5 clips/h` = Step 1 密度 `1.554×`)* | 同 Step 4，`checkpoint_sequence=5` | **`3,032.9 s`** / `3,085.3 s` *(热启52.4s)* | **`4,981.9 clips/m/n`**（相对 Step 1 `2,286.8` **`+117.85% / 2.18×`**；原始小时 `10,682.9 h/d/n` `+40.22%`） | **`96.15%` / `74.27%` / `62.64%` / `72.82%`**；`473.6 W`（`clips/W` 能效较 Step 1 12k `+53.6%`，含 `1.554×` 切片密度差）；`27.73G`；VLM **`15.80/16`**；4 次中间落盘 SM `95.4–96.8%` | **PASS**（74,694 源 `2,014,609/2,014,611` = `99.9999%` MP4 SHA 一致，余 2 片 PSNR `43–45 dB`；向量 `cos=0.999940`） |

### B. 中视频 T2、长视频 T3、混合非 4K 档位适配与 375 节点 Head Checkpoint 加固

| 步骤 | 考卷与规模 | 归因类型 | 关键变更（脱敏） | 净活时长 / 墙钟 | 有效吞吐（显式对比分母） | 稳态 SM / DEC / ENC / VRAM | 结论与 4 表精度 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 6a | T2 基线（`10–30m`, `334.67h`, 1,200 源） | 基线 | 原版 `4B(2.5G)+6E+K10` | `223.6 s` / `272.8 s` | `16,164.7 h/d/n` | `66.7% / 59.8% / 8.1% / 24.36G` | T2 基线 |
| Step 6b | T2 叠加 R4 套件（`5B+6E+K11`） | `联合改动` | R4 无损套件迁移至 T2 | `182.7 s` / `246.5 s` | `19,783.4 h/d/n`（相对 6a **`+22.4%`**） | `66.4% / 82.6% / 13.0% / 26.14G` | 保留，但 6E 严重闲置 |
| Step 6c | **T2 车道重配 `6B(1.75G)+4E+K12`（L2）** | **`单变量`** *(相对 6b 仅改车道配比)* | Basic 增至 6 路、Encode 减至 4 路、`K=12` | **`174.8 s`** / `236.1 s` | **`20,677.6 h/d/n`**（相对 6b `+4.5%`；相对 6a **`+27.9% / 1.28×`**） | **`69.9% / 86.7% / 12.5%` / `25.86G`**（`-0.28G`） | **采纳**（4 表 PASS，元数据 `25/25`, 向量 `cos=0.999975`） |
| Step 7a | T3 基线（`>30m`, `412.95h`, 424 源含 3.4h 极长片） | 基线 | 原版 `4B(2.5G)+6E+K8` | `263.5 s` / `319.0 s` | `16,925.5 h/d/n` | `66.4% / 62.3% / 1.5% / 22.30G` | T3 基线 |
| Step 7b | **T3 车道重配 `6B(1.75G)+4E+K12` + R4** | `联合改动` | T2 同款 `6B(1.75G)+4E+K12` + R4 无损套件 | **`198.3 s`** / `250.9 s` | **`22,490.5 h/d/n`**（相对 7a **`+32.9% / 1.33×`**） | `61.1% / 78.1% / 1.8% / 24.86G`（8 机极差 `5.3 s`） | **采纳**（4 表 PASS，向量 `cos=0.999942`） |
| Step 8a | Mixed 非 4K 基线（`498.14h`, T1+T2+T3+方屏 `1440/1920`） | 基线 | 原版 `--tier auto`（误判方屏为 UHD，回退 `4B+6E+K10` 且开 `reclaim_idle_nvenc=True`） | `444.1 s` *(主体 `351.4 s`)* / `500.5 s` | `12,114.2 h/d/n` *(主体 `15,311`)* | `75.2% / 60.8% / 16.5% / 24.13G` | Mixed 基线 |
| Step 8b | Mixed 叠加 R4（`5B+6E+K11`, 仍 `reclaim=True`） | `联合改动` | 同上 498h 集，开 R4 但保留 `reclaim=True` | `378.7 s` *(主体 `284.1 s`)* / `433.5 s` | `14,206.3 h/d/n`（相对 8a `+17.3%` / 主体 `+23.7%`） | `72.7% / 75.5% / 20.2% / 26.27G` | 过渡对照 |
| Step 8c | **Mixed 真 UHD 隔离 + `6B(1.75G)+5E+K12` 零覆盖 `--tier auto`（L2）** | `单变量`（相对 8b 仅改车道与关误触发 `reclaim`）+ 零覆盖验收 | 真 UHD 判定收紧为 `min>=1440 and max>1920`（方屏/4:3 不触发 `reclaim_idle_nvenc`），混合非 4K 自动切 `6B(1.75G)+5E+K12` | **`364.0 s`** *(主体 `271.1 s`)* / `419.6 s` | **`14,780.0 h/d/n`**（相对 8a **`+22.0%` / 主体 `+29.6%`**；相对 8b 整体 `+4.0%` / 主体 `+4.8%`） | **`77.5% / 80.9% / 23.2%` / `27.29G`** | **采纳**（4 表 PASS，向量 `cos=0.999939`） |
| Step 9 | **375 节点 Head SQLite WAL + 并行校验微基准（L2/System）** | **`单变量`** *(离线微基准)* | 临时盘 SQLite Checkpoint Journal 启用 `WAL + synchronous=OFF + 128 MiB cache`（保留 `IntegrityError` 回滚）；staged 分区校验 `workers=64`（受 `scan_slots=16` 限峰） | 15 窗×375k 源（`5.625M` 行）：尾窗 `2.647→1.198 s`；总计 `29.58→15.00 s` | 尾窗 **`2.21×`**；总耗时 **`-49.3%`**；10M clips 校验+侧表 `25.36 s`（`1.08 GiB` RSS） | 20M clips 合并 `12.91 s`（`1.52 GiB` RSS）；零语义破坏 | **采纳**（消除 3,000 卡放量瓶颈） |
| Step 10 | **全五档混合非 4K 3,000h 终极零覆盖长稳（`47,380 源 / 259.5 万 clips`, 5 轮 Ckpt）** | `联合改动` *(零覆盖 `--tier auto`，`865.1 clips/h` = Step 1 密度 `2.00×`)* | 完整叠加 Step 1–9（自动命中 `6B+5E+K12, reclaim=None`），跨 `checkpoint_sequence=5` | **`3,206.7 s`** / `3,269.0 s` *(热启62.3s；8 机偏斜仅 `9.0 s / 0.28%`)* | **`6,069.9 clips/m/n`**（相对 Step 1 `2,286.8` **`+165.4% / 2.65×`**；含启动墙钟 `clips/m/n` 较 Step 1 `2.77×`；原始小时 `10,104 h/d/n` `+32.6%`） | **`94.85%` / `67.01%` / `54.04%` / `68.15%`**；`486.8 W`（`clips/W` 能效较 Step 1 12k `+82.1%`，含 `2.00×` 切片密度差）；**`28.58G`** (`<28.75G`)；VLM **`15.60/16`**；5 轮落盘 SM `91.95–95.68%`、Head 校验 `1.19–1.74 s` | **最终验收 PASS**（47,380 源 / 259.5 万片 元数据 `25/25` **`100.000000%` 比特一致**；质检 `25/25` / 裁切框 `2/2` 100%；向量 `cos=0.999946` 五档全 `100%>=0.999`；`0` 泄漏） |

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测指标变化（显式分母） | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| 直接关闭上游 `Basic → Encode` `/dev/shm` 帧缓存（2k, `单变量`） | `reverted` | 虽省上游 `-2,054 s`，但 `Encode` 累计耗时暴涨 **`+8,292 s（相对缓存基线 +31.2%）`**、排队 `2.85×`，最慢节点活期 `113.0→115.9 s` | 把原命中 `1,544` 组踢回二次硬解，新增 `+1,053` 次 `SHORT_MISS`（`4.4–5.6 s`/次）；正解是保留缓存并异步去锁化（Step 3c 降 `-97.3%`） | `[video-decode-nvdec-hybrid-and-nonref-skip.md](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)` |
| 在 `4B+8E` 纯 NVDEC 下硬套既有 `nvdec_credits=8`（2k, `单变量`） | `reverted` | `SHORT_MISS` 降 `4.24→3.53 s`，但引入 **`6,894.8 s` `nvdec_wait` 空等**，`SHORT_HIT` 反慢 `0.40→0.95 s`，活期 `108.7→110.5 s`（`+1.66%`） | 既往 `K=8` 拐点对应 `4B+4..6E + 混合 CPU 分流`；在零偏差禁止 CPU 软解的 12 路纯 NVDEC 下，硬压 `K=8` 连带阻塞热复用快车道；正解是收紧车道至 `5B+6E` 再配 `K=11` | `[nvidia-5090.md](../wiki/hardware/nvidia-5090.md)` & `[video-decode-nvdec-hybrid-and-nonref-skip.md](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)` |
| 扩大 Encode 热复用池至 `360 MiB / 5 槽`（2k, `单变量`） | `reverted` | 命中 `74.2%→75.8%`（仅 `+1.6 pp`），活期仅 `-0.4 s`，峰值 VRAM 却大涨 **`+0.80 GiB`（`26.04→26.84 GiB`，叠加 `batch32` 达 `28.29 GiB`）** | 长尾第 5 槽边际命中极低，32 GiB 卡 `28.75 GiB` 红线下显存性价比为负，回退 `295 MiB / 4 槽` | `[video-decode-nvdec-hybrid-and-nonref-skip.md](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)` |
| 开启 2B VLM 纯 BF16 `whole_compile=True`（2k, `单变量`） | `failed` *(精度硬拒)* | 2048 维余弦均值从 `0.999943→0.999367`，**`cos >= 0.999` 达标率从 `100.00%` 跌至 `91.17%`（`cos_min=0.9916`）** | 即使零量化，TorchInductor 跨层 BF16 融合仍会改变累加/归约顺序，虽满足宽松 `>=0.990` 门禁但击穿严格 `100% >= 0.999` 零漂移红线 | `[gpu-blackwell-precision-and-vlm-quant-tradeoffs.md](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)` |
| 短视频档盲扩车道至 `6B(1.66G)+6E+K=12`（2k, `单变量`） | `reverted` | 2k 峰值 VRAM 直接顶至 **`28.00 GiB`**，Basic `20.3k→21.4k s`、Encode `22.0k→23.7k s` 双退化，最慢节点 `92.7→97.3 s`（`+4.96%`） | 12 路纯 NVDEC 叠加 6 路 Basic 上下文超出 5090 显存与驱动锁并发甜点；短视频档须锁定 `5B+6E+K=11` | `[nvidia-5090.md](../wiki/hardware/nvidia-5090.md)` & `[video-decode-nvdec-hybrid-and-nonref-skip.md](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)` |
| 长视频 T3 放大 `basic_gpu_shard_frames` `4096→8192`（T3, `单变量`） | `no-gain` / `reverted` | 净活 `198.3→197.2 s`（仅 `+0.55%` 噪声内），但触发 **`290.9 s` 冷重编**（总墙钟 `250.9→488.1 s`）、VRAM `+1.52 GiB`（`24.86→26.38G`）、`/dev/shm +6.8 GiB` | 分片大小改动破坏既有编译/缓存指纹且倍增显存与共享内存瞬时工作集，对已饱和的 6B Basic 无实质收益 | `[ray-data-scheduling-and-backpressure.md](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md)` |
| 长视频 T3 扩至 `7B(1.5G)+3E+K=13`（T3, `单变量`） | `reverted` | 净活仅微降 `198.3→194.2 s`（`+2.1%`），但启动 `+9.1 s` 致**总墙钟反慢 `250.9→255.9 s`（`+2.0%`）**，Host RAM 暴增 **`+34.0 GiB/节点`（`310.2→344.2G`）**、VRAM `+0.69 GiB` | 5090 双物理 NVDEC 在 Basic-heavy 长视频档下于 **`6B`** 触及硬件饱和拐点，第 7 路 Basic 边际产出被启动、显存与主机内存成本反噬 | `[nvidia-5090.md](../wiki/hardware/nvidia-5090.md)` & `[video-decode-nvdec-hybrid-and-nonref-skip.md](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)` |
| KVM 虚拟化宿主机静态 GPU→Socket NUMA 绑核（拓扑探针） | `no-gain` *(未盲上)* | `nvidia-smi topo -m` 实测 8 卡全挂同一虚拟 PCI 桥（`PIX`, `numa_node=-1`, `CPU Affinity=0-263`） | 客户机无法获知底层物理 PCIe Root 与双 Socket 的真实映射，按卡号均分盲绑可能反向造成 100% 跨 Socket 访存劣化 | `[cpu-x86-intel-f6m173.md](../wiki/hardware/cpu-x86-intel-f6m173.md)` & `[host-os-triage.md](../playbooks/host-os-triage.md)` |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：复用并增量更新 [NVIDIA RTX 5090 硬件约束档案](../wiki/hardware/nvidia-5090.md) 与 [Intel x86_64 Family 6 Model 173 档案](../wiki/hardware/cpu-x86-intel-f6m173.md)（未新建重复卡，均未填 `model_arch`）。
- **正向可复用规律**：
  1. [混合视频解码与非阻塞 NVENC DMA](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)：补充严格零偏差纯 NVDEC 的 `PyNvVideoCodec` 同几何 4 槽热复用（含 H.264 Max-DPB priming、`cuStreamSynchronize`、重试禁缓存）、需求比例 Peer-Hot 亲和与热键防误清、去全局锁异步 2 槽 Pinned Ring `/dev/shm` 写盘（`-97.3%`）、AV1 OBU 5/15 剥离，以及按时长分档的车道配比（短视频 `5B+6E+K11` / 中长视频 `6B+4E+K12` / 混合非 4K `6B+5E+K12`）。
  2. [Ray Data 调度与背压治理](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md)：补充多档离线自动路由的真 UHD 边界（`min>=1440 and max>1920` 避免方屏/4:3 误触发 `reclaim_idle_nvenc`）与 375 节点级 Head 临时 SQLite Checkpoint Journal（`WAL + synchronous=OFF + 128 MiB cache`，尾窗 `2.21×` / 总计 `-49.3%`）及并行分区校验。
  3. [Blackwell 精度路径与无损 BF16 优化](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)：补充 `batch=32` 跨块零填充攒批 2k 单变量实证与 12k 联合 R4 降功耗反提速证据，并建立纯 BF16 `whole_compile=True` 的条件 A（`>=0.990` 门禁）vs 条件 B（`100% >= 0.999` 零漂移门禁）分界。
- **边界校准与反例**：8 项 `No-Gain` / `Failed` / `Reverted` 全部同步反哺至对应 `wiki/` 的「何时别用与无收益场景」与多硬件矩阵（同一芯片行就地合并，无重复行）。
- **L0 排查树更新**：同步反哺 [数据管线饥饿排查决策树](../playbooks/data-pipeline-triage.md)、[Host CPU/内存/NUMA/OS 排查决策树](../playbooks/host-os-triage.md) 与 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)。
