---
title: "数据管线饥饿排查决策树"
domain: data-pipeline
granularity: L0
accelerator: [gpu, npu, cpu]
chip: any
interconnect: [numa, pcie, any]
bottleneck: [io-bound, cpu-bound, memory-cap, launch-bound, numa-remote, os-sched]
status: seed
updated: 2026-12-23
tags: [playbook, triage, data-pipeline, dataloader]
sources:
  - cases/2026-12-08-cpu-video-qc-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-av-pipeline-ablation.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md
---

# 数据管线饥饿排查决策树

> **状态说明**：本文件为初始 `seed` 排查骨架，后续结合你的实际数据形态（文本 Tokenize、多模态图文/视频解码、Parquet/WebDataset、PyTorch DataLoader / Ray Data / DALI）持续迭代，并链接具体 L1–L4 文档。
> **核心铁律**：用 **“替换假数据（Synthetic / Cached Batch）”** 5 分钟内做完二分——先证明慢在数据管线而不是 GPU 计算，再沿 **存储 IO → 反序列化/解码 → CPU 变换 → 进程间传输（SHM/IPC） → H2D 拷贝** 逐段定位。

## 0. 开查前必收基线信息
> 统一采集口径参见 [`probes/env-topology.sh`](../probes/env-topology.sh) 与 [`probes/dataloader_probe.py`](../probes/dataloader_probe.py)。

- **数据形态与存储**：样本平均大小、文件数（是否百万小文件）、格式（Parquet / WebDataset tar / Arrow / 散落 jpg+json）、存储介质（本地 NVMe / 分布式文件系统 / 对象存储）。
- **管线栈**：框架与版本（PyTorch DataLoader / Ray Data / Mosaic Streaming / DALI 等）、`num_workers`、`prefetch_factor`、`pin_memory`、`persistent_workers`、是否多卡 DDP/FSDP。
- **硬件资源**：每卡可分到的 CPU 物理核数、宿主机内存与 `/dev/shm` 大小、网卡/磁盘理论带宽上限。
- **基线指标**：单步 `data_time` vs `compute_time`、样本吞吐（samples/s 或 MB/s）、GPU 利用率波形。

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查项 | 若成立，瓶颈大概率是 | 优先查看粒度与方向 |
| :--- | :--- | :--- | :--- |
| **GPU 利用率呈锯齿状（周期性掉到 0%）** | 统计每个 step 的 `data_time` 和 `step_time`；跑一轮纯内存假数据对比 | 若假数据下 GPU 立刻拉满 → **确认数据管线饥饿** | 进入 Step 2 定位具体阻塞段 |
| **每个 Epoch 开头或固定间隔卡顿几秒到几十秒** | 检查 `persistent_workers`、是否每轮重建 worker / 扫描目录 / 读取大元数据索引 | **Worker 重建 / 文件列表元数据风暴 / 大随机 Shuffle 缓冲** | **L1/L2**：开 `persistent_workers`、预生成索引 manifest、改分片级顺序读 + 局部 Shuffle Buffer |
| **CPU 利用率不高，但 `iowait` 高或读吞吐远低于盘/网带宽** | `iostat -xz 1`、网络监控、查看单文件大小与 IOPS | **小文件随机读 / 元数据 IOPS 受限（IO-bound）** | **L1**：合并打包为顺序大文件（WebDataset / Parquet / MDS 分片）、调大顺序预读与并发读流 |
| **CPU 核打满（接近 100%），IO 很闲** | `htop` / `py-spy` 采样子进程热点函数 | **CPU 解码 / 反序列化 / 数据增强瓶颈（CPU-bound）** | **L1/L3**：高耗时固定预处理离线化、换更快的解码器或 GPU 解码（DALI/nvJPEG）、用 Arrow/mmap 减少 Python 反序列化拷贝 |
| **加 `num_workers` 反而变慢或报 `Bus error` / OOM** | 检查 `/dev/shm` 使用率、宿主机内存、各 Worker 内存与 OpenMP/OpenCV 线程数 | **多进程线程爆炸（CPU 争抢）** 或 **共享内存 `/dev/shm` / Copy-on-Write 内存膨胀** | **L2/L3**：限制 worker 内 `OMP_NUM_THREADS=1` / `cv2.setNumThreads(0)`、扩容 `/dev/shm`、避免在 Dataset 里存大 Python dict/list（改 Arrow/numpy mmap） |
| **数据已就绪，但 Profiler 显示大段 `cudaMemcpy` 或 `pin_memory` 阻塞** | 看 PyTorch Profiler 中 `aten::to` / `pin_memory` 是否阻塞计算流 | **同步 H2D 拷贝或同步锁页内存分配未 Overlap** | **L2/L3**：复用双缓冲 Pinned Ring + `to(device, non_blocking=True)` + 独立 Copy Stream（详见 [Blackwell 精度与无损优化](../wiki/inference/gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)） |
| **Ray Data 多卡管线周期性全机冻结 30–40 s，或报 `backpressured:tasks(ResourceBudget)`** | 查 Driver 日志是否卡在 Dashboard `/api/v0/tasks`，核对常驻 Actor `num_cpus` 总和与宿主机核数 | **IssueDetector 同步阻塞事件循环** 或 **Ray 逻辑核被常驻 Actor 占满饿死内部算子** | **L2**：清空 `issue_detectors_config.detectors`、给高并发 CPU Actor 设小数 `num_cpus`、小块 + LRU 派发（详见 [Ray Data 调度与背压治理](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md)） |
| **视频管线增加 GPU 硬解并发后，单路解码/编码启动时长反暴涨 50%+** | 用进程级 `K=1..N` 探针测单卡 NVDEC 扩展曲线，对照 `nvidia-smi dmon` 的 `DEC/ENC` 与各阶段等待 | **突破单卡物理 NVDEC 引擎并发拐点**（如 RTX 5090 `K=8`）引发驱动/上下文争用 | **L3**：锁定 `nvdec_credits`、解码完提前归还槽位、对 `≤1080p` 溢出流走机会式 CPU 软解（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)） |
| **混合分辨率视频管线 CPU 高、GPU 喂料空等，且日志频现解码器重建或子进程开销** | 统计 `ffprobe` 子进程 fork 次数、解码器 `reconfigure` 淘汰次数与 CUVID 每帧同步耗时 | **非标音轨反复 fork 外部探针**、**解码器软件上下文池过小颠簸**或**硬解逐帧 sync 拖垮 CPU** | **L3**：改纯 PyAV 进程内头探针（消 `ffprobe` fork）、扩容 `CUvideodecoder` LRU 池（如 `24→40`）、改同流异步多槽 unmap 环（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)） |
| **CPU 视频作业占槽低，或批尾很长** | 对照实际 CPU 秒、已就绪数量、估算及实时内存、最后批次启动时间 | 无就绪可能卡在原生 PTS 或依赖。就绪多、实际内存有余且账面见底，查内存准入。最后一批已发出则查排空 | **L2**：先分类空槽，再做一阶段的同机对照。 [CPU 视频调度](../wiki/data-pipeline/cpu-video-qc-slot-scheduling.md) |
| **切细工作分片以均衡负载后，首段爬坡慢且块间 GPU 周期掉坑** | 核对工作分片大小 `chunk_size` 与算子内 `batch_size` 及首 2 秒 GPU 利用率曲线 | **`batch_size >= chunk_size` 静默令 `prefetch>=2` 退化为单批串行（`cpu-bound` / `launch-bound`）** | **L2**：保持 `chunk_size >= 2 × batch_size` 恢复后台预取重叠；详见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |
| **多算子图像管线重复 JPEG 解码打满 CPU、串行发布尾延迟高，或字节降序后长尾严重** | 对比最晚算子完工至发布落盘时间、重复解码次数及尾部未完分片分辨率/文字密度 | **串行发布尾延迟 / 重复解码与拷贝 / 按字节降序引发“队列倒置”（`cpu-bound` / `io-bound`）** | **L2/L3**：算子级进程内异步早发布；跨 venv `libjpeg` 抽样 SHA-256 逐位自检后统一 `/dev/shm` RGB 缓存 + GPU 256-LUT 卸载；OCR 按 `(-rows, avg_bytes)`、异构 ViT 按 `+bytes` 优先派发。见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |
| **共享内存 `/dev/shm` 帧缓存写盘极慢（`<1 GiB/s`）拖垮上游，或稳态 GPU SM 95%+ 但产速停滞** | 查写盘路径是否持有全局 `flock` 做同步 `posix_fallocate`/`tofile()`；核对静态批 CNN 有效帧占比与 `DEC/ENC` / 功耗 | **`/dev/shm` 全局互斥锁串行写盘（`io-bound`）** 或 **静态批假填充算力虚高 SM%（`compute`）** | **L2/L3**：严禁直接关缓存（实测致下游冷建解码暴涨 `+31.2%`），改 `<0.1 ms` 轻量租约 + 2 槽 Pinned Ring 异步写盘（`cache_write -97.3%`）；开启跨块 `batch=32` 零填充攒批（2k 单变量最慢节点 `-10.3%`，12k 联合 R4 降功耗 `-28W` 且净吞吐反增 `+8.93%`）。见 [混合视频解码与 DMA](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) 与 [64 卡全非 4K 零损视频管线消融](../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md) |
| **混合非 4K 离线波自动分档后退回低速配置、NVENC 频繁重建，或中长视频 Encode 极闲而 Basic 堵塞** | 查是否因 `1440×1440 / 1920×1440` 方屏/4:3 触发了 `min>=1440` UHD 判定及 `reclaim_idle_nvenc=True`；核对各档 `ENC%` 与 `Basic` 排队 | **方屏误判 UHD 致误回退与 NVENC 反复回收 / 未按视频时长调整 Basic:Encode 车道比（`os-sched` / `compute`）** | **L2**：真 UHD 判定须为 `min(w,h)>=1440 and max(w,h)>1920`；按时长配车道（短视频 `5B+6E` / 中长视频 `6B+4E` / 混合非 4K `6B+5E`，`6B` 为 5090 饱和拐点）。见 [Ray Data 调度与背压治理](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md) 与 [混合视频解码与 DMA](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) |
| **百节点/千卡级离线集群跑着跑着 GPU 利用率断崖掉至 0%（持续数分钟至 40 分钟）** | 查 Head GCS/FD 与对象存储 429/503 重试、Checkpoint 预检扫表与热重启 SQLite 查重耗时、单节点 `SIGSEGV` 频率熔断日志及 `.drain.lock` 持锁状态 | **百节点控制面/对象存储限流风暴、亿级表预检与共享盘 SQLite 查重阻塞、或单坏片多 shard 误触发整机熔断（`os-sched` / `io-bound`）** | **L1/L2**：百节点级切 `1-Ray-Actor-per-Node + local-mp` 与预冻结内存队列；落跨进程分桶对象存储 AIMD + 仅字节压力 `.drain.lock`；启用增量 Fragment-Delta + L3 Bloom（`19.65×`）+ 单遍顺序扫描 `remaining()`（`1.36 s`）+ `self_fragments` 跳过；按 `source_id` 去重崩溃熔断。见 [千卡 DataLake 控制面治理](../wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md) |
| **线上监控看板稳态 GPU% 高达 85%–95%，但同数据集基准或切波次后骤降至 50%–60%** | 核对目标波次单源平均出片数（`clips/源`）、下游队列排队深度、静态批假填充占比及 24h 全周期含重启空窗均值 | **高切片密度掩盖上游喂料慢 + 静态批假填充虚高 SM% + 瞬时峰值忽略重启停机空窗（`compute` / `io-bound`）** | **L1/L4**：严禁跨不同出片密度波次直接比较看板瞬时 GPU%；必须以冻结同数据集的有效产速（`h/d/n`、`clips/min/n`）与 24h 全周期均值联合验收。见 [千卡 DataLake 控制面治理复盘](../cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md) |

## 2. 二分排查步骤

### Step 1：假数据对照实验（必做）
构造一个常驻 GPU/内存的固定假 Batch 跑 50 step：
- 吞吐几乎不变 → 瓶颈在训练/推理计算或通信，**立刻停止折腾 DataLoader**。
- 吞吐暴涨 → 明确是数据管线问题，记下理论上限吞吐作为本次优化目标。

### Step 2：裸吞吐测速（不经过模型）
单独循环遍历 DataLoader（只计时取 batch，不做模型 forward），逐层剥离：
1. **只读原始文件不解码** → 测出存储/网络读带宽上限；
2. **加上解码与 Transform** → 定位是否卡在图像/视频/JSON/Tokenizer；
3. **加上 `batch` 拼装与 H2D** → 定位是否卡在 `collate_fn`、IPC 序列化或未异步拷贝。

### Step 3：盯紧多卡放大效应
单卡测试正常、8 卡训练变慢时，90% 是因为：
- `总 worker 数 = 卡数 × num_workers` 超出物理 CPU 核数或引发 OpenMP 线程乘数爆炸；
- 8 卡同时从同一对象存储/目录抢元数据 IOPS；
- 8 卡各自复制一份全量元数据索引导致宿主机内存被吃光；
- 跨 NUMA 节点搬运数据或容器 cgroup 静默 CPU 限流（详见 [host-os-triage.md](host-os-triage.md)）。

## 3. 常见误判清单
- **把排队、节点部署、对象暂存与业务计算计时混为一谈**：必须冻结媒体顺序和分片，拆分记录预留/端点分配、实际 Worker 就绪、运行时准备、模型预热、对象存储暂存、热处理与写回，同时核对跨机 CPU 配额、运行时指纹与模型加载事件；旧日志若只记完成事件，时间线右端空白可能是仍在运行的长任务（详见 [同片音视频复测](../cases/2026-12-08-rtx5090-av-pipeline-ablation.md) 与 [CPU 质检复盘](../cases/2026-12-08-cpu-video-qc-pipeline-ablation.md)）。
- **按完成条数判断视频吞吐，或按满槽率估整批时间**：固定候选集和时间窗，复核完成的原片小时、出片密度与最后完成源；先拆账面估算阻塞、真实内存压力与就绪耗尽，再决定是否做预取或算子加速（详见 [CPU 质检复盘](../cases/2026-12-08-cpu-video-qc-pipeline-ablation.md)）。
- **看到检测慢就先排查 GPU 算子或加 CPU 数**：先比较模型服务耗时与首末请求派发跨度；在本地依赖相同条件下隔离兼容运行时（PRoot）和原生 CPU 执行，记录跟踪 CPU 时间和 cgroup 限流次数（详见 [原生 CPU 准备](../wiki/system/os-local-runtime-and-native-preprocessing.md)）。
- **无脑调大 `num_workers` 和 `prefetch_factor`**：会指数级放大内存和 `/dev/shm` 占用，还可能把 CPU 切换开销打爆。
- **忽略 Python 对象跨 fork 的写时复制（CoW）**：Python 引用计数每次读取都会修改对象头，触发页面复制导致每个 worker 独享一份内存；大索引应存成 `numpy` / `pyarrow` / `mmap` 只读缓冲区。
- **只看平均 `data_time` 不看 P99**：分布式训练受木桶效应支配，只要 1 张卡偶发慢 IO（straggler），所有卡都会在 AllReduce 处空等。
- **凭单卡孤立测速就把全链路视频预处理全切到 GPU NVDEC**：单卡空闲时 NVDEC 虽比 CPU 软解快数倍，但若同卡还有其他阶段高并发占满 NVDEC 槽位，会触发 >90% 准入超时回退并拖垮全链路（详见 [混合视频解码与非参考帧跳过](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)）。
- **视频链路放任隐式色彩转换或换缩放后端不做暗场/评分复核**：`sws_bicubic` 在暗场 BT.709 帧产生色阶偏移会令 VLM 余弦暴跌至 `0.8057`，FFmpeg 滤镜链隐式色彩范围转换更会直接反转软硬编 PSNR 排序；所有视频编解码/缩放对比前必须固定参考帧、原生 PTS、色彩标签并禁用自动范围转换（详见 [视频解码与 DMA](../wiki/data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md) 与 [视频重编码与码控选型](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md)）。
- **上游解码喂料仍饥饿时盲目先优化下游 GPU 算子**：在 15,763 条 8×5090 实测中，先做 GPU 侧局部加速而未打通异步 CUVID 与 40 槽解码池时，端到端收益为 `0%`（甚至 SM 跌至 `80.5%`）；必须先看 `input_wait` 确认喂料不饿再压榨算子。
- **异步多槽 Pinned DMA 环不配 `cudaEvent` 围栏或槽数小于并发子批数**：高并发下不会报错但会静默覆写前一批读出缓冲（实测 `0.6%` 样本分数串片），务必确保 `ring_slots >= max_inflight × sub_slots` 并加逐槽事件围栏。
- **用固定 CRF 的慢 preset 推断压缩率，或忽略消费卡 NVENC 整机并发上限**：x264 固定 `CRF 18` 下 `fast`/`medium` 反慢 `1.9×–2.4×` 且体积增加 `+4.4%–5.0%`；8×RTX 5090 默认消费卡驱动整机仅限 8 路 NVENC（开满 24 路需特定解锁），切硬编或不同轮次软硬对照必须按同轮同负载与实际视频包码率复核（详见 [视频重编码与码控选型](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md)）。
- **调小分片不改 `batch_size`、按文件字节降序排异构视觉任务，或不验 ABI 就合共享解码缓存**：当 `chunk_size <= batch_size` 时 `prefetch>=2` 会静默失效；对 OCR 与原生分辨率 ViT 按字节降序会把高字密小图和异构小分辨率排在队尾放大长尾；跨 venv 合并 `/dev/shm` RGB 缓存前必须做真实样本 SHA-256 逐位校验，避免色度/解码库差异静默引入像素偏移（详见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md)）。
- **只压 GPU 算子推理耗时，忽视多算子完工极差与后段串行发布尾延迟**：多算子常驻管线若等全部算子完工后再拉外部子进程串行合并、拷贝、建表与建索引，会在推理结束后暴露大段全卡空等尾延迟并让早完工算子白等关键路径；按总 GPU-s 做对称负载均衡压窄完工极差，并将发布初始化前移至 `t=0` 进程内、按算子完工即时异步建表，可显著削减暴露尾延迟（详见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md)）。
- **只看 GPU SM% 高低判断瓶颈，或为省写盘直接关共享内存缓存 / 盲目放大分片帧数**：64 卡 5090 视频质检管线中，静态 `batch=32` CNN 未跨块攒批时约 `69%` 算力在跑重复填充帧，表观 SM 高达 `95.17%`（均功耗 `495.1 W`），开启攒批后功耗降 `-28.0 W` 至 `467.1 W` 而有效吞吐反升 `+8.93%`；因写盘慢而直接关 `/dev/shm` 缓存令下游 Encode 暴涨 `+31.2%`；长视频将 `shard_frames` 翻倍（`4096→8192`）仅 `+0.55%` 却毁编译指纹触发 `291 s` 冷重编（详见 [64 卡全非 4K 零损视频管线消融](../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md)）。
- **拿高切片密度波次的看板瞬时 GPU% 当全集群真实效率，或误将控制面崩溃隔离当成算力优化**：同一 125 节点集群相同预设下，高切片密度波次（`104.5 clips/源`）看板稳态 `86.4%` 但有效产速仅 `3,296 clips/m/n`，切回低切片密度波次（`21.3 clips/源`）立刻跌至 `54.3%`，且 24h 全周期含重启空窗仅 `58.8%`；此外，仅做控制面崩溃隔离而不治解码坏包根因，同卷 8 节点实测吞吐与原版持平（`+0.14%`），两者正交互补、不可互相替代（详见 [千卡 DataLake 控制面治理](../wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md) 与 [复盘案例](../cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md)）。
- **百节点集群把“槽位满等待”误作“字节压力”授予 `.drain.lock`，或按原始崩溃事件次数触发节点熔断**：无字节压力时抢 `.drain.lock` 会锁死全机下载；单条多 shard 毒视频在 8 卡同时 `SIGSEGV` 按原始次数计数会 1 秒打穿 `role_cap` 误杀整机，须分别严格门控为真实字节超限与按 `source_id` 去重计数（详见 [千卡 DataLake 控制面治理](../wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md)）。
