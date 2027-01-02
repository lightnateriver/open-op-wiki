---
title: "Host CPU、内存、NUMA 与操作系统瓶颈排查决策树"
domain: system
granularity: L0
accelerator: cpu
chip: [x86, arm64, kunpeng, any]
interconnect: [numa, pcie, any]
bottleneck: [cpu-bound, numa-remote, os-sched, memory-cap, io-bound]
status: seed
updated: 2027-01-02
tags: [playbook, triage, cpu, memory, numa, linux, os]
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - cases/2026-12-08-cpu-video-qc-pipeline-ablation.md
  - cases/2026-12-08-rtx5090-av-pipeline-ablation.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
  - cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md
  - cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
  - cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md
  - cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2026-12-28-rtx5090-moe-audio-vllm-quant-and-spec-ablation.md
  - cases/2026-12-30-ascend910c-moe-training-mfu.md
  - cases/2026-12-30-ascend950-moe-training-mfu.md
  - cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md
  - cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md
---

# Host CPU、内存、NUMA 与操作系统瓶颈排查决策树

> **状态说明**：本文件为初始 `seed` 排查骨架，面向 **x86_64（Xeon/EPYC）与 ARM64（鲲鹏 + 昇腾 NPU 等）** 宿主机与容器环境。
> **适用时机**：当出现「单卡正常、多卡骤降」「相同代码换机器慢 30%」「P99 莫名周期性尖刺」「H2D 带宽远低于理论值」「宿主机神秘 OOM」时，优先走本排查树。

## 0. 开查前必收全栈环境指纹
> 直接在目标机器运行 [`probes/env-topology.sh`](../probes/env-topology.sh)，5 秒采齐 CPU 架构、NUMA 拓扑、调频策略、Page Size、THP、`/dev/shm`、cgroup 配额与加速器拓扑。

## 1. 症状分流表（Symptom → 第一检查项 → 瓶颈定性）

| 观测症状 | 第一检查命令 / 指标 | 若成立，瓶颈大概率是 | 排查方向 |
| :--- | :--- | :--- | :--- |
| **多卡并行或高并发时 CPU 打满、单步变慢（单卡正常）** | `mpstat -P ALL 1`、检查 `cpu.stat` `nr_throttled` 及 `OMP_NUM_THREADS` / `OPENBLAS_NUM_THREADS` / `MKL_NUM_THREADS` | **线程过订阅 / 核争抢（`os-sched` / `cpu-bound`）** | 即使 `nr_throttled=0` 也须限制每进程底层线程数（通常 1~4）并按卡绑核：2×Ascend 910C 实测 `OMP_NUM_THREADS=4` 较 `8` 长文本吞吐 `+3.88%`、短文本 ITL P99 降 `-25.3%`（见 [Ascend 910C 档案](../wiki/hardware/ascend-910c.md) 与 [910C 混合推理消融](../cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md)） |
| **H2D 拷贝慢、Tokenizer/数据预处理抖动、多 Socket 机器掉速** | `numactl --hardware` + `nvidia-smi topo -m`（或 `npu-smi info -t topo`）查卡所属 NUMA 节点 | **跨 NUMA 访存 / 跨 PCIe Root（`numa-remote`）** | 用 `numactl --cpunodebind=<n> --membind=<n>` 将进程绑到目标 GPU/NPU 所在的本地 NUMA 节点 |
| **P99 延迟周期性出现几十到数百 ms 尖刺** | 检查 CPU `scaling_governor`、C-state、THP（`/sys/kernel/mm/transparent_hugepage/enabled`）、容器 `cpu.stat` 的 `nr_throttled` | **节能降频 / THP 内存整理停顿 / 容器 cgroup CPU 限流（`os-sched`）** | 切 `performance` 调频、检查 THP 改 `madvise`、取消或放宽 cgroup CPU quota |
| **进程内存持续上涨、多线程分配慢、fork 后内存暴涨或 `Bus error`** | `free -h`、`df -h /dev/shm`、查看是否用默认 `glibc malloc` 或在 Python Dataset 里存大 dict/list | **内存分配器锁争抢 / CoW 膨胀 / `/dev/shm` 不足（`memory-cap`）** | 对比 `LD_PRELOAD` 切换 `jemalloc`/`tcmalloc`、扩容 `--shm-size`、大索引改 `mmap`/`Arrow` 只读共享 |
| **从 x86 迁到 ARM64（如鲲鹏）后内存占用异常高或性能不达预期** | `getconf PAGESIZE`（64KB vs 4KB）、`lscpu` 查 NUMA 数与单核频率 | **ARM64 64KB 页大小放大碎片 / 更多 NUMA 节点跨访** | 核查内存分配器对 64KB 页的适配、细化 NUMA 绑核、注意单线程 Python 逻辑对低单核频的敏感度 |
| **纯 PCIe 多卡（如多卡 5090）或跨机通信带宽远低于理论值** | `lspci -vvv \| grep -i ACSCtl`、网卡中断亲和、IB/RoCE 与 `sysctl` 缓冲配置 | **PCIe ACS 绕行 CPU / 网卡与内核参数未调优（`comm`）** | 核查 BIOS/内核 PCIe ACS 设置、NIC 与加速卡同 NUMA 亲和、检查 NCCL/HCCL 日志是否 fallback |
| **高并发子进程解码/准备慢，但常驻 GPU 模型服务耗时正常、首末请求派发跨度暴涨** | 对比模型服务耗时与首末请求派发跨度；检查是否运行在 **PRoot / 兼容层** 下、是否由解析子进程反复 `import torch/transformers`、及 cgroup v1/v2 真实配额 | **兼容层系统调用跟踪放大（PRoot）** 或 **轻量解析进程误加载重型推理框架（`os-sched` / `cpu-bound`）** | 保留 GPU 模型不变、将高并发 CPU 准备切至原生进程（实测 `27.48 → 8.52 s`）；轻量文本解析延迟导入框架（`25.6 → 0.2 s`）；详见 [本地运行时与原生 CPU 准备](../wiki/system/os-local-runtime-and-native-preprocessing.md) 与 [Intel x86_64 平台档案](../wiki/hardware/cpu-x86-intel-f6m173.md) |
| **昇腾 Atlas A3 容器通信初始化挂死（`RunAicpuKfcResInitV2` / `507018`），或升级驱动重启后 NFS 变空目录 / 容器被误删** | 核对宿主机 HDK 驱动版本（如老 `C19` vs `25.5.1/C23`）、用 `mountpoint -q`（严禁 `findmnt -T`）检验 NFS 挂载，停机前检查容器 `HostConfig.AutoRemove` | **宿主机驱动与容器内 CANN 9.3.0 不匹配 / 未写 `fstab` 重启掉挂载 / `AutoRemove=true` 容器 `docker stop` 自删** | 按 [Atlas A3 HDK 25.5.1 驱动固件升级 Runbook](ascend-a3-hdk-upgrade.md) 先 Firmware 后 Driver 覆盖升级并守住 `exit 2` 三条件门禁与 8m18s 重启窗口；迭代权重优先落本地盘（`~20×` 读速） |
| **ARM64 宿主机在线生成视频尾段 MP4 封装卡顿，或高并发 Host 准备慢于设备计算** | 检查异步封装环形缓冲槽位数与 `slot_wait`（2 槽易反压阻塞 D2H/解码）、`libx264` 预设与纯 CPU 预处理是否串行执行 | **Pinned 环形缓冲槽位过少引发背压 / Host 串行读盘与噪声采样未与设备窗口重叠（`cpu-bound`）** | 扩至 4 槽 Pinned Ring（实测 `slot_wait 0.33 s → 78–89 µs`）配 `ultrafast/CRF 18`；将多图解码与严格顺序 RNG 预采样放到纯 CPU 线程重叠（零设备争抢）。见 [x264 档位选择](../wiki/data-pipeline/video-encode-codec-and-x264-pareto.md) 与 [NPU SP 重叠与显存治理](../wiki/inference/npu-ascend-sp-quanta2a-comm-overlap-and-memory.md) |
| **容器按宿主机可见核数绑核后反而显著变慢，`cpu.stat` 飙升大量限流或 NUMA 查询失效** | 对比 `/sys/fs/cgroup/cpu.max`（或 `cpu.cfs_quota_us`）与 `os.sched_getaffinity(0)`、检查 `throttled_usec` 及 `nvidia-smi` 8 位 PCI 域前缀（`0000xxxx:`） | **`cpuset > cpu.max` CFS 配额冲撞 / 8 位 PCI 域解析失败致跨 NUMA（`os-sched` / `numa-remote`）** | 全容器唯一绑核并集严格封顶至 `<= N_quota` 并按本地 NUMA 切分；查 sysfs NUMA 时兼容截去 8 位 PCI 域前 4 位 `0000`。见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |
| **多机同配置同负载吞吐掉速明显，但 `nr_throttled=0` 且 `governor=performance`** | 对比各物理节点跑等量样本的总 CPU-s（`cpu.stat usage_usec`）及单阶段 CPU 耗时 | **集群个别物理节点单核/内存性能劣化木桶（`cpu-bound`）** | 先核对各机总 CPU-s 是否出现单机显著偏高的劣化节点，避免把单机物理硬件木桶误诊为多机通信/架构扩展墙；见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md) |
| **百节点级离线集群 Head 临时 SQLite Checkpoint 日志随轮次变慢，或 `/dev/shm` 多进程缓存写速跌破 `1 GiB/s`** | 查临时盘 SQLite 是否默认 rollback journal + `4 MiB` cache；查 `/dev/shm` 写盘是否把 `posix_fallocate` / 同步拷贝包在全局 `flock(LOCK_EX)` 内 | **SQLite 小缓存与同步日志在 5M+ 行时退化 / `/dev/shm` 全局锁串行化 IO（`io-bound` / `os-sched`）** | 可重建临时盘 SQLite 启用 `WAL + synchronous=OFF + 128 MiB cache`（保留事务回滚，375 节点 5.625M 行实测尾窗 `2.65→1.20 s` / `2.21×`、总计 `-49.3%`）；`/dev/shm` 改 `<0.1 ms` 租约 + 异步 Pinned Ring（`-97.3%`）。见 [Ray Data 调度与背压治理](../wiki/data-pipeline/ray-data-scheduling-and-backpressure.md) 与 [64 卡全非 4K 零损视频管线消融](../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md) |
| **每步第一个归约慢，后续同形状归约正常** | 对齐各 rank 到达时刻，运行时初始化后用 `taskset -apc <pid>` 读取各线程核集 | 可能是 Host 发射偏斜，先排除解图与推理线程重叠 | 分别核查 Sidecar、Worker、EngineCore 和容器配额，见[鲲鹏 920](../wiki/hardware/cpu-arm64-kunpeng.md) |
| **分布式共享文件系统（NFS/SFS）热重启停顿 20–25 min、百节点 Head 报 FD 耗尽，或原生 C++ 对象存储 SDK 多线程偶发 `SIGABRT` / 子进程孤儿残留** | `py-spy` + `/proc/<pid>/io` 查共享盘 SQLite 是否执行高频随机 `json_each JOIN`、核对 `open_fds` 与连接池上限、查碎片扫描线程数与 `PR_SET_PDEATHSIG` / `killpg` 清理 | **共享盘随机 B-tree 页读延迟放大 / 无界 SQLite 连接池耗尽 FD / 原生 C++ 对象存储 SDK 嵌套线程不安全（`io-bound` / `os-sched`）** | 共享盘查重改单遍顺序扫描进内存紧凑 `uint64` 数组 + `64 MiB` cache（6.6M×3.1M 行实测 **`1.358 s`** 消 `20–25 min` 停顿）；Head 锁 8 连接池 + 256 线程上限；原生 C++ 对象存储 SDK 碎片扫描锁单线程 `workers=1`；常驻 spawner 线程设 `PR_SET_PDEATHSIG` + 无条件 `killpg` 清进程组。见 [千卡 DataLake 控制面治理](../wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md) 与 [复盘案例](../cases/2026-12-23-datalake-3000gpu-ray-controlplane-and-backpressure.md) |
| **Ascend 950 容器启动报 `507033 (TsdOpen failed)`，或 8 卡双 4-NPU 域 HCCL 建链报 `EI0006`** | 核查容器 `/dev/ub*` 灵衢设备节点、`--cap-add` 权限与是否残留旧 `/dev/devmm_svm`；跑 `npu-smi info -t topo` 查是否拆为 `0–3`/`4–7` 双域并核对 `HCCL_NPU_SOCKET_PORT_RANGE` | **沿用 910B 容器模板漏挂 950 灵衢设备节点 / 双 4-NPU UB 域与 `HCCL_NPU_SOCKET_PORT_RANGE=auto` 冲突（`os-sched` / `comm`）** | 补全挂载 `/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}` + `--cap-add=IPC_LOCK/SYS_NICE/SYS_RESOURCE` 并移除 `/dev/devmm_svm`；双 4-NPU 域务必执行 `unset HCCL_NPU_SOCKET_PORT_RANGE`。见 [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md) 与 [Ascend 950 全生态审计案例](../cases/2026-12-23-ascend-950-architecture-and-kernel-ecosystem-survey.md) |
| **8 卡 Ascend 950 DT 启动 BF16 分层卸载（DLO）常驻服务直接报 `aclrtMallocHostWithCfg` `EL0004`，但宿主机 `free -h` 仍有数百 GiB 可用内存** | 检查是否同时开启 `--enable-distributed-layerwise-offload --dlo-no-use-allgather --dlo-resident-layers 50`，估算 8 rank 各自锁页的 Host pinned DMA 总量（如 `8 × ~38.5 GiB`） | **每 rank 独立锁页完整 BF16 权重打爆 Ascend 宿主机锁页内存池（Pinned DMA Pool）上限，非普通系统 RAM 不足（`memory-cap`）** | 96 GiB 950 DT 直接关闭 DLO 让 50 层 DiT/文本/VAE 全常驻 HBM，仅将超大静态投影（如 `~26 GiB` 宽 AdaLN 权重）惰性移至**普通非锁页 CPU RAM**；若必须开 DLO 跑 BF16，须保留默认 allgather 切分拷贝（禁加 `--dlo-no-use-allgather`）。见 [Ascend 950 档案](../wiki/hardware/ascend-950.md) 与 [950 DT 实权全栈复盘](../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md) |
| **高并发 `FULL_DECODE_ONLY` CUDA Graph 推理服务无报错却稳定掉速 `2%–4%`，或 8 卡纯 DP 启动/冷启抖动** | 检查环境是否误继承训练侧 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`，并核对 8 卡是否共享同一 Triton/Inductor/FlashInfer JIT 缓存目录与 CPU 核集 | **`expandable_segments:True` 与静态 KV + CUDA Graph 固定内存池冲突（`memory-cap`） / 多卡共享 JIT 缓存文件锁争抢（`os-sched`）** | 静态 KV + `FULL_DECODE_ONLY` CUDA Graph 推理必须显式 **`unset`** `expandable_segments`（5090 vLLM 实测开启反慢同卡 `-2.35%` / 8 卡长稳 `-4.09%`）；8 卡纯 DP 按卡划零重叠物理核 + 独立本地 NVMe JIT 缓存。见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) 与 [Intel x86_64 264-vCPU 档案](../wiki/hardware/cpu-x86-intel-f6m173.md) |
| **昇腾 NPU（910C / 950 DT）多卡训练开启异步预取、提前回搬或拉长同步间隔后，步时暴涨且最差卡 `alloc_retries` 飙升** | 并列采集最差卡分配重试次数、设备已分配峰值、Host 锁页池与传输/回搬时序，与同形状按需回搬基线对照 | **提前回搬/过长同步间隔拉长设备缓存驻留生命周期，挤压反向工作区触发高频分配重试（`memory-cap`）** | 退回同形状按需回搬并收短同步间隔，及时释放大中间张量并逐层回收梯度直至全卡 `retries=0`（实测 910C 四路残差提前回搬 5 步 17 次重试、步时 `71.6→90.9 s`；950DT 原生四路残差第 2 步 128 次重试 MFU 仅 `10.43%`、融合与逐层回收后归零；同步间隔拉长至 4 层亦使重试 `0→3`、MFU `46.22%→42.62%`）。见 [910C 训练长窗复验](../cases/2026-12-30-ascend910c-moe-training-mfu.md) 与 [950 DT 训练回放](../cases/2026-12-30-ascend950-moe-training-mfu.md) |
| **8 卡鲲鹏宿主机加载 400B+ 模型做在线量化耗时 `300+ s`，或 64 GiB 910B3 流式常驻混排首步/中途步突发 `+10–25 s` 尖刺** | 检查是否 8 rank 加载后乱序回读 `mmap` Safetensors 权重分片；核对 `max_memory_reserved` 是否超过 `53.5 GiB`（触及 `NPUCachingAllocator` 整理区）及多租户宿主 CPU 波动 | **8 进程乱序 `mmap` 读盘引发宿主 Page Cache/IO 抖动（`io-bound`） / 64 GiB 910B3 高 `reserved` 触发分配器整理或共享宿主机 CPU 突刺（`memory-cap` / `os-sched`）** | 将在线量化移入加载循环内**锁步逐分片流式完成**并立即释放原 BF16 权重（实测 `342 s → < 5 s`, `-98.5%+`）；64 GiB 910B3 按序列留足 `HBM_RESERVE`（115K `14 GiB` / 135K `16 GiB`，锁定 `reserved <= 52–53 GiB`）+ `QUEUE_LAG=1`；共享宿主机评测并列报稳态步中位数与冷态端到端。见 [鲲鹏 920 档案](../wiki/hardware/cpu-arm64-kunpeng.md) 与 [8×910B3 482B MoE DiT 复盘](../cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md) |
| **容器内 vLLM `AsyncLLM` 离线校准/Hook 写 `.pt` 后下游报 `PytorchStreamReader: failed finding central directory`，或 CUDA Overlay 容器 `enforce_eager=True` 报 `-lnvrtc` 链接失败** | 查引擎日志是否出现 `force killing sub process Worker_TP0`（停机 5 s 宽限超时强杀），及 JIT 环境变量是否仅设 `LD_LIBRARY_PATH` 漏设 `LIBRARY_PATH` | **vLLM 停机 5 s `SIGKILL` 截断 `atexit` 大文件写出 / 隔离 Overlay 容器缺系统 `/usr/lib` 链接路径致 FlashInfer JIT 找不到 `libnvrtc`（`os-sched` / `io-bound`）** | 校准/Hook 达配额或遇哨兵文件后须在 **`engine.shutdown()` 之前**按层 `tmp + os.replace` 原子落盘（禁用 `atexit` 写大文件）；Overlay 容器跑原生 BF16 `enforce_eager=True` 同步设 `LIBRARY_PATH` 包含 CUDA runtime `lib/` 并指定 `moe_backend=triton`。见 [全量 2,249 条 GPTQ-v2 复盘](../cases/2027-01-02-rtx5090-moe-audio-full2249-gptq-mxfp4-and-quarot-ablation.md) |

## 2. 二分排查步骤

### Step 1：先排容器与 OS 隐性限流（1 分钟）
1. 查 cgroup 限流（容器内极高频隐蔽坑）：`cat /sys/fs/cgroup/cpu.stat`（cgroup v2 看 `nr_throttled` 和 `throttled_usec`）；
2. 查 CPU 是否锁在省电模式：`cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor`；
3. 查 `/dev/shm` 与内存余量：`df -h /dev/shm && free -h`。

### Step 2：再做 NUMA 亲和对照实验
选 1 张卡，对比「不绑核直接跑」vs「用 `numactl` 精确绑到该卡所属 NUMA 节点 + 设 `OMP_NUM_THREADS=1`」：
- 吞吐或 H2D 带宽立刻提升 → 确认存在 NUMA 跨访或线程争抢，立即把绑核策略固化到启动脚本。

### Step 3：热点采样定位用户态 vs 内核态
- 用户态 Python/C++ 热点：`py-spy top` / `perf top`（重点看是否卡在 `malloc`/`free`、JSON/图像解码、锁竞争 `futex`）；
- 内核态高 `sys%`：看是否卡在缺页中断（`page_fault` / THP compaction）、频繁小文件 `stat`/`open` 系统调用或网络中断争抢。

## 3. 常见误判清单
- **在容器里只看 `lscpu` 和 `free -h`**：很多容器显示的是宿主机总核数和总内存，但实际被 cgroup 配额静默限流，必须读 `/sys/fs/cgroup/` 下的真实上限与 `nr_throttled`。
- **把 x86 的进程/线程数经验照搬到 ARM64（如鲲鹏）**：ARM64 常具有更多物理核与更多 NUMA 节点，但单核频率与页大小（如 64KB）特征不同，需重新标定每 NUMA 节点的 worker 配比。
- **忽略多卡之间的 Host 资源共享**：即使 GPU/NPU 算力完全独立，8 个推理/训练进程仍共享同一套宿主机内存带宽、Page Cache 与 PCIe Root。
- **混淆任务账面内存预留与容器真实 cgroup 工作集，或忽略 `tmpfs` 扣减容器内存**：实测曾出现 184 个任务就绪、容器实际工作集仅 `31 GiB`（预算 `88 GiB`），却因共享阶段重复估算导致账面仅余 `0.46 GiB` 阻塞 `97%` 空槽；同时 `tmpfs` 暂存实占会直接计入容器 cgroup 内存限额（详见 [CPU 槽位调度与准入诊断](../wiki/data-pipeline/cpu-video-qc-slot-scheduling.md) 与 [Xeon 8378C 档案](../wiki/hardware/cpu-x86-xeon-8378c.md)）。
- **直接拿 `os.sched_getaffinity(0)` 绑核而不读 `cpu.max`，或在排查多机掉速前不比对各机总 CPU-s**：在 `cpuset` 暴露核数大于 `cpu.max` 的容器里按可见核绑核会触发严重 CFS 限流；而多机同负载掉速时若未先比对单机总 CPU-s，极易把单台物理劣化慢节点误诊为分布式扩展墙（详见 [ARM64 与多核容器 cgroup NUMA 绑核与共享缓存](../wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md)）。
- **在 KVM 虚拟 PCI 桥隐藏 NUMA（`numa_node=-1` / `PIX`）的多卡机上盲做静态 Socket 绑核**：实测双 Socket x86 KVM 客户机将 8 张 GPU 暴露于同一虚拟 PCI 桥（`CPU Affinity=0-263`），客户机不可知底层物理 PCIe Root 与双 Socket 的真实映射；未先经双向 H2D 带宽探针证实前严禁按卡号均分盲绑（详见 [Intel x86_64 Family 6 Model 173 档案](../wiki/hardware/cpu-x86-intel-f6m173.md) 与 [64 卡全非 4K 零损视频管线消融](../cases/2026-12-22-rtx5090-preprod-video-pipeline-lossless-ablation.md)）。
- **把分布式共享盘当本地 NVMe 跑 SQLite 随机 JOIN，或在多线程子进程中无保护调用原生 C++ 对象存储 SDK**：在共享文件系统上跑 805 次 `json_each JOIN` 实测拖停 1,000 卡热重启 `20–25 min`，无界连接池在 275 节点直接打爆 Head FD；而原生 C++ 对象存储 SDK 在嵌套多线程碎片扫描下触发 `SIGABRT`，须改为顺序加载进内存紧凑索引、严格连接池上限与默认单线程碎片扫描（详见 [千卡 DataLake 控制面治理](../wiki/data-pipeline/distributed-datalake-controlplane-and-io-governance.md)）。

- **只验证绑核配置文件**。运行时可能重设 Worker 亲和性。对照各线程实际核集、迁移次数和首块分布，用单变量复测隔离效果。见[910B1 图文 1P1D](../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md)。
- **沿用 Ascend 910B 容器模板（`/dev/devmm_svm`）启动 Ascend 950，或在双 4-NPU UB 域误设 `HCCL_NPU_SOCKET_PORT_RANGE=auto`**：950 漏挂灵衢设备节点 `/dev/{ubcore,uburma,ubagg,ummu,hisi_soc_cache_mgmt}` 或缺 `IPC_LOCK/SYS_NICE/SYS_RESOURCE` 权限会直接触发 `507033 (TsdOpen failed)`；双 4-NPU 域（`0–3`/`4–7`）保留 `auto` 端口范围会触发 `EI0006` 建链失败，须移除旧 `/dev/devmm_svm` 补齐灵衢挂载并 `unset HCCL_NPU_SOCKET_PORT_RANGE`；此外 8 卡 BF16 服务关闭 DLO allgather 锁页完整权重会在宿主机尚有数百 GiB 空闲普通 RAM 时触发 `aclrtMallocHostWithCfg` `EL0004` 锁页池 OOM，96 GiB 950 DT 应关闭 DLO 改用普通非锁页 CPU 惰性卸载静态宽投影（详见 [Ascend 950 硬件约束档案](../wiki/hardware/ascend-950.md)）。
- **将训练环境的 `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 直接带入高并发 CUDA Graph 推理服务，或 8 卡 DP 共享同一 Triton/Inductor/FlashInfer JIT 缓存目录**：5090 vLLM 实测 `expandable_segments:True` 会令 `FULL_DECODE_ONLY` CUDA Graph 8 卡稳态反慢 **`-4.09%`**（`6,780→6,503 tok/s`），推理启动脚本须显式 `unset`；同时 8 卡单卡纯 DP 并发压测须给每卡划定零重叠物理核（如 `11` 物理核/卡 + `OMP_NUM_THREADS=1`）并隔离每卡本地 NVMe JIT 缓存目录（详见 [Blackwell 消费卡 vLLM MoE 量化与无损投机](../wiki/inference/gpu-blackwell-vllm-moe-quant-and-spec-decode.md) 与 [Intel x86_64 264-vCPU 档案](../wiki/hardware/cpu-x86-intel-f6m173.md)）。

## 4. 常驻多模态模型：Host 与设备内存的二分

1. **驱动显存高** → 并列读取PyTorch allocated、reserved−allocated和驱动额外开销；先确定是不是活跃张量/通信/模型，不能把`empty_cache()`当释放活跃权重的方法。
2. **请求后内存升高** → 等编码/封装/哈希排空，对同shape、同表和同阶段比较；切换表/首次形状触达单列，检查model/master身份与load次数，避免把合法常驻缓冲认作泄露。
3. **RSS/PSS变化与allocated不一致** → 区分page cache、CPU master、锁页副本、fork共享页比例；单rank PSS上升不必然是私有物理内存增长。记录整组PSS和采样非原子性，短矩阵不下长期无泄露结论。
4. **多stream后高水位升高** → 即使一支稍后offload，先前两个模型/工作区重叠仍构成峰值；为并发预留Host/显存，先比较串行同shape再决定启用，未测NUMA/cgroup原因不得臆测。
5. **parent或wrapper退出但卡未释放** → 核对完整子进程树、八rank、编码器子进程及CPU master/PSS；无RSS zombie与真正持有内存的活进程分开。外部任务占用时不强求全机归零，更不清他人进程；共享宿主机若遇外部容器发送 `SIGTERM` 中断长时压测，须如实标明中断点与步级数据，严禁拼凑或混入稳态端到端中位数。
6. **采样无异常但仍OOM** → 10秒HBM/RSS或30秒PSS可能遗漏瞬时申请；以allocator高水位和首异常rank/阶段/申请量补证。使用已有单实例采样，不为每case另起监控或反复重载同模型。

上述条目为内存与生命周期观测方法，不替代 Host NUMA、cgroup、PRoot 或 OS 调参消融；原有相关规则保持。证据与例外见 [扩散容量与测量](../wiki/inference/diffusion-capacity-and-measurement.md)、[Ascend 性能测量与工具边界](../wiki/system/npu-performance-measurement-and-evidence.md) 及 [总案例](../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)。
