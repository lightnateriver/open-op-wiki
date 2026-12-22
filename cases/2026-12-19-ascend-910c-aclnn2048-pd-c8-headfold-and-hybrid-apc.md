---
title: "Ascend 910C 35B-A3B：ACLNN=2048 黄金甜点、C8_HeadFold 破除 PD DMTP 三重墙、vLLM 0.35 混合 APC 与 192vCPU 独立画像复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [memory-cap, launch-bound, comm, cpu-bound, compute]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 64 GiB/die; 320-vCPU & 192-vCPU ARM64 hosts strictly isolated, Driver 25.5.1 & 26.1.3)"
stack: "vLLM-Ascend (v0.34.0 frozen & v0.35.0 digest-pinned) + CANN 9.3.0.P253 + torch_npu 2.10 + AscendC (dav-2201) + Triton-Ascend + MooncakeConnectorV2"
os_env: "Linux ARM64 container (W4A8 46 GB target + Apache-2.0 Piggy12 DFlash2 & self-trained 3L All-SWA draft)"
workload: "35B-A3B W4A8 3P+1D PD (C8_HeadFold v3 K=2/3, ACLNN 3-arm soak, 192-vCPU 3P+1D/6P+2D) & 1-Die TP=1 (v0.35.0 Hybrid APC shared-prefix, DFlash2 Triton micro-bench)"
outcome: success
status: verified
updated: 2026-12-19
tags: [ascend-910c, aclnn-cache-limit, mooncake, pd-disaggregation, dmtp, c8-headfold, int8-kv, prefix-caching, mamba-checkpoint, triton-ascend, host-profile]
---

# Ascend 910C 35B-A3B：ACLNN=2048 黄金甜点、C8_HeadFold 破除 PD DMTP 三重墙、vLLM 0.35 混合 APC 与 192vCPU 独立画像复盘

> **同机与脱敏声明**：以下 `320-vCPU` 与 `192-vCPU` 两类 Atlas A3 实机数据严格分离，绝不跨机混算增量；开源参考归属：基准防篡改三摘要与有限总体下注置信序列方法论参考 Apache-2.0 `InferMatrixLab/InferRSI` 及 Waudby-Smith & Ramdas (`arXiv:2006.04347`)；`DFlash2` 分组卷积对比源自上游 PR `#26961` / `#26978`。

## 1. 正向收益与核心定案（Gain：单变量与同机实证）

| 实验项 | 归因级别 | 机台与拓扑 | 对比基线与实测结果（显式分母） | 机理 |
| :--- | :--- | :--- | :--- | :--- |
| **`ACLNN_CACHE_LIMIT=2048` 黄金甜点三臂定位（`512 / 2048 / 10000`）** | 单变量三臂同机 A/B（300 动态变长请求） | 320-vCPU `1-Die` / `3P+1D`（`MALLOC_ARENA_MAX=4 MALLOC_TRIM_THRESHOLD_=131072`） | **`512` 发生工作集抖动**：300 请求动态墙钟 `45.5 s`（较 `2048` `41.8 s` 慢 `+8.8%`）、`C=8` TPOT `121.5 ms`（较 `2048` `61.6 ms` 劣化 `1.97×`）；**`10000` 持续泄漏且变慢**：300 请求净增 `+188.9 MB`、`C=8` TTFT `7,876 ms`（较 `2048` `5,967 ms` 慢 `+32.0%`）；**`2048` 综合最优**：净内存变化 `-9.8 MB`（零泄漏），`C=1 / C=8` TTFT 最快（`1,217.8 / 5,966.9 ms`），`C=8` TPOT 相对 `512` 降 **`-49.3%`** | 修正先前 `512` 的保守取值：单个 chunked-prefill 工作集所需 `aclOpExecutor` 条目数略超 `512`，过小引发缓存驱逐重编译抖动，过大（`10000`）引发 C++ 堆无限膨胀与哈希表退化；`2048` 精准卡在单工作集之上、内存边界之下 |
| **Decode 残余 `1.35 KB/req` 2×2 正交隔离归因** | 2×2 正交隔离（Standalone vs PD × 0%/5% TCP Abort） | 320-vCPU `1-Die` 与 `1P+1D`（`ACLNN=2048`） | Standalone 无 Mooncake：`+0.51`（0% Abort）vs `+0.55 KB/req`（5% Abort）；`1P+1D` Prefill：`+0.04 KB/req`（稳态归零）；`1P+1D` Decode：**`+1.35 KB/req`**（0%/5% Abort 无差异，Python `tracemalloc <0.5%`）；配合 `MALLOC_TRIM_THRESHOLD_=131072` 稳态 `TTE > 427 h` | 彻底排除 TCP Abort 与 Python 对象泄漏，证明残余斜率严格位于 Decode 端 C++ `Mooncake TransferEngine.batch_transfer_sync_read` 堆分配路径中，不影响 168h 生产 SLA |
| **`C8_HeadFold` INT8 KV + `REAL_PAGE_KV` + 融合 `npu_quantize` 打破 `3P+1D` PD DMTP 三重墙** | 联合突破 + 单变量微基准验证（满 12 并发预热，零 `0x2a`） | 320-vCPU `3P+1D`（4 Die，`v0.34.0`，`FA3=0`, `SKIP_CPU_LENGTH_SYNC=1`） | **单卡 KV 与精度基座**：`Piggy12 + C8_HeadFold + REAL_PAGE_KV` `64K` KV 池 `229,376 → 310,203 tok`（**`+35.2%`**），`4/4` 逐字 bit-exact、`AL=2.45–2.51` 零掉点；`3L All-SWA + C8` 达 **`478,466 tok`（`7.30× 64K`，相对 5L BF16 `+108.6%`）** 并解锁单 Die `128K`（`4.99×`）。**`3P+1D` PD 实测（`873,222` KV tok = `13.32× 64K`，相对同机 Crown V23.1 `82.86 / 458.86 / 775.45`）**：**`K=2 (AL=2.3475)`** `c=1 93.02 tok/s`（`TPOT 10.75ms`, **`+12.3%`**）、`c=16 781.60 tok/s`（`195.40/die`, `TPOT 20.47ms`, **`+0.8%`**）、解锁 **`c=24 979.49 tok/s`（`244.87 tok/s/die`, `TPOT 24.50ms`）**；**`K=3 (AL=2.5532)`** `c=1 94.10 tok/s`（**`+13.6%`**）、`c=8 461.93 tok/s`（**`+0.7%`**） | INT8 压缩草稿 KV + 真分页布局直接消解 KV 容量缩水与 Mooncake 传输带宽墙；Decode 端融合 `torch_npu.npu_quantize` + 消除每步 `seq_lens` CPU 同步 + 全图 `FULL ACLGraph` 收敛，把此前落后 `2.9×` 的 PD DMTP 拉至全面反超（全量 MME 与 Poisson SLA 验收单列跟进） |
| **`vLLM 0.35.0` 原生混合架构前缀缓存（Hybrid APC）实证** | 单变量 A/B（OFF vs ON，不可变摘要 `sha256:e0f47537...`） | 320-vCPU `1-Die TP=1`（`W4A8`, `MTP=1`, `65536`） | 开启 `--enable-prefix-caching --enable-mamba-shared-prefix-checkpoint` 后 `mamba_block_size` 自动由 `65536` 对齐为 `1152`，KV 池 `1,009,850 → 952,144 tok`（仅 `-5.7%`）；前缀命中率 **`87.84%`**（`110,592 / 125,898`）；共享前缀 TTFT：**`c=1` `705.33 → 223.75 ms`（`3.15×`）**、**`c=8` `3,340.14 → 648.59 ms`（`5.15×`，整波总耗时 `6.70 → 1.67 s = 4.01×`）**，4/4 回答语义准确零错误 | vLLM 0.35 在 GDN/Mamba 状态与 Attention 块共享边界处打桩检查点，使混合架构首次获得接近纯 Transformer 的前缀复用加速 |
| **单卡 DMTP 终极算子包 + 统一 `1024`-tile `DFlash2` Triton 核 + `seq_lens` D2H 去重** | 同卡串行 A/B & 纯设备 `NPUGraph` 微基准（`max_diff=0.0`） | 320-vCPU `1-Die TP=1`（Atlas A3） | ① 11× `DraftHyperConnection` 切 48-AIV AscendC TextGR V2 NZ（`1.44–1.68×`）+ 5 层 ctx KV 批处理（`4.6×`）+ 2D 组并行卷积（`1.35×`）：单卡串行 A/B `K=3 c=1..12` **`+1.68%..+2.72%`**、`K=2 c=8/12` **`+3.64% / +3.86%`**（`-2.26 ms/step`）；② `DFlash2` 分组卷积统一 block-persistent `1024`-tile Triton 核在 `NPUGraph` 纯设备时间下 `14/15` 点击败行并行实现（`H=2048 B=128`: `14.74 vs 47.20 us = 3.20×`；`H=5120 B=128`: `29.94 vs 49.65 us = 1.66×`）；③ `build_attn_metadata` 跨组复用 `seq_lens` 消除冗余 D2H 同步（`+0.67%..+1.63%`） | block-persistent 分块在 UB 内每块仅读一次 `base` 并复用 `prev_x`，大幅减少 HBM 重读；多 KV 组共享同一 batch 指针避免重复 `tolist()` 隐式同步 |
| **`192-vCPU` Atlas A3 独立生产基线画像与 `6P+2D` 扩展墙实测** | 独立机台全链路实测（严禁与 `320-vCPU` 混算） | 192-vCPU `3P+1D` vs `6P+2D`（Crown V23.1 `MTP=2`） | `3P+1D` `3.688 QPS` SLA PASS：**`202.8 goodput / 204.0 raw tok/s/die`**（`TPOT P95 34.0 ms`, `1.183M tok/MW`）；扩至 `6P+2D`（8 Die）`12.0 QPS` PASS：`150.97 tok/s/die`（总 `1,207.8 tok/s`，相对 `3P+1D` 仅 **`1.49×`** 而非理想 `1.85×+`） | 在 CPU 核数受限（192 vs 320 vCPU）节点上，8 Die PD 并发暴露 Host 调度/Proxy/IRQ 扩展瓶颈，需以多单元 `3P+1D` 为甜点或专项做 CPU/NUMA/IRQ 调优 |

## 2. 负向定案、排查纠偏与防重踩边界（No-Gain / Failed / Reverted）

| 尝试 / 故障 | 判定 | 完整场景与实测现象 | 物理根因与硬防护边界 |
| :--- | :--- | :--- | :--- |
| **`3P+1D` 多 Prefill 压测仅发 `warmup=1` 导致 `c=4/8/12` 暴跌 `2.7×`** | `failed`（测量失真陷阱） | 初版 `O2` 用 `--warmup 1` 仅预热 `prefill_0`，正式 `c=4/8` 打到冷态 `prefill_1/2` 触发 `16 s` Triton JIT 编译（`TTFT P95 4,645 / 4,474 ms`），吞吐伪跌至 `177 / 166 tok/s`；改为 **12 并发全集群预热**后立即恢复至 `277 / 462 / 782 / 979 tok/s` | PD 多 Prefill 节点压测预热并发必须 `>= max(4, num_prefill * 4)`，确保所有 Prefill 与 Decode 节点均完成 Triton JIT 与图预热再计时 |
| **`VLLM_PLUGINS` 局部白名单或逗号带空格导致静默跳过通用插件** | `failed`（已修复并上游提 PR `#27156`） | 传入 `VLLM_PLUGINS="ascend"`、`"ascend_vllm"` 或 `"ascend, ascend_model"`（带空格）时，平台插件加载但 `ascend_model` / `ascend_kv_connector` 被静默跳过，PD/模型注册启动失败或行为回退 | `vllm.envs.VLLM_PLUGINS` 仅按 `","` 切分且**不做 `strip()`**；双包或自定义插件白名单必须无空格列全 5 项插件，启动前自动校验拦截 |
| **Driver `26.1.3` vs `25.5.1` 的 `Piggy12` `507035` 归因闭环** | `verified`（边界隔离完成） | 同权重 `Piggy12` 在 `Driver 25.5.1 + CANN 9.3.0.P253` 下无论开/关 `DRAFT_HC_BACKEND=ascend_triton` 均 **`52/52` 全通 0 错**（`ascend_triton` 反而快 `+20%`：`23.7 vs 28.5 s`），排除草稿算子自身越界，将此前 `507035` 收缩至 `Driver 26.1.3`（或 `>2K` 混合步） | 生产 DMTP 明确绑定已认证的 `Driver 25.5.1 + CANN 9.3.0.P253`，预检对 `26.1.x + dmtp` 保持硬拦截 |
| **宿主机 `dmesg` 报 `[_devmm_svm_vm_fault_host] Reserve addr not support fault (va=0x12d3...)`** | `failed`（误诊纠偏） | 192-vCPU 节点误将 `devmm` fault 归因于 `vm.overcommit_memory=0` / `vm.max_map_count=65530`；实测调至 `1 / 6553000` 依然崩在完全相同的 VA，且正常工作的 320-vCPU 节点默认值同样为 `0 / 65530` 且历史上亦见同地址报错 | `0x12c0_0000_0000+` 为 Ascend SVM 设备侧 HBM 虚拟地址段；该报错物理机理为 **Host CPU 侧代码解引用了设备侧保留虚拟地址**，绝非 sysctl/内核故障（勿重启宿主），须用 `PYTHONFAULTHANDLER=1` 或 `gdb` 30 秒抓出精确栈回溯 |
| **`vLLM 0.35.0` 废弃 `--mamba-cache-mode` 与 `:nightly` 浮动镜像标签不可复现风险** | `failed`（接口迁移与治理红线） | `vLLM 0.35.0` 移除 `--mamba-cache-mode align`（`vllm#63830`），启动直接报 `unrecognized arguments`；且上游 `:nightly-main-a3` 每晚覆写导致后续拉取失真 | `v0.35.0+` 改用 `--enable-prefix-caching --enable-mamba-shared-prefix-checkpoint`；任何实验与发布包严禁仅写 `:nightly`/`:latest` 浮动标签，必须锁定不可变 `@sha256:` RepoDigest 并打本地静态日期标签 |

## 3. 评测严谨性与防 Reward Hacking 治理模式
- **零 NPU 防漂移工程化**：在基准账本自动封装三摘要（`harness_sha256` + `dataset_sha256` + `candidate_sha`）并在跨臂对比时阻断脚本/数据集漂移；在在线压测嵌入输出退化探针（空输出、`\ufffd`/`\x00` 乱码、4-gram 复读死循环）；在 MME/逐题一致率评估引入有限总体时间一致下注置信序列（`FiniteBettingCS`，无早停偏差）；在发布包验签阶段强制拦截未锁摘要的浮动 `:nightly` 标签。
