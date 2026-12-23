---
title: "Ascend 910C 35B-A3B：vLLM 0.35.0 BF16 SSM 级联压缩（RDMA -90.1% / 411.16 tok/s/die）、ReplaySSM 算力换容量消融、稀疏保留零截断（+47.0%）与异步卸载实证"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [comm, memory-cap, memory-bw, compute, launch-bound]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 64 GiB/die; 320-vCPU ARM64 host, Driver 25.5.1)"
stack: "vLLM 0.35.0 + vLLM-Ascend (digest-pinned sha256:e0f47537) + CANN 9.3.0.P253 + torch_npu 2.13 + MooncakeConnectorV2 + C++17 PD Proxy"
os_env: "Linux ARM64 container (W4A8 Hybrid GDN/Attention MoE VLM, MTP=2)"
workload: "3P+1D Dual-APC BF16 SSM (O6C vs O6E ReplaySSM A/B, Short/16K Shared/Cold Suite 2), 1-Die Sparse-Retention Scheduling A/B (O8B), Host-DRAM Offload Micro-Bench (O7), 5-run Full 2,374-Q MME"
outcome: success
status: verified
updated: 2026-12-20
tags: [ascend-910c, vllm-0.35, bf16-ssm, replayssm, hybrid-apc, mamba-sparse-retention, mooncake, rdma, host-dram-offload, mme-lossless, pd-disaggregation]
---

# Ascend 910C 35B-A3B：vLLM 0.35.0 BF16 SSM 级联压缩（RDMA -90.1% / 411.16 tok/s/die）、ReplaySSM 算力换容量消融、稀疏保留零截断（+47.0%）与异步卸载实证

> **可复现与归属声明**：本案全部实测锁定同一 `320-vCPU` Atlas A3 节点与不可变镜像摘要 `quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af919212ee3f9deb548bbbbde9e5a25b4f0`；全量 MME（`2,374` 题，`enable_thinking=false`）统一对照同机冻结 Pure Stock 三连测统计基线 **`2186.23 ± 11.85`**（`±2σ = [2162.5, 2209.9]`）。稀疏保留调度改进显式承继上游 `vllm` RFC `#70060` / `#70469` / `#63670` / `#43559` 先验机制；原生 Host-DRAM 卸载交错 KV 限制查重对应上游 `vllm-ascend#27140` / `#24366`。

## 1. 核心正向突破（Gain：同机单变量消融与端到端全栈记录）

| 实验项 | 归因级别 | 拓扑与配置 | 对比基线与实测结果（显式分母） | 物理机理与上游产出 |
| :--- | :--- | :--- | :--- | :--- |
| **`--mamba-ssm-cache-dtype bfloat16` 精度-粒度级联压缩** | 同机 `1P+1D` & `3P+1D` 实证（对照前序 FP32 SSM 双端 APC） | `1P+1D` & `3P+1D`（`BLHNC`, `MBT=8960=14×640`, `MTP=2`, C++17 Proxy + 缓存 `static_kernel=true` + Super Kernel） | ① 块粒度由 `1152→640`（`1.80×` 细化），KV 总块数 **`+79.6%`**（`1,816` 块 / `989K` tok）；② 16K 共享命中 Mooncake RDMA 由冷全量 `493.3 MB / 3,416 ranges`（FP32 双端 APC `91.8 MB / 281 ranges / 1.19 ms`）再压至 **`48.99 MB (-90.1%, 10.07×) / 193 ranges (-94.4%) / 0.84–0.88 ms` 亚毫秒**；③ `3P+1D`（`O6C`, `ReplaySSM=OFF`）刷新全维度记录：短文 `c=16` **`207.83/die`**（`+7.2%` vs `0.34.0` Crown）、`c=48` **`411.16 tok/s/die`**（`1,644.63` 总吞吐, `TPOT 29.19 ms`）；16K 共享 `c=32` **`300.65/die`**（`TTFT P50 1.18 s / P95 1.86 s`, `TPOT 26.61 ms`）、`c=48` **`335.64/die`**（`+28.4%` vs Crown）；冷 Suite 2 `7.5 QPS` SLA PASS（`228.21/die`, `1.567M tok/MW`）、`9.5 QPS` **`1.947M tok/MW`**（`0.514 J/tok`, `+35.0%` vs Crown）；④ 连续 4 轮全量 MME **`2181.25 / 2184.57 / 2191.53 / 2177.17`**（全部落在 `±0.76σ`，`parsed >= 91.70%`）100% 无损 | 混合架构中 Attention `block_size` 被最大 Mamba 状态页字节数撑大；将 30 层 GDN `ssm_state` 从 FP32 降至 BF16 直接将状态页减半，触发「块粒度收缩 → KV 块池倍增 → PD 增量尾块变小 → RDMA 破亚毫秒」四级级联收益 |
| **稀疏保留零截断 Mamba 预填充调度（`vllm#75865`）** | 同物理卡 `die 0` 单变量 A/B（默认 `MBT=2048`, `APC=ON`, `B=1152`） | `1-Die TP=1`（冷 `32K` `c=1/c=4` + 热共享前缀命中 + 全量 MME） | 零改配置、零改算子下：① 冷 `c=1` Prefill 吞吐 **`7,564.3 → 10,973.1 tok/s`（`+45.1%` / `1.451×`）**，归一 TTFT `-31.1%`；② 冷 `c=4` 聚合吞吐 **`7,471.5 → 10,983.6 tok/s`（`+47.0%` / `1.470×`）**；③ 热共享前缀命中 TTFT 中位数 **`485.25 → 252.69 ms`（`-47.9%` / `1.92×`）**；④ 全量 MME **`2190.41`（`z=+0.35σ`, `parsed 91.95%`, `prefix3 81.93%`, `0` 错）**无损；上游 `vLLM` 核心 CPU 单测 **`437/437` 全绿** | 默认稀疏保留（`prefix_cache_retention_interval == 0`）下 `MambaManager.reachable_block_mask` 本就丢弃所有内部块边界，但 `Scheduler._mamba_block_aligned_split` 仍强制把每个非末 chunk 向下取整至 `block_size`（白白截丢 `43.8%` 预算）；稀疏模式下改为仅对齐 `lcm(hash_block_size, checkpoint_alignment)`（无子块检查点时为 `1`）并移除多余中间边界切割，依赖已有 `_mid_block_states` + 融合对齐核零侵入生效 |
| **Atlas A3 `O(1)` 递归态 vs `O(L)` 注意力 KV 宿主机 DRAM 异步卸载微基准** | 同机 Pinned D2H/H2D 实测（`512 GiB` Host DRAM 口径） | `1-Die` Atlas A3 实测带宽 `57.5 GB/s` | BF16 `O(1)` 30 层 GDN 检查点仅 **`31.8 MiB`**：H2D 恢复 **`0.579 ms`**（对比 128K `O(L)` Attention KV **`57.51 ms`** 快 **`99.3×`**），512 GiB Host DRAM 密度 **`16,509` vs `156` 会话（`105.8×`）**；INT8 检查点（`17.2 MiB`）达 **`0.328 ms`（`175.3×`）/ `30,440` 会话（`195.1×`）** | 揭示混合模型跨层状态复杂度不对称性：递归检查点为常数体积 `O(1)`，天然适合以亚毫秒成本常驻 Host DRAM 做万级多轮冷会话缓存 |

## 2. 关键场景分界：`--use-replayssm` 算力换容量双面性（同机 `O6C` vs `O6E` 严格 A/B）

在完全一致的 `3P+1D` `0.35.0` 全栈配置（`Dual-APC + BF16 SSM + BLHNC + MBT=8960 + MTP=2 + C++17 Proxy + static_kernel + Super Kernel`）上单变量叠加 `--use-replayssm`（先以 `vllm-ascend#27238` 修复 Qwen4 MTP 缓存配置启动崩）实测对照：

| 负载维度 | `O6C`（`ReplaySSM=OFF`） | `O6E`（`ReplaySSM=ON`） | 增量与部署分界 |
| :--- | :--- | :--- | :--- |
| **单 Die KV 容量** | `989,440` tok（`15.10× 64K`，mamba pad `15.94%`） | **`1,059,108` tok（`16.16× 64K`，`+7.0%`，pad `6.63%`）** | ReplaySSM 将每请求投机 Mamba 槽位从 `3→1` 块 |
| **短文 `c=16 / 32 / 48`** | **`207.83 / 325.91 / 411.16` tok/s/die**（`TPOT 19.25 / 24.55 / 29.19 ms`） | `185.56 / 286.70 / 348.01` tok/s/die（`TPOT 21.56 / 27.90 / 34.48 ms`） | **`-10.7%..-15.4%`（`+2.3–5.3 ms` TPOT）**：ReplaySSM 每步投机校验需重放环状状态，而 3 槽模式为零算力索引 |
| **16K 共享 `c=48` / `c=64`** | `c=48` **`335.64/die`**（`c=64` 未测） | `c=48` `334.46/die`（`-0.35%` 持平）；**`c=64` `386.38/die`（`1,545.51` 总吞吐, `0` 错）** | 超高并发下 Attention 主导步时，ReplaySSM `+7.0%` KV 余量稳定解锁 `c=64`（短文 `c=64` 达 `400.49/die`） |
| **冷 Suite 2 `7.5 / 9.5 QPS`** | **`7.5 QPS` SLA PASS（`228.21/die`, `1.567M tok/MW`）；`9.5 QPS` `273.32/die`（`1.947M tok/MW`）** | `7.5 QPS` SLA FAIL（`203.19/die`, `TPOT P90 39.73 ms`）；`9.5 QPS` `212.53/die`（`1.513M tok/MW`） | **黄金部署铁律**：时延 SLA（`TPOT <= 35 ms`）与能效优先档**关闭 `--use-replayssm`（用 `O6C`）**；仅在 HBM 容量受限的超长文（`128K–1M`）或极限并发（`c >= 64`）档按需开启 `O6E` |
| **全量 2,374 题 MME** | **`2184.57`（`-0.14σ`, `parsed 91.70%`）** | **`2177.17`（`-0.76σ`, `parsed 92.08%`, `prefix3 82.27%`）** | 均严格无损 PASS |

## 3. 排雷边界与上游缺陷修复（Pitfalls & Fixes）

1. **禁止在含 SFS/NFS 挂载的昇腾宿主机执行 `fuser /dev/davinci*`**：实测 `fuser` 遍历僵尸远程文件系统挂载点会在内核 `D` 态无限期挂死；设备占用巡检一律改用 `timeout 25 npu-smi info`。
2. **禁止多并发容器共用同一可写 Triton/Inductor 编译缓存目录**：两容器并行挂载同一可写缓存目录并在启动期并发编译，会触发预热期 `ConnectionResetError` 竞态崩溃；多容器并行实验须按容器隔离缓存目录或仅只读挂载预热好的只读缓存。
3. **原生 `--kv-offloading-backend native` 在当前 `0.35.0` 混合模型受限**：交错 `(K, V)` 页合并报 `stride_bytes=262144 != 131072`（上游追踪于 `vllm-ascend#27140` / `#24366`），且 `--use-replayssm` 当前显式限定仅配合 Mooncake 连接器使用。
4. **上游内核与运行时缺陷修复**：
   - `vllm-ascend#27238`：修复 Qwen4 MTP 叠加 `--use-replayssm` 时的 Mamba 缓存配置冲突。
   - `vllm-ascend#27242`：修复 Ascend Triton `precopy.py` / `postprocess.py` 漏判 positional Mamba 状态（`conv_width < 0`）导致投机接收 `>1` token 时误加 `token_bias` 静默读错 block table 列（含 ReplaySSM 路径），补齐零卡 CPU 解释器单测（修复前 `6/8` 失败 → 修复后 `8/8` 逐字节通过）。
   - `vllm-ascend#27243`：修复 `AscendMambaHybridModelState.finish_execution(failed=True)` 遗漏清理逐层 KV 池连接器 `_layerwise_mamba_copy` 导致异常 step 后下一健康 step 误报 `RuntimeError` 崩服的问题，并在 `finally` 中以 `has_kv_transfer_group()` 守卫释放连接器句柄。
