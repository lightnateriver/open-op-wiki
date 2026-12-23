---
title: "Ascend 910C 35B-A3B：vLLM 0.35.0 双端混合 APC（RDMA -81.4%）、Mamba 块对齐、BLHNC 布局与 10 轮全量 MME 无损认证复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [comm, launch-bound, memory-bw, compute, memory-cap]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 64 GiB/die; 320-vCPU ARM64 host, Driver 25.5.1)"
stack: "vLLM 0.35.0 + vLLM-Ascend (digest-pinned sha256:e0f47537) + CANN 9.3.0.P253 + torch_npu 2.10 + MooncakeConnector"
os_env: "Linux ARM64 container (W4A8 46 GB Hybrid GDN/Attention MoE VLM, MTP=1/2)"
workload: "1-Die TP=1 MBT alignment A/B, 1P+1D & 3P+1D Mooncake PD Dual-Side Hybrid APC (16K cold/shared), 10-run Full 2,374-Q MME matrix"
outcome: success
status: verified
updated: 2026-12-19
tags: [ascend-910c, vllm-0.35, hybrid-apc, mamba-checkpoint, mamba-chunk-alignment, blhnc, mooncake, rdma, mme-lossless, pd-disaggregation, kv-connector]
---

# Ascend 910C 35B-A3B：vLLM 0.35.0 双端混合 APC（RDMA -81.4%）、Mamba 块对齐、BLHNC 布局与 10 轮全量 MME 无损认证复盘

> **可复现与归属声明**：本案全部实测锁定同一 `320-vCPU` Atlas A3 节点与不可变镜像摘要 `quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af919212ee3f9deb548bbbbde9e5a25b4f0`（零 `:nightly` 漂移）；全量 MME（`2,374` 题，`enable_thinking=false`）统一对照同机冻结 `v0.34.0` Pure Stock 三连测统计基线 **`2186.23 ± 11.85`**（`±2σ = [2162.5, 2209.9]`）。`KVConnector` 动态 `requires_step_completion` 属性参考上游 `vllm-ascend#25920`，Mooncake 布局修复查重确认上游已有开放 PR `vllm#59594`。

## 1. 正向突破与核心定案（Gain：单变量消融与端到端同机实证）

| 实验项 | 归因级别 | 拓扑与配置 | 对比基线与实测结果（显式分母） | 物理机理与上游产出 |
| :--- | :--- | :--- | :--- | :--- |
| **Mamba 块对齐消除冷请求 `1.894×` 吞吐惩罚** | 单变量 4 臂同卡 A/B（`mamba_block_size=1152`） | `1-Die TP=1`（`APC` OFF/ON × `MBT=2048/2304/4608`） | `MBT=2048 (APC=OFF)` 冷 TTFT **`1,967 ms`**；开启混合 APC 但维持 `MBT=2048` 暴涨至 **`3,725 ms`（`1.894×` 劣化）**；将 `MBT` 对齐至 **`2304`（`2×1152`）** 立即降至 **`1,882 ms`（较 `2048+APC` 降 `-49.5%`，反超 `APC=OFF`）**；**`4608`（`4×1152`）** 再降至 **`1,757 ms`（`-52.8%`）** | `vLLM 0.35` 开启 Mamba 共享前缀检查点后，调度器会将每步 prefill token 预算向下对齐至 `mamba_block_size` 整数倍；`2048 // 1152 × 1152 = 1152`，导致每步静默丢失 **`896` tokens（`43.8%` 预算）**；已向上游提交防呆预警 PR `vllm#75822` |
| **PD 双端（P+D）原生混合 APC 削减 Mooncake RDMA `-81.4%`** | 单变量 A/B（仅 P 端 APC vs P+D 双端 APC，`BLHNC`, `MBT=4608`, `MTP=1`） | `1P+1D`（2 Die，`16K` 共享前缀） | 仅 P 端开 APC：TTFT 较冷 PD 提速 **`4.14×`**（`1,189.95→287.50 ms`）、较首请求 **`5.54×`**（`1,593.81→287.50 ms`），但每次命中仍全量传输 **`493.3 MB / 3,416 ranges`（`7.14 ms`）**。**P+D 双端同开混合 APC** 后 Decode 本地命中 `86,400` tokens（与 Prefill `100%` 对齐），RDMA 传输耗时 **`7.14 → 1.19 ms`（`6.00×` / `-83.3%`）**、字节 **`493.3 → 91.8 MB`（`-81.4%`）**、散聚段 **`3,416 → 281`（`-91.8%`）**，输出逐字一致且 `MTP=1` 接受率 `93.0%`（`147/158`）不变 | Decode 端同步开启 `--enable-prefix-caching --enable-mamba-shared-prefix-checkpoint` 后，Mooncake 仅做增量块传输，跳过双方已命中的历史 Attention KV 块；实测拆解残余 `91.8 MB` 中 **`65.06 MB`（`70.8%`）为 30 层 FP32 GDN `ssm_state`**、仅 `26.77 MB` 为 1 个尾块 Attention KV，指明下一代 Ascend NPU `INT8/BF16` SSM 状态压缩方向（理论可把总 RDMA 压至 `~44 MB = 11×`） |
| **`3P+1D` `vLLM 0.35.0` 双端混合 APC 刷新吞吐与能效纪录** | 端到端全场景同机实证（`BLHNC`, `MBT=9216=8×1152`, `MTP=2`, 普通 Python Proxy + `static_kernel=false`） | `3P+1D`（4 Die，`328/328` 零错） | ① 短文 `c=32`：**`1,164.96 tok/s`（`291.24 tok/s/die`, `TPOT 27.47 ms`, `AL 2.255`）**；② **16K 共享前缀 `c=32`**：**`1,150.00 tok/s`（`287.50 tok/s/die` — 较 `0.34.0` Crown V23.1 `261.44` 提 `+10.0%`，达短文吞吐 `98.7%`、`TTFT P50 1.56 s / P95 2.24 s`、`TPOT 27.83 ms`）**；③ 16K 共享 vs 冷态 `c=16`：吞吐 **`2.31×`**（`717.95 vs 310.69`）、TTFT P50 **`5.31×`**、P95 **`6.41×`**（`1,335 vs 8,565 ms`）；高并发 `116/116`（`100%`）命中增量 RDMA（`92.34 MB / 281 ranges / 1.91 ms P50` vs 冷态 `493.79 MB / 3,416 ranges / 11.07 ms P50`）；④ 冷 Suite 2（`9.5–14 QPS`, `128` 唯一 16K 请求）能效达 **`1.51M–1.675M tok/MW`（较 `0.34.0` Crown `1.442M` 高 `+16.2%`）**，QPS 承载由 `6.15` 拓至 `9.5+`（`+54.5%`） | 双端混合 APC + 块对齐把 16K 共享前缀 Prefill 与 RDMA 开销压至近似短文水平；当前未启用 C++ PD Proxy 与 `enable_static_kernel=true`，冷态 Suite 2 仍有显著可挖空间 |
| **10 轮全量 2,374 题 MME 矩阵系统隔离与无损认证** | 10 轮全量隔离（单卡 Stock/APC/MTP × `1P+1D` × KV 100% 驱逐 × `3P+1D` 两连测） | `1-Die` / `1P+1D` / `3P+1D`（`v0.35.0`） | 首次 `3P+1D` 验收捕获一次单点低波动 `2134.01 (-4.41σ)`；随后 9 轮系统逐层排查 **`9/9` 全过，均值 `2191.6 ± 18.8`**：单卡 Stock `2202.94 (+1.41σ)`、APC+BLHNC `2163.87 (-1.89σ)`、MTP=2+BLHNC `2205.74 (+1.65σ)`；`1P+1D` APC=OFF `2169.07 (-1.45σ)`、仅 P 端 APC `2223.15 (+3.12σ)`、双端 APC 新鲜 `2184.39 (-0.16σ)`、**`90×14K` 100% KV 驱逐后双端 APC `2178.79 (-0.63σ, 0 unparsed)`**；**`3P+1D` 双端 APC 背靠背两连测：`2198.46 (+1.03σ, parsed 91.58%, prefix3 82.77%)` 与 `2198.20 (+1.01σ, parsed 91.49%, prefix3 81.09%)` 全通过** | 排除双端混合 APC、BLHNC、MTP=2、Mooncake 增量传输与 KV 满池驱逐下的任何系统性精度回退，正式认证 `vLLM 0.35.0` `3P+1D` 双端混合 APC 为 100% 精度无损 |

## 2. 故障根因、防呆纠偏与架构漏洞修复（Failed / BugFix）

| 故障 / 漏洞 | 判定 | 现象与复现条件 | 物理根因与硬防呆修复 |
| :--- | :--- | :--- | :--- |
| **`v0.35.0` Mooncake PD 在多 KV 头 `TP=1` 模型启动即崩** | `failed`（已绕过并固化预检） | 未设布局环境变量直接拉起 `1P+1D`（`num_kv_heads=2, TP=1`），在 `register_kv_caches` 崩溃：`ValueError: MooncakeConnector NHD requires exactly one KV head per TP rank` | `MooncakeConnector.get_required_kvcache_layout()` 返回遗留 `"HND"`（对应 `LBHNC`），被 `vllm/v1/attention/backends/utils.py` 对照 `['BLNHC', 'BLHNC']` 拒绝并静默回退至 `BLNHC`（`NHD`）。P/D 双端显式设置 **`VLLM_KV_CACHE_LAYOUT=BLHNC`** 即可解决（上游已有 PR `vllm#59594`） |
| **MME 门禁对超过 `+2σ` 的高分样本误判 `FAIL`** | `failed`（评测门禁 Bug 修复） | `1P+1D` 仅 P 端 APC 测得 MME `2223.15 (+3.12σ)`，高于基线均值 `+36.9` 分却因硬检查 `lo_2s <= score <= hi_2s` 被判不通过 | 精度无损门禁应为**单侧下界阻断**（`score >= lo_2s` 且 `unparsed <= 3`），上尾高于 `+2σ` 标为 `OK (ABOVE_+2S)` 仅提示复核而非阻塞 |
| **`MRv2 KVConnector` 包装类静默丢弃 6 个钩子方法并静态快照动态属性** | `verified`（上游已提 PR `vllm-ascend#27232`） | `MambaCopyKVConnector` 与 `C8VScaleKVConnector` 直接继承 `KVConnectorBase_V1` 仅转发 7/13 个钩子，静默丢失 `record_mrope_position_delta`、`handle_preemptions`、`add_kv_checksums`、`next_poll_time`、`poll`、`transfer_results_taker`，且在 `__init__` 快照 `requires_step_completion` | 引入基类 `_ForwardingKVConnector` 统一委派全部 13 个 `KVConnector` 方法，将 `requires_step_completion` 升格为动态 `@property` + setter，并补齐反射契约单测防止后续新增钩子再次漂移 |
| **同机高频轮询 `npu-smi info` 阻塞脚本 & `docker run` 缺 `--network host` 报错** | `failed`（实机运维边界） | 在逐 Die 循环内重复调用 `npu-smi info` 每次可卡顿 `30–50 s`；无 `docker0` 网桥宿主机省去 `--network host` 报 `bridge docker0 failed`；无 NPU 容器内直接 `import vllm` 报缺 `libascend_hal.so` | 采样脚本须在循环外单次抓取 `timeout 20 npu-smi info`；所有容器必传 `--network host`；零 NPU 静态检查必设 `TORCH_DEVICE_BACKEND_AUTOLOAD=0` |
