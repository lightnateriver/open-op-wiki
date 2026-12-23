---
title: "Ascend 910C (Atlas A3) 16 卡 8P+8D PD + 714 GiB Slab-Packed L2 DRAM：480 租户 9.09× TTFT、三跳无损与 Belady 统一槽位悬崖实证"
domain: inference
granularity: L4
accelerator: npu
chip: 910c
interconnect: [hccs, roce]
bottleneck: [memory-cap, memory-bw, comm-bound, cpu-bound]
model_arch: moe
hardware: "1 node × 16× Ascend 910C (Atlas A3, 320 vCPU ARM64, 2,010 GiB Host DRAM, 8P+8D)"
stack: "CANN 9.3.0 + vLLM 0.35.0 + vLLM-Ascend + MooncakeConnectorV2 + OffloadingConnector (MultiConnector)"
os_env: "Linux aarch64, --net=host --ipc=host"
workload: "480-720 tenants × 26K tokens (12.5M-18.7M tok) multi-tenant FIFO eviction/reload + 3-hop 26K needle-in-a-haystack parity + Belady LRU cliff scan"
outcome: success
status: verified
updated: 2026-12-23
tags: [ascend-910c, atlas-a3, qwen4, moe, gdn, pd-disaggregation, mooncake, l2-offload, pinned-slab-pack, belady-cliff, mamba-align, multi-connector]
sources: []
---

# Ascend 910C (Atlas A3) 16 卡 8P+8D PD + 714 GiB Slab-Packed L2 DRAM 实证复盘

## 背景与架构结论
- 在 16 卡 `8P+8D` PD 分离集群（`Qwen4-35B-A3B-w4a8`，`2,010 GiB` 宿主 RAM）上验证 **P-only Host DRAM L2 卸载**（8P 挂 `MultiConnector(MooncakeConnectorV2 + OffloadingConnector)`、8D 保持纯 `MooncakeConnectorV2` 不挂 L2）。
- **核心架构定理**：PD 分离下 **只需给 Prefill 侧挂 L2，Decode 侧严禁挂 L2**——D 侧仅需承接当前 in-flight 并发（如 `C=64 / 8D = 8 req/D`，仅占 D HBM ~18%），已完成请求由 LRU 正常驱逐；回访时由 P 从本地 Host DRAM L2 毫秒级回载前缀再经 RDMA 传 D，宿主内存占用大幅降低且彻底避免 D 侧 OOM。

## 核心金印结果（`50 GiB/P` 标称 → `89.25 GiB/P × 8 = 714 GiB` Slab-Packed L2，宿主余 `742 GiB free`）
- **480 租户 × 26,007 tok（`12.48M` tokens，`60/P` 超单 P HBM `44/P` 达 `1.36×`，`blocks_per_chunk=4` + `coalesced_1dma` + `VLLM_ASCEND_PINNED_SLAB_PACK=1`）**：

| 轮次（`480 × 26K`, `c=32`, `0` 错） | 成功数 | 总墙钟 | TTFT P50 | TTFT P95 | 外部 L2 命中证明 |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **R1 冷写（P→L2 + P→D）** | `480/480` | `114.45 s` | `7,598 ms` | `7,937 ms` | `store = 37.73 GB/P`（`301.84 GB` 聚合） |
| **R2 FIFO 回访（L2→P→D）** | `480/480` | **`12.87 s` (`8.89×`)** | **`836 ms` (`9.09×`)** | **`958 ms` (`8.28×`)** | `ext_hits = 1.536M/P = 60×25,600`（**`98.4%` 理论上限**，`host=1.536M, device=0`，`load == store == 37.73 GB/P`） |

- 热态复跑 R2 TTFT P50 进一步压低至 **`686 ms`（`11.2×`）**。
- **三跳链路 26K 捞针 100% 精度无损**（`P-L2 → P-HBM → Mooncake RDMA → D-HBM`，`temperature=0, max_tokens=64` + 精简指令，避免推理模型 `max_tokens=32` 截断思考前缀）：**R1 召回 `480/480 (100%)`、R2 召回 `480/480 (100%)`**，`0` 错；累计 `load_bytes = 113.19 GB/P`，`external_prefix_cache_hits` 精确逐轮累加 `+1.536M/P`。

## Belady 悬崖扫描与统一槽位物理公式（精确归因）

| 租户数（`8P+8D`, `50 GiB/P`） | 每 P 租户数 | 工作集 / HBM | R2 TTFT P50 | R2 外部 L2 命中 | store / load 行为 |
| :---: | :---: | :---: | :---: | :---: | :--- |
| `480` | `60/P` | `1.36×` | **`686–836 ms` (`9.1–11.2×`)** | **`98.4%`（满中）** | `store == load == 37.73 GB/P` |
| `600` | `75/P` | `1.70×` | `7,608 ms` | **`0%`（Belady 悬崖）** | `store +95 GB, load +0` |
| `640` | `80/P` | `1.82×` | `7,633 ms` | **`0%`（Belady 悬崖）** | `store +99 GB, load +0` |
| `720` | `90/P` | `2.05×` | `7,629 ms` | **`0%`（Belady 悬崖）** | `store +114 GB, load +0` |

- **精确物理根因**：`VLLM_ASCEND_PINNED_SLAB_PACK=1` 自身仅引入 **`0.26%`** 对齐损耗（`134.40 → 134.75 GiB` / `89.06 → 89.25 GiB`）并相对原生 `CachingHostAllocator` pow2 向上取整**实省 `23.8%`（~`336 GiB`）锁页内存**。悬崖发生在 `60–75/P` 的真正原因是 vLLM `CPUOffloadingSpec` 的**统一槽位记账**：每条 26K 请求占用 **`14` 个统一 chunk 槽位**（10 QSA + 4 Mamba，哪怕单个 Mamba chunk 仅 `8.27 MB` 也占 1 整槽），`50 GiB/P` 标称池约提供 **`~945` 槽位/P → `945 ÷ 14 = 67.5 租户/P`（8P 合计 ~540 租户）**；一旦超过 `67.5/P`，FIFO 回访即触发 LRU Belady 级联淘汰并骤降至 `0%`。

## 何时别用 / 踩坑与工程边界（Caveats）
1. **宿主内存安全线（`50 GiB/P` 为 16 卡 A3 甜点）**：`76 GiB/P`（实 slab `~1,078 GiB`）叠加 8D host 嵌入表（~`293 GB`）与权重（~`208 GB`）在 480 并发瞬态下触发宿主机 `oom-killer` 杀 D；降回 **`50 GiB/P`（余 `742 GiB free`）** 彻底消除 OOM。`>2× HBM` 超大工作集交由单卡大 L2 池的 Ascend 950DT 承接。
2. **必须开启 `VLLM_ASCEND_MAMBA_OFFLOAD_REPLAY_ALIGN=1`**：`blocks_per_chunk=4 (2560)` 下凡 `(L // 640) % 4 != 0` 的非对齐长度在 Turn-1 会静默丢弃 Mamba 致 Turn-2 零命中；生产混合长度务必默认开启对齐补丁。
3. **`56 GiB/P` 路由倾斜长尾教训**：`56 GiB/P`（余 `661 GiB free`）虽将 480 租户 P50 降至 `623 ms (10.9×)`，但网关分发倾斜（单 P 承接 `154` 请求 vs 均值 `60`，`prompt_tokens` `4.0M vs 2.65M`）导致 P95 拉高至 `56 s`；且单 P 槽位仅扩至 `~75/P` 仍无法容纳 `720 (90/P)`，综合仍锁定 **`50 GiB/P`**。
4. **推理模型捞针验证须关思考或放开 `max_tokens >= 64`**：否则 32 token 截断思考前缀造成假性召回下降（非 KV 损坏）。
