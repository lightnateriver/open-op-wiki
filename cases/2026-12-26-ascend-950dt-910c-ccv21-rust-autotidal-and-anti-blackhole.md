---
title: "Ascend 950DT (Atlas A5) & 910C (Atlas A3) CC-Bench v2.1 零混杂消融、纯 Rust 闭环自动潮汐转岗与防坏卡黑洞复盘"
domain: inference
granularity: L4
accelerator: npu
chip: 950
interconnect: [hccs, roce]
bottleneck: [queueing, comm-bound, compute, memory-bw]
model_arch: moe
hardware: "Atlas A5 (Ascend 950DT, 8 dies, 96 GiB HBM/Die) & Atlas A3 (Ascend 910C, 8 dies, 64 GiB HBM/Die)"
stack: "CANN 9.3.0 / vLLM 0.35.0 / vLLM-Ascend (HardwareProfile unified) / MemFabric DEVICE_URMA / Pure Rust rsi-pd-router V2.18"
os_env: "Linux aarch64 (containerd/nerdctl)"
workload: "Qwen4-35B-A3B CC-Bench v2.1 (8 subsets x 3 rounds, per-round cold salt isolation, c=96 A5 / c=48 A3, MTP=2 + CG ON)"
outcome: success
status: verified
updated: 2026-12-26
tags: [ascend-950, ascend-910c, qwen4, pd-disaggregation, sr-bring, tidal-rebind, rust-router, cc-bench, link-backoff, urma]
sources: []
---

# Ascend 950DT & 910C：`CC-Bench v2.1` 零混杂消融与纯 Rust 闭环自动潮汐转岗复盘

## 结论摘要
1. **评测去偏（`CC-Bench v2.1`）**：引入逐轮冷隔离盐值（`MEAS-R{r}`）与全宽潮汐相变后，多轮前缀缓存跨轮串扰被根除；同一套纯 Rust 路由二进制实现 `rust_stock`（`least_tokens`）与 `rust_sr_bring` 同运行时消融，彻底消除跨语言网关混杂。
2. **Atlas A5 `950DT`（8 卡，`c=96`，4,896 请求/臂）实现严格单调 5 阶跃迁并首次破 `A` 级（`82.09`）**：
   - `DP=8 Stock` `31.99 (D)` → 原生 `5P+3D` `74.74 (B)` → 算子+框架优化 `76.32 (B)` → 静态纯 Rust `SR-BRing` `77.12 (B)` → **TPOT 门控闭环自动潮汐转岗 `82.09 (A)`**（17 次真机零丢包 P↔D 实时转岗，`errs=0`）。
   - 核心高难项 **`high_tidal_phase_shift`** 从 `1.34`（步 1）/ `2.58`（步 2）/ `4.07`（步 4）跃升至 **`8.64 QPS`（`SLA 48.8%`，单轮峰值 `9.52 QPS / 51.7%`，较步 2 提速 `3.35×`、较静态步 4 提速 `2.12×`）**；`adv_code_agent` 达 **`23.96 QPS`（较步 2 `+45.2%`）**。
3. **Atlas A3 `910C`（8 卡，`c=48`，`errs=0`）同运行时纯 Rust `SR-BRing` 净增 `+4.26` 分**：`43.83 (D) → 73.26 (B) → 73.25 (B) → 77.51 (B, medium)`，`adv_code_agent +31.2% QPS`（极差 `5.4%`）、`high_hotspot_skew +29.2% QPS`（极差 `13.0%`）、`high_mixed_interference +16.0% QPS`；`c=64` 回落至 `55.59 (C)` 印证 A3 吞吐拐点在 `c=48`。
4. **3 条可复用工程排雷律**：
   - **静态 `5P+3D` Prefill 不可混入 `kv_both+ACLGraph`**：仅在启用动态转岗的 swing 卡开启 `kv_both`，否则静态 Prefill 的 `VLLM_ASCEND_PREFILL_MTP_KV_ONLY=0` 会推高热点前缀尾延迟；
   - **自动潮汐转岗必须用 TPOT SLO + `min_p` 双门控**：当 Decode `TPOT ≈ 10 ms`（远低于 `25 ms` SLO）时，以过低并发阈值（`18 reqs/D`）抢切 `P→D` 会令短文/代码代理 Prefill 饥饿；提升至 `min_p=4`、`d_overload_reqs=36`、`decode_tpot_slo_ms=25.0`、`p_overload_tokens=5000` 后，综合分直接从 `79.65 (B)` 跃至 `82.09 (A)`；
   - **`least_tokens` 必须接入 `--link-backoff-secs` 掩码**：潮汐洪峰下若单卡因 `ipourma0` 队列超时退出，其活跃 token 恒为 `0`，未屏蔽坏卡会将 `93%` 新请求持续导向死槽形成黑洞；路由层接入健康掩码（全退避时 fail-open）与零深拷贝 Prefill/Decode 序列化可同时消除多模态 Base64 拷贝与坏卡雪崩。

## Atlas A5 `950DT`（8 卡，`c=96`，`CC-Bench v2.1`）5 阶对比表

| 阶段 | 配置 | 综合分 | SLA | 吞吐 | 能效 | `high_tidal_phase_shift` | `adv_code_agent` | 报错 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| 步 1 | 8 卡共址 `DP=8 Stock` | 31.99 (D) | 35.7 | 18.1 | 40.2 | 1.34 QPS (23.8%) | 2.46 QPS | 0 |
| 步 2 | 原生 `5P+3D` + `rust_stock` | 74.74 (B) | 70.0 | 79.4 | 86.0 | 2.58 QPS (22.3%) | 16.50 QPS | 1 |
| 步 3 | 算子+框架优化 + `rust_stock` | 76.32 (B) | 69.0 | 82.6 | 95.4 | 4.32 QPS (30.6%) | 18.93 QPS | 0 |
| 步 4 | 全栈纯 Rust `SR-BRing`（静态 `5P+3D`） | 77.12 (B) | 69.5 | 84.9 | 94.9 | 4.07 QPS (29.4%) | 14.96 QPS | 0 |
| 步 5 | 纯 Rust `SR-BRing` + TPOT 门控自动潮汐 | **82.09 (A)** | **75.1** | **91.7** | 94.0 | **8.64 QPS (48.8%)** | **23.96 QPS** | **0** |

## 自动潮汐状态机与防抖契约
- **安全边界**：仅显式登记在 `--auto-rebind-swing-endpoints` 的 `kv_both` 实例允许参与 `P↔D` 转岗；纯 `kv_producer` / `kv_consumer` 永不被误切。
- **防抖与防抢卡**：连续 `sustain_ticks` 满足「目标池过载 + 供血池轻载（`<= idle_ratio`）+ 供血池活卡大于 `min_p/min_d`」才对最轻 swing 卡执行 `drain_backend`；待 `active_reqs == 0` 后执行 epoch 安全 `rebind_backend_role` 并进入冷却窗；若排空超时则自动 `AbortDrain` 恢复槽位，保证零丢包且永不卡死容量。
- **可移植性**：`containerd` 裸机环境下可用静态 `nerdctl` + 动态 `[ -e "$dev" ]` 设备检测替代硬编码 `/dev/devmm_svm`（部分新 HCE3 950DT 节点无该设备节点）。

## `containerd` / 静态 `nerdctl` 拉取社区镜像与 `nightly` 适配边界
- **无 `docker` / 无 CNI 插件裸机**：共享存储放置静态 ARM64 `nerdctl` 即可直连本机 `containerd`（零改造宿主）；容器启动必须显式传 `--net=host`（否则缺 `/opt/cni/bin/bridge` 报错），挂载 NPU 设备需动态检测 `[ -e "$dev" ]`（部分新 HCE 950DT 节点无 `/dev/devmm_svm`）并确保 `--privileged` 与 `/dev/ub*` 完整透传（否则 `torch_npu SetDevice` 报 `507033`）。
- **大镜像 SNAT 断点续拉 + 单机转推内网镜像仓**：拉取 `12 GiB+` 社区镜像（如 `quay.io/ascend/vllm-ascend:nightly-main-a5`）偶发中途 `connection reset by peer` 时，直接利用 `containerd` content store 的层缓存套 3 次重试循环即可断点续传；仅由 **1 台节点**从公网拉完并 `tag + push` 到内网镜像仓（实测推速 `~110 MiB/s`），其余节点内网秒拉，避免多机并发挤爆共享 NAT 出口。
- **`2026-12-25` 社区 `nightly-main-a5` 实机边界**：上游主线已将 `VLLM_KV_CACHE_LAYOUT` 切换为 `LBNHC`/`LBHNC`（旧 `BLHNC` 启动直接 `ValueError`），启动脚本应支持 `auto`/可配布局；实测 `CANN 9.3.0.P036` + 12-24 `ops-transformer` 下 eager Prefill 全部 `200 OK`，但 Qwen4 Decode ACLGraph 捕获 `aclnnGenericBlockSparseAttention` 时在 `LBNHC` 与 `LBHNC` 双布局均触发 `EZ1009`（OpDef 不匹配），当前生产稳态仍应锁定 `CANN 9.3.0.P253` 基座镜像。
