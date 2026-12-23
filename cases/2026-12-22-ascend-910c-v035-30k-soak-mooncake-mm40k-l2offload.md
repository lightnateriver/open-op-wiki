---
title: "Ascend 910C 35B-A3B v0.35.0：30,000 请求零错长稳金印、多图 URL 路由与 38.3K 三臂、Mooncake 多轮省电 955W、4 阶段潮汐闭环及 64GB L2 DRAM KV 池 60/60 无损回载根治"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [memory-cap, memory-bw, comm, launch-bound]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 64 GiB/die, 8-Die 4P+4D & 16-Die 8P+8D; 320-vCPU ARM64 host, 2 TiB Host DRAM)"
stack: "vLLM 0.35.0 + vLLM-Ascend (native ACLGraph enable_npugraph_ex=False) + CANN 9.3.0.P253 + MooncakeConnectorV2 + OffloadingConnector + Rust PD Router V2.13"
os_env: "Linux ARM64 container (W4A8 35B-A3B Hybrid GDN/QSA MoE VLM, MTP=1/2)"
workload: "30K 16-Die soak, 16-Die shared media-URL routing, 8-Die 38.3K 6-image visual agent 3-arm (O31-V2), 8-Die FAST'25 Mooncake 32/64-user multi-turn A/B, 8-Die 4-phase live tidal elasticity, 1-Die 60x24.6K L2 Host DRAM KV offload A/B"
outcome: success
status: verified
updated: 2026-12-22
tags: [ascend-910c, soak-test, multimodal-routing, mooncake-trace, tidal-elasticity, kv-offload, host-dram, hybrid-gdn, lossless, power-efficiency]
---

# Ascend 910C 35B-A3B `v0.35.0`：30,000 请求零错长稳、多图 URL 路由、Mooncake 多轮、4 阶段潮汐与 L2 DRAM KV 池实证

> **同机口径与开源归属**：各项 A/B 严格锁定同机、同驱动并在 Arm 间执行 `/reset_prefix_cache` + 独立盐值防串扰。媒体 URL 前缀加权参考 `vllm-project/aibrix#3914`（Apache-2.0）；多轮轨迹适配参考 `kvcache-ai/Mooncake` FAST'25（Apache-2.0）；L2 选择性准入与共享池参考 `vllm-project/vllm#76227` / `#75778`；Qwen4 QSA 单张量 compressed-key 步长与交错 K/V 原生卸载上游先行 PR 见 `vllm-project/vllm-ascend#24611` 与 `#24366`（Apache-2.0）。

## 1. 核心实机战果汇总（全项 `0` 错 · 显式分母）

| 实测场景 | 拓扑与同机口径 | 对比基线 vs 优化实测 | 物理机理与商业价值 |
| :--- | :--- | :--- | :--- |
| **Wave 2C · 新一代纯原生栈 `30,000` 请求长稳金印** | 16 卡 `8P+8D`（`enable_npugraph_ex=False` + `proxy_rs V2.13` AIMD 双账本） | **`30,000 / 30,000`（`100.00%` 零错，`1,020.1 s`）**；`TTFT P50/P95 509/759 ms`，`TPOT P50/P95 28.46/32.38 ms`；AIMD `phantom_hit_corrections=0`；34 周期 `libdcmi.so` 16 Die HBM 严格平直零泄漏，RSS 收敛（`+2000→+48 kB/30s`） | 新一代纯原生云栈（摆脱退场的 `npugraph_ex` 与 FIA）在吞吐、抓图、弹性与 7×24 长稳全维度超越旧代基座 |
| **16 卡多图 URL 前缀加权路由修复（Rust 双 Bug 根治）** | 16 卡 `8P+8D`（`w3-http-url`，`c=16`，96 reqs，零 worker 重启同场 A/B） | 根治 `extract_prefix_hash` 绕过媒体权重与大 base64 双次全扫描后，由负转正：**`TTFT P50 -28.0%`（`673.6→484.9 ms`）**、**`TTFT P95 -41.2%`（`4,507.7→2,652.6 ms`，`1.70×`）**、**`QPS +32.3%`（`5.17→6.84`）**、`TPOT P50 10.64 ms`（`94 tok/s/user`）、`0` 错 | 共享短 `http://` 媒体 URL 搭配变化文本提问时，单次加权哈希 + `>8KB` data-URI `O(1)` 首尾采样彻底锁死视觉前缀亲和 |
| **8 卡 `38.3K` 6 共享高清图视觉 Agent + `O31-V2` 三臂** | 8 卡 `4P+4D`（`38,270` tok · 6 张 768×768 PNG · 16 并发 × 4 轮 = 64 reqs，严格 6 图 ViT 全热身） | • **Arm 0（前缀盲路由）**：`QPS 1.86`、`TTFT P50/P95 6,447/12,154 ms`、Turn-2..4 `P50 5,046 ms`、`P 命中 40.14%`、`2,928 W`<br>• **Arm 1（媒体 URL 双账本）**：**`QPS 3.68 (+97.8%)`**、Turn-2..4 **`P50 538.5 ms (-89.3%, 9.37×)`**、`P 命中 75.57%`（100% 吃满 4 轮上限）、省电 **`-310 W`**<br>• **Arm 2（叠加 `O31-V2` 纯 P 剪枝，全热身）**：单 P 释放 `1,634.7 MB` 权重转化 **`+1.53 GiB (+6.07%)` KV**（`24.93→26.46 GiB`），全量 **`TTFT P50/P95 1,475/9,630 ms`（`-77.1%/-20.8%`）**、Turn-1 冷 `7,184 ms`、Turn-2..4 `P95 6,541 ms`（较 Arm 1 再降 `-12.8%`）全项最优 | 多图视觉 Agent 中路由命中决定量级跃升（`9.37×`），而 `O31-V2` 剪除纯 Prefill 死算子（MTP 256-expert MLP + QSA `o_proj`）在充分预热后兼得 `+6%` KV 容量与全分位延迟收敛 |
| **8 卡 FAST'25 Mooncake 多轮 Agent A/B（`c=32` & `c=64`）** | 8 卡 `4P+4D`（`~7.6K` 递增长窗 × 5 轮 + Think Time，`c=32` 160 reqs / `c=64` 320 reqs，`0` 错） | • **`c=32`**：Turn-2..5 TTFT P95 **`-57.1%`（`2,202→945 ms`）**、吞吐 **`+29.2%`**、P 命中 `40.27%→75.58%`（达 80% 上限的 `94.5%`）、能效 **`+56.8%`（`0.37→0.58 M tok/MW`）**<br>• **`c=64`**：Turn-2..5 TTFT P95 **`-55.6%`（`2,311→1,025 ms`）**、P 命中 **`+40.4 pp`（`35.22%→75.62%`）**、并发 **`64 users × 61.5 tok/s/user`**（`TPOT P95 16.26 ms`）、实测功耗直降 **`-955.3 W (-29.6%, 3,231→2,276 W)`**、能效 **`+65.7% M tok/MW`** | 消除多轮 Agent 冗余冷 Prefill 不仅令首字尾延腰斩，还直接砍掉近 1 kW 实机功耗，把每兆瓦产出拉升三分之二 |
| **8 卡完整 4 阶段实流潮汐弹性闭环** | 8 卡 `4P+4D`（`P3 kv_both` + `D2/D3` GLC Level-1 Sleep，持续并发实流） | • **Phase 2（波谷休眠 `D2/D3` → `4P+2D`）**：实测释放 **`111.76 GiB` 干净 HBM**（`61.9/61.6→4.7/4.4 GiB`），降功耗 `-297 W (-18.6%)`<br>• **Phase 3（波峰唤醒 + 热切 `3P+5D`）**：双卡并行唤醒 **`8.20 s`** + `P3` P→D **`0.316 ms`**（切后实测承接 Decode）<br>• **Phase 4（复位 `4P+4D`）**：`P3` D→P **`0.285 ms`**；全周期 **`557 / 557`（`100%` 零错）** + 复位后 `5/5` 确定性 | 完整端到端闭环证实波谷百 GiB 显存释放、秒级暖唤醒与亚毫秒 P↔D 角色切换在持续线上流量下零断流 |
| **Wave 4B · 单卡 `64 GiB` Host DRAM L2 KV 池（60×24.6K 三合一根治 + 60/60 逐字无损金印）** | 单卡 `TP=1`（HBM KV `1,124,559` tok vs 60×24.6K = `1,474,740` tok，超出 HBM 31%，R1→R2 FIFO） | • **24K 精准捞针无损金印**：R1 冷算 **`60/60`**、R2 L2 回载 **`60/60`**、**`R1 == R2` 逐字 bit-exact `60/60`（`0` 差异、`0` 错）**<br>• **端到端性能 A/B**：R2 TTFT P50 **`8,162→1,080 ms (-86.8%)`**、P95 **`9,863→1,287 ms (-87.0%)`**、总耗时 **`122.9→15.84 s (7.76×)`**<br>• **CPU 内存压缩**：修复 `QSA_COMPRESSED` `page_size_padded (1,310,720 B) → unpadded (40,960 B)` 使 11 层稀疏索引器 Host DRAM 占用直降 **`32×`** | 根治混合架构 QSA 单张量 `factor=5` 步长漏乘（80% 块重叠踩踏）与 `MambaSpec` `list` 校验后，64 GiB Host DRAM L2 池成为突破单卡 HBM 容量墙的零损 7.76× 加速器 |

## 2. 关键排雷与不可复犯根因（Boundary & Pitfalls）

1. **Hybrid GDN+QSA 原生 `OffloadingConnector` 三处根因缺陷与 60/60 无损修法**（关联上游先行 PR `vllm-project/vllm-ascend#24611` 与 `#24366`）：
   - **真正精度杀手（缺陷 1 · 单张量 `QSA_COMPRESSED` `factor=5` 步长漏乘 + 32× 内存膨胀）**：Qwen4 的 11 层 `QSA_COMPRESSED`（`MLAAttentionSpec` `.indexer.compressed_key_cache`）在 `cache_config.py` 中将每个 manager block（`block_size=640`）拆为 `factor = 640 // 128 = 5` 个物理核块（`shape[0] = 5 * num_blocks`，单核块 `stride(0)*elem = 8,192 B`），且 `page_size_padded` 被对齐至 Mamba 页宽 `1,310,720 B`（有效载荷仅 `unpadded = 40,960 B`）。`native/offloading_connector.py` 单张量 `AttentionSpec` 分支漏乘 `* factor`（步长写成 `8,192 B` 而非 `40,960 B`），却按 `40,960 B` 执行 H2D/D2H 拷贝，导致相邻逻辑块 **80% 存储重叠**，在回载时原地踩踏邻近租户的 QSA 稀疏注意力索引器（导致 24K 捞针 R2 仅 `3/60`），同时因视图宽度用 `page_size_padded` 造成 **32× Host DRAM 浪费**。修复步长为 `stride(0) * elem * factor`（对非连续核块 fail-closed）并将视图页宽收紧至 `unpadded_page_size_bytes`（同时在 `requires_layout_adaptation` 覆盖 `layer_cache.shape[0] > num_blocks`）后，两台 Atlas A3 独立实测 24K 捞针立即恢复 **`60/60` 且 `R1 == R2` 逐字 bit-exact**（该根因与上游 `vllm-ascend#24611` 一致，我方已补充 Atlas A3 60/60 实机复核与边界加固意见）。
   - **缺陷 2（QSA 交错 K/V `factor=5`）**：QSA `part1/part2` 同 storage 交错存储（`stride_bytes=262,144 != part_bytes=131,072` 且 `factor=5`）在 `_make_int8_block_view` 直接抛 `ValueError`；**关键避坑**：绝不可沿用按非交错 K/V 计算偏移的 `mappings.get(layer_name)`，应按上游 `vllm-ascend#24366` 方案将等长相邻 K/V 对合并为单次连续 manager-block 视图（单层 DMA 视图从 10 个降至 1 个），或拆分为 `factor` 个精准子块视图（`len>1 -> mapping=None`），避免跨缝拷贝。
   - **缺陷 3（`MambaSpec` `list` 校验）**：原代码对 `MambaSpec` 写死 `isinstance(layer_cache, tuple)`，而 Qwen4 GDN 传入 `list`（`[conv_state, ssm_state]`），在 `requires_layout_adaptation` 与 `register_kv_caches` 两处均需放宽为 `(tuple, list)`（截至 2026-12-22 尚未被 `#24366` 覆盖，已在上游评论中反馈）。
2. **多模态 A/B 必须按目标图数完成 ViT 形状热身**：仅用单图热身不足以覆盖 6 图并发 ViT shape，重启 P 节点后首跑会混入一次 ViT JIT 毛刺；全图数预热后 `O31-V2` 稳定兑现全分位加速。
3. **Qwen4 流式 Function Calling 必须双侧对称配 `qwen3_coder`**：`Qwen4-35B-A3B` 实际按 `<tool_call><function=...><parameter=...>` XML 格式输出工具调用；配 `hermes` 解析器会导致 `tool_calls` 为空，双侧（P 与 D）对称启用 `--enable-auto-tool-choice --tool-call-parser qwen3_coder` 经 `proxy_rs V2.13` 实测 **`5/5` 合法流式 JSON `tool_calls`**。
4. **主机内存卸载与系统盘解耦**：GLC Level-1 休眠（~22 GiB 权重/卡）与 L2 KV 卸载（64 GiB/卡）均走 `2 TiB` Host DRAM（实测 D2H `38–40 GB/s` / H2D `46–56 GB/s`），完全不消耗系统盘；仅 L3 SSD 落盘与镜像/日志依赖系统盘。
