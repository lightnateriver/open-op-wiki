---
title: "Ascend 910C 35B-A3B v0.35.0：30,000 请求零错长稳金印、多图 URL 路由与 38.3K 三臂、Mooncake 多轮省电 955W、4 阶段潮汐闭环及 64GB L2 DRAM KV 池回载精度边界复盘"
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

> **同机口径与开源归属**：各项 A/B 严格锁定同机、同驱动并在 Arm 间执行 `/reset_prefix_cache` + 独立盐值防串扰。媒体 URL 前缀加权参考 `vllm-project/aibrix#3914`（Apache-2.0）；多轮轨迹适配参考 `kvcache-ai/Mooncake` FAST'25（Apache-2.0）；L2 选择性准入与共享池参考 `vllm-project/vllm#76227` / `#75778`。

## 1. 核心实机战果汇总（全项 `0` 错 · 显式分母）

| 实测场景 | 拓扑与同机口径 | 对比基线 vs 优化实测 | 物理机理与商业价值 |
| :--- | :--- | :--- | :--- |
| **Wave 2C · 新一代纯原生栈 `30,000` 请求长稳金印** | 16 卡 `8P+8D`（`enable_npugraph_ex=False` + `proxy_rs V2.13` AIMD 双账本） | **`30,000 / 30,000`（`100.00%` 零错，`1,020.1 s`）**；`TTFT P50/P95 509/759 ms`，`TPOT P50/P95 28.46/32.38 ms`；AIMD `phantom_hit_corrections=0`；34 周期 `libdcmi.so` 16 Die HBM 严格平直零泄漏，RSS 收敛（`+2000→+48 kB/30s`） | 新一代纯原生云栈（摆脱退场的 `npugraph_ex` 与 FIA）在吞吐、抓图、弹性与 7×24 长稳全维度超越旧代基座 |
| **16 卡多图 URL 前缀加权路由修复（Rust 双 Bug 根治）** | 16 卡 `8P+8D`（`w3-http-url`，`c=16`，96 reqs，零 worker 重启同场 A/B） | 根治 `extract_prefix_hash` 绕过媒体权重与大 base64 双次全扫描后，由负转正：**`TTFT P50 -28.0%`（`673.6→484.9 ms`）**、**`TTFT P95 -41.2%`（`4,507.7→2,652.6 ms`，`1.70×`）**、**`QPS +32.3%`（`5.17→6.84`）**、`TPOT P50 10.64 ms`（`94 tok/s/user`）、`0` 错 | 共享短 `http://` 媒体 URL 搭配变化文本提问时，单次加权哈希 + `>8KB` data-URI `O(1)` 首尾采样彻底锁死视觉前缀亲和 |
| **8 卡 `38.3K` 6 共享高清图视觉 Agent + `O31-V2` 三臂** | 8 卡 `4P+4D`（`38,270` tok · 6 张 768×768 PNG · 16 并发 × 4 轮 = 64 reqs，严格 6 图 ViT 全热身） | • **Arm 0（前缀盲路由）**：`QPS 1.86`、`TTFT P50/P95 6,447/12,154 ms`、Turn-2..4 `P50 5,046 ms`、`P 命中 40.14%`、`2,928 W`<br>• **Arm 1（媒体 URL 双账本）**：**`QPS 3.68 (+97.8%)`**、Turn-2..4 **`P50 538.5 ms (-89.3%, 9.37×)`**、`P 命中 75.57%`（100% 吃满 4 轮上限）、省电 **`-310 W`**<br>• **Arm 2（叠加 `O31-V2` 纯 P 剪枝，全热身）**：单 P 释放 `1,634.7 MB` 权重转化 **`+1.53 GiB (+6.07%)` KV**（`24.93→26.46 GiB`），全量 **`TTFT P50/P95 1,475/9,630 ms`（`-77.1%/-20.8%`）**、Turn-1 冷 `7,184 ms`、Turn-2..4 `P95 6,541 ms`（较 Arm 1 再降 `-12.8%`）全项最优 | 多图视觉 Agent 中路由命中决定量级跃升（`9.37×`），而 `O31-V2` 剪除纯 Prefill 死算子（MTP 256-expert MLP + QSA `o_proj`）在充分预热后兼得 `+6%` KV 容量与全分位延迟收敛 |
| **8 卡 FAST'25 Mooncake 多轮 Agent A/B（`c=32` & `c=64`）** | 8 卡 `4P+4D`（`~7.6K` 递增长窗 × 5 轮 + Think Time，`c=32` 160 reqs / `c=64` 320 reqs，`0` 错） | • **`c=32`**：Turn-2..5 TTFT P95 **`-57.1%`（`2,202→945 ms`）**、吞吐 **`+29.2%`**、P 命中 `40.27%→75.58%`（达 80% 上限的 `94.5%`）、能效 **`+56.8%`（`0.37→0.58 M tok/MW`）**<br>• **`c=64`**：Turn-2..5 TTFT P95 **`-55.6%`（`2,311→1,025 ms`）**、P 命中 **`+40.4 pp`（`35.22%→75.62%`）**、并发 **`64 users × 61.5 tok/s/user`**（`TPOT P95 16.26 ms`）、实测功耗直降 **`-955.3 W (-29.6%, 3,231→2,276 W)`**、能效 **`+65.7% M tok/MW`** | 消除多轮 Agent 冗余冷 Prefill 不仅令首字尾延腰斩，还直接砍掉近 1 kW 实机功耗，把每兆瓦产出拉升三分之二 |
| **8 卡完整 4 阶段实流潮汐弹性闭环** | 8 卡 `4P+4D`（`P3 kv_both` + `D2/D3` GLC Level-1 Sleep，持续并发实流） | • **Phase 2（波谷休眠 `D2/D3` → `4P+2D`）**：实测释放 **`111.76 GiB` 干净 HBM**（`61.9/61.6→4.7/4.4 GiB`），降功耗 `-297 W (-18.6%)`<br>• **Phase 3（波峰唤醒 + 热切 `3P+5D`）**：双卡并行唤醒 **`8.20 s`** + `P3` P→D **`0.316 ms`**（切后实测承接 Decode）<br>• **Phase 4（复位 `4P+4D`）**：`P3` D→P **`0.285 ms`**；全周期 **`557 / 557`（`100%` 零错）** + 复位后 `5/5` 确定性 | 完整端到端闭环证实波谷百 GiB 显存释放、秒级暖唤醒与亚毫秒 P↔D 角色切换在持续线上流量下零断流 |
| **Wave 4B · 单卡 `64 GiB` Host DRAM L2 KV 池（60×24.6K 性能验证 + 精度门禁拦截）** | 单卡 `TP=1`（HBM KV `1,124,559` tok vs 60×24.6K = `1,474,740` tok，R1→R2 FIFO） | • **速度潜力实锤**：回载 TTFT P50 **`8,162→1,060 ms (-87.0%)`**、P95 **`9,863→1,264 ms (-87.2%)`**、耗时 **`122.9→15.8 s (7.78×)`**（H2D `14–46 GB/s`）<br>• **⚠️ 精度门禁拦截（暂不进生产）**：24K 精准捞针（50% 位置埋 access code + serial）R1 冷算 **`60/60`**，但 R2 L2 回载掉至 **`3/60`**（单卡 Case-2 与 2 卡 MultiConnector Case-1 同源复现，同 prompt HBM 命中 `3/3` 无损） | 证实 Host DRAM 回载带宽与延迟潜力巨大，但混合架构（QSA Indexer / Mamba 状态回载块映射）存在长文精确回忆损毁，**必须以 24K 捞针作为硬门禁，未根治前严禁生产开启** |

## 2. 关键排雷与不可复犯根因（Boundary & Pitfalls）

1. **Hybrid GDN+QSA 原生 `OffloadingConnector` 两处上游缺陷与安全修法**：
   - **缺陷 1（QSA 交错 K/V `factor=5`）**：`vllm-ascend` `native/offloading_connector.py` 此前仅测过纯 Attention（`is_hybrid=False`），QSA `part1/part2` 同 storage 交错存储（`stride_bytes=262,144 != part_bytes=131,072` 且 `factor=5`）在 `_make_int8_block_view` 直接抛 `ValueError`；**关键避坑**：合并成 `len==1` 单视图并沿用 `mappings.get(layer_name)` 会因 `canonical_mapping` 按非交错 K/V 计算偏移而导致 L2 回载 **16K 大海捞针 `0/5` 偏航**！必须采用 **Case-2 精准子块拆分**（按 `sub in range(factor)` 拆出 `factor` 个 `as_strided` 视图，`len>1 -> mapping=None`），虽能起服并兑现 `-87%` TTFT，但在 24K 精准捞针实测中 R2 仅 `3/60`（R1 冷算 `60/60`），表明 Hybrid 混合架构下仍有 QSA Indexer 组遗漏或 Mamba/回载块表映射缺陷，**严禁在未通过 24K 捞针 100% 门禁前投入生产**。
   - **缺陷 2（`MambaSpec` `list` 校验）**：原代码对 `MambaSpec` 写死 `isinstance(layer_cache, tuple)`，而 Qwen4 传入 `type=list`（`[conv_state, ssm_state]`，含 `15.94%` page pad），改为接受 `(tuple, list)` 及单 `Tensor` 后一次性通过。
2. **多模态 A/B 必须按目标图数完成 ViT 形状热身**：仅用单图热身不足以覆盖 6 图并发 ViT shape，重启 P 节点后首跑会混入一次 ViT JIT 毛刺；全图数预热后 `O31-V2` 稳定兑现全分位加速。
3. **Qwen4 流式 Function Calling 必须双侧对称配 `qwen3_coder`**：`Qwen4-35B-A3B` 实际按 `<tool_call><function=...><parameter=...>` XML 格式输出工具调用；配 `hermes` 解析器会导致 `tool_calls` 为空，双侧（P 与 D）对称启用 `--enable-auto-tool-choice --tool-call-parser qwen3_coder` 经 `proxy_rs V2.13` 实测 **`5/5` 合法流式 JSON `tool_calls`**。
4. **主机内存卸载与系统盘解耦**：GLC Level-1 休眠（~22 GiB 权重/卡）与 L2 KV 卸载（64 GiB/卡）均走 `2 TiB` Host DRAM（实测 D2H `38–40 GB/s` / H2D `46–56 GB/s`），完全不消耗系统盘；仅 L3 SSD 落盘与镜像/日志依赖系统盘。
