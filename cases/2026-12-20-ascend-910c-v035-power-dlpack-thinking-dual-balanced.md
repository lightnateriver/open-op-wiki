---
title: "Ascend 910C 35B-A3B：vLLM 0.35.0 分池功耗定律、DLPack 零偏移缓存（#27261）、开启思考 MME 2556 与 120 租户零偏斜双池协同路由（#27287）"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce]
bottleneck: [comm, launch-bound, memory-cap, compute, memory-bw]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 8-Die 64 GiB/die; 320-vCPU ARM64 host, Driver 25.5.1)"
stack: "vLLM 0.35.0 + vLLM-Ascend (digest-pinned sha256:e0f47537) + CANN 9.3.0.P253 + torch_npu 2.10 + MooncakeConnectorV2"
os_env: "Linux ARM64 single-container 8-Die PD (W4A8 Hybrid GDN/Attention MoE VLM, BF16 SSM, MTP=2)"
workload: "8-Die 6P+2D / 5P+3D / 4P+4D real OSS Agent Harness 3x4 phase matrix & 2D left-shift, static-kernel restart cache A/B, Full 2,374-Q MME enable_thinking=true, 120-tenant 1.84M multi-tenant PD routing ablation"
outcome: success
status: verified
updated: 2026-12-20
tags: [ascend-910c, vllm-0.35, state-asymmetric, power-asymmetry, dlpack, static-kernel-cache, reasoning-parser, thinking-mme, prefix-affinity, dual-balanced, pd-disaggregation]
---

# Ascend 910C 35B-A3B：vLLM 0.35.0 分池功耗定律、DLPack 零偏移缓存（#27261）、开启思考 MME 2556 与 120 租户零偏斜双池协同路由（#27287）

> **可复现与归属声明**：全部 8-Die 实测严格锁定同一 `320-vCPU` Atlas A3 节点与不可变摘要镜像 `quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af919212ee3f9deb548bbbbde9e5a25b4f0`，所有吞吐按 P+D 总 Die 数归一化（`tok/s/die`），功耗经单容器 4 双 Die 整卡 `npu-smi` 2s 连续实测（空载复现性 `664.4–668.1 W`，偏差 `<0.3%`）。真实多轮前缀语料逐字采自 5 个 Apache-2.0/MIT 开源 Agent Harness 仓（Codex CLI / Gemini CLI / Cline / Aider / SWE-agent）。

## 1. 正向突破与核心定案（Gain：单变量消融与 8-Die 端到端实证）

| 实验项 | 归因级别 | 拓扑与配置 | 对比基线与实测结果（显式分母） | 物理机理与上游产出 |
| :--- | :--- | :--- | :--- | :--- |
| **8-Die 实时分池功耗不对称与空转 Prefill 税定律** | 同机 8 卡控制对照（`6P+2D` vs `4P+4D`，空载 `664.9/667.1 W`） | `6P+2D` vs `4P+4D`（单容器全 4 卡 2s 采样） | 纯冷 `0%` 16K 下 `6P+2D` 达 `1,750.5 W`（**Prefill `239.9 W/die` vs Decode `155.5 W/die` = `1.54×` 功耗不对称**）；在 `98%` APC (`c=128`) 下 `6P+2D` 消耗 `933.0 W` 中 **`65.2%`（`608.2 W`）白白空转在 6 张 Prefill 卡上**（`391.35/die`, `40.88ms` SLA FAIL, `3.355M tok/MW`）；重配至 `4P+4D` 实现 **吞吐 `+28.1%`（`501.18/die`）× 能效 `+12.8%`（`3.785M tok/MW`）× SLA 翻转达标（`31.92ms`）三赢**；短文 `c=256` 达 **`900.64 tok/s/die @ 6.883M tok/MW`（`0.145 J/tok`）** | 高前缀复用下 Prefill 计算趋零，但每张空载 910C Die 仍消耗 `~101 W` 静态功耗；拓扑不匹配不仅受限于 Decode 瓶颈，还同时支付巨额空转电力税 |
| **零拷贝 DLPack 根治 PD 静态核重启缓存 `0%→100%` 命中** | 单变量代码修复（`vllm_ascend/worker/v2/attn_utils.py`）+ 8 卡实证 | `1-Die` 重启对照 + `4P+4D / 5P+3D / 6P+2D` 共享缓存目录 | 修复前跨重启 `convStates.offset` 随机漂移（`434,176 → 606,208`）导致 `33/33`（`0%`）静态核缓存 miss、重启耗时 **`1,708 s`** 且每次新增 `+33` 份重复编译产物；以 `torch.from_dlpack(aligned)` 零拷贝将 2 MiB 对齐切片 `storage_offset` 归零并裁剪 `storage.nbytes()==numel` 后（`same_ptr=True`，无额外 HBM 占用），重启缓存命中率 **`0% → 100%`（`34/34`）**，启动时间 **`1,708 s → 474 s`（`-72.2%`, `3.60×` 提速）**；8 卡 4 Decode 共享缓存实测 **`compile_starts=[0,0,0,0]`（`136/136` 命中，`470.6–475.6 s` 全栈就绪）** | `_align_memory(raw, 2MiB)[:numel]` 返回带随机页偏移的视图，泄漏进所有 `CausalConv1d`/`RecurrentGatedDeltaRule` 视图并破坏 `npugraph_ex` `get_op_hash()` SHA256；已提交上游 PR **`vllm-ascend#27261`**（3 项单测 + CI 全绿） |
| **真实开源 Agent Harness 3×4 三态相变矩阵与二维左移定律** | 同 8 卡三拓扑 × 4 复用档（`0/3,072` 错）+ 二维左移（`0/1,024` 错） | `6P+2D` / `5P+3D` / `4P+4D`（精确 `15.8K–16.0K` 原生分词） | **三拓扑在各自物理区段严格同步成为吞吐与 `tok/MW` 双料冠军**：① `0%` 纯冷 (`c=64`)：**`6P+2D` 胜**（`139.81/die`, TTFT `7.67s`, `0.672M/MW`；较 `4P+4D` 吞吐 `+37.9%` / TTFT `-46.9%` / 能效 `+30.0%`）；② `80.1%` 稳态 (`c=128`)：**`5P+3D` 全指标胜**（`394.17/die`, TTFT `2.49s` [`-33.9%` vs `4P+4D`], `2.319M/MW`）；③ `97.1%` 高复用 (`c=128` SLA)：**`4P+4D` 碾压**（Codex CLI **`591.25/die · 27.06ms · 4.296M/MW`** [`+38.2%` vs `6P+2D` FAIL]；Multi-5 `c=192` 首破 **`5.025M tok/MW` [`0.199 J/tok`, `673.51/die`]**）；④ 二维左移：`L_out 256→1024` 使 `0%` 冷启动即由 `4P+4D` 翻转胜出（`228.22` vs `222.55/die`），`FIM (3.77K/192, 68%)` 与 `Thinking (2048 out)` 下 `4P+4D` 分别领先 `+16.7%` 与 `+28.5%` | 遵循平衡律 $D/P \propto L_{\text{out}} / [L_{\text{in}}(1-r)]$；且真实开源 Agent 语料因处于原生 `MTP=2` 训练分布内，反超合成前缀 `+5.8%–+18.0%` 吞吐与 `+6.6%–+16.5%` 能效 |
| **开启思考全量 2,374 题 MME 实测 `2555.97 / 2800`（`+369.75` 分）** | 同机 `4P+4D` 全量 2,374 题（`--reasoning-parser qwen3`, `c=64`, `max_tokens=8192`） | `4P+4D`（`0` 错、`0` unparsed、`0` 截断） | 全量仅耗时 **`202.69 s`（`3 分 23 秒`）**，总分 **`2555.97 / 2800`**（较冻结 `G0` 关思考 3 连测均值 `2186.23 ± 11.85` 暴涨 **`+369.75` / `+16.91%`**）：Perception `1529.56 → 1789.54 (+259.98)`，**Cognition `656.67 → 766.43 / 800 (+109.76, 95.8%!)`**，`numerical_calculation` 与 `color` 双获 `200.0/200.0` 满分；逐题翻盘 `W→R 330` vs `R→W 78`（净 `+252`）；总输出 `523,475` tokens（`94.7%` reasoning，中位 `142`、P95 `694`、最大 `2,245`），8 卡功耗 `1,185.2 W`（`P 544.2W < D 640.9W`），全量仅耗 **`66.73 Wh`（`0.028 Wh/题`）** | 模型展现自适应思考算力分配（简单感知 `69–83` tok 中位 vs 复杂视觉知识/代码推理 `205–246` tok 中位），且开启思考后 Decode 功耗反超 Prefill，适配 `4P+4D` |
| **120 租户 Agent Cloud 零偏斜双池协同路由（`dual_balanced`）** | 同 8 卡互斥加盐四策略消融（`120 × 15,360 = 1.84M` 工作集 = `1.87×` 单卡 `988K` HBM，`0/2,880` 错） | `4P+4D`（`least_tokens` vs `p_affinity` vs `dual_affinity` vs `dual_balanced`） | ① 基线前缀盲 `least_tokens` (`c=96`) 触发双池 LRU 抖动：`P-APC 34.0% / D-APC 36.9%`、`159.03/die`、TTFT P95 **`22.42 s`**、`1,642.2 W`、`0.775M tok/MW`；② 仅 P 无状态哈希 `p_affinity`：`P-APC 98.4%` 但 `D-APC 33.6%–34.0%`（66% RDMA Miss），且哈希偏斜 `[66,99,102,93]` 致冷预热 `55.3s`（P95 `36.5s`）；③ 无状态双池 `dual_affinity`：`D-APC 96.3%` 但桶偏斜 `[94,74,96,96]` 限 `c=128` 于 `442.82/die`；④ **有界 4K-entry LRU 零偏斜双池表 `dual_balanced`** 实现精确 **`[90,90,90,90]` 双池零偏斜**（`360/360` 命中、`0` 溢出）、**`P-APC 98.37% / D-APC 98.36%`（削减 `40.2×` / `-97.5%` Decode RDMA）**：`c=96` 全面胜出 **`430.18/die`（`2.71×` stock, `+4.9%` vs `p_affinity`, TTFT P95 `1,047 ms` `-95.3%`）**；`c=128` 达 **`514.10/die`（`3.23×` stock, `+16.1%` vs `dual_affinity`, `4.035M tok/MW` = `5.21×` stock!）** 且冷预热 P95 压半至 **`18.2 s`（`2.01×`）** | 仅靠无状态哈希会遭遇 $O(\sqrt{M/N})$ 球入桶偏斜；在跨 worker 共享调度器内维护每角色有界 LRU 驻留表（新前缀分配至最少键非 tainted 节点）同步消灭 LRU 抖动、Decode RDMA 风暴与冷热桶偏斜；已提交上游 PR **`vllm-ascend#27287`**（9/9 零卡单测全绿） |

## 2. 高危服务化暗坑与边界条件（Failed / Pitfalls）

| 故障 / 边界 | 判定 | 现象与复现条件 | 物理根因与硬防呆修复 |
| :--- | :--- | :--- | :--- |
| **混合思考模型未配 `--reasoning-parser` 导致 `</think>` 被静默删光、MME 失真暴跌 `-603` 分** | `failed`（已固化为 `MALLM-E013` / `RED-025`） | 在 `4P+4D` 跑全量 2,374 题 `enable_thinking=true` MME 时未传 `--reasoning-parser`：`266` 题 unparsed、Cognition 从 `766.43` 虚假坍塌至 **`242.14`**（总分 `1952.91`，`avg_reasoning_chars=0.0`），输出中思考链与最终答案无分隔符粘连（`...as requested.Yes`） | 该模型 `tokenizer_config.json` 将 `<think>`（`248068`）与 `</think>`（`248069`）标记为 **`special: true`**；未启用解析器时 vLLM OpenAI 接口默认 `skip_special_tokens=True` 直接剥离 `</think>`。部署思考模式必传 **`--reasoning-parser qwen3`**（`ParserEngine.adjust_request()` 自动置 `skip_special_tokens=False` 并拆入 `message.reasoning`）；同时客户端须兼容 vLLM `0.35+` 新字段 `message.reasoning` 与 `0.34` 的 `reasoning_content` |
| **无状态双池哈希在多租户 `M=120 / N=4` 下的桶偏斜导致 `-1.8% ~ -13.8%` 吞吐回吐** | `partial`（已由 `dual_balanced` 根治） | 在单机高速 HCCS + `BF16` SSM（`49 MB`）下，无状态 `dual_affinity` 虽将 `D-APC` 提至 `96.3%`，但因 `[94,74,96,96]` 桶偏斜在 `c=96/128` 吞吐低于 `p_affinity` | 替换无状态 `hash % N` 为每角色有界 LRU 驻留表（`dual_balanced`），将分片锁定精确 `[90,90,90,90]`，在 `c=96`（`+4.9%`）与 `c=128`（`514.10` vs `513.73/die`）双档全面反超并保留 `40.2×` RDMA 削减 |
| **C++ `std::vector::assign(n, vec[0])` 自引用 UB 在 `libc++` 上清空 host 字符串** | `failed`（已修复） | `vec.size()==1` 时调用 `vec.assign(4, vec[0])` 在 macOS `libc++` 上将 4 个 host 全置为 `""` | 先按值拷贝 `std::string h0 = vec[0]; vec.assign(n, h0);` |
| **动态 `--gpu-memory-utilization 0.90` 偶发 ±1 block 抖动导致静态核缓存二次 miss** | `verified`（运维边界） | 不同启动间可用显存微小波动可使 `num_blocks` 在 `1809`/`1810` 间切换，变更张量 shape 哈希 | 跨重启长期复用静态核缓存时，建议显式锁定 `--kv-cache-memory-bytes` 或保留两个常见 block 数的共享缓存 |
