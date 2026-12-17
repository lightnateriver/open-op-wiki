---
title: "8×Ascend 910B1 1P1D 分离解码基线多步消融复盘（全图捕获、MTP 档位与 HCCS 通信）"
domain: inference
granularity: L4
accelerator: npu
chip: [910b, arm64]
interconnect: [hccs, roce]
bottleneck: [launch-bound, comm, cpu-bound, memory-cap]
model_arch: [moe, dense]
hardware: "8× Ascend 910B1 (64 GiB, 节点内全互联 HCCS) + Kunpeng ARM64 Host（1P1D：4P+4D，TP4/EP）"
stack: "vLLM 0.34.0 / vLLM-Ascend 0.34.0rc1 / CANN 9.3.0 / torch_npu 2.10.0.post7 / MooncakeV2"
os_env: "Linux ARM64 容器"
workload: "35B-A3B 混合 GDN(30层)+稀疏Attention(10+1层) MoE（W4A8+BF16 KV，MTP3），16K–224K 输入，C1–C32，输出 48–2048，D 端 0% 前缀复用"
outcome: success
status: verified
updated: 2026-12-11
tags: [vllm-ascend, 910b1, pd-disaggregation, aclgraph, full-decode-only, mtp, hccs, apc, ablation]
sources:
  - wiki/hardware/ascend-910b.md
---

# 8×Ascend 910B1 1P1D 分离解码基线多步消融复盘（全图捕获、MTP 档位与 HCCS 通信）

## 背景与优化目标
- **部署形态**：单机 8× Ascend 910B1（64 GiB/卡，`npu-smi info -t topo` 确认为节点内 8 卡全互联 **HCCS**）+ Kunpeng ARM64 Host，拆分为 **1P1D（Prefill 4 卡 TP4/EP + Decode 4 卡 TP4/EP）**，P→D KV 传输走 MooncakeV2 RoCE；模型为 35B-A3B 级混合架构（30 层 GDN 线性注意力 + 10 层稀疏注意力 + 1 层 MTP 投机草稿层，W4A8 权重 + BF16 KV，开启 `num_speculative_tokens=3`）。
- **初始痛点（Baseline B0）**：满 HBM Decode 在默认 `PIECEWISE` 图模式且 `cudagraph_capture_sizes` 截断在 `32` 时，`16K` 单并发 TPOT 高达 `52.67 ms`，并发升至 `C16/C32` 暴涨至 `139.94 / 158.80 ms`，`176K×C30×1024` 吞吐仅 `100.7 tok/s`、最大 TTFT 达 `161.85 s`，远落后于同级别 NPU 解码预期（`~10–20 ms`）。
- **压测口径与公平约束**：C1 走 Proxy 端到端含真实 Prefill；高并发（C8–C32）先经 P 端（开 APC）完成预填充，再向 D 端并发发起独立解码（B1 起显式关闭 D 端 APC `--no-enable-prefix-caching`，且每请求携带唯一 `cache_salt`，长上下文实测 D 端 `peak_kv_perc = 95.6%–99.7%`，证实 0% D 端前缀复用）。`temperature=0`、`seed=1024`、`ignore_eos=True`。

## 瓶颈诊断证据
1. **MTP 放大有效批大小触发 Eager 悬崖**：开启 MTP3（每步 `1 target + 3 draft = 4 tokens/req`）后，`B > 8` 并发对应的单步有效 token 数为 `B × 4 > 32`，直接越过 `cudagraph_capture_sizes` 上限 `32` 跌回全 Eager，导致 `16K` TPOT 在 `C8 (58.82 ms) → C16 (139.94 ms)` 出现 **`2.38×`** 断崖式跳变。
2. **混合架构 `PIECEWISE` 碎片图导致严重 Launch-bound**：即使将 `cudagraph_capture_sizes` 扩至 `128`（B1），40 层混合 GDN/稀疏 Attention 在 `PIECEWISE` 下仍被切出 80+ 碎片子图，Host 下发空隙主导执行时间，`16K×C1/C16/C32` TPOT 仍高达 `58.88 / 59.04 / 105.50 ms`。
3. **节点内互联与 A2 加速开关错配**：`npu-smi info -t topo` 确认节点内 8 卡为全互联 HCCS，但原启动封装脚本强行导出 `HCCL_INTRA_ROCE_ENABLE=1` 压制机内 HCCS，且未启用 `HCCL_OP_EXPANSION_MODE=AIV`、`weight_nz_mode=2`、`multistream_engram_overlap` 与 `VLLM_USE_FASTOKENS=1`。
4. **D 端默认 APC 失真与冗余开销**：D 端无需复用跨请求前缀却默认开启 APC，在重复构造长前缀压测时可将 D 端 KV 占率虚压至 `~13%`，且引入额外前缀哈希调度成本。

## 分步消融与收益记录（`16K` 同口径逐层消融）

> 严格区分归因边界：`B1 → B2` 为纯**单变量**切换（仅改变图捕获模式 `PIECEWISE → FULL_DECODE_ONLY`）；`B2 → B3+` 为 5 项通信/布局/流水开关**联合改动**（未将纯 HCCL/HCCS 与 `weight_nz_mode=2`/Engram/FASTOKENS 单独拆测），所有百分比均显式标明对比分母。

| 步骤 | 优化项（粒度） | 归因类型 | 关键变更（脱敏参数） | `16K×C1×128` TPOT / 吞吐 | `16K×C16×256` TPOT / 吞吐 | `16K×C32×256` TPOT / 吞吐 | 副作用（显存/MTP 接受率） | 结论 |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Step 0 (`B0`) | Baseline | 基线 | `PIECEWISE-[1..32]`，`HCCL_INTRA_ROCE_ENABLE=1`，D 端默认开 APC（盐隔离） | `52.67 ms` / `19.0 tok/s` | `139.94 ms` / `104.7 tok/s` | `139.88 ms` / `196.1 tok/s` | 基准（`C8→C16` 悬崖） | 基线 |
| Step 1 (`B1`) | 扩图捕获档位 + 关 D 端 APC（L2） | `联合改动`（2 项，档位主导） | `cudagraph_capture_sizes=[1..128]` + `--no-enable-prefix-caching` | `58.88 ms` / `17.0 tok/s` | **`59.04 ms`**（相对 B0 **`-57.8%`**） / **`229.0 tok/s`**（`+118.7%`） | **`105.50 ms`**（相对 B0 `-24.6%`） / `263.1 tok/s`（`+34.2%`） | D 端 `59.63 GiB/64 GiB`，MTP `57.7%–59.4%` | 保留 |
| Step 2 (`B2`) | `PIECEWISE` → `FULL_DECODE_ONLY` 整图（L2） | **`单变量`** | 仅切换 `compilation_config.cudagraph_mode=FULL_DECODE_ONLY`，其余与 B1 100% 相同 | **`8.28 ms`**（相对 B1 **`-85.9%`**, `7.11×`） / `120.7 tok/s` | **`14.95 ms`**（相对 B1 **`-74.7%`**, `3.95×`） / **`864.5 tok/s`**（`3.77×`） | **`18.84 ms`**（相对 B1 **`-82.1%`**, `5.60×`） / **`1,380.7 tok/s`**（`5.25×`） | D 端 `59.85 GiB`（仅 `+0.21 GiB`），MTP `57.5%–59.7%` | 保留（头号收益） |
| Step 3 (`B3+`) | 机内 HCCS/AIV + `weight_nz=2` + Engram 重叠 + FASTOKENS（L2/L3） | **`联合改动`**（5 项打包未拆测） | 取消 `HCCL_INTRA_ROCE_ENABLE`，设 `HCCL_OP_EXPANSION_MODE=AIV`、`VLLM_USE_FASTOKENS=1`、`weight_nz_mode=2`、`multistream_engram_overlap=true` | 消融轮 `9.05 ms` / 全量复测 **`8.74 ms`**（相对 B0 `6.0×`） | 消融轮 **`13.29 ms`**（相对 B2 `-11.1%`） / 全量复测 `14.19 ms` | 消融轮 **`16.53 ms`**（相对 B2 `-12.3%`, `1,504.4 tok/s`） / 全量复测 **`17.23 ms`**（相对 B2 `-8.5%`, `1,429.4 tok/s`） | D 端 `59.82 GiB`，0 报错，MTP `55.5%–60.5%` | 保留（注：纯 B3 与 B3+ 未单变量拆测） |

### 全工况扩展对照（`B0` vs 完整 `B3+`，单次稳态长序列压测）

| 工况（输入 × 并发 × 输出） | `B0` TPOT (ms) | `B3+` TPOT (ms) | TPOT 降幅（分母 B0） | `B0` 吞吐 (tok/s) | `B3+` 吞吐 (tok/s) | 吞吐倍率（分母 B0） | 实测 D 端峰值并发 / `peak_kv_perc` |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `16K × C1 × 128`（端到端） | `52.67` | `8.74` | `6.0×` (`-83.4%`) | `19.0` | `114.4` | `6.0×` | `1` / — |
| `16K × C8 × 256` | `58.82` | `11.74` | `5.0×` (`-80.0%`) | `118.7` | `562.7` | `4.7×` | `8` / `6.9%` |
| `16K × C32 × 512` | `158.80` | `17.18` | `9.2×` (`-89.2%`) | `182.5` | `1,567.6` | `8.6×` | `32` / `27.8%` |
| `32K × C1 × 48` | `62.19` | `8.18` | `7.6×` (`-86.8%`) | — | — | — | `1` / — |
| `32K × C32 × 128` | `153.34` | `18.52` | `8.3×` (`-87.9%`) | `143.0` | `1,135.0` | `7.9×` | `32` / — |
| `128K × C48 × 512` *(扩展)* | — | `15.27` | — | — | `1,252.6` | — | `26` / `97.1%` |
| `144K × C30 × 1024` *(扩展)* | — | `14.33` | — | — | `1,055.4` | — | `24` / `99.5%` |
| `160K × C32 × 256` | `133.38` | `14.30` | `9.3×` (`-89.3%`) | `107.9` | `811.9` | `7.5×` | `21` / `95.6%` |
| `176K × C30 × 256` | `161.84` | `13.79` | **`11.7×`** (`-91.5%`) | `90.7` | `755.0` | `8.3×` | `20` / `99.2%` |
| `176K × C30 × 512` | `155.44` | `13.90` | `11.2×` (`-91.1%`) | `97.4` | `917.2` | `9.4×` | `20` / `99.2%` |
| `176K × C30 × 1024` | `145.52` | `14.15` | `10.3×` (`-90.3%`) | `100.7` | `965.4` | **`9.6×`** | `20` / `99.2%`（最大 TTFT `161.85→17.14 s`, 降 `9.4×`） |
| `192K × C28 × 256` | `139.67` | `13.66` | `10.2×` (`-90.2%`) | `92.5` | `706.1` | `7.6×` | `18` / `98.8%` |
| `224K × C24 × 256` | `111.90` | `13.48` | `8.3×` (`-88.0%`) | `109.9` | `615.6` | `5.6×` | `16` / `99.0%` |

> **关键现象解释**：`B3+` 在 `16K/32K`（`17.2–18.5 ms`）进入 `160K–224K` 长上下文后 TPOT 反而微降至 `13.5–14.3 ms`，原因在于满 HBM 容量墙迫使实际并发从 `32` 逐级收缩至 `21 → 20 → 18 → 16`，而稀疏注意力每步固定 `topk=2048` 计算量不随上下文长度增长，有效 batch 变小直接降低了单步延迟（代价是超过单波并发的请求排队拉高最大 TTFT）。

## 尝试但无收益 / 失败回滚记录（No-Gain & Reverted Attempts）

| 尝试的优化项 | 结果 | 实测现象 / 指标变化 | 为什么没收益 / 失败根因 | 是否已反哺对应 Wiki |
| :--- | :--- | :--- | :--- | :--- |
| 开启 `TASK_QUEUE_ENABLE=2`（二级异步任务队列） | `failed` / `reverted` | 与 `FULL_DECODE_ONLY` NPU Graph Capture 冲突导致捕获阶段失败 | 当前 `torch_npu 2.10.0.post7 / CANN 9.3.0` 栈下二级异步队列与 PTA Graph Capture 不兼容，必须回退保持 `TASK_QUEUE_ENABLE=1` | `[npu-ascend-vllm-pd-decode-graph-and-hccs.md](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)` · `[ascend-910b.md](../wiki/hardware/ascend-910b.md)` |
| 保留启动脚本中 `HCCL_INTRA_ROCE_ENABLE=1` | `reverted` | 与机内 8 卡全互联 HCCS 拓扑冲突，压制 TP4 集合通信（随 `B3+` 联合移除后 `16K×C32` 降 `-8.5% ~ -12.3%`） | 1P1D 中跨实例 P→D KV 传输走独立传输层 RoCE，并不要求强制节点内 TP4 HCCL 退化为 RoCE | `[npu-ascend-vllm-pd-decode-graph-and-hccs.md](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)` · `[ascend-910b.md](../wiki/hardware/ascend-910b.md)` |
| D 端默认开启 APC（未显式 `--no-enable-prefix-caching`） | `reverted` | 重复长前缀压测时 D 端 KV 占率虚低至 `~13%`，掩盖真实容量上限并引入无用哈希开销 | 1P1D 架构下前缀复用应由 Prefill 节点承担，Decode 节点只需按独立 KV 块解码 | `[npu-ascend-vllm-pd-decode-graph-and-hccs.md](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)` |

## 提炼的可复用规律与反哺清单
- **硬件档案卡更新**：已在 [Ascend 910B 硬件约束档案](../wiki/hardware/ascend-910b.md) 增量补充 8×910B1（64 GiB，全互联 HCCS，CANN 9.3）的 `HCCL_INTRA_ROCE_ENABLE=1` 误配约束与 `TASK_QUEUE_ENABLE=2` 图捕获冲突边界（严守不与 910B3 混算速度倍率）。
- **正向可复用规律**：已新建 [Ascend 910B vLLM-Ascend 1P1D 解码全图捕获、MTP 档位与 HCCS 调优](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)（仅将单变量/直接因果证据标为 `verified`，`B3+` 联合组合显式标明未单拆）。
- **边界校准与反例**：已将 `TASK_QUEUE_ENABLE=2` 冲突、`HCCL_INTRA_ROCE_ENABLE=1` 误压 HCCS 与 D 端 APC 压测失真写入技术页「何时别用与无收益场景」及 [推理延迟与吞吐排查决策树](../playbooks/inference-triage.md)。
