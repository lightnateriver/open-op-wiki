---
title: "Ascend 910C 35B-A3B：W1 24K 长文 KV 墙三臂消融、原生图 4s 抓图与 0.3ms kv_both 弹性热切、O36 Dynamo 死烘复盘及 libdcmi 原生 C-API 遥测"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [memory-cap, launch-bound, memory-bw, comm]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 64 GiB/die, 16-Die 8P+8D; 320-vCPU ARM64 host, Driver 26.1.3)"
stack: "vLLM 0.35.0 + vLLM-Ascend (native ACLGraph enable_npugraph_ex=False) + CANN 9.3.0.P253 + MooncakePullConnector + Rust PD Router"
os_env: "Linux ARM64 container (W4A8 35B-A3B Hybrid GDN/Attention MoE VLM, MTP=1)"
workload: "24K unique anti-APC KV-wall 3-arm ablation (gmu=0.90), 16-Die 8P+8D <-> 7P+9D live traffic elastic role rebind, single-die c=64 O36 HC decomposition, 16-Die DCMI telemetry"
outcome: partial
status: verified
updated: 2026-12-22
tags: [ascend-910c, kv-memory-wall, kv-both, mooncake-pull, native-aclgraph, torch-dynamo, dcmi, telemetry, elastic-pd, no-gain]
---

# Ascend 910C 35B-A3B：W1 24K 长文 KV 墙三臂消融、原生图 4s 抓图与 0.3ms `kv_both` 弹性热切、`O36` Dynamo 死烘复盘及 `libdcmi` 原生 C-API 遥测

> **归属与同机口径声明**：本案全部实测锁定同一 `320-vCPU` 16-Die Ascend 910C（Driver 26.1.3）节点；所有增幅显式标注单变量/联合归因与对比分母。多模态媒体 URL 前缀加权思路参考开源 `vllm-project/aibrix#3914`（Apache-2.0）；`MooncakePullConnector` `kv_both` 通用机制已向上游提交 `vllm-project/vllm-ascend#27719`。

## 1. 正向有效保留（Gain：单变量与同场实证）

| 实验项 | 归因级别 | 拓扑与配置 | 对比基线与实测结果（显式分母） | 物理机理与复用价值 |
| :--- | :--- | :--- | :--- | :--- |
| **W1 24K 去重长文 KV 墙三臂消融（自动 KV `gmu=0.90`）** | 单变量逐层叠加（同单卡 `24K` 唯一提示禁 APC、`max_tokens=256`、`0` 抢占 `0` 错） | `1-Die TP=1`（Arm A 基线 vs Arm B `+MTP MoE W8A8 NZ` vs Arm C `+校准 32K 截断草稿词表`） | • **Arm A 基线**：`1,220,805` KV tokens（较旧固定 `24 GiB` 上限 `1,082,135` 扩 `+12.8%`）、`max_running=36`、`c=64` **`349.8 tok/s`**（TPOT P50 `56.13 ms`）<br>• **Arm B（省 `803.7 MB`）**：KV **`1,277,160 (+4.6%)`**、`max_running=38 (+5.6%)`、`c=64` **`356.0 tok/s (+1.8%)`**（P50 `55.65 ms`）<br>• **Arm C（累计省 `2.08 GB`、`32K` 词表 `100%` 覆盖）**：KV **`1,318,318 (+8.0%)`**、`max_running=39 (+8.3%)`、`c=64` **`387.8 tok/s (+10.9%)`**（TPOT P50 `57.20 ms`，`17.5 tok/s/user`） | 24K+ 长文高并发首先撞击 HBM KV 容量墙而非算力墙；截断草稿词表（`248K→32K`，Target 仍全词表无损校验）既缩减 `7.6×` 草稿 `lm_head` 计算，又将释放显存直接转化为 KV 块与实际并发上限（贡献 `+10.9%` 中的 `+9.1pp`） |
| **非 Eager 原生图（`enable_npugraph_ex=False`）`MooncakePullConnector` `kv_both` 亚毫秒弹性热切** | 端到端 16 卡持续流量实证 + 纯 `c=64` 同场 `per-engine` Prometheus TPOT 横比 | `16-Die 8P+8D ↔ 7P+9D`（弹性槽启 `FULL_DECODE_ONLY` + `kv_role="kv_both"`，上游 PR `vllm-ascend#27719`） | • **抓图**：原生 ACLGraph 仅 **`4 s`（`0.51 GiB`、`21/21` Decode 图全抓）**，较旧 `npugraph_ex` `41 s` 快 **`10.25×`**<br>• **热切与无损**：持续流量 `515/515` `0` 错下 **`P→D 0.296 ms` / `D→P 0.262–0.967 ms`（均 `<1 ms`）**，纯 `c=64` 下切中 `5/5` + 切后 `5/5` 逐字一致，零持久 HBM 泄漏（`-22 MB` 回基线）<br>• **满速 Decode TPOT**：同场纯 `c=64`（30s 差分 `/metrics`）弹性槽客串 D 实测 **`16.32 ms`（`61.3 tok/s/user`）** vs 专职 D0..D7 均值 **`13.68 ms`（`13.3–14.1 ms`）**（差 `~2.6 ms` 源于 P 槽未开 D 侧 MTP `lm_head` 优化），彻底消除 `--enforce-eager` 退化 | `MooncakePullConnector` 本身按每请求 `kv_transfer_params`（`do_remote_decode` vs `do_remote_prefill`）分派且独立启停收发线程，放行 Pull `kv_both`（保持 Push fail-closed）即可实现零重启亚毫秒 `P↔D` 弹性配比；搭配非 Eager `FULL_DECODE_ONLY` 可在 `4s` 捕获成本下兼得满速 Decode |
| **Rust PD 网关块级前缀双账本 + AIMD 防漂移 + 多模态 URL 加权** | 零 NPU 单元测试 + 16 卡实流采帧（`260/260` `0` 错） | `16-Die 8P+8D`（`2048 B` 滚动块哈希、`active_kv_tokens` vs `active_tokens` 拆记） | 实流 `c=64` 达 **`4,448 tok/s`（`64` 用户 @ `69.5 tok/s/user`，`TPOT 14.39 ms`）**；AIMD 在引擎实测 `cached_tokens` 低于预测 `50%` 时触发幽灵尾块驱逐并将槽位 TTL 减半（`15s..600s`），杜绝 7×24 长跑误差累积；媒体 URL 原子加权将共享 6 图 + 变短提问的亲和匹配从纯字节 `0.00%` 提至 `100.00%` | 精确拆记全量显存账与增量算力账取代拍脑袋固定折扣比例；仅在 HTTP 200 成功后记入账本避免失败请求污染路由表 |
| **Ascend 原生 `libdcmi.so` `ctypes` C-API 零子进程遥测** | 单点实机核验（16/16 Die 对齐 `npu-smi`） | 16-Die Atlas A3（Driver 26.1.3，`/usr/local/Ascend/driver/lib64/driver/libdcmi.so`） | 实机核对 `dcmi_interface_api.h` 精确 32 字节 `struct dcmi_hbm_info`（`memory_size, freq, memory_usage, temp, bandwith_util_rate`）与 4 个查询 C API；16/16 Die 全采（如 `die0 60259MB/82.3W/43°C`、`die1 60195MB/82.3W/44°C`），证实 `dcmi_get_device_power_info` 原始值精度为 **`0.1 W`**（`1640 → 164.0 W`）且双 Die 卡共享 NPU 封装功耗 | 彻底摆脱 `npu-smi info` ASCII 表格在不同驱动版本下的列格式脆弱性，形成 `npu-exporter` Prometheus API → `libdcmi.so` `ctypes` → `npu-smi` 三级采集体系 |

## 2. 无收益 / 低 ROI 封存（No-Gain / Opt-In Only）

| 实验项 | 归因级别 | 实测数据与现象 | 物理根因与保留决策 |
| :--- | :--- | :--- | :--- |
| **`O36 V2`：TorchDynamo 编译图内拆解 `hc_fused` 为 `FRACTAL_NZ` 算子** | 单变量同卡 A/B + CANN Profiler 算子对比（`1-Die c=64`, `rows=192`） | `O36 V1` 在 `forward()` 内调 `globals()` 触发 Dynamo `fullgraph=True` 编译崩；`O36 V2` 改为 `torch.library` 不透明自定义算子后成功路由 `rows=8960→Stock` 与 `rows=192→Decomposed NZ`，将 `TextGatedResidual` 从 `10.55% (870次)` 压至 **绝对归零（`0`）**、HC Triton 总占比 `12.98% → 7.54%`。但端到端仅提 **`+1.18%`（`866.9 → 877.1 tok/s`）**、ITL 持平（`65.27 vs 65.50 ms`），且贪心输出出现 `3/5` BF16 舍入分叉 | **两条硬定律**：① `vllm/compilation/wrapper.py:150` 开启 `skip_all_guards_unsafe` 在最大 batched token 追踪时会将 `rows <= 256` 等 Python 形状分支永久常量折叠为 `False`，必须用不透明 custom op 才能保留运行期分支；② 在 `rows=192` 档位将 2 个融合核拆成 5 个小核（新增 174 次 `MatMulV2`）带来发射税与中间 BF16 舍入差，ROI 过低（`<2%`），**默认关闭 `opt-in`，不再追加微调投入** |

## 3. 工程排雷与负向边界（Failed / Boundaries）

1. **硬编码 `--kv-cache-memory-bytes` 吞噬全部权重减负收益**：在显存墙 A/B 测试中若沿用固定 KV 字节上限（如 `24 GiB`），省出的 `804 MB–2.08 GB` 权重显存只会掉进空闲 HBM 余量，KV 块数与并发上限 `0` 变化；测 KV 墙必须移除固定字节并统一 `--gpu-memory-utilization`（如 `0.90`）。
2. **`npu-smi info` Driver 26.1.3 双 Die 每芯片双行改版致正则归零**：26.1.3 容器内每 NPU 的 Chip0 与 Chip1 各自独立占两行（Chip0 报封装总功率如 `164.0W`，Chip1 功率列为 `-` 且各自报独立温度），且 `Memory-Usage(MB)` 列变为带斜杠的 `0 / 0`；旧单整型正则会全线失配返回 `0`，生产遥测必须优先使用 `npu-exporter` 或 `libdcmi.so` C-API。
3. **网关热重启 `TIME_WAIT` 端口占用（`AddrInUse`）**：Rust 网关默认 `TcpListener::bind` 在密集切换/重启时偶发撞 `TIME_WAIT`，改用 `tokio::net::TcpSocket` 显式设 `set_reuseaddr(true)` 根治。
4. **隔离容器内 Rust 离线编译 SSL 60 失败**：受限内网容器访问 `crates.io` 代理报 `407`、HTTPS 镜像报证书错且新版 Cargo 拒 `http.ssl-verify`；使用 `sparse+http` 镜像索引（`43.8 s`）或复用同依赖 `target/` + `--offline`（`3 s`）稳定过编。
5. **切态混测伪影提醒**：弹性热切压测期间若将 64 路流式压测与 8 路后台探针混打（实际 72 并发），会同时污染 TPOT 读数与瞬态输出比对；必须以无背景干扰的纯 `c=64` 对照并逐引擎差分 `/metrics` 核验。

## 4. 关联索引

- 硬件档案：[Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md)
- 遥测与测量页：[Ascend 性能测量、工具边界与重叠诊断反例](../wiki/system/npu-performance-measurement-and-evidence.md)
- PD 与图优化页：[Ascend vLLM PD 分离解码全图与 HCCS 优化](../wiki/inference/npu-ascend-vllm-pd-decode-graph-and-hccs.md)
