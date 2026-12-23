---
title: "Ascend 910C 35B-A3B：vLLM 0.35.0 8卡状态非对称拓扑相变（6P+2D→5P+3D→4P+4D）、静态核编译冻结（PR #27248）、缓存加速与 128K–1M 线性扩展复盘"
domain: inference
granularity: L4
accelerator: npu
chip: [910c, arm64]
interconnect: [hccs, roce, single-card]
bottleneck: [launch-bound, comm, compute, memory-bw, memory-cap]
model_arch: [moe, vlm]
hardware: "Ascend 910C (Atlas A3, 8x 64 GiB/die; 320-vCPU ARM64 host, Driver 25.5.1)"
stack: "vLLM 0.35.0 + vLLM-Ascend (digest-pinned sha256:e0f47537) + CANN 9.3.0.P253 + torch_npu 2.13 + MooncakeConnectorV2 + C++17 PD Proxy"
os_env: "Linux ARM64 container (W4A8 Hybrid GDN/Attention MoE VLM, MTP=2, BF16 SSM, enable_static_kernel=true)"
workload: "8-Die PD topology sweep (6P+2D / 5P+3D / 4P+4D) across short c=32..256, 16K shared c=64..256, open-loop Suite 2 (12.3–35 QPS, 256 req/load) & 1-Die 128K–1M prefill"
outcome: success
status: verified
updated: 2026-12-20
tags: [ascend-910c, vllm-0.35, pd-disaggregation, topology-ratio, static-kernel, npugraph-ex, mtp, prefix-caching, long-context, proxy-retry]
---

# Ascend 910C 35B-A3B：vLLM 0.35.0 8卡状态非对称拓扑相变（6P+2D→5P+3D→4P+4D）、静态核编译冻结（PR #27248）、缓存加速与 128K–1M 线性扩展复盘

> **可复现与脱敏声明**：8 卡三拓扑对照全部锁定同一台 `320-vCPU` Atlas A3 节点的相同 8 张物理 Die 与不可变镜像摘要 `quay.io/ascend/vllm-ascend@sha256:e0f475377da43058a2661a60cc9e1af919212ee3f9deb548bbbbde9e5a25b4f0`（双边 Hybrid APC + `--mamba-ssm-cache-dtype bfloat16` + `MBT=8960` + `MTP=2` + `FULL_DECODE_ONLY` + `enable_static_kernel=true` + C++17 PD Proxy）。严禁跨宿主 CPU 档位（`320-vCPU` vs `192-vCPU`）混算基线与增幅。

## 1. 正向突破与核心定案（Gain：同 8 卡三拓扑对照 + 单变量消融）

| 实验项 | 归因级别 | 拓扑与配置 | 对比基线与实测结果（显式分母） | 物理机理与上游产出 |
| :--- | :--- | :--- | :--- | :--- |
| **8 卡状态非对称拓扑相变（`6P+2D → 5P+3D → 4P+4D` 三区相图）** | 单变量拓扑配比消融（相同 8 Die、相同镜像与参数，仅改 `P:D` 配比） | `6P+2D` (`3:1`) vs `5P+3D` (`1.67:1`) vs `4P+4D` (`1:1`)，全部 `0` 错（`4P+4D` 全程 `3,584/3,584` 零错） | ① **低复用区（`apc_hit < 62%` → `6P+2D` 最优）**：短文 `c=32/64/96` 相对 `3P+1D` 线性度 **`98.5% / 99.2% / 98.1%`**，`c=128` 达 **`471.93 tok/s/die`**（`3,775 tok/s`，`TPOT 33.90 ms`）；16K 共享 `c=96` 达 **`349.60/die`（`104.2%` 超线性）**；Suite 2 `15/17/19/21 QPS`（`apc 49–64%`）全过，峰 **`230.53/die @ 19 QPS`**（`21 QPS` 时 2 卡 Decode 抵 `33.11 ms` 墙）；② **温复用区（`65–75%` → `5P+3D` 最优）**：短文 `c=192` 达 **`709.25 tok/s/die`**（`5,674 tok/s`，相对 `6P+2D` **`+50.3%`**，`TPOT 33.84 ms`），16K 共享 `c=96` `419.30/die`（`+19.9%`，TPOT 降 `5.7 ms` 至 `28.62 ms`）、`c=192` `556.08/die`（`4,449 tok/s`）；Suite 2 `25/28/31 QPS`（`apc 66–72%`）全过，峰 **`275.88/die @ 31 QPS`**（`2,207 tok/s`，相对 `6P+2D` **`+19.7%`**、`TPOT P90 27.87 ms`）；③ **高复用区（`apc_hit >= 76%` → `4P+4D` 全项登顶）**：短文 `c=128` `637.55/die`（`TPOT 25.10 ms`）、**`c=192` `782.98/die`**（`6,264 tok/s`，`TPOT 30.65 ms <= 35 ms` SLA）、**`c=256` `890.92/die`**（`7,127 tok/s`，相对 `6P+2D` **`+88.8%`**、相对 `3P+1D` `411.16` **`+116.7%`**）；16K 共享 **`c=128` `517.91/die`**（`TPOT 30.89 ms`）、`c=192` `657.04/die`、**`c=256` `768.81/die`**（`6,150 tok/s`，`6P+2D` 的 **`2.20×`**）；Suite 2 **`35.0 QPS`（`apc 78.0%`）SLA PASS 达 `305.35 tok/s/die`**（`2,443 tok/s`，`TTFT P95 2,160 ms`，`TPOT P90 25.26 ms`，相对 `6P+2D` **`+32.5%`**、相对 `v0.34.0` `3P+1D` 基线 `261.44 @ 6.15 QPS` **`+16.8%` 且 QPS 高 `5.69×`**） | 传统同质 PD 长上下文严重受 Prefill 与全量 RDMA 压迫，最优配比锁死在 `3:1`；当双端混合 APC + `BF16` SSM（`-90.1%` RDMA）消除 `>=65%` 冗余 Prefill 后，瓶颈翻转至 Decode，最优 `P:D` 随 `apc_hit` 单调向 `5P+3D` 与 `4P+4D` 迁移 |
| **捕获后冻结 `npugraph_ex` 静态核编译（消除线上 35s 卡死）** | 单变量代码补丁 A/B（补丁前 vs 补丁 `v1` vs 多编译器修复 `v2`） | `6P+2D`（2 Decode）& `5P+3D`（3 Decode）& `4P+4D`（4 Decode），`MTP=2` + `enable_static_kernel=true` | 补丁前 `6P+2D` 在 `12.3 / 17.0 QPS` 触发线上 `op_compiler` 同步编译（每次 `38–39` JSON、`32–36 s` 卡死，`TTFT P95 34.5 s / 36.5 s`）。合入 **`freeze_static_kernel_compilation()`（含多编译器 `v2` 修复）** 后：① `6P+2D` `17.0 QPS` `TTFT P95` **`36,453 → 1,784 ms`（`-95.1%`, `20.4×`）**，`12.3 QPS` `34,515 → 3,473 ms`（`-89.9%`）；② `5P+3D` 全部 3 Decode 均输出 `2 graph(s) disarmed` 且 `post_freeze_compiles=0`，`28 / 31 QPS` `TTFT P95` **`37,415 → 2,775 ms`（`-92.6%`）与 `37,759 → 2,153 ms`（`-94.3%`）**；③ `4P+4D` 全部 4 Decode 均 `2 graph(s) disarmed`、`post_freeze_compiles=0` 至 `35 QPS` | 开启 `enable_npugraph_ex + enable_static_kernel` 后，`AclGraph.__call__` 在 `capture_model()` 结束仍保持 `static_kernel_compile=True`，而 `_compute_decode_cudagraph_batch_sizes()` 将目标批大小（`n×3`）与 1-token 草稿档位（`1,2,4,8,10,...`）并入共享 `sym_range`；线上混合批命中草稿独有 token 数（如 `10 = 3×3 + 1`）即在主线程同步阻塞编译 30s+；上游提交 **`vllm-ascend#27248`** |
| **持久化 `static_kernel_cache` 跨容器复播加速启动 `3.4×–15.8×`** | 单变量缓存复测（空构建目录 vs 挂载 93 MB `static_kernel_cache`） | `5P+3D` / `4P+4D`（3–4 个独立 Decode 容器） | 单次图捕获静核迭代从 `39.9 s/it` 降至 **`2.5 s/it`（`15.8×`）**；8 卡完整 PD 集群（4–5 Prefill + 3–4 Decode）冷启总耗时从 `1,684 s`（`28.1 min`）缩短至 **`490.6 s`（`8.18 min`，`3.43×`）** | 将单张 Decode 预热生成的 `/workspace/static_kernel_compile_outputs`（含 `static_kernel_cache`）按容器只读/独立拷贝挂载至其余 Decode 节点，消除多节点重复 `op_compiler` 串行编译 |
| **单卡 `128K–1M` 超长上下文近线性扩展实测** | 单卡序列长度扫档（`1-Die TP=1`, `320-vCPU` Atlas A3） | `128K → 256K → 512K → 1M`（实测 `838,860` tokens） | Prefill 耗时：**`128K 15.47 s → 256K 34.70 s → 512K 67.00 s → 1M 139.03 s`**（每翻倍近 `~2.0×`，`1M` 吞吐保持 **`6,034 tok/s`**，`0` OOM） | 混合 GDN 线性注意力 + 稀疏 QSA 索引器 + `BF16` SSM 抑制超长序列二次方膨胀，单卡即可支撑至百万级上下文 |

## 2. 故障根因、多编译器陷阱与无收益/适用边界（Failed / BugFix / Boundaries）

| 故障 / 边界 | 判定 | 现象与复现条件 | 物理根因与硬防呆修复 |
| :--- | :--- | :--- | :--- |
| **多 `AscendCompiler` 场景下 `initialize_static_kernel_runtime()` 误清前序编译图** | `failed`（已修复并补回归单测，`vllm-ascend#27248`） | 初版冻结补丁在 `5P+3D` 下仅日志输出 `1 graph(s) disarmed`，`28/31 QPS` 时 `decode_1`/`decode_2` 仍突发 32s 编译（构建目录检出 `CausalConv1d_bfloat16_ND_10_8192.json` 与 `GroupedMatmulSwigluQuantV2_int8_ND_80_2048.json`，确认为 `backbone` 在 `T=10` 触发） | 投机解码先后为 `backbone` 与 `eagle_head` 调用 `AscendCompiler.initialize_cache() → initialize_static_kernel_runtime()`；初版调用 `reset_static_kernel_compilation_state()` 清空 `_tracked_compiled_graphs`，把 `backbone` 抹掉仅冻结了 `eagle_head`。修复：`initialize_static_kernel_runtime()` 仅重置 `_static_kernel_compilation_frozen = False` 而不清表，仅在 `freeze_static_kernel_compilation()` 与 `release_static_kernels()` 清表 |
| **C++ PD Proxy 复用的 keep-alive 连接遇服务端半关闭 EOF 导致高并发偶发失败** | `failed`（已修复，`0/3,584` 错验证） | `6P+2D` 16K 共享 `c=128` 出现 `1/256` 断连报错；流式转发 `forward_decode_stream()` 在 `read_http_headers()` 阶段读到 `0` 字节未重试 | 连接池中的空闲 keep-alive TCP 套接字已被 uvicorn 服务端超时半关闭，客户端写请求成功但在读首包头时收到 EOF。修复：在 `send_all()` 与 `read_http_headers()` 均支持 2 次尝试并在第 2 次换建全新 TCP 连接重试，`c=192 / c=256` 连续 3,584 请求零错误 |
| **`4P+4D` 在低复用冷突发（`apc_hit 23%–62%`）下 Prefill 受限不达 3s TTFT SLA** | `partial`（场景分界，严禁误用） | `4P+4D` 在 Suite 2 `15 / 21 / 25 / 31 QPS`（`apc 22.9%–72.3%`）虽 Decode `TPOT P90` 极优（`18.5–23.3 ms`），但 `TTFT P95` 达 `8.83→3.72 s` 超出 3s 门禁；直到 `apc=78.0%`（`35 QPS`）才降至 `2.16 s` 达标 | 仅有 4 张 Prefill 卡承载大量冷 16K Prompt 计算时，Prefill 成为主瓶颈。**选型铁律**：低复用（`<62%`）用 `6P+2D`、中温多轮（`65–75%`）用 `5P+3D`、高复用代理/共享前缀（`>=76%`）用 `4P+4D` |
| **宿主级占位脚本 `SIGTERM` 与 `vllm serve` `SIGKILL` 泄漏 HBM，以及故障 Die 主机全扫 `npu-smi` 阻塞** | `failed`（算力运维红线） | 无信号清理的宿主占位进程收 `SIGTERM` 仍泄漏 `62.97 GiB` HBM；`HDK 26.1.3+` 对 `vllm serve` 发 `pkill -9` 泄漏 `~52 GiB` HBM；存在硬件故障 Die 的宿主机直接跑 `npu-smi info` 可卡顿 `>25 s` | 占位脚本必须注册 `SIGTERM` 回调显式执行 `aclrtFree → aclrtResetDevice → aclFinalize`（或容器化 `docker stop`）；停止推理服务一律 `SIGTERM`/`docker stop` 严禁 `pkill -9`；功耗采集可通过仅挂载健康 Die 的只读监控容器执行 `npu-smi info`（实测耗时从 `>25 s` 降至 `0.997 s`） |
