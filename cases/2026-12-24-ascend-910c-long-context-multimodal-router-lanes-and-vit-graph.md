---
title: "Ascend 910C (Atlas A3) 长上下文与多图网关 413、泳道隔离及 ViT Encoder 入图边界"
domain: inference
granularity: L4
accelerator: npu
chip: 910c
interconnect: [single-card, hccs]
bottleneck: [memory-bw, cpu-bound, queueing]
model_arch: moe
hardware: "Atlas A3 (Ascend 910C), 16 dies, 64 GiB HBM/Die"
stack: "vLLM 0.35.x / vLLM-Ascend + Rust PD router V2.14"
os_env: "Linux aarch64"
workload: "Qwen4-35B-A3B 128K–1M context, 2K short requests plus one 512K request, 1–6 720P images"
outcome: partial
status: verified
updated: 2026-12-24
tags: [ascend-910c, qwen4, long-context, multimodal, pd-router, lane-isolation, vit-encoder, head-of-line-blocking]
sources: []
---

# 长上下文与多图网关 413、短长泳道隔离及 ViT Encoder 入图边界

## 结论摘要
- **长文与多图请求首先检查 HTTP body 上限**：V2.13 路由默认 2 MiB body 限制会在请求到达引擎前返回 **413**；V2.14 的 `--max-body-mb 64` 让 512K/1M 文本与 4–6 路 720P base64 图像能够进入引擎。引擎超窗应返回受控 **400**，而不是崩溃。
- **短长请求必须隔离**：一个 512K 请求会让同池短请求 P95 从 **9.254 s** 恶化到 **58.146 s**。短长泳道隔离与自适应 Prefill 代价组合后，短请求 P95 为 **10.710 s**、P50 由 **2.976 s** 回到 **1.143 s**，长请求 TTFT 基本不变（**61.8 s → 60.8 s**）。
- **ViT Encoder 可以独立入图**，不必让整个 LLM Prefill 进入图执行；**不要用 `--enforce-eager`**，它会连带关闭多模态 Encoder 图捕获。

## 网关与引擎错误要分开
| 现象 | 所在层 | 应对 |
|---|---|---|
| 长文或多图直接 413 | 路由 body 上限 | 调大 `--max-body-mb`，核对 base64 膨胀 |
| 超窗返回 400 `context_length_exceeded` | 引擎 `max-model-len` | 按模型与显存预算设置窗口，不应强行绕过 |
| 路由前置 400 | 可选 `--max-model-len` | 需要提前拒绝时启用；默认 0 不抢引擎校验 |

V2.14 的超窗请求返回受控 400 后，后续正常请求仍返回 200，说明这是**可恢复拒绝**而非服务崩溃。

## 1M 长上下文：TTFT 增长，但 ITL 基本稳定
实测 `max-model-len=1048576`、chunked-prefill、MTP=2：

| 输入长度 | TTFT | ITL P50 |
|---|---:|---:|
| 128K | 12.78 s | 20.5 ms |
| 256K | 28.43 s | 20.4 ms |
| 512K | 约 63 s | 约 21 ms |
| 1M | 148.98 s | 21.96 ms |

**解释**：长输入的 Prefill 与 attention 代价推高首字延迟，但 Decode 吐字速率未随长度明显恶化。选型时必须分别看 TTFT 与 ITL，不能用单一“长上下文可跑”代替用户体验验收。

## 短长泳道：消除长文头阻
参数为 `--enable-adaptive-prefill-cost --long-request-token-threshold 32768 --long-request-p-slots 1 --long-request-max-inflight 2`。

| 配置 | 短请求 P50 | 短请求 P95 | 512K 请求 TTFT |
|---|---:|---:|---:|
| 无巨请求、无隔离 | 1.208 s | 9.254 s | — |
| 注入 512K、无隔离 | 2.976 s | 58.146 s | 61.8 s |
| 注入 512K、启用泳道 | 1.143 s | 10.710 s | 60.8 s |

**收益边界**：这是同一次场景对照下的实测，不应推广为所有工作负载固定 **5.4×**；其价值是证明**长文头阻可以由调度隔离消除**，而非必须升级算力。

## ViT Encoder 入图：只图化视觉编码，不图化整个 Prefill
配置要点：
```text
compilation-config = {
  cudagraph_mode: NONE,
  cudagraph_mm_encoder: true,
  encoder_cudagraph_max_vision_items_per_batch: 8,
  encoder_cudagraph_token_budgets: [1024, 2048, 4096, 6144]
}
```

- 720P 图像（1280×720）对应 **882 vision tokens**；热态每图边际编码时间约 **113 ms → 63 ms**。
- 6 图 720P 的 TTFT 观测为 **1291 ms → 922 ms**。
- 变 shape 首次冷编译可能抖动约 **2.4 s**，应固定档位或充分热身。

> **证据限制**：这组 ViT 数字的入图与 Eager 来自不同 setup（独立 P0 与 PD+MTP），因此**不是严格单变量 A/B**。只能作为后续验证线索；正式收益需在相同拓扑、MTP、窗口和预热条件下复测，并读取 `get_encoder_cudagraph_stats` 命中率。

## 排障补充
- 非流式单图 500 曾落在 Decode 侧 KV 元数据 ZMQ 接收超时，**不是视觉模型本身的错误**；V2.14 复测该请求恢复 200。
- 视频解码报 `ModuleNotFoundError: torchcodec` 与图像路径不同；视频扩展需补装依赖，不能混为一谈。
- 推理模型的流式 TTFT 统计必须包含 `reasoning_content`，否则可能把有效输出误计为零 token。

## 复测清单
1. 在相同部署下分别测量 Eager 与 Encoder-only graph 的 1/4/6 图 TTFT、编码耗时和图命中率。
2. 记录热身请求与正式请求的明确分界，避免缓存污染。
3. 对泳道隔离做多轮均值与区间，而不是引用单轮 **5.4×**。
4. 校验超长请求拒绝后，服务对后续请求仍然稳定。
