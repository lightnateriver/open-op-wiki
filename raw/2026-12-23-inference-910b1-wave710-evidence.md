---
compiled: true
target: cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md
---

# 910B1 多模态 1P1D 测量记录与配置索引

[回到案例](../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md) · 发布快照 `7b09df72c6fc993a3c44790bd5af5bf75e45b9f2` · [实验表](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/docs/experiments.md) · [配置](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/config/w7_10_sub7_breakthrough.json) · [框架差异](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/wave710/framework.patch) · [压测实现](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/eval/scripts/mm_perf_eval.py) · [精度实现](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/eval/scripts/mme_eval_local.py)

版本表取发布快照，补充材料取贡献者的反向消融、逐阶段服务日志和 Profiler 摘要。后者仅保留聚合值，未附原始请求、trace 或部署文件。数值为原环境记录，本次整理未重新运行八卡压测。TTFT 用 ms，TPOT 用 ms/token，吞吐用输出 token/s。C16 取全部四轮，含等待，除非另行注明。同名 009 的历史、代理消融及 Worker 试验是三次独立基线。

## 1. 首 token 交付和设备路径的 15 组反向消融

每组重启，预热 10 条，C1 20 条、C16 64 条。差值为该组 C1 TTFT 减 A0。A1、A2、A3、A5 各切一个实现或策略，其余多开关行按联合改动解释。只做了快速验收，未逐组跑全量 MME。

| 组 | 相对 A0 的变化 | C1 均值 | 差值 | P50 | P95 | C16 均值 | C16 吞吐 |
|---|---|---:|---:|---:|---:|---:|---:|
| A0 | 009 全开基准 | 424.23 | +0.00 | 423.40 | 428.20 | 4652.48 | 517.52 |
| A2 | 改用 Python 取图 | 435.84 | +11.61 | 435.35 | 445.46 | 4666.22 | 519.72 |
| A3 | P 端同步下发 | 426.01 | +1.78 | 425.05 | 430.75 | 4661.14 | 522.18 |
| A23 | Python 取图 + 同步下发 | 430.95 | +6.72 | 431.15 | 434.85 | 4637.50 | 520.60 |
| A1 | 换为 Python 代理，保留直出 | 426.42 | +2.19 | 425.82 | 438.25 | 4641.30 | 516.37 |
| A5 | C++ 代理等 D 端回包 | 542.84 | +118.61 | 540.52 | 566.23 | 4820.42 | 523.18 |
| A15 | Python 代理等 D 端回包 | 550.32 | +126.09 | 548.02 | 575.71 | 4853.62 | 521.47 |
| AH | 主机三项一起回退 | 436.89 | +12.66 | 437.33 | 447.10 | 4675.06 | 517.13 |
| AV | ViT RoPE 与 PLE | 441.79 | +17.56 | 440.84 | 448.27 | 4724.97 | 515.91 |
| AQ | QSA 选定路径 | 430.29 | +6.06 | 430.00 | 435.47 | 4840.03 | 508.88 |
| AG | GDN 并行前缀 | 444.14 | +19.91 | 443.59 | 447.91 | 4646.82 | 517.82 |
| AT | TextGR | 461.78 | +37.55 | 459.84 | 488.34 | 4899.92 | 509.01 |
| AP | P2P HCCS | 456.50 | +32.27 | 455.25 | 472.07 | 27149.40 | 143.51 |
| A4 | 选定设备优化联合回退 | 516.16 | +91.93 | 514.87 | 541.25 | 5231.68 | 491.04 |
| A6 | 主机与选定设备优化联合回退 | 525.18 | +100.95 | 525.11 | 534.97 | 5225.92 | 491.25 |

A5 暂存相同的 P 端首 token 等 D 端返回。相对 A5，A0 的 TTFT 提前 118.61 ms，整段回复仅提前 33.49 ms。A1 与 A0 的差为 2.19 ms，含 HTTP 库和序列化差异。A2、A3 的差值和为 13.39 ms，而 A23 为 6.72 ms。AV、AQ、AG、AT、AP 的差值和为 113.35 ms，而 A4 为 91.93 ms。AP 保留 TextGR，触发了 A4 没有的融合回退路径，C16 四轮均慢，尚不能锁定某个核。

## 2. 独立的 TP Worker C++ 移植试验

同轮 009 冷启动对照。第 1–4 版涉及输入视图、GDN、QSA、位置与 MTP，第 5 版迁移主流程，第 6 版迁移 PLE 输入和短卷积分类，第 7 版联合前六版及图参数更新，第 8 版独立迁移图回放前的逐层 QSA 元数据。每组均按 C1 20 条、C16 64 条统计，MME 为各组冷启动全量。仅用于判断移植收益，和正式发布线分开。

| 版本 | C1 TTFT | C1 TPOT | C16 TTFT | C16 TPOT | C16 吞吐 | MME |
|---|---:|---:|---:|---:|---:|---:|
| 009 原版 | 425.02 | 9.98 | 4,677.85 | 14.36 | 518.41 | 1865.88 |
| 第一版仅 P | 424.53 | 9.95 | 4,594.97 | 14.52 | 522.05 | 1860.00 |
| 第一版仅 D | 422.15 | 10.03 | 4,671.24 | 14.62 | 510.74 | 1888.58 |
| 第一版双端 | 424.32 | 10.03 | 4,656.86 | 14.51 | 517.32 | 1869.83 |
| 第二版双端 | 424.14 | 9.94 | 4,653.48 | 14.51 | 520.39 | 1869.72 |
| 第三版双端 | 425.45 | 9.93 | 4,638.08 | 14.36 | 525.67 | 1836.34 |
| 第四版双端 | 428.71 | 9.99 | 4,647.79 | 14.38 | 522.88 | 1841.06 |
| 第五版主流程双端 | 430.95 | 9.91 | 4,700.41 | 14.29 | 523.45 | 1854.16 |
| 第六版 PLE 双端 | 428.95 | 9.78 | 4,689.75 | 14.43 | 523.37 | 1852.03 |
| 第七版双端联合 | 427.24 | 10.11 | 4,667.17 | 14.41 | 518.39 | 1849.49 |
| 第八版 QSA 双端 | 424.60 | 10.01 | 4,684.28 | 14.48 | 523.06 | 1886.23 |

## 3. W6 反向消融

从 6 份性能摘要提取，每组 20+64 条均成功。P0 同时改变代理和首 token 协议。P1/P2 保持 D 不动，D1/D2 保持 P 不动。各组只拆到组件集合，不能由此给单个算子记账。

| 联合改动 | C1 TTFT | C16 TTFT | C1 TPOT | C16 TPOT | C16 吞吐 |
|---|---:|---:|---:|---:|---:|
| W6 全开 | 421.01 | 4580.27 | 8.14 | 13.22 | 547.98 |
| P0 换原代理及协议 | 523.92 | 4829.62 | 8.13 | 12.95 | 538.28 |
| P1 关 P 前端组 | 437.06 | 4594.43 | 8.27 | 13.08 | 548.17 |
| P2 在 P1 上再关 Worker 调度组 | 466.59 | 4920.40 | 8.37 | 13.21 | 518.84 |
| D1 关 D Host 组 | 423.90 | 4608.20 | 8.37 | 13.24 | 540.74 |
| D2 在 D1 上再关图外调度融合组 | 422.40 | 4606.30 | 8.95 | 13.52 | 537.45 |

## 4. Profiler 和微基准摘录

以下是局部观测，耗时区间可能重叠。单核、单步、整段及客户端请求分别计时。

| 阶段 | 范围 | 同条件观察或对照 |
|---|---|---|
| W6 | P，设备跨度 391.50 ms | 归约与 HC 51.51 ms、GroupedMatmul 43.10 ms、MoE 聚合准备 18.83 ms、GBSA 26.74 ms、GDN 50.8 ms。ViT 回放前空隙 8.88 ms |
| W6 | D，27 步 | 隐状态切片写退化为两次约 134 MB 搬运，约 342 µs/步。草稿步间两处约 500 µs 空隙 |
| W6 | 单卡图回放，T=4 | BF16 → W8A8，TextGR 10.65 → 27.16 µs，GDN 17.48 → 27.26 µs。输出头 T=1 BF16 ND → W8A8 为 147.5 → 90.9 µs，T=4 BF16 ND → NZ 为 141.3 → 134.2 µs |
| W7.1 | D，K=3 | QSA 元数据每次约 161 个小算子，每步 3 次。局部 argmax 另增 34 个图外算子 |
| W7.1 | 淘汰的微核 | TextGR 五算子 → 单融合核 19.23 → 119.95 µs，QSA 合集 CANN → 位图 6.51 → 21.70 ms。D 端 W4A8 专家 TP4 中间维 128 未过对齐检查 |
| W7.2 | P / D 分测 | P 端 36 层共享与路由相加、HC、归一化 12.36 → 6.79 ms。D 端四卡局部 argmax 含选优 23.1 µs/次 |
| W7.3 | D，稳态 | GBSA 元数据命中与未命中相比，单步 1767 → 1754 个算子，约少 0.44 ms。贪心验证 2.3 µs。另测 GDN 投影拆分 → 合并（3088）27.11 → 31.97 µs，独立小归约 AIV HCCL → P2P 7.29 → 8.41 µs |
| W7.4 | M=4 | 共享专家门分拆从 48 核改为按行发射并连续搬运，11.20 → 2.21 µs。四卡小归约融合 HC，4 核 13.44 µs，16 核 16.70 µs |
| W7.6A | 图内单核 | QSA 打包 Triton → AscendC 8.3 → 0.63 µs，GDN 门控 RMSNorm 4.2 → 2.93 µs，TextGR 上投影 ND → NZ 5.23 → 4.78 µs |
| W7.6C | D 首块 85.17 ms | qlen=1 未捕获时首步分段图 39.41 ms，全图参考约 13.5 ms。多个 rank 先读远端同一副本，再取本 rank，形成两次串行拉取 |
| W7.7B | 四卡 | 同号 TP 拉取每卡 11.1–12.0 ms。P 端 T=16384，HC 门控与 INT8 聚合改为四行合发，40 层 24.65 → 20.97 ms |
| W7.8 | 对称 KV 头，T=14171 | 四路 → 两路归约与 HC 598.3 → 358.2 µs。另测 D 端 T=3 动态核数后行写入 8.40 → 2.3 µs，QKV 拆分 13.71 → 7.5 µs |
| W7.8–9 | 跨卡跟踪和线程亲和性 | D 每步 44 次同类归约中，首个 0.47–3.16 ms，其余 43 次约 9–10 µs。后续检查发现 P 图像进程与 D Worker 核集合重叠。P 侧另有 4.04 ms 拼接，即使已配置跳过拼接 |
| W7.10 | 代理计时 | D 首块平均 97.84 ms，范围 74.0–145.3 ms。扣首块的纯解码约 6.856 ms/token，客户端综合均值 7.05 ms/token |

## 5. 历史节点核对表

V 和 Exp 各自编号。009 从 Exp 53 另起迭代。以下保留原表精度，早期吞吐只列一位小数。横线表示缺测或未完成。V0 吞吐在发布首页保留两位小数为 291.76。各行记录变更背景，默认按联合改动处理，不表示相邻差值可归于所列单项。

| 节点 | 当轮变更或异常 | C1 TTFT | C16 TTFT | C1 TPOT | C16 吞吐 |
|---|---|---:|---:|---:|---:|
| V0 | B3 OFF | 1938.2 | 14603.8 | 9.74 | 291.8 |
| V1 | 多进程 Sidecar | 1588.9 | 13835.8 | 10.04 | 302.6 |
| V2 | HCCS、16K 单块预填充 | 1218.1 | 13384.4 | 9.99 | 315.9 |
| V3 | ViT 并行、D 端只读图头 | 1109.4 | 12350.7 | 9.64 | 332.8 |
| V4 | MTP 局部 argmax 与图保护 | 1144.3 | 12400.1 | 9.76 | 331.3 |
| V5 | 透传输入，D 端服务出错 | — | — | — | — |
| V6 | Triton 与预取 | 1125.0 | 12425.8 | 9.62 | 329.5 |
| V7 | SuperKernel 启动超时 | — | — | — | — |
| V8 | 细分预取并行分词 | 1134.8 | 15290.1 | 9.49 | 294.3 |
| V9 | Prefill FlashComm1 | 1254.2 | 12298.1 | 9.81 | 336.0 |
| V10 | INT8 AllReduce | 1154.7 | 12270.3 | 9.76 | 333.3 |
| V11 | 精简预取 | 1139.6 | 12456.8 | 9.78 | 329.1 |
| V12 | 叠加 INT8 AllReduce | 1168.3 | 12298.8 | 9.55 | 329.8 |
| Exp 1 | 修复 HC Combine 加载，预热分词 | 999.58 | 10150.2 | 9.52 | 360.45 |
| Exp 2 | 修复跨实例输入透传 | 1006.75 | 10148.8 | 9.66 | 362.80 |
| Exp 6 | 异步任务队列、AscendC 融合、C++ 代理 | 953.45 | 9932.9 | 9.54 | 364.49 |
| Exp 7 | QSA 保护性切图，D 端扩展图覆盖 | 911.4 | 7276.8 | 9.54 | 418.18 |
| Exp 8 | 首 token 复用、P 端 FlashComm1 | 795.9 | 7024.3 | 10.03 | 424.20 |
| Exp 10 | INT8 ReduceScatter 和 AllGather | 762.5 | 6693.1 | 9.71 | 432.13 |
| Exp 11 | 共享专家在本地分片计算 | 730.7 | 6400.1 | 9.84 | 441.03 |
| Exp 12 | 提前在本地做 MoE TopK | 668.5 | 5826.0 | 9.90 | 470.56 |
| Exp 14 | Indexer 均衡切分，异步 MTP 退化 | 657.86 | 6557.9 | 9.72 | 277.30 |
| Exp 15b | 合并多模态嵌入，打包 MoE 元数据 | 682.1 | 6012.1 | 9.69 | 460.11 |
| Exp 16a | QSA 热路径导致 MTP 接受率骤降 | 745.8 | 6985.8 | 23.56 | 276.40 |
| Exp 16c | 修复 ViT 重复分片，MTP 同步仍异常 | 639.9 | 6916.0 | 9.69 | 271.58 |
| Exp 17 | 恢复 MTP 同步，QSA 通信前量化 | 636.0 | 5986.8 | 10.02 | 462.70 |
| Exp 18 | 14208 桶溢出，回退到 16384 | 637.6 | 8297.3 | 10.87 | 391.93 |
| Exp 19 | TextGatedResidual 拆分与融合 | 617.6 | 5985.2 | 10.09 | 458.11 |
| Exp 20 | 修复 PLE 卷积匹配，逐通道量化 | 605.6 | 5918.1 | 9.83 | 458.58 |
| Exp 21 | INT8 AllToAll 和归约 | 589.7 | 5794.8 | 9.66 | 464.19 |
| Exp 22 | GDN 投影准备和 NUMA 绑核 | 584.0 | 5726.4 | 9.90 | 470.80 |
| Exp 23 + 24 | 异步启动 ViT，减少前向前的同步 | 559.9 | 5446.2 | 9.86 | 486.42 |
| Exp 26 | 交替行分块和 GDN 量化 | 513.8 | 5067.3 | 9.79 | 498.72 |
| Exp 27 | 调整 QSA 分片通信 | 508.4 | 5026.1 | 9.87 | 507.03 |
| Exp 28 | HCCS 点对点直写 | 503.95 | 4989.0 | 9.89 | 514.13 |
| Exp 29 | 通信实验回退 | 533.1 | 5621.5 | — | 486.39 |
| Exp 30 | 图内 P2P 同步与 HTTP 流水 | 500.3 | 5094.0 | 9.87 | 505.26 |
| Exp 31 | GDN 并行前缀，专家轮转 | 492.9 | 5087.3 | 10.02 | 500.82 |
| Exp 33 | 并行渲染和投影融合 | 480.5 | 5080.4 | 10.14 | 499.11 |
| Exp 34 | 图内 MoE 归约与 GDN 量化 | 477.8 | 5121.5 | 9.56 | 504.32 |
| Exp 35 | JPEG 加速与 GDN 工作区复用 | 476.4 | 5086.9 | 9.74 | 502.37 |
| Exp 36 | 41 层 LPT 专家重排与 ViT 融合 | 458.3 | 4899.7 | 9.73 | 513.53 |
| Exp 37 | 增大传输块后回退 | 469.9 | 5048.7 | 9.72 | 505.59 |
| Exp 38 | GDN 图内执行和 MTP 仅写 KV | 454.4 | 4720.5 | 9.92 | 521.99 |
| Exp 42 | C++ 并行取图和 ASGI 快速路径 | 444.9 | 4726.0 | 9.97 | 515.37 |
| Exp 43 | 单请求 GDN 元数据、共享专家与路由合并 | 442.4 | 4675.4 | 9.71 | 520.44 |
| Exp 45 | FP32 路由、QSA MRoPE、流式取图 | 430.23 | 4675.73 | 9.78 | 523.42 |
| Exp 46 | TextGR INT8 归一化与 ViT BSND 试验 | 427.81 | 4682.25 | 9.65 | 521.13 |
| Exp 47 | 多项融合与通信调整，C1 回升 | 429.90 | 4684.10 | 9.69 | 516.38 |
| Exp 48 | 排查 ViT 布局、QSP 及取图并发 | 432.01 | 4695.40 | 10.05 | 523.24 |
| Exp 49 | ViT RoPE、16 路 HTTP，每路深度 1 | 431.68 | 4696.88 | 9.72 | 514.49 |
| Exp 50 | 静态 ViT 图试验，MTP 接受率下降，回退 | 445.89 | 4955.83 | 15.05 | 403.61 |
| Exp 51 | V2.13 异步下发，隔离图捕获工作区 | 426.05 | 4627.44 | 9.64 | 523.02 |
| Exp 52 | 尝试静态 QSA 图，未命中捕获条件 | 429.72 | 4619.17 | 9.66 | 522.37 |
| Exp 53 | 40 层 LPT v2 专家重排 | 425.68 | 4666.79 | 9.75 | 515.38 |
| Exp 54 | V2.14 GDN、QSA 输出投影 ND，启用 QSA 图后回退 | 429.67 | 4686.17 | 9.88 | 523.41 |
| 009 | V2.15 BF16、4 KiB 槽对齐、关闭独立 QSA 图 | 423.20 | 4091.70 | 9.82 | 536.85 |

Wave 系列见[主案例](../cases/2026-12-23-ascend-910b1-1p1d-multimodal-wave710.md)的连续对照。另有 Exp 3/3b 八卡合布，4/9 上下文并行中止，5 缺安全切图，16/16b 生成异常。13、15、25、32、39–41 和 44 主要是分片、打包、重叠、工作区或通信探针。W2 为 6 条预检，W7.6A 为微基准。它们均不补算完整阶段收益。

## 6. 发布配置开关核对

列出发布配置中 156 个自定义环境项的后缀（P 端 132 项，D 端 80 项，重合 56 项），略去公共及模型前缀、文件路径。1 表示配置开启，0 表示显式关闭，横线表示该端未指定。这里只核对配置，不表示路径实际命中。多个快路径可能互斥，需用运行日志和 trace 复核。

源码核对入口 · [代理](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/proxy/rsi_pd_proxy.cpp) · [取图与解码](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/platform/patch_mm_opt/rsi_http_fast.cpp) · [ViT](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/patch_rsi_vit_opt.py) · [本地专家](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/patch_rsi_moe_sp_fast.py) · [Q/O 分组](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/patch_rsi_qsa_preag_quant.py) · [HCCS 融合](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/rsi_ascendc_ops/op_kernel/rsi_p2p_hccs_kernel.asc) · [图外调度](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/rsi_ascendc_ops/op_kernel/rsi_w6_dispatch_ops.asc) · [采样与元数据](https://github.com/xiaonaiping114/qwen4-1p1d-ttft/blob/7b09df72c6fc993a3c44790bd5af5bf75e45b9f2/patches/worker/rsi_ascendc_ops/op_kernel/rsi_w7_ops.asc)

<details>
<summary>按 P、D 端核对开关和阈值</summary>

| 配置后缀 | P | D |
|---|---|---|
| `ASCENDC_FAST_TRITON` | 1 | 1 |
| `ASCENDC_FUSED_QAR_HC` | 0 | — |
| `ASCENDC_GDN_NORM` | 0 | 1 |
| `ASCENDC_HC_COMBINE` | 1 | 1 |
| `ASCENDC_MOE_MASK` | 1 | 1 |
| `ASCENDC_MROPE_QK` | 1 | 1 |
| `ASCENDC_PLE_CONV` | 1 | 1 |
| `ASCENDC_QSA_COMPRESS` | 1 | 1 |
| `ASCENDC_QSA_NORM_MROPE` | 1 | 1 |
| `ASCENDC_QSA_PACK` | 1 | 1 |
| `ASCENDC_SPLIT_QKV_ROPE` | 1 | 1 |
| `ASCENDC_STORE_QSA_ROWS` | 1 | 1 |
| `ASCENDC_TEXTGR` | 1 | 1 |
| `ASCENDC_TEXTGR_NZ` | 1 | 1 |
| `ASGI_EARLY_HTTP` | 1 | — |
| `ASYNC_MTP_MIN_TOKENS` | 1024 | — |
| `ASYNC_OP_DISPATCH` | 1 | 1 |
| `ASYNC_PREFILL_MTP` | 1 | — |
| `B64_PROMPT_IDS` | 1 | 1 |
| `CPP_DECODE_THREADS` | 16 | — |
| `CPP_HTTP_PIPE_DEPTH` | 1 | — |
| `CPP_HTTP_PREFETCH` | 1 | — |
| `CPP_HTTP_SOCKS` | 16 | — |
| `CPP_JPEG_DECODE` | 1 | — |
| `DECODE_P2P_AR_HC` | 0 | 1 |
| `DECODE_SKIP_GUARD` | — | 1 |
| `D_FAST_MROPE_INIT` | — | 1 |
| `D_FAST_POLL` | — | 1 |
| `ENABLE_ZERO_COPY` | 1 | — |
| `FAST_ASGI` | 1 | 1 |
| `FAST_ORJSON_RESPONSE` | 1 | 1 |
| `FUSE_HC_AG` | 1 | — |
| `FUSE_MOE_RS_HC` | 1 | — |
| `FUSE_RS_HC` | 1 | — |
| `GDN_ACLGRAPH_NATIVE` | 1 | — |
| `GDN_FAST_META` | 1 | 1 |
| `GDN_FUSED_OUT_QUANT` | 1 | — |
| `GDN_FUSED_PREFILL` | 1 | — |
| `GDN_META_REUSE` | 1 | 1 |
| `GDN_P3_FUSED_NORM_QUANT` | 1 | — |
| `GDN_PARALLEL_PREFIX` | 1 | — |
| `GDN_PP_MIN_TOKENS` | 4096 | — |
| `GDN_PP_SPLITS` | 3 | — |
| `GDN_W8A8` | 1 | — |
| `GDN_W8A8_MERGE_IN` | 1 | — |
| `GDN_W8A8_OUT` | 1 | — |
| `GDN_ZERO_ALLOC_WS` | 1 | — |
| `HC_COMBINE_OPT` | 1 | 1 |
| `HC_MIX_QUANT` | 0 | — |
| `INT8_FC1_AG_DYNAMIC` | 2 | — |
| `INT8_FC1_ASCENDC_QUANT` | 1 | — |
| `INT8_FC1_EP_RS` | 1 | — |
| `INT8_FC1_MIN_NUMEL` | 8388608 | — |
| `INT8_FC1_RS_MODE` | alltoall | — |
| `INT8_FLASHCOMM1` | 1 | — |
| `L39_ASYNC_MTP_AG` | 1 | — |
| `LM_HEAD_PREFETCH` | — | 1 |
| `LM_HEAD_PREFETCH_MAX_TOKENS` | — | 8 |
| `LM_HEAD_PREFETCH_MB` | — | 64 |
| `LM_HEAD_W8A8` | 0 | 1 |
| `MAMBA_SYNC_OPT` | 1 | 1 |
| `MERGED_SE_ROUTER` | 1 | 1 |
| `MERGED_SE_ROUTER_GEMM` | 1 | 1 |
| `MM_EMBED_MERGE_FAST` | 1 | — |
| `MM_HTTP_PIPELINE` | 1 | — |
| `MM_HTTP_PIPELINE_PARALLEL_SOCKS` | 2 | — |
| `MOE_LPT_PERM_FILE` | — | LPT-v2 |
| `MOE_PINGPONG_CHUNKS` | 0 | — |
| `MOE_ROUND_ROBIN_EP` | 0 | 1 |
| `MOE_SP_FAST` | 1 | — |
| `MOE_SP_PACK_MODE` | meta | — |
| `MTP_KV_STORE_ONLY` | 1 | — |
| `MTP_LM_HEAD_W8A8` | — | 1 |
| `MTP_LOCAL_ARGMAX` | — | 1 |
| `MTP_REPLICATE_FC` | — | 1 |
| `NUMA_BIND` | 1 | 1 |
| `OVERLAP_SE_DOWNPROJ` | 0 | — |
| `OVERLAP_SHARED_EXPERT` | 1 | — |
| `P2P_HCCS` | 1 | 1 |
| `P2P_HCCS_SLOT_MB` | 40 | 2 |
| `P2P_ZERO_COPY` | 0 | — |
| `PARALLEL_TOK` | 1 | 1 |
| `PD_SKIP_DECODE_MM` | 1 | 1 |
| `PREFILL_MTP_CACHE_ONLY` | 1 | — |
| `PREFILL_SP_LOCAL_MOE` | 1 | — |
| `PRE_FWD_MM_NO_PIN_ALLOC` | 1 | 0 |
| `PRE_FWD_OPT` | 1 | 1 |
| `PRE_FWD_UNION_NPU` | 1 | 0 |
| `PRE_FWD_VIT_PRELAUNCH` | 1 | 0 |
| `QSA_ASCENDC_SIGMOID_MUL` | 1 | 1 |
| `QSA_FUSED_QKV_NORM_ROPE` | 1 | 1 |
| `QSA_HOTPATH` | 0 | 0 |
| `QSA_INDEXER_DIRECT_PACK` | 1 | — |
| `QSA_INDEXER_P2P_I16` | 1 | — |
| `QSA_INDEXER_SP` | 1 | — |
| `QSA_INDEXER_ZIGZAG` | 1 | — |
| `QSA_INDEXER_ZIGZAG_BALANCED` | 1 | — |
| `QSA_NPUGRAPH` | 0 | — |
| `QSA_OPROJ_ND` | 1 | 1 |
| `QSA_OVERLAP_QKV_INDEXER` | 0 | — |
| `QSA_PACK_OPT` | 0 | 0 |
| `QSA_PREAG_QUANT` | 1 | — |
| `QSA_QSP_ALT_BLOCK` | 256 | — |
| `QSA_QSP_ASYNC_OVERLAP` | 0 | — |
| `QSA_QSP_INT8` | 1 | — |
| `QSA_QUERY_SP` | 1 | — |
| `QSA_SP_MIN_ROWS` | 1024 | — |
| `RAYON_TOK` | 1 | 1 |
| `REPLICATE_EMBED` | 1 | 1 |
| `REUSE_PREFILLED_TOKENS` | 1 | 1 |
| `SIDECAR_EARLY_REPLY` | 1 | — |
| `SIDECAR_RAW_SHM` | 1 | — |
| `SIDECAR_TV_JPEG` | 1 | — |
| `SKIP_SUPER_KERNEL_SCOPE` | 0 | — |
| `TARGET_LM_HEAD_NZ` | — | 1 |
| `TEXTGR_INT8_NORM` | 0 | 0 |
| `TOK_PREWARM` | 1 | 1 |
| `TOK_WORKERS` | 8 | 8 |
| `UPDATABLE_GRAPH_OPT` | 1 | 1 |
| `VIT_ADD_LN_FUSION` | 1 | — |
| `VIT_ASCENDC_ROPE_PAD` | 1 | — |
| `VIT_BSND_FA` | 1 | — |
| `VIT_CROSS_LAYER_LN` | 1 | — |
| `VIT_DP_SELECTIVE_LOAD` | 1 | — |
| `VIT_FAST_PATCHIFY` | 1 | — |
| `VIT_NO_CU_SEQLENS_SYNC` | 1 | — |
| `VIT_POS_CACHE` | 1 | — |
| `VIT_SKIP_UNCHANGED_UPDATE` | 1 | — |
| `W5_ASCENDC_ARGMAX` | 1 | 1 |
| `W5_ASCENDC_DRAFT_UPD` | 0 | 0 |
| `W5_ASCENDC_QSA_LEN` | 1 | 1 |
| `W5_ASCENDC_SLOT_MAP` | 0 | 0 |
| `W6_D_RENDER_FAST` | — | 1 |
| `W6_FUSED_DISPATCH` | 0 | 1 |
| `W7_ASCENDC_QSA_META` | — | 1 |
| `W7_DECODE_FUSED_SHARED_AR` | — | 1 |
| `W7_DECODE_QLEN1_GRAPH` | — | 1 |
| `W7_FUSE_L12_MOE_AR` | — | 1 |
| `W7_GBSA_META_CACHE` | — | 1 |
| `W7_HC_ADD_COMBINE` | 1 | — |
| `W7_MOE_P2P_SMALL_AR` | — | 1 |
| `W7_MOE_PRUNE_RATIO` | — | 0 |
| `W7_MTP_MIXER_P2P` | — | 1 |
| `W7_MTP_QSA_TOKEN_TOPK` | — | 0 |
| `W7_P2P_LOCAL_ARGMAX` | — | 1 |
| `W7_PAIR_QO_OVERLAP` | 1 | — |
| `W7_PIN_D_CORE` | — | 1 |
| `W7_PLE_P2P_AG` | 0 | — |
| `W7_PREFILL_MOE_TOPK` | 0 | — |
| `W7_QSA_PAIR_QO` | 1 | — |
| `W7_QSA_TOKEN_TOPK` | 508 | 0 |
| `W7_TARGET_P2P_GREEDY` | 1 | 1 |
| `W7_TEXTGR_UP_TNZ` | — | 1 |
| `W7_VIT_ZERO_CAT` | 1 | — |
| `W7_ZERO_QSA_TRANSPOSE` | 1 | 1 |
| `ZERO_GC` | 1 | 1 |

</details>
