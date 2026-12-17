---
title: "扩散模型packed通信对齐与分片输出"
domain: inference
granularity: L3
accelerator: [gpu, npu]
chip: [5090, 910b]
interconnect: [pcie, hccs]
bottleneck: [compute, comm, memory-cap, launch-bound]
model_arch: [diffusion, vlm, audio]
hardware: "4/8x RTX 5090；4/8x Ascend 910B，具体子型号见正文"
stack: "CUDA侧 PyTorch 2.12.0+cu130 / Triton 3.7 / SageAttention 2.2；NPU侧 torch-npu 2.10.0.post4 / CANN 9.1"
os_env: "Linux；内核、容器与Host型号不作跨环境推断"
status: verified
updated: 2026-12-09
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - raw/2026-12-08-diffusion-evidence-register.json
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md
---

# 扩散模型 packed 通信对齐与分片输出

## 一句话结论

8×5090的原生SP扩散链路中，**peer消息的字节对齐**和**聚合前完成行独立输出预测**是两个独立策略；应分别验证。前者有同机完整请求A/B，后者有真实形状合成输出头微基准；不将局部倍率扩成整网收益。

## 适用前提（When to use）

- 已确认通信为关键路径，知道真实packed数据/scale/头数/stride和每peer字节；默认BF16/其他后端不自动复用FP8协议。
- 输出头逐token可独立计算；保留全局位置/掩码、行归属、输出精度、padding裁剪和consumer顺序。跨行attention不能用同一交换律。
- 5090证据环境为PyTorch2.12/CUDA13、Sage2.2、NCCL2.29.7、8卡SP8/PHAA2。更多硬件须独立验证。

## 多硬件适配矩阵（Hardware Matrix）

| 芯片 | 实现/状态 | 已测范围与边界 |
|---|---|---|
| `5090` | peer字节Align16、局部FP32预测后聚合；`verified`限下文 | 同机T2VA5秒完整请求；输出头单/五图六形状微基准；TP小块量化归约、CTA/stream调优反例见下文 |
| `910b` | 5090 CUDA FP8 wire 迁移为 `hypothesis`；910B3 HCCS 原生 QuantA2A 方案另见 [NPU SP 量化通信页](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)（`verified`） | 未验证同一FP8 wire ABI或SAP消融，不把CUDA收益套给NPU；910B3 HCCS 实证 Scale 尾部打包砍 2,000 次小 A2A + `(2,3,2)` 三段流水有效，而 `O` 输出 INT8 压缩仅省 `-0.025 s`（非线速瓶颈） |

## 验证过的机制与显式分母

### 1. 传输字节补齐，不改变模型token

T2VA5秒每peer QKV包5,648,940字节，I2VA5秒5,944,752字节；后者已为16倍数。对前者在wire尾部加padding并按原长度还原，元数据/有效FP8字节不变。不是让attention额外计算token。

同机同常驻模型单变量：T2VA5秒inference **41.590→32.187s**，相对关闭时41.590s降低**22.61%**；DiT **33.330→25.145s**，相对关闭时33.330s降低**24.56%**。独立12项历史矩阵跨节点，不能把全部差异归功此开关。

20步每rank4000次FP8 transport，未对齐项2000次padding、额外128000字节；已对齐shape计数0是正常。开启推荐组合时检查实际计数；关闭保持旧协议。同一token下字节对齐收益不保证所有消息尺寸/协议均同样存在。

### 2. 局部分片预测后聚合

原路径：`gather(hidden[D]) → 对每行做FP32预测[Dout]`。
候选：`本地行FP32预测[Dout] → gather(prediction[Dout])`。

8卡、同packed形状、随机权重/输入、3预热/12正式：单图5秒输出阶段**47.661→2.900ms**，其原输出阶段47.661ms与候选之比为**16.435×**；五图15秒**165.321→9.518ms**，其原输出阶段165.321ms与候选之比为**17.370×**。六档maxabs最高1.1683e-5；分块GEMM不宣称逐位。只是每次DiT末尾的输出阶段，不是完整DiT或视频倍率。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景

- 原消息已经对齐时，新增padding0不应被解释为失效；原12项中T10/I5/R单图10/R五图5属此类。
- 8×5090五图5/10秒同shapePHAA，normal→high priority **89.402→89.279ms、151.063→150.800ms**，分别以原normal为分母仅降低0.138%/0.174%，16份输出相同，未证明稳定收益。
- NCCL MAX CTA是上限，实测MAX4/8/16/32在若干shape实际都grid4；只看环境值不能认定执行8/16/32 CTA。CTA/协议/buffer扫描没有稳定全链路收益。[案例N05/N06](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)

### 负优化与副作用

- 条件A“大包SP字节对齐”和条件B“TP数值归约”必须分开，后者还涉及量化/求和/布局调度；不能概括“量化通信都快/都慢”。前述TP/CP拓扑属于联合实验，其数值、性能和小collective副作用仅保留在[案例F01](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)
- 更换PHAA块数时首块量化/交换一致不足证明完整DiT；实验中其他块数完整预测未过门槛，差异首发未定位，故保留原PHAA2。不能以组件正确性替代深层/回程验收。
- CE-send首形状240秒超时，根因未定位，后续shape未执行；保留失败，不自动重试或记0ms。

## 关键配置与回退

- 对齐选项只在已经启用的CUDA FP8传输分支生效，基线未开启FP8时不改变主路。需保留独立 FP8 wire 16 字节对齐开关（可显式置 `0` 关闭并回退至旧协议）；生产启动预设与显式覆盖优先级必须测试。
- 不为该优化引入第二套调度/decoder/cache，复用原SP组/PHAA注册器；SAP独立于传输精度配置。
- 稀疏、FP4/Sage3、改变V量化范围均是另一个数值配方，本条不包含它们。

## 验证方式与观测指标（How to verify）

1. peer有效字节、scale、尾padding、各rank顺序/重建oracle；bad stride、尾块和不等头数必须覆盖。
2. 主请求按实际DiT数、FP8调用/padding计数、shape与expected核对；分别报单组件、最慢rank DiT与服务inference/HTTP。
3. 全量数字/顺序验证后才测性能；Profiler核对真实NCCL grid/协议与重叠，累计kernel时长不冒充墙钟。
4. 冷初始化与完整shape预热分开；外部作业进入后记录污染，不能挑空闲rank拼对照；完整音视频解码和人工动态/听音分开。

## 来源与关联

- [多模态扩散总案例及所有失败/分母](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)，证据S01/S03/S11/R26/R27/R41；以及 [8×910B3 全链路消融](../../cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md)。
- [容量与测量](diffusion-capacity-and-measurement.md)；[NPU SP 量化 All-to-All 流水](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)；[5090](../hardware/nvidia-5090.md)；[910B](../hardware/ascend-910b.md)。
