---
title: "扩散链路的容量边界、条件缓存与测量归因"
domain: inference
granularity: L2
accelerator: [gpu, npu]
chip: [5090, 910b, 910c, 950]
interconnect: [pcie, hccs]
bottleneck: [compute, comm, memory-cap, launch-bound]
model_arch: [diffusion, moe, vlm, audio]
hardware: "4/8x RTX 5090；4/8x Ascend 910B/910C/950 DT，具体子型号见正文"
stack: "CUDA侧 PyTorch 2.12.0+cu130 / Triton 3.7 / SageAttention 2.2；NPU侧 torch-npu 2.10–2.13 / CANN 9.1–9.3.0.P253"
os_env: "Linux；内核、容器与Host型号不作跨环境推断"
status: verified
updated: 2027-01-02
sources:
  - cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md
  - raw/2026-12-08-diffusion-evidence-register.json
  - cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md
  - cases/2026-12-09-ascend-910b3-dit-roofline-and-no-gain-attempts.md
  - cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md
  - cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md
  - cases/2026-12-11-ascend-measurement-profiling-and-no-gain.md
  - cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md
  - cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md
  - cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md
---

# 扩散链路的容量边界、条件缓存与测量归因

## 一句话结论

先确认**哪一个阶段产生了哪类活跃张量**，再选缓存、分片、暂存或allocator策略；组件更快、显存更少与完整请求更快是三个独立结论。下面的`verified`限定于逐项单变量/Profiler证据，不认证总案例中的联合配方。

## 适用前提（When to use）

- 多条件扩散/音视频推理，阶段包括媒体准备、视觉/文本、固定条件、迭代DiT、VAE和输出编码。
- 有真实rank调用计数/身份、请求排空快照、分配器高水位和时间采样；知道采样间隔及可能遗漏短峰。
- 先冻结权重、表、scheduler、codec、时长、输入尺寸/数量与实际步数。CLI20/50必须对应实际20/50次DiT，不把终点数21/51当执行数。

## 多硬件适配矩阵（Hardware Matrix）

| 芯片 | 已有证据 | 适用范围与No-Gain边界 |
|---|---|---|
| `5090` | 32GB容量下视觉SP前OOM现场；组件并行数值/单步诊断；同精度GEMM逐层检查 | 单图/五图与9张极端纵图不是同容量；局部打包/选型快而整步不足1%；重叠需额外峰值预算 |
| `910b` | 910B1共享FP16存储配对、910B3三VAE组件/VC组合、40组全形状压力矩阵 + **482B MoE DiT（115K T2VA & 135K 5 图 R2VA）流式常驻混排与双门禁实证** | B1/B2/B3标签必须独立；旧阶段清理下35项完成不认证新请求末清理策略；50步2K Veda单样本无稳定E2E收益、Spark同queue回退；910B3下须区分`TASK_QUEUE_ENABLE=2`静态池`lag=0`与动态回退/高速融合核`lag>=1`防`NPUWorkspaceAllocator` OOM，64 GiB 流式混排须按序列留足`HBM_RESERVE`（115K 留 `14 GiB` / 135K 留 `16 GiB`，压 `reserved<=52–53 GiB` 避 `NPUCachingAllocator` 整理停顿）；多参考图并行 FP32 VAE 编码后即时卸载至普通 CPU 内存（`4.62 s` 零常驻 HBM）；时间切片 `VAE8` 必用 HCCS `all_gather_into_tensor`（`2.16–2.52 s`）而非 `all_gather_object`（`8.46 s`）；扩散 Step 0 禁 INT8-PV（`-3.19/-4.99 dB`）；超`262,144` tokens触发UB回退（详见[NPU SP队列与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)）；CUDA算法结论不迁移 |
| `950` | 8×Ascend 950 DT（96 GiB，CANN `9.3.0.P253`）SP=8 随机权重 17 组 + **真实权重 24 格 × 8 路线（192 次）+ 120 组量化色彩审计** | **测量与实权分界**：① 随机权重下 Tiles VAE 跳过 NZ 提速 `10.34×`，但内置 H.264 `CRF=10` 压缩随机噪声致 RGB-PSNR 虚跌 `28.14 dB`（编码前 Latent 一致 `78.89 dB`）；② **实权证伪 4-bit 扩散**：随机权重 `MXFP4 UOS` `57.92 dB` 看似可行，实权泛化中全层及中段 40 层 FFN W4A4 均因偏糊/通过率不足退回纯 8-bit；③ **96 GiB 服务常驻**：关闭 DLO + 惰性将 `~26 GiB` 宽 `adaln_proj` 移至普通 CPU 内存规避宿主机锁页 OOM（`EL0004`），并将 AdaLN 缓存由 `256 MiB → 2 GiB` 消除多时间步 LRU 抖动（E2E `-33% ~ -34%`）；④ **色彩修复与跨框架 SSIM 边界**：非 BF16 须配末层 AdaLN W8A8 恢复对比度/饱和度；跨框架纯 BF16 1,000 层扩散 SSIM 下界约 `0.75`（原生 Omni vs 独立），不可误判为插件掉精 |

## 单变量与Profiler证据

### 1. SP前的视觉临时量不会由下游SP自动省掉

9张320×1280参考图被默认短边2048放大为2048×8192，视觉输入589824行。位置插值在序列split之前构造全量临时张量，单次申请约10.12GiB；冷首请求历史已清空其他GPU计算仍在此OOM，实际DiT0次。另一次重叠实验同输入也失败，但不同机器/快照不构成精确峰值A/B。不能称为VAE解码/上次请求缓存导致。

应先移动/分块这个阶段的计算或在明确业务边界内限制输入面积，而不是只调低DiT步数或声称开启SP8必然够用。当前结果只定位容量点，没有证明任何未测修复有效。1:4素材是引擎压力，不是接口合规样例。

### 2. 相同张量dtype也可能因底层累加策略而不同

视觉SP首版单图末输出relRMSE约0.04333，第一差异定位于不同M下FC2的BF16低精度累加截断；保持BF16输入/权重并在两侧关闭该截断后，单图/五图完整条件输出maxabs0。不能用只检查QKV或首层attention掩盖后续误差。

音频FP32卷积的TF32首版超过1e-4门槛；两侧关闭TF32后真实Encoder/Decoder输出及halo接缝误差约1e-6，通过原门槛。算法dtype与实际TensorCore累加模式要一起记录。完整视频/听音仍需另外验收。[案例G06–G08/F03](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)

### 3. 共享FP16存储首先是内存收益

910B1同机单图5秒20步、native-stream不变，单变量只变Linear存储：allocated40.137→31.121GiB，按原40.137GiB分母降低22.46%；E2E78.189→77.644s，按原78.189s仅0.697%且每组一条。146个Linear参数/缓冲字节9,694,132,608→4,847,686,016，其他Conv/Norm保留原精度；旧decoder约4.51GiB在两组都还存在，不能把它说成新泄露或混算旧放置版本。[案例G11](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)

CPU master、锁页副本是Host预算；H2D变快不保证进程PSS同步降低。不得把CUDA约4.52GiB/卡锁页代价标作GPU显存收益。

### 4. 96 GiB Serving AdaLN 缓存 LRU 抖动与末层 AdaLN 色彩衰减（Ascend 950 DT 实权单变量实证）
- **AdaLN 缓存容量下限（`256 MiB → 2 GiB`）**：多时间步条件任务（如 `I2VA` / `Ref2VA` 需同时缓存 3 组时间步调制表，实占 `~380–905 MiB`）在默认 `256 MiB` 上限下会每步触发 LRU 驱逐与重算；单变量扩容至 `2 GiB` 后，8 卡 950 DT 5s 单图 `Step1` E2E 由 `33.24 → 21.95 s`（`-34.0%`）、`I2VA` BF16 由 `48.47 → 32.35 s`（`-33.3%`）。
- **末层 AdaLN W8A8 色彩/对比度修复**：当 DiT 主干切为 W8A8 + 低比特 Attention 但 `final_layer` 仍读 BF16 表（其 `mean(1+scale) ≈ 0.15–0.19`）时，实权 7 组对照出现低饱和场景尾段 `L_std=0.972×`、黑位抬升 `+0.0076`、高光压低 `-0.0311` 的发灰发淡现象；单变量切为末层 W8A8 投影（`0 ms` 开销，`23.31 → 23.23 s`）后，尾段 `L_std` 恢复至 `1.037×`、`CIELAB C*` `1.058×`、黑位/高光回归 `-0.0052 / +0.0192` 且亮色对照无过冲。
- **高分辨率参考图面积放大效应**：在 `resize_mode=max` 下，将 5 张参考图从 `1344×768`（`1.03 MP`）换成 `2560×1440`（`3.69 MP`，像素 `3.57×`）后，同模型 `T2VA/I2VA` 耗时在 `±2%` 内不变，但 `Ref2VA-1img` 约慢 `+22%`、`Ref2VA-5img` 约慢 `1.9×–2.0×`，跨实验对比必须声明参考图原始分辨率。

## 何时别用与无收益场景（When NOT to use / No-Gain）

### 无明显收益场景

- **组件选型不能代替整网**：5090五图首层真实权重＋随机激活，FFN down3.903→3.387ms；真实完整DiT5850.175→5805.991ms，按原整步仅降低0.755%，另一个shape也不足1%，未证明稳定收益；1200项逐层bitwise通过不等于有意义的E2E收益。
- **消除不是关键路径的拷贝**：200次BF16补齐复制约84.521/113.464ms；移除后3200个真实Linear和完整预测一致，整步5746.128→5728.632ms、9519.139→9456.409ms，相对各原整步仅降低0.304%/0.659%，时间漂移存在。SwiGLU打包融合20步137.206→136.288s、212.326→210.421s，相对各原E2E也仅单样本不足1%；保留原路径，不宣称优化有效。
- **短音频并行**：同FP32策略5秒decode0.05536→0.04943s，小幅绝对节约；相对原TF32快路径0.04076s反慢。10/15秒组件与5秒的调用/halo摊销条件分界应保留，不能笼统“八卡更快”。
- **静态资源代理无收益**：Sage变体spill为0仍更慢、相同cubin无需重新GPU计时；CTA数、源代码更短、L2政策窗口不代替动态关键路径实测。
- **NPU稀疏/图模式的负载边界**：8×910B1、50步、2K、相同queue2的Laser177.50→Veda175.67s，只有一条后续请求，Refiner/解码不在Base attention加速范围，不能证明稳定整网收益。相同queue1 Spark在768P122.49→132.42s、2K186.19→193.71s反慢，未定位单一底层原因；不能与queue2或未预热首请求混算。历史实验只作反例，当前质量要求排除稀疏配方。[案例N17/F20](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)

### 负优化与副作用

- `empty_cache()`仅回收未用allocator缓存；已被活跃张量/请求引用持有的空间不会释放，更不能修复SP前的单次大申请。allocated/reserved与驱动显存分开，不凭驱动基线残留判泄露。
- 并发条件准备会同时持有两分支工作区；之后offload并不抹掉先前重叠高水位。该实现是**联合实验**，具体收益/额外峰值只留[案例G17/F04/F05](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)，不升格为通用性能规律；默认关闭。独立NCCL组仍可能因调度次序卡死，不以“分组了”替代collective依赖审核。
- 固定参考时间不意味着主DiT参考hidden恒定：实测50层attention/FFN gate皆非零。固定条件缓存和主DiT K/V缓存是条件A与B，不可互换。
- **Video VAE 解码强降 BF16 & 950 DT BF16 DLO 关闭 allgather**：在 950 DT 实权下将 Video VAE 降至 BF16 仅省 `-0.08 s` 却令 `vLat` 暴跌 `-1.24 dB`（已回滚）；在 8 卡 950 DT 50 层 BF16 常驻服务中叠加 `--enable-distributed-layerwise-offload --dlo-no-use-allgather` 会因 8 rank 各自锁页完整权重（`8 × ~38.5 GiB`）触发宿主机锁页池 OOM（`aclrtMallocHostWithCfg` `EL0004`），须改用关闭 DLO + 普通 CPU 内存惰性卸载宽 `adaln_proj`。
- **真实权重多模态扩散盲用全层/中段 4-bit W4A4**：虽在随机权重下 Latent PSNR 达 `57.92 dB`，但在真实权重多场景泛化评审中，全层 4-bit 直接触发主观明显发糊，即便仅中段 40 层 FFN W4A4（`2.41×`）在 36 格跨场景人工复核中仍因画质通过率不达标而整线回滚至纯 8-bit。
- **8 卡时间切片视频解码（`VAE8`）聚合路径与多参考并行编码卸载（910B3 482B MoE DiT 实测）**：① 250 帧 `540p` 视频并行解码后若用 `dist.all_gather_object` 经 CPU Pickle 聚合耗时 **`8.46 s`**，改为设备侧 HCCS `dist.all_gather_into_tensor` 后降至 **`2.16–2.52 s`**（降 `-70.2% ~ -74.5%`）；② 5 图参考 R2VA 中将静态参考图分散至多卡并行过 FP32 视频编码 VAE 后立即将权重卸载回普通 CPU 内存，编码仅 **`4.62 s`** 且零常驻 HBM（不挤占主 DiT 流式常驻预算）。
- **扩散 Step 0 启用 INT8-PV 精度回退（910B3 482B MoE DiT 实测）**：虽单步略降 `-0.53 s/step`，但相对 Step 0 保持 BF16 FA（`MIN_STEP=1`）令 `vLat` 暴跌 `-3.19 dB`（`32.88→29.69 dB`）、`aLat` 暴跌 `-4.99 dB`（`44.27→39.28 dB`）、`SSIM` 跌 `-0.0645`，须硬锁 `MIN_STEP=1`。

## 关键配置与落地要点

- 请求作用域缓存/实例级适配器复用原框架，异常路径释放和下一请求重算；不全局patch原生类。时间表资产缺失/指纹不符前置拒绝，不静默用错表/重新推理。
- 模型变体/权重/LoRA、时间序列/shift/步数和条件时间决定AdaLN表；prompt文字和参考数量本身不是表key。保持既有调度器和modulation接口，表模式物理不加载被替代参数；其完整收益/联合接入只留案例。
- 流式decoder应在原tile/overlap/因果范围内分工、RGB8/D2H/编码有界排空；不能把全局attention任意切成互不看见的小块。legacy/lightning/native-stream后端保留独立选择与回退；性能/精度及版本边界见案例G10。
- **静态权重缓存与图捕获分层边界（Ascend 910B/910C 实证）**：静态 NZ / 合并投影缓存与请求内条件缓存是不同生命周期对象——自定义合并权重缓存约占 **`5.39 GiB/逻辑设备`** 空间代价，offload 路径须在 H2D 恢复后持有租约、迁移前退休并把必要准备计入完整请求（92 个真实投影 API 全正不代表 23 个完整模型格全正，详见 [GEMM 三平台案例](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md)）；图捕获须分层独立验收 eager、50 层 capture 容量、首输入与完整轨迹（详见 [图与生命周期案例](../../cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md)），计时端点与重叠活动解释见 [Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)。

## 验证方式与观测指标（How to verify）

1. OOM：rank、阶段、shape、时间、失败申请量、allocated、reserved中未用量、驱动空余；没进入DiT就记0实际调用，非“完成1step”。
2. 逐阶段时间以wall或events明确边界；CPU/GPU同名annotation去重，重叠通信不重复累计。单步GPU空档不足1%的trace不支持“仅消除launch能快30%”。
3. 同shape预热后排空编码/哈希，检查模型与CPU master身份/加载计数、表切换数及allocated/PSS。首次触达/不同shape/新表增长与持续增长分开；短矩阵不证明长期无泄露。
4. 顺序保留失败和未执行记录；schema/脚本故障不算数值失败；技术、抽帧、人工口型/听音分列。一次正式请求不能冒充p50/p99。
5. 退出核对完整进程树、各卡计算PID、Host CPU master释放及驱动基线；外部任务存在时不作全机归零断言，不清理他人任务。
6. **区分编码前 Latent 对拍与有损视频封装（含确定性随机权重边界）**：在跨 VAE 后端切换（如 legacy → 内置 H.264 `CRF=10` 封装的 Tiles 后端）或采用确定性随机权重拉起新硬件基准时，高频随机噪声经 H.264 有损压缩后 `video_rgb` PSNR 可虚跌至 `~28 dB`（950 DT 实证编码前 Video/Audio Latent 与前一步完全逐位一致 `78.8939 / 70.7453 dB`）。跨后端数值验证必以编码前 `float64` Latent PSNR/CosSim 为第一口径；随机权重仅签核时延、显存与相对 BF16 数值一致度，感知画质与稀疏度上限必在真实权重就位后独立复核。
7. **色彩影调四指标 + 跨框架 BF16 蝴蝶效应基线**：仅看 `PSNR/SSIM` 易漏检量化发灰或误杀跨框架无损实现——实权验收应并列核算 **`CIELAB C*`、`HSV Sat`、亮度对比度 `L_std`（全片与尾 1/3 `Late`）与黑位/高光 `Δp02 / Δp98`**（区分首帧 `VAE` 偏移与尾段 `DiT` 衰减）；跨框架（如 vLLM-Omni vs Diffusers）即使同 `seed=42` 与同抽噪配方，纯 BF16 1–2 ULP 累加顺序差异经 1,000 层扩散放大后 10 组均值 `SSIM` 即可落至 `~0.75`（原生 Omni BF16 `0.751` vs 无损插件 `0.749`，色彩均 `0.996×–1.001×`），验收 Serving 插件无损性须以**同框架原生 BF16** 为第一对照基线（10 组均值 `0.803`，强约束 5s 达 `0.969 / 36.44 dB`）。

## 来源与关联

- [完整案例、四桶和数据来源](../../cases/2026-12-08-multimodal-diffusion-multihardware-ablation.md)：S06/S12/S14/R21–R25/R35/R46；以及 910B3/910C/950 DT 实证 [8×910B3 全链路消融](../../cases/2026-12-09-ascend-910b3-multimodal-dit-av-inference-ablation.md) · [8×910B3 482B MoE DiT 全栈优化复盘](../../cases/2027-01-02-ascend-910b3-482b-moe-dit-full-stack-opt.md) · [Ascend 三平台 W8A8 GEMM 边界](../../cases/2026-12-11-ascend-w8a8-gemm-three-platform-boundaries.md) · [Ascend 图捕获与异步生命周期验收](../../cases/2026-12-11-ascend-graph-layout-and-async-lifetime.md) · [8×Ascend 950 DT 多模态扩散 SP=8 消融复盘](../../cases/2026-12-23-ascend-950dt-multimodal-dit-sp8-ablation-and-mxfp8-attn.md) · [8×Ascend 950 DT 实权全栈优化与 192 组 Serving 复盘](../../cases/2026-12-28-ascend-950dt-realweight-dit-ascendc-attn-and-omni-serving.md)。
- [通信和分片输出](diffusion-packed-communication-and-sharded-output.md)；[NPU SP 队列限流与显存治理](npu-ascend-sp-quanta2a-comm-overlap-and-memory.md)；[Ascend 性能测量与工具边界](../system/npu-performance-measurement-and-evidence.md)；[Blackwell精度权衡](gpu-blackwell-precision-and-vlm-quant-tradeoffs.md)；[常驻语音解码与低余量 OOM 退避](resident-decoding-and-batch-stability.md)。
- [推理L0](../../playbooks/inference-triage.md)；[Host L0](../../playbooks/host-os-triage.md)；[5090硬件](../hardware/nvidia-5090.md)；[910B硬件](../hardware/ascend-910b.md)；[910C硬件](../hardware/ascend-910c.md)；[950硬件](../hardware/ascend-950.md)。
