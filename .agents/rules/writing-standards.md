---
description: open-op-wiki 写作与质量约束：规定全栈 Frontmatter Schema、多硬件/跨OS防误套与防伪归因规范、无收益反例标准及脱敏红线。
---

# 写作与质量约束（Writing Standards）

本规范确保 `open-op-wiki` 的每一篇文档都对**人类复盘**和**AI Agent 精准推理**同样友好，避免跨硬件盲套、精装伪归因或信息腐化。

---

## 1. 强制 YAML Frontmatter Schema

`playbooks/`、`wiki/`、`cases/` 下每篇受管文档（除 `index.md`、`README.md`）顶部**必须**包含合法 YAML Frontmatter（受 `scripts/check_kb.py` 强制校验）：

| 字段 | 是否必填 | 合法值 / 格式 | 说明 |
| :--- | :--- | :--- | :--- |
| `title` | 必填 | 字符串 | 清晰中文或中英标题 |
| `domain` | 必填 | `concepts` \| `inference` \| `data-pipeline` \| `system` \| `hardware` | 所属知识域 |
| `granularity` | 必填 | `L0` \| `L1` \| `L2` \| `L3` \| `L4` \| `concept` \| `hardware` | 所属优化粒度 |
| `accelerator` | 建议必填 | 单值或数组：`gpu`, `npu`, `cpu`, `any` | 适用的加速器/计算大类 |
| `chip` | 建议必填 | 单值或数组，标准化小写 `kebab-case`（如 `910b`, `910c`, `950`, `5090`, `h100`, `x86`, `arm64`, `kunpeng`, `any`；新硬件可直接按小写规范新增） | 用于 `query_kb.py --chip` 精确筛卡 |
| `interconnect` | 建议必填 | 单值或数组：`single-card`, `pcie`, `nvlink`, `hccs`, `roce`, `ib`, `numa`, `any` | 决定多卡通信与 NUMA 访存边界 |
| `bottleneck` | 建议必填 | 数组：`compute`, `memory-bw`, `cpu-bound`, `io-bound`, `comm`, `memory-cap`, `launch-bound`, `numa-remote`, `os-sched` | 针对的主导瓶颈类型 |
| `model_arch` | 推理/数据建议必填；**`wiki/hardware/` 禁止填写** | 单值或数组：`dense`, `moe`, `vlm`, `diffusion`, `audio`, `data-only`, `any` | 适用的模型架构/数据形态（硬件卡受 `check_kb.py` 强制禁用） |
| `hardware` | L1–L4 必填 | 字符串（如 `"8x 910B3 (64G, HCCS) + 2x Kunpeng"`） | 给人看的具体硬件规格细节 |
| `stack` | L1–L4 必填 | 字符串（如 `"vLLM-Ascend 0.x + CANN 8.x"` 或 `"vLLM 0.x + CUDA 12.x"`） | 适用的框架与底层驱动/工具链版本 |
| `os_env` | 偏 OS/CPU/内存优化必填 | 字符串（如 `"Linux 5.15 / EulerOS / cgroup v2 / 64KB page"`） | 适用的内核、发行版或容器环境 |
| `status` | 必填 | `verified` \| `seed` \| `hypothesis` \| `deprecated` | 可信度与生命周期状态 |
| `updated` | 必填 | `YYYY-MM-DD` | 最近一次实质更新日期 |
| `outcome` | **仅 `cases/` 必填** | `success` \| `partial` \| `no-gain` \| `failed` \| `reverted` | 案例最终结果（`no-gain` / `failed` / `reverted` 同等宝贵） |
| `workload` | `cases/` 建议必填 | 字符串 | 脱敏后的模型架构/参数量、序列长度、并发或数据规模 |
| `tags` | 可选 | 字符串数组 | 辅助标签 |
| `sources` | `verified` L1–L3 必填（或正文含 `cases/`/`raw/` 链接） | 数组 | 溯源依据（防精装幻觉） |

---

## 2. 模板与必写章节

新建文档时**必须**参照 `templates/` 对应模板：
- 原理类 → `templates/concept.md`
- 硬件档案卡（含新接入硬件） → `templates/hardware.md`
- L1–L3 优化技术类 → `templates/technique.md`
- L0 诊断决策树 → `templates/playbook.md`
- L4 单项案例 / 多步消融调优 / 无收益复盘 → `templates/case.md`

### L1–L3 优化技术文档必写块
1. **一句话结论**（附硬件/负载前提）；
2. **适用前提（When to use）**；
3. **多硬件差异与适配矩阵（Hardware Matrix）**（按需区分 NVIDIA GPU、Ascend NPU 及 Host CPU/OS 差异；**同一芯片已有行时必须就地合并补充，禁止追加重复行**）；
4. **何时别用与无收益场景（When NOT to use / No-Gain）**（**强制校验**，区分「无明显收益场景」与「负优化与副作用」）；
5. **验证方式与观测指标（How to verify）**。

---

## 3. 跨硬件 / 跨 CPU / 跨 OS 迁移防误套铁律

- **禁止跨硬件直接照搬 `verified`**：仅在 A 硬件（如 H100/x86）实证通过的优化，迁移到 B 硬件（如 910B/ARM64 或 5090 PCIe）时，**必须自动视为 `hypothesis`**，先对照 `wiki/hardware/<chip>.md` 核查 **原生精度、显存容量、互联拓扑、图捕获机制、OS/页大小/NUMA** 差异；
- **新硬件档案卡禁止编造规格**：新建 `wiki/hardware/<vendor>-<chip>.md` 时，未经过实测或权威资料确认的硬件参数必须标注待测，绝不凭猜测填具体 TFLOPS 或带宽数字。

---

## 4. 无收益 / 负优化反例的写作标准

记录「试了某项优化但在某模型/硬件上没提升」时，**禁止只写一句“没用”**，必须写全 4 要素：
1. **完整场景画像**：`chip` / `interconnect` / `os_env`、`model_arch`、参数量级、序列长度/样本大小、并发/Batch、框架版本；
2. **尝试了什么**：具体参数或代码策略；
3. **同口径实测对比**：具体指标变化幅度（如 `TPOT 18.2ms → 18.0ms，±1% 噪声内`）；
4. **为什么没带来收益（根因）**：例如「5090 纯 PCIe 下 TP 通信开销吞噬了计算并行收益」「短序列下瓶颈在 Python Launch / AICPU 同步而非 KV 访存」「ARM64 64KB 页放大了内存碎片」。

---

## 5. 防「精装伪归因」、脱敏与冲突治理红线

1. **严防伪归因**：只有**单变量控制**或**直接 Profiler 证据**才能在 `wiki/` 标 `status: verified`，且受 `scripts/check_kb.py` 强制校验溯源链接；未单独拆测的联合改动只能留在 `cases/` 并标 `联合改动`。
2. **严格脱敏**：严禁向仓库任何目录写入 API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；模型与负载一律泛化描述。
3. **成组指标与篇幅控制**：推理看「延迟 + 吞吐 + 显存 + 精度」，数据管线看「`data_time` P50/P99 + CPU + 内存/`/dev/shm` + 多卡扩展」，Host/OS 看「延迟尾抖 + 带宽 + 资源水位」；单篇 `wiki/` 建议 **60–220 行**，防 Context Rot。
4. **增量合并、显式分母、冲突消解与过时淘汰**：修改既有文档前必须**全文通读**，严禁删除或覆写其他轮次已验证的场景边界与 `sources`；所有增减幅百分比必须显式标注对比基准分母；矛盾结论必须拆清硬件/版本/负载的「条件 A vs 条件 B」场景分界共存；过期技巧改 `status: deprecated` 并在顶部注明原因与替代链接，保留文件防重踩坑。
