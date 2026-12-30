---
description: open-op-wiki 分类与落位约束：规定 L0-L4 粒度体系、异构硬件与 Host/OS 落位、新硬件档案卡接入流程、专项收割拆解与命名规范。
---

# 分类与落位约束（Placement & Taxonomy）

本规范定义：**任何新知识、专项调优成果、无收益反例或全新硬件进入 `open-op-wiki` 时，应该放在哪里、怎么拆解、如何命名。**

---

## 1. 优化粒度与全栈目录体系（L0–L4 + Hardware + Concept）

| 粒度 / 域 | 关注对象 | 落位目录 | 典型例子 |
| :--- | :--- | :--- | :--- |
| **L0** | 从症状出发，通过指标/Profiler 二分定性瓶颈 | `playbooks/` | `inference-triage.md`、`data-pipeline-triage.md`、`host-os-triage.md` |
| **L1** | 系统与架构级（粗粒度：链路拓扑、并行切分、数据布局） | `wiki/inference/` 或 `wiki/data-pipeline/` | PD 分离、TP/PP/EP 并行策略、WebDataset/Parquet 分片布局 |
| **L2** | 框架与执行调度级（中粒度：批调度、图捕获、并发预取） | `wiki/inference/` 或 `wiki/data-pipeline/` | Chunked Prefill、CUDA/ACL Graph、DataLoader 并发、Ray Data |
| **L3** | 算子、量化与底层实现级（细粒度：Kernel、精度、零拷贝） | `wiki/inference/` 或 `wiki/data-pipeline/` | FP4/FP8/INT8 量化、FlashAttention、Arrow/mmap 零拷贝、All2All 通信 |
| **L4** | 绑定具体模型架构 + 芯片/互联 + 框架版本 + 真实负载的实证/消融/无收益复盘 | `cases/` | 某模型 2 天多步消融调优、某芯片 `no-gain` 反例、多卡 `/dev/shm` OOM |
| **Hardware** | 各芯片与 Host CPU 平台的硬约束档案（精度/显存/互联/图机制/工具） | `wiki/hardware/` | `ascend-910b.md`、`nvidia-5090.md`、`nvidia-h100.md`、`cpu-arm64-kunpeng.md` |
| **System** | Host CPU / 内存与 NUMA / OS 内核 / 网络存储 / Profiling 工具优化 | `wiki/system/` | `cpu-numa-pinning.md`、`mem-allocator-jemalloc.md`、`os-cgroup-throttling.md` |
| **Concept** | 跨硬件、跨框架不变的底层物理与数学原理 | `wiki/concepts/` | Roofline 与算术强度、Prefill vs Decode 带宽墙、排队论与尾延迟 |

---

## 2. 异构硬件与 Host/OS 的落位铁律（拒绝按芯片复制目录）

1. **绝不按芯片型号建重复目录树**（禁止建 `wiki/910b/...`、`wiki/h100/...`）：
   - 跨硬件通用优化（如量化、Graph Capture、并行策略、Chunked Prefill、DataLoader）统一在 `wiki/inference/` 或 `wiki/data-pipeline/` 维护 **1 篇主文档**，在文内用 **「多硬件差异与适配矩阵」** 记录各芯片的开关、拐点与无收益边界。
2. **纯单一平台深度专有优化**：不单开子目录，直接用**平台前缀**落位到对应目录：
   - 昇腾专属：`wiki/inference/npu-*.md`、`wiki/system/npu-*.md`
   - NVIDIA 专属：`wiki/inference/gpu-*.md`、`wiki/system/gpu-*.md`
   - Host CPU / 内存 / OS 专属：`wiki/system/cpu-*.md`、`wiki/system/mem-*.md`、`wiki/system/os-*.md`

---

## 3. 新硬件接入流程（遇到不在现有 `wiki/hardware/` 列表中的硬件时）

当新任务涉及**当前 `wiki/hardware/` 尚未收录的芯片或 CPU 平台**（例如 `B200`、`MI300X`、`910D`、国产其他加速卡，或 `Kunpeng 920`、`EPYC` 等 Host 平台）时，按以下 5 步自动扩展，**无需修改任何脚本白名单**（`scripts/check_kb.py` 仅校验 `chip` 标签格式为小写字母/数字/短横线）：

1. **先查重并确定标准化 `chip` 标签**：
   - 先跑 `python scripts/query_kb.py --domain hardware` 并核对 `index.md` 的「硬件约束档案」表，确认是否已有同义或同代宿主卡可复用/合并（禁止同时造 `ascend910b` 和 `910b`，或为同宿主重复建泛化卡与具体型号卡）；
   - 新标签统一采用简短小写 `kebab-case`（如 `b200`、`mi300x`、`910d`、`kunpeng`、`epyc`）。
2. **按 `templates/hardware.md` 新建硬件档案卡**：
   - 加速卡命名：`wiki/hardware/<vendor>-<chip>.md`（如 `nvidia-b200.md`、`amd-mi300x.md`、`ascend-910d.md`）；
   - Host CPU 平台命名：`wiki/hardware/cpu-<arch>-<chip>.md`（如 `cpu-arm64-kunpeng.md`、`cpu-x86-epyc.md`）；
   - **Schema 与防幻觉铁律**：硬件档案卡与具体模型无关，**禁止填写 `model_arch` 字段**（`check_kb.py` 强制校验）；只写本次实测或权威确认的约束（精度、显存、互联、图机制、Profiling 工具），未知项标明待测，**严禁靠记忆编造算力/带宽数字**；初始标 `status: seed` 或 `hypothesis`，实证充分后升 `verified`。
3. **同步登记到 `index.md` 与 `log.md`**：
   - 在 `index.md` 的「硬件约束档案」表格追加一行链接与核心定位，并在 `log.md` 记录本次新增硬件卡。
4. **反哺相关通用 `wiki/` 技术页与 `probes/`**：
   - 在本次实验涉及的通用 `wiki/` 技术页的「多硬件差异与适配矩阵」中补充该新芯片的实测行（含有效收益或 `no-gain` 边界）并链接到 `cases/`；
   - 若新硬件引入了全新的探测/Profiling 工具链（如 AMD `rocm-smi`/`rocprof`），按需补充到 `probes/env-topology.sh` 与 `probes/inference-profile-checklist.md`。
5. **运行校验**：执行 `python scripts/check_kb.py` 确认 `0 errors`（无孤立硬件卡、标签合法）。

---

## 4. 专项优化（1–2 天多优化项）的拆解与过滤规则

配合 `kb-harvest` 使用，严禁把多天改动糊成流水账，也严禁把业务杂项写进 `wiki/`：

1. **主线端到端沉淀 → 1 篇多步消融案例（`cases/YYYY-MM-DD-<slug>.md`）**：记录 `Baseline → Step 1..N → Final` 及全部「无收益 / 失败回滚」尝试。
2. **可复用规律提炼 → 0~N 条通用技术增量（归并进 `wiki/` 与 `playbooks/`）**：仅限具备单变量或 Profiler 实证、可跨项目复用的规律。
3. **噪音与业务专有项 → 明确丢弃**：纯业务 bugfix、一次性胶水脚本、无对照猜测改动不入库。

---

## 5. 「用了知识库但无收益 / 负优化」的反哺落位规则

1. **必写处 A — 对应 `wiki/` 技术页**：在「何时别用与无收益场景」和「多硬件差异与适配矩阵」同步补写该芯片/模型架构下的无收益边界 + 根因 + 案例链接；
2. **必写处 B — `cases/`**：单独验证建独立卡片标 `outcome: no-gain`（或 `failed`/`reverted`），多步调优则写入该专项案例的「尝试但无收益 / 失败回滚记录」表；
3. **选写处 C — `playbooks/`**：若源于瓶颈或 Host/OS 误判，补一条到对应 L0 Playbook 的「常见误判清单」。

---

## 6. 合并 vs 新建、命名与扩容规范

- **优先合并**：对已有技术的新硬件适配、新版本变化、新无收益边界或冲突修正，一律优先增量合并到旧文档（严禁删改他轮既有有效边界与 `sources`，多硬件矩阵同芯片行就地合并）；单篇超过 ~250 行再拆分。
- **路由层级边界**：根 `index.md` 只登记 L0 入口、硬件档案卡与 `wiki/` 主题页，**禁止直接链接单篇 `cases/20*.md`**（所有 L4 案例统一由 `cases/index.md` 收纳，受 `check_kb.py` 强制校验）。
- **文件名规范**：全英文小写 `kebab-case`，禁止空格/中文/大写；`raw/` 与 `cases/` 加 `YYYY-MM-DD-` 前缀，`wiki/` 与 `playbooks/` 不加日期前缀。
- **规模扩容**：文档总量接近 **120 篇** 时，为 `wiki/inference/`、`wiki/data-pipeline/`、`wiki/system/` 拆出二级 `index.md`（`scripts/check_kb.py` 原生支持递归校验）。
