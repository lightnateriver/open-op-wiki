---
description: open-op-wiki 核心约束入口：定义本知识库的作用、读写与脱敏铁律、异构多硬件与新硬件接入规范、多机协作及标准作业 Skill。
---

# open-op-wiki Agent 总契约（AGENTS.md）

## 1. 仓库定位与作用
`open-op-wiki` 是一个面向 **模型推理优化**、**数据管线优化** 与 **底层系统/CPU/内存/OS 性能调优** 的编译型开源社区知识库（LLM Wiki + CoALA 记忆分层），覆盖 **Ascend NPU（910B/910C/950）**、**NVIDIA GPU（5090/H100）**、**Host CPU（x86/ARM64）** 及未来持续接入的新硬件。

进化闭环：**统一口径采基线（`probes/`）→ 路由/条件查库 → 核对硬件档案卡验证调优 → 正向收益增强「适用前提」+ 无收益/负优化反哺「何时别用与无收益场景」+ 新硬件自动建卡扩展。**

## 2. Agent 操作铁律（不可违反）

1. **查库必先读路由或跑筛选**：先读 `index.md`（或跑 `python scripts/query_kb.py --chip ... --arch ... --outcome ...`），按需只打开 **1–3 篇**最相关文档与对应芯片的 `wiki/hardware/<vendor>-<chip>.md`，严禁全库通读防 Context Rot。
2. **跨硬件 / 跨 CPU / 跨 OS 自动降级**：引用本库结论前必须核对 `accelerator`、`chip`、`interconnect`、`os_env`、`model_arch`、`bottleneck` 与「何时别用与无收益场景」；**仅在 A 硬件/OS 验证的结论迁到 B 硬件/OS（如 H100→910B/5090、x86→ARM64）时，禁止直接当 `verified` 照搬，必须按 `hypothesis` 提示风险并先核对硬件档案卡**。
3. **遇到不在列表的新硬件，先查重再建卡扩展**：若任务涉及 `wiki/hardware/` 尚未收录的芯片或 CPU 平台，先跑 `python scripts/query_kb.py --domain hardware` 确认无可合并同代卡，再按 `.agents/rules/placement-and-taxonomy.md` 第 3 节新建 `wiki/hardware/<vendor>-<chip>.md`（或 `cpu-<arch>-<chip>.md`，**禁止填写 `model_arch` 字段**，**绝不编造硬件规格**）、登记到 `index.md` 并在相关技术页的「多硬件适配矩阵」补行。
4. **无收益与负优化同等入库，严防伪归因与分母失真**：参考知识库但**无提升（`no-gain`）或负优化（`failed`/`reverted`）**的尝试，必须反哺对应 `wiki/` 的「何时别用与无收益场景」与 `cases/`；未单独拆测的联合改动禁止标为 `wiki/` 里的 `verified` 通用规律（`check_kb.py` 强制校验 `verified` 溯源）；所有百分比/加速比必须显式写清对比基线与分母。
5. **增量合并不覆盖，优先归并去重，严守路由层级**：修改既有文档前必须**全文通读**，严禁删改其他轮次已验证的场景边界与 `sources`（看似冲突的结论写成「条件 A vs 条件 B」场景分界）；禁止建 `wiki/910b/`、`wiki/h100/` 这类按芯片复制目录；多硬件适配矩阵同一芯片已有行时就地合并补充，禁止追加重复行；根 `index.md` 禁止直接挂单篇 `cases/20*.md` 链接；专项收割时剔除纯业务 bugfix。
6. **脱敏红线**：严禁写入 API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；模型与负载一律泛化描述。
7. **多会话隔离、校验与两段式 Push 门禁**：并发收割或审阅前先 `git fetch origin main`，**基于最新 `origin/main` 在系统临时目录创建独立 `git worktree` 操作，绝不直接切换主本地克隆 `HEAD`，推送后及时清理临时 worktree**；写完必须同步 `index.md` / `cases/index.md` / `log.md`（及对应 `playbooks/`，含 `host-os-triage.md`）并跑通 `python scripts/check_kb.py`（`0 errors`）；**收割会话默认只推 `harvest/YYYY-MM-DD-<slug>` 分支（禁止未审直推 `main`）**，由审阅会话核查冲突与归并后再合入 `main`。

## 3. 详细约束与工作流目录（`.agents/`）

- **放哪里 / 新硬件接入 / 专项拆解与命名** → `.agents/rules/placement-and-taxonomy.md`
- **怎么写 / 全栈 Frontmatter / 跨硬件防误套 / 脱敏** → `.agents/rules/writing-standards.md`
- **专项优化后的成果收割、无收益反哺与按需 Push** → Skill `kb-harvest`（`.agents/skills/kb-harvest/SKILL.md`）
- **单篇素材/论文/笔记摄取编译** → Skill `kb-ingest`（`.agents/skills/kb-ingest/SKILL.md`）
- **定期巡检与去腐化** → Skill `kb-lint`（`.agents/skills/kb-lint/SKILL.md`）
- **按硬件/症状/粒度查库诊断** → Skill `kb-query`（`.agents/skills/kb-query/SKILL.md`）

## 4. 目录速查

| 路径 | 职责 | 粒度 |
| :--- | :--- | :--- |
| `raw/` | 原始论文 md、交接草稿、脱敏压测与 Profiler 摘要（只增不改） | 原始素材 |
| `playbooks/` | 推理 / 数据管线 / Host CPU-内存-OS 三大 L0 症状排查树 | **L0** 诊断入口 |
| `wiki/hardware/` | 各加速卡（910B/910C/950/5090/H100 及新卡）与 CPU 约束档案 | 硬件档案层 |
| `wiki/concepts/` | 跨硬件、跨框架不易过时的底层硬原理 | 原理层 |
| `wiki/inference/` | 推理优化技术（通用主题+多硬件矩阵，单平台用 `npu-*`/`gpu-*` 前缀） | **L1 / L2 / L3** |
| `wiki/data-pipeline/` | 数据管线优化（存储布局 / DataLoader并发 / 解码零拷贝） | **L1 / L2 / L3** |
| `wiki/system/` | Host CPU / 内存 NUMA / OS 内核 / 网络存储 / Profiling（`cpu-*`/`mem-*`/`os-*`） | **L1 / L2 / L3** |
| `cases/` | 单项实证、多步消融调优、无收益/回滚复盘卡片 | **L4** 实证案例 |
| `probes/` | GPU + NPU + Host CPU/内存/OS 全栈统一探测与基线采集工具 | 可执行工具 |
| `scripts/` | 零依赖结构校验（`check_kb.py`）与全栈条件筛选（`query_kb.py`） | 自动化脚本 |
| `templates/` | 5 类标准文档模板（含 `hardware.md` 新硬件档案卡模板） | 模板 |
