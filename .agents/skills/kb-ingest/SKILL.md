---
name: kb-ingest
description: >-
  Use this skill whenever the user wants to add, ingest, compile, or record new optimization
  knowledge into open-op-wiki—such as papers, blog posts, GitHub PRs, profiling summaries,
  benchmark results, or debugging postmortems for inference or data pipeline optimization.
---

# kb-ingest — 新素材摄取与编译入库工作流

将零散的原始资料或实战经验，按照 `open-op-wiki` 的编译型知识库（LLM Wiki）标准，提炼、归并、校验并入库。

## 执行前必读约束
动手修改文件前，确认已遵循：
- `.agents/rules/placement-and-taxonomy.md`（粒度分层、落位目录、合并 vs 新建）
- `.agents/rules/writing-standards.md`（Frontmatter Schema、必写章节、证据与冲突治理）

## 标准 6 步流程

### Step 1：归档原始素材到 `raw/`（若需要留痕）
- 如果用户提供了原始论文 md、博客片段、原始日志或长段调优记录，先原样保存一份到 `raw/YYYY-MM-DD-<domain>-<slug>.md`（只增不改）。
- 如果只是口头总结一条简短实证或明确无需存 `raw/`，可跳过本步并在目标文档 `sources` 中写清来源。

### Step 2：提取核心工程事实与前提
从素材中强制抽离以下信息；**若关键前提缺失，诚实标为待补充或 `status: hypothesis`，绝不编造数据**：
1. 所属领域（`inference` / `data-pipeline` / `concepts` / `system`）与粒度（`L0`–`L4` / `concept`）；
2. 主导瓶颈类型（`compute` / `memory-bw` / `cpu-bound` / `io-bound` / `comm` / `memory-cap` / `launch-bound`）；
3. 硬件、框架版本、负载前提；
4. 可量化的前后指标与副作用/反例（When NOT to use）；
5. 可信度状态：用户亲测有数据 → `verified`；仅论文/网文未自测 → `hypothesis`。

### Step 3：先读 `index.md` 查重，决定“合并”还是“新建”（含新硬件检查）
1. 读取根目录 `index.md`（案例类同时读 `cases/index.md`）。
2. **新硬件检查**：若素材涉及 `wiki/hardware/` 尚未收录的芯片或 CPU 平台，按 `.agents/rules/placement-and-taxonomy.md` 第 3 节与 `templates/hardware.md` 新建硬件档案卡并登记到 `index.md`（严禁编造未确认的硬件规格）。
3. 检查是否已存在同主题文档：
   - **已存在**：读取旧文档，将新证据、新硬件差异、新版本变化、新反例**直接融合进旧文档**；若存在结论冲突，显式写清硬件/版本分界，并更新 `updated` 日期。
   - **不存在**：按 `templates/` 中对应模板新建文件（文件名严格 `kebab-case`）。
4. **案例与通用知识联动**：如果这次入库是一次实证调优/无收益复盘（写入 `cases/YYYY-MM-DD-<slug>.md`），同步更新对应 `wiki/` 技术文档（含多硬件矩阵与「何时别用与无收益场景」）以及 `playbooks/` 中的症状分流表。

### Step 4：同步更新索引与溯源标记
1. 若新建了 `wiki/` 或 `playbooks/` 文档，在 `index.md` 对应粒度区块添加一行路由说明（含适用症状/边界与 `status`）；若修改了旧文档状态（如 `hypothesis` → `verified` 或 `deprecated`），同步更新 `index.md` 中的状态标记。
2. 若新建了 `cases/` 文档，在 `cases/index.md` 表格顶部（示例行之下，首次真实案例时可删掉示例行）新增一行完整记录。
3. 若 Step 1 写入了 `raw/` 文件，在该 `raw/` 文件顶部补一行：
   `<!-- compiled: true | targets: wiki/... , cases/... -->`

### Step 5：追加 `log.md`
在根目录 `log.md` 列表最顶部追加一行倒序变更记录：
`- **YYYY-MM-DD** \`[ingest]\` 简述新增/合并的文档与核心结论变化。`

### Step 6：运行结构校验并交付审阅
1. 运行校验脚本：
   ```bash
   python scripts/check_kb.py
   ```
   确保输出 `0 errors`；若有报错，立刻修复至通过。
2. 运行 `git status -s` 和 `git diff --stat`，向用户汇报：
   - 新增/更新了哪些文件、为什么放在该粒度；
   - 是否发现与旧文档的冲突以及如何处理的；
   - 是否需要直接 `git commit` & `git push`。
