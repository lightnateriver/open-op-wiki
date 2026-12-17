# open-op-wiki — 异构多硬件推理、数据管线与系统性能优化知识库（社区版）

这是一个基于 **LLM Wiki（编译型知识库）** 与 **CoALA 记忆分层（Semantic + Episodic + Procedural）** 搭建的开源社区工程优化知识库，全栈覆盖：
- **异构加速卡**：Ascend NPU（`910b` / `910c` / `950`）、NVIDIA GPU（`5090` / `h100`）及未来按规范自动接入的任意新硬件；
- **Host 与操作系统层**：x86_64 / ARM64（鲲鹏等）CPU、NUMA、内存分配器与页大小、Linux 内核/IO/网络与容器 cgroup；
- **业务优化域**：模型推理优化、数据管线优化、系统与底层性能调优。

核心进化闭环：**全栈统一采基线（`probes/`）→ 硬件卡 + 条件筛选查库（`query_kb.py`）→ 验证调优 → 隔离 worktree 推 `harvest/*` 分支（正向 + 无收益 + 新硬件）→ 审阅归并进 `main` + CI 门禁防腐化。**

## 目录总览

```text
open-op-wiki/
├── AGENTS.md                 # Agent 总契约（读写红线、跨硬件降级、新硬件接入与 Push 规则）
├── CLAUDE.md                 # Claude Code 转发入口
├── .github/workflows/lint.yml# GitHub Actions CI（push/PR 自动跑 check_kb.py）
├── .agents/
│   ├── rules/                # 落位分类与新硬件接入规则 & 写作、防伪归因与脱敏规范
│   └── skills/               # kb-harvest / kb-ingest / kb-lint / kb-query
├── index.md                  # 总路由表（L0 入口 + 硬件档案表 + L1-L3 路由）
├── log.md                    # 知识库变更日志
├── raw/                      # 原始素材与交接草稿投喂区（只增不改）
├── playbooks/                # L0 诊断决策树（推理 / 数据管线 / Host CPU-内存-OS）
├── wiki/
│   ├── hardware/             # 各芯片与 CPU 约束档案卡（支持任意新硬件零改脚本接入）
│   ├── concepts/             # 跨硬件、跨框架底层硬原理
│   ├── inference/            # 推理优化（通用主题+多硬件矩阵，单平台用 npu-*/gpu-* 前缀）
│   ├── data-pipeline/        # 数据管线优化
│   └── system/               # Host CPU / 内存 / OS 内核 / Profiling（cpu-*/mem-*/os-*）
├── cases/                    # L4 单项实证、多步消融与无收益/回滚复盘卡片
├── probes/                   # GPU + NPU + Host CPU/NUMA/OS 全栈统一探测包
├── templates/                # 5 类标准模板（含 templates/hardware.md）
├── scripts/
│   ├── check_kb.py           # 零依赖结构、Schema、路由层级、冲突标记与 verified 溯源门禁校验
│   └── query_kb.py           # 零依赖全栈条件筛选 CLI（按芯片/架构/瓶颈/结果过滤）
```

---

## 协作闭环与标准 Prompt（v1.1 两段式分支工作流）

> **核心协作约定**：多会话并行优化时，**收割会话一律只基于最新 `origin/main` 在独立临时 worktree 整理并推送到 `harvest/YYYY-MM-DD-<slug>` 分支（严禁直推 `main` 或抢占主本地克隆 HEAD）**，再由审阅会话统一核查规范、消除存量冲突与合并同类项后合入 `main`。

### 1. 万能收割 Prompt（发给「已完成优化的会话」）

```text
我们这轮优化任务已经完成了。现在请你把本轮的全部优化经验总结整理并推送到开源知识库 `https://github.com/lightnateriver/open-op-wiki` 的新分支 `harvest/YYYY-MM-DD-<slug>`（禁止直推 `main`）。

请严格按以下要求执行：
1. **隔离工作区 & 拉最新基线**：先对本机已有 `open-op-wiki` 克隆执行 `git fetch origin main`，再基于最新 `origin/main` 创建一个独立临时 worktree（位于系统临时目录，不要直接切主仓库分支、也不要建在业务仓库目录内）；若本机无克隆，则直接临时克隆到临时目录。推送完毕后顺手删除临时 worktree/目录。
2. **先读规范再查重**：改任何文件前，先读 `AGENTS.md`、`.agents/rules/placement-and-taxonomy.md`、`.agents/rules/writing-standards.md`、`.agents/skills/kb-harvest/SKILL.md`，再读 `index.md`、`cases/index.md` 及 `python scripts/query_kb.py --domain hardware` 查重。
3. **增量合并，严禁覆盖已有有效结论**：修改既有 `wiki/` 或 `playbooks/` 文档前必须**全文通读**；严禁删除或覆写其他轮次已验证的适用前提、场景边界与 `sources` 链接；若新实测与旧结论看似冲突，必须补写「场景分界（条件 A vs 条件 B）」共存，而不是删旧换新。
4. **全量 4 桶盘点 + 诚实归因 + 显式分母**：
   - 分成 4 桶：有效保留（Gain）、无收益（No-Gain，必须保留根因）、负优化/回滚（Failed/Reverted，写清副作用）、纯业务 bugfix 噪音（丢弃不入库）；
   - 逐项标明「单变量」「Profiler实证」或「联合改动」；未拆测的联合改动只留 `cases/`，禁止升格 `wiki/` 为 `verified`；
   - 所有加速比/降幅百分比必须显式写清对比基线与分母（如“相对 A 降低 X%，或相对 B 提升 Y%”），绝不编造未测数字。
5. **硬件卡与多硬件矩阵严格去重**：
   - 先查 `wiki/hardware/` 是否已有同芯片/同代宿主卡可复用或合并；确需新建时按 `templates/hardware.md` 建卡，**`wiki/hardware/` 禁止填写 `model_arch`**，规格只填实测/确认值；
   - 更新 `wiki/` 的「多硬件适配矩阵」时，**同一芯片已有行必须就地合并补充，禁止追加重复行**；同时同步补全 frontmatter 里的 `chip` 与 `sources`，相关约束放进对应小节。
6. **L0 决策树反哺 & 路由层级边界**：
   - 若涉及数据管线、推理或 Host/CPU/内存/cgroup/容器/PRoot 排查经验，同步反哺对应 `playbooks/`（特别是 `playbooks/host-os-triage.md`）；
   - 根 `index.md` 只登记硬件卡与 `wiki/` 主题页，**不要直接挂单篇 `cases/20*.md` 链接**（单篇案例只登记到 `cases/index.md`）。
7. **脱敏红线 + 校验通过后再推分支**：
   - 严禁写入 API Key/Token、内网 IP/域名、主机名、SSH 配置、私有绝对路径、内部项目代号、未公开数据样本或私有业务源码；
   - 同步更新 `index.md`、`cases/index.md`、`log.md`，跑通 `python scripts/check_kb.py`（必须 `0 errors`），自查 `git diff` 脱敏无误后提交并 push 到 `harvest/YYYY-MM-DD-<slug>`；
   - 最后给我一份精简汇报：分支名与 Commit Hash、基于哪个 `main` commit、新增/更新文件清单、新硬件卡（如有）、无收益与 L0 反哺摘要、以及被过滤的业务噪音。
```

### 2. 分支审阅与合入 Prompt（发给「审阅合入会话」）

```text
我提交了知识库收割分支：`harvest/YYYY-MM-DD-<slug>`。请在隔离 worktree 中（不要切换本地主克隆的 HEAD）拉取该分支并对照最新 `origin/main` 做合入前审查：
1. 检查是否符合仓库全部约束（脱敏、归因诚实、分母口径、硬件卡 schema、路由层级、`check_kb.py`）；
2. 检查新增/修改的优化点、硬件规格和结论是否与 `main` 存量文档冲突，或误删了既有边界与来源；
3. 检查是否有重复硬件卡、多硬件矩阵重复行、同类优化点可合并、或可同步反哺到 `playbooks/`（含 `host-os-triage.md`）与关联技术页的交叉引用；
先给我一份带优先级与具体收敛方案的审查报告，等我确认后再合并、校验并推送到 `main`。
```

---

## 日常常用命令速查

```bash
# 全栈多条件精确筛选（只输出紧凑指针表，防 Context Rot）
python scripts/query_kb.py --domain hardware          # 新建硬件卡前先查重
python scripts/query_kb.py --chip 910b --outcome no-gain
python scripts/query_kb.py --accel npu --bottleneck comm
python scripts/query_kb.py --chip 5090 --interconnect pcie
python scripts/query_kb.py --chip arm64 --domain system
python scripts/query_kb.py --chip 910c --arch moe --json

# 每次入库或巡检后运行确定性结构、Schema、路由与冲突标记校验
python scripts/check_kb.py

# 多会话并发后查看 / 清理残留临时 worktree
git worktree list
git worktree remove <worktree-path>
```
