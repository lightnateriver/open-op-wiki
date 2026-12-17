---
name: kb-lint
description: >-
  Use this skill when the user asks to lint, audit, clean up, or check open-op-wiki for
  broken links, orphan files, missing preconditions, conflicting optimization advice,
  or stale/deprecated framework tips.
---

# kb-lint — 知识库巡检与防腐化工作流

定期对 `open-op-wiki` 执行 **结构校验（脚本确定性检查）+ 语义巡检（LLM 审查冲突与过时）**，防止知识库随时间熵增腐化。

## 标准 4 步流程

### Step 1：运行确定性结构校验脚本
先执行：
```bash
python scripts/check_kb.py
```
检查并收集以下结构问题：
- 缺少必填 Frontmatter 字段或枚举值不合法；
- L1–L3 优化文档缺少「何时别用 / When NOT to use」章节；
- `index.md` 或 `cases/index.md` 存在死链；
- `playbooks/`、`wiki/`、`cases/` 中存在未被索引的孤立文档；
- 超过 180 天未更新的非原理、非废弃条目（陈旧预警）。

### Step 2：检查 `raw/` 中未编译的积压素材
扫描 `raw/` 下除 `README.md` 外的 `.md` 文件，列出尚未标记 `compiled: true` 的文件，提醒用户是否需要执行 `kb-ingest`。

### Step 3：抽查语义质量与潜在冲突
重点审查结构校验通过但可能存在质量隐患的条目：
1. **无前提结论**：是否有文档写了“提升 xx%”却没写硬件、框架版本或负载前提？
2. **跨文档矛盾**：同一优化主题在不同文档（或 `cases/` 与 `wiki/` 之间）是否给出相反建议且未写明条件分界？
3. **过时技术**：是否有针对老版本框架的手工调优技巧现已默认内置或被更优方案替代？若是，建议将 `status` 改为 `deprecated` 并注明替代方案。
4. **单篇过长 / 索引膨胀**：是否有单篇 `wiki/` 超过 ~250 行需要拆分，或总文档数接近 120 篇需要拆出二级 `index.md`？

### Step 4：输出巡检报告并按需修复
1. 向用户输出结构化巡检报告（按「必须修复 Error / 建议清理 Warning / 过时与冲突候选 / 未编译 raw 清单」分组）。
2. 若用户同意修复，完成修改后重新运行 `python scripts/check_kb.py` 确认 `0 errors`，并在 `log.md` 顶部追加一行 `[lint]` 记录。
