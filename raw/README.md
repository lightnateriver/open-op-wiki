# `raw/` — 原始素材投喂区

本目录遵循 **只增不改（Append-Only）** 原则，用于存放尚未编译或已编译的原始参考资料，作为 `wiki/` 与 `cases/` 的溯源依据。

## 放什么
- 论文转换后的 Markdown（建议先用 MinerU / Docling 转成保留公式与表格的 `.md`）
- 技术博客剪藏、GitHub Issue / PR 关键片段
- 原始压测输出日志、Profiler 指标摘要（不要放几十 MB 的原始 `.nsys-rep` / `.json` trace 二进制文件，只放提炼后的指标表或截图说明）
- 零散的调优聊天记录与草稿想法

## 命名规范
统一使用：`YYYY-MM-DD-<domain>-<short-slug>.md`
- 示例：`2026-12-08-inference-sglang-radix-cache-notes.md`
- 示例：`2026-12-08-data-dataloader-shm-oom-log.md`

## 编译状态约定
原始文件被 `kb-ingest` 提炼吸收后，**不要删除**（保留溯源），只需在文件顶部补一行注释或 Frontmatter 标记 `compiled: true` 及对应目标文档路径即可。
