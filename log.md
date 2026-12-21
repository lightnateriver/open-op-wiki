# 知识库变更日志（Changelog）

> 每次执行 `kb-harvest`、`kb-ingest`、`kb-lint` 或手动重大重构后，在顶部按倒序追加一行记录。

- **2026-12-21** `[ingest]` 增量完善 2 篇社区通用方法论（`seed`）与 2 棵 L0 排查树：在 `wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md` 与 `playbooks/inference-triage.md` 补充硬阈值离散聚类分叉机理、四维法医级精度验收协议（先标定未修改基线自跑底噪、零偏置与分层核查、优化版自跑稳定性）及生产/回归审计条件 A/B 选型分界；在 `wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md` 与 `playbooks/data-pipeline-triage.md` 补充多算子完工极差收敛与进程内算子级异步早发布削尾模式，并同步 `index.md`。
- **2026-12-17** `[ingest]` 新增 2 篇社区通用工程方法论（`seed`）并反哺 3 棵 L0 排查树：新增 L3 `wiki/inference/gpu-dynamic-shape-cuda-graph-and-sdpa-jit.md`（多形状 ViT 多批次 CUDA Graph 银行、stride 守卫、cuDNN v9 SDPA 首调 JIT 治理、`autocast` 重编译坑与变长 `<<<B, 512>>>` 精确 GPU UPGMA 聚类）与 L2 `wiki/system/cpu-arm64-cgroup-numa-pinning-and-shm-cache.md`（Linux 容器 `cpuset > cpu.max` CFS 限流封顶、8 位 PCI 域 NUMA 兼容解析、跨 venv ABI 自检 `/dev/shm` 缓存、GPU 256-LUT 卸载、`chunk_size >= 2 × batch_size` 预取对齐与防队列倒置）；同步更新 `playbooks/{host-os,data-pipeline,inference}-triage.md` 及双向互链。
- **2026-12-17** `[release]` 发布 `open-op-wiki` 社区开源基线（脱敏、无私有历史）：收录 4 份 L0 诊断决策树/升级 Runbook（推理、数据管线、Host CPU/内存/OS、Atlas A3 HDK 25.5.1）、8 张硬件约束档案（Ascend 910B/910C/950、NVIDIA RTX 5090/H100、Intel x86_64/Xeon 8378C/Iris Xe）、18 篇 L2–L3 优化与系统技术页（含多硬件适配矩阵与无收益边界）、18 篇 L4 实证消融与无收益复盘案例、6 份 `raw/` 脱敏证据摘要/登记，以及 `probes/` 全栈探测包与 `scripts/check_kb.py` / `scripts/query_kb.py` 零依赖自动化工具链。
