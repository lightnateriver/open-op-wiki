---
name: kb-query
description: >-
  Use this skill when answering inference optimization, data pipeline optimization,
  host CPU/memory/OS tuning, or profiling questions using open-op-wiki so the agent uses
  hardware profiles, structured filtering, and cross-hardware downgrade rules.
---

# kb-query — 路由优先 + 硬件条件筛选的查库与诊断工作流

用最少上下文精准检索 `open-op-wiki`，避免 Context Rot 与跨硬件/跨 OS 误套。

## 标准 4 步流程

### Step 1：先定位目标硬件卡与路由
1. **读硬件约束档案**：在 `wiki/hardware/` 找到当前任务对应的芯片卡（如 `ascend-910b.md`、`nvidia-5090.md`、`nvidia-h100.md`）；若为库内尚未收录的新硬件，先按 `probes/env-topology.sh` 采集硬件与 OS 指纹。
2. **条件精确筛选（推荐）**：用 `scripts/query_kb.py` 只拉紧凑指针表，不塞全文进上下文：
   ```bash
   python scripts/query_kb.py --chip 910b --outcome no-gain
   python scripts/query_kb.py --accel npu --bottleneck comm
   python scripts/query_kb.py --chip 5090 --interconnect pcie
   python scripts/query_kb.py --chip arm64 --domain system
   ```
3. **宏观导航与症状定性**：读取 `index.md`；排查具体症状时打开对应 L0 Playbook（`playbooks/inference-triage.md`、`data-pipeline-triage.md` 或 `host-os-triage.md`）。

### Step 2：精准加载 1–3 篇文档
- 按所需粒度（L1 架构 / L2 调度 / L3 算子量化 / Host-OS）只打开最相关的 **1–3 篇** `wiki/` 文档；
- 再打开匹配的 1–2 篇 `cases/` 卡片（尤其关注同 `chip` 或同 `model_arch` 的 `no-gain` / `reverted` 反例）。

### Step 3：强制核对前提与跨硬件降级
给出优化方案前，逐项核对：
1. **芯片、互联与 OS 环境是否匹配**：若目标优化仅在 A 硬件/OS 验证过（如 H100/x86），迁移到 B 硬件/OS（如 910B/ARM64 或 5090 PCIe）时，**必须降级标注为 `hypothesis`** 并提示硬件差异风险；
2. **模型架构（`model_arch`）与主导瓶颈是否一致**；
3. **核对「多硬件适配矩阵」与「何时别用与无收益场景」**，拦截已知无收益项与副作用；
4. **标注可信度**：引用 `seed`、`hypothesis` 或 `deprecated` 文档时必须显式说明。

### Step 4：闭环反哺提示
若发现新硬件未建卡、库内缺主题，或本次实测拿到了新收益 / `no-gain` 反例，回答末尾提醒可按 `kb-harvest`（或 `kb-ingest`）反哺回 `open-op-wiki`。
