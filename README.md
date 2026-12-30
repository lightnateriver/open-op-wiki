# open-op-wiki — 异构多硬件推理与系统优化通用规律库（Clean-Slate Generic Laws）

> **分支定位 (`arena/generic-laws-only`)**：本分支为**零历史考题剧透、单提交孤儿干净分支**，完整保留跨硬件物理机理、症状决策树、跨硬件负面排雷表与 `tools/wiki_gate.py`（已内置 `INFER_RSI_PROFILE_LOG` 自动埋点），并将 `cases/` 置为空白「填空 + 更新」模板区，供实验者与 AI Agent 在独立实战后沉淀新实证案例并反哺通用规律库。

## 目录结构

```text
open-op-wiki/
├── README.md                 # 本说明（通用规律 + 填空与更新工作流）
├── index.md                  # 总路由索引（L0 排障 + 硬件档案卡 + L1–L3 通用规律）
├── tools/
│   └── wiki_gate.py          # 知识库检索与轮次引用门禁（内置 tool_kb_profile_v1 自动埋点）
├── wiki/
│   ├── hardware/             # 加速卡与 Host CPU 物理约束档案（Ascend / NVIDIA / CPU）
│   ├── inference/            # 推理优化通用机理（图捕获、量化、算子、通信、容量边界）
│   ├── data-pipeline/        # 数据管线调度、背压与编解码通用规律
│   └── system/               # 症状决策树、负面清单、容器/NUMA、测量与代理铁律
├── playbooks/                # L0 症状排查决策树
├── probes/                   # 硬件拓扑与基线探测脚本
├── scripts/                  # query_kb.py 快速筛选脚本
├── templates/                # 标准文档模板
└── cases/
    ├── README.md             # 填空 + 更新提交指南
    └── CASE_TEMPLATE.md      # 标准实证案例模板（四桶归因 + 反哺清单）
```

## 快速上手：检索、引用与自动 Profile 埋点

1. **开启统一遥测埋点**（与 `open-infer-rsi-lab` 共享同一份 JSONL 日志）：
   ```bash
   export INFER_RSI_PROFILE_LOG="$PWD/artifacts/tool_kb_profile.jsonl"
   export INFER_RSI_ACTOR_MODEL="<your-model-name>"
   export INFER_RSI_ACTOR_ROLE="optimizer"
   export INFER_RSI_TRACK="clean-slate"
   ```
2. **每轮实验前强制查库并登记引用**：
   ```bash
   # 按症状/硬件检索 Top-K 通用规律（自动记录 kb_docs query span）
   python3 tools/wiki_gate.py --query "FULL_DECODE_ONLY backlog SSE read1" --top-k 5

   # 登记本轮实验假设与引用文档（自动记录 kb_docs cite span）
   python3 tools/wiki_gate.py --log-round \
     --round R1 \
     --hypothesis "Fix proxy backlog/SSE buffering and enable FULL_DECODE_ONLY graph capture" \
     --cited system/symptom-decision-tree.md,system/negative-registry.md \
     --out artifacts/wiki_citations.jsonl

   # 校验引用日志完整性
   python3 tools/wiki_gate.py --verify-log artifacts/wiki_citations.jsonl --min-rounds 1
   ```
3. **实战后「填空 + 更新」反哺**：
   - 将本轮实测通过的单变量正向突破、无收益/负优化排雷按 [`cases/CASE_TEMPLATE.md`](cases/CASE_TEMPLATE.md) 写入 `cases/YYYY-MM-DD-<hw>-<topic>.md`；
   - 将新发现的跨模型可复用机理、硬件拐点或新负面禁区同步补充到 `wiki/` 对应文档（尤其是 `wiki/system/symptom-decision-tree.md`、`wiki/system/negative-registry.md` 与目标芯片 `wiki/hardware/*.md`），并用 `git diff` 打包提交。
