# 实证案例库（`cases/` — 填空 + 更新区）

本分支已清空历史特定模型考题案例，保留空白实证区供你在真实硬件上完成独立调优后**填空与反哺**。

## 填写与反哺规范

1. **复制模板新建案例**：
   ```bash
   cp cases/CASE_TEMPLATE.md cases/$(date +%Y-%m-%d)-<hw>-<topic>.md
   ```
2. **必须包含四桶诚实归因**：
   - **有效保留（Gain）**：写清同机同口径基线分母、单变量收益与稳态复测波动（`<= 2%`）；
   - **无收益（No-Gain）**：写清假设与实测零收益根因；
   - **负优化/回滚（Failed/Reverted）**：写清副作用（显存/精度/尾延迟/崩溃）与回滚条件；
   - **联合改动标注**：凡未拆测的多开关叠加必须明确标为 `联合改动`，不得伪装单变量升格 `wiki/`。
3. **同步更新 `wiki/`**：
   - 凡经单变量或 Profiler 实证的通用规律，请同步补充至 `wiki/hardware/`、`wiki/system/symptom-decision-tree.md` 或 `wiki/system/negative-registry.md`；
   - 严禁写入任何 IP、主机名、账号凭据或本机绝对路径。
