# `probes/` — 统一口径的可执行探测与基线采集包

> **为什么需要 `probes/`？**  
> 如果模型 A 用一种口径测吞吐、模型 B 换一种口径抓 trace，最后沉淀进 `cases/` 的数据就没法横向对比，也很难解释为什么某项优化在一个模型有效、在另一个模型 `no-gain`。  
> 本目录存放脱敏、零业务依赖的轻量探测脚本与命令清单（Procedural Memory），在新机器调优开干前先用统一口径采基线。

## 工具清单

| 文件 | 用途 | 使用时机 |
| :--- | :--- | :--- |
| [env-topology.sh](env-topology.sh) | 一键采集 GPU/拓扑/CPU/NUMA/`/dev/shm`/CUDA/PyTorch 基线指纹 | 开查前第 0 步（填 `hardware` 与 `stack`） |
| [inference-profile-checklist.md](inference-profile-checklist.md) | 推理短窗口 Nsight 抓包命令与 5 项必采基线指标规范 | 推理优化前/后验证 |
| [dataloader_probe.py](dataloader_probe.py) | DataLoader 裸吞吐 + P50/P95/P99 `data_time` 与假数据二分测速模板 | 数据管线饥饿定性 |

> 后续你在实战中攒出的通用脱敏探测脚本（如 vLLM metrics 抓取、NCCL all-reduce 基准封装等），也可以随时沉淀进本目录并同步登记到上表。
