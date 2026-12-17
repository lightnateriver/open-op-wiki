---
title: "Atlas A3 (Ascend 910C) HDK 25.5.1 驱动固件升级与 CANN 9.3.0 对齐 Runbook"
domain: system
granularity: L0
accelerator: npu
chip: [910c]
interconnect: [hccs, roce]
bottleneck: [os-sched, io-bound]
status: verified
updated: 2026-12-16
tags: [playbook, ascend, npu, 910c, atlas-a3, hdk, driver, firmware, cann-9.3]
sources:
  - cases/2026-12-11-35b-a3b-moe-gdn-ascend-910c-hybrid-opt.md
  - cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md
---

# Atlas A3 (Ascend 910C) HDK 25.5.1 驱动固件升级与 CANN 9.3.0 对齐 Runbook

> **适用范围**：将 Atlas A3（Ascend 910C，16 Die，aarch64 / HCE2 / EulerOS 2.0）宿主机从旧版驱动（如 `24.1.rc3.7 / C19`）覆盖升级至 **HDK Driver `25.5.1`（`V100R001C23SPC006B220`）+ Firmware `7.8.0.6.201`**，以对齐容器内 **CANN `9.3.0.P253 / P257`** 推理栈，消除老驱动引发的 AICPU 通信资源初始化挂死（`RunAicpuKfcResInitV2` / `HcclCommAicpu` / `rtStreamSynchronize 507018`）。

## 1. 栈边界与目标版本
- **CANN `9.3.0` 随官方推理容器镜像内置**（模型专用 A3 推理镜像含 `9.3.0.P253`，`v0.34.0rc1-a3` 含 `9.3.0.P257`），**无需在宿主机安装或升级 CANN Toolkit**。
- 宿主机仅升级 Firmware 与 Driver：
  - `Atlas-A3-hdk-npu-firmware_7.8.0.6.201.run`（`284,406` bytes，SHA256 `b7d85e84991165bab0c969d73eb8ff1ea0786a7cdc4cd4a8e63ba5c0ff8e00ac`）
  - `Atlas-A3-hdk-npu-driver_25.5.1_linux-aarch64.run`（`118,256,191` bytes，SHA256 `88b35351cf138d0317c84c2740c7ff330a58ff8cd34bcf311e073a02f39cfe53`）

## 2. 经实机验证的八条决策规则
1. **安装顺序因场景而异**：覆盖升级（已有驱动）必须 **先 Firmware、后 Driver**；首次裸机安装才是先 Driver、后 Firmware。
2. **参数互斥红线**：驱动安装器 `--upgrade` 与 `--install-for-all` 互斥（直接报 `ERR_NO:0x0004` 退出 `1`）；覆盖升级必须用 `--full --quiet --nox11 --install-for-all`。
3. **驱动退出码 `2` 三条件硬门禁**：原地覆盖升级在完成 100% 写入后因新 `.ko` 需重启生效而返回 `exit 2`。**仅当同时满足三条件才放行重启**：日志含 `upgradePercentage:100%`、日志含 `Installation status updated successfully`、磁盘已写入新 `.ko`（实测 `41` 个）且 `version.info` 已更新为 `25.5.1 / C23`；否则严禁重启。
4. **重启前 `-8005` 属正常中间态**：装完驱动、重启前 `npu-smi -t board` 报 `dcmi module initialize failed. ret is -8005`（旧模块已卸载、新模块未加载），此时停机比直接重启更危险，按流程重启即可恢复。
5. **重启实测波形（`8 分 18 秒` / 12 分钟预算）**：在 HCE2 16-Die Atlas A3 上，下发 `reboot` 后前 **`4 分 21 秒`（`260.9 s`）主机在卸载模块时仍继续回 ICMP ping**（但 SSH 已断）；完全失联窗口仅 **`3 分 12 秒`（`192 s`：`260.9 -> 452.9 s`）**；`474.4 s` SSH 恢复；**`498.2 s`（`8 分 18 秒`）`npu-smi` 恢复可用**；全维护窗口实测 **`11 分 22 秒`（`682 s`）**。自动化等待脚本不可死等“ping 与 SSH 同时断”。
6. **无旧包时的快照兜底**：产品接口仅发布 `25.2.0 / 25.5.0 / 25.5.1 / 25.5.2`，`24.1.x` 无公开回滚安装包；升级前必须对现有驱动目录、当前内核 `.ko`、HCCN 配置、`version.info/build.info/scene.info` 与安装日志做只读快照（约 `198 MB`）并写 SHA256 清单。
7. **`Type=64` 非故障判据 + 共享盘/本地盘规则**：驱动 `INFO` 日志 `this version does not support this type, Type=64` 在 `25.5.1` 健康启动时仍会出现，非阻塞根因；未写 `/etc/fstab` 的 NFS 重启后会掉挂载变成空目录，且实测直读本地盘 `362 MB/s` vs 共享盘 `13–19 MB/s`（`~20×`），迭代权重应落本地盘并按逐文件 `(size, path)` 清单校验（避免整树 inode 字节差误报）。
8. **双机复测补充红线（NFS 重挂与停机爆炸半径）**：第二台同类 HCE2 宿主机已复测通过（Firmware `46 s` + Driver `30 s` `exit 2` + 重启约 `7m16s` 可用，且 CANN `9.3.0.P257` 显式兼容 `[C23]`、走兼容路径打印 `require processing for 32 padding size`）。补充 3 条实操红线：(a) 检验 NFS 挂载严禁用 `findmnt -T`（会回退匹配 `/` 误报），必须用 `mountpoint -q` + `entries > 0` 且父挂载先于只读子挂载、加 `timeout 90`；(b) **`AutoRemove=true` 容器执行 `docker stop` 会被直接删除**，停机前须先检查 `HostConfig.AutoRemove` 并导出 `docker inspect`；(c) `npu-smi info -t proc-mem -i N` 传的是 NPU ID `0–7` 而非 Die ID `0–15`。

## 3. 标准执行步骤（单次通过 + 驱动门禁）
1. **预检**：记录 `uname -r`、`npu-smi info`、`version.info`、`board` 信息；确认是否缺失 `kernel-devel`/`dkms`（缺失时仅依赖 `.run` 预编译模块，安装失败必须立刻停手不重启）。
2. **取包与校验**：核对字节数 + 中转/目标双机 `sha256sum`，目标机执行 `./*.run --check` 确认自检通过且识别当前基线版本。
3. **只读快照**：打包当前驱动与内核模块状态（`~198 MB`）+ SHA256 清单落本地盘。
4. **清卡**：记录容器 `inspect` 与重启策略；先停占位守护进程，再停容器与占位进程，确认 `npu-smi` 零业务进程。
5. **装固件**：`./Atlas-A3-hdk-npu-firmware_7.8.0.6.201.run --upgrade --quiet --nox11`（实测 `46 s`，必须 `exit 0`）。
6. **装驱动**：`./Atlas-A3-hdk-npu-driver_25.5.1_linux-aarch64.run --full --quiet --nox11 --install-for-all`（实测 `27 s`；`exit 0` 或满足三条件的 `exit 2` 方可继续）。
7. **重启与等待**：分离式执行 `nohup bash -c 'sleep 2 && reboot' >/dev/null 2>&1 &`，按 12 分钟窗口等待 SSH 与 `npu-smi` 恢复。
8. **身份验收**：核验 16/16 Die OK、`Version=25.5.1`、`Innerversion=V100R001C23SPC006B220`、`Firmware=7.8.0.6.201`、`.ko` 模块加载完整。
9. **最小启动冒烟**：用 CANN `9.3.0` 镜像在 2 Die（`TP2+EP`）跑一次冷启动，要求到达 `/health 200`（实测 `310 s`）、完成 KV 分配，且旧故障签名（`aclnnMoeDistributeDispatchV4` / `HcclAllocComResourceByTiling` / `RunAicpuKfcResInitV2` / `DIST internal error` / `wd_comm_resource`）计数全为 `0`。
10. **收尾**：清理冒烟容器，按需重挂共享盘并恢复集群占位守护。

## 4. 关联文档
- 硬件档案：[Ascend 910C 硬件约束档案](../wiki/hardware/ascend-910c.md)
- 宿主机排查：[Host CPU、内存、NUMA 与操作系统瓶颈排查决策树](host-os-triage.md)
- 实证案例：[35B-A3B 混合 GDN/MoE 三线生产服务架构与双机验证](../cases/2026-12-16-35b-a3b-moe-gdn-three-track-production-serving.md)
