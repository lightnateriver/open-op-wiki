---
title: "Intel Iris Xe QSV 媒体路径约束档案"
domain: hardware
granularity: hardware
accelerator: gpu
chip: iris-xe
interconnect: single-card
hardware: "Intel Iris Xe 核显，Windows x86_64 Host"
stack: "FFmpeg QSV；实验的 FFmpeg、媒体运行时和驱动版本未归档"
os_env: "Windows x86_64；实验 OS 构建号未归档"
status: seed
updated: 2026-12-08
tags: [hardware-profile, intel, iris-xe, qsv, video-decode, video-encode]
sources:
  - cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md
---

# Intel Iris Xe QSV 媒体路径约束档案

## 1. 计算与原生精度特性

- 已验证 FFmpeg QSV 对一组可对齐视频的输出。86 个可配对源共 83,445 帧，与软件参考逐帧像素一致。H.264、HEVC、VP9、AV1 均在该子集中，单独的位深覆盖待核。
- 本次 H.264 QSV 的 High10 参数在 FFmpeg 选项解析阶段被拒绝。若需判断设备能力，从受支持的 profile、协议与输出表面格式逐步探测。

## 2. 显存与内存特征

- 核显与宿主共享内存。本次未测可用容量、带宽、复制成本或饱和并发。

## 3. 互联拓扑与多卡扩展墙

- 单个集成媒体设备，跨卡吞吐与并发墙待测。跨 Windows QSV 和 Linux NVDEC 的选型要同时核对平台、运行时和覆盖率。

## 4. 执行模型与 Host 耦合特征

- 抽查一条 446 帧视频，QSV 与软件参考帧数相同但有重复 PTS 和帧序差异。按 PTS 配对之前要检查重复、缺失和顺序，独立记录软件参考失败。
- 设备没有与 RTX 5090 主机 CPU 处在同一测试平台。跨设备分数作为旁证，吞吐收益待测。

## 5. Profiling 工具链与核心指标

- 通过 FFmpeg 日志检查硬件路径是否启用，使用 ffprobe 的帧时间戳与像素散列核验结果。记录实际生效的媒体运行时、驱动版本和参考格式。

## 6. 关联实证案例

- [早期 QSV 与 NVDEC 解码等价证据](../../cases/2026-12-08-rtx5090-video-codec-h264-h265-soft-vs-nvenc-ablation.md) · [解码验收与适配矩阵](../data-pipeline/video-decode-nvdec-hybrid-and-nonref-skip.md)
- 查询命令：`python scripts/query_kb.py --chip iris-xe`
