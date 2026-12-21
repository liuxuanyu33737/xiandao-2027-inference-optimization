# 15 — speed12-small-1410154

## 这一步做了什么

batch 100→96；写盘按 512 KiB 对齐（含 4 KiB 头）；首层卷积同时生成 skip/pool；attention 两行共享 K/V；末层卷积片上完成输出投影。

## 速度（400 张完整进程）

| 口径 | 值 |
|---|---:|
| 原记录（历史） | 48.641 |
| 本次原包 | 45.57 ms |
| 本次源码重建 | 44.52 ms |

历史栏来自当时报告，节点/轮次/张数不统一，不能与“本次”两列硬减。`/` 表示两个节点或两个入口。  
详见 [`docs/inference-optimization-report.md`](../../docs/inference-optimization-report.md) §4.3 和 [`docs/three-table-summary.md`](../../docs/three-table-summary.md) 表 1。

## 精度

公开 320 张验证集的 micro Dice：**0.702988**（K136 1280/320 划分）。  
这不是隐藏集成绩；划分差异和阈值选择说明见详细报告 §3.3。

## 归档说明

- 原始归档：`speed12-small-1410154.zip`，SHA-256 `d315dd0b7dfed4144f316fb979f12d539f793912e13c72daa4e774ec5b1f2132`。
- 本目录只含源码、构建脚本、配置和文档文本；编译产物、模型权重、原始教师配方和运行日志不随版本目录分发。
- 来源文件清单与排除项见 [`SOURCE.json`](SOURCE.json)。
- 原始账号、节点、集群和本地/远程路径已脱敏，见 [`docs/sanitization.md`](../../docs/sanitization.md)。
- Git tag：`stage/15-speed12-small-1410154`。
- 该阶段完整记录见 [`repro/reports/`](../../repro/reports/) 或 [`repro/early_reports/`](../../repro/early_reports/) 中对应报告。
