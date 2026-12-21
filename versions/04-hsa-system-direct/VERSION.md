# 04 — hsa-system-direct

## 这一步做了什么

从原库离线提取 GPU 机器码，应用直接调用 HSA 系统围栏；权重离线重排，batch100。

## 速度（400 张完整进程）

| 口径 | 值 |
|---|---:|
| 原记录（历史） | 119.797 / 118.379 |
| 本次原包 | 138.1 ms |
| 本次源码重建 | 137.1 ms |

历史栏来自当时报告，节点/轮次/张数不统一，不能与“本次”两列硬减。`/` 表示两个节点或两个入口。  
详见 [`docs/inference-optimization-report.md`](../../docs/inference-optimization-report.md) §4.3 和 [`docs/three-table-summary.md`](../../docs/three-table-summary.md) 表 1。

## 精度

公开 320 张验证集的 micro Dice：**0.667703**（旧公开 1280/320 划分）。  
这不是隐藏集成绩；划分差异和阈值选择说明见详细报告 §3.3。

## 归档说明

- 原始归档：`hsa-system-direct.zip`，SHA-256 `d60b63d8706d629647aa39f1f4b7306f6e6a86859b0ed338cb17482e8b2b050e`。
- 本目录只含源码、构建脚本、配置和文档文本；编译产物、模型权重、原始教师配方和运行日志不随版本目录分发。
- 来源文件清单与排除项见 [`SOURCE.json`](SOURCE.json)。
- 原始账号、节点、集群和本地/远程路径已脱敏，见 [`docs/sanitization.md`](../../docs/sanitization.md)。
- Git tag：`stage/04-hsa-system-direct`。
- 该阶段完整记录见 [`repro/reports/`](../../repro/reports/) 或 [`repro/early_reports/`](../../repro/early_reports/) 中对应报告。
