# 17 — sprint13b-cw-1414380

## 这一步做了什么

w16c16_scope：首层分块宽 16、同时 16 通道；连续算子用设备范围内存同步；cw 继续训练学生。

## 速度（400 张完整进程）

| 口径 | 值 |
|---|---:|
| 原记录（历史） | 47.395 |
| 本次原包 | 46.44 ms |
| 本次源码重建 | 43.73 ms |

历史栏来自当时报告，节点/轮次/张数不统一，不能与“本次”两列硬减。`/` 表示两个节点或两个入口。  
详见 [`docs/inference-optimization-report.md`](../../docs/inference-optimization-report.md) §4.3 和 [`docs/three-table-summary.md`](../../docs/three-table-summary.md) 表 1。

## 精度

公开 320 张验证集的 micro Dice：**0.707212**（K136 1280/320 划分）。  
这不是隐藏集成绩；划分差异和阈值选择说明见详细报告 §3.3。

## 归档说明

- 原始归档：`sprint13b-cw-1414380.zip`，SHA-256 `a0e345e212a686dcf25d558b71021c405f52cd67bb29f6093cb94123898d6d66`。
- 本目录只含源码、构建脚本、配置和文档文本；编译产物、模型权重、原始教师配方和运行日志不随版本目录分发。
- 来源文件清单与排除项见 [`SOURCE.json`](SOURCE.json)。
- 原始账号、节点、集群和本地/远程路径已脱敏，见 [`docs/sanitization.md`](../../docs/sanitization.md)。
- Git tag：`stage/17-sprint13b-cw-1414380`。
- 该阶段完整记录见 [`repro/reports/`](../../repro/reports/) 或 [`repro/early_reports/`](../../repro/early_reports/) 中对应报告。
