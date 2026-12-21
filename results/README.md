# 结果目录

## `result_final.json`

这份 JSON 是 2026-12-20 在本人账号的最终学生成绩复测记录（作业 `1478088`）。它不是比赛隐藏测试成绩，也不是历史 47.395 ms 那一轮的原始文件。

关键取值：

| 字段 | 值 |
|---|---|
| `job` | `1478088` |
| `threshold_probability` | `0.4077931913638798`（最终沿用的原包精确阈值） |
| `threshold_logit_float32` | `-0.3730957508087158` |
| `model_sha256` / `old_model_sha256` | 均为 `0b92199cd6d5a752e327c79eb3231d9957b4f4b3dacfeb2881daeb32159e7b72` |
| `weights_match_old` | `true` |
| `cw_metrics.epoch` | `10` |
| `cw_metrics.score` | Dice `0.7071940004561967`，阈值为训练脚本 0.001 网格的 `0.406` |
| `final_student.val_dice` | `0.7072117204372899`（最终阈值下的 320 张公开开发集） |
| `final_student.public_mean3_ms` | `44.175942` |
| `final_student.public_mean6_ms` | `44.176588833333334` |
| `final_student.public_median6_ms` | `43.9271755` |
| `final_student.public_mask_sha256` | `982c8512f8bb2ff8a6f909ea90c60f198c4b936ea08d6e2ca94079d3310b68f2` |
| `final_student.public_same_mask` | `true` |

`baseline_cw` 是同一次脚本对原包状态的复测：320 Dice 同样为 0.7072117204372899，400 张六次均值 43.99689766666666 ms；`final_student` 是最终学生导出后重测，400 张六次均值 44.176588833333334 ms。两者权重一致、掩码一致，差异属于复测波动。

### 读这个 JSON 时要注意

- `cw_metrics.score` 是训练脚本以 0.001 网格选出的 `0.406`；最终沿用原包 `THRESHOLD.json` 的精确阈值 `0.4077931913638798`，因此 `final_student.val_dice` 是 0.7072117204，而不是 0.707194。
- `public_times_ms` 记录的是 400 张公开测速图；`public_mean3_ms` 是前三次均值，`public_mean6_ms` 是六次均值，`public_median6_ms` 是六次中位数。它们与历史三节点 60 组的 **47.395 ms** 不是同一轮数据。
- 这是带原包/最终学生对照的本地复测，没有隐藏集评分；口径和所有限制见 [完整报告](../docs/inference-optimization-report.md)。
- `final_student.final_public_sha256` 是输出**文件**的 SHA-256，不是掩码哈希；比较掩码时看 `public_mask_sha256` 和 `public_hashes`。
- `old_threshold_source` 已脱敏为 `[REMOTE_WORK_ROOT]/...` 占位符。

## 其他结果文件

- `repro/official_baseline/official_baseline_result.json`：官方 baseline 的 320/400 张复测。
- `repro/early_chain/early_chain_results.json`：官方→dec06 的 9 阶段重建。
- `repro/replay_results.json`：11 个后期推理版本源码回放。
- `repro/cold_test/cold_test_summary.json` 与 `remote_result/`：应用文件级冷缓存诊断及原始结果/日志。

所有数值都不能脱离 [报告第二、九节](../docs/inference-optimization-report.md) 的口径单独使用。
