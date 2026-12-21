# 复现目录说明

这里保存源码重建、成绩复测和诊断的脚本/结果。它们是**归档脚本**：为发布做了路径、账号和节点脱敏，保留了原作业编号与结果；不是拿起来就能直接运行的完整环境镜像。

## 先看哪里

- 完整方法和口径：[详细复现手册](../docs/inference-optimization-report.md)第二节、第七节。
- 每个版本的速度/精度：[版本总表](../VERSIONS.md) 和 `versions/*/VERSION.md`。
- 最终可运行包：`submission/`，构建文档在 `submission/submission/BUILD_MENTOR12.md`。

## 文件清单

| 路径 | 用途 | 原作业 |
|---|---|---:|
| `official_baseline/official_baseline_result.json`、`slurm-1478591-official.log` | 官方 baseline（320/400 张，完整新进程）复测 | 1478591 |
| `early_chain/early_chain.py`、`early_chain_results.json`、`slurm-1478674-early.log` | 官方→batch32→dec06 的 9 阶段源码链 | 1478663 失败后 1478674 成功 |
| `replay_stages.py`、`replay.slurm`、`replay_results.json` | 11 个后期推理版本的源码构建+掩码回放 | 1478333 |
| `fix_dec06.py`、`fix_dec06.slurm`、`fix_dec06_job.log` | 给 `dec06` 补 `extract_gpu` 步骤后重跑 | 1478354 |
| `build_final.slurm`、`score_repro.slurm`、`score_repro.py` | 最终包从源码重建、复测 | 1478292、1478301 |
| `final_score/finalize_and_score.py`、`score_final.py`、`run_*.slurm` | 最终学生导出、阈值继承、最终成绩复测 | 1478040 失败后 1478088 |
| `cold_test/` | 应用文件级冷缓存诊断（清 `submission` 与 `public400.npy` 的页缓存） | 1487130 |
| `reports/` | 26 份主要运行报告（已脱敏） | — |
| `early_reports/` | 9 份早期运行报告（已脱敏） | — |

另外，`early_chain/early_chain_results.json` 的 9 段包含官方 baseline、batch 32 以及版本 01–07（含 dec06）；`replay_results.json` 覆盖版本 07–17，因此 dec06 在两段里各出现一次。两者合起来覆盖全部 17 个版本，但官方 baseline 和 batch 32 不在这 17 个版本目录内。

## 运行前必须处理

1. **替换占位符**：`[SELF_ACCOUNT]`、`[REMOTE_WORK_ROOT]`、`[LOCAL_WORKSPACE]`、`[NODE-NNN]` 等不是实际变量；脚本里的 `test "$(id -un)" = [SELF_ACCOUNT]` 也需要改成你自己的账号。映射规则见 [脱敏说明](../docs/sanitization.md)。
2. **补齐外部资源**：官方公开数据、历史归档中排除的权重/二进制、Python/DTK 环境都不在仓库里。`versions/` 是源码归档，不能单独直接跑历史版本。
3. **先读计时口径**：不同节点、不同模型、不同轮次不能相减；400 张和 320 张、历史 47.395 ms 和复测 44.1766 ms 也不是同一个成绩。
4. **注意已脱敏的失败记录**：`final_score` 目录保留了第一次导出的失败脚本（布局错误），最终成功结果是 `results/result_final.json`；`cold_test/remote_result` 的原始 JSON 中 `public_mask_ok=false` 是当时把文件哈希当掩码哈希比较的旧 bug，修正记录和各掩码哈希在 `cold_test_summary.json`、`public_mask_validation.json`。

## 运行环境（原记录）

- 单节点、单张 DCU、4 个 CPU 核、14 GiB 内存；分区、模块版本和 Slurm 参数保留在各 `.slurm` 文件里。
- Python 3.11、PyTorch 2.7.1+das.opt1.dtk25042、DTK 25.04.2、GCC 12.2。完整包/成绩复测见报告第 7 节。
- 原始数据、训练教师权重、未脱敏日志和输入/输出数组未随仓库分发。

## 版本级入口

- `versions/17-sprint13b-cw-1414380/`：最终源码快照；完整可运行包看 `submission/`。
- `versions/01-hip-candidate/` 至 `versions/16-sprint13-control-1413925/`：历史源码快照，只保留源码/脚本/配置/文档。
- 每个版本都有 `VERSION.md` 和 `SOURCE.json`；标签 `stage/01-...` 至 `stage/17-...`，完整仓库最终标签 `v1.0.0`。

完整限制和缺失记录见 [缺项清单](../docs/missing-records.md) 与报告第九节。
