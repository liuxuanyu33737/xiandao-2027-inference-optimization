# 版本总表

本表按时间顺序列出 **17 个推理版本**。每个版本目录只归档源码、构建脚本、配置和文档；模型权重、编译产物、教师配方和运行日志的排除规则见各目录的 `SOURCE.json`。最终可运行包在 [`submission/`](submission/)，不在 `versions/`。

**读数规则：**“历史 400”来自当时报告；“本次原包/本次源码”来自 2026-12-20/21 的源码回放和早期链复测。不同版本的模型、数据划分、节点、轮次和计时口径不同，数字不能相减或相加。表内“/”表示两个节点或两个入口。320 Dice 全是公开开发集 micro Dice；“旧划分”指前 1280/后 320，“K136”是教师重训所用的 1280/320，两套只有 64 张重叠。

## 基线（不在 17 个版本中）

| 项目 | 动作 | 历史记录 | 本次源码/复测 | 320 Dice | 证据 |
|---|---|---:|---:|---:|---|
| 官方 baseline batch 16 | 官方 PyTorch U-Net，15 层卷积，批 16，阈值 0.50 | 320 张完整进程约 9.76 s | 400 张三次均值 11.3204 s | 0.434674 | `repro/official_baseline/` |
| 官方 baseline batch 32 | 官方源码只把 `BATCH_SIZE` 从 16 改成 32 后重建（历史源码 ZIP 未找到） | 320 张约 8.87 s | 本次 400 张约 10.263751 s | 0.434674 | 报告第九节第 10 条 |


## 17 个版本

| # | 版本（Git tag） | 这一步做了什么 | 历史 400 ms | 本次原包 ms | 本次源码 ms | 320 Dice |
|---:|---|---|---:|---:|---:|---:|
| 1 | [01-hip-candidate](versions/01-hip-candidate/)<br><code>stage/01-hip-candidate</code> | 全部卷积改为预编译 HIP，batch32；PyTorch 负责其余路径。 | 4,380 | 6,040.1 | 6,474.3 | 0.434674 |
| 2 | [02-native-hip-specialized](versions/02-native-hip-specialized/)<br><code>stage/02-native-hip-specialized</code> | 纯原生 HIP U-Net，不再走 PyTorch；专用卷积和读出。 | 1,040 | 1,087.1 | 1,120.9 | 0.434674 |
| 3 | [03-early-cpu](versions/03-early-cpu/)<br><code>stage/03-early-cpu</code> | 权重读取、输入读取/归一化提前到 HIP 库加载前，与库加载重叠。 | 179.157 / 184.271 | 186.9 | 190.0 | 0.667703 |
| 4 | [04-hsa-system-direct](versions/04-hsa-system-direct/)<br><code>stage/04-hsa-system-direct</code> | 从原库离线提取 GPU 机器码，应用直接调用 HSA 系统围栏；权重离线重排，batch100。 | 119.797 / 118.379 | 138.1 | 137.1 | 0.667703 |
| 5 | [05-under100-full](versions/05-under100-full/)<br><code>stage/05-under100-full</code> | 轻量 prepare + 合并队列辅助，“新 I/O 并行方案”；仍是完整模型。 | 107.034 / 101.368 | 122.0 | 156.8 | 0.667703 |
| 6 | [06-under100-small17](versions/06-under100-small17/)<br><code>stage/06-under100-small17</code> | 换 168,434 参数小模型（强教师蒸馏），沿用新 I/O。 | 99.723 / 94.163 | 115.0 | 115.6 | 0.661038 |
| 7 | [07-dec06-fast-small](versions/07-dec06-fast-small/)<br><code>stage/07-dec06-fast-small</code> | 归一化缓冲直接注册上传、四输入通道连续存放、原生 CPython 入口（组合/精简入口）。 | 86.402 / 82.000 | 86.08 | 87.61 | 0.661038 |
| 8 | [08-thunk-fast-small](versions/08-thunk-fast-small/)<br><code>stage/08-thunk-fast-small</code> | 直接调用驱动 libhsakmt，绕过通用 HSA Runtime；GPU 归一化/搬运；队列预触页；提前开输出文件。 | 64.832 / 63.685 | 60.85 | 61.00 | 0.661038 |
| 9 | [09-thunk-fast-next](versions/09-thunk-fast-next/)<br><code>stage/09-thunk-fast-next</code> | FP16 中间特征、MMAC 块宽 64、拆输出头；固定池化尺寸；静态库、mmap 输入、退出重叠。 | 53.448 / 53.790 | 49.84 | 50.12 | 0.661018 |
| 10 | [10-thunk-threshold-candidate](versions/10-thunk-threshold-candidate/)<br><code>stage/10-thunk-threshold-candidate</code> | 只把阈值 0.5→0.47（同一学生）；精度从 0.661018 变为 0.661132。 | 54.227 / 53.256 | 50.86 | 50.87 | 0.661132 |
| 11 | [11-thunk-tail-candidate](versions/11-thunk-tail-candidate/)<br><code>stage/11-thunk-tail-candidate</code> | 共享掩码区提前准备、GPU 直接回写、精简输出通知线程、线程提前退出。 | 54.296 / 54.498 | 50.92 | 49.79 | 0.661132 |
| 12 | [12-thunk-startup-candidate](versions/12-thunk-startup-candidate/)<br><code>stage/12-thunk-startup-candidate</code> | 去掉一个自有动态库；CPU 准备线程提前读 GPU 机器码；就绪时省等待；GPU 归一化与解除输入映射重叠。 | 51.460 / 53.119 | 48.84 | 48.99 | 0.661132 |
| 13 | [13-thunk-pipeline-candidate](versions/13-thunk-pipeline-candidate/)<br><code>stage/13-thunk-pipeline-candidate</code> | 队列预触页参与线程 4→3（调用线程 + 最多 2 辅助）；其余不变。 | 51.573 / 49.418 | 48.78 | 49.57 | 0.661132 |
| 14 | [14-boost12-final-1409353](versions/14-boost12-final-1409353/)<br><code>stage/14-boost12-final-1409353</code> | 15×3 首层 + 教师中间特征蒸馏（训练，169,010 参数）；推理沿用上一代。 | 51.63 | 46.55 | 46.88 | 0.702988 |
| 15 | [15-speed12-small-1410154](versions/15-speed12-small-1410154/)<br><code>stage/15-speed12-small-1410154</code> | batch 100→96；写盘按 512 KiB 对齐（含 4 KiB 头）；首层卷积同时生成 skip/pool；attention 两行共享 K/V；末层卷积片上完成输出投影。 | 48.641 | 45.57 | 44.52 | 0.702988 |
| 16 | [16-sprint13-control-1413925](versions/16-sprint13-control-1413925/)<br><code>stage/16-sprint13-control-1413925</code> | 四通道连续存取；卷积输出复用做池化；输入传完即回收 CPU 内存；提前开输出文件；同时换翻转一致性新学生。 | 47.013 | 44.78 | 45.13 | 0.707045 |
| 17 | [17-sprint13b-cw-1414380](versions/17-sprint13b-cw-1414380/)<br><code>stage/17-sprint13b-cw-1414380</code> | w16c16_scope：首层分块宽 16、同时 16 通道；连续算子用设备范围内存同步；cw 继续训练学生。 | 47.395 | 46.44 | 43.73 | 0.707212 |


## 分支、标签与提交

- 第 01 个版本为第一个提交，随后每个版本一个提交和 `stage/NN-<slug>` 标签；最后一个提交加入最终包、文档、脚本和结果，并打 `v1.0.0`。
- 17 个 `stage/*` 标签指向各自版本的源码；`v1.0.0` 指向当前完整仓库内容。
- 同时提供 17 个轮次分支 `round/01-hip-candidate` … `round/17-sprint13b-cw-1414380`：`round/01`–`round/16` 指向对应 `stage/*` 快照，`round/17-sprint13b-cw-1414380` 指向最终 `main`（含根目录 `submission/`、文档和复现证据）；`main` 仍是默认分支。
- 具体构建说明见各 `versions/*/VERSION.md`、`SOURCE.json` 和 [`docs/inference-optimization-report.md`](docs/inference-optimization-report.md)。


## 补充说明

- 05 `under100-full` 的本次源码 156.8 ms 含一次 327.4 ms 慢样本，median6 是 122.832 ms；详见报告第 9 节。
- 07 `dec06-fast-small` 的 86.08 / 87.61 ms 是作业 1478354 在 `[NODE-004]` 的结果；另一个节点上是 99.90 / 98.66 ms。86.402 / 82.000 是历史报告值。
- 最终 `cw` 的 47.395 ms 是三个节点、60 组三次新进程交错的历史成绩；2026-12-20 的同口径复测是 400 张六次均值 44.1766 ms，不能替换历史值。
- 早期版本源码回放中，正常路径的 GPU 活跃二进制和掩码已经核对；部分主机扩展或未使用的 legacy 库不逐字节一致。详见报告第 9 节。
