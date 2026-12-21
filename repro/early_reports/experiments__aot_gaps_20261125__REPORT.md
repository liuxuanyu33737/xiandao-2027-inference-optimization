# AOT清单逐项审计与细节补测（2026-11-25）

结论：图片11个大项此前均已实测或实现。此次额外补测6种未记录的实现：tile16、tile64、前两处pool融合、三处pool融合、主干BF16、删除GPU库旧CPU入口。没有找到足以替换当前推荐包的新方案，保留既有direct-output版。未改原版本，未正式提交。

## 图片逐项对照

| 优先级 | 项目 | 当前实现/实测状态 |
|---|---|---|
| P0 | 最小HIP程序/冷启动基线 | 完成A–H拆分；固定启动是主要成本。 |
| P0 | 依赖与加载路径 | NFS/无效路径/重定位/构造函数、RUNPATH/as-needed/绑定策略/LD_PRELOAD均测过。 |
| P0 | 首次Kernel编译/算法搜索 | 已有COMGR审计：编译动作0、元数据读取2；无MIOpen/hipRTC推理。AOT仍有模块加载等首次成本。 |
| P0 | 同步与退出清理 | 无逐算子同步；删批尾同步把等待移入D2H。采用直接写出省rename，仍完整close/释放/退出。 |
| P1 | 权重重排/连续上传 | 已有BN折叠、FP16分块、连续bin、一次上传；嵌入/mmap/锁页等额外方案无稳定收益。 |
| P1 | 静态显存 | 450MiB arena按生命周期/偏移复用，保留Skip；3次应用分配。合成1块已试，无稳定收益。 |
| P1 | GPU后处理/批量传输 | DCU输出uint8，400张只回传6.25MiB；batch100，已扫1/8/16/32/64/100/128/400并复核。 |
| P1 | CPU准备/初始化并行 | 读取/归一化和权重准备提前与HIP加载重叠，已控制核心库选择并实测。 |
| P2 | 移除通用框架 | 当前薄Python+C++/自定义HIP，不用PyTorch/MIOpen推理。本轮追加裁掉GPU库旧CPU入口。 |
| P2 | AOT专用引擎 | 网络、算子路径、权重和显存布局、batch固定；gfx936 kernel已编译。 |
| P3 | 高性能卷积/低精度 | 已有FP16 MMAC+FP32累加、ReLU/upcat/输出融合；W8A16/W4A16试过。本轮补pool/tile/BF16。 |

证据路径（均在本人[REMOTE_WORK_ROOT]内）：
- 最小HIP程序/冷启动基线：experiments/runtime_floor_20261124/REPORT.md。
- 依赖与加载路径：experiments/linker_detail_20261124/REPORT.md; experiments/linker_tuning_20261124; experiments/preload_20261124。
- 首次Kernel编译/算法搜索：experiments/linker_detail_20261124/REPORT.md。
- 同步与退出清理：experiments/batch_transfer_20261125/REPORT.md; experiments/exit_cleanup_20261125/REPORT.md。
- 权重重排/连续上传：experiments/prune_20261121/prune_native.py; experiments/embedded_weights_20261125/REPORT.md; experiments/context_upload_20261124/REPORT.md。
- 静态显存：experiments/context_upload_20261124/REPORT.md; 当前csrc/unet_np.hip。
- GPU后处理/批量传输：experiments/batch_transfer_20261125/REPORT.md。
- CPU准备/初始化并行：experiments/early_cpu_20261125/REPORT.md。
- 移除通用框架：当前main.py与csrc/host_early.cpp; 本轮slim.py。
- AOT专用引擎：当前csrc/build.sh与unet_np.hip。
- 高性能卷积/低精度：experiments/fusion_20261122/RESULTS.md; outputs/slurm-1190174/quant/results.json; 本轮test.py。

## 本轮新增6种变体
- tile16/tile64：将MMAC空间tile宽从原32改16/64（边长16保持16），测试LDS/寄存器/访存复用。权重和累加顺序不变。
- pool12：前两次MaxPool融入下一卷积的输入加载，仍先按原FP32顺序取2×2 max，再转FP16。
- pool123：三次MaxPool全融合，包含dilation=2桥接首卷积；Skip原特征生命周期保留。
- bf16：DTK25.04.2/gfx936成功编译、运行BF16 MMAC builtin。主干3×3权重/输入tile改BF16、FP32累计，首层和读出保留原实现；不是全网都换BF16。使用已有部署权重离线转换，无重新训练/外部数据。
- gpu_only：CPU执行已在外部libearly_host.so，GPU库仍带旧host_overlap.o；只裁自己的这份未使用入口，不替换HIP/HSA等系统库。

## 完整进程90轮复核
每方案每节点90次，全部400张，新Python进程，从创建到输出完整关闭、资源释放和正常退出。1DCU/4CPU/14GiB，设备隔离不变。随机交错、每次新结果文件；读回检查和删除本实验输出在计时之外。无常驻上下文/答案缓存/跳过退出。
current=上一轮direct-output推荐实际包；rebuilt=同源码原命令重编译控制。包含重编译控制以免误归因。

| 方案 | a14r4n06ms | a14r4n18ms | 验证Dice |
|---|---:|---:|---:|
| current | 163.223 | 184.745 | 0.66770285 |
| rebuilt | 165.277 | 189.794 | 0.66770285 |
| tile16 | 166.297 | 193.985 | 0.66770285 |
| tile64 | 166.785 | 188.555 | 0.66770285 |
| pool12 | 163.817 | 189.247 | 0.66770285 |
| pool123 | 163.988 | 191.037 | 0.66770285 |
| bf16 | 165.488 | 188.878 | 0.66769036 |

两节点原版绝对耗时本身差约21.5ms，不能跨节点比较来报提速。新增变体相对各节点current都没有稳定优势。
重编译控制在两节点分别慢约2.05/5.05ms，原因未单独定位；没有把它替代原始实际包当唯一对照。

## 单独前向诊断（不是评分耗时）
每方案另起进程，CPU准备和上下文完成后执行21次完整400张前向，第一次也保留；每次仍执行4批H2D/网络/D2H。下表是21次中位数，包含搬运和调用，不包含启动、文件写出、退出。不能拿约29ms冒充端到端。

| 方案 | a14r4n06ms | a14r4n18ms |
|---|---:|---:|
| current | 29.675 | 29.268 |
| rebuilt | 29.378 | 29.310 |
| tile16 | 32.291 | 32.032 |
| tile64 | 31.862 | 31.817 |
| pool12 | 28.660 | 28.529 |
| pool123 | 28.636 | 28.593 |
| bf16 | 29.690 | 29.634 |

池化融合相对rebuilt的前向段快约0.7～0.8ms，相对current约0.7～1.0ms；但没转化成稳定完整进程收益。
tile16/tile64前向反而慢约2～3ms，不采用。
BF16的Dice由0.6677028532571574微降至0.6676903561771873（约-0.00001250），且无速度优势，不采用。BF16输出自身重复稳定，但与FP16不逐像素相同。

## 裁剪GPU库旧CPU入口
a14r4n06，每组90次完整400张进程：

| 方案 | 平均ms |
|---|---:|
| current | 168.869 |
| rebuilt | 166.829 |
| gpu_only | 166.578 |

裁剪版−current的配对差值：-2.291ms，近似95%区间[-5.624, +1.043]ms。

裁剪版−rebuilt的配对差值：-0.251ms，近似95%区间[-2.858, +2.356]ms。

裁剪比current平均快约2.29ms，但同样重编译而未裁剪的对照已经快约2.04ms。裁剪本身只差约0.25ms，没有单独证实稳定收益。保留源码，不替换已验证原包。

## 检查和产物
FP16分块/池化/裁剪方案的320张验证集、400张公开输入、1/17/103张边界批次（含常量图）均与current逐像素一致。每次计时核对输出哈希。BF16按自己的固定哈希检查，单独报告精度。
原版验证Dice仍为0.6677028532571574（不是隐藏集成绩）。
初筛1209377每组20次；1209407和1209460各90次；1209529裁剪各90次。所有样本保留，不剔除功能正常的慢样本。
当前推荐包不变：experiments/exit_cleanup_20261125/retained/full-hip-early-cpu-direct-output.zip。
本轮路径：experiments/aot_gaps_20261125；逐轮/构建日志位于对应outputs/slurm-*/aot-gaps。未读取其他账号或安装修改系统软件。
大项全覆盖不等于穷尽所有未来实现。这里对应图片列出的项目和明确补测的6种实现，没有宣称所有可能优化已被证明无效。
