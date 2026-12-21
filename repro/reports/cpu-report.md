# 纯CPU推理备用方案

2026-12-06。测试作业1356337，节点[NODE-014]，4个CPU核。现有分区QOS要求至少申请1张DCU，CPU-only资源申请被拒绝，因此作业保留1张DCU资源配额但程序未使用DCU运算。所有张量位于CPU，程序前后均断言torch.cuda.is_initialized()为False。未修改设备可见性、未安装依赖。

所有CPU权重都从既有原生包解码，未重新训练。输入是相同float32 NPY，按float64逐图均值和标准差标准化，然后转float32。输出同形状uint8二值掩码。400张使用3个独立进程，从启动至输出完成和正常退出，导入Torch、模型加载、预处理、前向和写出均计入。

| 版本 | 第一次秒 | 第二次秒 | 第三次秒 | 平均秒 | 验证320张Dice |
|---|---:|---:|---:|---:|---:|
| small_fp32 | 21.829 | 21.722 | 20.347 | 21.299 | 0.661032465 |
| small_quant | 26.757 | 26.047 | 25.830 | 26.211 | 0.661054661 |
| small_channelslast | 21.225 | 20.638 | 20.657 | 20.840 | 0.661032465 |
| full_fp32 | 24.759 | 24.141 | 24.619 | 24.507 | 0.667694792 |

small_fp32为16.8万参数模型的CPU float32运算；small_quant在每层加入FP16舍入来接近DCU MMAC输入方式，仍在CPU用float32完成卷积；small_channelslast使用PyTorch channels_last内存布局；full_fp32为完整46.8万参数模型的CPU float32运算。均为batch16。

原DCU小模型Dice为0.661038272，CPU最快版本0.661032465，差约0.0000058。原完整模型0.667702853，CPU完整模型0.667694792，差约0.0000081。CPU与DCU的浮点累加和预处理归约顺序有差别，不能声称掩码逐像素一致。

重要实现限制：当前Torch为2.7.1，MKLDNN/oneDNN可用性为False。这限制了CPU卷积性能，本轮结果不代表专用优化CPU引擎的极限。当前环境无onnxruntime、openvino、scipy。

## 独立诊断

这些前向时间来自单独一次带标记运行，不与上面的独立进程三次平均混用。
- small_fp32 CPU_PROFILE {"preprocess": 67.39088497124612, "model_load": 18.10963696334511, "forward": 17642.892149975523, "function_total": 17755.49193297047}
- small_quant CPU_PROFILE {"preprocess": 67.15792394243181, "model_load": 18.042077077552676, "forward": 20602.874987991527, "function_total": 20709.575632005}
- small_channelslast CPU_PROFILE {"preprocess": 67.0898340176791, "model_load": 18.81110994145274, "forward": 17456.294610048644, "function_total": 17564.450240926817}
- full_fp32 CPU_PROFILE {"preprocess": 68.41036002151668, "model_load": 20.84657095838338, "forward": 20694.278643932194, "function_total": 20805.212470004335}

已保留cpu-backup-small.zip和cpu-backup-full.zip两个备用包，接收device=cpu。实际ZIP解压后，分别检查1/17/103张含常量图像、作为submission.main导入、同进程重复调用、缺失输入报错后恢复，全部通过。CPU纯计算路径作为实验备用保留，正式提交设备要求仍须按比赛解释执行。
