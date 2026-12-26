# KataGo Refined

[English](README.md) · [对照版本源码](https://github.com/lightvector/KataGo/tree/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb) · [验证方法与限制](VALIDATION.md)

**KataGo Refined 是面向围棋引擎开发者的非官方重构分支。** 多个推理后端原先分别维护输入打包、棋盘对称变换和输出解码。这个分支把其中相同的操作放到一处，并将每个后端的结果与对应的上游版本逐项核对。

对照基线是版本号为 v1.19.0 的上游快照 `7c2d949c`。本次改动聚焦于代码维护和运行可靠性，保留了包内模型权重。尚未做独立的棋力评级。

[编译方法](Compiling.md) · [原版使用手册](README.upstream.md) · [查看源码差异](https://github.com/timesoverr/KataGo-Refined/compare/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb...45e1a4554e8604ac79f73ca8e13983062ac90c24)

## 一次落子能说明什么

假设引擎先旋转棋盘，再交给神经网络。推理结束时，它必须把落子概率和棋盘归属还原到原始坐标，还得单独处理停一手。哪怕只错一个坐标，数值看起来合理，也可能把推荐落点移到另一处。

现在，CUDA/ROCm、OpenCL、Eigen、ONNX Runtime 和 TensorRT 共用 [cpp/neuralnet/nnoutputbatch.h](cpp/neuralnet/nnoutputbatch.h) 中的这部分代码。不同设备依然执行各自的计算内核。开发者修改坐标还原、策略混合或不同模型版本的分数解码时，可以从同一处入手。

| 范围 | 值得查看的代码 | 具体改动 |
|---|---|---|
| 神经网络 | [cpp/neuralnet/winogradweights.h](cpp/neuralnet/winogradweights.h) | Eigen 与 OpenCL 共用卷积权重变换。 |
| 搜索 | [cpp/search/searchmultithreadhelpers.cpp](cpp/search/searchmultithreadhelpers.cpp) | 合并两套遍历流程，保留各自的加锁和完成标记规则。 |
| 对外接口 | [cpp/command/analysishelpers.h](cpp/command/analysishelpers.h) | GTP 与 JSON 分析共用落子限制和模型信息输出。 |
| 模型和训练数据 | [cpp/neuralnet/desc.cpp](cpp/neuralnet/desc.cpp)、[cpp/dataio/numpywrite.cpp](cpp/dataio/numpywrite.cpp) | 修正模型描述符移动时丢失版本信息的问题，规范一维 NPY 数组头。 |

## 对使用者的影响

原有命令和配置文件保留。针对异常输入，有一项明确的行为变化。基线版本在测试中接受了超出范围的 JSON 优先级 `18446744073709551615`，本分支会拒绝该请求并指出错误字段 `priority`。

## 实测结果

- 引擎有效代码从 102,822 行降至 87,375 行，净减 **15,447 行**。新增共享文件已纳入统计，原包文件全部保留。
- 在四条推理路径上固定输入和批量后，共核对 **5,158,080 个浮点值**。每个后端与其上游版本逐字节一致。
- 在四组固定种子的完整对局中，两版各自执黑白双方，共 **982 手**，落子、计分和死活列表一致。

并发批处理的误差统计在部分运行中有波动，两版都通过了上游容差检查。测试条件、平台覆盖和限制见[验证说明](VALIDATION.md)。

## 复核与反馈

在完整克隆的仓库根目录，用 Python 3.9 或更高版本运行下面的命令。脚本直接读取两次 Git 提交中的文件，无需切换分支。

~~~sh
python tools/compare_engine.py
~~~

可以查看[四盘验证棋谱](docs/refined/games/)和[记录的哈希](docs/refined/results.json)。若遇到可复现的差异，请在[本仓库的 Issues](https://github.com/timesoverr/KataGo-Refined/issues) 提供模型名称、推理后端、棋盘尺寸，以及能展示问题的最小公开棋谱或指令序列。请先移除日志中的个人信息和本机路径。

## 致谢

感谢 David J. Wu（lightvector）和 [KataGo 贡献者](https://github.com/lightvector/KataGo/blob/7c2d949c89872bcb040e8ee1189cd3193ee4a3bb/CONTRIBUTORS)。本分支独立维护，保留原有 `LICENSE`、`CONTRIBUTORS` 和第三方声明。官方版本、配置教程和模型下载请参阅[上游项目](https://github.com/lightvector/KataGo)。
