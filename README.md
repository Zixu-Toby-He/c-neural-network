# c-neural-network

基于 CPU 的轻量级 C 语言神经网络实现。核心代码位于 `神经网络/sc/neural`，使用中文标识符编写 API。

这一版做了一次结构性重构：**把“矩阵乘法”和“激励函数”统一成同一种类型——向量算子（vector operator）**。
全连接层、残差连接、多分支、甚至卷积，都变成同一套接口上的组合，推理、参数绑定、随机初始化、
二进制保存也只需要各写一份递归实现。

## 核心概念：向量算子

> 向量算子 = 一个“用输入向量计算输出向量”的计算单元。

| 种类 | 计算 | 典型用途 |
| --- | --- | --- |
| 矩阵算子 | 输出 = W · 输入 + b | 全连接层主体；把 W 写成带状就是卷积 |
| 激励算子 | 输出 = f(输入) | sigmoid、tanh、relu、softmax 等 |
| 串联算子 | 依次经过每个子算子 | 层与层串联 |
| 拼接算子 | 各子算子的输出首尾相接 | 多分支、多头输出 |
| 残差算子 | 主路(输入) + 旁路(输入) | 残差连接 |

于是：

```text
一个全连接层   = 串联[ 矩阵, 激励 ]
三层全连接网络 = 串联[ 层1, 层2, 层3 ]
带旁路的块     = 残差[ 主路, 旁路 ]
两个分支合并   = 拼接[ 支路1, 支路2 ]
一次 3x3 卷积  = 矩阵（只有 3 条对角线非零）
```

因为所有节点都是 `向量算子_t`，所以可以任意嵌套。`softmax` 也因此变成了一个真正的算子：
它可以直接作为最后一层的激励参与建网、参与训练，不再需要在训练代码外面单独补一步。

> 注意：算子图按“树”管理，每个算子实例只应挂在一个位置（所有权会随父节点转移）。
> 如果要让两处使用同样的结构，请分别创建两个实例——示例 05 里两条模糊支路就是这么做的。

### 一个例子

```c
#include "neural.h"

// 2 维输入 -> 8 维隐层（relu）-> 8 维输出
向量算子_t* 矩阵1 = 向量算子_新建_矩阵(2, 8);
向量算子_t* relu  = 向量算子_新建_激励(relu激励函数, 8, NULL);
向量算子_t* 主路子算子[2] = { 矩阵1, relu };
向量算子_t* 主路 = 向量算子_新建_串联(主路子算子, 2);

// 一条 2 -> 8 的旁路，和主路相加
向量算子_t* 旁路矩阵 = 向量算子_新建_矩阵(2, 8);
向量算子_t* 旁路 = 向量算子_新建_串联(
    (向量算子_t*[]){ 旁路矩阵, 向量算子_新建_激励(线性激励函数, 8, NULL) },
    2
);
向量算子_t* 残差 = 向量算子_新建_残差(主路, 旁路);

// 网络接管整棵算子图，并把所有参数收拢到一块连续内存里
神经网络_t* 网络 = 神经网络_新建(残差);
神经网络_随机初始化(网络, 2026, 1.0);

double 输入[2] = { 0.35, -0.2 };
double 输出[8];
推理计算(网络, 输出, 输入);
```

## 项目特点

- 纯 C 实现（GNU11），`double` 精度，无第三方依赖。
- 向量算子把矩阵、激励和组合关系统一到一种类型上，可以自由布线。
- 任意算子图都可以做推理，也可以把全部参数当作一个长向量来训练。
- 同时提供两种训练器：
  - `训练_带日志`：经典的固定步长梯度下降 + 回溯线搜索；
  - `训练_Adam`：同样的有限差分梯度，改用 Adam 自适应步长，适合曲率差异大的小网络。
- 二进制模型会保存整棵算子图，读回来即可直接推理或继续训练。
- 内置线性、绝对值、平方、三次方、指数、sigmoid、tanh、ReLU、LeakyReLU、CELU、ELU、Softmax 等激励函数。
- Makefile 自动发现 `sc/main` 下的示例并构建，支持 Windows 与 Linux。

## 目录结构

```text
.
├── README.md
├── LICENSE
└── 神经网络
    ├── Makefile
    ├── resource                    # 各示例的可视化脚本与只读输入
    │   ├── 01_curve_fit
    │   ├── 02_spiral
    │   ├── 04_infer_bin            # 示例 04 读取的手算模型
    │   ├── 05_conv_operator
    │   └── handwritten_digits_2561286410
    ├── 结果展示                     # 已生成的图表、权重、训练日志
    └── sc
        ├── common
        │   ├── demo_util.c         # 示例共用的路径 / 输出目录工具
        │   └── demo_util.h
        ├── neural
        │   ├── include
        │   │   ├── activate.h
        │   │   ├── dataset.h
        │   │   ├── math_base.h
        │   │   ├── neural.h
        │   │   └── vector_op.h     # 向量算子
        │   └── src
        │       ├── activate.c
        │       ├── dataset.c
        │       ├── math_base.c
        │       ├── neural.c
        │       └── vector_op.c
        └── main
            ├── 01_curve_fit
            ├── 02_spiral
            ├── 03_handmade_graph
            ├── 04_infer_bin
            ├── 05_conv_operator
            └── handwritten_digits_2561286410
```

## 环境要求

- Windows：MinGW-w64，并使用其工具链中的 `mingw32-make.exe`
- Linux：GNU Make
- GCC（建议 GCC 10+，需要支持 UTF-8 中文标识符）
- C 标准：GNU11
- 数学库：`libm`
- Python 可视化脚本按需使用 `numpy`、`matplotlib`、`pandas`、`opencv-python`；手写数字示例的 `fetch.py` 还需要 `scikit-learn`

编码注意事项：

- 源码中包含中文标识符，请确保文件以 UTF-8 保存。
- Windows 下 Makefile 会自动切换控制台到 UTF-8。
- Linux 下建议使用支持 UTF-8 中文标识符的 GCC。

## 构建

进入 Makefile 所在目录：

```powershell
cd 神经网络
mingw32-make.exe
```

Linux 下使用 `make`。构建完成后会生成：

- Windows：`run/windows/neural.dll` 和示例 `.exe`
- Linux：`run/linux/libneural.so` 和示例可执行文件

只构建核心动态库：

```powershell
mingw32-make.exe neural
```

查看构建环境、清理产物：

```powershell
mingw32-make.exe env-info
mingw32-make.exe clean
```

## 运行示例

`make` 会自动为 `sc/main` 下每个目录生成同名构建目标与 `run-<示例名>` 运行目标。
所有训练类示例的输出都写在 `run/<平台>/output/<示例名>/` 下，互不覆盖。

| 示例 | 一句话说明 | 是否需要训练 |
| --- | --- | --- |
| `01_curve_fit` | 显式搭算子图拟合衰减振荡曲线（Adam） | 是，约 7 秒 |
| `02_spiral` | 三臂螺旋分类，softmax 作为激励算子参与建网 | 是，约 20 秒（含网格写盘） |
| `03_handmade_graph` | 手算权重搭“数学计算器”，并保存二进制模型 | 否 |
| `04_infer_bin` | 纯推理程序：读取示例 03 的模型直接推理 | 否 |
| `05_conv_operator` | 把卷积、残差、拼接写成算子图做图像滤波 | 否 |
| `handwritten_digits_2561286410` | 独立的 256-128-64-10 手写数字示例 | 是 |

默认示例（`make run`）是曲线拟合：

```powershell
mingw32-make.exe run
```

也可以单独运行：

```powershell
mingw32-make.exe run-01_curve_fit          # 拟合曲线
mingw32-make.exe run-02_spiral             # 螺旋分类
mingw32-make.exe run-03_handmade_graph     # 生成手算模型
mingw32-make.exe run-04_infer_bin          # 读取上一步的模型
mingw32-make.exe run-05_conv_operator      # 卷积滤波
```

### 01 曲线拟合

用三个“矩阵 + 激励”层显式拼出算子图，拟合 `y = sin(1.6x)·e^(-0.18x) + 0.1`：

```text
串联[ 矩阵 1->10, tanh ] -> 串联[ 矩阵 10->10, tanh ] -> 串联[ 矩阵 10->1, 线性 ]
```

默认用 Adam 训练 4000 次迭代，误差可以压到 `2e-5` 量级。
可以在命令行覆盖迭代次数与学习率：

```powershell
.\run\windows\01_curve_fit.exe 8000 0.01
```

### 02 螺旋分类

用旧式的“层数 + 每层宽度”接口建网，但最后一层激励是 `softmax`：

```text
2 --矩阵 x tanh--> 12 --矩阵 x softmax--> 3
```

训练 3000 轮后训练集准确率 100%，并在 `[-1.25, 1.25]²` 网格上写出三类概率与预测类别。
该示例还会把 `model.bin` 读回来再做一次推理，验证整棵算子图能被完整还原。

### 03 手算权重搭“数学计算器”

利用 ReLU 网络的恒等式：

```text
|x|      = relu(x) + relu(-x)
|x-y|    = relu(x-y) + relu(y-x)
max(x,y) = (x + y + |x-y|) / 2
min(x,y) = (x + y - |x-y|) / 2
```

手写一张 2→8→5 的矩阵，再挂一条 2→1→sigmoid 的比较器支路，用拼接算子合流：

```text
拼接[
    串联[ 矩阵 2->8, relu, 矩阵 8->5 ],   // max, min, |x|, |x-y|, |x+y|
    串联[ 矩阵 2->1, sigmoid ]            // 4(x-y) 的比较结果
]
```

所有参数由公式直接写出，测试点上最大误差约 `1.7e-16`。程序会把整棵算子图保存为
`output/03_handmade_graph/model.bin`。

### 04 纯推理

这个程序没有训练代码，只读取 `resource/04_infer_bin/handmade_model.bin`（示例 03 生成的模型），
还原算子图后直接推理，用来演示“模型结构和参数一起序列化”的部署方式。

### 05 卷积 = 结构化的矩阵算子

把 8x8 图像展成 64 维向量，行方向与列方向各写一个 [1/4, 1/2, 1/4] 的模糊矩阵，
两者串联得到可分离高斯模糊；再用残差算子做“模糊图 − 原图”，取绝对值得到高频边缘：

```text
拼接[
    串联[ 行模糊, 列模糊 ],
    串联[ 残差( 主路 = -单位阵, 旁路 = 行模糊 -> 列模糊 ), 绝对值 ]
]
```

这个示例说明：矩阵算子不一定是全连接，卷积只是权重更稀疏、更有规律的矩阵。

### 手写数字 256-128-64-10

该示例保留为独立的教学程序：它自带一套 Adam 反向传播训练流程，不依赖 `sc/neural` 的算子接口。

```powershell
mingw32-make.exe run-handwritten_digits_2561286410
```

运行前需要准备 `resource/handwritten_digits_2561286410/input` 下的二进制输入文件。
仓库已包含可直接使用的输入文件；如需重新生成：

```powershell
cd 神经网络/resource/handwritten_digits_2561286410
python fetch.py
python resize.py
python transform.py
```

`fetch.py` 从 `sklearn.datasets.load_digits` 扩充数据集，`resize.py` 统一为 16x16 灰度图，
`transform.py` 按标签生成 `{label}_test.bin`、`{label}_predict.bin` 和 `{label}_predict_dir.txt`。

## 可视化

可视化脚本位于 `resource/<示例名>/`，构建时会被复制到运行目录。运行 C 程序生成 CSV 后：

```powershell
python run/windows/visualize_01_curve_fit.py
python run/windows/visualize_02_spiral.py
python run/windows/visualize_05_conv_operator.py
```

图片会写到对应的 `run/<平台>/output/<示例名>/` 目录。`神经网络/结果展示` 中保存了已生成的结果，
不编译也能直接查看。

## 示例输出

训练类示例会在 `run/<平台>/output/<示例名>/` 下生成：

- `train.csv`：训练日志，列 `i,diff`。
- `predict.csv` / `grid.csv` / `samples.csv`：推理结果或可视化用的中间数据。
- `weights.txt`：按算子树缩进打印的文本权重。
- `model.bin`：二进制模型，包含整棵算子图。
- `*.png`：由 Python 脚本生成的图。

`weights.txt` 现在直接描述算子树，例如：

```text
# 向量算子网络
# 输入维数: 2
# 输出维数: 6
# 参数个数: 72
# 节点个数: 9

拼接算子 2 -> 6
  串联算子 2 -> 5
    矩阵算子 2 -> 8，参数 24
      1.0000e+00  0.0000e+00  0.0000e+00
      ...
    激励算子 8 -> 8
    ...
```

## 二进制模型格式（VOP1）

```text
文件头："VOP1" + uint32 版本号(=1)
节点（递归）：
    uint8  种类（1 矩阵 / 2 激励 / 3 串联 / 4 拼接 / 5 残差）
    uint8  保留[3]
    uint32 输入维数
    uint32 输出维数
    uint32 短名长度 + char 短名[]
    矩阵：     uint32 参数个数 + double 参数[]      // 行主序，每行最后一个是偏置
    激励：     uint8  是否有调节参数 + [double 调节参数]
    串联/拼接：uint32 子算子个数 + 节点 × N
    残差：     主路节点 + 旁路节点
```

短名在 `activate.c` 里注册（`sgmd`、`tanh`、`relu`、`sfmx` 等），读取时按短名还原激励函数。
短名没有注册过的自定义激励函数无法写入二进制模型，程序会明确报错。

## 核心 API 概览

### 向量算子（`vector_op.h`）

- `向量算子_新建_矩阵(...)`、`向量算子_新建_矩阵_借参数(...)`
- `向量算子_新建_激励(...)`、`向量算子_新建_激励_按短名(...)`
- `向量算子_新建_串联(...)`、`向量算子_新建_拼接(...)`、`向量算子_新建_残差(...)`
- `向量算子_推理(...)`
- `向量算子_参数个数(...)`、`向量算子_初始化参数(...)`、`向量算子_绑定参数(...)`
- `向量算子_节点个数(...)`、`向量算子_收集输出缓存(...)`
- `向量算子_描述(...)`、`向量算子_写入文本(...)`
- `向量算子_写入文件(...)`、`向量算子_读取文件(...)`、`向量算子_销毁(...)`

### 神经网络（`neural.h`）

- `神经网络_新建(...)`：由一棵算子图建网络，并收拢参数。
- `新建神经网络(...)`：旧式“层数 + 每层宽度 + 每层激励”的便捷构造。
- `推理计算(...)`、`神经网络_误差(...)`
- `训练(...)`、`训练_带日志(...)`、`训练_Adam(...)`
- `神经网络_随机初始化(...)`、`神经网络_清零参数(...)`
- `写入到bin文件(...)`、`从bin文件读取(...)`、`写入到txt文件(...)`
- `销毁神经网络(...)`

### 数据集（`dataset.h`）

- `数据集_新建(...)`、`数据集_获取一组自变量参数(...)`、`数据集_获取一组函数值参数(...)`
- `数据集_str(...)`、`数据集_repr(...)`、`数据集_销毁(...)`

### 激活函数（`activate.h`）

- `线性激励函数`、`绝对值激励函数`、`平方激励函数`、`三次方激励函数`
- `指数激励函数`、`指数减一激励函数`
- `sigmoid激励函数`、`tanh激励函数`
- `relu激励函数`、`leakyrelu激励函数`、`celu激励函数`、`elu激励函数`
- `softmax归一化函数`
- `新引入激励函数(...)`、`获取激活函数名称(...)`、`获取激活函数短名(...)`
- `激励函数_按短名(...)`、`激励函数_按名称(...)`

### 数学工具（`math_base.h`）

向量长度、两点距离、单位化、固定长度方向化、数值梯度、凸凹性、梯度下降求解。

## 新增示例程序

1. 在 `神经网络/sc/main` 下新建目录，例如 `my_demo`。
2. 放入 `main.c`，按需包含：

```c
#include "demo_util.h"
#include "neural.h"
#include "dataset.h"
```

3. 构建并运行：

```powershell
mingw32-make.exe my_demo
mingw32-make.exe run-my_demo
```

`demo_util.h` 提供 `获取程序目录`、`拼接路径`、`准备子输出目录` 等工具，
每个示例都会自动链接一份 `sc/common/demo_util.c`。

## 许可证

本项目使用 MIT License，详见 [LICENSE](LICENSE)。
