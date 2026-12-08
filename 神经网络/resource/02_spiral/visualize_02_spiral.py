# -*- coding: utf-8 -*-
"""可视化示例 02（三臂螺旋分类）的训练结果。

读取 output/02_spiral 下的
	grid.csv   ：[-1.25, 1.25]^2 网格上的三类概率与预测类别
	samples.csv：训练样本坐标与真实类别
	train.csv  ：训练误差
生成 02_spiral.png，展示样本分布、决策区域、第一类概率面和误差曲线。
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "02_spiral")

网格 = np.genfromtxt(os.path.join(输出目录, "grid.csv"), delimiter=",", names=True)
样本 = np.genfromtxt(os.path.join(输出目录, "samples.csv"), delimiter=",", names=True)
训练 = np.genfromtxt(os.path.join(输出目录, "train.csv"), delimiter=",", names=True)

# 网格是按行优先写入的：外层循环 y，内层循环 x
x值 = np.unique(网格["x"])
y值 = np.unique(网格["y"])
网格宽度 = len(x值)
网格高度 = len(y值)
预测类别 = 网格["prd"].reshape(网格高度, 网格宽度)
第一类概率 = 网格["p0"].reshape(网格高度, 网格宽度)
范围 = [x值[0], x值[-1], y值[0], y值[-1]]

类别颜色 = ["#e53e3e", "#38a169", "#3182ce"]
区域颜色 = ListedColormap(["#feb2b2", "#9ae6b4", "#bee3f8"])

图, 轴 = plt.subplots(2, 2, figsize=(12.5, 11))
图.suptitle("示例 02：三臂螺旋分类（softmax 作为激励算子参与建网）", fontsize=15)

# 左上：真实训练样本
for 类别 in range(3):
	掩码 = 样本["aim"] == 类别
	轴[0][0].scatter(
		样本["x"][掩码], 样本["y"][掩码],
		s=22, color=类别颜色[类别], edgecolor="black", linewidth=0.4,
		label=f"类别 {类别}",
	)
轴[0][0].set_title("训练样本（3 类，每类 40 个）")
轴[0][0].set_xlim(范围[0], 范围[1])
轴[0][0].set_ylim(范围[2], 范围[3])
轴[0][0].set_aspect("equal")
轴[0][0].legend(loc="upper right")
轴[0][0].grid(alpha=0.3)

# 右上：网络在整个平面上预测出的类别区域
轴[0][1].imshow(
	预测类别, origin="lower", extent=范围, cmap=区域颜色,
	interpolation="nearest", aspect="equal",
)
for 类别 in range(3):
	掩码 = 样本["aim"] == 类别
	轴[0][1].scatter(
		样本["x"][掩码], 样本["y"][掩码],
		s=18, color=类别颜色[类别], edgecolor="black", linewidth=0.4,
	)
轴[0][1].set_title("预测类别区域")
轴[0][1].grid(alpha=0.2)

# 左下：类别 0 的概率面，能看出 softmax 输出的连续过渡
概率图 = 轴[1][0].imshow(
	第一类概率, origin="lower", extent=范围, cmap="magma",
	interpolation="bilinear", aspect="equal",
)
轴[1][0].set_title("softmax 输出的第 0 类概率")
图.colorbar(概率图, ax=轴[1][0], fraction=0.046, pad=0.03)

# 右下：训练误差
轴[1][1].semilogy(训练["i"], 训练["diff"], color="#2f855a", linewidth=1.8)
轴[1][1].set_title("训练误差下降曲线")
轴[1][1].set_xlabel("训练轮次")
轴[1][1].set_ylabel("平方误差之和（对数）")
轴[1][1].grid(alpha=0.3, which="both")

图.tight_layout(rect=[0, 0, 1, 0.95])
输出图片 = os.path.join(输出目录, "02_spiral.png")
图.savefig(输出图片, dpi=150)
print("已生成：", 输出图片)
