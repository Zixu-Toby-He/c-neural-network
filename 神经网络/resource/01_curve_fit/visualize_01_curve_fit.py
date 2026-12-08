# -*- coding: utf-8 -*-
"""可视化示例 01（曲线拟合）的训练结果。

读取可执行文件旁边 output/01_curve_fit 下的
	predict.csv：目标值、预测值、两层隐藏单元激活
	train.csv  ：每 8 轮记录一次的平方误差
生成 01_curve_fit.png，包含拟合曲线、误差曲线和两层隐藏激活热力图。
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# Windows 上优先使用中文字体，避免标题变成方块
matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "01_curve_fit")
预测文件 = os.path.join(输出目录, "predict.csv")
训练文件 = os.path.join(输出目录, "train.csv")

预测 = np.genfromtxt(预测文件, delimiter=",", names=True)
训练 = np.genfromtxt(训练文件, delimiter=",", names=True)

# 收集两层的列名：h1_* 是第一隐藏层，h2_* 是第二隐藏层
第一隐藏列 = [名 for 名 in 预测.dtype.names if 名.startswith("h1_")]
第二隐藏列 = [名 for 名 in 预测.dtype.names if 名.startswith("h2_")]
第一隐藏 = np.array([预测[名] for 名 in 第一隐藏列])
第二隐藏 = np.array([预测[名] for 名 in 第二隐藏列])

图, 轴 = plt.subplots(2, 2, figsize=(13, 8.5))
图.suptitle("示例 01：用向量算子拟合衰减振荡曲线", fontsize=15)

# 左上：目标曲线与网络预测
轴[0][0].plot(预测["x"], 预测["y_aim"], color="#2b6cb0", linewidth=2.2, label="目标函数")
轴[0][0].plot(预测["x"], 预测["y_prd"], "--", color="#c53030", linewidth=2, label="网络预测")
轴[0][0].set_title("拟合曲线")
轴[0][0].set_xlabel("x")
轴[0][0].set_ylabel("y")
轴[0][0].legend()
轴[0][0].grid(alpha=0.3)

# 右上：训练误差（对数纵轴），横轴是训练轮次
轴[0][1].semilogy(训练["i"], 训练["diff"], color="#2f855a", linewidth=1.8)
轴[0][1].set_title("训练误差下降曲线")
轴[0][1].set_xlabel("训练轮次")
轴[0][1].set_ylabel("平方误差之和（对数）")
轴[0][1].grid(alpha=0.3, which="both")

# 左下 / 右下：两层隐藏单元在“输入 x”这条轴上的激活热力图
for 位置, 激活, 标题 in (
	((1, 0), 第一隐藏, "第一隐藏层 10 个 tanh 单元的激活"),
	((1, 1), 第二隐藏, "第二隐藏层 10 个 tanh 单元的激活"),
):
	图像 = 轴[位置[0]][位置[1]].imshow(
		激活,
		aspect="auto",
		origin="lower",
		cmap="RdBu_r",
		vmin=-1.0,
		vmax=1.0,
		extent=[预测["x"][0], 预测["x"][-1], 0, 激活.shape[0]],
	)
	轴[位置[0]][位置[1]].set_title(标题)
	轴[位置[0]][位置[1]].set_xlabel("x")
	轴[位置[0]][位置[1]].set_ylabel("隐藏单元编号")
	图.colorbar(图像, ax=轴[位置[0]][位置[1]], fraction=0.046, pad=0.03)

图.tight_layout(rect=[0, 0, 1, 0.95])
输出图片 = os.path.join(输出目录, "01_curve_fit.png")
图.savefig(输出图片, dpi=150)
print("已生成：", 输出图片)
