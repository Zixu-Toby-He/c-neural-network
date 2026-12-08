# -*- coding: utf-8 -*-
"""可视化示例 05（把卷积写成矩阵算子）的输出。

读取 output/05_conv_operator/feature_maps.csv（三行 8x8 像素），
生成 05_conv_operator.png：原图、可分离高斯模糊、以及高频边缘强度。
"""

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "05_conv_operator")
特征文件 = os.path.join(输出目录, "feature_maps.csv")

面板 = {}
with open(特征文件, "r", newline="", encoding="utf-8") as 文件:
	读取器 = csv.reader(文件)
	next(读取器)  # 跳过表头
	for 行 in 读取器:
		面板[行[0]] = np.array([float(值) for 值 in 行[1:]]).reshape(8, 8)

图, 轴 = plt.subplots(1, 3, figsize=(12, 4.2))
图.suptitle("示例 05：卷积 = 结构化的矩阵算子", fontsize=15)

条目 = (
	("original", "原图", "gray", None),
	("blur", "可分离高斯模糊", "gray", None),
	("edge", "高频边缘强度", "inferno", None),
)
for 位置, (键, 标题, 配色, _) in enumerate(条目):
	图像 = 轴[位置].imshow(面板[键], cmap=配色, origin="upper")
	轴[位置].set_title(标题)
	轴[位置].set_xticks(range(8))
	轴[位置].set_yticks(range(8))
	轴[位置].set_xticklabels([])
	轴[位置].set_yticklabels([])
	轴[位置].grid(color="white", alpha=0.35, linewidth=0.8)
	for 行 in range(8):
		for 列 in range(8):
			值 = 面板[键][行][列]
			轴[位置].text(
				列, 行, f"{值:.1f}",
				ha="center", va="center", fontsize=7,
				color="white" if 键 == "edge" else "black",
			)
	图.colorbar(图像, ax=轴[位置], fraction=0.046, pad=0.03)

图.tight_layout(rect=[0, 0, 1, 0.92])
输出图片 = os.path.join(输出目录, "05_conv_operator.png")
图.savefig(输出图片, dpi=150)
print("已生成：", 输出图片)
