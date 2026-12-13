# -*- coding: utf-8 -*-
"""可视化示例 05（用卷积算子处理真实照片）的输出。

读取脚本旁边的 flower.png，以及 output/05_conv_operator 下的 blur.png / edge.png，
生成 05_conv_operator.png：原图、高斯模糊、高频边缘。
"""

import os

import numpy as np
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "05_conv_operator")


def 读取灰度PNG(路径):
	return np.array(Image.open(路径).convert("L"))


原图 = 读取灰度PNG(os.path.join(基础目录, "flower.png"))
模糊 = 读取灰度PNG(os.path.join(输出目录, "blur.png"))
边缘 = 读取灰度PNG(os.path.join(输出目录, "edge.png"))

图, 轴 = plt.subplots(1, 3, figsize=(13.5, 4.8))
图.suptitle("示例 05：卷积算子处理 128×128 真实照片（scikit-learn 花卉样本）", fontsize=14)

轴[0].imshow(原图, cmap="gray", vmin=0, vmax=255)
轴[0].set_title("原图")

轴[1].imshow(模糊, cmap="gray", vmin=0, vmax=255)
轴[1].set_title("3×3 高斯模糊（冻结卷积核）")

图像2 = 轴[2].imshow(边缘, cmap="inferno")
轴[2].set_title("高频边缘：|模糊 − 原图|")

for 位置, 轴对象 in enumerate(轴):
	轴对象.set_xticks([])
	轴对象.set_yticks([])
	if 位置 == 2:
		图.colorbar(图像2, ax=轴对象, fraction=0.046, pad=0.03)

图.tight_layout(rect=[0, 0, 1, 0.93])
输出图片 = os.path.join(输出目录, "05_conv_operator.png")
图.savefig(输出图片, dpi=150)
print("已生成：", 输出图片)
