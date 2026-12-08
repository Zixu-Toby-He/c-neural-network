# -*- coding: utf-8 -*-
"""可视化示例 05（用卷积算子处理真实照片）的输出。

读取脚本旁边的 flower.pgm，以及 output/05_conv_operator 下的 blur.pgm / edge.pgm，
生成 05_conv_operator.png：原图、高斯模糊、高频边缘。
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "05_conv_operator")


def 读取PGM(路径):
	"""读取 P5 二进制 PGM，返回 uint8 二维数组。"""
	with open(路径, "rb") as 文件:
		数据 = 文件.read()
	if 数据[:2] != b"P5":
		raise ValueError("不是 P5 格式的 PGM：" + 路径)

	位置 = 2

	def 下一个整数():
		nonlocal 位置
		# 跳过空白和 # 注释
		while 位置 < len(数据):
			字节 = 数据[位置:位置 + 1]
			if 字节 in b" \t\r\n":
				位置 += 1
			elif 字节 == b"#":
				while 位置 < len(数据) and 数据[位置:位置 + 1] != b"\n":
					位置 += 1
			else:
				break
		起点 = 位置
		while 位置 < len(数据) and 数据[位置:位置 + 1].isdigit():
			位置 += 1
		return int(数据[起点:位置])

	宽 = 下一个整数()
	高 = 下一个整数()
	最大灰度 = 下一个整数()
	if 最大灰度 != 255:
		raise ValueError("只支持 8 位 PGM")
	位置 += 1  # 头部与像素数据之间的一个空白字符
	像素 = np.frombuffer(数据[位置:位置 + 宽 * 高], dtype=np.uint8).reshape(高, 宽)
	return 像素


原图 = 读取PGM(os.path.join(基础目录, "flower.pgm"))
模糊 = 读取PGM(os.path.join(输出目录, "blur.pgm"))
边缘 = 读取PGM(os.path.join(输出目录, "edge.pgm"))

图, 轴 = plt.subplots(1, 3, figsize=(13.5, 4.8))
图.suptitle("示例 05：卷积算子处理 128×128 真实照片（scikit-learn 花卉样本）", fontsize=14)

轴[0].imshow(原图, cmap="gray", vmin=0, vmax=255)
轴[0].set_title("原图")
图像1 = None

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
