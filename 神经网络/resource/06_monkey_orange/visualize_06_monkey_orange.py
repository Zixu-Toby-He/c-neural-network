# -*- coding: utf-8 -*-
"""可视化示例 06（神经网络猴子接橙子）的训练结果。

读取 output/06_monkey_orange 下的
	train.csv      ：每一代的平均奖励与历史最好奖励
	trajectory.csv ：演示局里猴子与橙子的逐步位置
生成 06_monkey_orange.png：训练曲线、橙子轨迹、猴子/橙子时间线、接球距离。
"""

import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

matplotlib.rcParams["font.sans-serif"] = ["Microsoft YaHei", "SimHei", "DejaVu Sans"]
matplotlib.rcParams["axes.unicode_minus"] = False

基础目录 = os.path.dirname(os.path.abspath(__file__))
输出目录 = os.path.join(基础目录, "output", "06_monkey_orange")

训练 = np.genfromtxt(os.path.join(输出目录, "train.csv"), delimiter=",", names=True)
轨迹 = np.genfromtxt(os.path.join(输出目录, "trajectory.csv"), delimiter=",", names=True)

橙子编号 = np.unique(轨迹["orange_index"]).astype(int)
颜色 = ["#dd6b20", "#3182ce", "#38a169"]

图, 轴 = plt.subplots(2, 2, figsize=(13, 9))
图.suptitle("示例 06：神经网络猴子接橙子（进化策略训练）", fontsize=15)

# 左上：每一代的平均奖励（做 10 代滑动平均，单代评估噪声很大）与历史最好奖励
滑动窗口 = 10
平均奖励 = np.convolve(训练["mean"], np.ones(滑动窗口) / 滑动窗口, mode="valid")
滑动代数 = 训练["gen"][滑动窗口 - 1:]
轴[0][0].plot(滑动代数, 平均奖励, color="#4a5568", linewidth=1.6, label="当代平均（10 代滑动）")
轴[0][0].plot(训练["gen"], 训练["best"], color="#c53030", linewidth=2.0, label="历史最好")
轴[0][0].axhline(3.0, color="#2f855a", linestyle="--", linewidth=1.0, label="满分 3")
轴[0][0].set_title("进化训练曲线")
轴[0][0].set_xlabel("代数")
轴[0][0].set_ylabel("平均奖励")
轴[0][0].set_ylim(-3.2, 3.4)
轴[0][0].legend(loc="lower right", fontsize=9)
轴[0][0].grid(alpha=0.3)

# 右上：橙子的下落轨迹（x-y 平面），标出接住/漏掉
for 序号, 编号 in enumerate(橙子编号):
	掩码 = 轨迹["orange_index"] == 编号
	子轨迹 = 轨迹[掩码]
	轴[0][1].plot(
		子轨迹["orange_x"], 子轨迹["orange_y"],
		color=颜色[序号 % len(颜色)], linewidth=1.2, alpha=0.75,
		label=f"橙子 {编号}",
	)
	最后 = 子轨迹[-1]
	距离 = abs(最后["orange_x"] - 最后["monkey_x"])
	接住 = 距离 <= 0.12
	轴[0][1].scatter(
		[最后["orange_x"]], [最后["orange_y"]],
		marker="o" if 接住 else "x", s=70,
		color="#2f855a" if 接住 else "#c53030", zorder=5,
	)
轴[0][1].axhline(0.0, color="#4a5568", linewidth=1.0)
轴[0][1].axhline(0.15, color="#4a5568", linestyle=":", linewidth=1.0)
轴[0][1].set_title("演示局：橙子下落轨迹（绿圈=接住，红叉=漏掉）")
轴[0][1].set_xlabel("水平位置")
轴[0][1].set_ylabel("高度")
轴[0][1].set_xlim(-1.6, 1.6)
轴[0][1].set_ylim(-0.05, 1.7)
轴[0][1].legend(loc="upper right", fontsize=9)
轴[0][1].grid(alpha=0.3)

# 左下：猴子位置与橙子水平位置随时间变化，能看出“迎上去”
轴[1][0].plot(轨迹["t"], 轨迹["monkey_x"], color="#2d3748", linewidth=2.0, label="猴子位置")
for 序号, 编号 in enumerate(橙子编号):
	掩码 = 轨迹["orange_index"] == 编号
	子轨迹 = 轨迹[掩码]
	轴[1][0].plot(
		子轨迹["t"], 子轨迹["orange_x"],
		color=颜色[序号 % len(颜色)], linewidth=1.2, linestyle="--", alpha=0.8,
		label=f"橙子 {编号} 水平位置",
	)
轴[1][0].set_title("猴子与橙子的水平位置")
轴[1][0].set_xlabel("时间（秒）")
轴[1][0].set_ylabel("水平位置")
轴[1][0].legend(loc="upper right", fontsize=8, ncol=2)
轴[1][0].grid(alpha=0.3)

# 右下：每个橙子落地时猴子与它的距离
距离列表 = []
标签列表 = []
for 编号 in 橙子编号:
	子轨迹 = 轨迹[轨迹["orange_index"] == 编号]
	最后 = 子轨迹[-1]
	距离列表.append(abs(最后["orange_x"] - 最后["monkey_x"]))
	标签列表.append(f"橙子 {编号}")
柱 = 轴[1][1].bar(标签列表, 距离列表, color=["#2f855a" if 值 <= 0.12 else "#c53030" for 值 in 距离列表])
轴[1][1].axhline(0.12, color="#dd6b20", linestyle="--", linewidth=1.2, label="接住阈值 0.12")
轴[1][1].set_title("橙子落到篮子高度时的水平距离")
轴[1][1].set_ylabel("距离")
轴[1][1].set_ylim(0, max(0.3, max(距离列表) * 1.2))
轴[1][1].legend(loc="upper right")
轴[1][1].bar_label(柱, fmt="%.3f", padding=2)
轴[1][1].grid(alpha=0.3, axis="y")

图.tight_layout(rect=[0, 0, 1, 0.95])
输出图片 = os.path.join(输出目录, "06_monkey_orange.png")
图.savefig(输出图片, dpi=150)
print("已生成：", 输出图片)
