# -*- coding: utf-8 -*-
"""可视化示例 06（神经网络猴子接橙子）的训练结果。

读取 output/06_monkey_orange 下的
	train.csv      ：每一代的平均奖励与历史最好奖励
	trajectory.csv ：演示局里猴子与橙子的逐步位置
生成：
	06_monkey_orange.png       静态四联图
	06_monkey_orange.gif       演示局动画（C 端推理轨迹，Python 逐帧渲染）
	06_monkey_orange_frames.png 关键帧拼图
"""

import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont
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

# ---------------------------------------------------------------- 静态四联图

图, 轴 = plt.subplots(2, 2, figsize=(13, 9))
图.suptitle("示例 06：神经网络猴子接橙子（进化策略训练）", fontsize=15)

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
图.savefig(os.path.join(输出目录, "06_monkey_orange.png"), dpi=150)

# ---------------------------------------------------------------- 演示动画

画布宽, 画布高 = 560, 380
地面 = 355
左边, 右边 = 40, 520
顶部 = 40


def 映射x(x):
	return 左边 + (x + 1.6) / 3.2 * (右边 - 左边)


def 映射y(y):
	return 地面 - y / 1.7 * (地面 - 顶部)


# 每个橙子：最后一行索引、落地距离、是否接住
橙信息 = {}
for 编号 in 橙子编号:
	索引 = np.where(轨迹["orange_index"] == 编号)[0]
	最后 = 轨迹[索引[-1]]
	距离 = abs(最后["orange_x"] - 最后["monkey_x"])
	橙信息[int(编号)] = {
		"全部索引": 索引,
		"最后索引": int(索引[-1]),
		"接住": bool(距离 <= 0.12),
		"距离": float(距离),
	}

# 背景只画一次，之后每帧复制
背景 = Image.new("RGB", (画布宽, 画布高), "#dbeafe")
画笔 = ImageDraw.Draw(背景)
for y in range(画布高):
	比例 = y / 画布高
	画笔.line(
		[(0, y), (画布宽, y)],
		fill=(int(219 - 30 * 比例), int(234 - 20 * 比例), int(254 - 10 * 比例)),
	)
画笔.ellipse((470, 55, 520, 105), fill="#fef3c7")          # 太阳
画笔.ellipse((70, 70, 140, 100), fill="#f8fafc")            # 云
画笔.ellipse((100, 55, 170, 95), fill="#f8fafc")
画笔.ellipse((330, 90, 390, 115), fill="#f8fafc")
画笔.rectangle((0, 地面, 画布宽, 画布高), fill="#86b96b")
画笔.rectangle((0, 地面, 画布宽, 地面 + 5), fill="#5f8f4a")


def 载入字体(大小):
	for 候选 in (
		r"C:\Windows\Fonts\msyh.ttc",
		r"C:\Windows\Fonts\msyhbd.ttc",
		r"C:\Windows\Fonts\simhei.ttf",
	):
		if os.path.exists(候选):
			return ImageFont.truetype(候选, 大小)
	return ImageFont.load_default()


大字体 = 载入字体(20)
小字体 = 载入字体(15)
消息字体 = 载入字体(28)


def 画猴子(画笔, 像素x):
	y = 地面
	# 身体
	画笔.ellipse((像素x - 13, y - 22, 像素x + 13, y + 2), fill="#8b5a2b")
	# 抬头伸出的两只手
	画笔.line((像素x - 9, y - 20, 像素x - 19, y - 31), fill="#8b5a2b", width=4)
	画笔.line((像素x + 9, y - 20, 像素x + 19, y - 31), fill="#8b5a2b", width=4)
	# 头
	画笔.ellipse((像素x - 12, y - 44, 像素x + 12, y - 20), fill="#a0703c")
	画笔.ellipse((像素x - 16, y - 38, 像素x - 9, y - 31), fill="#8b5a2b")
	画笔.ellipse((像素x + 9, y - 38, 像素x + 16, y - 31), fill="#8b5a2b")
	画笔.ellipse((像素x - 8, y - 39, 像素x + 8, y - 26), fill="#f0d5b0")
	画笔.ellipse((像素x - 5, y - 36, 像素x - 2, y - 33), fill="#1a202c")
	画笔.ellipse((像素x + 2, y - 36, 像素x + 5, y - 33), fill="#1a202c")
	画笔.arc((像素x - 4, y - 33, 像素x + 4, y - 27), 20, 160, fill="#1a202c", width=2)


def 画橙子(画笔, 像素x, 像素y):
	画笔.ellipse((像素x - 9, 像素y - 9, 像素x + 9, 像素y + 9), fill="#f97316", outline="#c2410c", width=2)
	画笔.line((像素x, 像素y - 9, 像素x + 4, 像素y - 15), fill="#15803d", width=3)
	画笔.ellipse((像素x + 2, 像素y - 17, 像素x + 9, 像素y - 12), fill="#22c55e")


帧列表 = []
消息 = None
消息颜色 = "#15803d"
消息到期 = -1.0
上一索引 = -1
帧间隔 = 3

# 按固定间隔采样，并保证最后一帧一定被画到，否则最后一个橙子的结算会漏掉
索引序列 = list(range(0, len(轨迹), 帧间隔))
if 索引序列[-1] != len(轨迹) - 1:
	索引序列.append(len(轨迹) - 1)

for 索引 in 索引序列:
	行 = 轨迹[索引]
	当前时间 = float(行["t"])
	编号 = int(行["orange_index"])

	# 有橙子在这一小段时间里落地，记录结算消息
	for 信息 in 橙信息.values():
		if 上一索引 < 信息["最后索引"] <= 索引:
			消息 = "接住 +1！" if 信息["接住"] else "漏掉了…"
			消息颜色 = "#15803d" if 信息["接住"] else "#b91c1c"
			消息到期 = 当前时间 + 0.9

	帧 = 背景.copy()
	画笔 = ImageDraw.Draw(帧)

	# 猴子走过的轨迹
	猴点 = [(映射x(轨迹[i]["monkey_x"]), 地面 - 2) for i in range(0, 索引 + 1, 2)]
	if len(猴点) >= 2:
		画笔.line(猴点, fill="#c8a27a", width=2)

	# 当前橙子的下落轨迹
	橙轨迹索引 = [i for i in 橙信息[编号]["全部索引"] if i <= 索引]
	橙点 = [(映射x(轨迹[i]["orange_x"]), 映射y(轨迹[i]["orange_y"])) for i in 橙轨迹索引]
	if len(橙点) >= 2:
		画笔.line(橙点, fill="#fdba74", width=2)

	画猴子(画笔, 映射x(float(行["monkey_x"])))
	画橙子(画笔, 映射x(float(行["orange_x"])), 映射y(float(行["orange_y"])))

	已结算 = [信息 for 信息 in 橙信息.values() if 信息["最后索引"] <= 索引]
	得分 = sum(1 for 信息 in 已结算 if 信息["接住"])
	画笔.text((16, 12), f"已接住 {得分} / {len(橙子编号)}", font=大字体, fill="#1a202c")
	画笔.text((16, 40), f"t = {当前时间:.2f}s", font=小字体, fill="#4a5568")

	if 消息 is not None and 当前时间 < 消息到期:
		画笔.text((画布宽 // 2, 85), 消息, font=消息字体, fill=消息颜色, anchor="mm")

	帧列表.append(帧)
	上一索引 = 索引

# 结尾多停留 1 秒
for _ in range(20):
	帧列表.append(帧列表[-1].copy())

GIF路径 = os.path.join(输出目录, "06_monkey_orange.gif")
帧列表[0].save(
	GIF路径,
	save_all=True,
	append_images=帧列表[1:],
	duration=50,
	loop=0,
	optimize=True,
)

# 关键帧拼图
关键索引 = np.linspace(0, len(帧列表) - 21, 6).astype(int)
缩略图 = [帧列表[i].resize((280, 190), Image.LANCZOS) for i in 关键索引]
拼图 = Image.new("RGB", (280 * 3, 190 * 2), "white")
for 序号, 缩略 in enumerate(缩略图):
	拼图.paste(缩略, ((序号 % 3) * 280, (序号 // 3) * 190))
拼图路径 = os.path.join(输出目录, "06_monkey_orange_frames.png")
拼图.save(拼图路径)

print("已生成：", os.path.join(输出目录, "06_monkey_orange.png"))
print("已生成：", GIF路径)
print("已生成：", 拼图路径)
