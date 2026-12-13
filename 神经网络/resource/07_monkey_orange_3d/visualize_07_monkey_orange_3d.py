# -*- coding: utf-8 -*-
"""可视化示例 07（第一人称 3D 猴子接橙子）。

C 端只负责物理与策略推理，输出：
	scene.csv      ：高台位置、橙子半径、接住高度等场景参数
	trajectory.csv ：每一帧猴子的位置/朝向、橙子位置、当前得分
	imitation.csv  ：行为克隆的损失曲线

Python 端用 numpy + Pillow 写了一个轻量的软件 3D 渲染器，输出左右分屏：
	左：猴子第一人称（朝向跟随随动系 x 轴，固定 18° 俯仰）
	右：投掷者视角（站在高台上，视线取橙子与猴子方向的角平分线，
	    视场角按两者夹角自适应，保证橙子和猴子都在画面里）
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
输出目录 = os.path.join(基础目录, "output", "07_monkey_orange_3d")

轨迹 = np.genfromtxt(os.path.join(输出目录, "trajectory.csv"), delimiter=",", names=True)
场景 = {}
with open(os.path.join(输出目录, "scene.csv"), "r", encoding="utf-8") as 文件:
	for 行 in 文件:
		键, 值 = 行.strip().split(",")
		场景[键] = float(值)

平台x = 场景["platform_x"]
平台y = 场景["platform_y"]
平台高 = 场景["platform_height"]
橙子半径 = 场景["orange_radius"]
接住高度 = 场景["catch_height"]
接住半径 = 场景["catch_radius"]
橙子总数 = int(场景["total_oranges"])

# ---------------------------------------------------------------- 静态分析图

图, 轴 = plt.subplots(1, 3, figsize=(15, 4.6))
图.suptitle("示例 07：第一人称 3D 猴子接橙子", fontsize=15)

橙子编号 = np.unique(轨迹["orange_index"]).astype(int)
颜色 = ["#dd6b20", "#3182ce", "#38a169", "#805ad5"]

轴[0].add_patch(plt.Rectangle((平台x - 0.9, 平台y - 0.9), 1.8, 1.8, color="#718096", alpha=0.5, label="高台"))
轴[0].plot(轨迹["monkey_x"], 轨迹["monkey_y"], color="#2d3748", linewidth=2.2, label="猴子路径")
for 序号, 编号 in enumerate(橙子编号):
	掩码 = 轨迹["orange_index"] == 编号
	子 = 轨迹[掩码]
	轴[0].plot(子["orange_x"], 子["orange_y"], color=颜色[序号 % 4], linewidth=1.3, alpha=0.8, label=f"橙子 {编号}")
	最后 = 子[-1]
	距离 = np.hypot(最后["orange_x"] - 最后["monkey_x"], 最后["orange_y"] - 最后["monkey_y"])
	轴[0].scatter([最后["orange_x"]], [最后["orange_y"]], marker="o" if 距离 <= 接住半径 else "x",
		s=70, color="#2f855a" if 距离 <= 接住半径 else "#c53030", zorder=5)
轴[0].set_title("俯视轨迹（绿圈=接住，红叉=漏掉）")
轴[0].set_xlabel("x（米）")
轴[0].set_ylabel("y（米）")
轴[0].set_aspect("equal")
轴[0].grid(alpha=0.3)

for 序号, 编号 in enumerate(橙子编号):
	掩码 = 轨迹["orange_index"] == 编号
	子 = 轨迹[掩码]
	轴[1].plot(子["t"], 子["orange_z"], color=颜色[序号 % 4], linewidth=1.6, label=f"橙子 {编号}")
轴[1].axhline(接住高度, color="#2f855a", linestyle="--", linewidth=1.0, label="接住高度")
轴[1].set_title("橙子高度随时间变化")
轴[1].set_xlabel("时间（秒）")
轴[1].set_ylabel("高度（米）")
轴[1].legend(fontsize=8, loc="upper right")
轴[1].grid(alpha=0.3)

克隆路径 = os.path.join(输出目录, "imitation.csv")
if os.path.exists(克隆路径):
	克隆 = np.genfromtxt(克隆路径, delimiter=",", names=True)
	轴[2].semilogy(克隆["i"], 克隆["diff"], color="#2f855a", linewidth=1.8)
	轴[2].set_title("行为克隆损失（动作平方误差之和）")
	轴[2].set_xlabel("Adam 迭代")
	轴[2].set_ylabel("损失（对数）")
	轴[2].grid(alpha=0.3, which="both")
else:
	轴[2].text(0.5, 0.5, "没有 imitation.csv", ha="center", va="center")
	轴[2].set_axis_off()

图.tight_layout(rect=[0, 0, 1, 0.94])
图.savefig(os.path.join(输出目录, "07_monkey_orange_3d.png"), dpi=150)

# ---------------------------------------------------------------- 软件 3D 渲染

画布宽, 画布高 = 600, 400
猴子视场 = np.deg2rad(100.0)
猴子焦距 = (画布高 / 2) / np.tan(猴子视场 / 2)
眼高 = 1.45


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
小字体 = 载入字体(14)
消息字体 = 载入字体(26)


def 单位(向量):
	长度 = np.linalg.norm(向量)
	if 长度 < 1e-9:
		return np.zeros(3)
	return np.asarray(向量, dtype=float) / 长度


def 建相机(眼, 前, 焦距):
	前 = 单位(前)
	上0 = np.array([0.0, 0.0, 1.0])
	右 = np.cross(前, 上0)
	if np.linalg.norm(右) < 1e-6:
		上0 = np.array([1.0, 0.0, 0.0])
		右 = np.cross(前, 上0)
	右 = 单位(右)
	上 = np.cross(右, 前)
	return {
		"眼": np.asarray(眼, dtype=float),
		"右": 右,
		"上": 上,
		"前": 前,
		"焦距": 焦距,
		"cx": 画布宽 / 2,
		"cy": 画布高 / 2,
	}


def 投影(世界点, 相机):
	差 = np.asarray(世界点, dtype=float) - 相机["眼"]
	相机坐标 = np.array([差 @ 相机["右"], 差 @ 相机["上"], 差 @ 相机["前"]])
	if 相机坐标[2] <= 0.2:
		return None
	return (
		相机["cx"] + 相机["焦距"] * 相机坐标[0] / 相机坐标[2],
		相机["cy"] - 相机["焦距"] * 相机坐标[1] / 相机坐标[2],
	)


def 背景帧(相机):
	帧 = Image.new("RGB", (画布宽, 画布高), "#cfe6f7")
	画笔 = ImageDraw.Draw(帧)
	前 = 相机["前"]
	水平 = np.array([前[0], 前[1], 0.0])
	地平线 = 0.0
	if np.linalg.norm(水平) > 1e-6:
		h = 单位(水平)
		分母 = np.dot(h, 前)
		if abs(分母) > 1e-6:
			地平线 = 相机["cy"] - 相机["焦距"] * np.dot(h, 相机["上"]) / 分母
	上界 = int(round(地平线))
	if 上界 > 0:
		画笔.rectangle((0, 0, 画布宽, min(画布高, 上界)), fill=(190, 218, 240))
	if 上界 < 画布高:
		画笔.rectangle((0, max(0, 上界), 画布宽, 画布高), fill=(128, 160, 105))
	if 0 <= 上界 <= 画布高:
		画笔.line((0, 上界, 画布宽, 上界), fill=(160, 185, 160), width=2)
	return 帧


def 画盒子(画笔, 相机, 中心x, 中心y, 底z, 顶z, 半宽, 顶色, 侧色):
	角 = []
	for z in (底z, 顶z):
		for dx, dy in ((-半宽, -半宽), (半宽, -半宽), (半宽, 半宽), (-半宽, 半宽)):
			角.append((中心x + dx, 中心y + dy, z))
	面 = [
		([4, 5, 6, 7], 顶色),
		([0, 1, 2, 3], 侧色),
		([0, 1, 5, 4], 侧色),
		([1, 2, 6, 5], 侧色),
		([2, 3, 7, 6], 侧色),
		([3, 0, 4, 7], 侧色),
	]
	待画 = []
	for 索引组, 颜色面 in 面:
		点组 = [投影(角[i], 相机) for i in 索引组]
		if any(p is None for p in 点组):
			continue
		深度 = np.mean([np.dot(np.asarray(角[i]) - 相机["眼"], 相机["前"]) for i in 索引组])
		待画.append((深度, 点组, 颜色面))
	for 深度, 点组, 颜色面 in sorted(待画, key=lambda x: -x[0]):
		画笔.polygon(点组, fill=颜色面, outline="#4a5568")


def 画球(画笔, 相机, 中心, 半径, 主色, 描边, 高光=None):
	差 = np.asarray(中心, dtype=float) - 相机["眼"]
	深度 = 差 @ 相机["前"]
	if 深度 <= 0.3:
		return
	屏幕 = 投影(中心, 相机)
	if 屏幕 is None:
		return
	像素半径 = min(220.0, max(1.5, 相机["焦距"] * 半径 / 深度))
	u, v = 屏幕
	画笔.ellipse((u - 像素半径, v - 像素半径, u + 像素半径, v + 像素半径),
		fill=主色, outline=描边, width=2)
	if 高光 is not None and 像素半径 > 4:
		画笔.ellipse((u - 像素半径 * 0.45, v - 像素半径 * 0.55,
			u - 像素半径 * 0.05, v - 像素半径 * 0.15), fill=高光)


def 画橙子(画笔, 相机, 世界点):
	差 = np.asarray(世界点, dtype=float) - 相机["眼"]
	深度 = 差 @ 相机["前"]
	if 深度 <= 0.3:
		return
	屏幕 = 投影(世界点, 相机)
	if 屏幕 is None:
		return
	像素半径 = min(220.0, max(2.0, 相机["焦距"] * 橙子半径 / 深度))
	u, v = 屏幕
	地面 = 投影((世界点[0], 世界点[1], 0.0), 相机)
	if 地面 is not None and 世界点[2] > 0.2:
		阴影半径 = max(1.0, 相机["焦距"] * 橙子半径 * (1.0 + 世界点[2] / 8.0) / 深度)
		画笔.ellipse(
			(地面[0] - 阴影半径, 地面[1] - 阴影半径 * 0.35,
			 地面[0] + 阴影半径, 地面[1] + 阴影半径 * 0.35),
			fill=(90, 110, 80),
		)
	画笔.ellipse((u - 像素半径, v - 像素半径, u + 像素半径, v + 像素半径),
		fill="#f97316", outline="#c2410c", width=2)
	if 像素半径 > 3:
		画笔.ellipse((u - 像素半径 * 0.45, v - 像素半径 * 0.55,
			u - 像素半径 * 0.05, v - 像素半径 * 0.15), fill="#fdba74")
		画笔.line((u, v - 像素半径, u + 像素半径 * 0.35, v - 像素半径 * 1.4),
			fill="#15803d", width=2)


def 画地面网格(画笔, 相机):
	范围 = 40
	步长 = 4
	for 坐标 in range(-范围, 范围 + 1, 步长):
		for 线段 in (
			[(坐标, -范围, 0.0), (坐标, 范围, 0.0)],
			[(-范围, 坐标, 0.0), (范围, 坐标, 0.0)],
		):
			屏幕点 = []
			for 段 in range(0, 21):
				比例 = 段 / 20.0
				世界 = (
					线段[0][0] + (线段[1][0] - 线段[0][0]) * 比例,
					线段[0][1] + (线段[1][1] - 线段[0][1]) * 比例,
					0.0,
					)
				点 = 投影(世界, 相机)
				if 点 is not None:
					屏幕点.append(点)
			if len(屏幕点) >= 2:
				画笔.line(屏幕点, fill=(120, 145, 105), width=1)


def 画轨迹(画笔, 相机, 轨迹点):
	屏幕点 = []
	for 点 in 轨迹点:
		投影点 = 投影(点, 相机)
		if 投影点 is None:
			if len(屏幕点) >= 2:
				画笔.line(屏幕点, fill=(253, 186, 116), width=2)
			屏幕点 = []
		else:
			屏幕点.append(投影点)
	if len(屏幕点) >= 2:
		画笔.line(屏幕点, fill=(253, 186, 116), width=2)


def 画猴子角色(画笔, 相机, 猴x, 猴y):
	# 身体、头、手里的篮子；投掷者视角里用来标出猴子的位置
	画盒子(画笔, 相机, 猴x, 猴y, 0.0, 0.72, 0.18, (150, 105, 68), (105, 72, 45))
	画球(画笔, 相机, (猴x, 猴y, 0.88), 0.17, (172, 124, 82), (105, 72, 45), (206, 160, 112))
	画盒子(画笔, 相机, 猴x, 猴y, 0.98, 1.04, 0.28, (214, 170, 110), (150, 110, 65))
	屏幕 = 投影((猴x, 猴y, 1.45), 相机)
	if 屏幕 is not None:
		画笔.rectangle((屏幕[0] - 22, 屏幕[1] - 12, 屏幕[0] + 22, 屏幕[1] + 12), fill=(250, 245, 235))
		画笔.text((屏幕[0], 屏幕[1]), "猴子", font=小字体, fill=(70, 45, 25), anchor="mm")


def 渲染猴子视角(行, 轨迹点, 消息, 消息到期):
	眼 = np.array([float(行["monkey_x"]), float(行["monkey_y"]), 眼高])
	朝向 = 单位([float(行["heading_x"]), float(行["heading_y"]), 0.0])
	俯仰 = np.deg2rad(18.0)
	前 = 朝向 * np.cos(俯仰) + np.array([0.0, 0.0, 1.0]) * np.sin(俯仰)
	相机 = 建相机(眼, 前, 猴子焦距)
	帧 = 背景帧(相机)
	画笔 = ImageDraw.Draw(帧)
	画地面网格(画笔, 相机)

	# 远处细塔 + 小平台 + 投掷者
	画盒子(画笔, 相机, 平台x, 平台y, 0.0, 平台高, 0.18, (130, 140, 155), (90, 100, 115))
	画盒子(画笔, 相机, 平台x, 平台y, 平台高, 平台高 + 0.3, 0.9, (165, 175, 190), (110, 120, 135))
	画盒子(画笔, 相机, 平台x, 平台y, 平台高 + 0.3, 平台高 + 1.9, 0.22, (72, 85, 105), (45, 55, 72))
	头位置 = (平台x, 平台y, 平台高 + 2.1)
	头部 = 投影(头位置, 相机)
	if 头部 is not None:
		头半径 = max(1.5, 相机["焦距"] * 0.18 / max(1.0, np.dot(np.array(头位置) - 眼, 前)))
		画笔.ellipse((头部[0] - 头半径, 头部[1] - 头半径,
			头部[0] + 头半径, 头部[1] + 头半径), fill=(220, 190, 160))

	画轨迹(画笔, 相机, 轨迹点)
	世界点 = np.array([float(行["orange_x"]), float(行["orange_y"]), float(行["orange_z"])])
	画橙子(画笔, 相机, 世界点)

	# 橙子不在画面内时，在屏幕边缘给一个指示器
	橙屏幕 = 投影(世界点, 相机)
	if 橙屏幕 is not None:
		u, v = 橙屏幕
		if u < 8 or u > 画布宽 - 8 or v < 8 or v > 画布高 - 8:
			cu = min(max(u, 16), 画布宽 - 16)
			cv = min(max(v, 16), 画布高 - 16)
			画笔.ellipse((cu - 6, cv - 6, cu + 6, cv + 6), outline="#f97316", width=3)
			画笔.text((cu + 10, cv - 8), "橙子", font=小字体, fill="#c2410c")

	当前时间 = float(行["t"])
	当前得分 = int(行["score"])
	画笔.text((14, 10), f"已接住 {当前得分} / {橙子总数}", font=大字体, fill="#1a202c")
	画笔.text((14, 36), f"t = {当前时间:.2f} s", font=小字体, fill="#2d3748")
	画笔.ellipse((画布宽 / 2 - 7, 画布高 / 2 - 7, 画布宽 / 2 + 7, 画布高 / 2 + 7),
		outline=(255, 255, 255), width=2)
	画笔.ellipse((画布宽 / 2 - 2, 画布高 / 2 - 2, 画布宽 / 2 + 2, 画布高 / 2 + 2),
		fill=(255, 255, 255))
	if 消息 is not None and 当前时间 < 消息到期:
		画笔.text((画布宽 / 2, 78), 消息, font=消息字体, fill="#15803d", anchor="mm")
	return 帧


def 渲染投掷者视角(行, 轨迹点, 状态):
	猴 = np.array([float(行["monkey_x"]), float(行["monkey_y"]), 0.9])
	橙 = np.array([float(行["orange_x"]), float(行["orange_y"]), float(行["orange_z"])])
	水平方向 = 单位(np.array([猴[0] - 平台x, 猴[1] - 平台y, 0.0]))
	眼 = np.array([平台x, 平台y, 平台高 + 1.9]) - 水平方向 * 1.3

	方向橙 = 单位(橙 - 眼)
	方向猴 = 单位(猴 - 眼)
	# 视线稍微压向猴子，橙子留在上方但不会被上边缘切掉
	目标前 = 单位(0.42 * 方向橙 + 0.58 * 方向猴)
	夹角 = np.arccos(np.clip(np.dot(方向橙, 方向猴), -1.0, 1.0))
	橙角半径 = np.arctan2(橙子半径, max(0.5, np.linalg.norm(橙 - 眼)))
	目标视场 = np.clip(夹角 * 1.35 + 2.0 * 橙角半径 + np.deg2rad(22.0),
		np.deg2rad(60.0), np.deg2rad(125.0))

	if 状态["有"]:
		前 = 单位(0.65 * 状态["前"] + 0.35 * 目标前)
		视场 = max(目标视场, 0.65 * 状态["视场"] + 0.35 * 目标视场)
	else:
		前 = 目标前
		视场 = 目标视场
	状态["有"] = True
	状态["前"] = 前
	状态["视场"] = 视场

	焦距 = (画布高 / 2) / np.tan(视场 / 2)
	相机 = 建相机(眼, 前, 焦距)
	帧 = 背景帧(相机)
	画笔 = ImageDraw.Draw(帧)
	画地面网格(画笔, 相机)
	画猴子角色(画笔, 相机, 猴[0], 猴[1])
	画轨迹(画笔, 相机, 轨迹点)
	画橙子(画笔, 相机, 橙)
	画笔.text((14, 10), "投掷者视角", font=大字体, fill="#1a202c")
	画笔.text((14, 36), f"t = {float(行['t']):.2f} s", font=小字体, fill="#2d3748")
	return 帧


# ---------------------------------------------------------------- 逐帧渲染与分屏

帧列表 = []
消息 = None
消息到期 = -1.0
上一得分 = -1
上一橙子 = -1
当前点列表 = []
上一橙子编号 = -1
投掷状态 = {"有": False, "前": np.array([0.0, 0.0, -1.0]), "视场": np.deg2rad(80.0)}

for 序号 in range(len(轨迹)):
	行 = 轨迹[序号]
	当前时间 = float(行["t"])
	当前得分 = int(行["score"])
	当前橙子 = int(行["orange_index"])
	if 上一得分 >= 0:
		if 当前得分 > 上一得分:
			消息 = "接住！+1"
			消息到期 = 当前时间 + 0.9
		elif 当前橙子 != 上一橙子:
			消息 = "漏掉了…"
			消息到期 = 当前时间 + 0.9
	上一得分 = 当前得分
	上一橙子 = 当前橙子

	# 轨迹只画到当前帧，不提前泄露后面的弧线
	if 当前橙子 != 上一橙子编号:
		当前点列表 = []
		上一橙子编号 = 当前橙子
	当前点列表.append((float(行["orange_x"]), float(行["orange_y"]), float(行["orange_z"])))
	轨迹点 = 当前点列表
	猴子帧 = 渲染猴子视角(行, 轨迹点, 消息, 消息到期)
	投掷帧 = 渲染投掷者视角(行, 轨迹点, 投掷状态)

	组合 = Image.new("RGB", (画布宽 * 2, 画布高), "#ffffff")
	组合.paste(猴子帧, (0, 0))
	组合.paste(投掷帧, (画布宽, 0))
	画笔 = ImageDraw.Draw(组合)
	画笔.line((画布宽, 0, 画布宽, 画布高), fill=(25, 30, 35), width=3)
	画笔.rectangle((画布宽 - 150, 8, 画布宽 - 8, 34), fill=(245, 248, 250))
	画笔.text((画布宽 - 146, 10), "猴子第一人称", font=小字体, fill="#1a202c")
	画笔.rectangle((画布宽 + 8, 8, 画布宽 + 150, 34), fill=(245, 248, 250))
	画笔.text((画布宽 + 12, 10), "投掷者视角", font=小字体, fill="#1a202c")
	画笔.text((画布宽 * 2 - 150, 12), f"接住 {当前得分} / {橙子总数}", font=小字体, fill="#1a202c")
	if 消息 is not None and 当前时间 < 消息到期:
		画笔.text((画布宽 * 1.5, 78), 消息, font=消息字体, fill="#15803d", anchor="mm")
	帧列表.append(组合)

for _ in range(15):
	帧列表.append(帧列表[-1].copy())

GIF路径 = os.path.join(输出目录, "07_monkey_orange_3d.gif")
帧列表[0].save(GIF路径, save_all=True, append_images=帧列表[1:], duration=66, loop=0, optimize=True)

关键索引 = np.linspace(0, len(帧列表) - 16, 4).astype(int)
缩略图 = [帧列表[i].resize((600, 200), Image.LANCZOS) for i in 关键索引]
拼图 = Image.new("RGB", (1200, 400), "white")
for 序号, 缩略 in enumerate(缩略图):
	拼图.paste(缩略, ((序号 % 2) * 600, (序号 // 2) * 200))
拼图.save(os.path.join(输出目录, "07_monkey_orange_3d_frames.png"))

print("已生成：", os.path.join(输出目录, "07_monkey_orange_3d.png"))
print("已生成：", GIF路径)
print("已生成：", os.path.join(输出目录, "07_monkey_orange_3d_frames.png"))
