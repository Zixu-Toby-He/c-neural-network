import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot
import numpy
import pandas

当前路径 = pathlib.Path(__file__).resolve().parent
预测文件名 = "result_predict_1551_rre_train_x_times_x.csv"
图片文件名 = "result_predict_1551_rre_train_x_times_x.png"
训练图片文件名 = "train.png"
单图宽度 = 360
单图高度 = 280
列间距 = 28
行间距 = 18
画布边距 = 28


def 查找输出目录():
	候选路径 = []
	for 基准路径 in [当前路径, *当前路径.parents]:
		候选路径.extend(
			[
				基准路径 / "output",
				基准路径 / "run" / "windows" / "output",
				基准路径 / "run" / "linux" / "output",
			]
		)

	已检查路径 = set()
	for 路径 in 候选路径:
		if 路径 in 已检查路径:
			continue
		已检查路径.add(路径)
		if (路径 / 预测文件名).exists():
			return 路径
	return 候选路径[0]


def 读取曲线数据(预测文件路径):
	数据 = pandas.read_csv(预测文件路径)
	必要列 = {
		"x",
		"y_aim",
		"y_prd",
		"diff",
		"l1_n1",
		"l1_n2",
		"l1_n3",
		"l1_n4",
		"l1_n5",
		"l2_n1",
		"l2_n2",
		"l2_n3",
		"l2_n4",
		"l2_n5",
		"l3_n1",
	}
	缺失列 = 必要列.difference(数据.columns)
	if 缺失列:
		raise ValueError(f"CSV missing columns: {sorted(缺失列)}")
	return 数据.sort_values("x", kind="stable")


def 取出图像数组(图像):
	图像.tight_layout(pad=0.7)
	图像.canvas.draw()
	宽度, 高度 = 图像.canvas.get_width_height()
	缓冲 = numpy.frombuffer(图像.canvas.buffer_rgba(), dtype=numpy.uint8)
	图像数组 = 缓冲.reshape((高度, 宽度, 4))[:, :, :3].copy()
	matplotlib.pyplot.close(图像)
	return cv2.cvtColor(图像数组, cv2.COLOR_RGB2BGR)


def 渲染曲线图(x数值, y数值, 标题, 颜色="tab:blue"):
	图像, 坐标轴 = matplotlib.pyplot.subplots(figsize=(3.6, 2.8), dpi=100)
	坐标轴.plot(x数值, y数值, color=颜色, linewidth=1.8)
	坐标轴.set_title(标题, fontsize=10)
	坐标轴.set_xlabel("x")
	坐标轴.grid(True, linestyle="--", alpha=0.35)
	return 取出图像数组(图像)


def 渲染叠加曲线图(x数值, 曲线组, 标题):
	图像, 坐标轴 = matplotlib.pyplot.subplots(figsize=(3.6, 2.8), dpi=100)
	for 标签, y数值, 颜色 in 曲线组:
		坐标轴.plot(x数值, y数值, label=标签, color=颜色, linewidth=1.8)
	坐标轴.set_title(标题, fontsize=10)
	坐标轴.set_xlabel("x")
	坐标轴.grid(True, linestyle="--", alpha=0.35)
	坐标轴.legend(fontsize=8)
	return 取出图像数组(图像)


def 渲染训练图(训练数据):
	图像, 坐标轴 = matplotlib.pyplot.subplots(figsize=(9.6, 5.4), dpi=140)
	坐标轴.plot(训练数据["i"], 训练数据["diff"], color="tab:green", linewidth=1.2)
	坐标轴.set_title("train.csv")
	坐标轴.set_xlabel("i")
	坐标轴.set_ylabel("diff")
	坐标轴.grid(True, linestyle="--", alpha=0.35)
	图像.tight_layout(pad=0.8)
	图像.canvas.draw()
	宽度, 高度 = 图像.canvas.get_width_height()
	缓冲 = numpy.frombuffer(图像.canvas.buffer_rgba(), dtype=numpy.uint8)
	图像数组 = 缓冲.reshape((高度, 宽度, 4))[:, :, :3].copy()
	matplotlib.pyplot.close(图像)
	return cv2.cvtColor(图像数组, cv2.COLOR_RGB2BGR)


def 粘贴单图(画布, 单图, 左上角x, 左上角y):
	高度, 宽度 = 单图.shape[:2]
	画布[左上角y:左上角y + 高度, 左上角x:左上角x + 宽度] = 单图


def 写出图片(图片路径, 画布):
	成功, 编码图片 = cv2.imencode(".png", 画布)
	if not 成功:
		raise RuntimeError("cv2.imencode failed")
	编码图片.tofile(str(图片路径))


def 构建列定义(数据):
	return [
		[("单曲线", "x", "x")],
		[("单曲线", f"l1_n{索引}", f"l1_n{索引}") for 索引 in range(1, 6)],
		[("单曲线", f"l2_n{索引}", f"l2_n{索引}") for 索引 in range(1, 6)],
		[("单曲线", "l3_n1", "l3_n1")],
		[
			("叠加曲线", "y_aim / y_prd", [
				("y_aim", "y_aim", "tab:blue"),
				("y_prd", "y_prd", "tab:orange"),
			]),
			("单曲线", "diff", "diff"),
		],
	]


def 绘制推理曲线图(数据, 图片路径):
	列定义组 = 构建列定义(数据)
	最大行数 = max(len(列定义) for 列定义 in 列定义组)
	列数 = len(列定义组)
	分割线宽度 = 3
	分割线额外间距 = 18
	画布宽度 = 画布边距 * 2 + 列数 * 单图宽度 + (列数 - 1) * 列间距 + 分割线宽度 + 分割线额外间距 * 2
	画布高度 = 画布边距 * 2 + 最大行数 * 单图高度 + (最大行数 - 1) * 行间距
	画布 = numpy.full((画布高度, 画布宽度, 3), 255, dtype=numpy.uint8)
	x数值 = 数据["x"]
	颜色组 = ["tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple"]

	for 列索引, 列定义 in enumerate(列定义组):
		分割偏移 = 分割线宽度 + 分割线额外间距 * 2 if 列索引 > 3 else 0
		左上角x = 画布边距 + 列索引 * (单图宽度 + 列间距) + 分割偏移
		列高度 = len(列定义) * 单图高度 + (len(列定义) - 1) * 行间距
		起始y = 画布边距 + (最大行数 * 单图高度 + (最大行数 - 1) * 行间距 - 列高度) // 2
		for 行索引, 列项目 in enumerate(列定义):
			类型 = 列项目[0]
			标题 = 列项目[1]
			if 类型 == "叠加曲线":
				曲线组 = [(标签, 数据[列名], 颜色) for 标签, 列名, 颜色 in 列项目[2]]
				单图 = 渲染叠加曲线图(x数值, 曲线组, 标题)
			else:
				列名 = 列项目[2]
				单图 = 渲染曲线图(x数值, 数据[列名], 标题, 颜色组[行索引 % len(颜色组)])
			左上角y = 起始y + 行索引 * (单图高度 + 行间距)
			粘贴单图(画布, 单图, 左上角x, 左上角y)

	分割线x = 画布边距 + 4 * 单图宽度 + 3 * 列间距 + 分割线额外间距
	cv2.line(画布, (分割线x, 画布边距), (分割线x, 画布高度 - 画布边距), (80, 80, 80), 分割线宽度)
	写出图片(图片路径, 画布)


def 绘制训练曲线图(输出目录):
	训练文件路径 = 输出目录 / "train.csv"
	if not 训练文件路径.exists():
		print(f"未找到训练日志：{训练文件路径}")
		return
	训练数据 = pandas.read_csv(训练文件路径)
	必要列 = {"i", "diff"}
	缺失列 = 必要列.difference(训练数据.columns)
	if 缺失列:
		raise ValueError(f"train.csv missing columns: {sorted(缺失列)}")
	训练图片路径 = 输出目录 / 训练图片文件名
	写出图片(训练图片路径, 渲染训练图(训练数据))
	print(f"训练曲线已写出：{训练图片路径}")


输出目录 = 查找输出目录()
预测文件路径 = 输出目录 / 预测文件名
图片路径 = 输出目录 / 图片文件名

数据 = 读取曲线数据(预测文件路径)
绘制推理曲线图(数据, 图片路径)
print(f"图片已写出：{图片路径}")
绘制训练曲线图(输出目录)
