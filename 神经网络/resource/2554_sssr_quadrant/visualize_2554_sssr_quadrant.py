import pathlib

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot
import numpy
import pandas

当前路径 = pathlib.Path(__file__).resolve().parent
预测文件名 = "result_predict_2554_sssr_quadrant.csv"
图片文件名 = "result_predict_2554_sssr_quadrant_meshgrid.png"
训练图片文件名 = "train.png"
单图宽度 = 360
单图高度 = 300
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


def 读取网格数据(预测文件路径):
	数据 = pandas.read_csv(预测文件路径)
	必要列 = {
		"x",
		"y",
		"q1_prd",
		"q2_prd",
		"q3_prd",
		"q4_prd",
		"l1_n1",
		"l2_n1",
		"l3_n1",
	}
	缺失列 = 必要列.difference(数据.columns)
	if 缺失列:
		raise ValueError(f"CSV missing columns: {sorted(缺失列)}")
	return 数据


def 获取坐标轴(数据):
	x坐标 = numpy.sort(数据["x"].unique())
	y坐标 = numpy.sort(数据["y"].unique())
	return x坐标, y坐标


def 生成网格矩阵(数据, 数值列, x坐标, y坐标):
	网格宽度 = len(x坐标)
	网格高度 = len(y坐标)
	if len(数据) != 网格宽度 * 网格高度:
		raise ValueError("CSV row count does not match x/y grid size")

	return 数据[数值列].to_numpy().reshape(网格宽度, 网格高度).T


def 归一化矩阵(矩阵):
	最小值 = numpy.nanmin(矩阵)
	最大值 = numpy.nanmax(矩阵)
	if 最大值 == 最小值:
		return numpy.zeros_like(矩阵)
	return (矩阵 - 最小值) / (最大值 - 最小值)


def 渲染单图(矩阵, 标题, 色图="viridis"):
	图像, 坐标轴 = matplotlib.pyplot.subplots(figsize=(3.6, 3.0), dpi=100)
	颜色图 = 坐标轴.imshow(矩阵, origin="lower", cmap=色图, vmin=0.0, vmax=1.0)
	坐标轴.set_title(标题, fontsize=10)
	坐标轴.set_xticks([])
	坐标轴.set_yticks([])
	图像.colorbar(颜色图, ax=坐标轴, fraction=0.046, pad=0.04)
	图像.tight_layout(pad=0.6)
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
	x坐标, y坐标 = 获取坐标轴(数据)
	x矩阵, y矩阵 = numpy.meshgrid(x坐标, y坐标)
	排序数据 = 数据.sort_values(["x", "y"], kind="stable")
	return [
		[("x_norm", 归一化矩阵(x矩阵)), ("y_norm", 归一化矩阵(y矩阵))],
		[(f"l1_n{索引}", 生成网格矩阵(排序数据, f"l1_n{索引}", x坐标, y坐标)) for 索引 in range(1, 6)],
		[(f"l2_n{索引}", 生成网格矩阵(排序数据, f"l2_n{索引}", x坐标, y坐标)) for 索引 in range(1, 6)],
		[(f"l3_n{索引}", 生成网格矩阵(排序数据, f"l3_n{索引}", x坐标, y坐标)) for 索引 in range(1, 5)],
		[(f"q{索引}_prd", 生成网格矩阵(排序数据, f"q{索引}_prd", x坐标, y坐标)) for 索引 in range(1, 5)],
	]


def 绘制大图(数据, 图片路径):
	列定义组 = 构建列定义(数据)
	最大行数 = max(len(列定义) for 列定义 in 列定义组)
	列数 = len(列定义组)
	画布宽度 = 画布边距 * 2 + 列数 * 单图宽度 + (列数 - 1) * 列间距
	画布高度 = 画布边距 * 2 + 最大行数 * 单图高度 + (最大行数 - 1) * 行间距
	画布 = numpy.full((画布高度, 画布宽度, 3), 255, dtype=numpy.uint8)

	for 列索引, 列定义 in enumerate(列定义组):
		左上角x = 画布边距 + 列索引 * (单图宽度 + 列间距)
		列高度 = len(列定义) * 单图高度 + (len(列定义) - 1) * 行间距
		起始y = 画布边距 + (最大行数 * 单图高度 + (最大行数 - 1) * 行间距 - 列高度) // 2
		for 行索引, (标题, 矩阵) in enumerate(列定义):
			单图 = 渲染单图(矩阵, 标题)
			左上角y = 起始y + 行索引 * (单图高度 + 行间距)
			粘贴单图(画布, 单图, 左上角x, 左上角y)

	写出图片(图片路径, 画布)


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
	训练图片路径 = 输出目录 / "train.png"
	写出图片(训练图片路径, 渲染训练图(训练数据))
	print(f"训练曲线已写出：{训练图片路径}")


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

数据 = 读取网格数据(预测文件路径)
绘制大图(数据, 图片路径)
print(f"图片已写出：{图片路径}")
绘制训练曲线图(输出目录)
