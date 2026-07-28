import csv as 表格库
import pathlib as 路径库
import re as 正则库

import cv2
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as 绘图库
import numpy as 数组库
import pandas as 表格数据库


项目名 = "handwritten_digits_2561286410"
当前目录 = 路径库.Path(__file__).resolve().parent
预测文件名 = f"result_predict_{项目名}.csv"
预测图片名 = f"result_predict_{项目名}.png"
训练图片名 = "train.png"
单元宽度 = 116
单元高度 = 124
图片宽度 = 64
图片高度 = 64
画布边距 = 24
最大项目数 = 100
标签正则 = 正则库.compile(r"label[_-]?([0-9])", 正则库.IGNORECASE)


def 查找输出目录():
	候选路径 = []
	for 基准路径 in [当前目录, *当前目录.parents]:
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
		if (路径 / 预测文件名).exists() or (路径 / "train.csv").exists():
			return 路径
	return 候选路径[0]


def 读取灰度图(路径):
	数据 = 数组库.fromfile(str(路径), dtype=数组库.uint8)
	图片 = cv2.imdecode(数据, cv2.IMREAD_GRAYSCALE)
	if 图片 is None:
		return None
	return 图片


def 写入图片(路径, 图片):
	成功, 编码图片 = cv2.imencode(".png", 图片)
	if not 成功:
		raise RuntimeError(f"failed to encode {路径}")
	编码图片.tofile(str(路径))


def 解析图片路径(原始路径, 基准目录):
	路径 = 路径库.Path(原始路径)
	if 路径.is_absolute() and 路径.exists():
		return 路径
	候选路径 = [
		基准目录 / 路径,
		基准目录.parent / 路径,
		当前目录 / 路径,
		路径库.Path(项目名) / 路径,
	]
	for 候选 in 候选路径:
		if 候选.exists():
			return 候选
	return 基准目录.parent / 路径


def 从路径取真实标签(路径):
	匹配 = 标签正则.search(str(路径))
	if 匹配:
		return int(匹配.group(1))
	return None


def 读取预测结果(表格路径):
	行列表 = []
	with 表格路径.open("r", encoding="utf-8-sig", newline="") as 文件:
		读取器 = 表格库.reader(文件)
		next(读取器, None)
		for 行 in 读取器:
			if len(行) < 2:
				continue
			置信度 = float(行[2]) if len(行) >= 3 and 行[2] else 0.0
			行列表.append((行[0], int(行[1]), 置信度))
	return 行列表


def 绘制两行文字(画布, 第一行, 第二行, 左上角x, 左上角y, 颜色):
	cv2.putText(画布, 第一行, (左上角x, 左上角y), cv2.FONT_HERSHEY_SIMPLEX, 0.46, 颜色, 1, cv2.LINE_AA)
	cv2.putText(画布, 第二行, (左上角x, 左上角y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.46, 颜色, 1, cv2.LINE_AA)


def 绘制推理结果(输出目录):
	表格路径 = 输出目录 / 预测文件名
	if not 表格路径.exists():
		print(f"未找到推理结果：{表格路径}")
		return

	行列表 = 读取预测结果(表格路径)[:最大项目数]
	if not 行列表:
		print("推理结果为空")
		return

	列数 = min(10, len(行列表))
	行数 = int(数组库.ceil(len(行列表) / 列数))
	画布宽度 = 画布边距 * 2 + 列数 * 单元宽度
	画布高度 = 画布边距 * 2 + 行数 * 单元高度
	画布 = 数组库.full((画布高度, 画布宽度, 3), 255, dtype=数组库.uint8)

	正确数 = 0
	已知数 = 0
	for 索引, (原始路径, 预测值, 置信度) in enumerate(行列表):
		列索引 = 索引 % 列数
		行索引 = 索引 // 列数
		单元x = 画布边距 + 列索引 * 单元宽度
		单元y = 画布边距 + 行索引 * 单元高度
		图片路径 = 解析图片路径(原始路径, 输出目录)
		图片 = 读取灰度图(图片路径)
		if 图片 is None:
			图块 = 数组库.full((图片高度, 图片宽度, 3), 235, dtype=数组库.uint8)
		else:
			图片 = cv2.resize(图片, (图片宽度, 图片高度), interpolation=cv2.INTER_NEAREST)
			图块 = cv2.cvtColor(图片, cv2.COLOR_GRAY2BGR)

		图片x = 单元x + (单元宽度 - 图片宽度) // 2
		图片y = 单元y
		画布[图片y : 图片y + 图片高度, 图片x : 图片x + 图片宽度] = 图块
		cv2.rectangle(画布, (图片x, 图片y), (图片x + 图片宽度, 图片y + 图片高度), (180, 180, 180), 1)

		真实标签 = 从路径取真实标签(原始路径)
		if 真实标签 is None:
			颜色 = (50, 50, 50)
		else:
			已知数 += 1
			是否正确 = 真实标签 == 预测值
			正确数 += int(是否正确)
			颜色 = (35, 130, 70) if 是否正确 else (35, 35, 210)

		绘制两行文字(
			画布,
			f"prd: {预测值}",
			f"conf: {置信度 * 100.0:.1f}%",
			单元x + 8,
			单元y + 图片高度 + 24,
			颜色,
		)

	if 已知数:
		摘要 = f"accuracy {正确数}/{已知数} = {正确数 / 已知数:.2%}"
		cv2.putText(画布, 摘要, (画布边距, 画布高度 - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (40, 40, 40), 1, cv2.LINE_AA)

	输出路径 = 输出目录 / 预测图片名
	写入图片(输出路径, 画布)
	print(f"推理结果图已写出：{输出路径}")


def 渲染训练曲线(训练数据):
	图像, 坐标轴 = 绘图库.subplots(figsize=(9.6, 5.4), dpi=140)
	坐标轴.plot(训练数据["i"], 训练数据["diff"], color="tab:blue", linewidth=1.25)
	坐标轴.set_title("train.csv")
	坐标轴.set_xlabel("epoch")
	坐标轴.set_ylabel("cross entropy")
	坐标轴.grid(True, linestyle="--", alpha=0.35)
	图像.tight_layout(pad=0.8)
	图像.canvas.draw()
	宽度, 高度 = 图像.canvas.get_width_height()
	缓冲 = 数组库.frombuffer(图像.canvas.buffer_rgba(), dtype=数组库.uint8)
	图片 = 缓冲.reshape((高度, 宽度, 4))[:, :, :3].copy()
	绘图库.close(图像)
	return cv2.cvtColor(图片, cv2.COLOR_RGB2BGR)


def 绘制训练曲线(输出目录):
	训练路径 = 输出目录 / "train.csv"
	if not 训练路径.exists():
		print(f"未找到训练日志：{训练路径}")
		return
	训练数据 = 表格数据库.read_csv(训练路径)
	必要列 = {"i", "diff"}
	缺失列 = 必要列.difference(训练数据.columns)
	if 缺失列:
		raise ValueError(f"train.csv missing columns: {sorted(缺失列)}")
	输出路径 = 输出目录 / 训练图片名
	写入图片(输出路径, 渲染训练曲线(训练数据))
	print(f"训练曲线已写出：{输出路径}")


def 主函数():
	输出目录 = 查找输出目录()
	绘制推理结果(输出目录)
	绘制训练曲线(输出目录)


if __name__ == "__main__":
	主函数()
