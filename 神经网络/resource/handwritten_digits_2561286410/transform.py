import argparse as 参数解析
import pathlib as 路径库
import random as 随机库
import re as 正则库

import cv2
import numpy as 数组库


项目目录 = 路径库.Path(__file__).resolve().parent
数据集目录 = 项目目录 / "dataset"
输入目录 = 项目目录 / "input"
图片尺寸 = 16
图片字节数 = 图片尺寸 * 图片尺寸
推理每类数量 = 10
标签正则 = 正则库.compile(r"label[_-]?([0-9])", 正则库.IGNORECASE)


def 读取灰度图(路径):
	数据 = 数组库.fromfile(str(路径), dtype=数组库.uint8)
	图片 = cv2.imdecode(数据, cv2.IMREAD_GRAYSCALE)
	if 图片 is None:
		raise ValueError(f"failed to read image: {路径}")
	return 图片


def 从文件名取标签(路径):
	匹配 = 标签正则.search(路径.stem)
	if 匹配:
		return int(匹配.group(1))
	if 路径.stem.isdigit() and len(路径.stem) == 1:
		return int(路径.stem)
	for 片段 in reversed(路径.parts):
		if len(片段) == 1 and 片段.isdigit():
			return int(片段)
	raise ValueError(f"cannot infer label from filename: {路径}")


def 收集图片(数据集路径):
	分组 = {标签: [] for 标签 in range(10)}
	for 路径 in sorted(数据集路径.rglob("*.png")):
		if not 路径.is_file():
			continue
		标签 = 从文件名取标签(路径)
		if 标签 < 0 or 标签 > 9:
			raise ValueError(f"label out of range in {路径}")
		图片 = 读取灰度图(路径)
		if 图片.shape != (图片尺寸, 图片尺寸):
			raise ValueError(f"{路径} is {图片.shape}, run resize.py before transform.py")
		分组[标签].append(路径)
	return 分组


def 划分标签组(路径列表, 随机数):
	路径列表 = list(路径列表)
	随机数.shuffle(路径列表)
	if len(路径列表) <= 推理每类数量:
		raise ValueError(f"each label needs more than {推理每类数量} images, got {len(路径列表)}")
	推理路径列表 = 路径列表[:推理每类数量]
	训练路径列表 = 路径列表[推理每类数量:]
	return 训练路径列表, 推理路径列表


def 图片转字节(路径):
	图片 = 读取灰度图(路径)
	if 图片.shape != (图片尺寸, 图片尺寸):
		raise ValueError(f"{路径} is {图片.shape}, expected 16x16")
	return 图片.astype(数组库.uint8).reshape(-1).tobytes()


def 相对路径(路径, 基准路径):
	try:
		return 路径.resolve().relative_to(基准路径.resolve()).as_posix()
	except ValueError:
		return 路径.resolve().as_posix()


def 写入二进制(路径列表, 输出路径):
	with 输出路径.open("wb") as 文件:
		for 路径 in 路径列表:
			载荷 = 图片转字节(路径)
			if len(载荷) != 图片字节数:
				raise ValueError(f"{路径} payload size is {len(载荷)}")
			文件.write(载荷)


def 写入路径列表(路径列表, 输出路径, 基准路径):
	with 输出路径.open("w", encoding="utf-8", newline="\n") as 文件:
		for 路径 in 路径列表:
			文件.write(相对路径(路径, 基准路径) + "\n")


def 转换(数据集路径, 输出路径, 随机种子):
	分组 = 收集图片(数据集路径)
	输出路径.mkdir(parents=True, exist_ok=True)
	随机数 = 随机库.Random(随机种子)

	训练总数 = 0
	推理总数 = 0
	for 标签 in range(10):
		训练路径列表, 推理路径列表 = 划分标签组(分组[标签], 随机数)
		写入二进制(训练路径列表, 输出路径 / f"{标签}_test.bin")
		写入二进制(推理路径列表, 输出路径 / f"{标签}_predict.bin")
		写入路径列表(推理路径列表, 输出路径 / f"{标签}_predict_dir.txt", 项目目录)
		训练总数 += len(训练路径列表)
		推理总数 += len(推理路径列表)
		print(f"label {标签}: train={len(训练路径列表)} predict={len(推理路径列表)}")

	print(f"input: {输出路径}")
	print(f"train total: {训练总数}")
	print(f"predict total: {推理总数}")


def 主函数():
	解析器 = 参数解析.ArgumentParser(description="Convert 16x16 digit PNG files to project binary input files.")
	解析器.add_argument("--dataset", default=str(数据集目录), help="dataset directory containing PNG files")
	解析器.add_argument("--output", default=str(输入目录), help="output input directory")
	解析器.add_argument("--seed", type=int, default=20260728, help="fixed shuffle seed")
	参数 = 解析器.parse_args()

	转换(路径库.Path(参数.dataset), 路径库.Path(参数.output), 参数.seed)


if __name__ == "__main__":
	主函数()
