import argparse as 参数解析
import pathlib as 路径库

import cv2
import numpy as 数组库


项目目录 = 路径库.Path(__file__).resolve().parent
默认数据集目录 = 项目目录 / "dataset"


def 读取灰度图(路径):
	数据 = 数组库.fromfile(str(路径), dtype=数组库.uint8)
	图片 = cv2.imdecode(数据, cv2.IMREAD_GRAYSCALE)
	if 图片 is None:
		raise ValueError(f"failed to read image: {路径}")
	return 图片


def 写入图片(路径, 图片):
	路径.parent.mkdir(parents=True, exist_ok=True)
	成功, 编码图片 = cv2.imencode(".png", 图片)
	if not 成功:
		raise RuntimeError(f"failed to encode image: {路径}")
	编码图片.tofile(str(路径))


def 必要时反色为白底(图片):
	上边 = 图片[0, :]
	下边 = 图片[-1, :]
	左边 = 图片[:, 0]
	右边 = 图片[:, -1]
	边框均值 = float(数组库.concatenate([上边, 下边, 左边, 右边]).mean())
	if 边框均值 < 128.0:
		return 255 - 图片
	return 图片


def 预处理图片(路径):
	图片 = 读取灰度图(路径)
	图片 = 必要时反色为白底(图片)
	if 图片.shape != (16, 16):
		插值方式 = cv2.INTER_AREA if 图片.shape[0] > 16 or 图片.shape[1] > 16 else cv2.INTER_CUBIC
		图片 = cv2.resize(图片, (16, 16), interpolation=插值方式)
	return 数组库.clip(图片, 0, 255).astype(数组库.uint8)


def 遍历图片(路径):
	return sorted(候选 for 候选 in 路径.rglob("*.png") if 候选.is_file())


def 主函数():
	解析器 = 参数解析.ArgumentParser(description="Convert PNG digit images to 16x16 grayscale PNG files.")
	解析器.add_argument("source", nargs="?", default=str(默认数据集目录), help="source image directory")
	解析器.add_argument("dest", nargs="?", default=None, help="destination directory; defaults to in-place")
	参数 = 解析器.parse_args()

	源目录 = 路径库.Path(参数.source).resolve()
	目标目录 = 路径库.Path(参数.dest).resolve() if 参数.dest else 源目录
	if not 源目录.exists():
		raise FileNotFoundError(源目录)

	处理数量 = 0
	for 源路径 in 遍历图片(源目录):
		相对路径 = 源路径.relative_to(源目录)
		目标路径 = 目标目录 / 相对路径
		写入图片(目标路径, 预处理图片(源路径))
		处理数量 += 1

	print(f"source: {源目录}")
	print(f"dest: {目标目录}")
	print(f"processed: {处理数量}")


if __name__ == "__main__":
	主函数()
