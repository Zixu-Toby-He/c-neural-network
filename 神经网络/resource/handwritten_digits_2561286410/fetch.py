import argparse as 参数解析
import pathlib as 路径库

import cv2
import numpy as 数组库


项目目录 = 路径库.Path(__file__).resolve().parent
数据集目录 = 项目目录 / "dataset"


def 写入图片(路径, 图片):
	成功, 编码图片 = cv2.imencode(".png", 图片)
	if not 成功:
		raise RuntimeError(f"failed to encode {路径}")
	编码图片.tofile(str(路径))


def 加载手写数字数据集():
	from sklearn.datasets import load_digits as 加载数字

	数字数据 = 加载数字()
	return 数字数据.images, 数字数据.target


def 转换数字图片(图片):
	图片 = 图片.astype(数组库.float32)
	最大值 = float(图片.max())
	if 最大值 <= 0.0:
		缩放图片 = 数组库.zeros_like(图片, dtype=数组库.uint8)
	else:
		缩放图片 = 数组库.clip(图片 / 最大值 * 255.0, 0, 255).astype(数组库.uint8)

	白底图片 = 255 - 缩放图片
	return cv2.resize(白底图片, (16, 16), interpolation=cv2.INTER_CUBIC)


def 从内置数据集扩充(限制数量=None, 是否覆盖=False):
	数据集目录.mkdir(parents=True, exist_ok=True)
	图片列表, 标签列表 = 加载手写数字数据集()

	写入数量 = 0
	跳过数量 = 0
	for 索引, (图片, 标签) in enumerate(zip(图片列表, 标签列表)):
		if 限制数量 is not None and 写入数量 >= 限制数量:
			break
		输出路径 = 数据集目录 / f"sklearn_{索引:04d}_label_{int(标签)}.png"
		if 输出路径.exists() and not 是否覆盖:
			跳过数量 += 1
			continue
		写入图片(输出路径, 转换数字图片(图片))
		写入数量 += 1

	print(f"dataset: {数据集目录}")
	print(f"written: {写入数量}")
	print(f"skipped: {跳过数量}")


def 主函数():
	解析器 = 参数解析.ArgumentParser(description="Expand the handwritten digit dataset with sklearn bundled digits data.")
	解析器.add_argument("--limit", type=int, default=None, help="maximum number of new sklearn samples to write")
	解析器.add_argument("--overwrite", action="store_true", help="overwrite existing sklearn_*.png files")
	参数 = 解析器.parse_args()

	从内置数据集扩充(限制数量=参数.limit, 是否覆盖=参数.overwrite)


if __name__ == "__main__":
	主函数()
