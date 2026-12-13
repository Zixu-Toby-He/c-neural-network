# -*- coding: utf-8 -*-
"""从 scikit-learn 自带的花卉样本生成 05 示例的 128x128 灰度 PNG。

生成的 PNG 刻意使用 zlib 的“存储块”和滤波器 0，
这样 C 端的 png_tool.c 不需要 Huffman 解码就能读它。
文件仍然是标准 PNG，任何看图软件都能打开。
"""

import os
import struct
import zlib

from PIL import Image
from sklearn.datasets import load_sample_image

基础目录 = os.path.dirname(os.path.abspath(__file__))


def 写出最小PNG(路径, 像素, 宽, 高):
	"""像素为按行排列的 8 位灰度字节串。"""
	原始 = b"".join(b"\x00" + 像素[y * 宽:(y + 1) * 宽] for y in range(高))

	# zlib 头 + 若干存储块（BTYPE=00）+ Adler32
	压缩 = bytearray(b"\x78\x01")
	偏移 = 0
	while True:
		块 = 原始[偏移:偏移 + 65535]
		偏移 += len(块)
		最终 = 1 if 偏移 >= len(原始) else 0
		压缩.append(最终)
		压缩 += struct.pack("<HH", len(块), len(块) ^ 0xFFFF)
		压缩 += 块
		if 最终:
			break
	压缩 += struct.pack(">I", zlib.adler32(原始) & 0xFFFFFFFF)

	def PNG块(类型, 负载):
		return (
			struct.pack(">I", len(负载))
			+ 类型
			+ 负载
			+ struct.pack(">I", zlib.crc32(类型 + 负载) & 0xFFFFFFFF)
		)

	头部 = struct.pack(">IIBBBBB", 宽, 高, 8, 0, 0, 0, 0)
	with open(路径, "wb") as 文件:
		文件.write(b"\x89PNG\r\n\x1a\n")
		文件.write(PNG块(b"IHDR", 头部))
		文件.write(PNG块(b"IDAT", bytes(压缩)))
		文件.write(PNG块(b"IEND", b""))


彩色 = load_sample_image("flower.jpg")
灰度 = Image.fromarray(彩色.astype("uint8")).convert("L").resize((128, 128), Image.LANCZOS)
输出路径 = os.path.join(基础目录, "flower.png")
写出最小PNG(输出路径, 灰度.tobytes(), 128, 128)
print("已生成：", 输出路径)
