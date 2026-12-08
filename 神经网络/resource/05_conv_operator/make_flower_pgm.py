# -*- coding: utf-8 -*-
"""从 scikit-learn 自带的花卉样本重新生成 05 示例的 128x128 灰度输入图。

scikit-learn 随包带了 china.jpg 和 flower.jpg 两张真实照片（见 load_sample_image），
这里把它们转成 PGM，交给 C 程序读取，避免为了读一张图引入图像解码库。
"""

import os

from PIL import Image
from sklearn.datasets import load_sample_image

基础目录 = os.path.dirname(os.path.abspath(__file__))

彩色 = load_sample_image("flower.jpg")
灰度 = Image.fromarray(彩色.astype("uint8")).convert("L").resize((128, 128), Image.LANCZOS)

输出路径 = os.path.join(基础目录, "flower.pgm")
灰度.save(输出路径)
print("已生成：", 输出路径)
