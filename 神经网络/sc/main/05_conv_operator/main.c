#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "demo_util.h"
#include "neural.h"

/*
 * 示例 05：用卷积算子处理一张真实照片
 *
 * 输入是一张 128x128 的灰度 PGM（由 scikit-learn 自带的花卉照片转换而来）。
 * 算子图：
 *
 *     拼接[
 *         卷积(3x3 高斯核),                       // 冻结参数：可分离高斯模糊
 *         串联[
 *             线性组合([卷积(3x3 高斯核), 恒等], 系数 = {1, -1}),
 *             绝对值激励
 *         ]
 *     ]
 *
 * 这里故意把卷积的 9 个权重 + 1 个偏置声明成“冻结参数”，
 * 用来说明参数块的设计：同一个图里，冻结参数不进参数池，训练器永远不会碰它们。
 * 线性组合的系数 {1, -1} 也是冻结的——残差、做差都只是这种固定线性组合的特例。
 */

#define 项目名 "05_conv_operator"
#define 图像宽 128
#define 图像高 128
#define 像素个数 (图像宽 * 图像高)
#define 预览边长 16

static unsigned char* 读取整个文件(const char* 路径, size_t* 长度)
{
	FILE* 文件 = fopen(路径, "rb");
	if (文件 == NULL)
	{
		return NULL;
	}
	if (fseek(文件, 0, SEEK_END) != 0)
	{
		fclose(文件);
		return NULL;
	}
	long 文件长度 = ftell(文件);
	if (文件长度 <= 0)
	{
		fclose(文件);
		return NULL;
	}
	rewind(文件);
	unsigned char* 缓冲 = (unsigned char*)malloc((size_t)文件长度);
	if (缓冲 == NULL)
	{
		fclose(文件);
		return NULL;
	}
	if (fread(缓冲, 1, (size_t)文件长度, 文件) != (size_t)文件长度)
	{
		free(缓冲);
		fclose(文件);
		return NULL;
	}
	fclose(文件);
	*长度 = (size_t)文件长度;
	return 缓冲;
}

// 从 PGM 文本头里读一个整数，跳过空白与 # 注释
static bool 读取头部整数(const unsigned char* 数据, size_t 长度, size_t* 位置, unsigned int* 结果)
{
	while (*位置 < 长度)
	{
		unsigned char 字节 = 数据[*位置];
		if (字节 == '#')
		{
			while (*位置 < 长度 && 数据[*位置] != '\n')
			{
				(*位置)++;
			}
		}
		else if (字节 == ' ' || 字节 == '\t' || 字节 == '\r' || 字节 == '\n')
		{
			(*位置)++;
		}
		else
		{
			break;
		}
	}
	if (*位置 >= 长度 || 数据[*位置] < '0' || 数据[*位置] > '9')
	{
		return false;
	}
	unsigned int 值 = 0;
	while (*位置 < 长度 && 数据[*位置] >= '0' && 数据[*位置] <= '9')
	{
		值 = 值 * 10 + (unsigned int)(数据[*位置] - '0');
		(*位置)++;
	}
	*结果 = 值;
	return true;
}

// 读取 P5 二进制 PGM，返回按行存放的 0~255 灰度
static unsigned char* 读取PGM(const char* 路径, unsigned int* 宽, unsigned int* 高)
{
	size_t 长度 = 0;
	unsigned char* 数据 = 读取整个文件(路径, &长度);
	if (数据 == NULL)
	{
		return NULL;
	}
	if (长度 < 2 || 数据[0] != 'P' || 数据[1] != '5')
	{
		free(数据);
		return NULL;
	}

	size_t 位置 = 2;
	unsigned int 宽值 = 0;
	unsigned int 高值 = 0;
	unsigned int 最大灰度 = 0;
	if (!读取头部整数(数据, 长度, &位置, &宽值)
		|| !读取头部整数(数据, 长度, &位置, &高值)
		|| !读取头部整数(数据, 长度, &位置, &最大灰度)
		|| 宽值 == 0 || 高值 == 0 || 最大灰度 != 255)
	{
		free(数据);
		return NULL;
	}
	if (位置 >= 长度)
	{
		free(数据);
		return NULL;
	}
	位置++;   // 跳过头结束处的单个空白字符
	if (位置 + (size_t)宽值 * 高值 > 长度)
	{
		free(数据);
		return NULL;
	}

	unsigned char* 像素 = (unsigned char*)malloc((size_t)宽值 * 高值);
	if (像素 == NULL)
	{
		free(数据);
		return NULL;
	}
	memcpy(像素, 数据 + 位置, (size_t)宽值 * 高值);
	free(数据);
	*宽 = 宽值;
	*高 = 高值;
	return 像素;
}

static bool 写出PGM(const char* 路径, const unsigned char* 像素, unsigned int 宽, unsigned int 高)
{
	FILE* 文件 = fopen(路径, "wb");
	if (文件 == NULL)
	{
		return false;
	}
	fprintf(文件, "P5\n%u %u\n255\n", 宽, 高);
	bool 成功 = fwrite(像素, 1, (size_t)宽 * 高, 文件) == (size_t)宽 * 高;
	if (fclose(文件) != 0)
	{
		成功 = false;
	}
	return 成功;
}

static unsigned char 限制到字节(double 值)
{
	if (值 < 0)
	{
		值 = 0;
	}
	if (值 > 255)
	{
		值 = 255;
	}
	return (unsigned char)(值 + 0.5);
}

// 把 128x128 的图按 8x8 平均缩小到 16x16，用字符画在控制台预览
static void 打印预览(const unsigned char* 像素, const char* 标题)
{
	static const char 灰度字符[] = " .:-=+*#%@";
	double 平均表[预览边长][预览边长];
	double 最大值 = 0;

	for (unsigned int 行 = 0; 行 < 预览边长; 行++)
	{
		for (unsigned int 列 = 0; 列 < 预览边长; 列++)
		{
			double 累加 = 0;
			for (unsigned int y = 0; y < 图像高 / 预览边长; y++)
			{
				for (unsigned int x = 0; x < 图像宽 / 预览边长; x++)
				{
					累加 += 像素[(行 * (图像高 / 预览边长) + y) * 图像宽 + 列 * (图像宽 / 预览边长) + x];
				}
			}
			double 平均 = 累加 / (double)((图像高 / 预览边长) * (图像宽 / 预览边长));
			平均表[行][列] = 平均;
			if (平均 > 最大值)
			{
				最大值 = 平均;
			}
		}
	}

	printf("%s\n", 标题);
	for (unsigned int 行 = 0; 行 < 预览边长; 行++)
	{
		for (unsigned int 列 = 0; 列 < 预览边长; 列++)
		{
			int 级别 = 0;
			if (最大值 > 0)
			{
				级别 = (int)(平均表[行][列] / 最大值 * 9.0);
			}
			if (级别 < 0)
			{
				级别 = 0;
			}
			if (级别 > 9)
			{
				级别 = 9;
			}
			printf("%c", 灰度字符[级别]);
		}
		printf("\n");
	}
}

int main(void)
{
	char 输入路径[4096];
	char 输入显示[4096];
	char 模糊路径[4096];
	char 边缘路径[4096];
	char 输出目录[4096];
	char 显示路径[4096];

	puts("========================================");
	puts(" 示例 05：用卷积算子处理真实照片");
	puts("========================================");

	if (!程序目录文件路径(输入路径, sizeof(输入路径), "flower.pgm"))
	{
		puts("无法定位 flower.pgm");
		return 1;
	}

	unsigned int 宽 = 0;
	unsigned int 高 = 0;
	unsigned char* 原图 = 读取PGM(输入路径, &宽, &高);
	if (原图 == NULL)
	{
		printf("读取 PGM 失败：%s\n", 路径转UTF8(输入路径, 输入显示, sizeof(输入显示)));
		return 1;
	}
	if (宽 != 图像宽 || 高 != 图像高)
	{
		printf("图像尺寸不对：%u x %u（期望 %u x %u）\n", 宽, 高, 图像宽, 图像高);
		free(原图);
		return 1;
	}
	printf("输入图像：%u x %u，%s\n", 宽, 高, 路径转UTF8(输入路径, 输入显示, sizeof(输入显示)));

	// 3x3 高斯核，权重之和为 1
	const double 高斯核[9] = {
		1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0,
		2.0 / 16.0, 4.0 / 16.0, 2.0 / 16.0,
		1.0 / 16.0, 2.0 / 16.0, 1.0 / 16.0,
	};

	// 两条独立的卷积支路：一条输出模糊图，一条参与高频提取
	向量算子_t* 模糊支路_展示 = 向量算子_新建_卷积2d(图像宽, 图像高, 3, 3, 高斯核, false);
	向量算子_t* 模糊支路_残差 = 向量算子_新建_卷积2d(图像宽, 图像高, 3, 3, 高斯核, false);
	向量算子_t* 恒等 = 向量算子_新建_恒等(像素个数);
	const double 差分系数[2] = { 1.0, -1.0 };
	向量算子_t* 差分 = 向量算子_新建_线性组合(
		(向量算子_t*[]){ 模糊支路_残差, 恒等 },
		2,
		差分系数,
		false
	);
	向量算子_t* 绝对值 = 向量算子_新建_激励(绝对值激励函数, 像素个数, NULL);
	向量算子_t* 高频子算子[2] = { 差分, 绝对值 };
	向量算子_t* 高频支路 = 向量算子_新建_串联(高频子算子, 2);

	向量算子_t* 拼接子算子[2] = { 模糊支路_展示, 高频支路 };
	向量算子_t* 顶层 = 向量算子_新建_拼接(拼接子算子, 2);
	神经网络_t* 网络 = 神经网络_新建(顶层);
	if (网络 == NULL)
	{
		puts("网络创建失败");
		free(原图);
		return 1;
	}

	char 描述[4096];
	向量算子_描述(神经网络_算子(网络), 描述, sizeof(描述));
	printf("\n手写算子图：\n%s\n", 描述);
	printf(
		"可训练参数：%u，冻结参数：%u（卷积核与组合系数都不参与训练）\n\n",
		神经网络_参数个数(网络),
		神经网络_冻结参数个数(网络)
	);

	double* 输入 = (double*)malloc(像素个数 * sizeof(double));
	double* 输出 = (double*)malloc(2 * 像素个数 * sizeof(double));
	unsigned char* 模糊图 = (unsigned char*)malloc(像素个数);
	unsigned char* 边缘图 = (unsigned char*)malloc(像素个数);
	if (输入 == NULL || 输出 == NULL || 模糊图 == NULL || 边缘图 == NULL)
	{
		puts("内存不足");
		free(输入);
		free(输出);
		free(模糊图);
		free(边缘图);
		free(原图);
		销毁神经网络(网络);
		return 1;
	}
	for (unsigned int i = 0; i < 像素个数; i++)
	{
		输入[i] = (double)原图[i];
	}

	推理计算(网络, 输出, 输入);
	for (unsigned int i = 0; i < 像素个数; i++)
	{
		模糊图[i] = 限制到字节(输出[i]);
		边缘图[i] = 限制到字节(输出[像素个数 + i]);
	}

	打印预览(原图, "原图（16x16 预览）");
	打印预览(模糊图, "\n高斯模糊");
	打印预览(边缘图, "\n高频边缘（模糊图减原图，取绝对值）");

	if (!准备子输出目录(输出目录, sizeof(输出目录), 项目名)
		|| !拼接路径(模糊路径, sizeof(模糊路径), 输出目录, "blur.pgm")
		|| !拼接路径(边缘路径, sizeof(边缘路径), 输出目录, "edge.pgm"))
	{
		puts("输出路径准备失败");
		free(输入);
		free(输出);
		free(模糊图);
		free(边缘图);
		free(原图);
		销毁神经网络(网络);
		return 1;
	}
	if (!写出PGM(模糊路径, 模糊图, 图像宽, 图像高)
		|| !写出PGM(边缘路径, 边缘图, 图像宽, 图像高))
	{
		puts("PGM 写出失败");
	}
	printf("\n输出目录：%s\n", 路径转UTF8(输出目录, 显示路径, sizeof(显示路径)));

	free(输入);
	free(输出);
	free(模糊图);
	free(边缘图);
	free(原图);
	销毁神经网络(网络);
	return 0;
}
