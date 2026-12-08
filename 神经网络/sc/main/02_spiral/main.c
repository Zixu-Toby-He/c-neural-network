#include <math.h>
#include <stdio.h>
#include <stdlib.h>

#include "dataset.h"
#include "demo_util.h"
#include "neural.h"

/*
 * 示例 02：三臂螺旋分类
 *
 * 和前一个示例不同，这里用旧式的“层数 + 每层宽度”接口建网，展示兼容用法：
 *     2 --矩阵 x tanh--> 12 --矩阵 x softmax--> 3
 *
 * 关键变化：softmax 现在是一个真正的激励算子，参与训练、参与推理，
 * 不再是训练代码之外单独补的一步。整个网络仍然只是一棵向量算子图。
 */

#define 项目名 "02_spiral"
#define 默认训练轮数 3000
#define 隐藏单元数 12
#define 每类样本数 40
#define 类别数 3
#define 网格半径 1.25
#define 网格步数 200
#define 随机种子 2025

static double 均匀随机(void)
{
	return (double)rand() / (double)RAND_MAX;
}

static 数据集_t* 创建训练集(void)
{
	数据集_t* 数据集 = 数据集_新建(2, 类别数, 每类样本数 * 类别数);
	if (数据集 == NULL)
	{
		return NULL;
	}

	srand(随机种子);
	for (unsigned int 类别 = 0; 类别 < 类别数; 类别++)
	{
		for (unsigned int i = 0; i < 每类样本数; i++)
		{
			unsigned int 序号 = 类别 * 每类样本数 + i;
			// 三条手臂沿不同角度向外盘旋，半径越大越容易被线性模型分开
			double t     = ((double)i + 0.5 * 均匀随机()) / (double)每类样本数;
			double 角度  = 2.0 * 3.14159265358979323846 * (double)类别 / (double)类别数
				+ 3.4 * t
				+ 0.12 * (均匀随机() - 0.5);
			double 半径  = 0.15 + 0.85 * t;

			double* 自变量 = 数据集_获取一组自变量参数(数据集, 序号);
			double* 函数值 = 数据集_获取一组函数值参数(数据集, 序号);
			自变量[0] = 半径 * cos(角度);
			自变量[1] = 半径 * sin(角度);
			for (unsigned int k = 0; k < 类别数; k++)
			{
				函数值[k] = (k == 类别) ? 1.0 : 0.0;
			}
		}
	}
	return 数据集;
}

static unsigned int 预测类别(神经网络_t* 网络, const double* 输入)
{
	double 输出[类别数];
	推理计算(网络, 输出, (double*)输入);

	unsigned int 最大序号 = 0;
	for (unsigned int i = 1; i < 类别数; i++)
	{
		if (输出[i] > 输出[最大序号])
		{
			最大序号 = i;
		}
	}
	return 最大序号;
}

static double 训练准确率(神经网络_t* 网络, 数据集_t* 数据集)
{
	unsigned int 正确个数 = 0;
	for (unsigned int i = 0; i < (*数据集).结果集数量; i++)
	{
		double* 自变量 = 数据集_获取一组自变量参数(数据集, i);
		double* 函数值 = 数据集_获取一组函数值参数(数据集, i);
		unsigned int 目标 = 0;
		for (unsigned int k = 1; k < 类别数; k++)
		{
			if (函数值[k] > 函数值[目标])
			{
				目标 = k;
			}
		}
		if (预测类别(网络, 自变量) == 目标)
		{
			正确个数++;
		}
	}
	return (double)正确个数 / (double)(*数据集).结果集数量;
}

static bool 写出网格结果(神经网络_t* 网络, const char* 文件路径)
{
	FILE* 文件 = fopen(文件路径, "w");
	if (文件 == NULL)
	{
		return false;
	}

	fprintf(文件, "x,y,p0,p1,p2,prd\n");
	double 输出[类别数];
	double 输入[2];
	for (unsigned int 行 = 0; 行 <= 网格步数; 行++)
	{
		double y = 网格半径 * (2.0 * (double)行 / (double)网格步数 - 1.0);
		for (unsigned int 列 = 0; 列 <= 网格步数; 列++)
		{
			double x = 网格半径 * (2.0 * (double)列 / (double)网格步数 - 1.0);
			输入[0] = x;
			输入[1] = y;
			推理计算(网络, 输出, 输入);

			unsigned int 最大序号 = 0;
			for (unsigned int k = 1; k < 类别数; k++)
			{
				if (输出[k] > 输出[最大序号])
				{
					最大序号 = k;
				}
			}
			fprintf(
				文件,
				"%.6g,%.6g,%.8g,%.8g,%.8g,%u\n",
				x,
				y,
				输出[0],
				输出[1],
				输出[2],
				最大序号
			);
		}
	}

	fclose(文件);
	return true;
}

static bool 写出训练样本(数据集_t* 数据集, const char* 文件路径)
{
	FILE* 文件 = fopen(文件路径, "w");
	if (文件 == NULL)
	{
		return false;
	}
	fprintf(文件, "x,y,aim\n");
	for (unsigned int i = 0; i < (*数据集).结果集数量; i++)
	{
		double* 自变量 = 数据集_获取一组自变量参数(数据集, i);
		double* 函数值 = 数据集_获取一组函数值参数(数据集, i);
		unsigned int 类别 = 0;
		for (unsigned int k = 1; k < 类别数; k++)
		{
			if (函数值[k] > 函数值[类别])
			{
				类别 = k;
			}
		}
		fprintf(文件, "%.10g,%.10g,%u\n", 自变量[0], 自变量[1], 类别);
	}
	fclose(文件);
	return true;
}

int main(int argc, char** argv)
{
	// 可以在命令行临时指定训练轮数，方便先小跑一段再决定要不要加大预算
	unsigned int 本次训练轮数 = 默认训练轮数;
	if (argc > 1)
	{
		long 命令行轮数 = strtol(argv[1], NULL, 10);
		if (命令行轮数 > 0)
		{
			本次训练轮数 = (unsigned int)命令行轮数;
		}
	}

	// 第二个参数是 softmax 的温度：越大输出越平缓，越小越接近 one-hot
	double 温度 = 1.0;
	if (argc > 2)
	{
		double 命令行温度 = atof(argv[2]);
		if (命令行温度 > 0)
		{
			温度 = 命令行温度;
		}
	}

	char 训练日志路径[4096];
	char 网格路径[4096];
	char 样本路径[4096];
	char 权重文本路径[4096];
	char 权重二进制路径[4096];
	char 输出目录[4096];

	puts("========================================");
	puts(" 示例 02：三臂螺旋分类（softmax 参与建网）");
	puts("========================================");

	数据集_t* 训练集 = 创建训练集();
	if (训练集 == NULL)
	{
		puts("数据集创建失败");
		return 1;
	}

	// 显式搭图：矩阵和激励都只是向量算子，softmax 带上温度
	向量算子_t* 第一层矩阵 = 向量算子_新建_矩阵(2, 隐藏单元数, true);
	向量算子_t* 第一层激励 = 向量算子_新建_激励(tanh激励函数, 隐藏单元数, NULL);
	向量算子_t* 第二层矩阵 = 向量算子_新建_矩阵(隐藏单元数, 类别数, true);
	向量算子_t* 第二层激励 = 向量算子_新建_softmax(类别数, 温度);
	向量算子_t* 第一层子算子[2] = { 第一层矩阵, 第一层激励 };
	向量算子_t* 第二层子算子[2] = { 第二层矩阵, 第二层激励 };
	向量算子_t* 第一层 = 向量算子_新建_串联(第一层子算子, 2);
	向量算子_t* 第二层 = 向量算子_新建_串联(第二层子算子, 2);
	向量算子_t* 各层[2] = { 第一层, 第二层 };
	向量算子_t* 顶层 = 向量算子_新建_串联(各层, 2);
	神经网络_t* 网络 = 神经网络_新建(顶层);
	if (网络 == NULL)
	{
		puts("网络创建失败");
		数据集_销毁(训练集);
		return 1;
	}
	神经网络_随机初始化(网络, 随机种子, 1.0);

	printf("网络结构：2 -> %u (tanh) -> %u (softmax, T=%g)\n", 隐藏单元数, 类别数, 温度);
	printf("可训练参数：%u 个，冻结参数：%u 个\n", 神经网络_参数个数(网络), 神经网络_冻结参数个数(网络));
	printf("训练样本：%u 个\n\n", (*训练集).结果集数量);

	if (!准备子输出目录(输出目录, sizeof(输出目录), 项目名)
		|| !拼接路径(训练日志路径, sizeof(训练日志路径), 输出目录, "train.csv")
		|| !拼接路径(网格路径, sizeof(网格路径), 输出目录, "grid.csv")
		|| !拼接路径(样本路径, sizeof(样本路径), 输出目录, "samples.csv")
		|| !拼接路径(权重文本路径, sizeof(权重文本路径), 输出目录, "weights.txt")
		|| !拼接路径(权重二进制路径, sizeof(权重二进制路径), 输出目录, "model.bin"))
	{
		puts("输出路径准备失败");
		销毁神经网络(网络);
		数据集_销毁(训练集);
		return 1;
	}

	printf("训练前准确率：%.2f%%，误差：%.8g\n", 100.0 * 训练准确率(网络, 训练集), 神经网络_误差(网络, (训练集_t*)训练集));
	训练_带日志(网络, (训练集_t*)训练集, 本次训练轮数, 训练日志路径);
	printf("训练后准确率：%.2f%%，误差：%.8g\n", 100.0 * 训练准确率(网络, 训练集), 神经网络_误差(网络, (训练集_t*)训练集));

	写出训练样本(训练集, 样本路径);
	if (!写出网格结果(网络, 网格路径))
	{
		puts("网格结果写出失败");
	}
	写入到txt文件(网络, 权重文本路径);
	if (!写入到bin文件(网络, 权重二进制路径))
	{
		puts("二进制模型写出失败");
	}

	// 用读回来的模型再跑一遍，验证二进制格式能完整还原整棵算子图
	神经网络_t* 重新载入 = 从bin文件读取(权重二进制路径);
	if (重新载入 != NULL)
	{
		printf(
			"重新载入模型：输入 %u 维，输出 %u 维，参数 %u 个，准确率 %.2f%%\n",
			神经网络_输入维数(重新载入),
			神经网络_输出维数(重新载入),
			神经网络_参数个数(重新载入),
			100.0 * 训练准确率(重新载入, 训练集)
		);
		char 重载描述[2048];
		向量算子_描述(神经网络_算子(重新载入), 重载描述, sizeof(重载描述));
		printf("重载后的算子图（注意 softmax 的温度也被恢复了）：\n%s\n", 重载描述);
		销毁神经网络(重新载入);
	}

	char 显示路径[4096];
	printf("\n输出目录：%s\n", 路径转UTF8(输出目录, 显示路径, sizeof(显示路径)));
	销毁神经网络(网络);
	数据集_销毁(训练集);
	return 0;
}
