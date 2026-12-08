#include <stdio.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>
#include <stdarg.h>

#include "neural.h"
#include "math_base.h"

static void 写入训练日志(void* 日志文件, const char* 格式, ...);
static double 评价函数(double* 参数, unsigned int 参数个数, void* 神经网络与训练集);

/* ---------------------------------------------------------------- 构造 */

神经网络_t* 神经网络_新建(向量算子_t* 顶层算子)
{
	if (顶层算子 == NULL)
	{
		return NULL;
	}

	unsigned int 参数个数 = 向量算子_参数个数(顶层算子);
	double* 参数池 = NULL;
	if (参数个数 > 0)
	{
		参数池 = (double*)malloc(参数个数 * sizeof(double));
		if (参数池 == NULL)
		{
			fprintf(stderr, "神经网络：内存不足\n");
			向量算子_销毁(顶层算子);
			return NULL;
		}
	}
	// 把整棵树的参数收拢到一块连续内存里，训练时就能当作一个长向量处理
	向量算子_绑定参数(顶层算子, 参数池, 0);

	神经网络_t* 网络 = (神经网络_t*)malloc(sizeof(神经网络_t));
	if (网络 == NULL)
	{
		fprintf(stderr, "神经网络：内存不足\n");
		free(参数池);
		向量算子_销毁(顶层算子);
		return NULL;
	}
	(*网络).算子     = 顶层算子;
	(*网络).参数池   = 参数池;
	(*网络).参数个数 = 参数个数;
	return 网络;
}

static 向量算子_t* 构建_全连接层(unsigned int 输入维数, unsigned int 输出维数, 激励函数_t 激励函数)
{
	向量算子_t* 矩阵 = 向量算子_新建_矩阵(输入维数, 输出维数);
	向量算子_t* 激励 = 向量算子_新建_激励(激励函数, 输出维数, NULL);
	向量算子_t* 子算子[2] = { 矩阵, 激励 };
	向量算子_t* 层 = 向量算子_新建_串联(子算子, 2);
	if (层 == NULL)
	{
		向量算子_销毁(矩阵);
		向量算子_销毁(激励);
	}
	return 层;
}

神经网络_t* 新建神经网络(unsigned int 层数, unsigned int* 各层参数个数, 激励函数_t* 各层激励函数)
{
	if (层数 == 0 || 各层参数个数 == NULL || 各层激励函数 == NULL)
	{
		return NULL;
	}

	向量算子_t** 层数组 = (向量算子_t**)calloc(层数, sizeof(向量算子_t*));
	if (层数组 == NULL)
	{
		fprintf(stderr, "神经网络：内存不足\n");
		return NULL;
	}

	for (unsigned int i = 0; i < 层数; i++)
	{
		层数组[i] = 构建_全连接层(各层参数个数[i], 各层参数个数[i + 1], 各层激励函数[i]);
		if (层数组[i] == NULL)
		{
			for (unsigned int j = 0; j < i; j++)
			{
				向量算子_销毁(层数组[j]);
			}
			free(层数组);
			return NULL;
		}
	}

	向量算子_t* 顶层 = 向量算子_新建_串联(层数组, 层数);
	if (顶层 == NULL)
	{
		for (unsigned int i = 0; i < 层数; i++)
		{
			向量算子_销毁(层数组[i]);
		}
		free(层数组);
		return NULL;
	}
	free(层数组);

	return 神经网络_新建(顶层);
}

/* ---------------------------------------------------------------- 信息 */

unsigned int 神经网络_输入维数(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return 0;
	}
	return 向量算子_输入维数((*网络).算子);
}

unsigned int 神经网络_输出维数(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return 0;
	}
	return 向量算子_输出维数((*网络).算子);
}

unsigned int 神经网络_参数个数(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return 0;
	}
	return (*网络).参数个数;
}

向量算子_t* 神经网络_算子(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return NULL;
	}
	return (*网络).算子;
}

double* 神经网络_参数池(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return NULL;
	}
	return (*网络).参数池;
}

void 神经网络_随机初始化(神经网络_t* 网络, unsigned int 种子, double 幅度)
{
	if (网络 == NULL)
	{
		return;
	}
	向量算子_初始化参数((*网络).算子, 种子, 幅度);
}

void 神经网络_清零参数(神经网络_t* 网络)
{
	if (网络 == NULL || (*网络).参数池 == NULL)
	{
		return;
	}
	memset((*网络).参数池, 0, (*网络).参数个数 * sizeof(double));
}

/* ---------------------------------------------------------------- 推理与误差 */

void 推理计算(神经网络_t* 网络, double* 输出结果, double* 输入参数)
{
	if (网络 == NULL)
	{
		return;
	}
	向量算子_推理((*网络).算子, 输出结果, 输入参数);
}

static double 评价函数(double* 参数, unsigned int 参数个数, void* 神经网络与训练集)
{
	// 参数池本身就是网络里的那块内存，这里只是为了适配 计算函数_t 的签名
	(void)参数;
	(void)参数个数;

	神经网络_t* 网络   = (神经网络_t*)(((void**)神经网络与训练集)[0]);
	训练集_t*   训练集 = (训练集_t*)  (((void**)神经网络与训练集)[1]);
	double* 推理结果 = (*网络).算子->输出缓存;
	double 距离平方和 = 0;

	for (unsigned int i = 0; i < (*训练集).结果集数量; i++)
	{
		推理计算(
			网络,
			推理结果,
			(*训练集).自变量数据集 + i * (*训练集).自变量单组长度
		);
		距离平方和 += 获取两点距离平方(
			推理结果,
			(*训练集).函数值数据集 + i * (*训练集).函数值单组长度,
			(*训练集).函数值单组长度
		);
	}
	return 距离平方和;
}

double 神经网络_误差(神经网络_t* 网络, 训练集_t* 训练集)
{
	if (网络 == NULL || 训练集 == NULL)
	{
		return 0;
	}
	void* 状态参数[2] = { (void*)网络, (void*)训练集 };
	return 评价函数((*网络).参数池, (*网络).参数个数, (void*)状态参数);
}

/* ---------------------------------------------------------------- 日志 */

// 合法调用方法：
//     写入梯度下降日志(日志文件, 轮数, 偏差, false)
//     写入梯度下降日志(日志文件,    0,    0, true)
static void 写入梯度下降日志(FILE* 日志文件, unsigned int 轮数, double 偏差, bool 清空缓冲区)
{
	static struct
	{
		unsigned int 轮数;
		double 偏差;
	}
	写入数据[256] = {
		{0, 0}
	};
	static unsigned int i = 0;
	static char 缓冲区[8192];

	if (日志文件 == NULL)
	{
		return;
	}

	if (清空缓冲区)
	{
		unsigned int k = 0;
		for (unsigned int j = 0; j < i; j++)
		{
			k += sprintf(缓冲区 + k, "%u,%.17g\n", 写入数据[j].轮数, 写入数据[j].偏差);
		}
		i = 0;
		if (k > 0)
		{
			fputs(缓冲区, 日志文件);
		}
		fflush(日志文件);
		return;
	}

	写入数据[i].轮数 = 轮数;
	写入数据[i].偏差 = 偏差;
	i++;

	if (i >= 256)
	{
		unsigned int k = 0;
		for (unsigned int j = 0; j < 256; j++)
		{
			k += sprintf(缓冲区 + k, "%u,%.17g\n", 写入数据[j].轮数, 写入数据[j].偏差);
		}
		i = 0;
		fputs(缓冲区, 日志文件);
	}
}

static void 写入训练日志(void* 日志文件, const char* 格式, ...)
{
	va_list 参数;
	va_start(参数, 格式);
	va_list 参数副本;
	va_copy(参数副本, 参数);
	vprintf(格式, 参数);
	if (日志文件 != NULL)
	{
		vfprintf((FILE*)日志文件, 格式, 参数副本);
	}
	va_end(参数副本);
	va_end(参数);
}

/* ---------------------------------------------------------------- 训练 */

// 打开训练日志并写表头；路径为空时返回 NULL，表示只打印不写文件
static FILE* 打开训练日志(char* 日志文件路径)
{
	if (日志文件路径 == NULL)
	{
		return NULL;
	}
	FILE* 文件 = fopen(日志文件路径, "w");
	if (文件 != NULL)
	{
		fprintf(文件, "i,diff\n");
	}
	return 文件;
}

void 训练_带日志(神经网络_t* 网络, 训练集_t* 训练集, unsigned int 训练轮数, char* 日志文件路径)
{
	unsigned int 神经网络输入长度 = 神经网络_输入维数(网络);
	unsigned int 神经网络输出长度 = 神经网络_输出维数(网络);
	FILE* 梯度下降日志文件 = 打开训练日志(日志文件路径);

	if (网络 == NULL || 训练集 == NULL)
	{
		写入训练日志(NULL, "神经网络或训练集为空。\n");
		if (梯度下降日志文件)
		{
			fclose(梯度下降日志文件);
		}
		return;
	}
	if ((神经网络输入长度 != (*训练集).自变量单组长度) || (神经网络输出长度 != (*训练集).函数值单组长度))
	{
		写入训练日志(NULL, "神经网络与数据集输入输出长度不匹配。\n");
		if (梯度下降日志文件)
		{
			fclose(梯度下降日志文件);
		}
		return;
	}
	if (训练轮数 == 0)
	{
		写入训练日志(NULL, "训练轮数为 0，保持当前权重。\n");
		if (梯度下降日志文件)
		{
			fclose(梯度下降日志文件);
		}
		return;
	}
	if (神经网络_参数个数(网络) == 0)
	{
		写入训练日志(NULL, "网络没有可训练参数，跳过训练。\n");
		if (梯度下降日志文件)
		{
			fclose(梯度下降日志文件);
		}
		return;
	}

	void* 状态参数[2] = {(void*)网络, (void*)训练集};
	const unsigned int 单步轮数 = 8;
	const unsigned int 总打印节点数 = 16;
	unsigned int 下一个打印节点 = 1;
	unsigned int 已训练轮数 = 0;
	写入训练日志(NULL, "开始训练\n");
	double 当前步长 = 128.0;
	double 当前误差 = 评价函数((*网络).参数池, (*网络).参数个数, (void*)状态参数);
	写入梯度下降日志(梯度下降日志文件, 已训练轮数, 当前误差, false);
	while (已训练轮数 < 训练轮数)
	{
		unsigned int 本次轮数 = 训练轮数 - 已训练轮数;
		if (本次轮数 > 单步轮数)
		{
			本次轮数 = 单步轮数;
		}

		当前步长 = 梯度下降求解_本地修改(
			(*网络).参数池,
			(*网络).参数个数,
			评价函数,
			(void*)状态参数,
			当前步长,
			本次轮数
		);
		已训练轮数 += 本次轮数;
		当前误差 = 评价函数((*网络).参数池, (*网络).参数个数, (void*)状态参数);
		写入梯度下降日志(梯度下降日志文件, 已训练轮数, 当前误差, false);
		while (
			下一个打印节点 <= 总打印节点数 &&
			(unsigned long long)已训练轮数 * 总打印节点数 >= (unsigned long long)训练轮数 * 下一个打印节点
		)
		{
			写入训练日志(
				NULL,
				"训练进度：%.2f%% (%u/%u)，误差：%.17g，当前步长：%g\n",
				100.0 * 下一个打印节点 / 总打印节点数,
				已训练轮数,
				训练轮数,
				当前误差,
				当前步长
			);
			下一个打印节点++;
		}
		if(当前步长 < 1e-10)
		{
			写入训练日志(NULL, "当前模型满足要求，退出训练。轮数：%u，误差：%.17g，当前步长：%g\n", 已训练轮数, 当前误差, 当前步长);
			break;
		}
	}
	写入训练日志(NULL, "训练完成。轮数：%u，误差：%.17g，当前步长：%g\n", 已训练轮数, 当前误差, 当前步长);
	if (梯度下降日志文件)
	{
		写入梯度下降日志(梯度下降日志文件, 0, 0, true);
		fclose(梯度下降日志文件);
	}
}

void 训练(神经网络_t* 网络, 训练集_t* 训练集, unsigned int 训练轮数)
{
	训练_带日志(网络, 训练集, 训练轮数, NULL);
}

void 训练_Adam(
	神经网络_t* 网络,
	训练集_t* 训练集,
	unsigned int 迭代次数,
	double 学习率,
	char* 日志文件路径
)
{
	if (网络 == NULL || 训练集 == NULL)
	{
		写入训练日志(NULL, "神经网络或训练集为空。\n");
		return;
	}
	if (神经网络_输入维数(网络) != (*训练集).自变量单组长度
		|| 神经网络_输出维数(网络) != (*训练集).函数值单组长度)
	{
		写入训练日志(NULL, "神经网络与数据集输入输出长度不匹配。\n");
		return;
	}
	if (迭代次数 == 0 || (*网络).参数个数 == 0)
	{
		写入训练日志(NULL, "没有可训练的迭代轮数或参数，跳过训练。\n");
		return;
	}

	unsigned int 参数个数 = (*网络).参数个数;
	double* 梯度   = (double*)malloc(参数个数 * sizeof(double));
	double* 一阶矩 = (double*)calloc(参数个数, sizeof(double));
	double* 二阶矩 = (double*)calloc(参数个数, sizeof(double));
	if (梯度 == NULL || 一阶矩 == NULL || 二阶矩 == NULL)
	{
		写入训练日志(NULL, "Adam 训练所需内存不足。\n");
		free(梯度);
		free(一阶矩);
		free(二阶矩);
		return;
	}

	FILE* 日志文件 = 打开训练日志(日志文件路径);

	void* 状态参数[2] = { (void*)网络, (void*)训练集 };
	const double 一阶衰减   = 0.9;
	const double 二阶衰减   = 0.999;
	const double 数值稳定   = 1e-8;
	const double 差分步长   = 1e-4;
	double 一阶幂 = 1.0;
	double 二阶幂 = 1.0;

	写入训练日志(NULL, "开始训练（Adam，学习率 %g，迭代 %u 次）\n", 学习率, 迭代次数);
	double 当前误差 = 评价函数((*网络).参数池, 参数个数, (void*)状态参数);
	写入梯度下降日志(日志文件, 0, 当前误差, false);

	const unsigned int 总打印节点数 = 16;
	unsigned int 下一个打印节点 = 1;
	for (unsigned int 步 = 1; 步 <= 迭代次数; 步++)
	{
		// 有限差分梯度：和经典训练器共用同一个评价函数，因此对算子图结构没有要求
		获取梯度(梯度, (*网络).参数池, 评价函数, (void*)状态参数, 参数个数, 差分步长);

		一阶幂 *= 一阶衰减;
		二阶幂 *= 二阶衰减;
		double 一阶修正 = 1.0 - 一阶幂;
		double 二阶修正 = 1.0 - 二阶幂;
		// 学习率线性衰减到初始值的 20%，抑制后期 Adam 在极小误差附近的抖动
		double 当前学习率 = 学习率 * (1.0 - 0.8 * (double)(步 - 1) / (double)迭代次数);

		for (unsigned int i = 0; i < 参数个数; i++)
		{
			一阶矩[i] = 一阶衰减 * 一阶矩[i] + (1.0 - 一阶衰减) * 梯度[i];
			二阶矩[i] = 二阶衰减 * 二阶矩[i] + (1.0 - 二阶衰减) * 梯度[i] * 梯度[i];
			double 一阶估计 = 一阶矩[i] / 一阶修正;
			double 二阶估计 = 二阶矩[i] / 二阶修正;
			(*网络).参数池[i] -= 当前学习率 * 一阶估计 / (sqrt(二阶估计) + 数值稳定);
		}

		// 每 8 步记一次误差，和经典训练器的日志节奏保持一致
		if (步 % 8 == 0 || 步 == 迭代次数)
		{
			当前误差 = 评价函数((*网络).参数池, 参数个数, (void*)状态参数);
			写入梯度下降日志(日志文件, 步, 当前误差, false);
			while (
				下一个打印节点 <= 总打印节点数 &&
				(unsigned long long)步 * 总打印节点数 >= (unsigned long long)迭代次数 * 下一个打印节点
			)
			{
				写入训练日志(
					NULL,
					"训练进度：%.2f%% (%u/%u)，误差：%.17g\n",
					100.0 * 下一个打印节点 / 总打印节点数,
					步,
					迭代次数,
					当前误差
				);
				下一个打印节点++;
			}
		}
	}

	写入训练日志(NULL, "训练完成。迭代：%u，误差：%.17g\n", 迭代次数, 当前误差);
	if (日志文件)
	{
		写入梯度下降日志(日志文件, 0, 0, true);
		fclose(日志文件);
	}
	free(梯度);
	free(一阶矩);
	free(二阶矩);
}

/* ---------------------------------------------------------------- 保存与读取 */

bool 写入到bin文件(神经网络_t* 网络, char* 文件路径)
{
	if (网络 == NULL || 文件路径 == NULL)
	{
		return false;
	}
	return 向量算子_写入文件(文件路径, (*网络).算子);
}

神经网络_t* 从bin文件读取(char* 文件路径)
{
	if (文件路径 == NULL)
	{
		return NULL;
	}
	向量算子_t* 算子 = 向量算子_读取文件(文件路径);
	if (算子 == NULL)
	{
		return NULL;
	}
	return 神经网络_新建(算子);
}

bool 写入到txt文件(神经网络_t* 网络, char* 文件路径)
{
	if (网络 == NULL || 文件路径 == NULL)
	{
		return false;
	}

	FILE* 文件 = fopen(文件路径, "w");
	if (文件 == NULL)
	{
		return false;
	}

	fprintf(文件, "# 向量算子网络\n");
	fprintf(文件, "# 输入维数: %u\n", 神经网络_输入维数(网络));
	fprintf(文件, "# 输出维数: %u\n", 神经网络_输出维数(网络));
	fprintf(文件, "# 参数个数: %u\n", 神经网络_参数个数(网络));
	fprintf(文件, "# 节点个数: %u\n", 向量算子_节点个数((*网络).算子));
	fprintf(文件, "\n");

	向量算子_写入文本(文件, (*网络).算子, 0);

	if (fclose(文件) != 0)
	{
		return false;
	}
	return true;
}

void 销毁神经网络(神经网络_t* 网络)
{
	if (网络 == NULL)
	{
		return;
	}
	向量算子_销毁((*网络).算子);
	free((*网络).参数池);
	free(网络);
}
