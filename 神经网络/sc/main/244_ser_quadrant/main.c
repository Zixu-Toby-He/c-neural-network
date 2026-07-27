#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define PATH_SEP '\\'
#define mkdir_one(path) _mkdir(path)
#else
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#define PATH_SEP '/'
#define mkdir_one(path) mkdir(path, 0755)
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#include "activate.h"
#include "dataset.h"
#include "math_base.h"
#include "neural.h"

#include "other.h"

#define 项目名 "244_ser_quadrant"
#define 训练总轮数 2048

static int get_exe_dir(char* out_dir, size_t out_dir_size)
{
	if (out_dir == NULL || out_dir_size == 0)
	{
		return 0;
	}

#ifdef _WIN32
	DWORD len = GetModuleFileNameA(NULL, out_dir, (DWORD)out_dir_size);
	if (len == 0 || len >= out_dir_size)
	{
		return 0;
	}
#else
	ssize_t len = readlink("/proc/self/exe", out_dir, out_dir_size - 1);
	if (len <= 0 || (size_t)len >= out_dir_size)
	{
		return 0;
	}
	out_dir[len] = '\0';
#endif

	char* last_slash = strrchr(out_dir, '/');
	char* last_backslash = strrchr(out_dir, '\\');
	char* last_sep = last_slash;
	if (last_backslash != NULL && (last_sep == NULL || last_backslash > last_sep))
	{
		last_sep = last_backslash;
	}
	if (last_sep == NULL)
	{
		return 0;
	}
	*last_sep = '\0';
	return 1;
}

static int join_path(char* 结果, size_t 结果长度, const char* 目录, const char* 文件名)
{
	return snprintf(结果, 结果长度, "%s%c%s", 目录, PATH_SEP, 文件名) < (int)结果长度;
}

static int 准备输出目录(char* 输出目录, size_t 输出目录长度)
{
	char exe目录[PATH_MAX];
	if (!get_exe_dir(exe目录, sizeof(exe目录)))
	{
		return 0;
	}
	if (!join_path(输出目录, 输出目录长度, exe目录, "output"))
	{
		return 0;
	}
	mkdir_one(输出目录);
	return 1;
}

static void 随机初始化权重(神经网络_t* 神经网络)
{
	srand(56);
	for (unsigned int i = 0; i < (*神经网络).矩阵参数个数; i++)
	{
		(*神经网络).缓存池[i] = ((double)rand() / RAND_MAX) * 2.0 - 1.0;
	}
}

static void 推理计算_带softmax(神经网络_t* 神经网络, double* 输出结果, double* 输入参数)
{
	double celu输出[4];
	推理计算(神经网络, celu输出, 输入参数);
	softmax归一化函数(输出结果, celu输出, 4, NULL);
}

static double 评价函数_带softmax(double* 矩阵参数, unsigned int 矩阵参数个数, void* 神经网络与训练集)
{
	(void)矩阵参数;
	(void)矩阵参数个数;
	神经网络_t* 神经网络 = (神经网络_t*)(((void**)神经网络与训练集)[0]);
	训练集_t* 训练集 = (训练集_t*)(((void**)神经网络与训练集)[1]);
	double 推理结果[4];
	double 距离平方和 = 0;

	for (size_t i = 0; i < (*训练集).结果集数量; i++)
	{
		推理计算_带softmax(
			神经网络,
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

static void 写入梯度下降日志(FILE* 日志文件, unsigned int 轮数, double 偏差)
{
	if (日志文件 != NULL)
	{
		fprintf(日志文件, "%u,%.17g\n", 轮数, 偏差);
	}
}

static void 训练_带日志_带softmax(神经网络_t* 神经网络, 训练集_t* 训练集, unsigned int 训练轮数, char* 日志文件路径)
{
	FILE* 梯度下降日志文件 = NULL;
	if (日志文件路径 != NULL)
	{
		梯度下降日志文件 = fopen(日志文件路径, "w");
	}
	if (梯度下降日志文件 != NULL)
	{
		fprintf(梯度下降日志文件, "i,diff\n");
	}

	void* 状态参数[2] = { (void*)神经网络, (void*)训练集 };
	const unsigned int 单步轮数 = 8;
	unsigned int 已训练轮数 = 0;
	double 当前步长 = 128.0;
	double 当前误差 = 评价函数_带softmax((*神经网络).缓存池, (*神经网络).矩阵参数个数, (void*)状态参数);

	puts("开始训练");
	写入梯度下降日志(梯度下降日志文件, 已训练轮数, 当前误差);
	while (已训练轮数 < 训练轮数)
	{
		unsigned int 本次轮数 = 训练轮数 - 已训练轮数;
		if (本次轮数 > 单步轮数)
		{
			本次轮数 = 单步轮数;
		}

		当前步长 = 梯度下降求解_本地修改(
			(*神经网络).缓存池,
			(*神经网络).矩阵参数个数,
			评价函数_带softmax,
			(void*)状态参数,
			当前步长,
			本次轮数
		);
		已训练轮数 += 本次轮数;
		当前误差 = 评价函数_带softmax((*神经网络).缓存池, (*神经网络).矩阵参数个数, (void*)状态参数);
		写入梯度下降日志(梯度下降日志文件, 已训练轮数, 当前误差);
		if (当前步长 < 1e-10)
		{
			printf("当前模型满足要求，退出训练。轮数：%u，误差：%.17g，当前步长：%g\n", 已训练轮数, 当前误差, 当前步长);
			break;
		}
	}
	printf("训练完成。轮数：%u，误差：%.17g，当前步长：%g\n", 已训练轮数, 当前误差, 当前步长);

	if (梯度下降日志文件 != NULL)
	{
		fclose(梯度下降日志文件);
	}
}

static int 写出推理结果(神经网络_t* 神经网络, 数据集_t* 推理集, const char* 文件路径)
{
	FILE* 文件 = fopen(文件路径, "w");
	if (文件 == NULL)
	{
		return 0;
	}

	fprintf(文件, "x,y,q1_aim,q2_aim,q3_aim,q4_aim,q1_prd,q2_prd,q3_prd,q4_prd,d1,d2,d3,d4");
	for (unsigned int 层索引 = 0; 层索引 < (*神经网络).层数; 层索引++)
	{
		单层神经网络_t* 单层 = &(*神经网络).所有层[层索引];
		for (unsigned int 神经元索引 = 0; 神经元索引 < (*单层).传出参数个数; 神经元索引++)
		{
			fprintf(文件, ",l%u_n%u", 层索引 + 1, 神经元索引 + 1);
		}
	}
	fprintf(文件, "\n");

	unsigned int 下一个打印节点 = 1;
	unsigned int 总打印节点数 = 16;
	for (size_t i = 0; i < (*推理集).结果集数量; i++)
	{
		double 推理结果[4];
		double* 自变量 = 数据集_获取一组自变量参数(推理集, (unsigned int)i);
		double* 函数值 = 数据集_获取一组函数值参数(推理集, (unsigned int)i);
		推理计算_带softmax(神经网络, 推理结果, 自变量);
		fprintf(文件,
			"%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g,%.10g",
			自变量[0],
			自变量[1],
			函数值[0],
			函数值[1],
			函数值[2],
			函数值[3],
			推理结果[0],
			推理结果[1],
			推理结果[2],
			推理结果[3],
			推理结果[0] - 函数值[0],
			推理结果[1] - 函数值[1],
			推理结果[2] - 函数值[2],
			推理结果[3] - 函数值[3]
		);
		for (unsigned int 层索引 = 0; 层索引 < (*神经网络).层数; 层索引++)
		{
			单层神经网络_t* 单层 = &(*神经网络).所有层[层索引];
			for (unsigned int 神经元索引 = 0; 神经元索引 < (*单层).传出参数个数; 神经元索引++)
			{
				fprintf(文件, ",%.10g", (*单层).该层激励数值[神经元索引]);
			}
		}
		fprintf(文件, "\n");
		while (
			下一个打印节点 <= 总打印节点数 &&
			(unsigned long long)(i + 1) * 总打印节点数 >= (unsigned long long)(*推理集).结果集数量 * 下一个打印节点
		)
		{
			printf(
				"推理结果写出进度：%.2f%% (%zu/%u)\n",
				100.0 * 下一个打印节点 / 总打印节点数,
				i + 1,
				(*推理集).结果集数量
			);
			下一个打印节点++;
		}
	}

	fclose(文件);
	return 1;
}

int main()
{
#define _层数 2
	char 输出目录[PATH_MAX];
	char 权重文本路径[PATH_MAX];
	char 权重原始数据路径[PATH_MAX];
	char 推理结果路径[PATH_MAX];
	char 训练日志路径[PATH_MAX];

	puts("创建并整理数据集");
	数据集_t* 训练集 = 数据集_新建(2, 4, 训练集长度);
	数据集_t* 推理集 = 数据集_新建(2, 4, 推理集长度);
	填充训练集(训练集);
	填充推理集(推理集);

	unsigned int 各层参数个数[_层数 + 1] = { 2, 4, 4 };
	激励函数_t 各层激励函数[_层数] = { sigmoid激励函数, celu激励函数 };
	puts("创建神经网络");
	神经网络_t* 神经网络 = 新建神经网络(_层数, 各层参数个数, 各层激励函数);
	随机初始化权重(神经网络);
	puts("神经网络创建完成：2 --矩阵 x sigmoid--> 4 --矩阵 x celu--> 4 --softmax--> 4");

	if (!准备输出目录(输出目录, sizeof(输出目录)))
	{
		puts("输出目录创建失败");
		销毁神经网络(神经网络);
		数据集_销毁(训练集);
		数据集_销毁(推理集);
		return 1;
	}

	join_path(权重文本路径, sizeof(权重文本路径), 输出目录, "result_weight_" 项目名 ".txt");
	join_path(权重原始数据路径, sizeof(权重原始数据路径), 输出目录, "result_weight_" 项目名 "_raw.bin");
	join_path(推理结果路径, sizeof(推理结果路径), 输出目录, "result_predict_" 项目名 ".csv");
	join_path(训练日志路径, sizeof(训练日志路径), 输出目录, "train.csv");

	训练_带日志_带softmax(神经网络, (训练集_t*)训练集, 训练总轮数, 训练日志路径);

	写入到txt文件(神经网络, 权重文本路径);
	写入到bin文件(神经网络, 权重原始数据路径, !判断是否有非标激励函数());
	if (!写出推理结果(神经网络, 推理集, 推理结果路径))
	{
		puts("推理结果写出失败");
	}

	puts("销毁神经网络与数据集");
	销毁神经网络(神经网络);
	数据集_销毁(训练集);
	数据集_销毁(推理集);
	puts("神经网络与数据集销毁完成");
	return 0;
}