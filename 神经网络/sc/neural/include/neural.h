#ifndef __NEURAL_H__
#define __NEURAL_H__

#include <stdbool.h>

#include "vector_op.h"

typedef struct 训练集_t
{
	unsigned int 结果集数量;
	unsigned int 自变量单组长度;
	unsigned int 函数值单组长度;
	double*      自变量数据集;
	double*      函数值数据集;
}
训练集_t;

/*
 * 神经网络 = 一棵向量算子图 + 一块存放“可训练参数”的连续内存。
 *
 * 冻结参数不进入参数池，所以训练器从来不会碰它们；
 * 参数池的布局由算子图先序遍历决定，与具体结构无关。
 */
typedef struct 神经网络_t
{
	向量算子_t* 算子;
	double*     参数池;
	unsigned int 参数个数;       // 可训练参数
	unsigned int 冻结参数个数;
}
神经网络_t;

// 由一棵算子图建网络；无论成功与否都会接管（或销毁）传入的算子
神经网络_t* 神经网络_新建(向量算子_t* 顶层算子);

unsigned int 神经网络_输入维数(神经网络_t* 网络);
unsigned int 神经网络_输出维数(神经网络_t* 网络);
unsigned int 神经网络_参数个数(神经网络_t* 网络);
unsigned int 神经网络_冻结参数个数(神经网络_t* 网络);
向量算子_t*  神经网络_算子(神经网络_t* 网络);
double*      神经网络_参数池(神经网络_t* 网络);

// 只初始化可训练的矩阵权重；冻结参数保持原样
void 神经网络_随机初始化(神经网络_t* 网络, unsigned int 种子, double 幅度);
void 神经网络_清零参数(神经网络_t* 网络);

void 推理计算(神经网络_t* 网络, double* 输出结果, double* 输入参数);

// 数据集上的平方误差之和
double 神经网络_误差(神经网络_t* 网络, 训练集_t* 训练集);

// 经典固定步长梯度下降 + 回溯线搜索
void 训练(神经网络_t* 网络, 训练集_t* 训练集, unsigned int 训练轮数);
void 训练_带日志(神经网络_t* 网络, 训练集_t* 训练集, unsigned int 训练轮数, char* 日志文件路径);

// 同一套有限差分梯度，改用 Adam 自适应步长（只更新可训练参数）
void 训练_Adam(
	神经网络_t* 网络,
	训练集_t* 训练集,
	unsigned int 迭代次数,
	double 学习率,
	char* 日志文件路径
);

/* 二进制模型：保存整棵算子图（结构、参数、可训练标志、温度等） */
bool        写入到bin文件(神经网络_t* 网络, char* 文件路径);
神经网络_t* 从bin文件读取(char* 文件路径);
bool        写入到txt文件(神经网络_t* 网络, char* 文件路径);

void 销毁神经网络(神经网络_t* 网络);

#endif
