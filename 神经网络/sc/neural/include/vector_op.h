#ifndef __VECTOR_OP_H__
#define __VECTOR_OP_H__

#include <stdbool.h>
#include <stdio.h>

#include "activate.h"

/*
 * 向量算子（vector operator）
 *
 * 一个算子 = 一个向量函数 + 它的调节参数：
 *     结果 = 计算(输入, 调节参数)
 *
 * 矩阵乘法、激励函数、恒等、卷积、串联、拼接、线性组合，
 * 在类型上没有任何区别，都是 (向量函数_t, void* 调节参数) 的不同组合。
 * 矩阵乘法的权重就放在调节参数里，所以“矩阵”和“激励函数”彻底统一了。
 *
 * 参数块
 * ------
 * 每个算子可以声明若干参数块，每块带一个“可训练”标志：
 *     可训练 = true  -> 训练时收进连续参数池，会被梯度/进化算法更新
 *     可训练 = false -> 一直待在自己的内存里，训练完全不碰它
 * 于是同一个图里可以混用“手写的固定卷积核”和“待训练的矩阵”，
 * 残差也可以写成“系数固定的线性组合”，而不是一个不能改的特殊算子。
 */

typedef struct 向量算子_t 向量算子_t;

typedef struct 参数块_t
{
	double*      数据;
	unsigned int 个数;
	bool         可训练;
	bool         自持;       // 数据是否是算子自己申请的
	double**     回填指针;   // 数据搬家后，需要同步更新的指针（如 矩阵状态.参数）
	const char*  名称;
}
参数块_t;

struct 向量算子_t
{
	const char*  短名;       // 序列化与工厂分发用
	const char*  名称;       // 显示用
	向量函数_t   计算;
	void*        状态;       // 调节参数

	unsigned int 输入维数;
	unsigned int 输出维数;

	double       调节参数;   // 激励函数的标量调节参数（温度、斜率……）
	bool         有调节参数;

	参数块_t*    参数块;
	unsigned int 参数块个数;

	向量算子_t** 子算子;
	unsigned int 子算子个数;

	// 少数算子需要额外的几何信息（例如卷积的宽高、核大小），序列化时一并保存
	unsigned int 附加字段[4];
	unsigned int 附加字段个数;

	void (*销毁状态)(void*);
	double* 输出缓存;
};

/* ---------- 构造 ---------- */

// 矩阵算子：输出 = W·输入 + b；参数是否参与训练由 可训练 决定
向量算子_t* 向量算子_新建_矩阵(unsigned int 输入维数, unsigned int 输出维数, bool 可训练);

// 激励算子：同一个向量函数作用于整条向量；调节参数会被复制一份，可传 NULL
向量算子_t* 向量算子_新建_激励(向量函数_t 函数, unsigned int 维数, const double* 调节参数);
向量算子_t* 向量算子_新建_激励_按短名(const char* 短名, unsigned int 维数);

// softmax 的便捷构造：温度 T 放在调节参数里
向量算子_t* 向量算子_新建_softmax(unsigned int 维数, double 温度);

// 恒等算子：输出 = 输入，没有参数
向量算子_t* 向量算子_新建_恒等(unsigned int 维数);

// 组合算子。创建成功后接管所有子算子的所有权；失败时返回 NULL 且不接管
向量算子_t* 向量算子_新建_串联(向量算子_t** 子算子, unsigned int 个数);
向量算子_t* 向量算子_新建_拼接(向量算子_t** 子算子, unsigned int 个数);

// 线性组合：输出 = sum(系数[i] * 子算子[i](输入))
// 残差就是“系数 = {1, 1}”的特例，做差就是“{1, -1}”。系数本身也可以设为可训练。
向量算子_t* 向量算子_新建_线性组合(
	向量算子_t** 子算子,
	unsigned int 个数,
	const double* 系数,
	bool 系数可训练
);

// 同尺寸二维卷积（单通道，边界复制），参数为 核宽*核高 个权重 + 1 个偏置
向量算子_t* 向量算子_新建_卷积2d(
	unsigned int 宽,
	unsigned int 高,
	unsigned int 核宽,
	unsigned int 核高,
	const double* 核,
	bool 核可训练
);

/* ---------- 信息 ---------- */

const char*  向量算子_短名(向量算子_t* 算子);
const char*  向量算子_名称(向量算子_t* 算子);
unsigned int 向量算子_输入维数(向量算子_t* 算子);
unsigned int 向量算子_输出维数(向量算子_t* 算子);

// 可训练参数 / 冻结参数
unsigned int 向量算子_参数个数(向量算子_t* 算子);
unsigned int 向量算子_冻结参数个数(向量算子_t* 算子);

// 仅矩阵算子有效：返回可写的权重区（行主序，每行最后一个是偏置）
double* 向量算子_矩阵参数(向量算子_t* 算子);

/* ---------- 计算 ---------- */

// 输出与输入不允许重叠，除非二者是同一个算子自己的输出缓存
void 向量算子_推理(向量算子_t* 算子, double* 输出, const double* 输入);

/* ---------- 训练相关 ---------- */

// 只给“可训练的矩阵”赋 Xavier 随机权重；冻结参数和组合系数保持原样
void 向量算子_初始化参数(向量算子_t* 算子, unsigned int 种子, double 幅度);

// 把可训练参数块收拢到一块连续内存；冻结参数块原地不动。返回下一个可用偏移
unsigned int 向量算子_绑定参数(向量算子_t* 算子, double* 参数池, unsigned int 偏移);

/* ---------- 中间结果 ---------- */

unsigned int 向量算子_节点个数(向量算子_t* 算子);
unsigned int 向量算子_收集输出缓存(向量算子_t* 算子, double** 结果, unsigned int 容量);

/* ---------- 文本描述与序列化 ---------- */

void 向量算子_描述(向量算子_t* 算子, char* 缓冲, unsigned int 缓冲大小);
void 向量算子_写入文本(FILE* 文件, 向量算子_t* 算子, unsigned int 缩进);

bool        向量算子_写入文件(const char* 文件路径, 向量算子_t* 算子);
向量算子_t* 向量算子_读取文件(const char* 文件路径);

void 向量算子_销毁(向量算子_t* 算子);

#endif
