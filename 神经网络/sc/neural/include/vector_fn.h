#ifndef __VECTOR_FN_H__
#define __VECTOR_FN_H__

/*
 * 向量函数：用输入向量计算输出向量。
 *
 * 这是整个项目里唯一的一种“计算函数”类型：
 *     矩阵乘法、激励函数、恒等、卷积、以及各种组合算子，
 *     全都是同一个函数签名，区别只在“调节参数”里放了什么。
 *
 * 例如矩阵乘法的权重就放在调节参数里，函数体按行做累加；
 * sigmoid 的调节参数为空（或放温度），函数体逐元素计算。
 */
typedef void (*向量函数_t)(
	double* 结果,
	const double* 输入,
	unsigned int 输入维数,
	unsigned int 输出维数,
	void* 调节参数
);

#endif
