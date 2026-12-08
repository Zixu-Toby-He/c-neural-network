#ifndef __ACTIVATE_H__
#define __ACTIVATE_H__

#include <stdbool.h>

#include "vector_fn.h"

/*
 * 内置激励函数。
 *
 * 注意签名已经统一成 向量函数_t：它们只使用 输入维数（逐元素计算，输出维数等于输入维数），
 * 调节参数按各自需要解释：
 *     leakyrelu：指向 double 的负半轴斜率（默认 0.01）
 *     elu      ：指向 double 的负半轴系数（默认 1.0）
 *     softmax  ：指向 double 的温度 T（默认 1.0，内部按 exp((x-max)/T) 归一化）
 */

// x
void 线性激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// abs(x)
void 绝对值激励函数   (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// x*x
void 平方激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// x*x*x
void 三次方激励函数   (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// exp(x)
void 指数激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// exp(x)-1
void 指数减一激励函数 (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// sigmoid(x) = 1/(1+exp(-x))
void sigmoid激励函数  (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// tanh(x) = (exp(x)-exp(-x))/(exp(x)+exp(-x))
void tanh激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// ReLU(x) = max(x,0)
void relu激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// LeakyReLU(x) = (x>0)? x : x*系数
void leakyrelu激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// CELU(x) = (x>0)?x:(exp(x)-1)
void celu激励函数     (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);
// ELU(x) = (x>0)?x:系数*(exp(x)-1)
void elu激励函数      (double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);

// Softmax归一化函数：{a_n} -> { exp(a_n/T) / sum(exp(a_n/T)) }
// 温度 T 由调节参数给出（NULL 表示 1.0），内部先减去最大值避免 exp 溢出
void softmax归一化函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数);

// 激励函数的注册与查询：用于二进制模型按短名还原
bool        判断是否有非标激励函数(void);
void        新引入激励函数(向量函数_t 函数, char* 函数名称, char* 短名);
const char* 获取激活函数名称(向量函数_t 函数);
const char* 获取激活函数短名(向量函数_t 函数);
向量函数_t  激励函数_按短名(const char* 短名);
向量函数_t  激励函数_按名称(const char* 函数名称);

#endif
