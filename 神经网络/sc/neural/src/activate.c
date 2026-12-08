#include <stdlib.h>
#include <stdint.h>
#include <stdbool.h>
#include <math.h>
#include <string.h>

#include "activate.h"

#define max2(x,y) (((x)>(y))?(x):(y))

void 线性激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = 输入[i];
	}
}

void 绝对值激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = (输入[i] >= 0) ? 输入[i] : -输入[i];
	}
}

void 平方激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = 输入[i] * 输入[i];
	}
}

void 三次方激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = 输入[i] * 输入[i] * 输入[i];
	}
}

void 指数激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = exp(输入[i]);
	}
}

void 指数减一激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = exp(输入[i]) - 1;
	}
}

// sigmoid(x) = 1/(1+exp(-x))
void sigmoid激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = 1.0 / (1 + exp(-输入[i]));
	}
}

// tanh(x) = (exp(x)-exp(-x))/(exp(x)+exp(-x))
void tanh激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = tanh(输入[i]);
	}
}

// ReLU(x) = max(x,0)
void relu激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = max2(输入[i], 0);
	}
}

// LeakyReLU(x) = max(x, x * 系数)
void leakyrelu激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	// 没有外部指定系数时使用常见的 0.01，避免空指针
	double 系数 = (调节参数 != NULL) ? *((double*)调节参数) : 0.01;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = max2(输入[i], 系数 * 输入[i]);
	}
}

// CELU(x) = (x>0)?x:(e^x-1)
void celu激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	(void)调节参数;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = (输入[i] > 0) ? (输入[i]) : (exp(输入[i]) - 1);
	}
}

// ELU(x) = (x>0)?x:系数*(e^x-1)
void elu激励函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	// 没有外部指定系数时使用 1.0，避免空指针
	double 系数 = (调节参数 != NULL) ? *((double*)调节参数) : 1.0;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] = (输入[i] > 0) ? (输入[i]) : (系数 * (exp(输入[i]) - 1));
	}
}

// Softmax归一化函数：{a_n} -> { exp(a_n/T) / sum(exp(a_n/T)) }
void softmax归一化函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输出维数;
	if (输入维数 == 0)
	{
		return;
	}

	// 温度越高分布越平缓，温度趋近 0 时接近 argmax
	double 温度 = (调节参数 != NULL) ? *((double*)调节参数) : 1.0;
	if (温度 < 1e-6)
	{
		温度 = 1e-6;
	}

	// 先减去最大值：softmax 对整体平移不变，减完可以避免 exp 上溢
	double 最大值 = 输入[0];
	for (unsigned int i = 1; i < 输入维数; i++)
	{
		最大值 = max2(最大值, 输入[i]);
	}

	double exp和 = 0;
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		double e = exp((输入[i] - 最大值) / 温度);
		结果[i] = e;
		exp和 += e;
	}
	if (exp和 == 0)
	{
		return;
	}
	for (unsigned int i = 0; i < 输入维数; i++)
	{
		结果[i] /= exp和;
	}
}

#define 最大个数 32

static struct
{
	向量函数_t 函数指针;
	char*      函数名称;
	char*      短名;
}
激励函数集合[最大个数] = {
	{ 线性激励函数,      "线性激励函数",      "l"    },
	{ 平方激励函数,      "平方激励函数",      "s"    },
	{ 三次方激励函数,    "三次方激励函数",    "t"    },
	{ 绝对值激励函数,    "绝对值激励函数",    "a"    },
	{ relu激励函数,      "relu激励函数",      "relu" },
	{ leakyrelu激励函数, "leakyrelu激励函数", "lkrl" },
	{ celu激励函数,      "celu激励函数",      "celu" },
	{ elu激励函数,       "elu激励函数",       "elu"  },
	{ sigmoid激励函数,   "sigmoid激励函数",   "sgmd" },
	{ tanh激励函数,      "tanh激励函数",      "tanh" },
	{ 指数激励函数,      "指数激励函数",      "exp0" },
	{ 指数减一激励函数,  "指数减一激励函数",  "exp1" },
	{ softmax归一化函数, "softmax归一化函数", "sfmx" },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
	{ NULL,              NULL,                NULL   },
};
static bool 标准激励函数库 = true;

void 新引入激励函数(向量函数_t 函数, char* 函数名称, char* 短名)
{
	uint8_t 序号 = 0;
	for (uint8_t 当前序号 = 0; 当前序号 < 最大个数; 当前序号++)
	{
		if (激励函数集合[当前序号].函数名称 == NULL)
		{
			序号 = 当前序号;
			break;
		}
	}
	标准激励函数库 = false;
	激励函数集合[序号].函数指针 = 函数;
	激励函数集合[序号].函数名称 = 函数名称;
	激励函数集合[序号].短名     = 短名;
}

bool 判断是否有非标激励函数(void)
{
	return !标准激励函数库;
}

// 跨动态库传入时，函数地址可能是跳转到实际函数的导入桩
static uintptr_t 规范化激励函数地址(向量函数_t 函数)
{
	uintptr_t 地址 = (uintptr_t)函数;
#if defined(__x86_64__) || defined(_M_X64)
	const unsigned char* 指令 = (const unsigned char*)地址;

	if (指令 != NULL && 指令[0] == 0xFF && 指令[1] == 0x25)
	{
		int32_t 偏移;
		memcpy(&偏移, 指令 + 2, sizeof(偏移));
		uintptr_t 跳转表项地址 = 地址 + 6 + (intptr_t)偏移;
		uintptr_t 实际地址;
		memcpy(&实际地址, (const void*)跳转表项地址, sizeof(实际地址));
		if (实际地址 != 0)
		{
			return 实际地址;
		}
	}
#endif
	return 地址;
}

static bool 是同一个激励函数(向量函数_t 左, 向量函数_t 右)
{
	return 左 == 右 || 规范化激励函数地址(左) == 规范化激励函数地址(右);
}

const char* 获取激活函数短名(向量函数_t 函数)
{
	for (uint8_t 序号 = 0; 序号 < 最大个数; 序号++)
	{
		if (激励函数集合[序号].函数指针 == NULL)
		{
			break;
		}
		if (是同一个激励函数(激励函数集合[序号].函数指针, 函数))
		{
			return 激励函数集合[序号].短名;
		}
	}
	return "unknown";
}

const char* 获取激活函数名称(向量函数_t 函数)
{
	for (uint8_t 序号 = 0; 序号 < 最大个数; 序号++)
	{
		if (激励函数集合[序号].函数指针 == NULL)
		{
			break;
		}
		if (是同一个激励函数(激励函数集合[序号].函数指针, 函数))
		{
			return 激励函数集合[序号].函数名称;
		}
	}
	return "unknown";
}

// 按短名反查激励函数，用于从二进制模型里还原激励算子
向量函数_t 激励函数_按短名(const char* 短名)
{
	if (短名 == NULL)
	{
		return NULL;
	}
	for (uint8_t 序号 = 0; 序号 < 最大个数; 序号++)
	{
		if (激励函数集合[序号].函数指针 == NULL)
		{
			break;
		}
		if (激励函数集合[序号].短名 != NULL && strcmp(激励函数集合[序号].短名, 短名) == 0)
		{
			return 激励函数集合[序号].函数指针;
		}
	}
	return NULL;
}

// 按全名反查激励函数
向量函数_t 激励函数_按名称(const char* 函数名称)
{
	if (函数名称 == NULL)
	{
		return NULL;
	}
	for (uint8_t 序号 = 0; 序号 < 最大个数; 序号++)
	{
		if (激励函数集合[序号].函数指针 == NULL)
		{
			break;
		}
		if (激励函数集合[序号].函数名称 != NULL && strcmp(激励函数集合[序号].函数名称, 函数名称) == 0)
		{
			return 激励函数集合[序号].函数指针;
		}
	}
	return NULL;
}
