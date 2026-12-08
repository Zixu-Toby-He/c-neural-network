#include <stdarg.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "vector_op.h"

#define 文件魔数 "VOP1"
#define 文件版本 1u
#define 最大子算子个数 1024u
#define 最大短名长度 63u

// 简单的 xorshift 伪随机数，保证同一个种子得到同一份初始权重
static unsigned int 随机状态 = 0x9E3779B9u;

static void 报告错误(const char* 信息)
{
	fprintf(stderr, "向量算子：%s\n", 信息);
}

static 向量算子_t* 分配算子(算子种类_t 种类, unsigned int 输入维数, unsigned int 输出维数)
{
	向量算子_t* 算子 = (向量算子_t*)calloc(1, sizeof(向量算子_t));
	if (算子 == NULL)
	{
		报告错误("内存不足");
		return NULL;
	}

	(*算子).种类     = 种类;
	(*算子).输入维数 = 输入维数;
	(*算子).输出维数 = 输出维数;
	(*算子).输出缓存 = (double*)calloc(输出维数 > 0 ? 输出维数 : 1, sizeof(double));
	if ((*算子).输出缓存 == NULL)
	{
		报告错误("内存不足");
		free(算子);
		return NULL;
	}
	return 算子;
}

static bool 维度合法(unsigned int 维数)
{
	return 维数 > 0 && 维数 <= 0x7FFFFFFFu;
}

/* ---------------------------------------------------------------- 构造 */

向量算子_t* 向量算子_新建_矩阵(unsigned int 输入维数, unsigned int 输出维数)
{
	if (!维度合法(输入维数) || !维度合法(输出维数))
	{
		报告错误("矩阵算子的维度必须大于 0");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(算子种类_矩阵, 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	unsigned int 参数个数 = 输出维数 * (输入维数 + 1);
	(*算子).状态.矩阵.参数 = (double*)calloc(参数个数, sizeof(double));
	if ((*算子).状态.矩阵.参数 == NULL)
	{
		报告错误("内存不足");
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	(*算子).状态.矩阵.参数自持 = true;
	return 算子;
}

向量算子_t* 向量算子_新建_矩阵_借参数(unsigned int 输入维数, unsigned int 输出维数, double* 参数)
{
	if (!维度合法(输入维数) || !维度合法(输出维数) || 参数 == NULL)
	{
		报告错误("矩阵算子的维度或参数内存非法");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(算子种类_矩阵, 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}
	(*算子).状态.矩阵.参数   = 参数;
	(*算子).状态.矩阵.参数自持 = false;
	return 算子;
}

向量算子_t* 向量算子_新建_激励(激励函数_t 函数, unsigned int 维数, const double* 调节参数)
{
	if (函数 == NULL || !维度合法(维数))
	{
		报告错误("激励算子需要合法的函数与维数");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(算子种类_激励, 维数, 维数);
	if (算子 == NULL)
	{
		return NULL;
	}
	(*算子).状态.激励.函数 = 函数;

	if (调节参数 != NULL)
	{
		double* 副本 = (double*)malloc(sizeof(double));
		if (副本 == NULL)
		{
			报告错误("内存不足");
			free((*算子).输出缓存);
			free(算子);
			return NULL;
		}
		*副本 = *调节参数;
		(*算子).状态.激励.调节参数     = 副本;
		(*算子).状态.激励.调节参数自持 = true;
	}
	return 算子;
}

向量算子_t* 向量算子_新建_激励_按短名(const char* 短名, unsigned int 维数)
{
	激励函数_t 函数 = 激励函数_按短名(短名);
	if (函数 == NULL)
	{
		return NULL;
	}
	return 向量算子_新建_激励(函数, 维数, NULL);
}

static bool 校验子算子数组(向量算子_t** 子算子, unsigned int 个数)
{
	if (子算子 == NULL || 个数 == 0 || 个数 > 最大子算子个数)
	{
		报告错误("子算子数组非法");
		return false;
	}
	for (unsigned int i = 0; i < 个数; i++)
	{
		if (子算子[i] == NULL)
		{
			报告错误("子算子为空");
			return false;
		}
	}
	return true;
}

向量算子_t* 向量算子_新建_串联(向量算子_t** 子算子, unsigned int 个数)
{
	if (!校验子算子数组(子算子, 个数))
	{
		return NULL;
	}

	// 相邻子算子必须首尾相接：前一个的输出维数等于后一个的输入维数
	for (unsigned int i = 1; i < 个数; i++)
	{
		if ((*子算子[i - 1]).输出维数 != (*子算子[i]).输入维数)
		{
			报告错误("串联算子的子算子维度不衔接");
			return NULL;
		}
	}

	向量算子_t* 算子 = 分配算子(
		算子种类_串联,
		(*子算子[0]).输入维数,
		(*子算子[个数 - 1]).输出维数
	);
	if (算子 == NULL)
	{
		return NULL;
	}

	(*算子).状态.组合.子算子 = (向量算子_t**)malloc(个数 * sizeof(向量算子_t*));
	if ((*算子).状态.组合.子算子 == NULL)
	{
		报告错误("内存不足");
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	memcpy((*算子).状态.组合.子算子, 子算子, 个数 * sizeof(向量算子_t*));
	(*算子).状态.组合.子算子个数 = 个数;
	return 算子;
}

向量算子_t* 向量算子_新建_拼接(向量算子_t** 子算子, unsigned int 个数)
{
	if (!校验子算子数组(子算子, 个数))
	{
		return NULL;
	}

	unsigned int 输入维数 = (*子算子[0]).输入维数;
	unsigned int 输出维数 = 0;
	for (unsigned int i = 0; i < 个数; i++)
	{
		if ((*子算子[i]).输入维数 != 输入维数)
		{
			报告错误("拼接算子的子算子输入维数必须相同");
			return NULL;
		}
		输出维数 += (*子算子[i]).输出维数;
	}
	if (输出维数 == 0)
	{
		报告错误("拼接算子的输出维数为 0");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(算子种类_拼接, 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	(*算子).状态.组合.子算子 = (向量算子_t**)malloc(个数 * sizeof(向量算子_t*));
	if ((*算子).状态.组合.子算子 == NULL)
	{
		报告错误("内存不足");
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	memcpy((*算子).状态.组合.子算子, 子算子, 个数 * sizeof(向量算子_t*));
	(*算子).状态.组合.子算子个数 = 个数;
	return 算子;
}

向量算子_t* 向量算子_新建_残差(向量算子_t* 主路, 向量算子_t* 旁路)
{
	if (主路 == NULL || 旁路 == NULL)
	{
		报告错误("残差算子需要两条支路");
		return NULL;
	}
	if ((*主路).输入维数 != (*旁路).输入维数 || (*主路).输出维数 != (*旁路).输出维数)
	{
		报告错误("残差算子的两条支路维度必须一致");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(算子种类_残差, (*主路).输入维数, (*主路).输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	向量算子_t** 子算子 = (向量算子_t**)malloc(2 * sizeof(向量算子_t*));
	if (子算子 == NULL)
	{
		报告错误("内存不足");
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	子算子[0] = 主路;
	子算子[1] = 旁路;
	(*算子).状态.组合.子算子     = 子算子;
	(*算子).状态.组合.子算子个数 = 2;
	return 算子;
}

/* ---------------------------------------------------------------- 信息 */

算子种类_t 向量算子_种类(向量算子_t* 算子)
{
	return (*算子).种类;
}

const char* 向量算子_名称(向量算子_t* 算子)
{
	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
			return "矩阵算子";
		case 算子种类_激励:
			return "激励算子";
		case 算子种类_串联:
			return "串联算子";
		case 算子种类_拼接:
			return "拼接算子";
		case 算子种类_残差:
			return "残差算子";
		default:
			return "未知算子";
	}
}

const char* 向量算子_短名(向量算子_t* 算子)
{
	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
			return "mtx";
		case 算子种类_激励:
			return 获取激活函数短名((*算子).状态.激励.函数);
		case 算子种类_串联:
			return "seq";
		case 算子种类_拼接:
			return "cat";
		case 算子种类_残差:
			return "res";
		default:
			return "unknown";
	}
}

unsigned int 向量算子_输入维数(向量算子_t* 算子)
{
	return (*算子).输入维数;
}

unsigned int 向量算子_输出维数(向量算子_t* 算子)
{
	return (*算子).输出维数;
}

double* 向量算子_矩阵参数(向量算子_t* 算子)
{
	if (算子 == NULL || (*算子).种类 != 算子种类_矩阵)
	{
		return NULL;
	}
	return (*算子).状态.矩阵.参数;
}

/* ---------------------------------------------------------------- 计算 */

void 向量算子_推理(向量算子_t* 算子, double* 输出, const double* 输入)
{
	if (算子 == NULL || 输出 == NULL || 输入 == NULL)
	{
		return;
	}

	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
		{
			unsigned int 输入维数 = (*算子).输入维数;
			unsigned int 行宽     = 输入维数 + 1;
			double*      参数     = (*算子).状态.矩阵.参数;
			for (unsigned int i = 0; i < (*算子).输出维数; i++)
			{
				const double* 行   = 参数 + i * 行宽;
				double        累加 = 行[输入维数];
				for (unsigned int j = 0; j < 输入维数; j++)
				{
					累加 += 行[j] * 输入[j];
				}
				(*算子).输出缓存[i] = 累加;
			}
			break;
		}
		case 算子种类_激励:
		{
			(*算子).状态.激励.函数(
				(*算子).输出缓存,
				(double*)输入,
				(*算子).输出维数,
				(*算子).状态.激励.调节参数
			);
			break;
		}
		case 算子种类_串联:
		{
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				向量算子_t* 子算子 = (*算子).状态.组合.子算子[i];
				const double* 子输入 = (i == 0) ? 输入 : (*算子).状态.组合.子算子[i - 1]->输出缓存;
				向量算子_推理(子算子, (*子算子).输出缓存, 子输入);
			}
			// 最后一个子算子的结果就是整条串联的结果，写回自己的缓存
			{
				向量算子_t* 最后一个子算子 = (*算子).状态.组合.子算子[(*算子).状态.组合.子算子个数 - 1];
				memcpy(
					(*算子).输出缓存,
					(*最后一个子算子).输出缓存,
					(*算子).输出维数 * sizeof(double)
				);
			}
			break;
		}
		case 算子种类_拼接:
		{
			unsigned int 偏移 = 0;
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				向量算子_t* 子算子 = (*算子).状态.组合.子算子[i];
				向量算子_推理(子算子, (*子算子).输出缓存, 输入);
				memcpy(
					(*算子).输出缓存 + 偏移,
					(*子算子).输出缓存,
					(*子算子).输出维数 * sizeof(double)
				);
				偏移 += (*子算子).输出维数;
			}
			break;
		}
		case 算子种类_残差:
		{
			向量算子_t* 主路 = (*算子).状态.组合.子算子[0];
			向量算子_t* 旁路 = (*算子).状态.组合.子算子[1];
			向量算子_推理(主路, (*主路).输出缓存, 输入);
			向量算子_推理(旁路, (*旁路).输出缓存, 输入);
			for (unsigned int i = 0; i < (*算子).输出维数; i++)
			{
				(*算子).输出缓存[i] = (*主路).输出缓存[i] + (*旁路).输出缓存[i];
			}
			break;
		}
		default:
			break;
	}

	// 每个节点都先把结果算进自己的缓存，最后再交给调用方，这样中间结果自然可以被检查
	if (输出 != (*算子).输出缓存)
	{
		memcpy(输出, (*算子).输出缓存, (*算子).输出维数 * sizeof(double));
	}
}

/* ---------------------------------------------------------------- 参数 */

unsigned int 向量算子_参数个数(向量算子_t* 算子)
{
	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
			return (*算子).输出维数 * ((*算子).输入维数 + 1);
		case 算子种类_激励:
			return 0;
		default:
		{
			unsigned int 总数 = 0;
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				总数 += 向量算子_参数个数((*算子).状态.组合.子算子[i]);
			}
			return 总数;
		}
	}
}

static double 随机浮点(void)
{
	随机状态 ^= 随机状态 << 13;
	随机状态 ^= 随机状态 >> 17;
	随机状态 ^= 随机状态 << 5;
	return (double)(随机状态 & 0xFFFFFFu) / (double)0x1000000u;
}

static void 初始化参数_递归(向量算子_t* 算子, double 幅度)
{
	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
		{
			unsigned int 输入维数 = (*算子).输入维数;
			unsigned int 行宽     = 输入维数 + 1;
			double*      参数     = (*算子).状态.矩阵.参数;
			// 按扇入缩放，避免第一层之后就进入 tanh/sigmoid 的饱和区
			double 缩放 = 幅度 / sqrt((double)输入维数);
			for (unsigned int i = 0; i < (*算子).输出维数; i++)
			{
				for (unsigned int j = 0; j < 输入维数; j++)
				{
					参数[i * 行宽 + j] = (随机浮点() * 2.0 - 1.0) * 缩放;
				}
				参数[i * 行宽 + 输入维数] = 0;
			}
			break;
		}
		case 算子种类_激励:
			break;
		default:
		{
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				初始化参数_递归((*算子).状态.组合.子算子[i], 幅度);
			}
			break;
		}
	}
}

void 向量算子_初始化参数(向量算子_t* 算子, unsigned int 种子, double 幅度)
{
	if (算子 == NULL)
	{
		return;
	}
	随机状态 = (种子 == 0) ? 0x9E3779B9u : 种子;
	初始化参数_递归(算子, 幅度);
}

unsigned int 向量算子_绑定参数(向量算子_t* 算子, double* 参数池, unsigned int 偏移)
{
	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
		{
			unsigned int 参数个数 = 向量算子_参数个数(算子);
			if (参数池 != NULL)
			{
				if ((*算子).状态.矩阵.参数自持 && (*算子).状态.矩阵.参数 != NULL)
				{
					memcpy(参数池 + 偏移, (*算子).状态.矩阵.参数, 参数个数 * sizeof(double));
					free((*算子).状态.矩阵.参数);
				}
				(*算子).状态.矩阵.参数     = 参数池 + 偏移;
				(*算子).状态.矩阵.参数自持 = false;
			}
			return 偏移 + 参数个数;
		}
		case 算子种类_激励:
			return 偏移;
		default:
		{
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				偏移 = 向量算子_绑定参数((*算子).状态.组合.子算子[i], 参数池, 偏移);
			}
			return 偏移;
		}
	}
}

/* ---------------------------------------------------------------- 中间结果 */

unsigned int 向量算子_节点个数(向量算子_t* 算子)
{
	if (算子 == NULL)
	{
		return 0;
	}
	unsigned int 个数 = 1;
	if ((*算子).种类 == 算子种类_串联 || (*算子).种类 == 算子种类_拼接 || (*算子).种类 == 算子种类_残差)
	{
		for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
		{
			个数 += 向量算子_节点个数((*算子).状态.组合.子算子[i]);
		}
	}
	return 个数;
}

static unsigned int 收集输出缓存_递归(向量算子_t* 算子, double** 结果, unsigned int 容量, unsigned int 偏移)
{
	if (偏移 < 容量)
	{
		结果[偏移] = (*算子).输出缓存;
	}
	偏移++;
	if ((*算子).种类 == 算子种类_串联 || (*算子).种类 == 算子种类_拼接 || (*算子).种类 == 算子种类_残差)
	{
		for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
		{
			偏移 = 收集输出缓存_递归((*算子).状态.组合.子算子[i], 结果, 容量, 偏移);
		}
	}
	return 偏移;
}

unsigned int 向量算子_收集输出缓存(向量算子_t* 算子, double** 结果, unsigned int 容量)
{
	if (算子 == NULL || 结果 == NULL)
	{
		return 0;
	}
	return 收集输出缓存_递归(算子, 结果, 容量, 0);
}

/* ---------------------------------------------------------------- 文本描述 */

static void 追加文本(char* 缓冲, size_t 容量, size_t* 偏移, const char* 格式, ...)
{
	if (*偏移 + 1 >= 容量)
	{
		return;
	}
	va_list 参数;
	va_start(参数, 格式);
	int 写入 = vsnprintf(缓冲 + *偏移, 容量 - *偏移, 格式, 参数);
	va_end(参数);
	if (写入 < 0)
	{
		return;
	}
	if ((size_t)写入 >= 容量 - *偏移)
	{
		*偏移 = 容量 - 1;
	}
	else
	{
		*偏移 += (size_t)写入;
	}
}

static void 追加缩进(char* 缓冲, size_t 容量, size_t* 偏移, unsigned int 缩进)
{
	for (unsigned int i = 0; i < 缩进 && *偏移 + 1 < 容量; i++)
	{
		缓冲[*偏移] = ' ';
		(*偏移)++;
	}
}

static const char* 激励显示名称(向量算子_t* 算子)
{
	const char* 名称 = 获取激活函数名称((*算子).状态.激励.函数);
	if (strcmp(名称, "unknown") == 0)
	{
		// 自定义激励函数没有注册全名时退回短名
		名称 = 获取激活函数短名((*算子).状态.激励.函数);
	}
	return 名称;
}

static void 描述节点(向量算子_t* 算子, char* 缓冲, size_t 容量, size_t* 偏移, unsigned int 缩进)
{
	追加缩进(缓冲, 容量, 偏移, 缩进);
	追加文本(
		缓冲, 容量, 偏移,
		"%s %u -> %u",
		向量算子_名称(算子),
		向量算子_输入维数(算子),
		向量算子_输出维数(算子)
	);
	if ((*算子).种类 == 算子种类_矩阵)
	{
		追加文本(缓冲, 容量, 偏移, "，参数 %u", 向量算子_参数个数(算子));
	}
	else if ((*算子).种类 == 算子种类_激励)
	{
		追加文本(缓冲, 容量, 偏移, "，%s", 激励显示名称(算子));
	}
	追加文本(缓冲, 容量, 偏移, "\n");

	if ((*算子).种类 == 算子种类_串联 || (*算子).种类 == 算子种类_拼接 || (*算子).种类 == 算子种类_残差)
	{
		for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
		{
			描述节点((*算子).状态.组合.子算子[i], 缓冲, 容量, 偏移, 缩进 + 2);
		}
	}
}

void 向量算子_描述(向量算子_t* 算子, char* 缓冲, unsigned int 缓冲大小)
{
	if (缓冲 == NULL || 缓冲大小 == 0)
	{
		return;
	}
	缓冲[0] = '\0';
	if (算子 == NULL)
	{
		return;
	}
	size_t 偏移 = 0;
	描述节点(算子, 缓冲, 缓冲大小, &偏移, 0);
}

void 向量算子_写入文本(FILE* 文件, 向量算子_t* 算子, unsigned int 缩进)
{
	if (文件 == NULL || 算子 == NULL)
	{
		return;
	}
	for (unsigned int i = 0; i < 缩进; i++)
	{
		fputs("  ", 文件);
	}
	fprintf(
		文件,
		"%s %u -> %u",
		向量算子_名称(算子),
		向量算子_输入维数(算子),
		向量算子_输出维数(算子)
	);

	if ((*算子).种类 == 算子种类_矩阵)
	{
		unsigned int 输入维数 = (*算子).输入维数;
		unsigned int 行宽     = 输入维数 + 1;
		fprintf(文件, "，参数 %u\n", 向量算子_参数个数(算子));
		for (unsigned int i = 0; i < (*算子).输出维数; i++)
		{
			for (unsigned int j = 0; j < 缩进 + 2; j++)
			{
				fputs("  ", 文件);
			}
			const double* 行 = (*算子).状态.矩阵.参数 + i * 行宽;
			for (unsigned int j = 0; j < 行宽; j++)
			{
				fprintf(文件, "%10.4e", 行[j]);
				if (j + 1 < 行宽)
				{
					fputc(' ', 文件);
				}
			}
			fputc('\n', 文件);
		}
	}
	else
	{
		if ((*算子).种类 == 算子种类_激励)
		{
			fprintf(文件, "，%s", 激励显示名称(算子));
		}
		fputc('\n', 文件);
	}

	if ((*算子).种类 == 算子种类_串联 || (*算子).种类 == 算子种类_拼接 || (*算子).种类 == 算子种类_残差)
	{
		for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
		{
			向量算子_写入文本(文件, (*算子).状态.组合.子算子[i], 缩进 + 2);
		}
	}
}

/* ---------------------------------------------------------------- 序列化 */

static bool 写入无符号(FILE* 文件, uint32_t 值)
{
	return fwrite(&值, sizeof(uint32_t), 1, 文件) == 1;
}

static bool 读取无符号(FILE* 文件, uint32_t* 值)
{
	return fread(值, sizeof(uint32_t), 1, 文件) == 1;
}

static bool 写入节点(FILE* 文件, 向量算子_t* 算子)
{
	const char* 短名 = 向量算子_短名(算子);
	if (strcmp(短名, "unknown") == 0)
	{
		报告错误("存在未注册的激励函数，无法保存为二进制模型");
		return false;
	}

	uint8_t  种类     = (uint8_t)(*算子).种类;
	uint8_t  保留[3]  = { 0, 0, 0 };
	uint32_t 输入维数 = (uint32_t)(*算子).输入维数;
	uint32_t 输出维数 = (uint32_t)(*算子).输出维数;
	uint32_t 短名长度 = (uint32_t)strlen(短名);

	if (fwrite(&种类, 1, 1, 文件) != 1
		|| fwrite(保留, 1, 3, 文件) != 3
		|| !写入无符号(文件, 输入维数)
		|| !写入无符号(文件, 输出维数)
		|| !写入无符号(文件, 短名长度)
		|| fwrite(短名, 1, 短名长度, 文件) != 短名长度)
	{
		return false;
	}

	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
		{
			uint32_t 参数个数 = (uint32_t)向量算子_参数个数(算子);
			return 写入无符号(文件, 参数个数)
				&& fwrite((*算子).状态.矩阵.参数, sizeof(double), 参数个数, 文件) == 参数个数;
		}
		case 算子种类_激励:
		{
			uint8_t 有调节参数 = ((*算子).状态.激励.调节参数 != NULL) ? 1 : 0;
			if (fwrite(&有调节参数, 1, 1, 文件) != 1)
			{
				return false;
			}
			if (有调节参数)
			{
				return fwrite((*算子).状态.激励.调节参数, sizeof(double), 1, 文件) == 1;
			}
			return true;
		}
		case 算子种类_串联:
		case 算子种类_拼接:
		{
			if (!写入无符号(文件, (uint32_t)(*算子).状态.组合.子算子个数))
			{
				return false;
			}
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				if (!写入节点(文件, (*算子).状态.组合.子算子[i]))
				{
					return false;
				}
			}
			return true;
		}
		case 算子种类_残差:
		{
			return 写入节点(文件, (*算子).状态.组合.子算子[0])
				&& 写入节点(文件, (*算子).状态.组合.子算子[1]);
		}
		default:
			return false;
	}
}

static 向量算子_t* 读取节点(FILE* 文件)
{
	uint8_t  种类     = 0;
	uint8_t  保留[3]  = { 0, 0, 0 };
	uint32_t 输入维数 = 0;
	uint32_t 输出维数 = 0;
	uint32_t 短名长度 = 0;
	char     短名[最大短名长度 + 1];

	if (fread(&种类, 1, 1, 文件) != 1
		|| fread(保留, 1, 3, 文件) != 3
		|| !读取无符号(文件, &输入维数)
		|| !读取无符号(文件, &输出维数)
		|| !读取无符号(文件, &短名长度))
	{
		报告错误("模型文件被截断");
		return NULL;
	}
	if (短名长度 > 最大短名长度)
	{
		报告错误("模型文件中的短名过长");
		return NULL;
	}
	if (短名长度 > 0 && fread(短名, 1, 短名长度, 文件) != 短名长度)
	{
		报告错误("模型文件被截断");
		return NULL;
	}
	短名[短名长度] = '\0';

	if (!维度合法(输入维数) || !维度合法(输出维数))
	{
		报告错误("模型文件中的维度非法");
		return NULL;
	}

	switch (种类)
	{
		case 算子种类_矩阵:
		{
			if (strcmp(短名, "mtx") != 0)
			{
				报告错误("矩阵算子的短名不匹配");
				return NULL;
			}
			uint32_t 参数个数 = 0;
			if (!读取无符号(文件, &参数个数))
			{
				报告错误("模型文件被截断");
				return NULL;
			}
			if (参数个数 != 输出维数 * (输入维数 + 1))
			{
				报告错误("矩阵算子的参数个数与维度不符");
				return NULL;
			}
			向量算子_t* 算子 = 向量算子_新建_矩阵(输入维数, 输出维数);
			if (算子 == NULL)
			{
				return NULL;
			}
			if (fread((*算子).状态.矩阵.参数, sizeof(double), 参数个数, 文件) != 参数个数)
			{
				报告错误("模型文件被截断");
				向量算子_销毁(算子);
				return NULL;
			}
			return 算子;
		}
		case 算子种类_激励:
		{
			激励函数_t 函数 = 激励函数_按短名(短名);
			if (函数 == NULL)
			{
				报告错误("模型文件引用了未注册的激励函数");
				return NULL;
			}
			if (输入维数 != 输出维数)
			{
				报告错误("激励算子的输入输出维数必须相同");
				return NULL;
			}
			uint8_t 有调节参数 = 0;
			if (fread(&有调节参数, 1, 1, 文件) != 1)
			{
				报告错误("模型文件被截断");
				return NULL;
			}
			double 调节参数 = 0;
			if (有调节参数)
			{
				if (fread(&调节参数, sizeof(double), 1, 文件) != 1)
				{
					报告错误("模型文件被截断");
					return NULL;
				}
				return 向量算子_新建_激励(函数, 输入维数, &调节参数);
			}
			return 向量算子_新建_激励(函数, 输入维数, NULL);
		}
		case 算子种类_串联:
		case 算子种类_拼接:
		{
			uint32_t 个数 = 0;
			if (!读取无符号(文件, &个数) || 个数 == 0 || 个数 > 最大子算子个数)
			{
				报告错误("模型文件中的子算子个数非法");
				return NULL;
			}
			向量算子_t** 子算子 = (向量算子_t**)calloc(个数, sizeof(向量算子_t*));
			if (子算子 == NULL)
			{
				报告错误("内存不足");
				return NULL;
			}
			for (uint32_t i = 0; i < 个数; i++)
			{
				子算子[i] = 读取节点(文件);
				if (子算子[i] == NULL)
				{
					for (uint32_t j = 0; j < i; j++)
					{
						向量算子_销毁(子算子[j]);
					}
					free(子算子);
					return NULL;
				}
			}
			向量算子_t* 算子 = (种类 == 算子种类_串联)
				? 向量算子_新建_串联(子算子, 个数)
				: 向量算子_新建_拼接(子算子, 个数);
			if (算子 == NULL)
			{
				for (uint32_t i = 0; i < 个数; i++)
				{
					向量算子_销毁(子算子[i]);
				}
			}
			free(子算子);
			return 算子;
		}
		case 算子种类_残差:
		{
			向量算子_t* 主路 = 读取节点(文件);
			if (主路 == NULL)
			{
				return NULL;
			}
			向量算子_t* 旁路 = 读取节点(文件);
			if (旁路 == NULL)
			{
				向量算子_销毁(主路);
				return NULL;
			}
			向量算子_t* 算子 = 向量算子_新建_残差(主路, 旁路);
			if (算子 == NULL)
			{
				向量算子_销毁(主路);
				向量算子_销毁(旁路);
			}
			return 算子;
		}
		default:
			报告错误("模型文件中的算子种类未知");
			return NULL;
	}
}

bool 向量算子_写入文件(const char* 文件路径, 向量算子_t* 算子)
{
	if (文件路径 == NULL || 算子 == NULL)
	{
		return false;
	}

	FILE* 文件 = fopen(文件路径, "wb");
	if (文件 == NULL)
	{
		报告错误("无法打开模型文件用于写入");
		return false;
	}

	bool 成功 = fwrite(文件魔数, 1, 4, 文件) == 4
		&& 写入无符号(文件, 文件版本)
		&& 写入节点(文件, 算子);

	if (fclose(文件) != 0)
	{
		成功 = false;
	}
	return 成功;
}

向量算子_t* 向量算子_读取文件(const char* 文件路径)
{
	if (文件路径 == NULL)
	{
		return NULL;
	}

	FILE* 文件 = fopen(文件路径, "rb");
	if (文件 == NULL)
	{
		报告错误("无法打开模型文件用于读取");
		return NULL;
	}

	char     魔数[4];
	uint32_t 版本 = 0;
	向量算子_t* 算子 = NULL;

	if (fread(魔数, 1, 4, 文件) == 4
		&& memcmp(魔数, 文件魔数, 4) == 0
		&& 读取无符号(文件, &版本)
		&& 版本 == 文件版本)
	{
		算子 = 读取节点(文件);
	}
	else
	{
		报告错误("模型文件格式或版本不受支持");
	}

	fclose(文件);
	return 算子;
}

/* ---------------------------------------------------------------- 销毁 */

void 向量算子_销毁(向量算子_t* 算子)
{
	if (算子 == NULL)
	{
		return;
	}

	switch ((*算子).种类)
	{
		case 算子种类_矩阵:
			if ((*算子).状态.矩阵.参数自持)
			{
				free((*算子).状态.矩阵.参数);
			}
			break;
		case 算子种类_激励:
			if ((*算子).状态.激励.调节参数自持)
			{
				free((*算子).状态.激励.调节参数);
			}
			break;
		default:
			for (unsigned int i = 0; i < (*算子).状态.组合.子算子个数; i++)
			{
				向量算子_销毁((*算子).状态.组合.子算子[i]);
			}
			free((*算子).状态.组合.子算子);
			break;
	}

	free((*算子).输出缓存);
	free(算子);
}
