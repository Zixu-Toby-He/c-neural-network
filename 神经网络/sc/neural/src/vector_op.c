#include <stdarg.h>
#include <stdint.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#include "vector_op.h"

#define 文件魔数 "VOP2"
#define 文件版本 2u
#define 最大子算子个数 1024u
#define 最大短名长度 63u
#define 最大参数块个数 16u

// 简单的 xorshift 伪随机数，保证同一个种子得到同一份初始权重
static unsigned int 随机状态 = 0x9E3779B9u;

static void 报告错误(const char* 信息)
{
	fprintf(stderr, "向量算子：%s\n", 信息);
}

static bool 维度合法(unsigned int 维数)
{
	return 维数 > 0 && 维数 <= 0x7FFFFFFFu;
}

static 向量算子_t* 分配算子(const char* 短名, const char* 名称, unsigned int 输入维数, unsigned int 输出维数)
{
	向量算子_t* 算子 = (向量算子_t*)calloc(1, sizeof(向量算子_t));
	if (算子 == NULL)
	{
		报告错误("内存不足");
		return NULL;
	}

	(*算子).短名     = 短名;
	(*算子).名称     = 名称;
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

/* ---------------------------------------------------------------- 矩阵算子 */

typedef struct 矩阵状态_t
{
	double* 参数;   // 输出维数 * (输入维数 + 1)，行主序，每行最后一个是偏置
}
矩阵状态_t;

static void 矩阵函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	矩阵状态_t* 状态 = (矩阵状态_t*)调节参数;
	if (状态 == NULL || 状态->参数 == NULL)
	{
		return;
	}
	unsigned int 行宽 = 输入维数 + 1;
	for (unsigned int i = 0; i < 输出维数; i++)
	{
		const double* 行 = 状态->参数 + i * 行宽;
		double 累加 = 行[输入维数];
		for (unsigned int j = 0; j < 输入维数; j++)
		{
			累加 += 行[j] * 输入[j];
		}
		结果[i] = 累加;
	}
}

static void 销毁矩阵状态(void* 状态)
{
	free(状态);
}

向量算子_t* 向量算子_新建_矩阵(unsigned int 输入维数, unsigned int 输出维数, bool 可训练)
{
	if (!维度合法(输入维数) || !维度合法(输出维数))
	{
		报告错误("矩阵算子的维度必须大于 0");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子("mtx", "矩阵算子", 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	矩阵状态_t* 状态 = (矩阵状态_t*)calloc(1, sizeof(矩阵状态_t));
	unsigned int 参数个数 = 输出维数 * (输入维数 + 1);
	参数块_t* 块 = (参数块_t*)calloc(1, sizeof(参数块_t));
	if (状态 == NULL || 块 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}

	状态->参数 = (double*)calloc(参数个数, sizeof(double));
	if (状态->参数 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}

	(*算子).计算     = 矩阵函数;
	(*算子).状态     = 状态;
	(*算子).销毁状态 = 销毁矩阵状态;
	(*算子).参数块   = 块;
	(*算子).参数块个数 = 1;
	块->数据     = 状态->参数;
	块->个数     = 参数个数;
	块->可训练   = 可训练;
	块->自持     = true;
	块->回填指针 = &状态->参数;
	块->名称     = "权重";
	return 算子;
}

double* 向量算子_矩阵参数(向量算子_t* 算子)
{
	if (算子 == NULL || strcmp((*算子).短名, "mtx") != 0 || (*算子).参数块 == NULL)
	{
		return NULL;
	}
	return (*算子).参数块[0].数据;
}

/* ---------------------------------------------------------------- 恒等算子 */

static void 恒等函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)调节参数;
	unsigned int 个数 = (输入维数 < 输出维数) ? 输入维数 : 输出维数;
	memcpy(结果, 输入, 个数 * sizeof(double));
}

向量算子_t* 向量算子_新建_恒等(unsigned int 维数)
{
	if (!维度合法(维数))
	{
		报告错误("恒等算子的维度必须大于 0");
		return NULL;
	}
	向量算子_t* 算子 = 分配算子("id", "恒等算子", 维数, 维数);
	if (算子 == NULL)
	{
		return NULL;
	}
	(*算子).计算 = 恒等函数;
	return 算子;
}

/* ---------------------------------------------------------------- 卷积算子 */

typedef struct 卷积状态_t
{
	unsigned int 宽;
	unsigned int 高;
	unsigned int 核宽;
	unsigned int 核高;
	double*      核;   // 核宽*核高 个权重，最后一个是偏置
}
卷积状态_t;

static void 卷积函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输入维数;
	(void)输出维数;
	卷积状态_t* 状态 = (卷积状态_t*)调节参数;
	if (状态 == NULL || 状态->核 == NULL)
	{
		return;
	}

	unsigned int 半核宽 = 状态->核宽 / 2;
	unsigned int 半核高 = 状态->核高 / 2;
	unsigned int 核元素个数 = 状态->核宽 * 状态->核高;
	double 偏置 = 状态->核[核元素个数];

	for (unsigned int y = 0; y < 状态->高; y++)
	{
		for (unsigned int x = 0; x < 状态->宽; x++)
		{
			double 累加 = 偏置;
			for (unsigned int ky = 0; ky < 状态->核高; ky++)
			{
				for (unsigned int kx = 0; kx < 状态->核宽; kx++)
				{
					// 边界复制：超出范围的坐标夹到边缘
					int 来源行 = (int)y + (int)ky - (int)半核高;
					int 来源列 = (int)x + (int)kx - (int)半核宽;
					if (来源行 < 0)
					{
						来源行 = 0;
					}
					else if (来源行 >= (int)状态->高)
					{
						来源行 = (int)状态->高 - 1;
					}
					if (来源列 < 0)
					{
						来源列 = 0;
					}
					else if (来源列 >= (int)状态->宽)
					{
						来源列 = (int)状态->宽 - 1;
					}
					累加 += 状态->核[ky * 状态->核宽 + kx]
						* 输入[(unsigned int)来源行 * 状态->宽 + (unsigned int)来源列];
				}
			}
			结果[y * 状态->宽 + x] = 累加;
		}
	}
}

static void 销毁卷积状态(void* 状态)
{
	free(状态);
}

向量算子_t* 向量算子_新建_卷积2d(
	unsigned int 宽,
	unsigned int 高,
	unsigned int 核宽,
	unsigned int 核高,
	const double* 核,
	bool 核可训练
)
{
	if (!维度合法(宽) || !维度合法(高) || !维度合法(核宽) || !维度合法(核高))
	{
		报告错误("卷积算子的尺寸必须大于 0");
		return NULL;
	}
	if ((核宽 % 2) == 0 || (核高 % 2) == 0)
	{
		报告错误("卷积核的宽高必须是奇数（这里只实现奇数核、同尺寸输出）");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子("cnv", "卷积算子", 宽 * 高, 宽 * 高);
	if (算子 == NULL)
	{
		return NULL;
	}

	卷积状态_t* 状态 = (卷积状态_t*)calloc(1, sizeof(卷积状态_t));
	参数块_t* 块 = (参数块_t*)calloc(1, sizeof(参数块_t));
	if (状态 == NULL || 块 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}

	unsigned int 核元素个数 = 核宽 * 核高;
	状态->宽 = 宽;
	状态->高 = 高;
	状态->核宽 = 核宽;
	状态->核高 = 核高;
	状态->核 = (double*)calloc(核元素个数 + 1, sizeof(double));
	if (状态->核 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	if (核 != NULL)
	{
		memcpy(状态->核, 核, 核元素个数 * sizeof(double));
	}

	(*算子).计算     = 卷积函数;
	(*算子).状态     = 状态;
	(*算子).销毁状态 = 销毁卷积状态;
	(*算子).参数块   = 块;
	(*算子).参数块个数 = 1;
	(*算子).附加字段[0] = 宽;
	(*算子).附加字段[1] = 高;
	(*算子).附加字段[2] = 核宽;
	(*算子).附加字段[3] = 核高;
	(*算子).附加字段个数 = 4;
	块->数据     = 状态->核;
	块->个数     = 核元素个数 + 1;
	块->可训练   = 核可训练;
	块->自持     = true;
	块->回填指针 = &状态->核;
	块->名称     = "卷积核";
	return 算子;
}

/* ---------------------------------------------------------------- 组合算子 */

typedef struct 组合状态_t
{
	向量算子_t** 子算子;
	unsigned int 子算子个数;
}
组合状态_t;

static void 销毁组合状态(void* 状态)
{
	组合状态_t* 组合 = (组合状态_t*)状态;
	if (组合 == NULL)
	{
		return;
	}
	free(组合->子算子);
	free(组合);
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

static 向量算子_t* 新建组合(
	const char* 短名,
	const char* 名称,
	unsigned int 输入维数,
	unsigned int 输出维数,
	向量算子_t** 子算子,
	unsigned int 个数,
	向量函数_t 计算
)
{
	向量算子_t* 算子 = 分配算子(短名, 名称, 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	组合状态_t* 状态 = (组合状态_t*)calloc(1, sizeof(组合状态_t));
	向量算子_t** 副本 = (向量算子_t**)malloc(个数 * sizeof(向量算子_t*));
	if (状态 == NULL || 副本 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(副本);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	memcpy(副本, 子算子, 个数 * sizeof(向量算子_t*));
	状态->子算子 = 副本;
	状态->子算子个数 = 个数;

	(*算子).计算       = 计算;
	(*算子).状态       = 状态;
	(*算子).销毁状态   = 销毁组合状态;
	(*算子).子算子     = 副本;
	(*算子).子算子个数 = 个数;
	return 算子;
}

static void 串联函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输入维数;
	组合状态_t* 状态 = (组合状态_t*)调节参数;
	const double* 当前输入 = 输入;
	for (unsigned int i = 0; i < 状态->子算子个数; i++)
	{
		向量算子_t* 子算子 = 状态->子算子[i];
		向量算子_推理(子算子, (*子算子).输出缓存, 当前输入);
		当前输入 = (*子算子).输出缓存;
	}
	memcpy(结果, 当前输入, 输出维数 * sizeof(double));
}

向量算子_t* 向量算子_新建_串联(向量算子_t** 子算子, unsigned int 个数)
{
	if (!校验子算子数组(子算子, 个数))
	{
		return NULL;
	}
	for (unsigned int i = 1; i < 个数; i++)
	{
		if ((*子算子[i - 1]).输出维数 != (*子算子[i]).输入维数)
		{
			报告错误("串联算子的子算子维度不衔接");
			return NULL;
		}
	}
	return 新建组合(
		"seq",
		"串联算子",
		(*子算子[0]).输入维数,
		(*子算子[个数 - 1]).输出维数,
		子算子,
		个数,
		串联函数
	);
}

static void 拼接函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输入维数;
	(void)输出维数;
	组合状态_t* 状态 = (组合状态_t*)调节参数;
	unsigned int 偏移 = 0;
	for (unsigned int i = 0; i < 状态->子算子个数; i++)
	{
		向量算子_t* 子算子 = 状态->子算子[i];
		向量算子_推理(子算子, (*子算子).输出缓存, 输入);
		memcpy(
			结果 + 偏移,
			(*子算子).输出缓存,
			(*子算子).输出维数 * sizeof(double)
		);
		偏移 += (*子算子).输出维数;
	}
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
	return 新建组合("cat", "拼接算子", 输入维数, 输出维数, 子算子, 个数, 拼接函数);
}

typedef struct 线性组合状态_t
{
	向量算子_t** 子算子;
	unsigned int 子算子个数;
	double*      系数;
}
线性组合状态_t;

static void 销毁线性组合状态(void* 状态)
{
	线性组合状态_t* 组合 = (线性组合状态_t*)状态;
	if (组合 == NULL)
	{
		return;
	}
	free(组合->子算子);
	free(组合);
}

static void 线性组合函数(double* 结果, const double* 输入, unsigned int 输入维数, unsigned int 输出维数, void* 调节参数)
{
	(void)输入维数;
	线性组合状态_t* 状态 = (线性组合状态_t*)调节参数;
	for (unsigned int i = 0; i < 状态->子算子个数; i++)
	{
		向量算子_t* 子算子 = 状态->子算子[i];
		向量算子_推理(子算子, (*子算子).输出缓存, 输入);
		double 系数 = 状态->系数[i];
		if (i == 0)
		{
			for (unsigned int j = 0; j < 输出维数; j++)
			{
				结果[j] = 系数 * (*子算子).输出缓存[j];
			}
		}
		else
		{
			for (unsigned int j = 0; j < 输出维数; j++)
			{
				结果[j] += 系数 * (*子算子).输出缓存[j];
			}
		}
	}
}

向量算子_t* 向量算子_新建_线性组合(
	向量算子_t** 子算子,
	unsigned int 个数,
	const double* 系数,
	bool 系数可训练
)
{
	if (!校验子算子数组(子算子, 个数))
	{
		return NULL;
	}
	unsigned int 输入维数 = (*子算子[0]).输入维数;
	unsigned int 输出维数 = (*子算子[0]).输出维数;
	for (unsigned int i = 1; i < 个数; i++)
	{
		if ((*子算子[i]).输入维数 != 输入维数 || (*子算子[i]).输出维数 != 输出维数)
		{
			报告错误("线性组合算子的子算子维度必须一致");
			return NULL;
		}
	}

	向量算子_t* 算子 = 分配算子("sum", "线性组合算子", 输入维数, 输出维数);
	if (算子 == NULL)
	{
		return NULL;
	}

	线性组合状态_t* 状态 = (线性组合状态_t*)calloc(1, sizeof(线性组合状态_t));
	向量算子_t** 子副本 = (向量算子_t**)malloc(个数 * sizeof(向量算子_t*));
	参数块_t* 块 = (参数块_t*)calloc(1, sizeof(参数块_t));
	if (状态 == NULL || 子副本 == NULL || 块 == NULL)
	{
		报告错误("内存不足");
		free(状态);
		free(子副本);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}

	memcpy(子副本, 子算子, 个数 * sizeof(向量算子_t*));
	状态->子算子 = 子副本;
	状态->子算子个数 = 个数;
	状态->系数 = (double*)malloc(个数 * sizeof(double));
	if (状态->系数 == NULL)
	{
		报告错误("内存不足");
		free(状态->子算子);
		free(状态);
		free(块);
		free((*算子).输出缓存);
		free(算子);
		return NULL;
	}
	for (unsigned int i = 0; i < 个数; i++)
	{
		状态->系数[i] = (系数 != NULL) ? 系数[i] : 1.0;
	}

	(*算子).计算       = 线性组合函数;
	(*算子).状态       = 状态;
	(*算子).销毁状态   = 销毁线性组合状态;
	(*算子).子算子     = 子副本;
	(*算子).子算子个数 = 个数;
	(*算子).参数块     = 块;
	(*算子).参数块个数 = 1;
	块->数据     = 状态->系数;
	块->个数     = 个数;
	块->可训练   = 系数可训练;
	块->自持     = true;
	块->回填指针 = &状态->系数;
	块->名称     = "组合系数";
	return 算子;
}

/* ---------------------------------------------------------------- 激励算子 */

向量算子_t* 向量算子_新建_激励(向量函数_t 函数, unsigned int 维数, const double* 调节参数)
{
	if (函数 == NULL || !维度合法(维数))
	{
		报告错误("激励算子需要合法的函数与维数");
		return NULL;
	}

	向量算子_t* 算子 = 分配算子(
		获取激活函数短名(函数),
		获取激活函数名称(函数),
		维数,
		维数
	);
	if (算子 == NULL)
	{
		return NULL;
	}
	(*算子).计算 = 函数;
	if (调节参数 != NULL)
	{
		(*算子).有调节参数 = true;
		(*算子).调节参数   = *调节参数;
		(*算子).状态       = &(*算子).调节参数;
	}
	return 算子;
}

向量算子_t* 向量算子_新建_激励_按短名(const char* 短名, unsigned int 维数)
{
	向量函数_t 函数 = 激励函数_按短名(短名);
	if (函数 == NULL)
	{
		return NULL;
	}
	return 向量算子_新建_激励(函数, 维数, NULL);
}

向量算子_t* 向量算子_新建_softmax(unsigned int 维数, double 温度)
{
	return 向量算子_新建_激励(softmax归一化函数, 维数, &温度);
}

/* ---------------------------------------------------------------- 信息 */

const char* 向量算子_短名(向量算子_t* 算子)
{
	return (*算子).短名;
}

const char* 向量算子_名称(向量算子_t* 算子)
{
	return (*算子).名称;
}

unsigned int 向量算子_输入维数(向量算子_t* 算子)
{
	return (*算子).输入维数;
}

unsigned int 向量算子_输出维数(向量算子_t* 算子)
{
	return (*算子).输出维数;
}

static unsigned int 统计参数(向量算子_t* 算子, bool 可训练)
{
	unsigned int 总数 = 0;
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		if ((*算子).参数块[i].可训练 == 可训练)
		{
			总数 += (*算子).参数块[i].个数;
		}
	}
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		总数 += 统计参数((*算子).子算子[i], 可训练);
	}
	return 总数;
}

unsigned int 向量算子_参数个数(向量算子_t* 算子)
{
	if (算子 == NULL)
	{
		return 0;
	}
	return 统计参数(算子, true);
}

unsigned int 向量算子_冻结参数个数(向量算子_t* 算子)
{
	if (算子 == NULL)
	{
		return 0;
	}
	return 统计参数(算子, false);
}

/* ---------------------------------------------------------------- 计算 */

void 向量算子_推理(向量算子_t* 算子, double* 输出, const double* 输入)
{
	if (算子 == NULL || 输出 == NULL || 输入 == NULL)
	{
		return;
	}
	(*算子).计算(
		(*算子).输出缓存,
		输入,
		(*算子).输入维数,
		(*算子).输出维数,
		(*算子).状态
	);
	if (输出 != (*算子).输出缓存)
	{
		memcpy(输出, (*算子).输出缓存, (*算子).输出维数 * sizeof(double));
	}
}

/* ---------------------------------------------------------------- 参数 */

static double 随机浮点(void)
{
	随机状态 ^= 随机状态 << 13;
	随机状态 ^= 随机状态 >> 17;
	随机状态 ^= 随机状态 << 5;
	return (double)(随机状态 & 0xFFFFFFu) / (double)0x1000000u;
}

static void 初始化参数_递归(向量算子_t* 算子, double 幅度)
{
	// 只初始化“可训练的矩阵”，冻结参数保持原样
	if (strcmp((*算子).短名, "mtx") == 0
		&& (*算子).参数块个数 == 1
		&& (*算子).参数块[0].可训练
		&& (*算子).参数块[0].数据 != NULL)
	{
		unsigned int 输入维数 = (*算子).输入维数;
		unsigned int 行宽     = 输入维数 + 1;
		double*      参数     = (*算子).参数块[0].数据;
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
	}
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		初始化参数_递归((*算子).子算子[i], 幅度);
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
	if (算子 == NULL)
	{
		return 偏移;
	}
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		参数块_t* 块 = &(*算子).参数块[i];
		if (!块->可训练 || 参数池 == NULL)
		{
			continue;
		}
		if (块->自持 && 块->数据 != NULL)
		{
			memcpy(参数池 + 偏移, 块->数据, 块->个数 * sizeof(double));
			free(块->数据);
		}
		块->数据 = 参数池 + 偏移;
		块->自持 = false;
		if (块->回填指针 != NULL)
		{
			*块->回填指针 = 块->数据;
		}
		偏移 += 块->个数;
	}
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		偏移 = 向量算子_绑定参数((*算子).子算子[i], 参数池, 偏移);
	}
	return 偏移;
}

/* ---------------------------------------------------------------- 中间结果 */

unsigned int 向量算子_节点个数(向量算子_t* 算子)
{
	if (算子 == NULL)
	{
		return 0;
	}
	unsigned int 个数 = 1;
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		个数 += 向量算子_节点个数((*算子).子算子[i]);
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
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		偏移 = 收集输出缓存_递归((*算子).子算子[i], 结果, 容量, 偏移);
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

static void 描述节点(向量算子_t* 算子, char* 缓冲, size_t 容量, size_t* 偏移, unsigned int 缩进)
{
	追加缩进(缓冲, 容量, 偏移, 缩进);
	追加文本(
		缓冲, 容量, 偏移,
		"%s %u -> %u",
		(*算子).名称,
		(*算子).输入维数,
		(*算子).输出维数
	);
	if ((*算子).有调节参数)
	{
		追加文本(缓冲, 容量, 偏移, "，调节参数 %.6g", (*算子).调节参数);
	}
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		追加文本(
			缓冲, 容量, 偏移,
			"，%s %u（%s）",
			(*算子).参数块[i].名称,
			(*算子).参数块[i].个数,
			(*算子).参数块[i].可训练 ? "可训练" : "冻结"
		);
	}
	追加文本(缓冲, 容量, 偏移, "\n");

	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		描述节点((*算子).子算子[i], 缓冲, 容量, 偏移, 缩进 + 2);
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
	fprintf(文件, "%s %u -> %u", (*算子).名称, (*算子).输入维数, (*算子).输出维数);
	if ((*算子).有调节参数)
	{
		fprintf(文件, "，调节参数 %.10g", (*算子).调节参数);
	}
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		fprintf(
			文件,
			"，%s %u（%s）",
			(*算子).参数块[i].名称,
			(*算子).参数块[i].个数,
			(*算子).参数块[i].可训练 ? "可训练" : "冻结"
		);
	}
	fputc('\n', 文件);

	// 矩阵按行打印，卷积打印核与偏置，线性组合打印系数
	if (strcmp((*算子).短名, "mtx") == 0 && (*算子).参数块个数 == 1)
	{
		unsigned int 行宽 = (*算子).输入维数 + 1;
		for (unsigned int i = 0; i < (*算子).输出维数; i++)
		{
			for (unsigned int j = 0; j < 缩进 + 2; j++)
			{
				fputs("  ", 文件);
			}
			const double* 行 = (*算子).参数块[0].数据 + i * 行宽;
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
	else if (strcmp((*算子).短名, "cnv") == 0 && (*算子).参数块个数 == 1)
	{
		unsigned int 核宽 = (*算子).附加字段[2];
		unsigned int 核高 = (*算子).附加字段[3];
		for (unsigned int i = 0; i < 缩进 + 2; i++)
		{
			fputs("  ", 文件);
		}
		for (unsigned int i = 0; i < 核宽 * 核高; i++)
		{
			fprintf(文件, "%10.4e", (*算子).参数块[0].数据[i]);
			if ((i + 1) % 核宽 != 0)
			{
				fputc(' ', 文件);
			}
			else
			{
				fputc('\n', 文件);
				if (i + 1 < 核宽 * 核高)
				{
					for (unsigned int j = 0; j < 缩进 + 2; j++)
					{
						fputs("  ", 文件);
					}
				}
			}
		}
		if (核高 == 0)
		{
			fputc('\n', 文件);
		}
		fprintf(文件, "%*s偏置 %.4e\n", (int)(缩进 + 2) * 2, "", (*算子).参数块[0].数据[核宽 * 核高]);
	}
	else if (strcmp((*算子).短名, "sum") == 0 && (*算子).参数块个数 == 1)
	{
		for (unsigned int i = 0; i < 缩进 + 2; i++)
		{
			fputs("  ", 文件);
		}
		for (unsigned int i = 0; i < (*算子).参数块[0].个数; i++)
		{
			fprintf(文件, "%10.4e", (*算子).参数块[0].数据[i]);
			if (i + 1 < (*算子).参数块[0].个数)
			{
				fputc(' ', 文件);
			}
		}
		fputc('\n', 文件);
	}

	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		向量算子_写入文本(文件, (*算子).子算子[i], 缩进 + 2);
	}
}

/* ---------------------------------------------------------------- 序列化 */

typedef struct 参数块记录_t
{
	bool         可训练;
	unsigned int 个数;
	double*      数据;
}
参数块记录_t;

typedef struct 节点记录_t
{
	char        短名[最大短名长度 + 1];
	unsigned int 输入维数;
	unsigned int 输出维数;
	bool         有调节参数;
	double       调节参数;
	参数块记录_t* 块;
	unsigned int 块个数;
	unsigned int 附加字段[4];
	unsigned int 附加字段个数;
	向量算子_t** 子算子;
	unsigned int 子算子个数;
}
节点记录_t;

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
	if (strcmp((*算子).短名, "unknown") == 0)
	{
		报告错误("存在未注册的激励函数，无法保存为二进制模型");
		return false;
	}

	uint32_t 短名长度 = (uint32_t)strlen((*算子).短名);
	uint32_t 输入维数 = (uint32_t)(*算子).输入维数;
	uint32_t 输出维数 = (uint32_t)(*算子).输出维数;
	uint8_t  有调节参数 = (*算子).有调节参数 ? 1 : 0;

	if (!写入无符号(文件, 短名长度)
		|| fwrite((*算子).短名, 1, 短名长度, 文件) != 短名长度
		|| !写入无符号(文件, 输入维数)
		|| !写入无符号(文件, 输出维数)
		|| fwrite(&有调节参数, 1, 1, 文件) != 1)
	{
		return false;
	}
	if (有调节参数 && fwrite(&(*算子).调节参数, sizeof(double), 1, 文件) != 1)
	{
		return false;
	}
	if (!写入无符号(文件, (uint32_t)(*算子).参数块个数))
	{
		return false;
	}
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		uint8_t 可训练 = (*算子).参数块[i].可训练 ? 1 : 0;
		if (fwrite(&可训练, 1, 1, 文件) != 1
			|| !写入无符号(文件, (uint32_t)(*算子).参数块[i].个数)
			|| fwrite((*算子).参数块[i].数据, sizeof(double), (*算子).参数块[i].个数, 文件) != (*算子).参数块[i].个数)
		{
			return false;
		}
	}
	if (!写入无符号(文件, (uint32_t)(*算子).附加字段个数))
	{
		return false;
	}
	for (unsigned int i = 0; i < (*算子).附加字段个数; i++)
	{
		if (!写入无符号(文件, (uint32_t)(*算子).附加字段[i]))
		{
			return false;
		}
	}
	if (!写入无符号(文件, (uint32_t)(*算子).子算子个数))
	{
		return false;
	}
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		if (!写入节点(文件, (*算子).子算子[i]))
		{
			return false;
		}
	}
	return true;
}

static void 释放记录(节点记录_t* 记录)
{
	if (记录->块 != NULL)
	{
		for (unsigned int i = 0; i < 记录->块个数; i++)
		{
			free(记录->块[i].数据);
		}
		free(记录->块);
	}
	if (记录->子算子 != NULL)
	{
		for (unsigned int i = 0; i < 记录->子算子个数; i++)
		{
			向量算子_销毁(记录->子算子[i]);
		}
		free(记录->子算子);
	}
	free(记录);
}

// 读取一个节点的全部原始数据；失败时返回 NULL
static 节点记录_t* 读取记录(FILE* 文件)
{
	节点记录_t* 记录 = (节点记录_t*)calloc(1, sizeof(节点记录_t));
	if (记录 == NULL)
	{
		报告错误("内存不足");
		return NULL;
	}

	uint32_t 短名长度 = 0;
	uint32_t 输入维数 = 0;
	uint32_t 输出维数 = 0;
	uint8_t  有调节参数 = 0;
	if (!读取无符号(文件, &短名长度)
		|| 短名长度 == 0 || 短名长度 > 最大短名长度
		|| fread(记录->短名, 1, 短名长度, 文件) != 短名长度
		|| !读取无符号(文件, &输入维数)
		|| !读取无符号(文件, &输出维数)
		|| fread(&有调节参数, 1, 1, 文件) != 1)
	{
		报告错误("模型文件被截断或短名非法");
		free(记录);
		return NULL;
	}
	记录->短名[短名长度] = '\0';
	记录->输入维数 = 输入维数;
	记录->输出维数 = 输出维数;
	记录->有调节参数 = (有调节参数 != 0);
	if (记录->有调节参数 && fread(&记录->调节参数, sizeof(double), 1, 文件) != 1)
	{
		报告错误("模型文件被截断");
		free(记录);
		return NULL;
	}

	uint32_t 块个数 = 0;
	if (!读取无符号(文件, &块个数) || 块个数 > 最大参数块个数)
	{
		报告错误("模型文件中的参数块个数非法");
		free(记录);
		return NULL;
	}
	if (块个数 > 0)
	{
		记录->块 = (参数块记录_t*)calloc(块个数, sizeof(参数块记录_t));
		if (记录->块 == NULL)
		{
			报告错误("内存不足");
			free(记录);
			return NULL;
		}
		记录->块个数 = 块个数;
	}
	for (uint32_t i = 0; i < 块个数; i++)
	{
		uint8_t 可训练 = 0;
		uint32_t 个数 = 0;
		if (fread(&可训练, 1, 1, 文件) != 1
			|| !读取无符号(文件, &个数)
			|| 个数 > 0x0FFFFFFFu)
		{
			报告错误("模型文件中的参数块非法");
			释放记录(记录);
			return NULL;
		}
		记录->块[i].可训练 = (可训练 != 0);
		记录->块[i].个数 = 个数;
		if (个数 > 0)
		{
			记录->块[i].数据 = (double*)malloc(个数 * sizeof(double));
			if (记录->块[i].数据 == NULL
				|| fread(记录->块[i].数据, sizeof(double), 个数, 文件) != 个数)
			{
				报告错误("模型文件被截断");
				释放记录(记录);
				return NULL;
			}
		}
	}

	uint32_t 附加个数 = 0;
	if (!读取无符号(文件, &附加个数) || 附加个数 > 4)
	{
		报告错误("模型文件中的附加字段个数非法");
		释放记录(记录);
		return NULL;
	}
	记录->附加字段个数 = 附加个数;
	for (uint32_t i = 0; i < 附加个数; i++)
	{
		uint32_t 值 = 0;
		if (!读取无符号(文件, &值))
		{
			报告错误("模型文件被截断");
			释放记录(记录);
			return NULL;
		}
		记录->附加字段[i] = 值;
	}

	uint32_t 子个数 = 0;
	if (!读取无符号(文件, &子个数) || 子个数 > 最大子算子个数)
	{
		报告错误("模型文件中的子算子个数非法");
		释放记录(记录);
		return NULL;
	}
	if (子个数 > 0)
	{
		记录->子算子 = (向量算子_t**)calloc(子个数, sizeof(向量算子_t*));
		if (记录->子算子 == NULL)
		{
			报告错误("内存不足");
			释放记录(记录);
			return NULL;
		}
		记录->子算子个数 = 子个数;
	}
	for (uint32_t i = 0; i < 子个数; i++)
	{
		记录->子算子[i] = NULL;
		// 子节点需要递归读取，这里借助一个内部函数完成
	}
	return 记录;
}

// 递归读取子节点与构建算子（读取记录后再调用）
static bool 读取子节点(FILE* 文件, 节点记录_t* 记录);
static 向量算子_t* 按记录构建(节点记录_t* 记录);

static 向量算子_t* 读取节点(FILE* 文件)
{
	节点记录_t* 记录 = 读取记录(文件);
	if (记录 == NULL)
	{
		return NULL;
	}
	if (!读取子节点(文件, 记录))
	{
		释放记录(记录);
		return NULL;
	}
	向量算子_t* 算子 = 按记录构建(记录);
	释放记录(记录);
	return 算子;
}

static bool 读取子节点(FILE* 文件, 节点记录_t* 记录)
{
	for (unsigned int i = 0; i < 记录->子算子个数; i++)
	{
		记录->子算子[i] = 读取节点(文件);
		if (记录->子算子[i] == NULL)
		{
			return false;
		}
	}
	return true;
}

static 向量算子_t* 按记录构建(节点记录_t* 记录)
{
	const char* 短名 = 记录->短名;
	unsigned int 入 = 记录->输入维数;
	unsigned int 出 = 记录->输出维数;

	if (!维度合法(入) || !维度合法(出))
	{
		报告错误("模型文件中的维度非法");
		return NULL;
	}

	if (strcmp(短名, "mtx") == 0)
	{
		if (记录->子算子个数 != 0 || 记录->块个数 != 1
			|| 记录->块[0].个数 != 出 * (入 + 1))
		{
			报告错误("矩阵算子的记录不合法");
			return NULL;
		}
		向量算子_t* 算子 = 向量算子_新建_矩阵(入, 出, 记录->块[0].可训练);
		if (算子 == NULL)
		{
			return NULL;
		}
		memcpy((*算子).参数块[0].数据, 记录->块[0].数据, 记录->块[0].个数 * sizeof(double));
		return 算子;
	}
	if (strcmp(短名, "id") == 0)
	{
		if (入 != 出 || 记录->子算子个数 != 0 || 记录->块个数 != 0)
		{
			报告错误("恒等算子的记录不合法");
			return NULL;
		}
		return 向量算子_新建_恒等(入);
	}
	if (strcmp(短名, "cnv") == 0)
	{
		if (记录->子算子个数 != 0 || 记录->块个数 != 1 || 记录->附加字段个数 != 4)
		{
			报告错误("卷积算子的记录不合法");
			return NULL;
		}
		unsigned int 宽 = 记录->附加字段[0];
		unsigned int 高 = 记录->附加字段[1];
		unsigned int 核宽 = 记录->附加字段[2];
		unsigned int 核高 = 记录->附加字段[3];
		if (记录->块[0].个数 != 核宽 * 核高 + 1 || 入 != 宽 * 高 || 出 != 宽 * 高)
		{
			报告错误("卷积算子的参数个数与尺寸不符");
			return NULL;
		}
		向量算子_t* 算子 = 向量算子_新建_卷积2d(宽, 高, 核宽, 核高, NULL, 记录->块[0].可训练);
		if (算子 == NULL)
		{
			return NULL;
		}
		memcpy((*算子).参数块[0].数据, 记录->块[0].数据, 记录->块[0].个数 * sizeof(double));
		return 算子;
	}
	if (strcmp(短名, "seq") == 0 || strcmp(短名, "cat") == 0)
	{
		if (记录->子算子个数 == 0 || 记录->块个数 != 0)
		{
			报告错误("组合算子的记录不合法");
			return NULL;
		}
		向量算子_t* 算子 = (strcmp(短名, "seq") == 0)
			? 向量算子_新建_串联(记录->子算子, 记录->子算子个数)
			: 向量算子_新建_拼接(记录->子算子, 记录->子算子个数);
		if (算子 != NULL)
		{
			// 所有权已经转移给新算子，避免 释放记录 再销毁一次
			for (unsigned int i = 0; i < 记录->子算子个数; i++)
			{
				记录->子算子[i] = NULL;
			}
		}
		return 算子;
	}
	if (strcmp(短名, "sum") == 0)
	{
		if (记录->子算子个数 == 0 || 记录->块个数 != 1
			|| 记录->块[0].个数 != 记录->子算子个数)
		{
			报告错误("线性组合算子的记录不合法");
			return NULL;
		}
		向量算子_t* 算子 = 向量算子_新建_线性组合(
			记录->子算子,
			记录->子算子个数,
			记录->块[0].数据,
			记录->块[0].可训练
		);
		if (算子 != NULL)
		{
			for (unsigned int i = 0; i < 记录->子算子个数; i++)
			{
				记录->子算子[i] = NULL;
			}
		}
		return 算子;
	}

	// 剩下的都按激励函数处理
	{
		向量函数_t 函数 = 激励函数_按短名(短名);
		if (函数 == NULL)
		{
			报告错误("模型文件引用了未注册的算子");
			return NULL;
		}
		if (入 != 出 || 记录->子算子个数 != 0 || 记录->块个数 != 0)
		{
			报告错误("激励算子的记录不合法");
			return NULL;
		}
		return 向量算子_新建_激励(函数, 入, 记录->有调节参数 ? &记录->调节参数 : NULL);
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

	uint32_t 版本 = 文件版本;
	bool 成功 = fwrite(文件魔数, 1, 4, 文件) == 4
		&& 写入无符号(文件, 版本)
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
	for (unsigned int i = 0; i < (*算子).子算子个数; i++)
	{
		向量算子_销毁((*算子).子算子[i]);
	}
	if ((*算子).销毁状态 != NULL)
	{
		(*算子).销毁状态((*算子).状态);
	}
	for (unsigned int i = 0; i < (*算子).参数块个数; i++)
	{
		if ((*算子).参数块[i].自持 && (*算子).参数块[i].数据 != NULL)
		{
			free((*算子).参数块[i].数据);
		}
	}
	free((*算子).参数块);
	free((*算子).输出缓存);
	free(算子);
}
