#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "demo_util.h"
#include "neural.h"

/*
 * 示例 06：神经网络猴子接橙子
 *
 * 这是一个“相对抽象”的控制任务：没有任何标注好的正确答案，
 * 只有一个物理引擎和“接住 +1、漏掉按距离扣分”的奖励。
 *
 * 场景：
 *   猴子在地面上左右移动，橙子从上方随机位置落下。
 *   策略网络输入 5 个数：
 *       [ 橙子相对猴子的水平距离, 橙子高度, 橙子水平速度, 橙子竖直速度, 猴子速度 ]
 *   输出 1 个数（tanh 限制在 [-1, 1]），作为猴子的水平加速度。
 *
 * 训练：
 *   参数只有 75 个，用进化策略（ES）在参数空间里搜索，不需要反向传播：
 *   每一代采样一批噪声方向，评估“加分/减分”，再沿表现更好的方向移动。
 *   这正好利用了“所有可训练参数在一个连续池里”的设计。
 */

#define 项目名 "06_monkey_orange"
#define 观测维数 5
#define 隐藏单元数 10
#define 橙子数 3
#define 每局评估次数 5
#define 时间步长 (1.0 / 60.0)
#define 重力 2.0
#define 猴子最大加速度 4.0
#define 猴子摩擦 0.6
#define 橙子起始高度 1.6
#define 篮子高度 0.15
#define 接住半径 0.12
#define 地面边界 1.4

static unsigned int 噪声状态 = 0x12345678u;
static unsigned int 场景状态 = 0x87654321u;

static double 随机01(unsigned int* 状态)
{
	unsigned int 值 = *状态;
	值 ^= 值 << 13;
	值 ^= 值 >> 17;
	值 ^= 值 << 5;
	*状态 = 值;
	return (double)(值 & 0xFFFFFFu) / (double)0x1000000u;
}

static double 限幅(double 值, double 下限, double 上限)
{
	if (值 < 下限)
	{
		return 下限;
	}
	if (值 > 上限)
	{
		return 上限;
	}
	return 值;
}

typedef struct 轨迹记录_t
{
	FILE* 文件;
	double 时间;
}
轨迹记录_t;

// 跑一局：返回总奖励，可选地把每一步写进轨迹文件
static double 跑一局(神经网络_t* 网络, unsigned int 种子, 轨迹记录_t* 轨迹)
{
	场景状态 = 种子;
	double 猴位置 = 0;
	double 猴速度 = 0;
	double 总奖励 = 0;
	double 时间 = 0;

	for (unsigned int 橙子 = 0; 橙子 < 橙子数; 橙子++)
	{
		double 橙位置 = (随机01(&场景状态) * 2.0 - 1.0) * 1.2;
		double 橙水平速度 = (随机01(&场景状态) * 2.0 - 1.0) * 0.15;
		double 橙竖直速度 = 0;
		double 橙高度 = 橙子起始高度;

		while (橙高度 > 篮子高度)
		{
			double 观测[观测维数] = {
				橙位置 - 猴位置,
				橙高度 - 篮子高度,
				橙水平速度,
				橙竖直速度,
				猴速度,
			};
			double 动作[1];
			推理计算(网络, 动作, 观测);

			// 猴子动力学：加速度受 tanh 限制，带一点阻尼
			猴速度 += (动作[0] * 猴子最大加速度 - 猴子摩擦 * 猴速度) * 时间步长;
			猴位置 += 猴速度 * 时间步长;
			if (猴位置 < -地面边界)
			{
				猴位置 = -地面边界;
				猴速度 = 0;
			}
			if (猴位置 > 地面边界)
			{
				猴位置 = 地面边界;
				猴速度 = 0;
			}

			// 橙子做抛体运动
			橙竖直速度 -= 重力 * 时间步长;
			橙位置 += 橙水平速度 * 时间步长;
			橙高度 += 橙竖直速度 * 时间步长;
			时间 += 时间步长;

			if (轨迹 != NULL && 轨迹->文件 != NULL)
			{
				fprintf(
					轨迹->文件,
					"%.6f,%.6f,%u,%.6f,%.6f\n",
					轨迹->时间,
					猴位置,
					橙子,
					橙位置,
					橙高度
				);
				轨迹->时间 += 时间步长;
			}

			// 橙子落到篮子高度时结算
			if (橙高度 <= 篮子高度)
			{
				double 距离 = fabs(橙位置 - 猴位置);
				bool 接住 = 距离 <= 接住半径;
				总奖励 += 接住 ? 1.0 : -限幅(距离 / 1.2, 0.0, 1.0);
			}
			if (时间 > 30.0)
			{
				break;
			}
		}
	}
	return 总奖励;
}

static double 评估参数(神经网络_t* 网络, const double* 参数, unsigned int 种子基数)
{
	memcpy(神经网络_参数池(网络), 参数, 神经网络_参数个数(网络) * sizeof(double));
	double 总分 = 0;
	for (unsigned int 局 = 0; 局 < 每局评估次数; 局++)
	{
		总分 += 跑一局(网络, 种子基数 + 局 * 7919u, NULL);
	}
	return 总分 / (double)每局评估次数;
}

// 进化策略：镜像采样 + 沿“表现更好”的方向更新
static void 训练策略(
	神经网络_t* 网络,
	unsigned int 代数,
	unsigned int 种群,
	double 噪声,
	double 学习率,
	unsigned int 种子,
	char* 日志路径
)
{
	unsigned int 参数个数 = 神经网络_参数个数(网络);
	// 参数单独存一份：评估候选时会临时改写网络参数池，不能把 θ 也覆盖掉
	double* 参数 = (double*)malloc(参数个数 * sizeof(double));
	double* 候选 = (double*)malloc(参数个数 * sizeof(double));
	double* 噪声向量 = (double*)malloc(参数个数 * sizeof(double));
	double* 梯度 = (double*)calloc(参数个数, sizeof(double));
	double* 最好参数 = (double*)malloc(参数个数 * sizeof(double));
	if (参数 == NULL || 候选 == NULL || 噪声向量 == NULL || 梯度 == NULL || 最好参数 == NULL)
	{
		puts("进化训练内存不足");
		free(参数);
		free(候选);
		free(噪声向量);
		free(梯度);
		free(最好参数);
		return;
	}
	memcpy(参数, 神经网络_参数池(网络), 参数个数 * sizeof(double));
	噪声状态 = 种子;

	FILE* 日志 = (日志路径 != NULL) ? fopen(日志路径, "w") : NULL;
	if (日志 != NULL)
	{
		fprintf(日志, "gen,mean,best\n");
	}

	double 最好分数 = -1e9;
	memcpy(最好参数, 参数, 参数个数 * sizeof(double));
	puts("开始进化训练");
	for (unsigned int 代 = 1; 代 <= 代数; 代++)
	{
		memset(梯度, 0, 参数个数 * sizeof(double));
		double 平均分 = 0;
		unsigned int 对数 = 种群 / 2;
		for (unsigned int 对 = 0; 对 < 对数; 对++)
		{
			for (unsigned int i = 0; i < 参数个数; i++)
			{
				噪声向量[i] = 随机01(&噪声状态) * 2.0 - 1.0;
				候选[i] = 参数[i] + 噪声 * 噪声向量[i];
			}
			double 正向分 = 评估参数(网络, 候选, 1000u + 代 * 131u);
			for (unsigned int i = 0; i < 参数个数; i++)
			{
				候选[i] = 参数[i] - 噪声 * 噪声向量[i];
			}
			double 负向分 = 评估参数(网络, 候选, 1000u + 代 * 131u);
			for (unsigned int i = 0; i < 参数个数; i++)
			{
				梯度[i] += (正向分 - 负向分) * 噪声向量[i];
			}
			平均分 += 0.5 * (正向分 + 负向分);
		}
		平均分 /= (double)对数;

		for (unsigned int i = 0; i < 参数个数; i++)
		{
			参数[i] += 学习率 * 梯度[i] / ((double)种群 * 噪声);
		}

		double 当前分数 = 评估参数(网络, 参数, 2000u);
		if (当前分数 > 最好分数)
		{
			最好分数 = 当前分数;
			memcpy(最好参数, 参数, 参数个数 * sizeof(double));
		}
		if (日志 != NULL)
		{
			fprintf(日志, "%u,%.10g,%.10g\n", 代, 平均分, 最好分数);
		}
		if (代 % 10 == 0 || 代 == 1 || 代 == 代数)
		{
			printf(
				"进化进度：%u/%u，当代平均奖励 %.4f，历史最好 %.4f\n",
				代,
				代数,
				平均分,
				最好分数
			);
		}
	}
	memcpy(神经网络_参数池(网络), 最好参数, 参数个数 * sizeof(double));
	if (日志 != NULL)
	{
		fclose(日志);
	}
	free(参数);
	free(候选);
	free(噪声向量);
	free(梯度);
	free(最好参数);
}

int main(int argc, char** argv)
{
	char 训练日志路径[4096];
	char 轨迹路径[4096];
	char 模型路径[4096];
	char 权重路径[4096];
	char 输出目录[4096];
	char 显示路径[4096];

	unsigned int 代数 = 400;
	if (argc > 1)
	{
		long 命令行代数 = strtol(argv[1], NULL, 10);
		if (命令行代数 > 0)
		{
			代数 = (unsigned int)命令行代数;
		}
	}

	puts("========================================");
	puts(" 示例 06：神经网络猴子接橙子（进化策略）");
	puts("========================================");

	// 5 -> 10 tanh -> 1 tanh
	向量算子_t* 隐藏矩阵 = 向量算子_新建_矩阵(观测维数, 隐藏单元数, true);
	向量算子_t* 隐藏激励 = 向量算子_新建_激励(tanh激励函数, 隐藏单元数, NULL);
	向量算子_t* 输出矩阵 = 向量算子_新建_矩阵(隐藏单元数, 1, true);
	向量算子_t* 输出激励 = 向量算子_新建_激励(tanh激励函数, 1, NULL);
	向量算子_t* 隐藏层子算子[2] = { 隐藏矩阵, 隐藏激励 };
	向量算子_t* 输出层子算子[2] = { 输出矩阵, 输出激励 };
	向量算子_t* 隐藏层 = 向量算子_新建_串联(隐藏层子算子, 2);
	向量算子_t* 输出层 = 向量算子_新建_串联(输出层子算子, 2);
	向量算子_t* 各层[2] = { 隐藏层, 输出层 };
	向量算子_t* 顶层 = 向量算子_新建_串联(各层, 2);
	神经网络_t* 网络 = 神经网络_新建(顶层);
	if (网络 == NULL)
	{
		puts("网络创建失败");
		return 1;
	}
	// 从全 0 开始，靠进化噪声打破对称
	神经网络_清零参数(网络);

	printf("策略网络：%u -> %u tanh -> 1 tanh，可训练参数 %u\n", 观测维数, 隐藏单元数, 神经网络_参数个数(网络));
	printf("每局 %u 个橙子，落体时间约 1.2 秒，猴子最大加速度 %.1f\n\n", 橙子数, 猴子最大加速度);

	if (!准备子输出目录(输出目录, sizeof(输出目录), 项目名)
		|| !拼接路径(训练日志路径, sizeof(训练日志路径), 输出目录, "train.csv")
		|| !拼接路径(轨迹路径, sizeof(轨迹路径), 输出目录, "trajectory.csv")
		|| !拼接路径(模型路径, sizeof(模型路径), 输出目录, "model.bin")
		|| !拼接路径(权重路径, sizeof(权重路径), 输出目录, "weights.txt"))
	{
		puts("输出路径准备失败");
		销毁神经网络(网络);
		return 1;
	}

	训练策略(网络, 代数, 40, 0.15, 0.15, 2027, 训练日志路径);

	// 用最好的一组参数跑一局，把轨迹录下来给可视化脚本
	FILE* 轨迹文件 = fopen(轨迹路径, "w");
	if (轨迹文件 == NULL)
	{
		puts("轨迹文件创建失败");
		销毁神经网络(网络);
		return 1;
	}
	fprintf(轨迹文件, "t,monkey_x,orange_index,orange_x,orange_y\n");
	轨迹记录_t 轨迹 = { 轨迹文件, 0.0 };
	跑一局(网络, 424242u, &轨迹);
	fclose(轨迹文件);

	// 在没参与训练的随机种子上做一次诚实评估
	double 演示总分 = 0;
	for (unsigned int 局 = 0; 局 < 10; 局++)
	{
		演示总分 += 跑一局(网络, 900000u + 局 * 37u, NULL);
	}
	printf("\n演示：10 局平均奖励 %.3f（满分 %d，每局 3 个橙子）\n", 演示总分 / 10.0, 橙子数);
	写入到txt文件(网络, 权重路径);
	if (!写入到bin文件(网络, 模型路径))
	{
		puts("二进制模型写出失败");
	}
	printf("输出目录：%s\n", 路径转UTF8(输出目录, 显示路径, sizeof(显示路径)));

	销毁神经网络(网络);
	return 0;
}
