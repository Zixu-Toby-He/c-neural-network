#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "dataset.h"
#include "demo_util.h"
#include "neural.h"

/*
 * 示例 07：第一人称视角下的猴子接橙子（三维）
 *
 * 世界坐标系：右手系，z 轴向上，猴子只能在 z = 0 的平面上运动。
 * 随动坐标系：原点在猴子位置，z 轴与世界相同，x 轴指向猴子上一时刻的速度方向，
 *             y 轴 = z × x（因此也指向猴子的左侧）。猴子的观察与决策都在随动系里。
 *
 * 观察（3 维）：
 *     theta：橙子在随动系中的方位角（绕 z，0 表示正前方）
 *     phi  ：橙子的仰角（相对水平面）
 *     R    ：橙子张开的视场角（角直径 = 2·atan(橙子半径 / 距离)）
 *   猴子看不到真实距离 r，只能从角直径 R 推断远近。
 *
 * 动作（2 维，均经 tanh 限制到 [-1, 1]）：
 *     fn：横向发力（沿随动系 y 轴）
 *     fr：径向发力（沿随动系 x 轴）
 *
 * 径向发力采用“恒力 / 恒功率”切换的生物力学包络：
 *     低速时可用加速度 = a_max（恒力），高速时 = p_max / v（恒功率）。
 *   再叠加与速度方向相反的阻力，以及转向所需的横向加速度。
 *
 * 物理步长 1/120 s，每 决策间隔 个物理步才决策一次，决策之间保持上一次动作。
 */

#define 项目名 "07_monkey_orange_3d"
#define 上下文帧数 3
#define 动作维数 2
#define 观测维数 (上下文帧数 * 6 + 4)
#define 隐藏单元数 24
#define 橙子数 4
#define 物理步长 (1.0 / 120.0)
#define 决策间隔 6
#define 决策周期 (决策间隔 * 物理步长)
#define 重力 9.8
#define 猴子最大加速度 10.0
#define 猴子最大比功率 30.0    // 单位质量功率上限，决定恒功率段的加速度
#define 猴子目标速度 8.0
#define 猴子横向加速度 6.0
#define 阻力一次项 0.06
#define 阻力二次项 0.008
#define 橙子半径 0.12
#define 接住高度 0.9
#define 接住半径 1.2
#define 平台高 8.0
#define 平台半宽 3.0
#define 手高度 (平台高 + 1.6)
#define 橙子阻力 0.008
#define 场地半径 30.0

static unsigned int 噪声状态 = 0x2468ACE1u;
static unsigned int 场景状态 = 0x13579BDFu;
static bool 示教模式 = false;
static double 示教噪声 = 0.0;

static double 限幅(double 值, double 下限, double 上限);

/*
 * 示教控制器：根据橙子在随动系里的位置 p 和速度 v（由相邻两帧估计）预测落点，
 * 再按“在剩余时间内跑到落点”的速度指令发力。
 *
 * 注意：猴子看到的原始观测量仍然只有 [theta, phi, R]；
 * 策略网络额外看到它们相对于上一帧的变化率，相当于一层很短的视觉记忆，
 * 否则单帧观测无法判断斜抛橙子的速度和落点。
 */
static void 示教动作(
	double 世界px, double 世界py,
	double 世界vx, double 世界vy,
	double 朝向x, double 朝向y,
	double* 动作
)
{
	// rendezvous：希望相对速度 = -k·相对位置，于是相对位置指数收敛到 0
	const double 位置增益 = 1.5;
	double 加速度x = 世界vx + 位置增益 * 世界px;
	double 加速度y = 世界vy + 位置增益 * 世界py;
	double 体加速度x = 加速度x * 朝向x + 加速度y * 朝向y;
	double 体加速度y = 加速度x * (-朝向y) + 加速度y * 朝向x;

	动作[0] = 限幅(体加速度y / 猴子横向加速度, -1.0, 1.0);
	动作[1] = 限幅(体加速度x / 猴子最大加速度, -1.0, 1.0);
}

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

typedef struct 场景信息_t
{
	double 平台x;
	double 平台y;
}
场景信息_t;

typedef struct 轨迹记录_t
{
	FILE* 文件;
	double 时间;
}
轨迹记录_t;

// 径向发力：低速恒力、高速恒功率；fr 直接作为可用加速度的油门（可为负，表示刹车/后退）
static double 径向驱动(double fr, double 前向速度)
{
	double 可用加速度 = 猴子最大加速度;
	double 功率限制 = 猴子最大比功率 / (fabs(前向速度) > 0.5 ? fabs(前向速度) : 0.5);
	if (功率限制 < 可用加速度)
	{
		可用加速度 = 功率限制;
	}
	return fr * 可用加速度;
}

// 跑一局：返回总奖励；记录轨迹时把每一步写进 CSV
static double 跑一局(
	神经网络_t* 网络,
	unsigned int 种子,
	轨迹记录_t* 轨迹,
	场景信息_t* 场景,
	unsigned int* 得分输出,
	数据集_t* 示教集,
	unsigned int* 示教样本数
)
{
	场景状态 = 种子;

	// 投掷者站在前方的高台上
	double 平台x = 12.0 + (随机01(&场景状态) * 2.0 - 1.0) * 1.0;
	double 平台y = (随机01(&场景状态) * 2.0 - 1.0) * 1.0;
	if (场景 != NULL)
	{
		场景->平台x = 平台x;
		场景->平台y = 平台y;
	}

	double 猴x = 6.0;
	double 猴y = 0;
	double 猴vx = 0;
	double 猴vy = 0;

	// 初始朝向对准高台
	double 朝向x = 平台x - 猴x;
	double 朝向y = 平台y - 猴y;
	double 朝长 = sqrt(朝向x * 朝向x + 朝向y * 朝向y);
	if (朝长 > 1e-9)
	{
		朝向x /= 朝长;
		朝向y /= 朝长;
	}
	else
	{
		朝向x = 1;
		朝向y = 0;
	}

	double 总奖励 = 0;
	double 时间 = 0;
	unsigned int 得分 = 0;

	for (unsigned int 橙 = 0; 橙 < 橙子数; 橙++)
	{
		// 目标落点：以猴子起点为中心的极坐标远落点，方位 ±70°、半径 2~5 米
		double 半径 = 2.0 + 随机01(&场景状态) * 3.0;
		double 方位 = (-70.0 + 随机01(&场景状态) * 140.0) * 3.14159265358979323846 / 180.0;
		double 目标x = 6.0 + 半径 * cos(方位);
		double 目标y = 半径 * sin(方位);
		double 飞行时间 = 1.4 + 随机01(&场景状态) * 0.8;

		double 橙x = 平台x + (随机01(&场景状态) * 2.0 - 1.0) * 0.3;
		double 橙y = 平台y + (随机01(&场景状态) * 2.0 - 1.0) * 0.3;
		double 橙z = 手高度;
		// 由“起点、目标点、飞行时间”反解初速度（不含阻力，阻力带来的偏差正好增加随机性）
		double 橙vx = (目标x - 橙x) / 飞行时间;
		double 橙vy = (目标y - 橙y) / 飞行时间;
		double 橙vz = (接住高度 - 橙z) / 飞行时间 + 0.5 * 重力 * 飞行时间;

		double 动作[动作维数] = { 0, 0 };
		unsigned int 步 = 0;
		bool 已结算 = false;
		// 对“真实落点”的势函数奖励：只奖励猴子靠近落点，不奖励橙子自己飞近
		bool 有上一目标距离 = true;
		double 上一目标距离 = sqrt(
			(目标x - 猴x) * (目标x - 猴x) + (目标y - 猴y) * (目标y - 猴y)
		);
		// 决策上下文：最近 3 帧 [theta,phi,R,速度,fn,fr] + 当前 [theta,phi,R,速度]
		double 上下文[上下文帧数][6];
		memset(上下文, 0, sizeof(上下文));

		while (橙z > 接住高度 && 时间 < 40.0 && !已结算)
		{
			// 每 决策间隔 个物理步决策一次，其余时间保持上一次动作
			if (步 % 决策间隔 == 0)
			{
				double dx = 橙x - 猴x;
				double dy = 橙y - 猴y;
				double dz = 橙z;
				double 距离平方 = dx * dx + dy * dy + dz * dz;
				double 水平距离 = sqrt(dx * dx + dy * dy);
				double 橙距离 = sqrt(距离平方);

				// 随动系：x = 朝向，y = z × x = (-朝向y, 朝向x)
				double 体x = dx * 朝向x + dy * 朝向y;
				double 体y = dx * (-朝向y) + dy * 朝向x;
				double theta = atan2(体y, 体x);
				double phi = atan2(dz, 水平距离);
				double R = 2.0 * atan(橙子半径 / (橙距离 > 1e-6 ? 橙距离 : 1e-6));

				// 当前帧与速度大小；历史帧里还带着当时执行的动作
				double 归一theta = theta / 3.14159265358979323846;
				double 归一phi = phi / 1.57079632679489661923;
				double 归一R = R / 0.25;
				double 速度大小 = sqrt(猴vx * 猴vx + 猴vy * 猴vy);
				double 归一速度 = 速度大小 / 6.0;

				double 观测[观测维数];
				for (unsigned int i = 0; i < 上下文帧数; i++)
				{
					for (unsigned int j = 0; j < 6; j++)
					{
						观测[i * 6 + j] = 上下文[i][j];
					}
				}
				观测[上下文帧数 * 6 + 0] = 归一theta;
				观测[上下文帧数 * 6 + 1] = 归一phi;
				观测[上下文帧数 * 6 + 2] = 归一R;
				观测[上下文帧数 * 6 + 3] = 归一速度;

				// 不再用“离落点多近”的势函数奖励，避免在落点附近刷分但不接；
				// 只在橙子到达接住高度的那一帧结算接住/漏掉。

				// 不用老师：直接由网络根据上下文窗口决策
				推理计算(网络, 动作, 观测);

				// 把当前帧（含执行动作）推进历史
				for (unsigned int i = 0; i + 1 < 上下文帧数; i++)
				{
					for (unsigned int j = 0; j < 6; j++)
					{
						上下文[i][j] = 上下文[i + 1][j];
					}
				}
				上下文[上下文帧数 - 1][0] = 归一theta;
				上下文[上下文帧数 - 1][1] = 归一phi;
				上下文[上下文帧数 - 1][2] = 归一R;
				上下文[上下文帧数 - 1][3] = 归一速度;
				上下文[上下文帧数 - 1][4] = 动作[0];
				上下文[上下文帧数 - 1][5] = 动作[1];
				// 低速时的大径向发力惩罚：避免“到点后原地转圈/蹭”
				if (sqrt(猴vx * 猴vx + 猴vy * 猴vy) < 0.8)
				{
					总奖励 -= 0.05 * fabs(动作[1]);
				}
			}

			// 当前前向速度（沿随动系 x 轴）
			double 前向速度 = 猴vx * 朝向x + 猴vy * 朝向y;
			// 动作顺序与设定一致：[fn 横向, fr 径向]
			double 横向 = 动作[0] * 猴子横向加速度;
			double 径向 = 径向驱动(动作[1], 前向速度);

			// 世界系加速度 = 径向 * 朝向 + 横向 * 体y + 阻力
			double 加速度x = 径向 * 朝向x + 横向 * (-朝向y);
			double 加速度y = 径向 * 朝向y + 横向 * 朝向x;
			double 速度大小 = sqrt(猴vx * 猴vx + 猴vy * 猴vy);
			加速度x -= (阻力一次项 + 阻力二次项 * 速度大小) * 猴vx;
			加速度y -= (阻力一次项 + 阻力二次项 * 速度大小) * 猴vy;

			猴vx += 加速度x * 物理步长;
			猴vy += 加速度y * 物理步长;
			猴x += 猴vx * 物理步长;
			猴y += 猴vy * 物理步长;

				double 猴速 = sqrt(猴vx * 猴vx + 猴vy * 猴vy);
			if (猴速 > 12.0)
			{
				猴vx *= 12.0 / 猴速;
				猴vy *= 12.0 / 猴速;
				猴速 = 12.0;
			}
			if (猴速 > 0.15)
			{
				朝向x = 猴vx / 猴速;
				朝向y = 猴vy / 猴速;
			}
			猴x = 限幅(猴x, -场地半径, 场地半径);
			猴y = 限幅(猴y, -场地半径, 场地半径);

			// 橙子：重力 + 二次阻力
			double 橙速 = sqrt(橙vx * 橙vx + 橙vy * 橙vy + 橙vz * 橙vz);
			橙vz -= 重力 * 物理步长;
			橙vx -= 橙子阻力 * 橙速 * 橙vx * 物理步长;
			橙vy -= 橙子阻力 * 橙速 * 橙vy * 物理步长;
			橙vz -= 橙子阻力 * 橙速 * 橙vz * 物理步长;
			橙x += 橙vx * 物理步长;
			橙y += 橙vy * 物理步长;
			橙z += 橙vz * 物理步长;
			时间 += 物理步长;
			步++;

			if (轨迹 != NULL && 轨迹->文件 != NULL && (步 % 8 == 0))
			{
				fprintf(
					轨迹->文件,
					"%.6f,%.6f,%.6f,%.6f,%.6f,%u,%.6f,%.6f,%.6f,%u\n",
					轨迹->时间,
					猴x,
					猴y,
					朝向x,
					朝向y,
					橙,
					橙x,
					橙y,
					橙z,
					得分
				);
				轨迹->时间 += 8.0 * 物理步长;
			}

			if (橙z <= 接住高度)
			{
				已结算 = true;
				double 目标距离 = sqrt(
					(目标x - 猴x) * (目标x - 猴x) + (目标y - 猴y) * (目标y - 猴y)
				);
				if (有上一目标距离)
				{
					总奖励 += 0.3 * (上一目标距离 - 目标距离);
				}
				double 距离 = sqrt((橙x - 猴x) * (橙x - 猴x) + (橙y - 猴y) * (橙y - 猴y));
				if (距离 <= 接住半径)
				{
					得分++;
					总奖励 += 1.0;
				}
				else
				{
					// 平滑惩罚：距离越远扣得越多，避免所有候选都被截断成同一个分数
					总奖励 -= 距离 / 5.0;
				}

				// 补记“接住/落地这一瞬间”的最后一帧：每 8 步采样会漏掉它
				if (轨迹 != NULL && 轨迹->文件 != NULL)
				{
					fprintf(
						轨迹->文件,
						"%.6f,%.6f,%.6f,%.6f,%.6f,%u,%.6f,%.6f,%.6f,%u\n",
						时间,
						猴x,
						猴y,
						朝向x,
						朝向y,
						橙,
						橙x,
						橙y,
						橙z,
						得分
					);
				}
			}
		}
	}

	if (得分输出 != NULL)
	{
		*得分输出 = 得分;
	}
	return 总奖励;
}

#define 每局评估次数 1

static double 评估参数(神经网络_t* 网络, const double* 参数, unsigned int 种子基数)
{
	memcpy(神经网络_参数池(网络), 参数, 神经网络_参数个数(网络) * sizeof(double));
	double 总分 = 0;
	for (unsigned int 局 = 0; 局 < 每局评估次数; 局++)
	{
		总分 += 跑一局(网络, 种子基数 + 局 * 7919u, NULL, NULL, NULL, NULL, NULL);
	}
	return 总分 / (double)每局评估次数;
}

// 进化策略：镜像采样 + 沿“表现更好”的方向更新；这里是直接对着真实奖励微调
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
	puts("开始进化微调");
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
		if (代 % 25 == 0 || 代 == 1 || 代 == 代数)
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

static void 评估接住(神经网络_t* 网络, const char* 名称, unsigned int 局数)
{
	double 总奖励 = 0;
	unsigned int 总接住 = 0;
	for (unsigned int 局 = 0; 局 < 局数; 局++)
	{
		unsigned int 本局 = 0;
		总奖励 += 跑一局(网络, 900000u + 局 * 37u, NULL, NULL, &本局, NULL, NULL);
		总接住 += 本局;
	}
	printf("%s：%u 局平均接住 %.2f / %u，平均奖励 %.3f\n",
		名称, 局数, (double)总接住 / (double)局数, 橙子数, 总奖励 / (double)局数);
}

int main(int argc, char** argv)
{
	char 克隆日志路径[4096];
	char 训练日志路径[4096];
	char 轨迹路径[4096];
	char 场景路径[4096];
	char 模型路径[4096];
	char 权重路径[4096];
	char 输出目录[4096];
	char 显示路径[4096];

	unsigned int 代数 = 300;
	if (argc > 1)
	{
		long 命令行代数 = strtol(argv[1], NULL, 10);
		if (命令行代数 > 0)
		{
			代数 = (unsigned int)命令行代数;
		}
	}
	if (argc > 2 && strcmp(argv[2], "teacher") == 0)
	{
		示教模式 = true;
	}

	puts("==================================================");
	puts(" 示例 07：第一人称视角下的猴子接橙子（3D）");
	puts("==================================================");

	// 上下文窗口（4 帧 x 3 观测量 + 2 维上一步动作）-> 24 tanh -> 2 tanh
	向量算子_t* 隐藏矩阵 = 向量算子_新建_矩阵(观测维数, 隐藏单元数, true);
	向量算子_t* 隐藏激励 = 向量算子_新建_激励(tanh激励函数, 隐藏单元数, NULL);
	向量算子_t* 输出矩阵 = 向量算子_新建_矩阵(隐藏单元数, 动作维数, true);
	向量算子_t* 输出激励 = 向量算子_新建_激励(tanh激励函数, 动作维数, NULL);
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
	// 随机初始化：一开始就有一批会动的策略，进化才有可比较的差异
	神经网络_随机初始化(网络, 2029, 1.0);
	// 输出层加一点向前的偏置：任务大体上需要先朝橙子跑，再从正负两侧微调
	{
		double* 输出参数 = 向量算子_矩阵参数(输出矩阵);
		输出参数[1 * (隐藏单元数 + 1) + 隐藏单元数] = 0.5;
	}

	printf("策略网络：%u -> %u tanh -> %u tanh，可训练参数 %u\n",
		观测维数, 隐藏单元数, 动作维数, 神经网络_参数个数(网络));
	printf("每局 %u 个橙子，物理步长 1/120 s，每 %u 步决策一次\n\n", 橙子数, 决策间隔);

	if (!准备子输出目录(输出目录, sizeof(输出目录), 项目名)
		|| !拼接路径(克隆日志路径, sizeof(克隆日志路径), 输出目录, "imitation.csv")
		|| !拼接路径(训练日志路径, sizeof(训练日志路径), 输出目录, "train.csv")
		|| !拼接路径(轨迹路径, sizeof(轨迹路径), 输出目录, "trajectory.csv")
		|| !拼接路径(场景路径, sizeof(场景路径), 输出目录, "scene.csv")
		|| !拼接路径(模型路径, sizeof(模型路径), 输出目录, "model.bin")
		|| !拼接路径(权重路径, sizeof(权重路径), 输出目录, "weights.txt"))
	{
		puts("输出路径准备失败");
		销毁神经网络(网络);
		return 1;
	}

	// 不用老师：22 维上下文 + 接住结算奖励，直接 ES
	评估接住(网络, "初始策略", 10);
	训练策略(网络, 300, 24, 0.05, 0.05, 2028, 训练日志路径);
	评估接住(网络, "ES 后的策略", 10);

	// 演示视频用最终策略录制
	示教模式 = false;
	FILE* 轨迹文件 = fopen(轨迹路径, "w");
	if (轨迹文件 == NULL)
	{
		puts("轨迹文件创建失败");
		销毁神经网络(网络);
		return 1;
	}
	fprintf(轨迹文件, "t,monkey_x,monkey_y,heading_x,heading_y,orange_index,orange_x,orange_y,orange_z,score\n");
	轨迹记录_t 轨迹 = { 轨迹文件, 0.0 };
	场景信息_t 场景 = { 12.0, 0.0 };
	unsigned int 演示得分 = 0;
	跑一局(网络, 424242u, &轨迹, &场景, &演示得分, NULL, NULL);
	fclose(轨迹文件);
	示教模式 = false;

	FILE* 场景文件 = fopen(场景路径, "w");
	if (场景文件 != NULL)
	{
		fprintf(场景文件, "platform_x,%.10g\n", 场景.平台x);
		fprintf(场景文件, "platform_y,%.10g\n", 场景.平台y);
		fprintf(场景文件, "platform_height,%.10g\n", 平台高);
		fprintf(场景文件, "hand_height,%.10g\n", 手高度);
		fprintf(场景文件, "orange_radius,%.10g\n", 橙子半径);
		fprintf(场景文件, "catch_height,%.10g\n", 接住高度);
		fprintf(场景文件, "catch_radius,%.10g\n", 接住半径);
		fprintf(场景文件, "total_oranges,%u\n", 橙子数);
		fclose(场景文件);
	}

	printf("\n录制的演示局接住 %u / %u\n", 演示得分, 橙子数);
	评估接住(网络, "最终策略（10 局）", 10);

	写入到txt文件(网络, 权重路径);
	if (!写入到bin文件(网络, 模型路径))
	{
		puts("二进制模型写出失败");
	}
	printf("输出目录：%s\n", 路径转UTF8(输出目录, 显示路径, sizeof(显示路径)));

	销毁神经网络(网络);
	return 0;
}
