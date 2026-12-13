# -*- coding: utf-8 -*-
# 把 07 改成：3 帧完整历史 + 当前速度（22 维），去掉教师，直接 ES。
p = r"sc/main/07_monkey_orange_3d/main.c"
s = open(p, encoding="utf-8").read()


def span(start, end, new):
	global s
	a = s.index(start)
	b = s.index(end, a) + len(end)
	s = s[:a] + new + s[b:]


s = s.replace(
	"#define 上下文帧数 4\n#define 动作维数 2\n#define 观测维数 (上下文帧数 * 3 + 动作维数)",
	"#define 上下文帧数 3\n#define 动作维数 2\n#define 观测维数 (上下文帧数 * 6 + 4)",
)

span(
	"// 决策系统的上下文窗口",
	"double 上一步动作[动作维数] = { 0, 0 };",
	"""// 决策上下文：最近 3 帧 [theta,phi,R,速度,fn,fr] + 当前 [theta,phi,R,速度]
		double 上下文[上下文帧数][6];
		memset(上下文, 0, sizeof(上下文));""",
)

span(
	"// 上下文窗口：最近 上下文帧数 帧 [theta, phi, R]",
	"观测[上下文帧数 * 3 + 1] = 上一步动作[1];",
	"""// 当前帧与速度大小；历史帧里还带着当时执行的动作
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
				观测[上下文帧数 * 6 + 3] = 归一速度;""",
)

span(
	"double 教师动作[动作维数];",
	"上一步动作[1] = 动作[1];",
	"""// 不用老师：直接由网络根据上下文窗口决策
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
				上下文[上下文帧数 - 1][5] = 动作[1];""",
)

a = s.rindex("\tif (示教模式)\n")
b = s.index("\t// 演示视频", a)
s = s[:a] + """	// 不用老师：22 维上下文 + 接住结算奖励，直接 ES
	评估接住(网络, "初始策略", 10);
	训练策略(网络, 100, 24, 0.05, 0.05, 2028, 训练日志路径);
	评估接住(网络, "ES 后的策略", 10);

""" + s[b:]

s = s.replace(
	"// 演示视频用示教控制器录制\n\t示教模式 = true;",
	"// 演示视频用最终策略录制\n\t示教模式 = false;",
)

open(p, "w", encoding="utf-8", newline="\n").write(s)
print("ok")
