#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "png_tool.h"

static const unsigned char PNG签名[8] = { 137, 80, 78, 71, 13, 10, 26, 10 };

static uint32_t 读取大端32(const unsigned char* 数据)
{
	return ((uint32_t)数据[0] << 24)
		| ((uint32_t)数据[1] << 16)
		| ((uint32_t)数据[2] << 8)
		| (uint32_t)数据[3];
}

static bool 写入大端32(FILE* 文件, uint32_t 值)
{
	unsigned char 字节[4];
	字节[0] = (unsigned char)(值 >> 24);
	字节[1] = (unsigned char)(值 >> 16);
	字节[2] = (unsigned char)(值 >> 8);
	字节[3] = (unsigned char)值;
	return fwrite(字节, 1, 4, 文件) == 4;
}

static uint32_t crc32更新(uint32_t crc, const unsigned char* 数据, size_t 长度)
{
	for (size_t i = 0; i < 长度; i++)
	{
		crc ^= 数据[i];
		for (int 位 = 0; 位 < 8; 位++)
		{
			if ((crc & 1u) != 0)
			{
				crc = (crc >> 1) ^ 0xEDB88320u;
			}
			else
			{
				crc >>= 1;
			}
		}
	}
	return crc;
}

static uint32_t 计算Adler32(const unsigned char* 数据, size_t 长度)
{
	uint32_t 甲 = 1;
	uint32_t 乙 = 0;
	for (size_t i = 0; i < 长度; i++)
	{
		甲 = (甲 + 数据[i]) % 65521u;
		乙 = (乙 + 甲) % 65521u;
	}
	return (乙 << 16) | 甲;
}

static unsigned char* 读取整个文件(const char* 路径, size_t* 长度)
{
	FILE* 文件 = fopen(路径, "rb");
	if (文件 == NULL)
	{
		return NULL;
	}
	if (fseek(文件, 0, SEEK_END) != 0)
	{
		fclose(文件);
		return NULL;
	}
	long 文件长度 = ftell(文件);
	if (文件长度 <= 0)
	{
		fclose(文件);
		return NULL;
	}
	rewind(文件);
	unsigned char* 缓冲 = (unsigned char*)malloc((size_t)文件长度);
	if (缓冲 == NULL)
	{
		fclose(文件);
		return NULL;
	}
	if (fread(缓冲, 1, (size_t)文件长度, 文件) != (size_t)文件长度)
	{
		free(缓冲);
		fclose(文件);
		return NULL;
	}
	fclose(文件);
	*长度 = (size_t)文件长度;
	return 缓冲;
}

// 只解 zlib 的存储块（BTYPE=00）；返回未滤波的扫描行数据
static unsigned char* 解压存储块(
	const unsigned char* 压缩数据,
	size_t 压缩长度,
	size_t 期望长度,
	size_t* 实际长度
)
{
	if (压缩长度 < 6)
	{
		return NULL;
	}
	// zlib 头：CM 必须是 8，FDICT 必须为 0，整体校验和能被 31 整除
	if ((压缩数据[0] & 0x0Fu) != 8 || (压缩数据[1] & 0x20u) != 0)
	{
		return NULL;
	}
	if ((((unsigned int)压缩数据[0] << 8) | 压缩数据[1]) % 31u != 0)
	{
		return NULL;
	}

	unsigned char* 输出 = (unsigned char*)malloc(期望长度 + 1);
	if (输出 == NULL)
	{
		return NULL;
	}
	size_t 位置 = 2;
	size_t 已写 = 0;
	while (位置 + 5 <= 压缩长度)
	{
		unsigned char 头 = 压缩数据[位置++];
		unsigned int 最终 = 头 & 1u;
		unsigned int 类型 = (头 >> 1) & 3u;
		if (类型 != 0)
		{
			free(输出);
			return NULL;
		}
		unsigned int 块长 = (unsigned int)压缩数据[位置]
			| ((unsigned int)压缩数据[位置 + 1] << 8);
		unsigned int 反码 = (unsigned int)压缩数据[位置 + 2]
			| ((unsigned int)压缩数据[位置 + 3] << 8);
		位置 += 4;
		if (((块长 ^ 0xFFFFu) & 0xFFFFu) != 反码)
		{
			free(输出);
			return NULL;
		}
		if (已写 + 块长 > 期望长度 || 位置 + 块长 > 压缩长度)
		{
			free(输出);
			return NULL;
		}
		memcpy(输出 + 已写, 压缩数据 + 位置, 块长);
		已写 += 块长;
		位置 += 块长;
		if (最终)
		{
			break;
		}
	}
	if (已写 != 期望长度)
	{
		free(输出);
		return NULL;
	}
	*实际长度 = 已写;
	return 输出;
}

unsigned char* 读取PNG(const char* 路径, unsigned int* 宽, unsigned int* 高)
{
	size_t 文件长度 = 0;
	unsigned char* 文件 = 读取整个文件(路径, &文件长度);
	if (文件 == NULL || 文件长度 < 8 + 12)
	{
		free(文件);
		return NULL;
	}
	if (memcmp(文件, PNG签名, 8) != 0)
	{
		free(文件);
		return NULL;
	}

	size_t 位置 = 8;
	unsigned int 宽值 = 0;
	unsigned int 高值 = 0;
	bool 有头部 = false;
	unsigned char* 压缩数据 = (unsigned char*)malloc(文件长度);
	if (压缩数据 == NULL)
	{
		free(文件);
		return NULL;
	}
	size_t 压缩长度 = 0;

	while (位置 + 8 <= 文件长度)
	{
		uint32_t 块长 = 读取大端32(文件 + 位置);
		位置 += 4;
		if (块长 > 文件长度 - 位置 - 4)
		{
			break;
		}
		const unsigned char* 类型 = 文件 + 位置;
		位置 += 4;
		const unsigned char* 块数据 = 文件 + 位置;

		if (memcmp(类型, "IHDR", 4) == 0)
		{
			if (块长 < 13)
			{
				break;
			}
			宽值 = 读取大端32(块数据);
			高值 = 读取大端32(块数据 + 4);
			unsigned int 位深 = 块数据[8];
			unsigned int 颜色类型 = 块数据[9];
			unsigned int 压缩方法 = 块数据[10];
			unsigned int 滤波方法 = 块数据[11];
			unsigned int 隔行 = 块数据[12];
			if (位深 != 8 || 颜色类型 != 0 || 压缩方法 != 0 || 滤波方法 != 0 || 隔行 != 0)
			{
				break;
			}
			if (宽值 == 0 || 高值 == 0 || 宽值 > 100000 || 高值 > 100000)
			{
				break;
			}
			有头部 = true;
		}
		else if (memcmp(类型, "IDAT", 4) == 0)
		{
			if (压缩长度 + 块长 > 文件长度)
			{
				break;
			}
			memcpy(压缩数据 + 压缩长度, 块数据, 块长);
			压缩长度 += 块长;
		}
		else if (memcmp(类型, "IEND", 4) == 0)
		{
			break;
		}

		位置 += 块长 + 4;
	}

	free(文件);
	if (!有头部 || 压缩长度 == 0)
	{
		free(压缩数据);
		return NULL;
	}

	size_t 原始长度 = (size_t)(宽值 + 1) * 高值;
	size_t 解压长度 = 0;
	unsigned char* 原始 = 解压存储块(压缩数据, 压缩长度, 原始长度, &解压长度);
	free(压缩数据);
	if (原始 == NULL)
	{
		return NULL;
	}

	// 本工具写出的图固定使用滤波器 0，这里也只接受滤波器 0
	unsigned char* 像素 = (unsigned char*)malloc((size_t)宽值 * 高值);
	if (像素 == NULL)
	{
		free(原始);
		return NULL;
	}
	for (unsigned int y = 0; y < 高值; y++)
	{
		const unsigned char* 行 = 原始 + (size_t)y * (宽值 + 1);
		if (行[0] != 0)
		{
			free(像素);
			free(原始);
			return NULL;
		}
		memcpy(像素 + (size_t)y * 宽值, 行 + 1, 宽值);
	}
	free(原始);

	*宽 = 宽值;
	*高 = 高值;
	return 像素;
}

static bool 写入块(FILE* 文件, const char 类型[4], const unsigned char* 数据, size_t 长度)
{
	uint32_t crc = crc32更新(0xFFFFFFFFu, (const unsigned char*)类型, 4);
	if (长度 > 0)
	{
		crc = crc32更新(crc, 数据, 长度);
	}
	crc ^= 0xFFFFFFFFu;

	if (!写入大端32(文件, (uint32_t)长度))
	{
		return false;
	}
	if (fwrite(类型, 1, 4, 文件) != 4)
	{
		return false;
	}
	if (长度 > 0 && fwrite(数据, 1, 长度, 文件) != 长度)
	{
		return false;
	}
	return 写入大端32(文件, crc);
}

bool 写出PNG(const char* 路径, const unsigned char* 像素, unsigned int 宽, unsigned int 高)
{
	if (路径 == NULL || 像素 == NULL || 宽 == 0 || 高 == 0 || 宽 > 100000 || 高 > 100000)
	{
		return false;
	}

	size_t 原始长度 = (size_t)(宽 + 1) * 高;
	unsigned char* 原始 = (unsigned char*)malloc(原始长度);
	if (原始 == NULL)
	{
		return false;
	}
	for (unsigned int y = 0; y < 高; y++)
	{
		原始[(size_t)y * (宽 + 1)] = 0;
		memcpy(原始 + (size_t)y * (宽 + 1) + 1, 像素 + (size_t)y * 宽, 宽);
	}

	// zlib 存储块：2 字节头 + 每块 5 字节头 + 数据 + 4 字节 Adler32
	size_t 块数 = (原始长度 + 65534) / 65535;
	if (块数 == 0)
	{
		块数 = 1;
	}
	size_t 压缩上限 = 2 + 原始长度 + 块数 * 5 + 4;
	unsigned char* 压缩 = (unsigned char*)malloc(压缩上限);
	if (压缩 == NULL)
	{
		free(原始);
		return false;
	}

	size_t 压缩长度 = 0;
	压缩[压缩长度++] = 0x78;
	压缩[压缩长度++] = 0x01;
	size_t 偏移 = 0;
	while (偏移 < 原始长度)
	{
		size_t 本块 = 原始长度 - 偏移;
		if (本块 > 65535)
		{
			本块 = 65535;
		}
		bool 最终 = (偏移 + 本块 >= 原始长度);
		压缩[压缩长度++] = 最终 ? 1 : 0;
		压缩[压缩长度++] = (unsigned char)(本块 & 0xFF);
		压缩[压缩长度++] = (unsigned char)((本块 >> 8) & 0xFF);
		unsigned int 反码 = (unsigned int)(~本块) & 0xFFFFu;
		压缩[压缩长度++] = (unsigned char)(反码 & 0xFF);
		压缩[压缩长度++] = (unsigned char)((反码 >> 8) & 0xFF);
		memcpy(压缩 + 压缩长度, 原始 + 偏移, 本块);
		压缩长度 += 本块;
		偏移 += 本块;
	}
	uint32_t adler = 计算Adler32(原始, 原始长度);
	压缩[压缩长度++] = (unsigned char)(adler >> 24);
	压缩[压缩长度++] = (unsigned char)(adler >> 16);
	压缩[压缩长度++] = (unsigned char)(adler >> 8);
	压缩[压缩长度++] = (unsigned char)adler;
	free(原始);

	FILE* 文件 = fopen(路径, "wb");
	if (文件 == NULL)
	{
		free(压缩);
		return false;
	}

	unsigned char 头部[13];
	头部[0] = (unsigned char)(宽 >> 24);
	头部[1] = (unsigned char)(宽 >> 16);
	头部[2] = (unsigned char)(宽 >> 8);
	头部[3] = (unsigned char)宽;
	头部[4] = (unsigned char)(高 >> 24);
	头部[5] = (unsigned char)(高 >> 16);
	头部[6] = (unsigned char)(高 >> 8);
	头部[7] = (unsigned char)高;
	头部[8] = 8;    // 位深
	头部[9] = 0;    // 灰度
	头部[10] = 0;   // 压缩方法
	头部[11] = 0;   // 滤波方法
	头部[12] = 0;   // 非隔行

	bool 成功 = fwrite(PNG签名, 1, 8, 文件) == 8
		&& 写入块(文件, "IHDR", 头部, sizeof(头部))
		&& 写入块(文件, "IDAT", 压缩, 压缩长度)
		&& 写入块(文件, "IEND", NULL, 0);

	free(压缩);
	if (fclose(文件) != 0)
	{
		成功 = false;
	}
	return 成功;
}
