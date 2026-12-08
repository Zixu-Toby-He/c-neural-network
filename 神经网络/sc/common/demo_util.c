#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#include <direct.h>
#include <windows.h>
#define 路径分隔符 '\\'
#else
#include <limits.h>
#include <sys/stat.h>
#include <unistd.h>
#define 路径分隔符 '/'
#endif

#include "demo_util.h"

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

bool 获取程序目录(char* 缓冲, size_t 缓冲长度)
{
	if (缓冲 == NULL || 缓冲长度 == 0)
	{
		return false;
	}

#ifdef _WIN32
	DWORD 长度 = GetModuleFileNameA(NULL, 缓冲, (DWORD)缓冲长度);
	if (长度 == 0 || 长度 >= 缓冲长度)
	{
		return false;
	}
	缓冲[长度] = '\0';
#else
	ssize_t 长度 = readlink("/proc/self/exe", 缓冲, 缓冲长度 - 1);
	if (长度 <= 0 || (size_t)长度 >= 缓冲长度)
	{
		return false;
	}
	缓冲[长度] = '\0';
#endif

	// 去掉最后的文件名，只保留目录部分
	char* 最后斜杠     = strrchr(缓冲, '/');
	char* 最后反斜杠   = strrchr(缓冲, '\\');
	char* 最后分隔符   = 最后斜杠;
	if (最后反斜杠 != NULL && (最后分隔符 == NULL || 最后反斜杠 > 最后分隔符))
	{
		最后分隔符 = 最后反斜杠;
	}
	if (最后分隔符 == NULL)
	{
		return false;
	}
	*最后分隔符 = '\0';
	return true;
}

bool 拼接路径(char* 缓冲, size_t 缓冲长度, const char* 目录, const char* 名称)
{
	if (缓冲 == NULL || 缓冲长度 == 0 || 目录 == NULL || 名称 == NULL)
	{
		return false;
	}
	int 写入 = snprintf(缓冲, 缓冲长度, "%s%c%s", 目录, 路径分隔符, 名称);
	return 写入 >= 0 && (size_t)写入 < 缓冲长度;
}

bool 程序目录文件路径(char* 缓冲, size_t 缓冲长度, const char* 名称)
{
	char 目录[PATH_MAX];
	if (!获取程序目录(目录, sizeof(目录)))
	{
		return false;
	}
	return 拼接路径(缓冲, 缓冲长度, 目录, 名称);
}

bool 准备输出目录(char* 缓冲, size_t 缓冲长度)
{
	char 目录[PATH_MAX];
	if (!获取程序目录(目录, sizeof(目录)))
	{
		return false;
	}
	if (!拼接路径(缓冲, 缓冲长度, 目录, "output"))
	{
		return false;
	}

#ifdef _WIN32
	_mkdir(缓冲);
#else
	mkdir(缓冲, 0755);
#endif
	return true;
}

bool 准备子输出目录(char* 缓冲, size_t 缓冲长度, const char* 子目录名)
{
	char 根目录[PATH_MAX];
	if (!准备输出目录(根目录, sizeof(根目录)))
	{
		return false;
	}
	if (!拼接路径(缓冲, 缓冲长度, 根目录, 子目录名))
	{
		return false;
	}

#ifdef _WIN32
	_mkdir(缓冲);
#else
	mkdir(缓冲, 0755);
#endif
	return true;
}

bool 输出文件路径(char* 缓冲, size_t 缓冲长度, const char* 名称)
{
	char 目录[PATH_MAX];
	if (!准备输出目录(目录, sizeof(目录)))
	{
		return false;
	}
	return 拼接路径(缓冲, 缓冲长度, 目录, 名称);
}

const char* 路径转UTF8(const char* 路径, char* 缓冲, size_t 缓冲长度)
{
#ifdef _WIN32
	if (路径 == NULL || 缓冲 == NULL || 缓冲长度 == 0)
	{
		return 路径;
	}

	// GetModuleFileNameA 返回的是系统 ANSI（中文 Windows 上是 GBK）编码，
	// 直接放进 UTF-8 输出会变成乱码，这里做一次 ANSI -> UTF-8 转换。
	int 宽字符数 = MultiByteToWideChar(CP_ACP, 0, 路径, -1, NULL, 0);
	if (宽字符数 <= 0)
	{
		return 路径;
	}
	wchar_t* 宽字符串 = (wchar_t*)malloc((size_t)宽字符数 * sizeof(wchar_t));
	if (宽字符串 == NULL)
	{
		return 路径;
	}
	if (MultiByteToWideChar(CP_ACP, 0, 路径, -1, 宽字符串, 宽字符数) <= 0)
	{
		free(宽字符串);
		return 路径;
	}

	int 字节数 = WideCharToMultiByte(CP_UTF8, 0, 宽字符串, -1, NULL, 0, NULL, NULL);
	if (字节数 <= 0 || (size_t)字节数 > 缓冲长度)
	{
		free(宽字符串);
		return 路径;
	}
	WideCharToMultiByte(CP_UTF8, 0, 宽字符串, -1, 缓冲, 字节数, NULL, NULL);
	free(宽字符串);
	return 缓冲;
#else
	(void)缓冲;
	(void)缓冲长度;
	return 路径;
#endif
}
