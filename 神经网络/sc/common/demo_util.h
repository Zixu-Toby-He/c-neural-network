#ifndef __DEMO_UTIL_H__
#define __DEMO_UTIL_H__

#include <stdbool.h>
#include <stddef.h>

/*
 * 示例程序共用的小工具：定位可执行文件所在目录、拼接路径、准备 output 目录。
 * 这样每个示例只需要关心模型和数据，不用再复制一份平台相关的路径代码。
 */

// 取得可执行文件所在目录（不含末尾分隔符）
bool 获取程序目录(char* 缓冲, size_t 缓冲长度);

// 用当前平台的分隔符拼接 目录/名称
bool 拼接路径(char* 缓冲, size_t 缓冲长度, const char* 目录, const char* 名称);

// 拼接“可执行文件目录/名称”，用于读取 Makefile 复制过来的 resource 文件
bool 程序目录文件路径(char* 缓冲, size_t 缓冲长度, const char* 名称);

// 拼接“可执行文件目录/output”并确保目录存在
bool 准备输出目录(char* 缓冲, size_t 缓冲长度);

// 拼接“可执行文件目录/output/子目录名”并确保目录存在，避免不同示例互相覆盖输出
bool 准备子输出目录(char* 缓冲, size_t 缓冲长度, const char* 子目录名);

// 拼接“可执行文件目录/output/名称”
bool 输出文件路径(char* 缓冲, size_t 缓冲长度, const char* 名称);

// Windows 下把系统 ANSI 编码的路径转成 UTF-8 再打印，避免中文路径在 UTF-8 控制台里乱码。
// 其他平台原样返回。返回 缓冲（转换失败时返回 路径）。
const char* 路径转UTF8(const char* 路径, char* 缓冲, size_t 缓冲长度);

#endif
