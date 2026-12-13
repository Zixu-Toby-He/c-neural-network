#ifndef __PNG_TOOL_H__
#define __PNG_TOOL_H__

#include <stdbool.h>

/*
 * 一个自包含的最小 PNG 读写器，只服务于示例 05：
 *   - 8 位灰度、非隔行；
 *   - IDAT 使用 zlib 的“存储块”（BTYPE=00），不做 Huffman 压缩；
 *   - 每行滤波器固定为 0（None）。
 *
 * 这样不引入 libpng / zlib 依赖，生成的文件仍是标准 PNG，
 * 任何看图软件和 Pillow 都能正常打开。
 * 如果需要读取任意 PNG，请换成 libpng 之类的完整实现。
 */

unsigned char* 读取PNG(const char* 路径, unsigned int* 宽, unsigned int* 高);
bool           写出PNG(const char* 路径, const unsigned char* 像素, unsigned int 宽, unsigned int 高);

#endif
