#ifndef __FORWARD_H__
#define __FORWARD_H__

// 一般情况下
typedef struct
{
	unsigned int     维度数;
	unsigned int*    维度信息;
}
变量维度信息_t;

typedef struct
{
	unsigned int     自变量节点数;
	变量维度信息_t*  自变量节点;

	unsigned int 因变量节点数;
	变量维度信息_t*  因变量节点;

}
传播_t;



#endif
