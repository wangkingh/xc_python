#ifndef LOADER_H
#define LOADER_H
#include <stddef.h>
#include "gen_pair.h"
#include "gen_ncf_path.h"
#include "segspec.h"
#include "complex.h"
#include "arguproc.h"
#include "util.h"
#include "sac.h"

/* ---- 计算任务的只读“元信息” ---- */
typedef struct
{
    /* 任务数据 */
    FilePair *pairs;
    size_t pair_count;
    SEGSPEC src_spec;
    SEGSPEC sta_spec;
    SACHEAD ncf_head;

    /* ↪︎ 输出文件（loader 生成） */
    char linear_path[2 * MAXLINE];
    char pws_path[2 * MAXLINE];
    char tfpws_path[2 * MAXLINE];

    /* ↪︎ 互相关尺寸常量（loader 计算） */
    size_t nstep; /* == src_spec.nstep            */
    size_t nspec; /* == src_spec.nspec            */
    float dt;

    int half_npts_out;
    int output_len; /* 2*half_npts_out+1            */
    int fft_len;    /* 2*(nspec-1)                  */

    size_t vec_count; /* nstep*nspec                  */
    size_t vec_size;  /* vec_count*sizeof(cuComplex)  */

    size_t ngroups; /* (pair_count+group-1)/group   */
} TaskMeta;

/*
 * loader_run  —  读取两个文件列表并准备计算所需数据
 *
 * @src_list      源文件列表
 * @sta_list      台站文件列表
 * @cc_len        互相关窗口 (s)  -- 仅用于构造 ncf_head
 * @cpu_threads   读盘线程数
 * @meta          输出: 任务元信息 (内部 malloc 的 pairs，调用者 free)
 * @src_buf       输出: Host-pinned 源频谱数据，大小 = meta->pair_count * nstep*nspec
 * @sta_buf       输出: Host-pinned 台频谱数据，同上
 *
 * return 0 on success, <0 on failure
 */
int loader_run(const char *src_list,
               const char *sta_list,
               const char *ncf_dir, /* 写路径根目录 */
               float cc_len,
               int cpu_threads,
               int group_size, /* e.g. DEFAULT_GROUP_SIZE */
               TaskMeta *meta,
               complex **src_buf,
               complex **sta_buf);

/* 释放 meta->pairs 以及  src_buf / sta_buf */
void loader_free(TaskMeta *meta,
                 complex **src_buf,
                 complex **sta_buf);

#endif
