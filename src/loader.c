/*
 *  loader.c  —— 读取文件列表 → 匹配 → 读频谱 → 生成所有任务元数据
 *
 *  依赖头文件：
 *    loader.h          (包含 TaskMeta 定义)
 *    gen_pair.h        (FilePair / find_matching_files)
 *    read_segspec.h    (read_spechead / parallel_read_segspec)
 *    gen_ncf_path.h    (GenAllXCPaths / CreateDir)
 *    cuda.util.cuh     (CpuMalloc / CpuFree)
 *    cuda.pws_util.cuh (ThreadPoolRead)
 *    util.h            (MAXLINE 宏)
 */

#include "loader.h"
#include "complex.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "read_segspec.h"
#include "gen_ncf_path.h"

// 获取系统可用内存，单位：字节
size_t get_available_mem()
{
    FILE *fp = fopen("/proc/meminfo", "r");
    if (!fp)
        return 0;
    char line[256];
    size_t avail = 0;
    while (fgets(line, sizeof(line), fp))
    {
        if (strncmp(line, "MemAvailable:", 13) == 0)
        {
            sscanf(line + 13, "%zu", &avail);
            avail *= 1024; // kB 转为字节
            break;
        }
    }
    fclose(fp);
    return avail;
}

/* ── 内部辅助 ───────────────────────────────────────────── */
static void reset_meta(TaskMeta *m)
{
    if (!m)
        return;
    memset(m, 0, sizeof(*m));
}

/* 统一释放 loader 暂存资源 */
static void cleanup(TaskMeta *meta,
                    complex **src_buf,
                    complex **sta_buf)
{
    /* CpuFree(void**) 本身已：
       1) 对 NULL 安全（传 NULL 什么也不会做）
       2) 在成功释放后把 *ptr 置 NULL
       因此直接调用即可，无须再写 if 判空 + 手动 *ptr = NULL */
    CpuFree((void **)src_buf);
    CpuFree((void **)sta_buf);

    if (meta)
    {
        /* free(NULL) 也是 no-op，可直接调用 */
        free(meta->pairs);
        /* 其余字段归零，pairs 指针也会再次被设 NULL */
        reset_meta(meta);
    }
}

/* ── 核心 API ───────────────────────────────────────────── */
int loader_run(const char *src_list,
               const char *sta_list,
               const char *ncf_dir,
               float cc_len,
               int cpu_threads,
               int group_size,
               TaskMeta *meta,
               complex **src_buf,
               complex **sta_buf)
{
    if (!src_list || !sta_list || !ncf_dir ||
        !meta || !src_buf || !sta_buf)
    {
        fprintf(stderr, "[loader] NULL argument(s)\n");
        return -1;
    }
    reset_meta(meta);
    *src_buf = *sta_buf = NULL;

    /* 1️⃣ 配对文件列表 */
    find_matching_files(src_list, sta_list,
                        &meta->pairs, &meta->pair_count);

    if (meta->pair_count == 0)
    {
        fprintf(stderr, "[loader] No matched file pairs\n");
        /* 如果前面已经给 src/sta_buf 分配过内存，别忘了回收：*/
        cleanup(meta, src_buf, sta_buf); // ← 统一释放，防泄漏
        return -2;
    }

    /* 2️⃣ 读取第一条频谱头 */
    if (read_spechead(meta->pairs[0].source_path, &meta->src_spec) ||
        read_spechead(meta->pairs[0].station_path, &meta->sta_spec))
    {
        fprintf(stderr, "[loader] read_spechead failed\n");
        cleanup(meta, src_buf, sta_buf);
        return -3;
    }

    /* 3️⃣ 计算尺寸常量 */
    meta->nstep = meta->src_spec.nstep;
    meta->nspec = meta->src_spec.nspec;
    meta->dt = meta->src_spec.dt;

    meta->half_npts_out = (int)floorf(cc_len / meta->dt);
    meta->output_len = meta->half_npts_out * 2 + 1;
    meta->fft_len = 2 * ((int)meta->nspec - 1);

    meta->vec_count = meta->nstep * meta->nspec;
    meta->vec_size = meta->vec_count * sizeof(complex);

    meta->ngroups = (meta->pair_count + group_size - 1) / group_size;

    /* 4️⃣ 分配 pinned host 缓冲区 */
    // —— 计算所需内存
    size_t required_mem = (size_t)meta->pair_count * meta->vec_size * 2; // src_buf + sta_buf
    size_t available_mem = get_available_mem();

    // —— 提前判够不够
    if (required_mem > available_mem)
    {
        fprintf(stderr, "[loader] Not enough memory: need %zu bytes, available %zu bytes\n",
                required_mem, available_mem);
        cleanup(meta, src_buf, sta_buf);
        return -5;
    }
    CpuMalloc((void **)src_buf, meta->pair_count * meta->vec_size);
    CpuMalloc((void **)sta_buf, meta->pair_count * meta->vec_size);
    // check buffer
    if (!*src_buf || !*sta_buf)
    {
        fprintf(stderr, "[loader] CpuMalloc failed\n");
        cleanup(meta, src_buf, sta_buf);
        return -4;
    }

    /* 5️⃣ 并行读取全部频谱 */
    ThreadPoolRead *pool = create_threadpool_read(cpu_threads);
    parallel_read_segspec(pool,
                          meta->pair_count,
                          meta->pairs,
                          *src_buf,
                          *sta_buf,
                          meta->vec_size,
                          cpu_threads);
    destroy_threadpool_read(pool);

    /* 6️⃣ 构造互相关 SAC 头 */
    SacheadProcess(&meta->ncf_head,
                   &meta->src_spec,
                   &meta->sta_spec,
                   cc_len);

    /* 7️⃣ 生成输出路径并确保目录存在 */
    char linear_dir[MAXLINE], pws_dir[MAXLINE], tfpws_dir[MAXLINE];
    GenAllXCPaths(
        ncf_dir,
        meta->pairs[0].source_path,
        meta->pairs[0].station_path,
        linear_dir, sizeof(linear_dir),
        pws_dir, sizeof(pws_dir),
        tfpws_dir, sizeof(tfpws_dir),
        meta->linear_path, sizeof(meta->linear_path),
        meta->pws_path, sizeof(meta->pws_path),
        meta->tfpws_path, sizeof(meta->tfpws_path));

    CreateDir(linear_dir);
    CreateDir(pws_dir);
    CreateDir(tfpws_dir);

    return 0; /* 一切正常 */
}

/* ── 统一释放 ───────────────────────────────────────────── */
void loader_free(TaskMeta *meta,
                 complex **src_buf,
                 complex **sta_buf)
{
    cleanup(meta, src_buf, sta_buf);
}
