#ifndef _CUDA_XC_UTILS_CUH
#define _CUDA_XC_UTILS_CUH

#include "cuda.util.cuh"
#include <cuComplex.h>
#include <cuda_runtime.h>

/**
 * @brief 复共轭乘法（原地覆盖 src_vec），节省显存
 * @param src_vec  输入：源频谱，输出：乘积结果（in-place覆盖）
 * @param sta_vec  输入：台频谱
 * @param spitch   行跨度（同一块 buffer 下每行元素数）
 * @param width    列数（频谱点数）
 * @param height   行数（nstep * batch）
 */
__global__ void complexMul2DInplaceKernel(
    cuComplex *src_vec,
    const cuComplex *sta_vec,
    size_t spitch,
    size_t width,
    size_t height);

__global__ void generateSignVector(int *sgn_vec, size_t width);

__global__ void applyPhaseShiftKernel(cuComplex *result_vec, int *sign_vec, size_t spitch, size_t width, size_t height);

__global__ void sum2DKernel(float *d_finalccvec, int dpitch, float *d_segncfvec,
                            int spitch, size_t width, size_t height, int nstep);

/**
 * @brief   一趟完成 nstep 段频谱的行归约并做平均
 *
 * @param src     输入频谱  (batch * nstep) × nspec
 * @param dst     输出频谱  batch × nspec
 * @param nspec   频率点数 K
 * @param nstep   段数      S  (你的场景下固定 12)
 *
 * 说明：batch 由 gridDim.y 给出；线程块大小由调用端的 blockDim.x 决定。
 */
__global__ void csumReduceKernel(const cuComplex *__restrict__ src,
                                 cuComplex *__restrict__ dst,
                                 int nspec,
                                 int nstep);

/**
 * @brief  把 ngroups 条预叠加波形先各自平均，再做一次线性叠加并取平均
 *
 * @param gbuf         预叠加缓冲，尺寸 = ngroups × output_len
 * @param dst          输出缓冲，尺寸 = output_len
 * @param group_sizes  每组实际pair数，尺寸 = ngroups
 * @param ngroups      组数
 * @param output_len   每条波形采样点数
 *
 * grid  (gx, 1)  = ( ceil(output_len / blockDim.x), 1 )
 * block (bx, 1)  = ( blockDim.x, 1 )
 *
 * 每个线程负责输出波形中的 1 个采样点 k，
 * 在寄存器里累加所有组的该采样点（每组先平均），再除以ngroups写回。
 */
__global__ void reduceGroups(const float *__restrict__ gbuf,
                             float *__restrict__ dst,
                             const int *group_sizes, // 新增参数
                             int ngroups,
                             int output_len);

/**
 * @param src_centers   输入指针（float）
 * @param gbuf          分组累加缓冲 [ngroups , output_len]
 * @param output_len    每条 NCF 需要写入/累加的样点数
 * @param src_pitch     src 中一行（=一条 NCF）在 float 元素上的跨度
 * @param default_gsize 每组默认 pair 数
 * @param abs_start_idx 本批第一条 pair 的全局编号
 */
__global__ void addBatchIntoGroupsPitch(const float *__restrict__ src_centers,
                                        float *__restrict__ gbuf,
                                        int output_len,
                                        int src_pitch,
                                        int default_gsize,
                                        size_t abs_start_idx);

__global__ void InvNormalize2DKernel(float *d_segdata, size_t pitch,
                                     size_t width, size_t height, float dt);

__global__ void cudaMean(cufftComplex *hilbert_complex, cufftComplex *mean, size_t num_trace, size_t nfft);

__global__ void cudaNormalizeComplex(cufftComplex *hilbert_complex, size_t data_num, size_t nfft);

__global__ void cudaMultiply(float *linear_stack, cuComplex *weight, float *pws_stack, size_t nfft);

#endif