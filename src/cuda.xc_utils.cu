#include "cuda.xc_utils.cuh"
#include <stdio.h>

__global__ void complexMul2DInplaceKernel(
    cuComplex *src_vec, // 输入、输出（in-place）
    const cuComplex *sta_vec,
    size_t spitch, // 行长度
    size_t width, size_t height)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height)
    {
        size_t idx = row * spitch + col;

        cuComplex src_conj_value = make_cuComplex(src_vec[idx].x, -src_vec[idx].y);
        cuComplex sta_value = sta_vec[idx];

        // 直接写回 src_vec
        src_vec[idx] = cuCmulf(src_conj_value, sta_value);
        // let all zero
        // src_vec[idx].x = 0;
        // src_vec[idx].y = 0;
    }
}

__global__ void generateSignVector(int *sgn_vec, size_t nspec)
{
    size_t k = blockIdx.x * blockDim.x + threadIdx.x;
    if (k >= nspec)
        return; // 越界保护

    sgn_vec[k] = (k == 0) ? 0 : ((k & 1) ? -1 : 1); // 只写一次
}

__global__ void applyPhaseShiftKernel(cuComplex *ncf_vec, int *sgn_vec, size_t spitch, size_t width, size_t height)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    if (col < width && row < height)
    {
        size_t idx = row * spitch + col;
        int sign = sgn_vec[col]; // 使用一维向量
        ncf_vec[idx].x *= sign;
        ncf_vec[idx].y *= sign;
    }
}

// sum2dKernel is used to sum the 2D array of float, not used in the current version
__global__ void sum2DKernel(float *d_finalccvec, int dpitch, float *d_segncfvec,
                            int spitch, size_t width, size_t height,
                            int nstep)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;

    if (col < width && row < height)
    {
        int sidx = row * spitch + col;
        int didx = row * dpitch + col;
        d_finalccvec[didx] += (d_segncfvec[sidx] / nstep);
    }
}

/**
 * grid  (gx, gy) = ( ceil(nspec / blockDim.x), current_batch )
 * block (bx, by) = ( blockDim.x          , 1 )
 *
 * 输入  src : (B * nstep) * nspec
 * 输出  dst : B * nspec
 */
__global__ void csumReduceKernel(const cuComplex *__restrict__ src,
                                 cuComplex *__restrict__ dst,
                                 int nspec,
                                 int nstep)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x;
    int b = blockIdx.y;
    if (k >= nspec)
        return;

    cuComplex sum = make_cuComplex(0.f, 0.f);
    const cuComplex *row = src + ((size_t)b * nstep) * nspec + k;

#pragma unroll 12 // nstep = 12，如果以后改大小再同步修改
    for (int s = 0; s < nstep; ++s)
        sum = cuCaddf(sum, row[s * (size_t)nspec]);

    float invS = 1.0f / (float)nstep;
    sum.x *= invS;
    sum.y *= invS;
    dst[(size_t)b * nspec + k] = sum;
}

__global__ void reduceGroups(const float *__restrict__ gbuf,
                             float *__restrict__ dst,
                             const int *group_sizes, // 新增参数
                             int ngroups,
                             int output_len)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. output_len‑1
    if (k >= output_len)
        return;

    float sum = 0.f;

    // 先累加
    for (int g = 0; g < ngroups; ++g)
        sum += gbuf[g * (size_t)output_len + k];

    // 求真实有效的pair总数（注意最后一组）
    int total = 0;
    for (int g = 0; g < ngroups; ++g)
        total += group_sizes[g];

    if (total > 0)
        dst[k] = sum / (float)total;
    else
        dst[k] = 0.f;
}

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
                                        size_t abs_start_idx)
{
    int k = blockIdx.x * blockDim.x + threadIdx.x; // 0 .. output_len‑1
    int i = blockIdx.y;                            // 0 .. cur_batch‑1
    if (k >= output_len)
        return;

    size_t abs_i = abs_start_idx + i; // 该条 NCF 的全局序号
    size_t g = abs_i / default_gsize; // 它属于第 g 组

    const float val = src_centers[i * (size_t)src_pitch + k];
    atomicAdd(&gbuf[g * output_len + k], val);
}

__global__ void InvNormalize2DKernel(float *d_segdata, size_t pitch,
                                     size_t width, size_t height, float dt)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = blockIdx.y * blockDim.y + threadIdx.y;
    double weight = 1.0 / (width * dt);
    if (row < height && col < width)
    {
        size_t idx = row * pitch + col;
        d_segdata[idx] *= weight;
    }
}

__global__ void cudaMean(cufftComplex *hilbert_complex, cufftComplex *mean, size_t num_trace, size_t nfft)
{
    size_t col = blockIdx.x * blockDim.x + threadIdx.x;

    if (col < nfft)
    {
        float sum_real = 0.0f, sum_img = 0.0f;
        // 计算当前时间点上所有信号的实部总和
        for (size_t j = 0; j < num_trace; ++j)
        {
            sum_real += hilbert_complex[j * nfft + col].x;
            sum_img += hilbert_complex[j * nfft + col].y;
        }
        // // 计算平均值
        mean[col].x = sum_real / num_trace;
        mean[col].y = sum_img / num_trace;
    }
}

__global__ void cudaNormalizeComplex(cufftComplex *hilbert_complex, size_t data_num, size_t nfft)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x; // 一维索引
    if (idx < data_num)
    {
        float real = hilbert_complex[idx].x / nfft;
        float imag = hilbert_complex[idx].y / nfft;

        float modulus = sqrtf(real * real + imag * imag);
        modulus = (modulus > 1e-7f) ? modulus : 1e-7f;
        hilbert_complex[idx].x = real / modulus;
        hilbert_complex[idx].y = imag / modulus;
    }
}

__global__ void cudaMultiply(float *linear_stack, cuComplex *weight, float *pws_stack, size_t nfft)
{
    size_t idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < nfft)
    {
        float weight_value = sqrtf(weight[idx].x * weight[idx].x + weight[idx].y * weight[idx].y);
        pws_stack[idx] = linear_stack[idx] * weight_value;
    }
}