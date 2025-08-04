#ifndef _CUDA_UTIL_CUH
#define _CUDA_UTIL_CUH

#include <assert.h>
#include <cstddef>
#include <cstdlib>
#include <cuComplex.h>
#include <cuda_runtime.h>
#include <cuda_runtime_api.h>
#include <cufft.h>
#include <device_launch_parameters.h>
#include <stdio.h>

// ==================== BLOCK SIZE 全局唯一配置 ====================

// 全部 block size 宏集中到这里，全项目只用这一组！
#ifndef BLOCKX
#define BLOCKX 16
#endif

#ifndef BLOCKY
#define BLOCKY 8
#endif

#ifndef BLOCKZ3D
#define BLOCKZ3D 8
#endif

#ifndef BLOCKX1D
#define BLOCKX1D BLOCKX
#endif

#ifndef BLOCKX2D
#define BLOCKX2D BLOCKX
#endif

#ifndef BLOCKY2D
#define BLOCKY2D BLOCKY
#endif

#ifndef BLOCKX3D
#define BLOCKX3D BLOCKX
#endif

#ifndef BLOCKY3D
#define BLOCKY3D BLOCKY
#endif

#ifndef BLOCKMAX
#define BLOCKMAX 1024
#endif

// 编译期安全检查：确保 block size 不超过 CUDA 硬件上限
#if BLOCKX * BLOCKY * BLOCKZ3D > 1024
#error "BLOCK size exceeds the CUDA 1024-thread per block hardware limit!"
#endif

// =================== CUDA 错误检查宏 ===================
#define CUDACHECK(cmd)                                              \
  do                                                                \
  {                                                                 \
    cudaError_t e = cmd;                                            \
    if (e != cudaSuccess)                                           \
    {                                                               \
      printf("Failed: Cuda error %s:%d '%s'\n", __FILE__, __LINE__, \
             cudaGetErrorString(e));                                \
      exit(EXIT_FAILURE);                                           \
    }                                                               \
  } while (0)

#define CUFFTCHECK(cmd)                                                \
  do                                                                   \
  {                                                                    \
    cufftResult_t e = cmd;                                             \
    if (e != CUFFT_SUCCESS)                                            \
    {                                                                  \
      printf("Failed: CuFFT error %s:%d %d\n", __FILE__, __LINE__, e); \
      exit(EXIT_FAILURE);                                              \
    }                                                                  \
  } while (0)

// =================== 公共函数声明 ===================
size_t QueryAvailGpuRam(size_t gpu_id);

size_t EstimateGpuBatch_CC(size_t gpu_id,
                           size_t vec_size,
                           int fft_len,
                           int nspec,
                           cufftType type,
                           size_t fixed_ram);

size_t EstimateFreqBatchSize(
    int gpu_id,
    size_t num_trace,
    size_t npts_ncf,
    size_t nfreq,
    size_t gpu_task_num,
    float safety_factor);

void DimCompute(dim3 *, dim3 *, size_t, size_t);
void DimCompute1D(dim3 *pdimgrd, dim3 *pdimblk, size_t width);
void DimCompute2D(dim3 *, dim3 *, size_t, size_t);
void DimCompute3D(dim3 *pdimgrd, dim3 *pdimblk, size_t width, size_t height, size_t depth);

void CufftPlanAlloc(cufftHandle *, int, int *, int *, int, int, int *, int, int,
                    cufftType, int);
void GpuMalloc(void **, size_t);
void GpuCalloc(void **, size_t);
void GpuFree(void **);

#endif // _CUDA_UTIL_CUH
