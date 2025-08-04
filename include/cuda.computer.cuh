#ifndef CUDA_COMPUTER_CUH_
#define CUDA_COMPUTER_CUH_

/* ---------------------------------------------------------------------------
 * 依赖说明
 *  - TaskMeta  : 在 loader.h 中定义，用于描述一次互相关计算任务的全部元信息
 *  - complex   : 复数数据类型（此处沿用您工程里已有的 complex.h / cuComplex）
 * ------------------------------------------------------------------------- */
#include "loader.h"       // TaskMeta
#include "complex.h"      // complex
#include "cuda.util.cuh"  // CUDACHECK, GpuMalloc 等
#include <cuda_runtime.h> // cudaError_t 等（若外部已全局包含，这里仍安全）

#ifdef __cplusplus
extern "C"
{
#endif

    /** -------------------------------------------------------------------------
     * @brief   在指定 GPU 上执行互相关 + PWS / TF-PWS 计算
     *
     * @param gpu_id       CUDA 设备编号（例如 0）
     * @param t            Loader 填充好的任务元信息（只读）
     * @param src_buffer   Host-pinned 内存：所有源道 SEGSPEC 频谱数据
     * @param sta_buffer   Host-pinned 内存：所有台站道 SEGSPEC 频谱数据
     *
     * @return             0  成功
     *                    <0  失败，详见实现中的返回码
     * ------------------------------------------------------------------------*/
    int computer_run(int gpu_id,
                     const TaskMeta *t,
                     complex *src_buffer,
                     complex *sta_buffer);

#ifdef __cplusplus
} // extern "C"
#endif

#endif /* CUDA_COMPUTER_CUH_ */
