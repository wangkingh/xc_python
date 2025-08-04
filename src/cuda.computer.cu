#include "cuda.computer.cuh"
#include "cuda.util.cuh"
#include "loader.h"
#include "util.h" // CpuFree
#include "cuda.xc_utils.cuh"
#include "complex.h"
#include "cuda.stransform.cuh"
#include "sac.h"

#define DEFAULT_GROUP_SIZE 7 // 分组大小，可随时调
#define GPU_TASK_NUM 1       // GPU任务数，通常是GPU数量

int computer_run(int gpu_id,
                 const TaskMeta *t,
                 complex *src_buffer,
                 complex *sta_buffer)
{
    /* ---- 参数快速引用 ---- */
    size_t pair_count = t->pair_count;
    size_t nstep = t->nstep;
    size_t nspec = t->nspec;
    int output_len = t->output_len;
    int fft_len = t->fft_len;
    size_t vec_count = t->vec_count;
    size_t half_npts_output = t->half_npts_out;
    size_t vec_size = t->vec_size;
    size_t ngroups = t->ngroups;
    float dt = t->dt;

    CUDACHECK(cudaSetDevice(gpu_id));

    /* 1. 估算 batch */
    size_t fixed_ram = nspec * sizeof(int) + output_len * sizeof(float) + ngroups * output_len * sizeof(float);

    size_t batch = EstimateGpuBatch_CC(gpu_id, vec_size, fft_len, nspec, CUFFT_C2R, fixed_ram);
    if (batch > pair_count)
        batch = pair_count;
    if (batch == 0)
    {
        fprintf(stderr, "Estimated batch size is 0, please check your GPU memory or parameters.\n");
        return -1;
    }
    printf("batch size: %lu\n", batch);

    /* 2. GPU mallocs … (与主代码相同) */
    cuComplex *d_src_buffer = NULL; // 1,能够储存 batch 个输入的source 虚拟源频谱
    cuComplex *d_sta_buffer = NULL; // 1,能够储存 batch 个输入的station 虚拟接收机频谱
    float *d_ncf_freq_time_buffer = NULL;

    int *d_sgn_vec = NULL;   // 储存相移向量, 保证频域NCF转变到时域后0时刻在序列中心
    cufftHandle plan_inv_cc; // 设置从频率域到时间域的R2C FFT plan,为CrossCorrelation 而设置
    GpuMalloc((void **)&d_src_buffer, batch * vec_size);
    GpuMalloc((void **)&d_sta_buffer, batch * vec_size);
    GpuMalloc((void **)&d_ncf_freq_time_buffer, batch * (fft_len + 2) * sizeof(float));
    CUDACHECK(cudaMemset(d_ncf_freq_time_buffer, 0, batch * (fft_len + 2) * sizeof(float)));

    // 预叠加结果的 host 和 device 内存
    float *d_group_acc = NULL;
    float *d_linear_stack = NULL; // 储存线性叠加结果
    GpuMalloc((void **)&d_group_acc, ngroups * output_len * sizeof(float));
    GpuMalloc((void **)&d_linear_stack, output_len * sizeof(float));
    cudaMemsetAsync(d_group_acc, 0, ngroups * output_len * sizeof(float));
    cudaMemsetAsync(d_linear_stack, 0, output_len * sizeof(float));

    // =================== 创建 FFT 计划 ==========================
    int rank = 1;
    int n_cc[1] = {fft_len};
    int inembed[1] = {(int)nspec};
    int onembed[1] = {fft_len};
    int istride = 1;
    int idist = nspec;
    int ostride = 1;
    int odist = fft_len;
    cufftType type = CUFFT_C2R; // 将频谱相乘之后的结果转化成时间序列
    GpuCalloc((void **)&d_sgn_vec, nspec * sizeof(int));
    CufftPlanAlloc(&plan_inv_cc, rank, n_cc, inembed, istride, idist, onembed, ostride, odist, type, batch);

    /* ---------- 相移向量生成 ---------- */
    dim3 bSgn(256);                           // 256 threads/blk
    dim3 gSgn((nspec + bSgn.x - 1) / bSgn.x); // 1‑D grid
    generateSignVector<<<gSgn, bSgn>>>(d_sgn_vec, nspec);
    CUDACHECK(cudaPeekAtLastError());

    /* 3. for-loop over pairs … */
    size_t start_idx = 0, end_idx = 0, cur_batch = 0;

    /* 1. 乘法 kernel ：nspec × (nstep*batch) */
    dim3 bMul(128); // 128 threads/blk
    dim3 gMul((nspec + bMul.x - 1) / bMul.x, nstep * batch);

    /* 2. csumReduce kernel ：nspec × batch */
    dim3 bSum(128);
    dim3 gSum((nspec + bSum.x - 1) / bSum.x, batch);

    /* 3. 相移 kernel  （与 csumReduce 同尺寸，可直接复用） */
    dim3 bShift = bSum;
    dim3 gShift = gSum;

    /* 4. 归一化 kernel ：fft_len × batch */
    dim3 bNorm(128);
    dim3 gNorm((fft_len + bNorm.x - 1) / bNorm.x, batch);

    /* 5. addBatchIntoGroups kernel ：output_len × batch  */
    const int BLK_ADD = 256;                                // 每线程 1 点，可改 128/512
    dim3 bAdd(BLK_ADD);                                     // (256,1,1)
    dim3 gAdd((output_len + BLK_ADD - 1) / BLK_ADD, batch); // (gx,  batch, 1)

    printf("Start to calculate NCF\n");

    for (size_t pair_index = 0; pair_index < pair_count; pair_index += batch)
    {
        /* ---------- 当前批信息 ---------- */
        start_idx = pair_index;
        end_idx = (pair_index + batch > pair_count) ? pair_count : pair_index + batch;
        cur_batch = end_idx - start_idx;

        /* 最后一批不足时即时调整网格 */
        if (cur_batch != batch)
        {
            gMul.y = nstep * cur_batch;
            gSum.y = cur_batch;
            gShift.y = cur_batch;
            gNorm.y = cur_batch;
            gAdd.y = cur_batch; // ← 加这一行
        }

        /* ---------- H2D 拷贝 ---------- */
        CUDACHECK(cudaMemcpy(d_src_buffer, src_buffer + start_idx * vec_count, cur_batch * vec_size, cudaMemcpyHostToDevice));
        CUDACHECK(cudaMemcpy(d_sta_buffer, sta_buffer + start_idx * vec_count, cur_batch * vec_size, cudaMemcpyHostToDevice));

        /* ---------- 频谱相乘 ---------- */
        complexMul2DInplaceKernel<<<gMul, bMul>>>(
            d_src_buffer, // 输入、输出都用同一块
            d_sta_buffer,
            nspec,            // spitch
            nspec,            // width
            nstep * cur_batch // height
        );
        /* ---------- 一次性 csum + 平均 ---------- */
        csumReduceKernel<<<gSum, bSum>>>(
            d_src_buffer,                        // src  (B*nstep)*K
            (cuComplex *)d_ncf_freq_time_buffer, // dst  B*K
            nspec,                               // K
            nstep);                              // S=12
        CUDACHECK(cudaPeekAtLastError());
        CUDACHECK(cudaDeviceSynchronize());

        /* ---------- 相移 ---------- */
        applyPhaseShiftKernel<<<gShift, bShift>>>((cuComplex *)d_ncf_freq_time_buffer, d_sgn_vec, nspec, nspec, cur_batch);
        CUDACHECK(cudaPeekAtLastError());
        CUDACHECK(cudaDeviceSynchronize());

        /* ---------- 频域 → 时域 ---------- */
        CUFFTCHECK(cufftExecC2R(
            plan_inv_cc,
            (cuComplex *)d_ncf_freq_time_buffer, // 输入（复数指针，前面只写了 batch*(fft_len/2+1) 个复数）
            d_ncf_freq_time_buffer               // 输出（实数指针，长度 batch*fft_len）
            ));

        InvNormalize2DKernel<<<gNorm, bNorm>>>(d_ncf_freq_time_buffer, fft_len, fft_len, cur_batch, dt);

        /* ---------- 将结果写入分组 ---------- */
        float *centers = d_ncf_freq_time_buffer + (nspec - half_npts_output - 1);
        addBatchIntoGroupsPitch<<<gAdd, bAdd>>>(
            centers,     // src_centers
            d_group_acc, // gbuf
            output_len,
            fft_len, // ← 真实 pitch（float 元素）
            DEFAULT_GROUP_SIZE,
            start_idx);
        CUDACHECK(cudaPeekAtLastError());
        CUDACHECK(cudaDeviceSynchronize());
    }

    dim3 bRed(256);
    dim3 gRed((output_len + bRed.x - 1) / bRed.x);
    // 统计每组实际pair数
    int *group_sizes = (int *)malloc(ngroups * sizeof(int));
    for (size_t g = 0; g < ngroups; ++g)
    {
        size_t start = g * DEFAULT_GROUP_SIZE;
        size_t end = (g + 1) * DEFAULT_GROUP_SIZE;
        if (end > pair_count)
            end = pair_count;
        group_sizes[g] = end - start;
    }

    int *d_group_sizes = NULL;
    CUDACHECK(cudaMalloc(&d_group_sizes, ngroups * sizeof(int)));                                     // 正确：int
    CUDACHECK(cudaMemcpy(d_group_sizes, group_sizes, ngroups * sizeof(int), cudaMemcpyHostToDevice)); // 正确：int
    free(group_sizes);
    reduceGroups<<<gRed, bRed>>>(d_group_acc, d_linear_stack, d_group_sizes, ngroups, output_len);
    CUDACHECK(cudaPeekAtLastError());
    CUDACHECK(cudaDeviceSynchronize());

    GpuFree((void **)&d_group_sizes); // 释放 group_sizes 的 GPU 内存
    GpuFree((void **)&d_src_buffer);
    GpuFree((void **)&d_sta_buffer);
    GpuFree((void **)&d_ncf_freq_time_buffer);
    GpuFree((void **)&d_sgn_vec);
    CUFFTCHECK(cufftDestroy(plan_inv_cc));

    // ====================== 线性叠加结果写入文件 ==========================
    float *h_linear_stack = NULL;
    CpuMalloc((void **)&h_linear_stack, output_len * sizeof(float));

    if (!h_linear_stack)
    {
        fprintf(stderr, "Memory allocation failed\n");
        return -1;
    }
    CUDACHECK(cudaMemcpy(h_linear_stack, d_linear_stack, output_len * sizeof(float), cudaMemcpyDeviceToHost));
    write_sac(t->linear_path, t->ncf_head, h_linear_stack);
    CpuFree((void **)&h_linear_stack);

    // =====0 希尔伯特变换，无论是pws还是tf-pws,都需要进行希尔伯特变换将数组变为解析信号========
    cuComplex *
        d_spectrum = NULL; // 输入时间序列对应的频谱,用于希尔伯特变换
    int N = output_len;    // ← 截取后整条栈波形的点数
    int F = N / 2 + 1;     // 调制频率数

    CUDACHECK(cudaMalloc((void **)&d_spectrum, ngroups * N * sizeof(cufftComplex)));
    cufftHandle plan_fwdHilb; // 用于希尔伯特变换的正变换 plan

    CufftPlanAlloc(&plan_fwdHilb,
                   1,         // rank
                   &N,        // n
                   &N,        // inembed
                   1,         // istride
                   N,         // idist
                   &N,        // onembed
                   1,         // ostride
                   N,         // odist
                   CUFFT_R2C, // transform type
                   ngroups);  // batch (= 道数)

    CUFFTCHECK(cufftExecR2C(plan_fwdHilb, (cufftReal *)d_group_acc, (cufftComplex *)d_spectrum));
    dim3 bHilb(128);
    dim3 gHilb((N + bHilb.x - 1) / bHilb.x, ngroups);
    hilbertTransformKernel<<<gHilb, bHilb>>>(d_spectrum, N, ngroups);
    GpuFree(reinterpret_cast<void **>(&d_group_acc)); // 预叠矩阵已用完
    cufftDestroy(plan_fwdHilb);

    /* ===== 1. PWS 相位加权叠加 ===== */
    float *d_pw_stack = NULL;         // [N]
    cuComplex *d_hilbert_cplx = NULL; // [ngroups, N]
    cuComplex *d_analyze_mean = NULL; // [N]

    GpuMalloc((void **)&d_hilbert_cplx, ngroups * N * sizeof(cuComplex));
    GpuMalloc((void **)&d_analyze_mean, N * sizeof(cuComplex));
    GpuMalloc((void **)&d_pw_stack, N * sizeof(float));

    /* C2C 反变换 plan（batch=ngroups） */
    cufftHandle planInvPWS;
    cufftPlanMany(&planInvPWS, 1, &N, &N, 1, N, &N, 1, N, CUFFT_C2C, ngroups);

    CUFFTCHECK(cufftExecC2C(planInvPWS, d_spectrum, d_hilbert_cplx, CUFFT_INVERSE));

    /* 单位圆归一化 */
    dim3 bNormP(128);
    dim3 gNormP((N * ngroups + bNormP.x - 1) / bNormP.x);
    cudaNormalizeComplex<<<gNormP, bNormP>>>(d_hilbert_cplx, N * ngroups, N);

    /* 求平均相位 → 权重 */
    dim3 bMean(128);
    dim3 gMean((N + bMean.x - 1) / bMean.x);
    cudaMean<<<gMean, bMean>>>(d_hilbert_cplx, d_analyze_mean, ngroups, N);
    CUDACHECK(cudaPeekAtLastError());
    CUDACHECK(cudaDeviceSynchronize());

    /* 权重 × 线性叠加 */
    cudaMultiply<<<gMean, bMean>>>(d_linear_stack, d_analyze_mean, d_pw_stack, N);
    CUDACHECK(cudaPeekAtLastError());
    CUDACHECK(cudaDeviceSynchronize());

    /* 写出 PWS 结果 */
    float *pw_stack = static_cast<float *>(malloc(N * sizeof(float)));
    CUDACHECK(cudaMemcpy(pw_stack, d_pw_stack, N * sizeof(float), cudaMemcpyDeviceToHost));
    write_sac(t->pws_path, t->ncf_head, pw_stack);

    /* 释放 PWS 相关资源 */
    CpuFree((void **)(&pw_stack));
    GpuFree((void **)(&d_pw_stack));
    GpuFree((void **)(&d_hilbert_cplx));
    GpuFree((void **)(&d_analyze_mean));
    cufftDestroy(planInvPWS);

    // ======== 2. tf-pws 时频域相位加权叠加, 修改自 Li Guoliang 的程序 ===========F
    /* 2.0 频率参数 */
    size_t freq_batch_size = EstimateFreqBatchSize(gpu_id, ngroups, N, F, GPU_TASK_NUM, 0.80f);
    size_t num_freq_batches = (F + freq_batch_size - 1) / freq_batch_size;
    const float weight_order = 1.0f;
    const float scale = 0.1f;
    /* ---------- 维度计算统一入口 ---------- */
    dim3 g1D, b1D; // 只对一维 kernel
    dim3 g2D, b2D; // 对 [X, Y] kernel
    dim3 g3D, b3D; // 对 [X, Y, Z] kernel

    /* 2.1 GPU 内存分配 */
    // (A) 权重矩阵  [F, N]  (cuComplex)
    cuComplex *d_tfpws_weight = NULL;
    CUDACHECK(cudaMalloc((void **)&d_tfpws_weight, F * N * sizeof(cuComplex)));
    CUDACHECK(cudaMemsetAsync(d_tfpws_weight, 0, F * N * sizeof(cuComplex)));

    // (B) 最终输出
    cufftComplex *d_tfpw_stack_complex = NULL;
    float *d_tfpw_stack = NULL;
    CUDACHECK(cudaMalloc((void **)&d_tfpw_stack_complex, N * sizeof(cufftComplex)));
    CUDACHECK(cudaMalloc((void **)&d_tfpw_stack, N * sizeof(float)));

    // (C) 叠后频谱 & 时-频分析矩阵
    cufftComplex *d_stacked_spectrum = NULL;    // [N]
    cufftComplex *d_st_stacked_spectrum = NULL; // [F, N]
    CUDACHECK(cudaMalloc((void **)&d_stacked_spectrum, N * sizeof(cufftComplex)));
    CUDACHECK(cudaMalloc((void **)&d_st_stacked_spectrum, F * N * sizeof(cufftComplex)));

    /* 2.2 FFT 计划 */
    // 2.2.1 叠后波形：R2C  (batch=1)
    cufftHandle planFwdSingle;
    CUFFTCHECK(cufftPlanMany(&planFwdSingle, 1, &N, &N, 1, N, &N, 1, N, CUFFT_R2C, 1));

    // 2.2.2 多频带 IFFT：C2C  (batch=F)
    cufftHandle planInvMultiFreq;
    CUFFTCHECK(cufftPlanMany(&planInvMultiFreq, 1, &N, &N, 1, N, &N, 1, N, CUFFT_C2C, static_cast<int>(F)));

    // 2.2.3 单条 IFFT：C2C  (batch=1)
    cufftHandle planInvSingle;
    CUFFTCHECK(cufftPlanMany(&planInvSingle, 1, &N, &N, 1, N, &N, 1, N, CUFFT_C2C, 1));

    /* 2.3 Stockwell 变换 (S-变换) */
    // (A) 叠后波形 R2C
    CUFFTCHECK(cufftExecR2C(planFwdSingle, (cufftReal *)(d_linear_stack), d_stacked_spectrum));

    // (B) Hilbert 相位旋转
    DimCompute2D(&g2D, &b2D, N, 1);
    hilbertTransformKernel<<<g2D, b2D>>>(d_stacked_spectrum, N, 1);

    // (C) 高斯调制得到时-频矩阵
    DimCompute3D(&g3D, &b3D, N, F, 1);
    gaussianModulateSub<<<g3D, b3D>>>(
        d_stacked_spectrum,
        d_st_stacked_spectrum,
        1, // nTraces
        N,
        0, static_cast<int>(F),
        scale);

    // (D) C2C 逆变换 => 中心频率-中心时间 域
    CUFFTCHECK(cufftExecC2C(planInvMultiFreq, d_st_stacked_spectrum, d_st_stacked_spectrum, CUFFT_INVERSE));

    // 销毁 fwd 和 inv_trace 这两个用完的 plan
    CUFFTCHECK(cufftDestroy(planFwdSingle));
    CUFFTCHECK(cufftDestroy(planInvMultiFreq));

    /* 2.4 计算多道权重 (分块处理) */
    // 临时数组 [ngroups, freq_batch_size, N]
    cufftComplex *d_st_subbatch = NULL;
    CUDACHECK(cudaMalloc((void **)&d_st_subbatch, static_cast<size_t>(ngroups) * freq_batch_size * N * sizeof(cufftComplex)));

    // 子批次 IFFT 计划：batch = ngroups * freq_batch_size
    cufftHandle planInvSubMulti;
    CUFFTCHECK(cufftPlanMany(&planInvSubMulti, 1, &N, &N, 1, N, &N, 1, N, CUFFT_C2C, static_cast<int>(ngroups * freq_batch_size)));

    for (size_t ichunk = 0; ichunk < num_freq_batches; ++ichunk)
    {
        int f_start = static_cast<int>(ichunk * freq_batch_size);
        int sub_nfreq = (f_start + freq_batch_size <= F) ? static_cast<int>(freq_batch_size) : static_cast<int>(F - f_start);

        // (1) 高斯调制多道频谱
        DimCompute3D(&g3D, &b3D, N, sub_nfreq, ngroups);
        gaussianModulateSub<<<g3D, b3D>>>(
            d_spectrum,
            d_st_subbatch,
            ngroups,
            N,
            f_start,
            sub_nfreq,
            scale);

        // (2) IFFT
        CUFFTCHECK(cufftExecC2C(planInvSubMulti, d_st_subbatch, d_st_subbatch, CUFFT_INVERSE));

        // (3) 相位一致性统计并累加权重
        DimCompute2D(&g2D, &b2D, N, sub_nfreq);
        calculateWeightSub<<<g2D, b2D>>>(d_st_subbatch, d_tfpws_weight, N, ngroups, f_start, sub_nfreq);
    }

    cufftDestroy(planInvSubMulti);
    GpuFree((void **)(&d_st_subbatch));

    /* 2.5 权重加权并频率轴叠加 */
    // (A) 乘以权重
    DimCompute2D(&g2D, &b2D, N, F);
    applyWeight<<<g2D, b2D>>>(d_st_stacked_spectrum, d_tfpws_weight, F, N, weight_order);

    // (B) 频率方向求和 → 得到加权频谱 [N]
    CUDACHECK(cudaMemset(d_stacked_spectrum, 0, N * sizeof(cufftComplex)));
    DimCompute1D(&g1D, &b1D, F);
    sumOverTimeAxisKernel<<<g1D, b1D>>>(d_st_stacked_spectrum, d_stacked_spectrum, F, N);

    /* 2.6 单条 IFFT 回时域 */
    CUFFTCHECK(cufftExecC2C(planInvSingle, d_stacked_spectrum, d_tfpw_stack_complex, CUFFT_INVERSE));
    cufftDestroy(planInvSingle);

    // 提取实部
    DimCompute1D(&g1D, &b1D, N);
    extractReal<<<g1D, b1D>>>(d_tfpw_stack, d_tfpw_stack_complex, N);

    /* 2.7 写 SAC */
    float *tfpw_stack = static_cast<float *>(malloc(N * sizeof(float)));
    CUDACHECK(cudaMemcpy(tfpw_stack, d_tfpw_stack, N * sizeof(float), cudaMemcpyDeviceToHost));
    write_sac(t->tfpws_path, t->ncf_head, tfpw_stack);

    /* 2.8 释放资源 */
    CpuFree((void **)(&tfpw_stack));
    GpuFree((void **)(&d_tfpw_stack));
    GpuFree((void **)&d_linear_stack);
    GpuFree((void **)(&d_tfpw_stack_complex));
    GpuFree((void **)(&d_stacked_spectrum));
    GpuFree((void **)(&d_st_stacked_spectrum));
    GpuFree((void **)(&d_tfpws_weight));
    GpuFree((void **)(&d_spectrum));

    /* 5. free GPU + host temps */
    return 0;
}