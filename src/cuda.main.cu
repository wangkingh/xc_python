#include <cuda_runtime.h>

extern "C"
{ // ⬅─ 这里打开
#include "arguproc.h"
#include "loader.h"
} // ⬅─ 这里关闭

#include "cuda.computer.cuh" // C++/CUDA 头文件保持原样
#include "cuda.util.cuh"

#define DEFAULT_GPU_ID 0
#define DEFAULT_GROUP_SIZE 7
#define MY_CPU_COUNT 20

int main(int argc, char **argv)
{
    /* 1. 解析命令行 ------------------------------------------------------- */
    ARGUTYPE arg;
    ArgumentProcess(argc, argv, &arg);

    /* 2. 调 Loader 读盘 + 预处理 ----------------------------------------- */
    TaskMeta task;
    complex *src_buf = nullptr;
    complex *sta_buf = nullptr;

    if (loader_run(arg.src_files_list,
                   arg.sta_files_list,
                   arg.ncf_dir,
                   arg.cc_len,
                   MY_CPU_COUNT,
                   DEFAULT_GROUP_SIZE,
                   &task,
                   &src_buf, &sta_buf) != 0)
    {
        fprintf(stderr, "loader_run failed\n");
        return -1;
    }

    /* 3 把真正的计算交给 computer_run ---------------------------------- */
    int ret = computer_run(DEFAULT_GPU_ID, &task, src_buf, sta_buf);

    /* 4. Loader 负责的资源由 Loader 内部释放 ------------------------- */
    loader_free(&task, &src_buf, &sta_buf);

    return ret;
}
