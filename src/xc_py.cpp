// xc_py.cpp

#include <pybind11/pybind11.h>
#include <memory>
#include <string>

extern "C"
{
#include "loader.h"
}
#include "cuda.computer.cuh"

namespace py = pybind11;

/**
 * Python侧的任务句柄（TaskMeta + 数据缓冲指针），用于跨阶段调用。
 */
struct XcTaskHandle
{
    TaskMeta task;
    complex *src_buf;
    complex *sta_buf;
    XcTaskHandle() : src_buf(nullptr), sta_buf(nullptr) {}
};

using XcTaskHandlePtr = std::shared_ptr<XcTaskHandle>;

/**
 * 步骤1: 数据加载，返回任务句柄。
 */
XcTaskHandlePtr loader(
    const std::string &src_list,
    const std::string &sta_list,
    const std::string &ncf_dir,
    float cc_len,
    int group_size = 7,
    int cpu_count = 20)
{
    ARGUTYPE arg = {};
    arg.src_files_list = strdup(src_list.c_str());
    arg.sta_files_list = strdup(sta_list.c_str());
    arg.ncf_dir = strdup(ncf_dir.c_str());
    arg.cc_len = cc_len;

    auto handle = std::make_shared<XcTaskHandle>();

    if (loader_run(arg.src_files_list, arg.sta_files_list, arg.ncf_dir, arg.cc_len,
                   cpu_count, group_size, &handle->task, &handle->src_buf, &handle->sta_buf) != 0)
    {
        free(arg.src_files_list);
        free(arg.sta_files_list);
        free(arg.ncf_dir);
        throw std::runtime_error("loader_run failed");
    }
    free(arg.src_files_list);
    free(arg.sta_files_list);
    free(arg.ncf_dir);
    return handle;
}

/**
 * 步骤2: 计算（需要 handle），返回整型结果。
 */
int computer(const XcTaskHandlePtr &handle, int gpu_id = 0)
{
    if (!handle)
        throw std::runtime_error("Null handle");
    return computer_run(gpu_id, &handle->task, handle->src_buf, handle->sta_buf);
}

/**
 * 步骤3: 释放 handle 的内存资源。
 */
void loader_free_run(const XcTaskHandlePtr handle)
{
    if (!handle)
        return;
    loader_free(&handle->task, &handle->src_buf, &handle->sta_buf);
}

PYBIND11_MODULE(xc_cuda, m)
{
    m.doc() = "Python binding for loader + computer + loader_free (全部函数式接口，适合异步/分步)";

    // 一定先导出 XcTaskHandle
    py::class_<XcTaskHandle, XcTaskHandlePtr>(m, "XcTaskHandle");

    // loader
    m.def(
        "loader", &loader,
        py::arg("src_list"),
        py::arg("sta_list"),
        py::arg("ncf_dir"),
        py::arg("cc_len"),
        py::arg("group_size") = 7,
        py::arg("cpu_count") = 20,
        R"pbdoc(
            加载数据，返回任务句柄
        )pbdoc");

    // computer
    m.def(
        "computer", &computer,
        py::arg("handle"),
        py::arg("gpu_id") = 0,
        R"pbdoc(
            执行计算，输入任务句柄
        )pbdoc");

    // loader_free
    m.def(
        "loader_free_run", &loader_free_run,
        py::arg("handle"),
        R"pbdoc(
            释放任务资源（必须调用，否则内存泄漏）
        )pbdoc");
}
