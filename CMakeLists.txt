cmake_minimum_required(VERSION 3.12)
project(xc_dual_channel LANGUAGES C CXX CUDA)

# 1. 包含头文件
include_directories(
    ${PROJECT_SOURCE_DIR}/include
    /usr/local/cuda/include
)

# 2. 设置 C/C++/CUDA 标准
set(CMAKE_C_STANDARD 99)
set(CMAKE_C_STANDARD_REQUIRED ON)
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# 3. Debug/Release 编译参数
set(CMAKE_C_FLAGS_DEBUG    "-O0 -g -Wall")
set(CMAKE_C_FLAGS_RELEASE  "-O3 -Wall")
set(CMAKE_CUDA_FLAGS_DEBUG "-g -G -lineinfo -arch=sm_120")
set(CMAKE_CUDA_FLAGS_RELEASE "-O3 --generate-line-info -arch=sm_120")

# 4. 查找 CUDA
find_package(CUDA REQUIRED)
include_directories(${CUDA_INCLUDE_DIRS})

# 5. 查找 Python3/pybind11
find_package(Python3 REQUIRED COMPONENTS Interpreter Development)
find_package(pybind11 REQUIRED)
include_directories(${Python3_INCLUDE_DIRS})
include_directories(${pybind11_INCLUDE_DIRS})

# 6. 源文件列表
set(C_SOURCES
    src/arguproc.c
    src/cal_dist.c
    src/gen_ncf_path.c
    src/gen_pair.c
    src/loader.c
    src/read_segspec.c
    src/sacio.c
    src/util.c
)
set(CUDA_SOURCES
    src/cuda.computer.cu
    src/cuda.main.cu
    src/cuda.stransform.cu
    src/cuda.util.cu
    src/cuda.xc_utils.cu
)

# 明确指定 C 文件用 C 编译器
set_source_files_properties(${C_SOURCES} PROPERTIES LANGUAGE C)

# 7. 生成可执行程序到 bin/
add_executable(xc_for_large
    ${C_SOURCES}
    ${CUDA_SOURCES}
)

target_link_libraries(xc_for_large PRIVATE
    cufft
    cudart
    m
    pthread
)

set_target_properties(xc_for_large PROPERTIES
    RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/bin
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# 8. 生成 pybind11 Python 扩展到 lib/
pybind11_add_module(xc_cuda
    src/xc_py.cpp
    ${C_SOURCES}
    ${CUDA_SOURCES}
)

target_link_libraries(xc_cuda PRIVATE
    cufft
    cudart
    m
    pthread
)

set_target_properties(xc_cuda PROPERTIES
    LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib
    CUDA_SEPARABLE_COMPILATION ON
    POSITION_INDEPENDENT_CODE ON
)

# 9. 小贴士
# 你可以通过修改 -arch=sm_120 为更高的 CUDA 架构如 sm_75 以获得更好性能

# 10. 推荐 .gitignore 内容：
# build/
# bin/
# lib/
# *.o
# *.pyc
# __pycache__/
# example/output/
