cmake_minimum_required(VERSION 3.20)
# 声明项目支持 CXX 和 CUDA 语言
project(CudaMatMul LANGUAGES CXX CUDA)

set(CMAKE_CUDA_STANDARD 17)

# 自动检测你的 GPU 架构（nvcc 编译优化）
set(CMAKE_CUDA_ARCHITECTURES 75)

add_executable(CudaMatMul main.cu)

# 开启 CUDA 编译优化
if(NOT CMAKE_BUILD_TYPE STREQUAL "Debug")
    target_compile_options(CudaMatMul PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3>)
endif()

## 针对 MSVC 编译器开启 UTF-8 编码支持
#add_compile_options("$<$<CXX_COMPILER_ID:MSVC>:/utf-8>")
## 同时也告诉 nvcc 传递这个参数给底层的 cl.exe
#add_compile_options("$<$<COMPILE_LANGUAGE:CUDA>:-Xcompiler=/utf-8>")

# MSVC 特殊处理：UTF-8 + 禁警告
# MSVC 下处理编码警告（最重要部分）
if(MSVC)
    # 全局给 cl.exe 加（对 .cu 的 host 代码也生效）
    add_compile_options(/utf-8 /wd4819)

    # 显式告诉 nvcc 把这些选项传给 cl.exe
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/utf-8")
    set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/wd4819")
    # 如果你想更严格，还可以加：
    # set(CMAKE_CUDA_FLAGS "${CMAKE_CUDA_FLAGS} -Xcompiler=/source-charset:utf-8")
endif()