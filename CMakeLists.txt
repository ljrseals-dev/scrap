cmake_minimum_required(VERSION 3.24)
project(scrap LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_ARCHITECTURES 86)   # RTX 3060

find_package(CUDAToolkit REQUIRED)

add_executable(scrap
    src/main.cpp
    src/tensor.cpp
    src/quant.cpp
    src/cuda_ctx.cpp
    src/model.cpp
    src/tokenizer.cpp
    src/server.cpp
    src/kernels.cu
)

target_include_directories(scrap PRIVATE include third_party)
target_link_libraries(scrap PRIVATE
    CUDA::cudart
    CUDA::cublas
    CUDA::cublasLt
    pthread
)
target_compile_options(scrap PRIVATE $<$<COMPILE_LANGUAGE:CXX>:-O3 -march=native>)
target_compile_options(scrap PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3 --use_fast_math>)
