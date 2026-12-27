#pragma once
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <cublasLt.h>

struct CudaCtx {
    int device = 0;
    cudaStream_t stream = nullptr;
    cublasHandle_t cublas = nullptr;
    cublasLtHandle_t lt = nullptr;

    CudaCtx(int dev = 0);
    ~CudaCtx();
    void sync();
};
