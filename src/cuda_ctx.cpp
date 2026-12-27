#include "cuda_ctx.h"
#include <stdexcept>
#include <string>

CudaCtx::CudaCtx(int dev) : device(dev) {
    cudaError_t e = cudaSetDevice(dev);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    e = cudaStreamCreate(&stream);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
    if (cublasCreate(&cublas) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasCreate failed");
    cublasSetStream(cublas, stream);
    if (cublasLtCreate(&lt) != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("cublasLtCreate failed");
}

CudaCtx::~CudaCtx() {
    if (lt)     cublasLtDestroy(lt);
    if (cublas) cublasDestroy(cublas);
    if (stream) cudaStreamDestroy(stream);
}

void CudaCtx::sync() {
    cudaError_t e = cudaStreamSynchronize(stream);
    if (e != cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}
