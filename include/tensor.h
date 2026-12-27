#pragma once
#include <cstdint>
#include <cuda_runtime.h>

enum class DType { F32, BF16, NF4 };

struct Tensor {
    void*  data = nullptr;
    size_t bytes = 0;
    DType  dtype = DType::F32;
    int64_t shape[4] = {0,0,0,0};
    int     ndim = 0;
    bool    owned = true;

    static Tensor empty(std::initializer_list<int64_t> dims, DType dt, cudaStream_t s);
    void free(cudaStream_t s);
    size_t numel() const;
};

// Element-size helpers
size_t dtype_size(DType dt);                       // bytes per stored element
size_t nf4_block_bytes(int64_t numel);             // NF4-64 packed size + scales
