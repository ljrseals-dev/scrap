#include "tensor.h"
#include <stdexcept>

size_t dtype_size(DType dt) {
    switch (dt) {
        case DType::F32:  return 4;
        case DType::BF16: return 2;
        case DType::NF4:  return 0; // handled by nf4_block_bytes
    }
    return 0;
}

size_t nf4_block_bytes(int64_t numel) {
    // 64 weights per block -> 32 bytes packed + 2 bytes absmax scale (bf16)
    const int64_t blocks = (numel + 63) / 64;
    return static_cast<size_t>(blocks) * (32 + 2);
}

size_t Tensor::numel() const {
    size_t n = 1;
    for (int i = 0; i < ndim; ++i) n *= static_cast<size_t>(shape[i]);
    return n;
}

Tensor Tensor::empty(std::initializer_list<int64_t> dims, DType dt, cudaStream_t s) {
    Tensor t;
    t.ndim = static_cast<int>(dims.size());
    int i = 0;
    for (auto d : dims) t.shape[i++] = d;
    size_t n = t.numel();
    t.dtype = dt;
    t.bytes = (dt == DType::NF4) ? nf4_block_bytes(n) : n * dtype_size(dt);
    cudaError_t err = cudaMallocAsync(&t.data, t.bytes, s);
    if (err != cudaSuccess)
        throw std::runtime_error(std::string("cudaMallocAsync: ") + cudaGetErrorString(err));
    t.owned = true;
    return t;
}

void Tensor::free(cudaStream_t s) {
    if (owned && data) { cudaFreeAsync(data, s); data = nullptr; }
}
