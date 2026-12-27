#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include "quant.h"

// One warp computes one output row: y[row] = dot(W[row], x)
// W is NF4-64 packed; x is BF16 (converted to float on the fly).
// blockDim.x = 128, gridDim.x = rows
__global__ void gemv_nf4_kernel(
    const uint8_t* __restrict__ W,      // packed NF4 blocks
    const uint16_t* __restrict__ scales,// bf16 absmax per 64-elem block
    const __nv_bfloat16* __restrict__ x,// [K] bf16
    __nv_bfloat16* __restrict__ y,      // [M] bf16
    int M, int K)
{
    int row = blockIdx.x;
    if (row >= M) return;

    int lane = threadIdx.x & 31;
    int warp = threadIdx.x >> 5;
    int warps_per_row = blockDim.x >> 5;

    int nblocks = (K + 63) / 64;
    float acc = 0.0f;

    for (int b = warp; b < nblocks; b += warps_per_row) {
        // Each block of 64 weights = 32 packed bytes + 1 scale
        const uint8_t*  wp = W + (size_t)row * (nblocks * 32) + b * 32;
        uint16_t scale_bits = scales[(size_t)row * nblocks + b];
        __nv_bfloat16 bf; memcpy(&bf, &scale_bits, 2);
        float absmax = __bfloat162float(bf);

        // Each lane handles 2 weights (lane covers bytes [lane, lane+?]) -> 64 weights / 32 lanes
        uint8_t byte = wp[lane];
        int lo = byte & 0x0F;
        int hi = (byte >> 4) & 0x0F;
        float w0 = kNF4[lo] * absmax;
        float w1 = kNF4[hi] * absmax;

        int i0 = b * 64 + 2 * lane;
        int i1 = i0 + 1;
        if (i0 < K) acc += w0 * __bfloat162float(x[i0]);
        if (i1 < K) acc += w1 * __bfloat162float(x[i1]);
    }

    // Warp reduce
    for (int off = 16; off > 0; off >>= 1)
        acc += __shfl_down_sync(0xFFFFFFFF, acc, off);

    if (lane == 0) {
        atomicAdd(reinterpret_cast<float*>(&y[row]), acc);
    }
}

extern "C" void launch_gemv_nf4(
    const uint8_t* W, const uint16_t* scales,
    const void* x_bf16, void* y_bf16,
    int M, int K, cudaStream_t s)
{
    dim3 grid(M);
    dim3 block(128);
    // y must be zero-initialized before launch
    gemv_nf4_kernel<<<grid, block, 0, s>>>(
        W, scales,
        static_cast<const __nv_bfloat16*>(x_bf16),
        static_cast<__nv_bfloat16*>(y_bf16),
        M, K);
}

// RMSNorm: y[i] = x[i] * rsqrt(mean(x^2) + eps) * w[i]
__global__ void rmsnorm_kernel(
    const __nv_bfloat16* __restrict__ x,
    const __nv_bfloat16* __restrict__ w,
    __nv_bfloat16* __restrict__ y,
    int N, float eps)
{
    __shared__ float s_sum;
    if (threadIdx.x == 0) s_sum = 0.0f;
    __syncthreads();

    float local = 0.0f;
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = __bfloat162float(x[i]);
        local += v * v;
    }
    atomicAdd(&s_sum, local);
    __syncthreads();

    float inv = rsqrtf(s_sum / N + eps);
    for (int i = threadIdx.x; i < N; i += blockDim.x) {
        float v = __bfloat162float(x[i]) * inv * __bfloat162float(w[i]);
        y[i] = __float2bfloat16(v);
    }
}

extern "C" void launch_rmsnorm(
    const void* x, const void* w, void* y,
    int N, float eps, cudaStream_t s)
{
    rmsnorm_kernel<<<1, 256, 0, s>>>(
        static_cast<const __nv_bfloat16*>(x),
        static_cast<const __nv_bfloat16*>(w),
        static_cast<__nv_bfloat16*>(y), N, eps);
}
