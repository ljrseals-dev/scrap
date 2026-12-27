#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cstring>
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

// ============================================================================
// Additional kernels needed for forward(): embedding, RoPE, SDPA, SiLU, add,
// and sampling. All operate on BF16 I/O with FP32 accumulation.
// ============================================================================

// --- Embedding lookup: y[d] = table[token_id * d_model + d] (NF4 source) ---
// NF4 table row: each block of 64 weights = 32 packed bytes + 2-byte bf16 scale.
__global__ void embed_nf4_kernel(
    const uint8_t* __restrict__ table,
    const uint16_t* __restrict__ scales,
    int token_id, int d_model,
    __nv_bfloat16* __restrict__ y)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    if (d >= d_model) return;
    int nblocks = (d_model + 63) / 64;
    size_t row_bytes = (size_t)token_id * nblocks * 32;
    size_t row_scales = (size_t)token_id * nblocks;
    int b = d / 64, j = d % 64;
    uint8_t byte = table[row_bytes + b * 32 + (j / 2)];
    int code = (j & 1) ? (byte >> 4) : (byte & 0x0F);
    __nv_bfloat16 bf; memcpy(&bf, &scales[row_scales + b], 2);
    float absmax = __bfloat162float(bf);
    y[d] = __float2bfloat16(kNF4[code] * absmax);
}

extern "C" void launch_embed_nf4(
    const uint8_t* table, const uint16_t* scales,
    int token_id, int d_model, void* y, cudaStream_t s)
{
    int threads = 256;
    int blocks = (d_model + threads - 1) / threads;
    embed_nf4_kernel<<<blocks, threads, 0, s>>>(
        table, scales, token_id, d_model, static_cast<__nv_bfloat16*>(y));
}

// --- RoPE applied in-place to Q or K head vectors ---
// qkv layout: [3, d_model], q in [0..d_model), k in [d_model..2*d_model), v in [2*d_model..)
// We apply RoPE per head on the Q and K portions separately.
__global__ void rope_kernel(
    __nv_bfloat16* __restrict__ x,   // [n_heads * head_dim]
    int head_dim, int pos, float theta,
    int n_heads, bool /*is_q*/)
{
    int tid = blockIdx.x * blockDim.x + threadIdx.x;
    int total = n_heads * (head_dim / 2);
    if (tid >= total) return;
    int h = tid / (head_dim / 2);
    int i = tid % (head_dim / 2);

    float inv_freq = powf(theta, -2.0f * i / head_dim);
    float angle = pos * inv_freq;
    float c = cosf(angle), s = sinf(angle);

    __nv_bfloat16* base = x + h * head_dim;
    float x0 = __bfloat162float(base[i]);
    float x1 = __bfloat162float(base[i + head_dim / 2]);
    base[i]                = __float2bfloat16(x0 * c - x1 * s);
    base[i + head_dim / 2] = __float2bfloat16(x0 * s + x1 * c);
}

extern "C" void launch_rope_qk(
    void* q_ptr, void* k_ptr, int n_heads_q, int n_heads_k,
    int head_dim, int pos, float theta, cudaStream_t s)
{
    int threads = 256;
    int bq = (n_heads_q * head_dim / 2 + threads - 1) / threads;
    int bk = (n_heads_k * head_dim / 2 + threads - 1) / threads;
    rope_kernel<<<bq, threads, 0, s>>>(
        static_cast<__nv_bfloat16*>(q_ptr), head_dim, pos, theta, n_heads_q, true);
    rope_kernel<<<bk, threads, 0, s>>>(
        static_cast<__nv_bfloat16*>(k_ptr), head_dim, pos, theta, n_heads_k, false);
}

// --- Single-token SDPA for decode: one query against KV[0..pos] ---
// Q: [n_heads * head_dim], K/V: [n_kv_heads, max_seq, head_dim] (this layer)
// GQA: n_heads must be multiple of n_kv_heads; group = n_heads / n_kv_heads.
__global__ void sdpa_decode_kernel(
    const __nv_bfloat16* __restrict__ q,       // [n_heads, head_dim]
    const __nv_bfloat16* __restrict__ k_cache, // [n_kv_heads, max_seq, head_dim]
    const __nv_bfloat16* __restrict__ v_cache, // same
    __nv_bfloat16* __restrict__ out,           // [n_heads, head_dim]
    int n_heads, int n_kv_heads, int head_dim, int pos, int max_seq)
{
    int h = blockIdx.x;           // query head
    int lane = threadIdx.x;       // one warp per head
    if (h >= n_heads) return;

    int kvh = h / (n_heads / n_kv_heads);
    const __nv_bfloat16* qh = q + h * head_dim;
    const __nv_bfloat16* kh = k_cache + ((size_t)kvh * max_seq) * head_dim;
    const __nv_bfloat16* vh = v_cache + ((size_t)kvh * max_seq) * head_dim;

    // Compute attention scores: s[t] = dot(q, k[t]) / sqrt(head_dim)
    // In one warp we can hold head_dim up to 128 in registers; use 32 lanes to reduce.
    extern __shared__ float smem[];
    float* scores = smem;            // [pos+1]
    float scale = 1.0f / sqrtf((float)head_dim);

    for (int t = lane; t <= pos; t += 32) {
        float dot = 0.0f;
        for (int d = 0; d < head_dim; ++d)
            dot += __bfloat162float(qh[d]) * __bfloat162float(kh[t * head_dim + d]);
        scores[t] = dot * scale;
    }
    __syncwarp();

    // Softmax over scores[0..pos]
    float maxs = -1e30f;
    for (int t = lane; t <= pos; t += 32) maxs = fmaxf(maxs, scores[t]);
    for (int off = 16; off > 0; off >>= 1) maxs = fmaxf(maxs, __shfl_down_sync(0xFFFFFFFF, maxs, off));
    maxs = __shfl_sync(0xFFFFFFFF, maxs, 0);

    float sum = 0.0f;
    for (int t = lane; t <= pos; t += 32) {
        scores[t] = expf(scores[t] - maxs);
        sum += scores[t];
    }
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down_sync(0xFFFFFFFF, sum, off);
    sum = __shfl_sync(0xFFFFFFFF, sum, 0);
    float inv = 1.0f / sum;

    for (int t = lane; t <= pos; t += 32) scores[t] *= inv;
    __syncwarp();

    // out[d] = sum_t scores[t] * V[t, d]
    for (int d = lane; d < head_dim; d += 32) {
        float acc = 0.0f;
        for (int t = 0; t <= pos; ++t)
            acc += scores[t] * __bfloat162float(vh[t * head_dim + d]);
        out[h * head_dim + d] = __float2bfloat16(acc);
    }
}

extern "C" void launch_sdpa_decode(
    const void* q, const void* k_cache, const void* v_cache,
    void* out, int n_heads, int n_kv_heads, int head_dim,
    int pos, int max_seq, cudaStream_t s)
{
    size_t smem = sizeof(float) * (pos + 1);
    sdpa_decode_kernel<<<n_heads, 32, smem, s>>>(
        static_cast<const __nv_bfloat16*>(q),
        static_cast<const __nv_bfloat16*>(k_cache),
        static_cast<const __nv_bfloat16*>(v_cache),
        static_cast<__nv_bfloat16*>(out),
        n_heads, n_kv_heads, head_dim, pos, max_seq);
}

// --- Residual add in-place: dst[i] += src[i] ---
__global__ void add_bf16_kernel(__nv_bfloat16* __restrict__ dst,
                                const __nv_bfloat16* __restrict__ src, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) dst[i] = __float2bfloat16(__bfloat162float(dst[i]) + __bfloat162float(src[i]));
}
extern "C" void launch_add_bf16(void* dst, const void* src, int N, cudaStream_t s) {
    add_bf16_kernel<<<(N + 255)/256, 256, 0, s>>>(
        static_cast<__nv_bfloat16*>(dst), static_cast<const __nv_bfloat16*>(src), N);
}

// --- SiLU in-place: x = x * sigmoid(x) ---
__global__ void silu_bf16_kernel(__nv_bfloat16* __restrict__ x, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) {
        float v = __bfloat162float(x[i]);
        x[i] = __float2bfloat16(v / (1.0f + expf(-v)));
    }
}
extern "C" void launch_silu_bf16(void* x, int N, cudaStream_t s) {
    silu_bf16_kernel<<<(N + 255)/256, 256, 0, s>>>(static_cast<__nv_bfloat16*>(x), N);
}

// --- Elementwise multiply in-place: x[i] *= y[i] ---
__global__ void mul_bf16_kernel(__nv_bfloat16* __restrict__ x,
                                const __nv_bfloat16* __restrict__ y, int N) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) x[i] = __float2bfloat16(__bfloat162float(x[i]) * __bfloat162float(y[i]));
}
extern "C" void launch_mul_bf16(void* x, const void* y, int N, cudaStream_t s) {
    mul_bf16_kernel<<<(N + 255)/256, 256, 0, s>>>(
        static_cast<__nv_bfloat16*>(x), static_cast<const __nv_bfloat16*>(y), N);
}

// --- Zero fill ---
__global__ void zero_kernel(void* p, size_t nbytes) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < nbytes) static_cast<uint8_t*>(p)[i] = 0;
}
extern "C" void launch_zero(void* p, size_t nbytes, cudaStream_t s) {
    zero_kernel<<<(nbytes + 255)/256, 256, 0, s>>>(p, nbytes);
}
