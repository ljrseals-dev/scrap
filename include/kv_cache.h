#pragma once
#include "tensor.h"
#include <cuda_bf16.h>

// KV cache: [n_layers][2][n_kv_heads][max_seq][head_dim]
// 2 = K, V. Stored BF16.
struct KVCache {
    Tensor k;              // BF16 [n_layers, n_kv_heads, max_seq, head_dim]
    Tensor v;              // same
    int n_layers = 0, n_kv_heads = 0, max_seq = 0, head_dim = 0;
    int pos = 0;           // current sequence length

    void init(int L, int HK, int S, int HD, cudaStream_t s) {
        n_layers = L; n_kv_heads = HK; max_seq = S; head_dim = HD;
        k = Tensor::empty({L, HK, S, HD}, DType::BF16, s);
        v = Tensor::empty({L, HK, S, HD}, DType::BF16, s);
        pos = 0;
    }
    void reset() { pos = 0; }

    __nv_bfloat16* k_ptr(int layer, int head, int t) const {
        // offset in elements
        size_t off = (((size_t)layer * n_kv_heads + head) * max_seq + t) * head_dim;
        return reinterpret_cast<__nv_bfloat16*>(k.data) + off;
    }
    __nv_bfloat16* v_ptr(int layer, int head, int t) const {
        size_t off = (((size_t)layer * n_kv_heads + head) * max_seq + t) * head_dim;
        return reinterpret_cast<__nv_bfloat16*>(v.data) + off;
    }
};
