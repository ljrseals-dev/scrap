#pragma once
#include "tensor.h"
#include "cuda_ctx.h"
#include <string>
#include <vector>

struct LayerWeights {
    Tensor attn_qkv;   // fused [3*d_model, d_model] NF4
    Tensor attn_o;     // [d_model, d_model] NF4
    Tensor mlp_gate;   // [d_ff, d_model] NF4
    Tensor mlp_up;     // [d_ff, d_model] NF4
    Tensor mlp_down;   // [d_model, d_ff] NF4
    Tensor norm1, norm2;   // BF16 [d_model]
};

struct Config {
    int d_model = 3584, n_layers = 28, n_heads = 28, n_kv_heads = 4;
    int d_ff = 18944, vocab = 152064, max_seq = 8192;
    float rope_theta = 1000000.0f, rms_eps = 1e-6f;
};

class Model {
public:
    bool load(const std::string& dir, CudaCtx& ctx);
    std::vector<float> forward(int token_id, int pos);
    const Config& config() const { return cfg_; }

private:
    Config cfg_;
    CudaCtx* ctx_ = nullptr;
    Tensor embed_;                 // NF4 [vocab, d_model]
    std::vector<LayerWeights> layers_;
    Tensor final_norm_;            // BF16 [d_model]
    Tensor lm_head_;               // NF4 [vocab, d_model]
    Tensor kv_cache_;              // BF16 [n_layers, n_kv_heads, max_seq, head_dim*2]
};
