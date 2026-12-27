#pragma once
#include "tensor.h"
#include "cuda_ctx.h"
#include "kv_cache.h"
#include <string>
#include <vector>

struct LayerWeights {
    Tensor attn_qkv;   // NF4 [3*d_model, d_model]
    Tensor attn_o;     // NF4 [d_model, d_model]
    Tensor mlp_gate;   // NF4 [d_ff, d_model]
    Tensor mlp_up;     // NF4 [d_ff, d_model]
    Tensor mlp_down;   // NF4 [d_model, d_ff]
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
    bool load_weights(const std::string& dir);   // safetensors -> NF4
    std::vector<float> forward(int token_id, int pos);
    void reset_kv() { kv_.reset(); }
    const Config& config() const { return cfg_; }

private:
    Config cfg_;
    CudaCtx* ctx_ = nullptr;
    Tensor embed_;                 // NF4
    std::vector<LayerWeights> layers_;
    Tensor final_norm_;            // BF16
    Tensor lm_head_;               // NF4
    KVCache kv_;

    // Scratch buffers reused across forward()
    Tensor x_, x_norm_, qkv_, q_, k_, v_, attn_out_, attn_proj_;
    Tensor gate_, up_, mlp_mid_, mlp_down_, logits_;
};
