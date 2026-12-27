#include "model.h"
#include "quant.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>

using json = nlohmann::json;

extern "C" void launch_gemv_nf4(const uint8_t*, const uint16_t*, const void*, void*, int, int, cudaStream_t);
extern "C" void launch_rmsnorm(const void*, const void*, void*, int, float, cudaStream_t);

bool Model::load(const std::string& dir, CudaCtx& ctx) {
    ctx_ = &ctx;
    std::ifstream f(dir + "/config.json");
    if (!f) return false;
    json j; f >> j;
    cfg_.d_model    = j.value("hidden_size", cfg_.d_model);
    cfg_.n_layers   = j.value("num_hidden_layers", cfg_.n_layers);
    cfg_.n_heads    = j.value("num_attention_heads", cfg_.n_heads);
    cfg_.n_kv_heads = j.value("num_key_value_heads", cfg_.n_kv_heads);
    cfg_.d_ff       = j.value("intermediate_size", cfg_.d_ff);
    cfg_.vocab      = j.value("vocab_size", cfg_.vocab);
    cfg_.max_seq    = j.value("max_position_embeddings", cfg_.max_seq);
    cfg_.rope_theta = j.value("rope_theta", cfg_.rope_theta);
    cfg_.rms_eps    = j.value("rms_norm_eps", cfg_.rms_eps);

    // Allocate (weights are filled by load_weights_from_safetensors)
    embed_      = Tensor::empty({cfg_.vocab, cfg_.d_model}, DType::NF4, ctx.stream);
    final_norm_ = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    lm_head_    = Tensor::empty({cfg_.vocab, cfg_.d_model}, DType::NF4, ctx.stream);

    layers_.resize(cfg_.n_layers);
    for (auto& L : layers_) {
        L.attn_qkv = Tensor::empty({3 * cfg_.d_model, cfg_.d_model}, DType::NF4, ctx.stream);
        L.attn_o   = Tensor::empty({cfg_.d_model, cfg_.d_model}, DType::NF4, ctx.stream);
        L.mlp_gate = Tensor::empty({cfg_.d_ff, cfg_.d_model}, DType::NF4, ctx.stream);
        L.mlp_up   = Tensor::empty({cfg_.d_ff, cfg_.d_model}, DType::NF4, ctx.stream);
        L.mlp_down = Tensor::empty({cfg_.d_model, cfg_.d_ff}, DType::NF4, ctx.stream);
        L.norm1    = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
        L.norm2    = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    }

    // TODO: load_weights_from_safetensors(dir);  <-- implement next pass
    // Tensor names in Qwen2.5 safetensors:
    //   model.embed_tokens.weight
    //   model.layers.{i}.self_attn.q_proj.weight / k_proj / v_proj / o_proj
    //   model.layers.{i}.mlp.gate_proj.weight / up_proj / down_proj
    //   model.layers.{i}.input_layernorm.weight / post_attention_layernorm.weight
    //   model.norm.weight
    //   lm_head.weight
    return true;
}

std::vector<float> Model::forward(int token_id, int pos) {
    // Minimal skeleton: embed -> (layers) -> norm -> lm_head -> logits
    // The full attention + RoPE + KV-cache path is the next milestone.
    (void)token_id; (void)pos;
    std::vector<float> logits(cfg_.vocab, 0.0f);
    return logits;
}
