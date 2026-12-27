#include "model.h"
#include "quant.h"
#include "safetensors.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <stdexcept>
#include <cstring>
#include <iostream>
#include <algorithm>
#include <cuda_bf16.h>
#include <cuda_fp16.h>

using json = nlohmann::json;

extern "C" void launch_gemv_nf4(const uint8_t*, const uint16_t*, const void*, void*, int, int, cudaStream_t);
extern "C" void launch_rmsnorm(const void*, const void*, void*, int, float, cudaStream_t);
extern "C" void launch_embed_nf4(const uint8_t*, const uint16_t*, int, int, void*, cudaStream_t);
extern "C" void launch_rope_qk(void*, void*, int, int, int, int, float, cudaStream_t);
extern "C" void launch_sdpa_decode(const void*, const void*, const void*, void*, int, int, int, int, int, cudaStream_t);
extern "C" void launch_add_bf16(void*, const void*, int, cudaStream_t);
extern "C" void launch_silu_bf16(void*, int, cudaStream_t);
extern "C" void launch_mul_bf16(void*, const void*, int, cudaStream_t);
extern "C" void launch_zero(void*, size_t, cudaStream_t);

// Helper: upload BF16 host buffer as NF4 (packed + scales) into a Tensor.
static void upload_bf16_as_nf4(const float* host_f32, int64_t rows, int64_t cols, Tensor& dst, cudaStream_t s) {
    int64_t numel = rows * cols;
    int64_t nblocks = (numel + 63) / 64;
    std::vector<uint8_t> packed(nblocks * 32, 0);
    std::vector<uint16_t> scales(nblocks, 0);

    for (int64_t b = 0; b < nblocks; ++b) {
        float block[64];
        int64_t base = b * 64;
        for (int j = 0; j < 64; ++j) {
            int64_t idx = base + j;
            block[j] = (idx < numel) ? host_f32[idx] : 0.0f;
        }
        nf4_encode_block_host(block, packed.data() + b * 32, scales.data() + b);
    }

    // dst.data layout: packed bytes followed by scales (as the GEMV kernel expects:
    // W = packed at [0..M*nblocks*32), scales at [M*nblocks*2)). We split
    // into two regions inside the same tensor allocation.
    size_t packed_bytes = packed.size();
    size_t scale_bytes  = scales.size() * 2;
    if (packed_bytes + scale_bytes > dst.bytes) {
        throw std::runtime_error("upload_bf16_as_nf4: dst too small");
    }
    cudaMemcpyAsync(dst.data, packed.data(), packed_bytes, cudaMemcpyHostToDevice, s);
    cudaMemcpyAsync(static_cast<uint8_t*>(dst.data) + packed_bytes,
                    scales.data(), scale_bytes, cudaMemcpyHostToDevice, s);
}

// Helper: upload a BF16 host buffer directly
static void upload_bf16(const void* host_bf16, size_t bytes, Tensor& dst, cudaStream_t s) {
    if (bytes > dst.bytes) throw std::runtime_error("upload_bf16: dst too small");
    cudaMemcpyAsync(dst.data, host_bf16, bytes, cudaMemcpyHostToDevice, s);
}

// Convert BF16 raw host buffer to FP32 for NF4 encoding
static std::vector<float> bf16_to_f32(const uint8_t* raw, int64_t numel) {
    std::vector<float> out(numel);
    for (int64_t i = 0; i < numel; ++i) {
        uint16_t bits;
        memcpy(&bits, raw + i * 2, 2);
        __nv_bfloat16 bf;
        memcpy(&bf, &bits, 2);
        out[i] = __bfloat162float(bf);
    }
    return out;
}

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

    // Allocate weights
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

    // KV cache
    int head_dim = cfg_.d_model / cfg_.n_heads;
    kv_.init(cfg_.n_layers, cfg_.n_kv_heads, cfg_.max_seq, head_dim, ctx.stream);

    // Scratch buffers
    x_        = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    x_norm_   = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    qkv_      = Tensor::empty({3 * cfg_.d_model}, DType::BF16, ctx.stream);
    q_        = Tensor::empty({cfg_.n_heads * head_dim}, DType::BF16, ctx.stream);
    k_        = Tensor::empty({cfg_.n_kv_heads * head_dim}, DType::BF16, ctx.stream);
    v_        = Tensor::empty({cfg_.n_kv_heads * head_dim}, DType::BF16, ctx.stream);
    attn_out_ = Tensor::empty({cfg_.n_heads * head_dim}, DType::BF16, ctx.stream);
    attn_proj_= Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    gate_     = Tensor::empty({cfg_.d_ff}, DType::BF16, ctx.stream);
    up_       = Tensor::empty({cfg_.d_ff}, DType::BF16, ctx.stream);
    mlp_mid_  = Tensor::empty({cfg_.d_ff}, DType::BF16, ctx.stream);
    mlp_down_ = Tensor::empty({cfg_.d_model}, DType::BF16, ctx.stream);
    logits_   = Tensor::empty({cfg_.vocab}, DType::BF16, ctx.stream);

    // Load weights from safetensors
    return load_weights(dir);
}

bool Model::load_weights(const std::string& dir) {
    // Try single-file or sharded. Qwen2.5-7B ships as model-0000X-of-0000Y.safetensors
    std::vector<std::string> shard_paths;
    // Prefer model.safetensors if present
    {
        std::ifstream single(dir + "/model.safetensors", std::ios::binary);
        if (single) shard_paths.push_back(dir + "/model.safetensors");
    }
    if (shard_paths.empty()) {
        // Discover shards via model.safetensors.index.json if present
        std::ifstream idx(dir + "/model.safetensors.index.json");
        if (idx) {
            json j; idx >> j;
            std::unordered_map<std::string, std::string> map;
            for (auto& [k, v] : j.at("weight_map").items())
                map[k] = v.get<std::string>();
            std::vector<std::string> uniq;
            for (auto& [_, f] : map) if (std::find(uniq.begin(), uniq.end(), f) == uniq.end()) uniq.push_back(f);
            for (auto& f : uniq) shard_paths.push_back(dir + "/" + f);
        }
    }
    if (shard_paths.empty()) {
        std::cerr << "No safetensors found in " << dir << "\n";
        return false;
    }

    // Open all shards
    std::vector<SafetensorsFile> shards;
    for (auto& p : shard_paths) {
        shards.emplace_back();
        if (!shards.back().open(p)) {
            std::cerr << "Failed to open " << p << "\n";
            return false;
        }
    }

    // Helper: find a tensor across shards
    auto find_tensor = [&](const std::string& name, SafetensorsFile** out_file, STEntry* out_entry) -> bool {
        for (auto& sh : shards) {
            if (auto e = sh.find(name)) {
                *out_file = &sh; *out_entry = *e;
                return true;
            }
        }
        return false;
    };

    // Helper: read tensor as FP32 host vector
    auto read_f32 = [&](const std::string& name, std::vector<float>& out, std::vector<int64_t>* shape_out = nullptr) -> bool {
        SafetensorsFile* sh = nullptr;
        STEntry e;
        if (!find_tensor(name, &sh, &e)) return false;
        int64_t numel = 1;
        for (auto d : e.shape) numel *= d;
        std::vector<uint8_t> raw(e.data_end - e.data_begin);
        if (!sh->read(e, raw.data(), raw.size())) return false;
        if (e.dtype == "BF16") out = bf16_to_f32(raw.data(), numel);
        else if (e.dtype == "F16") {
            out.resize(numel);
            for (int64_t i = 0; i < numel; ++i) {
                uint16_t bits; memcpy(&bits, raw.data() + i * 2, 2);
                out[i] = __half2float(*reinterpret_cast<__half*>(&bits));
            }
        } else if (e.dtype == "F32") {
            out.resize(numel);
            memcpy(out.data(), raw.data(), numel * 4);
        } else {
            std::cerr << "Unsupported dtype " << e.dtype << " for " << name << "\n";
            return false;
        }
        if (shape_out) *shape_out = e.shape;
        return true;
    };

    // Load embed_tokens -> NF4
    {
        std::vector<float> w;
        if (!read_f32("model.embed_tokens.weight", w)) {
            std::cerr << "Missing embed_tokens\n"; return false;
        }
        upload_bf16_as_nf4(w.data(), cfg_.vocab, cfg_.d_model, embed_, ctx_->stream);
    }

    // Final norm
    {
        SafetensorsFile* sh = nullptr; STEntry e;
        if (!find_tensor("model.norm.weight", &sh, &e)) { std::cerr << "Missing final norm\n"; return false; }
        std::vector<uint8_t> raw(e.data_end - e.data_begin);
        sh->read(e, raw.data(), raw.size());
        upload_bf16(raw.data(), raw.size(), final_norm_, ctx_->stream);
    }

    // lm_head (may be tied to embed_tokens; if missing, reuse embed)
    {
        std::vector<float> w;
        SafetensorsFile* sh = nullptr; STEntry e;
        if (find_tensor("lm_head.weight", &sh, &e)) {
            read_f32("lm_head.weight", w);
            upload_bf16_as_nf4(w.data(), cfg_.vocab, cfg_.d_model, lm_head_, ctx_->stream);
        } else {
            std::cerr << "Note: lm_head.weight absent; tying to embed_tokens\n";
            // Copy embed's NF4 bytes over
            cudaMemcpyAsync(lm_head_.data, embed_.data, embed_.bytes,
                            cudaMemcpyDeviceToDevice, ctx_->stream);
        }
    }

    // Per-layer weights
    for (int i = 0; i < cfg_.n_layers; ++i) {
        auto& L = layers_[i];
        std::string p = "model.layers." + std::to_string(i) + ".";
        std::vector<float> w;

        // Norms
        for (auto [name, dst] : std::vector<std::pair<std::string, Tensor*>>{
                {p + "input_layernorm.weight", &L.norm1},
                {p + "post_attention_layernorm.weight", &L.norm2}}) {
            SafetensorsFile* sh = nullptr; STEntry e;
            if (!find_tensor(name, &sh, &e)) { std::cerr << "Missing " << name << "\n"; return false; }
            std::vector<uint8_t> raw(e.data_end - e.data_begin);
            sh->read(e, raw.data(), raw.size());
            upload_bf16(raw.data(), raw.size(), *dst, ctx_->stream);
        }

        // Q, K, V, O — Qwen2.5 stores q_proj, k_proj, v_proj separately.
        // We fuse QKV into attn_qkv [3*d_model, d_model] for one GEMV call.
        std::vector<float> q, k, v, o;
        if (!read_f32(p + "self_attn.q_proj.weight", q)) { std::cerr << "Missing q_proj " << i << "\n"; return false; }
        if (!read_f32(p + "self_attn.k_proj.weight", k)) { std::cerr << "Missing k_proj " << i << "\n"; return false; }
        if (!read_f32(p + "self_attn.v_proj.weight", v)) { std::cerr << "Missing v_proj " << i << "\n"; return false; }
        if (!read_f32(p + "self_attn.o_proj.weight", o)) { std::cerr << "Missing o_proj " << i << "\n"; return false; }

        int64_t q_rows = q.size() / cfg_.d_model;
        int64_t k_rows = k.size() / cfg_.d_model;
        int64_t v_rows = v.size() / cfg_.d_model;
        std::vector<float> qkv_fused;
        qkv_fused.reserve(q.size() + k.size() + v.size());
        qkv_fused.insert(qkv_fused.end(), q.begin(), q.end());
        qkv_fused.insert(qkv_fused.end(), k.begin(), k.end());
        qkv_fused.insert(qkv_fused.end(), v.begin(), v.end());
        upload_bf16_as_nf4(qkv_fused.data(), q_rows + k_rows + v_rows, cfg_.d_model, L.attn_qkv, ctx_->stream);
        upload_bf16_as_nf4(o.data(), cfg_.d_model, cfg_.d_model, L.attn_o, ctx_->stream);

        // MLP
        std::vector<float> g, u, d;
        if (!read_f32(p + "mlp.gate_proj.weight", g)) { std::cerr << "Missing gate_proj " << i << "\n"; return false; }
        if (!read_f32(p + "mlp.up_proj.weight", u))   { std::cerr << "Missing up_proj " << i << "\n"; return false; }
        if (!read_f32(p + "mlp.down_proj.weight", d)) { std::cerr << "Missing down_proj " << i << "\n"; return false; }
        upload_bf16_as_nf4(g.data(), cfg_.d_ff, cfg_.d_model, L.mlp_gate, ctx_->stream);
        upload_bf16_as_nf4(u.data(), cfg_.d_ff, cfg_.d_model, L.mlp_up, ctx_->stream);
        upload_bf16_as_nf4(d.data(), cfg_.d_model, cfg_.d_ff, L.mlp_down, ctx_->stream);

        if ((i + 1) % 4 == 0)
            std::cout << "Loaded layer " << (i + 1) << "/" << cfg_.n_layers << "\n";
    }

    ctx_->sync();
    return true;
}

// Helper: run one NF4 GEMV into y (y must be zeroed first)
static void gemv(const Tensor& W, int rows, int cols, const void* x_bf16,
                 void* y_bf16, cudaStream_t s) {
    launch_zero(y_bf16, (size_t)rows * 2, s);
    // W layout: [0..rows*nblocks*32) = packed, [rows*nblocks*32..) = scales (bf16)
    int nblocks = (cols + 63) / 64;
    size_t packed_bytes = (size_t)rows * nblocks * 32;
    const uint8_t* packed = static_cast<const uint8_t*>(W.data);
    const uint16_t* scales = reinterpret_cast<const uint16_t*>(packed + packed_bytes);
    launch_gemv_nf4(packed, scales, x_bf16, y_bf16, rows, cols, s);
}

std::vector<float> Model::forward(int token_id, int pos) {
    cudaStream_t s = ctx_->stream;
    int H  = cfg_.n_heads;
    int HK = cfg_.n_kv_heads;
    int HD = cfg_.d_model / H;

    // 1) Embedding lookup into x_
    {
        int nblocks = (cfg_.d_model + 63) / 64;
        size_t packed_bytes = (size_t)cfg_.vocab * nblocks * 32;
        const uint8_t* table = static_cast<const uint8_t*>(embed_.data);
        const uint16_t* scales = reinterpret_cast<const uint16_t*>(table + packed_bytes);
        launch_embed_nf4(table, scales, token_id, cfg_.d_model, x_.data, s);
    }

    for (int i = 0; i < cfg_.n_layers; ++i) {
        auto& L = layers_[i];

        // 2) RMSNorm
        launch_rmsnorm(x_.data, L.norm1.data, x_norm_.data, cfg_.d_model, cfg_.rms_eps, s);

        // 3) QKV GEMV
        gemv(L.attn_qkv, 3 * cfg_.d_model, cfg_.d_model, x_norm_.data, qkv_.data, s);

        // Split qkv into q_, k_, v_ regions
        __nv_bfloat16* qkv_p = static_cast<__nv_bfloat16*>(qkv_.data);
        int q_dim = H * HD, k_dim = HK * HD, v_dim = HK * HD;
        // q = qkv[0..q_dim), k = qkv[q_dim..q_dim+k_dim), v = qkv[q_dim+k_dim..)
        launch_zero(q_.data, (size_t)q_dim * 2, s);
        launch_zero(k_.data, (size_t)k_dim * 2, s);
        launch_zero(v_.data, (size_t)v_dim * 2, s);
        cudaMemcpyAsync(q_.data, qkv_p, (size_t)q_dim * 2, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(k_.data, qkv_p + q_dim, (size_t)k_dim * 2, cudaMemcpyDeviceToDevice, s);
        cudaMemcpyAsync(v_.data, qkv_p + q_dim + k_dim, (size_t)v_dim * 2, cudaMemcpyDeviceToDevice, s);

        // 4) RoPE on Q and K
        launch_rope_qk(q_.data, k_.data, H, HK, HD, pos, cfg_.rope_theta, s);

        // 5) KV cache append at position pos
        for (int h = 0; h < HK; ++h) {
            __nv_bfloat16* kdst = kv_.k_ptr(i, h, pos);
            __nv_bfloat16* vdst = kv_.v_ptr(i, h, pos);
            const __nv_bfloat16* ksrc = static_cast<const __nv_bfloat16*>(k_.data) + h * HD;
            const __nv_bfloat16* vsrc = static_cast<const __nv_bfloat16*>(v_.data) + h * HD;
            cudaMemcpyAsync(kdst, ksrc, (size_t)HD * 2, cudaMemcpyDeviceToDevice, s);
            cudaMemcpyAsync(vdst, vsrc, (size_t)HD * 2, cudaMemcpyDeviceToDevice, s);
        }

        // 6) SDPA decode: Q against KV[0..pos] for this layer
        // Compute per-head base pointers into kv cache
        const __nv_bfloat16* k_layer_base = kv_.k_ptr(i, 0, 0);
        const __nv_bfloat16* v_layer_base = kv_.v_ptr(i, 0, 0);
        launch_sdpa_decode(q_.data, k_layer_base, v_layer_base, attn_out_.data,
                           H, HK, HD, pos, cfg_.max_seq, s);

        // 7) O projection
        gemv(L.attn_o, cfg_.d_model, cfg_.d_model, attn_out_.data, attn_proj_.data, s);

        // 8) Residual
        launch_add_bf16(x_.data, attn_proj_.data, cfg_.d_model, s);

        // 9) RMSNorm 2
        launch_rmsnorm(x_.data, L.norm2.data, x_norm_.data, cfg_.d_model, cfg_.rms_eps, s);

        // 10) MLP: gate, up, silu(gate)*up, down
        gemv(L.mlp_gate, cfg_.d_ff, cfg_.d_model, x_norm_.data, gate_.data, s);
        gemv(L.mlp_up,   cfg_.d_ff, cfg_.d_model, x_norm_.data, up_.data, s);
        launch_silu_bf16(gate_.data, cfg_.d_ff, s);
        cudaMemcpyAsync(mlp_mid_.data, gate_.data, (size_t)cfg_.d_ff * 2,
                        cudaMemcpyDeviceToDevice, s);
        launch_mul_bf16(mlp_mid_.data, up_.data, cfg_.d_ff, s);
        gemv(L.mlp_down, cfg_.d_model, cfg_.d_ff, mlp_mid_.data, mlp_down_.data, s);

        // 11) Residual
        launch_add_bf16(x_.data, mlp_down_.data, cfg_.d_model, s);
    }

    // 12) Final norm
    launch_rmsnorm(x_.data, final_norm_.data, x_norm_.data, cfg_.d_model, cfg_.rms_eps, s);

    // 13) lm_head
    gemv(lm_head_, cfg_.vocab, cfg_.d_model, x_norm_.data, logits_.data, s);

    // 14) Copy logits to host as FP32
    std::vector<uint16_t> logits_bf16(cfg_.vocab);
    cudaMemcpyAsync(logits_bf16.data(), logits_.data, (size_t)cfg_.vocab * 2,
                    cudaMemcpyDeviceToHost, s);
    ctx_->sync();

    std::vector<float> logits_f32(cfg_.vocab);
    for (int i = 0; i < cfg_.vocab; ++i) {
        __nv_bfloat16 bf;
        memcpy(&bf, &logits_bf16[i], 2);
        logits_f32[i] = __bfloat162float(bf);
    }
    return logits_f32;
}
