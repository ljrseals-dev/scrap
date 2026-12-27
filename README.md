# scrap

Single-GPU (RTX 3060 12 GB, sm_86) inference engine in **C++20 / CUDA**.

Loads a Qwen2.5-7B-class model in **NF4-64**, streams tokens via an OpenAI-compatible HTTP server, and never imports Python.

## Design goals (from swage lessons)

| We adopt | We reject |
|----------|-----------|
| Native binary, direct cublasLt calls | Rust (use C++20 + CUDA C++) |
| NF4-64 block quantization, BF16 matmul | Their exact kernel layouts |
| Fit-check before load | Their planner heuristics |
| `/v1/chat/completions` + SSE | Their router/JIT complexity |
| Q4_K / Q6_K / Q8_0 + NF4 (v1) | Full GGUF 16 quant types |
| Single GPU v1 | Multi-GPU DiLoCo / NCCL |
| Inference first | GRPO / DPO / vision (v2) |

## Repository layout

```
scrap/
├── CMakeLists.txt
├── include/
│   ├── tensor.h
│   ├── quant.h
│   ├── model.h
│   ├── tokenizer.h
│   ├── cuda_ctx.h
│   └── server.h
├── src/
│   ├── main.cpp
│   ├── tensor.cpp
│   ├── quant.cpp
│   ├── cuda_ctx.cpp
│   ├── model.cpp
│   ├── tokenizer.cpp
│   ├── server.cpp
│   └── kernels.cu
└── third_party/
    ├── nlohmann/json.hpp   # single-header (download)
    └── httplib.h           # single-header (download)
```

## Build

```bash
# Fetch single-header deps
mkdir -p third_party/nlohmann
curl -L https://github.com/nlohmann/json/releases/download/v3.11.3/json.hpp \
  -o third_party/nlohmann/json.hpp
curl -L https://raw.githubusercontent.com/yhirose/cpp-httplib/v0.15.3/httplib.h \
  -o third_party/httplib.h

mkdir build && cd build
cmake .. -DCMAKE_BUILD_TYPE=Release
cmake --build . -j
```

Requires CUDA Toolkit ≥ 12.x and a GPU with compute capability 8.6 (RTX 3060).

## Run

```bash
./scrap /path/to/Qwen2.5-7B-Instruct 8080
```

Then:

```bash
curl http://localhost:8080/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "local",
    "messages": [{"role":"user","content":"Hello"}],
    "stream": true,
    "max_tokens": 128
  }'
```

## Status

| Component | Status | Notes |
|-----------|--------|-------|
| CMake + CUDA 12.x (sm_86) | ✅ | |
| NF4-64 encode/decode | ✅ | Host reference, QLoRA codebook |
| `gemv_nf4_kernel` | ✅ | Correct, slow (atomic-add GEMV) |
| RMSNorm kernel | ✅ | |
| BPE tokenizer (Qwen2.5) | ✅ | |
| OpenAI `/v1/chat/completions` + SSE | ✅ | cpp-httplib |
| Model shape allocation | ✅ | Qwen2.5-7B dims |
| safetensors → NF4 weight loading | ❌ | Next milestone |
| Attention + RoPE + KV cache | ❌ | `forward()` currently returns zeros |
| cuBLASLt prefill path | ❌ | Needed for high tok/s |
| Sampling (top-p / temp / rep-penalty) | ❌ | |

## Next milestones (in order)

1. **`load_weights_from_safetensors()`** — mmap shards, BF16 → NF4 pack per tensor (~150 LOC).
2. **Real `forward()`** — embed → layers (RMSNorm → QKV → RoPE → KV cache → SDPA → O → residual → MLP) → final norm → lm_head (~250 LOC). Kernels already present.
3. Replace `gemv_nf4_kernel` with cuBLASLt GEMM (prefill) + warp-specialized GEMV (decode) for swage-class throughput.

## License

MIT (or choose your own).
