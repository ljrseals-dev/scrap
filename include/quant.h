#pragma once
#include <cstdint>

extern __constant__ float kNF4[16];

// Host-side decode of one NF4 block (64 weights -> 64 floats)
void nf4_decode_block_host(const uint8_t* packed, uint16_t absmax_bf16, float* out64);
// Encode 64 floats -> 32 bytes + bf16 absmax (for loaders that need it)
void nf4_encode_block_host(const float* in64, uint8_t* packed, uint16_t* absmax_bf16);
