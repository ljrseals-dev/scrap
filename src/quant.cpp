#include "quant.h"
#include <cuda_bf16.h>
#include <cmath>
#include <cstring>

__constant__ float kNF4[16] = {
    -1.0f, -0.6961928009986877f, -0.5250730514526367f, -0.39491748809814453f,
    -0.28444138169288635f, -0.18477343022823334f, -0.09105003625154495f, 0.0f,
     0.07958029955625534f,  0.16093020141124725f,  0.24611230194568634f, 0.33791524171829224f,
     0.44070982933044434f,  0.5626170039176941f,   0.7229568362236023f,  1.0f
};

void nf4_decode_block_host(const uint8_t* packed, uint16_t absmax_bf16, float* out64) {
    __nv_bfloat16 bf; memcpy(&bf, &absmax_bf16, 2);
    float absmax = __bfloat162float(bf);
    for (int i = 0; i < 32; ++i) {
        uint8_t byte = packed[i];
        out64[2*i]   = kNF4[byte & 0x0F] * absmax;
        out64[2*i+1] = kNF4[(byte >> 4) & 0x0F] * absmax;
    }
}

void nf4_encode_block_host(const float* in64, uint8_t* packed, uint16_t* absmax_bf16) {
    float absmax = 0.0f;
    for (int i = 0; i < 64; ++i) absmax = fmaxf(absmax, fabsf(in64[i]));
    __nv_bfloat16 bf = __float2bfloat16(absmax);
    memcpy(absmax_bf16, &bf, 2);

    float inv = absmax > 0 ? 1.0f / absmax : 0.0f;
    for (int i = 0; i < 32; ++i) {
        int best_lo = 0, best_hi = 0;
        float v_lo = in64[2*i]   * inv;
        float v_hi = in64[2*i+1] * inv;
        float d_lo = 1e9f, d_hi = 1e9f;
        for (int k = 0; k < 16; ++k) {
            float d = fabsf(kNF4[k] - v_lo); if (d < d_lo) { d_lo = d; best_lo = k; }
            d = fabsf(kNF4[k] - v_hi);        if (d < d_hi) { d_hi = d; best_hi = k; }
        }
        packed[i] = static_cast<uint8_t>((best_hi << 4) | best_lo);
    }
}
