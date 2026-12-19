// AIE2P Q4_XDNA2 Tiled GEMM Micro-Kernel
// Single source of truth for tile layout: crates/q4-xdna2-abi/include/q4_xdna2_layout.h

#include <stdint.h>
#include <stddef.h>
#include "q4_xdna2_layout.h"

static inline float f16_bits_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + (127 - 15)) << 23) | (mant << 13);
    }
    union { uint32_t u; float f; } v;
    v.u = bits;
    return v.f;
}

extern "C" {

// Accumulates C[64, 64] += dequant(A_i8[64, 64], a_scale) * dequant(W_tile[64, 64])
// using the affine epilogue:
//   acc = dot(A_i8, W_u4) * (a_scale * w_scale) + sum(A_i8) * (a_scale * w_min)
void q4_xdna2_gemm_tile_64x64(
    const int8_t * __restrict a_i8,         // [64, 64] row-major (M=64, K=64)
    const float  * __restrict a_scales,     // [64] per-token activation scale
    const int32_t * __restrict a_group_sum, // [64, 2] per-32-element sum(A_i8)
    const q4_xdna2_tile_t * __restrict w,   // 64x64 Q4_XDNA2 super-tile (2560 bytes)
    float * __restrict c_acc                // [64, 64] row-major FP32 accumulator
) {
    for (uint32_t m = 0; m < 64; ++m) {
        const int8_t * a_row = a_i8 + m * 64;
        const float a_sc = a_scales[m];
        const float sum_g0 = (float)a_group_sum[m * 2 + 0];
        const float sum_g1 = (float)a_group_sum[m * 2 + 1];
        float * c_row = c_acc + m * 64;

        for (uint32_t n = 0; n < 64; ++n) {
            const uint32_t mb_n = n >> 3;
            const uint32_t in_n = n & 7u;

            int32_t dot0 = 0;
            for (uint32_t mb_k = 0; mb_k < 4; ++mb_k) {
                const uint32_t mb_idx = mb_n * 8u + mb_k;
                const uint8_t * qw = w->qweights + mb_idx * 32u + in_n * 4u;
                const int8_t * ak = a_row + mb_k * 8u;
                for (uint32_t b = 0; b < 4; ++b) {
                    const uint8_t byte = qw[b];
                    dot0 += (int32_t)ak[b * 2 + 0] * (int32_t)(byte & 0x0Fu);
                    dot0 += (int32_t)ak[b * 2 + 1] * (int32_t)((byte >> 4) & 0x0Fu);
                }
            }

            int32_t dot1 = 0;
            for (uint32_t mb_k = 4; mb_k < 8; ++mb_k) {
                const uint32_t mb_idx = mb_n * 8u + mb_k;
                const uint8_t * qw = w->qweights + mb_idx * 32u + in_n * 4u;
                const int8_t * ak = a_row + mb_k * 8u;
                for (uint32_t b = 0; b < 4; ++b) {
                    const uint8_t byte = qw[b];
                    dot1 += (int32_t)ak[b * 2 + 0] * (int32_t)(byte & 0x0Fu);
                    dot1 += (int32_t)ak[b * 2 + 1] * (int32_t)((byte >> 4) & 0x0Fu);
                }
            }

            const uint32_t g0 = n * 2u + 0u;
            const uint32_t g1 = n * 2u + 1u;
            const float ws0 = f16_bits_to_f32(w->scales[g0]);
            const float wm0 = f16_bits_to_f32(w->mins[g0]);
            const float ws1 = f16_bits_to_f32(w->scales[g1]);
            const float wm1 = f16_bits_to_f32(w->mins[g1]);

            const float val0 = (float)dot0 * (a_sc * ws0) + sum_g0 * (a_sc * wm0);
            const float val1 = (float)dot1 * (a_sc * ws1) + sum_g1 * (a_sc * wm1);
            c_row[n] += val0 + val1;
        }
    }
}

} // extern "C"
