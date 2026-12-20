// AIE2P Q4_XDNA2 Tiled GEMM Micro-Kernel
// Single source of truth for tile layout: crates/q4-xdna2-abi/include/q4_xdna2_layout.h

#include <stdint.h>
#include <stddef.h>
#include "q4_xdna2_layout.h"
#ifdef __AIE_ARCH__
#include <aie_api/aie.hpp>
#endif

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

extern "C" void q4_xdna2_gemm_zero_64x64(float * c_acc) {
    for (size_t i = 0; i < Q4_XDNA2_TILE_M * Q4_XDNA2_TILE_N; ++i) {
        c_acc[i] = 0.0f;
    }
}

struct PlanarActivations {
    const q4_xdna2_activation_tile_t * tile;
    const int8_t * values(unsigned row) const { return tile->values + row * 64; }
    const float * scales(unsigned row) const { return tile->scales + row * 2; }
    const float * sums(unsigned row) const { return tile->scaled_sums + row * 2; }
};

struct RowActivations {
    const q4_xdna2_activation_row_t * rows;
    const int8_t * values(unsigned row) const { return rows[row].values; }
    const float * scales(unsigned row) const { return rows[row].scales; }
    const float * sums(unsigned row) const { return rows[row].scaled_sums; }
};

static inline float affine_dot(const q4_xdna2_tile_t * w, unsigned n,
                               int32_t dot0, int32_t dot1, int32_t sum_q0, int32_t sum_q1,
                               float scale0, float scale1, float sum0, float sum1, float acc) {
    const auto d0 = f16_bits_to_f32(w->scales[n * 2]);
    const auto d1 = f16_bits_to_f32(w->scales[n * 2 + 1]);
    const auto c0 = w->mins[n * 2];
    const auto c1 = w->mins[n * 2 + 1];
    if (c0 & Q4_XDNA2_Q4_K_TAG) {
        const float ws0 = d0 * (c0 & Q4_XDNA2_MULTIPLIER_MASK);
        const float ws1 = d0 * (c1 & Q4_XDNA2_MULTIPLIER_MASK);
        const float wm0 = -d1 * ((c0 >> Q4_XDNA2_MIN_MULTIPLIER_SHIFT) & Q4_XDNA2_MULTIPLIER_MASK);
        const float wm1 = -d1 * ((c1 >> Q4_XDNA2_MIN_MULTIPLIER_SHIFT) & Q4_XDNA2_MULTIPLIER_MASK);
        acc = ((float)dot0 * ws0) * scale0 + (acc + wm0 * sum0);
        acc = ((float)dot1 * ws1) * scale1 + (acc + wm1 * sum1);
    } else {
        acc += ((float)(dot0 - 8 * sum_q0) * d0) * scale0;
        acc += ((float)(dot1 - 8 * sum_q1) * d1) * scale1;
    }
    return acc;
}

// Accumulates the two Q8_1 groups in K order, as in the Vulkan Q4_K GEMM.
template<class Activations>
static void gemm_tile(
    Activations a,
    const q4_xdna2_tile_t * __restrict w,   // 64x64 Q4_XDNA2 super-tile (2560 bytes)
    float * __restrict c_acc                // [64, 64] row-major FP32 accumulator
) {
#ifdef __AIE_ARCH__
    using Mmul = aie::mmul<8, 8, 8, int8, uint8>;
    for (unsigned mb_m = 0; mb_m < 8; ++mb_m) {
        aie::vector<int8, 64> activations[8];
        int32_t sums[8][2] = {};
        for (unsigned mb_k = 0; mb_k < 8; ++mb_k) {
            alignas(64) int8_t gathered[64];
            for (unsigned m = 0; m < 8; ++m) {
                const auto * values = a.values(mb_m * 8 + m) + mb_k * 8;
                for (unsigned k = 0; k < 8; ++k) {
                    gathered[m * 8 + k] = values[k];
                    sums[m][mb_k / 4] += values[k];
                }
            }
            activations[mb_k] = aie::load_v<64>(gathered);
        }
        for (unsigned mb_n = 0; mb_n < 8; ++mb_n) {
            Mmul dot[2];
            for (unsigned mb_k = 0; mb_k < 8; ++mb_k) {
                const auto * weights = w->qweights + (mb_n * 8 + mb_k) * 32;
                const auto packed = aie::load_v<64>(reinterpret_cast<const uint4 *>(weights));
                const auto unpacked = aie::transpose(packed.unpack(), 8, 8);
                if ((mb_k % 4) == 0) {
                    dot[mb_k / 4].mul(activations[mb_k], unpacked);
                } else {
                    dot[mb_k / 4].mac(activations[mb_k], unpacked);
                }
            }
            alignas(64) int32_t dot0[64], dot1[64];
            aie::store_v(dot0, dot[0].to_vector<int32>());
            aie::store_v(dot1, dot[1].to_vector<int32>());
            for (unsigned m = 0; m < 8; ++m) {
                const unsigned token = mb_m * 8 + m;
                auto * out = c_acc + token * 64 + mb_n * 8;
                for (unsigned n = 0; n < 8; ++n) {
                    out[n] = affine_dot(w, mb_n * 8 + n, dot0[m * 8 + n], dot1[m * 8 + n],
                                        sums[m][0], sums[m][1], a.scales(token)[0], a.scales(token)[1],
                                        a.sums(token)[0], a.sums(token)[1], out[n]);
                }
            }
        }
    }
#else
    for (uint32_t m = 0; m < 64; ++m) {
        const int8_t * a_row = a.values(m);
        const float scale0 = a.scales(m)[0];
        const float scale1 = a.scales(m)[1];
        const float sum0 = a.sums(m)[0];
        const float sum1 = a.sums(m)[1];
        int32_t sum_q0 = 0, sum_q1 = 0;
        for (uint32_t k = 0; k < Q4_XDNA2_GROUP_SIZE; ++k) {
            sum_q0 += a_row[k];
            sum_q1 += a_row[Q4_XDNA2_GROUP_SIZE + k];
        }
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

            c_row[n] = affine_dot(w, n, dot0, dot1, sum_q0, sum_q1, scale0, scale1, sum0, sum1, c_row[n]);
        }
    }
#endif
}

extern "C" void q4_xdna2_gemm_tile_64x64(
    const q4_xdna2_activation_tile_t * a, const q4_xdna2_tile_t * w, float * c_acc
) {
    gemm_tile(PlanarActivations{a}, w, c_acc);
}

extern "C" void q4_xdna2_gemm_tile_64x64_rows(
    const q4_xdna2_activation_row_t * a, const q4_xdna2_tile_t * w, float * c_acc
) {
    gemm_tile(RowActivations{a}, w, c_acc);
}
