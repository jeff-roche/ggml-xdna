// Weighted RMSNorm and Q8_1 activation packing for one token row.
#include <stdint.h>
#include "q4_xdna2_layout.h"

// Peano cannot lower an FP32 copysign. Keep the integer rounding boundary
// separate so LLVM does not turn the sign-bit handling back into that intrinsic.
[[gnu::noinline]] static uint32_t half_round_bits(uint32_t bits) {
    // Keep the half rounding of both Q8_1 metadata values, including ties.
    const uint32_t magnitude = bits & 0x7fffffff;
    const uint32_t sign = bits & 0x80000000;
    const uint32_t exponent = magnitude >> 23;
    if (exponent < 102) {
        return sign;
    }
    if (exponent < 113) {
        const uint32_t significand = (bits & 0x7fffff) | 0x800000;
        const uint32_t shift = 126 - exponent;
        const uint32_t rounded = (significand + (1u << (shift - 1)) - 1 + ((significand >> shift) & 1)) >> shift;
        if (rounded == 0) {
            return sign;
        }
        const uint32_t leading = 31 - __builtin_clz(rounded);
        const uint32_t fraction = (rounded << (23 - leading)) & 0x7fffff;
        return sign | ((103 + leading) << 23) | fraction;
    }
    const uint32_t rounded = (magnitude + 0xfff + ((magnitude >> 13) & 1)) & 0x7fffe000;
    return (rounded >= 0x47800000 ? 0x7f800000 : rounded) | sign;
}

static float half_round(float value) {
    return __builtin_bit_cast(float, half_round_bits(__builtin_bit_cast(uint32_t, value)));
}

[[gnu::noinline]] static bool finite_bits(uint32_t bits) {
    return (bits & 0x7f800000) != 0x7f800000;
}

static bool is_finite(float value) {
    return finite_bits(__builtin_bit_cast(uint32_t, value));
}

static float reciprocal_sqrt(float value) {
    // The positive, finite RMS argument has already been checked.
    const uint32_t bits = __builtin_bit_cast(uint32_t, value);
    float estimate = __builtin_bit_cast(float, 0x5f375a86u - (bits >> 1));
    for (unsigned i = 0; i < 4; ++i) {
        estimate *= 1.5f - (0.5f * value * estimate) * estimate;
    }
    return estimate;
}

static int round_even(float value) {
    const int whole = (int)value;
    const float fraction = value - whole;
    if (fraction > 0.5f || (fraction == 0.5f && whole % 2 != 0)) {
        return whole + 1;
    }
    if (fraction < -0.5f || (fraction == -0.5f && whole % 2 != 0)) {
        return whole - 1;
    }
    return whole;
}

static void pack_group(const float * row, q4_xdna2_activation_row_t & out, unsigned group, bool finite) {
    float maximum = 0.0f;
    for (unsigned i = 0; i < Q4_XDNA2_GROUP_SIZE; ++i) {
        const float magnitude = __builtin_fabsf(row[i]);
        if (magnitude > maximum) {
            maximum = magnitude;
        }
        finite &= is_finite(row[i]);
    }
    const float d = maximum / 127.0f;
    const float gain = d == 0.0f ? 0.0f : 1.0f / d;
    finite &= is_finite(gain);
    int sum = 0;
    for (unsigned i = 0; i < Q4_XDNA2_GROUP_SIZE; ++i) {
        const int q = finite ? round_even(row[i] * gain) : 0;
        out.values[group * Q4_XDNA2_GROUP_SIZE + i] = (int8_t)q;
        sum += q;
    }
    out.scales[group] = finite ? half_round(d) : __builtin_nanf("");
    out.scaled_sums[group] = finite ? half_round(d * sum) : __builtin_nanf("");
}

extern "C" void q4_xdna2_rmsnorm_pack(
    const float * __restrict x, const float * __restrict gamma,
    q4_xdna2_activation_row_t * __restrict output, uint32_t epsilon_bits
) {
    const float epsilon = __builtin_bit_cast(float, epsilon_bits);
    float square_sum = 0.0f;
    for (unsigned i = 0; i < Q4_XDNA2_RMS_WIDTH; ++i) {
        square_sum += x[i] * x[i];
    }
    const float mean = square_sum / Q4_XDNA2_RMS_WIDTH + epsilon;
    const bool valid = is_finite(mean) && mean >= 0x1p-126f;
    const float inv = valid ? reciprocal_sqrt(mean) : 0.0f;
    for (unsigned tile = 0; tile < Q4_XDNA2_RMS_WIDTH / Q4_XDNA2_TILE_K; ++tile) {
        auto & out = output[tile];
        for (unsigned group = 0; group < 2; ++group) {
            const unsigned offset = tile * Q4_XDNA2_TILE_K + group * Q4_XDNA2_GROUP_SIZE;
            float row[Q4_XDNA2_GROUP_SIZE];
            for (unsigned i = 0; i < Q4_XDNA2_GROUP_SIZE; ++i) {
                row[i] = (x[offset + i] * inv) * gamma[offset + i];
            }
            pack_group(row, out, group, valid);
        }
    }
}

static float exp_negative_abs(float absolute) {
    if (absolute >= 80.0f) {
        return 0.0f;
    }
    // Range reduction limits the polynomial to [-ln(2)/2, ln(2)/2].
    const uint32_t exponent = (uint32_t)(absolute * 1.4426950409f + 0.5f);
    const float remainder = (exponent * 0.693145751953125f - absolute) + exponent * 1.4286067653e-6f;
    const float polynomial = 1.0f + remainder * (1.0f + remainder * (0.5f + remainder *
        (1.0f / 6.0f + remainder * (1.0f / 24.0f + remainder * (1.0f / 120.0f + remainder / 720.0f)))));
    return __builtin_bit_cast(float, (127u - exponent) << 23) * polynomial;
}

extern "C" void q4_xdna2_swiglu_pack(
    const float * __restrict gate, const float * __restrict up, q4_xdna2_activation_row_t * __restrict output
) {
    for (unsigned token = 0; token < Q4_XDNA2_TILE_M; ++token) {
        for (unsigned group = 0; group < 2; ++group) {
            const unsigned offset = token * Q4_XDNA2_TILE_K + group * Q4_XDNA2_GROUP_SIZE;
            float row[Q4_XDNA2_GROUP_SIZE];
            bool valid = true;
            for (unsigned i = 0; i < Q4_XDNA2_GROUP_SIZE; ++i) {
                const float g = gate[offset + i];
                const float u = up[offset + i];
                if (is_finite(g) && is_finite(u)) {
                    const float exp = exp_negative_abs(__builtin_fabsf(g));
                    const float silu = (g < 0.0f ? g * exp : g) / (1.0f + exp);
                    row[i] = silu * u;
                } else {
                    valid = false;
                    row[i] = 0.0f;
                }
            }
            pack_group(row, output[token], group, valid);
        }
    }
}
