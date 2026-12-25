// AIE2P Q4_XDNA2 Tiled GEMM Micro-Kernel
// Single source of truth for tile layout: crates/q4-xdna2-abi/include/q4_xdna2_layout.h

#include <stdint.h>
#include <stddef.h>
#include "q4_xdna2_layout.h"
#ifdef __AIE_ARCH__
#include <utility>
#include <aie_api/aie.hpp>
#endif

#ifdef Q4_XDNA2_PROFILE_PHASES
enum Phase { Total, Decode, Unpack, Pack, Multiply, Epilogue, InputFifo, OutputAcquire, OutputClear, OutputFinalize };
static uint64_t fifo_start;

[[gnu::noinline]] static uint64_t cycle_stamp() { return get_cycles(); }

[[gnu::noinline]] static void record_phase(float * c, Phase phase, uint64_t elapsed) {
    auto * slot = c + Q4_XDNA2_TILE_M * Q4_XDNA2_TILE_N + 2 * phase;
    uint64_t sum;
    __builtin_memcpy(&sum, slot, sizeof(sum));
    sum += elapsed;
    __builtin_memcpy(slot, &sum, sizeof(sum));
}

extern "C" void q4_xdna2_mark_fifo() { fifo_start = cycle_stamp(); }

extern "C" void q4_xdna2_record_fifo(float * c) {
    record_phase(c, InputFifo, cycle_stamp() - fifo_start);
}
#define PHASE_BEGIN(name) const auto name = cycle_stamp()
#define PHASE_END(c, phase, name) record_phase(c, phase, cycle_stamp() - name)
#else
#define PHASE_BEGIN(name)
#define PHASE_END(c, phase, name)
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

template<unsigned Rows>
static void clear_output(float * c) {
#ifdef __AIE_ARCH__
    const auto zero = aie::zeros<float, 16>();
    for (unsigned i = 0; i < Rows * Q4_XDNA2_TILE_N; i += 16) {
        aie::store_v(c + i, zero);
    }
#else
    for (unsigned i = 0; i < Rows * Q4_XDNA2_TILE_N; ++i) {
        c[i] = 0.0f;
    }
#endif
}

template<unsigned Rows>
static void finalize_output([[maybe_unused]] float * c) {
#ifdef __AIE_ARCH__
    // C accumulates as [token block][column block][token lane][column lane].
    // Transpose the middle 8x8 of eight-float vectors in place before DMA.
    for (unsigned row = 0; row < Rows; row += 8) {
        auto * block = c + row * Q4_XDNA2_TILE_N;
        for (unsigned i = 0; i < 8; ++i) {
            for (unsigned j = i + 1; j < 8; ++j) {
                auto * left = block + (i * 8 + j) * 8;
                auto * right = block + (j * 8 + i) * 8;
                const auto a = aie::load_v<8>(left);
                aie::store_v(left, aie::load_v<8>(right));
                aie::store_v(right, a);
            }
        }
    }
#endif
}

extern "C" void q4_xdna2_gemm_zero_64x64(float * c_acc) {
#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
    aie::set_rounding(aie::rounding_mode::conv_even);
#endif
#ifdef Q4_XDNA2_PROFILE_PHASES
    const auto clear_start = cycle_stamp();
    const auto waited = clear_start - fifo_start;
#endif
    clear_output<Q4_XDNA2_TILE_M>(c_acc);
#ifdef Q4_XDNA2_PROFILE_WORDS
    __builtin_memset(c_acc + Q4_XDNA2_TILE_M * Q4_XDNA2_TILE_N, 0, Q4_XDNA2_PROFILE_WORDS * sizeof(float));
#endif
#ifdef Q4_XDNA2_PROFILE_PHASES
    PHASE_END(c_acc, OutputClear, clear_start);
    record_phase(c_acc, OutputAcquire, waited);
#endif
}

extern "C" void q4_xdna2_gemm_finalize_64x64(float * c) {
    PHASE_BEGIN(finalize_start);
    finalize_output<Q4_XDNA2_TILE_M>(c);
    PHASE_END(c, OutputFinalize, finalize_start);
}

struct PlanarActivations {
    static constexpr unsigned alignment = 32;
    const q4_xdna2_activation_tile_t * tile;
    unsigned row_offset = 0;
    const int8_t * values(unsigned row) const { return tile->values + (row_offset + row) * 64; }
    const float * scales(unsigned row) const { return tile->scales + (row_offset + row) * 2; }
    const float * sums(unsigned row) const { return tile->scaled_sums + (row_offset + row) * 2; }
};

struct RowActivations {
    static constexpr unsigned alignment = 16;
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

#ifdef __AIE_ARCH__
template<unsigned Lanes>
static inline auto small_int_to_float(const aie::vector<int32, Lanes> & v) {
    // At exponent 23 the FP32 bit pattern's low bits count exact integers.
    // The midpoint leaves room for signed Q4 dot products as well.
    const auto shifted = aie::add(v, int32{0x4b400000}).template cast_to<float>();
    if constexpr (Lanes == 32) {
        // Keep the exact subtraction constant in vector registers so it
        // doesn't occupy an accumulator across the integer dot product.
        const auto bias = aie::broadcast<uint16, 32>(0x4b40).cast_to<bfloat16>();
        const auto one = aie::broadcast<uint16, 32>(0x3f80).cast_to<bfloat16>();
        const auto acc = aie::accum<accfloat, 32>(shifted).to_native();
        return aie::accum<accfloat, 32>(msc_elem_32(bias, one, acc)).template to_vector<float>();
    } else {
        return aie::sub(shifted, 12582912.0f);
    }
}

struct HalfFactor {
    aie::vector<uint16, 16> significand;
    aie::vector<int32, 16> exponent_adjust;
    aie::vector<int32, 16> sign;
    aie::mask<16> invalid;

    explicit HalfFactor(const aie::vector<uint16, 16> & half) {
        const auto exp = aie::bit_and(uint16{31}, aie::downshift(half, 10));
        const auto mantissa = aie::bit_and(uint16{1023}, half);
        significand = aie::select(mantissa, aie::bit_or(uint16{1024}, mantissa), aie::neq(exp, uint16{0}));
        exponent_adjust = aie::upshift(aie::sub(aie::max(exp, uint16{1}).unpack().cast_to<int32>(), int32{25}), 23);
        sign = aie::upshift(aie::bit_and(uint16{0x8000}, half).unpack(), 16).cast_to<int32>();
        invalid = aie::eq(exp, uint16{31});
    }

    auto scaled(const aie::vector<uint16, 16> & coeff) const {
        // 11-bit significand times a six-bit multiplier fits exactly in FP32.
        // Apply the base-2 exponent to its bit pattern after exact conversion.
        const auto mag = aie::mul(significand, coeff).to_vector<int32>();
        const auto bits = aie::add(small_int_to_float(mag).cast_to<int32>(), exponent_adjust);
        const auto signed_bits = aie::bit_or(aie::select(bits, int32{0}, aie::eq(mag, int32{0})), sign);
        // Nonfinite factors must reach the output watchdog, even with a zero coefficient.
        return aie::select(signed_bits, int32{0x7fc00000}, invalid).cast_to<float>();
    }
};

#ifdef Q4_XDNA2_BF16_ACC32
using WeightFactor = bfloat16;

template<unsigned Lanes>
static auto weight_factor(const aie::vector<float, Lanes> & v) {
    return aie::accum<accfloat, Lanes>(v).template to_vector<bfloat16>();
}
#else
using WeightFactor = float;

template<unsigned Lanes>
static auto weight_factor(const aie::vector<float, Lanes> & v) { return v; }
#endif

struct WeightMetadata {
    alignas(64) WeightFactor scales[2][64], mins[2][64];
    alignas(64) int8_t zeros[64][8];
#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
    bool finite = true;
#endif
};

[[gnu::noinline]] static void decode_weights(const q4_xdna2_tile_t * w, WeightMetadata & out) {
    for (unsigned n = 0; n < 64; n += 16) {
        const auto factors = aie::load_v<32>(w->scales + n * 2);
        const auto coefficients = aie::load_v<32>(w->mins + n * 2);
        const auto c0 = aie::filter_even(coefficients);
        const auto c1 = aie::filter_odd(coefficients);
        const auto is_k = aie::neq(aie::bit_and(uint16{Q4_XDNA2_Q4_K_TAG}, c0), uint16{0});
        const HalfFactor d0(aie::filter_even(factors));
        const HalfFactor d1(aie::filter_odd(factors));
#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
        out.finite &= (d0.invalid.to_uint32() | d1.invalid.to_uint32()) == 0;
#endif
        const auto scale0 = aie::bit_and(uint16{Q4_XDNA2_MULTIPLIER_MASK}, c0);
        const auto scale1 = aie::bit_and(uint16{Q4_XDNA2_MULTIPLIER_MASK}, c1);
        const auto min0 = aie::bit_and(uint16{Q4_XDNA2_MULTIPLIER_MASK},
                                      aie::downshift(c0, Q4_XDNA2_MIN_MULTIPLIER_SHIFT));
        const auto min1 = aie::bit_and(uint16{Q4_XDNA2_MULTIPLIER_MASK},
                                      aie::downshift(c1, Q4_XDNA2_MIN_MULTIPLIER_SHIFT));
        const auto one = aie::broadcast<uint16, 16>(1);
        aie::store_v(out.scales[0] + n, weight_factor(d0.scaled(aie::select(one, scale0, is_k))));
        aie::store_v(out.scales[1] + n, weight_factor(aie::select(d1.scaled(one), d0.scaled(scale1), is_k)));
        aie::store_v(out.mins[0] + n, weight_factor(aie::select(0.0f, aie::neg(d1.scaled(min0)), is_k)));
        aie::store_v(out.mins[1] + n, weight_factor(aie::select(0.0f, aie::neg(d1.scaled(min1)), is_k)));
        // Each column's centering value is repeated across its eight K lanes.
        // Replicate pairs of bytes in vectors instead of writing one row at a time.
        const auto center = aie::select(uint16{0x0808}, uint16{0}, is_k);
        const auto [low, high] = aie::interleave_zip(center, center, 1);
        const auto [q0, q1] = aie::interleave_zip(low, low, 2);
        const auto [q2, q3] = aie::interleave_zip(high, high, 2);
        aie::store_v(out.zeros[n], q0.cast_to<int8>());
        aie::store_v(out.zeros[n + 4], q1.cast_to<int8>());
        aie::store_v(out.zeros[n + 8], q2.cast_to<int8>());
        aie::store_v(out.zeros[n + 12], q3.cast_to<int8>());
    }
}

// Center Q4_0 nibbles before the dot so they do not need a rounded Q8_1 sum.
[[gnu::noinline]] static void unpack_weights(
    const q4_xdna2_tile_t * w, unsigned nb, unsigned group, int8_t * packed, const int8_t * zeros
) {
    const auto zero = aie::load_v<64>(zeros);
    for (unsigned kb = 0; kb < 4; ++kb) {
        const auto * weights = w->qweights + (nb * 8 + group * 4 + kb) * 32;
        const auto q = aie::load_v<64>(reinterpret_cast<const uint4 *>(weights));
        const auto centered = aie::sub(q.unpack().cast_to<int8>(), zero);
        aie::store_v(packed + kb * 64, aie::transpose(centered, 8, 8));
    }
}

template<unsigned Rows, class Activations>
[[gnu::noinline]] static void pack_activation_group(Activations a, unsigned group, int8_t * packed) {
    const auto load_row = [&](unsigned row) {
        const auto * src = a.values(row) + group * 32;
        if constexpr (Activations::alignment == 32) {
            return aie::load_v<32>(src);
        } else {
            return aie::load_unaligned_v<32>(src, Activations::alignment);
        }
    };
    for (unsigned mb = 0; mb < Rows / 8; ++mb) {
        const unsigned row = mb * 8;
        // First interleave 8-byte K lanes across pairs of rows, then
        // interleave pairs across groups of four rows. A final concat gives
        // four contiguous 8x8 row-major operands for the K=32 dot.
        const auto [p01lo, p01hi] = aie::interleave_zip(load_row(row), load_row(row + 1), 8);
        const auto [p23lo, p23hi] = aie::interleave_zip(load_row(row + 2), load_row(row + 3), 8);
        const auto [p45lo, p45hi] = aie::interleave_zip(load_row(row + 4), load_row(row + 5), 8);
        const auto [p67lo, p67hi] = aie::interleave_zip(load_row(row + 6), load_row(row + 7), 8);
        const auto [top0, top1] = aie::interleave_zip(p01lo, p23lo, 16);
        const auto [top2, top3] = aie::interleave_zip(p01hi, p23hi, 16);
        const auto [bot0, bot1] = aie::interleave_zip(p45lo, p67lo, 16);
        const auto [bot2, bot3] = aie::interleave_zip(p45hi, p67hi, 16);
        auto * dst = packed + mb * 4 * 64;
        aie::store_v(dst, aie::concat(top0, bot0));
        aie::store_v(dst + 64, aie::concat(top1, bot1));
        aie::store_v(dst + 128, aie::concat(top2, bot2));
        aie::store_v(dst + 192, aie::concat(top3, bot3));
    }
}

using GroupDot = aie::mmul<8, 8, 8, int8, int8>;

static inline auto dot_group(const int8_t * a, const int8_t * w) {
    // Overlap the two pairs of K blocks and merge their exact integer
    // partial sums before handing a single tile to the affine epilogue.
    GroupDot low, high;
    low.mul(aie::load_v<64>(a), aie::load_v<64>(w));
    high.mul(aie::load_v<64>(a + 128), aie::load_v<64>(w + 128));
    low.mac(aie::load_v<64>(a + 64), aie::load_v<64>(w + 64));
    high.mac(aie::load_v<64>(a + 192), aie::load_v<64>(w + 192));
    return aie::add(low.to_accum(), high.to_accum()).to_vector<int32>();
}

using Acc32Float = aie::accum<accfloat, 32>;

#ifdef Q4_XDNA2_BF16_ACC32
struct alignas(64) AffineOperands {
    bfloat16 scale[32], offset[32];

    void write(const aie::vector<float, 32> & s, const aie::vector<float, 32> & o) {
        aie::store_v(scale, weight_factor(s));
        aie::store_v(offset, weight_factor(o));
    }
};
#else
struct FloatParts {
    aie::vector<bfloat16, 32> hi, lo;

    explicit FloatParts(const aie::vector<float, 32> & value) {
        const auto native = Acc32Float(value).to_native();
        const auto ones = aie::broadcast<uint16, 32>(0x3f80).cast_to<bfloat16>();
        hi = to_v32bfloat16(native);
        lo = to_v32bfloat16(msc_elem_32(hi, ones, native));
    }
};

struct alignas(64) AffineOperands {
    bfloat16 scale_hi[32], scale_lo[32], offset_hi[32], offset_lo[32];

    void write(const aie::vector<float, 32> & scale, const aie::vector<float, 32> & offset) {
        const FloatParts s(scale);
        const FloatParts o(offset);
        aie::store_v(scale_hi, s.hi);
        aie::store_v(scale_lo, s.lo);
        aie::store_v(offset_hi, o.hi);
        aie::store_v(offset_lo, o.lo);
    }
};
#endif

template<unsigned Rows, class Activations>
[[gnu::noinline]] static void prepare_activation_metadata(Activations a, unsigned group, AffineOperands * out) {
    for (unsigned row = 0; row < Rows; row += 4) {
        const auto scale = aie::concat(aie::broadcast<float, 8>(a.scales(row)[group]),
                                       aie::broadcast<float, 8>(a.scales(row + 1)[group]),
                                       aie::broadcast<float, 8>(a.scales(row + 2)[group]),
                                       aie::broadcast<float, 8>(a.scales(row + 3)[group]));
        const auto sum = aie::concat(aie::broadcast<float, 8>(a.sums(row)[group]),
                                     aie::broadcast<float, 8>(a.sums(row + 1)[group]),
                                     aie::broadcast<float, 8>(a.sums(row + 2)[group]),
                                     aie::broadcast<float, 8>(a.sums(row + 3)[group]));
        out[row / 4].write(scale, sum);
    }
}

// Repeat each of eight factors along the eight lanes of its row.
static inline auto repeat_row_factors(const aie::vector<float, 8> & factors) {
    const auto twice = aie::interleave_zip(factors.grow<16>(), factors.grow<16>(), 1).first;
    const auto [first_four, last_four] = aie::interleave_zip(twice, twice, 2);
    const auto [first, second] = aie::interleave_zip(first_four, first_four, 4);
    const auto [third, fourth] = aie::interleave_zip(last_four, last_four, 4);
    return std::pair(aie::concat(first, second), aie::concat(third, fourth));
}

static inline auto repeat_activation_factors(const float * src, unsigned group) {
    const auto pairs = aie::load_v<16>(src);
    return repeat_row_factors(group == 0 ? aie::filter_even(pairs) : aie::filter_odd(pairs));
}

template<unsigned Rows>
[[gnu::noinline]] static void prepare_activation_metadata(PlanarActivations a, unsigned group, AffineOperands * out) {
    for (unsigned row = 0; row < Rows; row += 8) {
        const auto [scale0, scale1] = repeat_activation_factors(a.scales(row), group);
        const auto [sum0, sum1] = repeat_activation_factors(a.sums(row), group);
        out[row / 4].write(scale0, sum0);
        out[row / 4 + 1].write(scale1, sum1);
    }
}

[[gnu::noinline]] static void prepare_weight_metadata(const WeightFactor * scales, const WeightFactor * mins,
                                                     AffineOperands & out) {
    const auto scale = aie::load_v<8>(scales);
    const auto min = aie::load_v<8>(mins);
#ifdef Q4_XDNA2_BF16_ACC32
    aie::store_v(out.scale, aie::concat(scale, scale, scale, scale));
    aie::store_v(out.offset, aie::concat(min, min, min, min));
#else
    out.write(aie::concat(scale, scale, scale, scale), aie::concat(min, min, min, min));
#endif
}

#ifdef Q4_XDNA2_BF16_ACC32
static inline auto affine_quad(const aie::vector<int32, 32> & dot, const float * c, const AffineOperands & a,
                               const aie::vector<bfloat16, 32> & ws, const aie::vector<bfloat16, 32> & wm) {
    const auto scaled = mul_elem_32(weight_factor(small_int_to_float(dot)), ws);
    const auto prior = Acc32Float(aie::load_v<32>(c)).to_native();
    const auto offset = mac_elem_32(aie::load_v<32>(a.offset), wm, prior);
    return Acc32Float(mac_elem_32(to_v32bfloat16(scaled), aie::load_v<32>(a.scale), offset)).to_vector<float>();
}

static inline void add_affine_block(aie::vector<int32, 32> dot0, aie::vector<int32, 32> dot1, float * c,
                                             const AffineOperands * a, const AffineOperands & w) {
    const auto ws = aie::load_v<32>(w.scale);
    const auto wm = aie::load_v<32>(w.offset);
    const auto c0 = affine_quad(dot0, c, a[0], ws, wm);
    const auto c1 = affine_quad(dot1, c + 32, a[1], ws, wm);
    aie::store_v(c, c0);
    aie::store_v(c + 32, c1);
}
#else
static inline FloatParts scale_dot(const aie::vector<int32, 32> & dot,
                                  const aie::vector<bfloat16, 32> & wh,
                                  const aie::vector<bfloat16, 32> & wl) {
    // Each product retains hi*hi + hi*lo + lo*hi in FP32. The activation
    // and weight decompositions are reused across the opposing dimension.
    const FloatParts value(small_int_to_float(dot));
    auto scaled = mul_elem_32(value.lo, wh);
    scaled = mac_elem_32(value.hi, wl, scaled);
    scaled = mac_elem_32(value.hi, wh, scaled);
    return FloatParts(Acc32Float(scaled).to_vector<float>());
}

static inline auto add_affine_quad(const FloatParts & s, const float * c, const AffineOperands & a,
                                   const aie::vector<bfloat16, 32> & mh,
                                   const aie::vector<bfloat16, 32> & ml) {
    const auto ah = aie::load_v<32>(a.offset_hi);
    const auto prior = aie::load_v<32>(c);
    auto offset = mac_elem_32(aie::load_v<32>(a.offset_lo), mh, Acc32Float(prior).to_native());
    offset = mac_elem_32(ah, ml, offset);
    offset = mac_elem_32(ah, mh, offset);
    const auto scale = aie::load_v<32>(a.scale_hi);
    auto cross = mul_elem_32(s.lo, scale);
    cross = mac_elem_32(s.hi, aie::load_v<32>(a.scale_lo), cross);
    const auto out_acc = addmac_elem_32_conf(s.hi, scale, offset, cross, 0, 0, 0, 0);
    return Acc32Float(out_acc).to_vector<float>();
}

static inline void add_affine_block(aie::vector<int32, 32> dot0, aie::vector<int32, 32> dot1, float * c,
                                             const AffineOperands * a, const AffineOperands & w) {
    const auto wh = aie::load_v<32>(w.scale_hi);
    const auto wl = aie::load_v<32>(w.scale_lo);
    const auto s0 = scale_dot(dot0, wh, wl);
    const auto s1 = scale_dot(dot1, wh, wl);
    const auto mh = aie::load_v<32>(w.offset_hi);
    const auto ml = aie::load_v<32>(w.offset_lo);
    const auto c0 = add_affine_quad(s0, c, a[0], mh, ml);
    const auto c1 = add_affine_quad(s1, c + 32, a[1], mh, ml);
    aie::store_v(c, c0);
    aie::store_v(c + 32, c1);
}
#endif

#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
#ifdef Q4_XDNA2_COMPUTE_BFP16
using FpWeight = bfp16ebs8;
using FpMmul = aie::mmul<8, 8, 8, FpWeight, FpWeight>;
constexpr unsigned FpStripBytes = 8 * 8 * 9;
constexpr unsigned FpStripCount = 2;
#else
using FpWeight = bfloat16;
using FpMmul = aie::mmul<4, 8, 8, FpWeight, FpWeight>;
constexpr unsigned FpStripBytes = 8 * 64 * sizeof(FpWeight);
constexpr unsigned FpStripCount = 1;
#endif

static inline Acc32Float dequantize_quad(const aie::vector<int8, 32> & q, const FloatParts & scale,
                                         const Acc32Float & offset) {
#ifdef Q4_XDNA2_COMPUTE_BFP16
    // BF16 has unit spacing around 192. Form the exact biased nibble
    // operand in INT16; the per-row offset cancels the bias.
    const auto rounded_q = aie::add(q.unpack(), int16{0x4340}).cast_to<bfloat16>();
#else
    const auto rounded_q = aie::to_float<bfloat16>(q.unpack());
#endif
    const auto base = mac_elem_32(rounded_q, scale.lo, offset.to_native());
    return Acc32Float(mac_elem_32(rounded_q, scale.hi, base));
}

static inline Acc32Float dequantization_offset(const aie::vector<float, 32> & offset, const FloatParts & scale) {
#ifdef Q4_XDNA2_COMPUTE_BFP16
    const auto bias = aie::broadcast<uint16, 32>(0x4340).cast_to<bfloat16>();
    const auto high = msc_elem_32(bias, scale.hi, Acc32Float(offset).to_native());
    return Acc32Float(msc_elem_32(bias, scale.lo, high));
#else
    return Acc32Float(offset);
#endif
}

// Unpack and dequantize eight weight rows at a time, reusing the native
// operands across every token block before moving to the next eight rows.
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
static inline void dequantize_strip(const q4_xdna2_tile_t * w, const WeightMetadata & meta,
                                    unsigned nb, FpWeight * dst, [[maybe_unused]] unsigned slot = 0) {
#else
[[gnu::noinline]] static void dequantize_strip(const q4_xdna2_tile_t * w, const WeightMetadata & meta,
                                               unsigned nb, FpWeight * dst, [[maybe_unused]] unsigned slot = 0) {
#endif
    const auto zeros = aie::load_v<64>(meta.zeros[nb * 8]);
#ifdef Q4_XDNA2_COMPUTE_BFP16
    aie::block_vector_output_buffer_stream<FpWeight, 64> packed(dst);
#ifdef Q4_XDNA2_PAIR_TOKENS
    packed.seek(slot);
#endif
#endif
    for (unsigned group = 0; group < 2; ++group) {
        const auto [scale0, scale1] = repeat_row_factors(aie::load_v<8>(meta.scales[group] + nb * 8));
        const auto [min0, min1] = repeat_row_factors(aie::load_v<8>(meta.mins[group] + nb * 8));
        const FloatParts scales0(scale0), scales1(scale1);
        const auto offset0 = dequantization_offset(min0, scales0);
        const auto offset1 = dequantization_offset(min1, scales1);
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
        #pragma clang loop unroll(full)
#endif
        for (unsigned kb = 0; kb < 4; ++kb) {
            const auto * src = w->qweights + (nb * 8 + group * 4 + kb) * 32;
            const auto q = aie::sub(aie::load_v<64>(reinterpret_cast<const uint4 *>(src)).unpack().cast_to<int8>(),
                                    zeros);
            const auto weight0 = dequantize_quad(q.extract<32>(0), scales0, offset0);
            const auto weight1 = dequantize_quad(q.extract<32>(1), scales1, offset1);
#ifdef Q4_XDNA2_COMPUTE_BFP16
            // B is transposed in the native BFP instruction.
            const auto operand = aie::concat(weight0, weight1).to_vector<FpWeight>();
#ifdef Q4_XDNA2_PAIR_TOKENS
            // Put the adjacent N operands next to each other in K order.
            packed.push_seek(operand, 1);
#else
            packed.push(operand);
#endif
#else
            const auto weights = aie::concat(weight0.to_vector<FpWeight>(), weight1.to_vector<FpWeight>());
            aie::store_v(dst + (group * 4 + kb) * 64, aie::transpose(weights, 8, 8));
#endif
        }
    }
}

template<unsigned Rows>
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
static inline void fp_update_strip(const uint8_t * activation, const FpWeight * weights, float * c) {
#else
[[gnu::noinline]] static void fp_update_strip(const uint8_t * activation, const FpWeight * weights, float * c) {
#endif
#ifdef Q4_XDNA2_COMPUTE_BFP16
    const auto * start = reinterpret_cast<const FpWeight *>(activation);
    for (unsigned row = 0; row < Rows; row += 16) {
        aie::block_vector_input_buffer_stream<FpWeight, 64> in_a(start);
        in_a.seek(row);
        aie::block_vector_input_buffer_stream<FpWeight, 64> in_w(weights);
        auto * out = c + row * 64;
        FpMmul top0(aie::load_v<64>(out)), top1(aie::load_v<64>(out + 64));
        FpMmul bot0(aie::load_v<64>(out + 8 * 64)), bot1(aie::load_v<64>(out + 9 * 64));
        // Seek between rows and columns after consuming two adjacent K
        // operands. Each operand feeds two independent accumulator chains.
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
#pragma clang loop unroll(full)
#else
#pragma clang loop unroll_count(2)
#endif
        for (unsigned kb = 0; kb < 8; kb += 2) {
            const auto a0 = in_a.pop();
            const auto a1 = in_a.pop_seek(6);
            const auto a2 = in_a.pop();
            const auto a3 = in_a.pop_seek(-8);
            const auto b0 = in_w.pop();
#ifdef Q4_XDNA2_PAIR_TOKENS
            const auto b2 = in_w.pop();
            const auto b1 = in_w.pop();
            const auto b3 = in_w.pop();
#else
            const auto b1 = in_w.pop_seek(6);
            const auto b2 = in_w.pop();
            const auto b3 = in_w.pop_seek(-8);
#endif
            top0.mac(a0, aie::op_transpose(b0));
            top1.mac(a0, aie::op_transpose(b2));
            bot0.mac(a2, aie::op_transpose(b0));
            bot1.mac(a2, aie::op_transpose(b2));
            top0.mac(a1, aie::op_transpose(b1));
            top1.mac(a1, aie::op_transpose(b3));
            bot0.mac(a3, aie::op_transpose(b1));
            bot1.mac(a3, aie::op_transpose(b3));
        }
        aie::store_v(out, top0.to_vector<float>());
        aie::store_v(out + 64, top1.to_vector<float>());
        aie::store_v(out + 8 * 64, bot0.to_vector<float>());
        aie::store_v(out + 9 * 64, bot1.to_vector<float>());
    }
#else
    const auto * a = reinterpret_cast<const FpWeight *>(activation);
    for (unsigned row = 0; row < Rows; row += 4) {
        const auto * a_block = a + (row / 8) * 8 * 64 + (row % 8) * 8;
        auto * out = c + (row / 8) * 8 * 64 + (row % 8) * 8;
        FpMmul dot(aie::load_v<32>(out));
        #pragma clang loop unroll(full)
        for (unsigned kb = 0; kb < 8; ++kb) {
            dot.mac(aie::load_v<32>(a_block + kb * 64), aie::load_v<64>(weights + kb * 64));
        }
        aie::store_v(out, dot.to_vector<float>());
    }
#endif
}

template<unsigned Rows, bool Paired = false>
static void gemm_fp_tile(const uint8_t * activation, const q4_xdna2_tile_t * w, float * c,
                         const uint8_t * second_activation = nullptr, float * second_c = nullptr) {
    WeightMetadata meta;
    alignas(64) uint8_t dequantized[FpStripCount * FpStripBytes];
    auto * weights = reinterpret_cast<FpWeight *>(dequantized);
    decode_weights(w, meta);
    // BFP has no NaN mantissa. Keep a sentinel in the FP32 output tile
    // until it is released to the host's nonfinite-output watchdog.
    const bool first_valid = meta.finite && (__builtin_bit_cast(uint32_t, c[0]) & 0x7f800000) != 0x7f800000;
    if (!first_valid) {
        c[0] = __builtin_nanf("");
    }
    bool second_valid = false;
    if constexpr (Paired) {
        second_valid = meta.finite && (__builtin_bit_cast(uint32_t, second_c[0]) & 0x7f800000) != 0x7f800000;
        if (!second_valid) {
            second_c[0] = __builtin_nanf("");
        }
    }
    if (!first_valid && !second_valid) {
        return;
    }
    for (unsigned nb = 0; nb < 8; nb += FpStripCount) {
        for (unsigned strip = 0; strip < FpStripCount; ++strip) {
#ifdef Q4_XDNA2_PAIR_TOKENS
            dequantize_strip(w, meta, nb + strip, weights, strip);
#else
            dequantize_strip(w, meta, nb + strip, reinterpret_cast<FpWeight *>(dequantized + strip * FpStripBytes));
#endif
        }
        // Checkpoint the hardware accumulator as FP32 across the K=64 FIFO
        // boundary. The output FIFO is released only after the entire K loop.
        if (first_valid) {
            fp_update_strip<Rows>(activation, weights, c + nb * 64);
        }
        if constexpr (Paired) {
            if (second_valid) {
                fp_update_strip<Rows>(second_activation, weights, second_c + nb * 64);
            }
        }
    }
}
#endif

template<unsigned Rows>
[[gnu::noinline]] static void update_column_block(const int8_t * a, const int8_t * w,
                                                  float * c, const AffineOperands * activation_meta,
                                                  const AffineOperands & weight_meta, [[maybe_unused]] float * output) {
    for (unsigned mb = 0; mb < Rows / 8; ++mb) {
        PHASE_BEGIN(multiply_start);
        const auto dot = dot_group(a + mb * 4 * 64, w);
        PHASE_END(output, Multiply, multiply_start);
        PHASE_BEGIN(epilogue_start);
        add_affine_block(dot.extract<32>(0), dot.extract<32>(1), c + mb * 8 * 64,
                         activation_meta + mb * 2, weight_meta);
        PHASE_END(output, Epilogue, epilogue_start);
    }
}
#endif

// Accumulates the two Q8_1 groups in K order, as in the Vulkan Q4_K GEMM.
template<unsigned Rows, class Activations>
static void gemm_tile(Activations a, const q4_xdna2_tile_t * __restrict w,
                      float * __restrict c_acc) {
#ifdef __AIE_ARCH__
    alignas(64) int8_t activations[Rows / 8 * 4 * 64];
    alignas(64) int8_t weights[4 * 64];
    WeightMetadata meta;
    AffineOperands activation_meta[Rows / 4];
    AffineOperands weight_meta;
    PHASE_BEGIN(decode_start);
    decode_weights(w, meta);
    PHASE_END(c_acc, Decode, decode_start);
    for (unsigned group = 0; group < 2; ++group) {
        PHASE_BEGIN(pack_start);
        pack_activation_group<Rows>(a, group, activations);
        prepare_activation_metadata<Rows>(a, group, activation_meta);
        PHASE_END(c_acc, Pack, pack_start);
        for (unsigned nb = 0; nb < 8; ++nb) {
            PHASE_BEGIN(unpack_start);
            unpack_weights(w, nb, group, weights, meta.zeros[nb * 8]);
            PHASE_END(c_acc, Unpack, unpack_start);
            PHASE_BEGIN(split_start);
            prepare_weight_metadata(meta.scales[group] + nb * 8, meta.mins[group] + nb * 8, weight_meta);
            PHASE_END(c_acc, Decode, split_start);
            update_column_block<Rows>(activations, weights, c_acc + nb * 64, activation_meta, weight_meta, c_acc);
        }
    }
#else
    for (uint32_t m = 0; m < Rows; ++m) {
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
#ifdef Q4_XDNA2_PROFILE_WORDS
    const auto start = get_cycles();
#endif
#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
    gemm_fp_tile<Q4_XDNA2_TILE_M>(reinterpret_cast<const uint8_t *>(a), w, c_acc);
#else
    gemm_tile<Q4_XDNA2_TILE_M>(PlanarActivations{a}, w, c_acc);
#endif
#ifdef Q4_XDNA2_PROFILE_WORDS
    const auto cycles = get_cycles() - start;
    auto * timing = c_acc + Q4_XDNA2_TILE_M * Q4_XDNA2_TILE_N;
    uint64_t total;
    __builtin_memcpy(&total, timing, sizeof(total));
    total += cycles;
    __builtin_memcpy(timing, &total, sizeof(total));
#endif
}

extern "C" void q4_xdna2_gemm_tile_64x64_rows(
    const q4_xdna2_activation_row_t * a, const q4_xdna2_tile_t * w, float * c_acc
) {
    gemm_tile<Q4_XDNA2_TILE_M>(RowActivations{a}, w, c_acc);
}

extern "C" void q4_xdna2_gemm_zero_16x64(float * c_acc) {
#if defined(Q4_XDNA2_COMPUTE_BFP16) || defined(Q4_XDNA2_COMPUTE_BF16)
    aie::set_rounding(aie::rounding_mode::conv_even);
#endif
    clear_output<16>(c_acc);
}

extern "C" void q4_xdna2_gemm_finalize_16x64(float * c) { finalize_output<16>(c); }

extern "C" void q4_xdna2_gemm_tile_16x64(
    const q4_xdna2_activation_tile_t * a, const q4_xdna2_tile_t * w, float * c_acc, int32_t row
) {
#ifdef Q4_XDNA2_COMPUTE_BFP16
    constexpr unsigned row_bytes = Q4_XDNA2_ACTIVATION_BFP16_BYTES / Q4_XDNA2_TILE_M;
    gemm_fp_tile<16>(reinterpret_cast<const uint8_t *>(a) + row * row_bytes, w, c_acc);
#elif defined(Q4_XDNA2_COMPUTE_BF16)
    constexpr unsigned row_bytes = Q4_XDNA2_ACTIVATION_BF16_BYTES / Q4_XDNA2_TILE_M;
    gemm_fp_tile<16>(reinterpret_cast<const uint8_t *>(a) + row * row_bytes, w, c_acc);
#else
    gemm_tile<16>(PlanarActivations{a, static_cast<unsigned>(row)}, w, c_acc);
#endif
}

#if defined(__AIE_ARCH__) && defined(Q4_XDNA2_PAIR_TOKENS)
extern "C" void q4_xdna2_gemm_pair_16x64(
    const uint8_t * a, const uint8_t * second_a, const q4_xdna2_tile_t * w,
    float * c, float * second_c, int32_t row
) {
    constexpr unsigned row_bytes = Q4_XDNA2_ACTIVATION_BFP16_BYTES / Q4_XDNA2_TILE_M;
    const auto offset = row * row_bytes;
    gemm_fp_tile<16, true>(a + offset, w, c, second_a + offset, second_c);
}
#endif

#if defined(__AIE_ARCH__) && defined(Q4_XDNA2_QUAD_TOKENS)
constexpr unsigned FpWeightTileBytes = 8 * FpStripBytes;
static_assert(FpWeightTileBytes == Q4_XDNA2_ACTIVATION_BFP16_BYTES);

extern "C" void q4_xdna2_gemm_prepare_bfp16(const q4_xdna2_tile_t * w, uint32_t * workspace) {
    WeightMetadata meta;
    decode_weights(w, meta);
    workspace[FpWeightTileBytes / sizeof(uint32_t)] = meta.finite;
    if (!meta.finite) {
        return;
    }
    auto * bytes = reinterpret_cast<uint8_t *>(workspace);
    for (unsigned nb = 0; nb < 8; nb += FpStripCount) {
        auto * weights = reinterpret_cast<FpWeight *>(bytes + nb * FpStripBytes);
        for (unsigned strip = 0; strip < FpStripCount; ++strip) {
            dequantize_strip(w, meta, nb + strip, weights, strip);
        }
    }
}

extern "C" void q4_xdna2_gemm_stream_16x64(
    const uint8_t * a, const uint32_t * workspace, float * c, [[maybe_unused]] int32_t row
) {
    if (!workspace[FpWeightTileBytes / sizeof(uint32_t)] ||
        (__builtin_bit_cast(uint32_t, c[0]) & 0x7f800000) == 0x7f800000) {
        c[0] = __builtin_nanf("");
        return;
    }
#ifndef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
    constexpr unsigned row_bytes = Q4_XDNA2_ACTIVATION_BFP16_BYTES / Q4_XDNA2_TILE_M;
#endif
    const auto * bytes = reinterpret_cast<const uint8_t *>(workspace);
    for (unsigned nb = 0; nb < 8; nb += FpStripCount) {
        const auto * weights = reinterpret_cast<const FpWeight *>(bytes + nb * FpStripBytes);
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
        fp_update_strip<16>(a, weights, c + nb * 64);
#else
        fp_update_strip<16>(a + row * row_bytes, weights, c + nb * 64);
#endif
    }
}

extern "C" void q4_xdna2_gemm_emit_16x64(const float * accum, float * out) {
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
    for (unsigned row = 0; row < 16; row += 8) {
        const auto * src = accum + row * Q4_XDNA2_TILE_N;
        auto * dst = out + row * Q4_XDNA2_TILE_N;
        for (unsigned i = 0; i < 8; ++i) {
            for (unsigned j = 0; j < 8; ++j) {
                aie::store_v(dst + (j * 8 + i) * 8, aie::load_v<8>(src + (i * 8 + j) * 8));
            }
        }
    }
#else
    for (unsigned i = 0; i < 16 * 64; i += 32) {
        aie::store_v(out + i, aie::load_v<32>(accum + i));
    }
    finalize_output<16>(out);
#endif
}

#ifdef BFP16_XDNA2_NATIVE_WEIGHTS
extern "C" void bfp16_xdna2_gemm_stream_16x64(
    const uint8_t * a, const uint8_t * w, float * c, [[maybe_unused]] int32_t row
) {
    constexpr unsigned block_bytes = aie::block_vector<bfp16ebs8, 64>::memory_bytes();
    constexpr unsigned strip_bytes = 2 * 8 * block_bytes;
#ifndef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
    constexpr unsigned row_bytes = Q4_XDNA2_ACTIVATION_BFP16_BYTES / Q4_XDNA2_TILE_M;
#endif
    static_assert(4 * strip_bytes == BFP16_XDNA2_TILE_BYTES);
    for (unsigned nb = 0; nb < 8; nb += 2) {
        const auto * weights = reinterpret_cast<const FpWeight *>(w + nb / 2 * strip_bytes);
#ifdef Q4_XDNA2_ROW_SLICED_ACTIVATIONS
        fp_update_strip<16>(a, weights, c + nb * 64);
#else
        fp_update_strip<16>(a + row * row_bytes, weights, c + nb * 64);
#endif
    }
}
#endif

#ifdef Q2_XDNA2_NATIVE_WEIGHTS
static auto expand_q2(aie::vector<uint32, 8> q) {
    q = aie::bit_and(uint32{0x00ff00ff}, aie::bit_or(q, aie::upshift(q, 8)));
    q = aie::bit_and(uint32{0x0f0f0f0f}, aie::bit_or(q, aie::upshift(q, 4)));
    q = aie::bit_and(uint32{0x33333333}, aie::bit_or(q, aie::upshift(q, 2)));
    return q.cast_to<uint4>().unpack().cast_to<int8>();
}

extern "C" void q2_xdna2_gemm_prepare_bfp16(const q2_xdna2_tile_t * w, uint32_t * workspace) {
    workspace[FpWeightTileBytes / sizeof(uint32_t)] = 1;
    auto * bytes = reinterpret_cast<uint8_t *>(workspace);
    for (unsigned strip = 0; strip < 4; ++strip) {
        auto * dst = reinterpret_cast<FpWeight *>(bytes + strip * 2 * FpStripBytes);
        const auto factors = aie::load_v<32>(reinterpret_cast<const uint16 *>(w->factors + strip * 16));
        const HalfFactor d(aie::filter_even(factors)), dm(aie::filter_odd(factors));
        if ((d.invalid.to_uint32() | dm.invalid.to_uint32()) != 0) {
            workspace[FpWeightTileBytes / sizeof(uint32_t)] = 0;
            return;
        }
        for (unsigned group = 0; group < 4; ++group) {
            const unsigned start = group * 64 + strip * 16;
            const auto coeff = aie::load_v<16>(w->coefficients + start).unpack();
            const auto scales = d.scaled(aie::bit_and(uint16{15}, coeff));
            const auto mins = aie::neg(dm.scaled(aie::downshift(aie::bit_and(uint16{0xf0}, coeff), 4)));
            for (unsigned half = 0; half < 2; ++half) {
                const auto [scale0, scale1] = repeat_row_factors(scales.extract<8>(half));
                const auto [min0, min1] = repeat_row_factors(mins.extract<8>(half));
                const FloatParts s0(scale0), s1(scale1);
                const auto offset0 = dequantization_offset(min0, s0);
                const auto offset1 = dequantization_offset(min1, s1);
                const auto word = aie::load_v<8>(w->quants + start + half * 8).cast_to<uint16>();
                aie::block_vector_output_buffer_stream<FpWeight, 64> packed(dst);
                packed.seek(group * 4 + half);
                for (const auto & plane : {aie::filter_even(word), aie::filter_odd(word)}) {
                    const auto q = expand_q2(plane.unpack());
                    const auto w0 = dequantize_quad(q.extract<32>(0), s0, offset0);
                    const auto w1 = dequantize_quad(q.extract<32>(1), s1, offset1);
                    packed.push_seek(aie::concat(w0, w1).to_vector<FpWeight>(), 1);
                }
            }
        }
    }
}
#endif

#ifdef Q4V3_XDNA2_NATIVE_WEIGHTS
struct alignas(64) Q4V3DecodedMeta {
    float scales[8][64];
    float mins[8][64];
    uint32_t finite;
    uint32_t _pad[15];
};
static_assert(sizeof(Q4V3DecodedMeta) == (8 * 64 * 2 + 16) * sizeof(uint32_t));

extern "C" void q4v3_xdna2_decode_header(const uint8_t * hdr_bytes, uint32_t * meta_words) {
    const auto * hdr = reinterpret_cast<const q4_xdna2_superblock_t *>(hdr_bytes);
    auto * meta = reinterpret_cast<Q4V3DecodedMeta *>(meta_words);
    bool finite = true;
    for (unsigned n = 0; n < 64; n += 16) {
        const auto factors = aie::load_v<32>(reinterpret_cast<const uint16 *>(hdr->factors + n));
        const HalfFactor hd(aie::filter_even(factors));
        const HalfFactor hdm(aie::filter_odd(factors));
        finite &= (hd.invalid.to_uint32() | hdm.invalid.to_uint32()) == 0;

        const auto sc_lo_w = aie::load_v<32>(reinterpret_cast<const uint16 *>(hdr->sc_lo + n));
        const auto m_lo_w  = aie::load_v<32>(reinterpret_cast<const uint16 *>(hdr->m_lo + n));
        const auto hi_w    = aie::load_v<32>(reinterpret_cast<const uint16 *>(hdr->hi_bits + n));

        const auto sc_lo_03 = aie::filter_even(sc_lo_w);
        const auto sc_lo_47 = aie::filter_odd(sc_lo_w);
        const auto m_lo_03  = aie::filter_even(m_lo_w);
        const auto m_lo_47  = aie::filter_odd(m_lo_w);
        const auto sc_hi    = aie::filter_even(hi_w);
        const auto m_hi     = aie::filter_odd(hi_w);

        #pragma clang loop unroll(full)
        for (unsigned g = 0; g < 8; ++g) {
            const auto sc_lo_g = (g < 4) ? aie::downshift(sc_lo_03, g * 4) : aie::downshift(sc_lo_47, (g - 4) * 4);
            const auto m_lo_g  = (g < 4) ? aie::downshift(m_lo_03, g * 4)  : aie::downshift(m_lo_47, (g - 4) * 4);
            const auto sc_hi_g = aie::bit_and(uint16{3}, aie::downshift(sc_hi, g * 2));
            const auto m_hi_g  = aie::bit_and(uint16{3}, aie::downshift(m_hi, g * 2));
            const auto sc = aie::bit_or(aie::bit_and(uint16{15}, sc_lo_g), aie::upshift(sc_hi_g, 4));
            const auto m  = aie::bit_or(aie::bit_and(uint16{15}, m_lo_g),  aie::upshift(m_hi_g, 4));
            aie::store_v(meta->scales[g] + n, hd.scaled(sc));
            aie::store_v(meta->mins[g] + n, aie::neg(hdm.scaled(m)));
        }
    }
    meta->finite = finite ? 1u : 0u;
}

extern "C" void q4v3_xdna2_prepare_half(
    const uint32_t * meta_words, const uint8_t * qw_half, uint32_t * workspace,
    int32_t quarter, int32_t half
) {
    const auto * meta = reinterpret_cast<const Q4V3DecodedMeta *>(meta_words);
    workspace[FpWeightTileBytes / sizeof(uint32_t)] = meta->finite;
    if (!meta->finite) {
        return;
    }
    const unsigned g_base = static_cast<unsigned>(quarter) * 2;
    const unsigned nb_base = static_cast<unsigned>(half) * 4;
    auto * bytes = reinterpret_cast<uint8_t *>(workspace);
    for (unsigned local_nb = 0; local_nb < 4; local_nb += FpStripCount) {
        const unsigned nb = nb_base + local_nb;
        auto * weights = reinterpret_cast<FpWeight *>(bytes + nb * FpStripBytes);
        for (unsigned strip = 0; strip < FpStripCount; ++strip) {
            const unsigned cur_nb = nb + strip;
            const unsigned cur_local_nb = local_nb + strip;
            aie::block_vector_output_buffer_stream<FpWeight, 64> packed(weights);
            packed.seek(strip);
            for (unsigned group = 0; group < 2; ++group) {
                const auto [scale0, scale1] =
                    repeat_row_factors(aie::load_v<8>(meta->scales[g_base + group] + cur_nb * 8));
                const auto [min0, min1] =
                    repeat_row_factors(aie::load_v<8>(meta->mins[g_base + group] + cur_nb * 8));
                const FloatParts scales0(scale0), scales1(scale1);
                const auto offset0 = dequantization_offset(min0, scales0);
                const auto offset1 = dequantization_offset(min1, scales1);
                #pragma clang loop unroll(full)
                for (unsigned kb = 0; kb < 4; ++kb) {
                    const auto * src = qw_half + (cur_local_nb * 8 + group * 4 + kb) * 32;
                    const auto q = aie::load_v<64>(reinterpret_cast<const uint4 *>(src)).unpack().cast_to<int8>();
                    const auto weight0 = dequantize_quad(q.extract<32>(0), scales0, offset0);
                    const auto weight1 = dequantize_quad(q.extract<32>(1), scales1, offset1);
                    packed.push_seek(aie::concat(weight0, weight1).to_vector<FpWeight>(), 1);
                }
            }
        }
    }
}
#endif

#ifdef MXFP4_XDNA2_NATIVE_WEIGHTS
struct alignas(64) Mxfp4DecodedScales {
    uint8_t scales[MXFP4_XDNA2_HEADER_BYTES];
    uint32_t finite;
    uint32_t _pad[15];
};
static_assert(sizeof(Mxfp4DecodedScales) == (128 + 16) * sizeof(uint32_t));

extern "C" void mxfp4_xdna2_decode_scales(const uint8_t * hdr_512, uint32_t * meta_words) {
    auto * meta = reinterpret_cast<Mxfp4DecodedScales *>(meta_words);
    auto max_e = aie::zeros<uint8, 64>();
    const auto two = aie::broadcast<uint8, 64>(2);
    #pragma clang loop unroll(full)
    for (unsigned i = 0; i < MXFP4_XDNA2_HEADER_BYTES; i += 64) {
        const auto e = aie::load_v<64>(hdr_512 + i);
        max_e = aie::max(max_e, e);
        aie::store_v(meta->scales + i, aie::add(e, two));
    }
    meta->finite = (aie::reduce_max(max_e) < 253) ? 1u : 0u;
}

// Branchless 64-lane E2M1 -> 8 * kvalues_mxfp4[q] in int8:
// mag in 0..7 -> {0, 8, 16, 24, 32, 48, 64, 96}, negated when q >= 8.
static inline aie::vector<int8, 64> mxfp4_decode_mantissa_x8(const aie::vector<int8, 64> & q) {
    const auto mag = aie::bit_and(int8{7}, q);
    const auto s2 = aie::add(mag, mag);
    const auto s4 = aie::add(s2, s2);
    const auto a = aie::add(s4, s4);
    const auto b = aie::sub(aie::add(a, a), int8{32});
    const auto c = aie::select(a, b, aie::gt(mag, int8{4}));
    const auto d = aie::select(c, int8{96}, aie::eq(mag, int8{7}));
    return aie::select(d, aie::neg(d), aie::gt(q, int8{7}));
}

extern "C" void mxfp4_xdna2_prepare_strip_pair(
    const uint32_t * meta_words, const uint8_t * qw_512, uint32_t * workspace,
    int32_t quarter, int32_t pair
) {
    const auto * meta = reinterpret_cast<const Mxfp4DecodedScales *>(meta_words);
    if (pair == 0) {
        workspace[FpWeightTileBytes / sizeof(uint32_t)] = meta->finite;
    }
    if (!meta->finite) {
        return;
    }
    const unsigned g_base = static_cast<unsigned>(quarter) * 2;
    const unsigned nb_base = static_cast<unsigned>(pair) * 2;
    auto * bytes = reinterpret_cast<uint8_t *>(workspace);
    auto * weights = reinterpret_cast<FpWeight *>(bytes + nb_base * FpStripBytes);
    #pragma clang loop unroll(full)
    for (unsigned strip = 0; strip < FpStripCount; ++strip) {
        const unsigned cur_nb = nb_base + strip;
        aie::block_vector_output_buffer_stream<FpWeight, 64> packed(weights);
        packed.seek(strip);
        #pragma clang loop unroll(full)
        for (unsigned group = 0; group < 2; ++group) {
            v8int8 exp8;
            __builtin_memcpy(&exp8, meta->scales + (g_base + group) * 64 + cur_nb * 8, 8);
            #pragma clang loop unroll(full)
            for (unsigned kb = 0; kb < 4; ++kb) {
                const auto * src = qw_512 + (strip * 8 + group * 4 + kb) * 32;
                const auto q = aie::load_v<64>(reinterpret_cast<const uint4 *>(src)).unpack().cast_to<int8>();
                const auto mant = mxfp4_decode_mantissa_x8(q);
                const v64bfp16ebs8 blk{mant.to_native(), exp8};
                packed.push_seek(aie::block_vector<FpWeight, 64>(blk), 1);
            }
        }
    }
}
#endif

#ifdef XDNA2_UNIFIED_WEIGHTS
constexpr unsigned WeightChunkBytes = 512;
constexpr unsigned Q4WeightWords = Q4_XDNA2_TILE_BYTES / sizeof(uint32_t);
static_assert(aie::block_vector<bfp16ebs8, 64>::memory_bytes() * 64 == FpWeightTileBytes);
static_assert(Q4_XDNA2_TILE_BYTES == 5 * WeightChunkBytes);
static_assert(FpWeightTileBytes == 9 * WeightChunkBytes);

extern "C" void xdna2_copy_weight_chunk(const uint8_t * src, uint32_t * workspace, int32_t chunk) {
    auto * dst = reinterpret_cast<uint8_t *>(workspace) + chunk * WeightChunkBytes;
    for (unsigned i = 0; i < WeightChunkBytes; i += 64) {
        aie::store_v(dst + i, aie::load_v<64>(src + i));
    }
}

extern "C" void xdna2_prepare_unified(uint32_t * workspace, uint32_t mode) {
    auto * packed = workspace + Q4WeightWords;
    if (mode == XDNA2_WEIGHT_MODE_BFP16) {
        packed[FpWeightTileBytes / sizeof(uint32_t)] = 1;
        return;
    }
    q4_xdna2_gemm_prepare_bfp16(reinterpret_cast<const q4_xdna2_tile_t *>(workspace), packed);
}

extern "C" void xdna2_gemm_unified_16x64(
    const uint8_t * a, const uint32_t * workspace, float * c, int32_t row
) {
    q4_xdna2_gemm_stream_16x64(a, workspace + Q4WeightWords, c, row);
}
#endif
#endif
