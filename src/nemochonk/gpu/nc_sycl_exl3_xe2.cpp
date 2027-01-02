// Native Intel Xe2 ESIMD kernels for EXL3-INT8 (cb == 3, mul24 = 0x00DCD12D) routed MoE experts in maya-nemochonk.
// Supports k2 in {3, 4, 5, 6, 8} (1.5, 2.0, 2.5, 3.0, 4.0 bpw).

#include "nc_sycl_exl3_xe2.h"
#include "maya/platform/env_unified.hpp"
#include "nc_gguf.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace nc_sycl_exl3 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr uint32_t kMul24 = 0x00DCD12Du;
constexpr float kScale = 4.0f * 887.0f / 131072.0f;
constexpr float kHadNorm = 0.088388347648f;  // 1 / sqrt(128)

// Fully vectorized 128-point Sylvester Hadamard transform / sqrt(128).
SYCL_ESIMD_FUNCTION inline void had128_vec(es::simd<float, 128> & v) {
    {
        es::simd<float, 64> a = v.template select<64, 2>(0);
        es::simd<float, 64> b = v.template select<64, 2>(1);
        v.template select<64, 2>(0) = a + b;
        v.template select<64, 2>(1) = a - b;
    }
    {
        auto m = v.template bit_cast_view<float, 32, 4>();
        es::simd<float, 64> a = m.template select<32, 1, 2, 1>(0, 0).template bit_cast_view<float>();
        es::simd<float, 64> b = m.template select<32, 1, 2, 1>(0, 2).template bit_cast_view<float>();
        es::simd<float, 64> sp = a + b, sm = a - b;
        m.template select<32, 1, 2, 1>(0, 0) = sp.template bit_cast_view<float, 32, 2>();
        m.template select<32, 1, 2, 1>(0, 2) = sm.template bit_cast_view<float, 32, 2>();
    }
    {
        auto m = v.template bit_cast_view<float, 16, 8>();
        es::simd<float, 64> a = m.template select<16, 1, 4, 1>(0, 0).template bit_cast_view<float>();
        es::simd<float, 64> b = m.template select<16, 1, 4, 1>(0, 4).template bit_cast_view<float>();
        es::simd<float, 64> sp = a + b, sm = a - b;
        m.template select<16, 1, 4, 1>(0, 0) = sp.template bit_cast_view<float, 16, 4>();
        m.template select<16, 1, 4, 1>(0, 4) = sm.template bit_cast_view<float, 16, 4>();
    }
    {
        auto m = v.template bit_cast_view<float, 8, 16>();
        es::simd<float, 64> a = m.template select<8, 1, 8, 1>(0, 0).template bit_cast_view<float>();
        es::simd<float, 64> b = m.template select<8, 1, 8, 1>(0, 8).template bit_cast_view<float>();
        es::simd<float, 64> sp = a + b, sm = a - b;
        m.template select<8, 1, 8, 1>(0, 0) = sp.template bit_cast_view<float, 8, 8>();
        m.template select<8, 1, 8, 1>(0, 8) = sm.template bit_cast_view<float, 8, 8>();
    }
    {
        auto m = v.template bit_cast_view<float, 4, 32>();
        es::simd<float, 64> a = m.template select<4, 1, 16, 1>(0, 0).template bit_cast_view<float>();
        es::simd<float, 64> b = m.template select<4, 1, 16, 1>(0, 16).template bit_cast_view<float>();
        es::simd<float, 64> sp = a + b, sm = a - b;
        m.template select<4, 1, 16, 1>(0, 0) = sp.template bit_cast_view<float, 4, 16>();
        m.template select<4, 1, 16, 1>(0, 16) = sm.template bit_cast_view<float, 4, 16>();
    }
    {
        auto m = v.template bit_cast_view<float, 2, 64>();
        es::simd<float, 64> a = m.template select<2, 1, 32, 1>(0, 0).template bit_cast_view<float>();
        es::simd<float, 64> b = m.template select<2, 1, 32, 1>(0, 32).template bit_cast_view<float>();
        es::simd<float, 64> sp = a + b, sm = a - b;
        m.template select<2, 1, 32, 1>(0, 0) = sp.template bit_cast_view<float, 2, 32>();
        m.template select<2, 1, 32, 1>(0, 32) = sm.template bit_cast_view<float, 2, 32>();
    }
    {
        es::simd<float, 64> a = v.template select<64, 1>(0);
        es::simd<float, 64> b = v.template select<64, 1>(64);
        v.template select<64, 1>(0) = a + b;
        v.template select<64, 1>(64) = a - b;
    }
    v *= kHadNorm;
}

SYCL_ESIMD_FUNCTION inline float quantize_128_s8(es::simd<float, 128> xh, es::simd<int32_t, 32> & x_pack) {
    float amax = es::hmax<float>(es::abs(xh));
    if (amax <= 0.0f) {
        x_pack = 0;
        return 0.0f;
    }
    const float sx = amax / 127.0f;
    es::simd<int32_t, 128> qi = es::rnde<int32_t>(xh * (127.0f / amax));
    qi = es::max<int32_t>(qi, -127);
    qi = es::min<int32_t>(qi, 127);
    es::simd<int8_t, 128> qb(qi);
    x_pack = qb.template bit_cast_view<int32_t>();
    return sx;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 128> clamped_relu2_128(es::simd<float, 128> v) {
    es::simd<float, 128> pos = es::max<float>(v, 0.0f);
    es::simd<float, 128> em2 = es::exp(pos * (-2.0f / 16.0f));
    es::simd<float, 128> tv = 16.0f * ((1.0f - em2) / (1.0f + em2));
    return tv * tv;
}

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> bswap32_vec(es::simd<uint32_t, N> v) {
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8) | (v >> 24);
}

SYCL_ESIMD_FUNCTION inline es::simd<int32_t, 16> mul24_st_to_q8_i32(es::simd<uint16_t, 16> st) {
    es::simd<uint32_t, 16> prod = es::simd<uint32_t, 16>(st) * kMul24;
    es::simd<uint32_t, 16> sum = es::dp4a<uint32_t, uint32_t, uint32_t, uint32_t>(
        es::simd<uint32_t, 16>(static_cast<uint32_t>(-509)), prod, es::simd<uint32_t, 16>(0x01010101u));
    return sum.template bit_cast_view<int32_t>() >> 2;
}

SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> mul24_st_to_q8(es::simd<uint32_t, 16> st) {
    return es::simd<uint32_t, 16>(mul24_st_to_q8_i32(es::simd<uint16_t, 16>(st))) & 0xFFu;
}

SYCL_ESIMD_FUNCTION inline es::simd<int32_t, 16> pack4_i8_from_i32(
    es::simd<int32_t, 16> q0, es::simd<int32_t, 16> q1,
    es::simd<int32_t, 16> q2, es::simd<int32_t, 16> q3) {
    es::simd<int8_t, 64> pk;
    pk.template select<16, 4>(0) = es::simd<int8_t, 16>(q0);
    pk.template select<16, 4>(1) = es::simd<int8_t, 16>(q1);
    pk.template select<16, 4>(2) = es::simd<int8_t, 16>(q2);
    pk.template select<16, 4>(3) = es::simd<int8_t, 16>(q3);
    return pk.template bit_cast_view<int32_t>();
}

SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> k3_half_ni(es::simd<uint32_t, 6> cur, uint32_t prv) {
    es::simd<uint32_t, 2> w0, w1, w2, w3;
    w0[0] = prv;    w0[1] = cur[2];
    w1[0] = cur[0]; w1[1] = cur[3];
    w2[0] = cur[1]; w2[1] = cur[4];
    w3[0] = cur[2]; w3[1] = cur[5];

    es::simd<uint32_t, 16> w;
    w.template select<2, 1>(0)  = (w0 << 12) | (w1 >> 20);
    w.template select<2, 1>(2)  = (w0 << 24) | (w1 >> 8);
    w.template select<2, 1>(4)  = (w1 << 4)  | (w2 >> 28);
    w.template select<2, 1>(6)  = (w1 << 16) | (w2 >> 16);
    w.template select<2, 1>(8)  = (w1 << 28) | (w2 >> 4);
    w.template select<2, 1>(10) = (w2 << 8)  | (w3 >> 24);
    w.template select<2, 1>(12) = (w2 << 20) | (w3 >> 12);
    w.template select<2, 1>(14) = w3;
    return w;
}

SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> k4_half_ni(es::simd<uint32_t, 8> cur, es::simd<uint32_t, 8> prev) {
    es::simd<uint32_t, 16> w;
    w.template select<8, 1>(0) = (prev << 16) | (cur >> 16);
    w.template select<8, 1>(8) = cur;
    return w;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> unpermute_k3_ni(es::simd<float, 16> v) {
    es::simd<float, 16> out;
    out.template select<8, 1>(0) = v.template select<8, 2>(0);
    out.template select<8, 1>(8) = v.template select<8, 2>(1);
    return out;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> unpermute_k4_ni(es::simd<float, 16> v) {
    es::simd<float, 16> out;
    out.template select<8, 2>(0) = v.template select<8, 1>(0);
    out.template select<8, 2>(1) = v.template select<8, 1>(8);
    return out;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> unpermute_k5_ni(es::simd<float, 16> v) {
    es::simd<float, 16> out;
    out.template select<4, 2>(0) = v.template select<4, 2>(0);
    out.template select<4, 2>(1) = v.template select<4, 2>(8);
    out.template select<4, 2>(8) = v.template select<4, 2>(1);
    out.template select<4, 2>(9) = v.template select<4, 2>(9);
    return out;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> unpermute_k6_ni(es::simd<float, 16> v) {
    es::simd<float, 16> out;
    out.template select<4, 1>(0)  = v.template select<4, 4>(0);
    out.template select<4, 1>(4)  = v.template select<4, 4>(1);
    out.template select<4, 1>(8)  = v.template select<4, 4>(2);
    out.template select<4, 1>(12) = v.template select<4, 4>(3);
    return out;
}

SYCL_ESIMD_FUNCTION inline void mul24_half_dp4a_k3(es::simd<uint32_t, 16> w, int32_t x0, int32_t x1,
                                                   es::simd<int32_t, 16> & acc_i) {
    es::simd<int32_t, 16> p0 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 11)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 9)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 8)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 6)));
    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, p0, es::simd<int32_t, 16>(x0));
    es::simd<int32_t, 16> p1 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 5)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 3)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 2)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w)));
    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, p1, es::simd<int32_t, 16>(x1));
}

template <int ShiftStep>
SYCL_ESIMD_FUNCTION inline void mul24_half_dp4a(es::simd<uint32_t, 16> w, int32_t x0, int32_t x1,
                                                es::simd<int32_t, 16> & acc_i) {
    es::simd<int32_t, 16> p0 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (7 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (6 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (5 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (4 * ShiftStep))));
    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, p0, es::simd<int32_t, 16>(x0));
    es::simd<int32_t, 16> p1 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (3 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (2 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (1 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w)));
    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, p1, es::simd<int32_t, 16>(x1));
}

template <int K2, int BaseP, size_t... Cs>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_t(es::simd<uint32_t, 4 * K2> & tw_v,
                                                                     std::index_sequence<Cs...>) {
    constexpr int W = 4 * K2;
    constexpr int ring = 128 * K2;
    es::simd<uint32_t, 16> st;
    auto set_c = [&](auto c_tag) SYCL_ESIMD_FUNCTION {
        constexpr int c = decltype(c_tag)::value;
        constexpr int p = BaseP + c * 8;
        constexpr int b1 = ((p + 1) * K2) / 2 + ring;
        constexpr int i1 = (b1 - 1) >> 5;
        constexpr int i0 = (b1 - 16) >> 5;
        constexpr int sh = ((i1 + 1) << 5) - b1;
        constexpr int idx1 = i1 % W;
        constexpr int idx0 = i0 % W;
        uint32_t v;
        if constexpr (sh == 0) {
            v = tw_v[idx1] & 0xFFFFu;
        } else if constexpr (sh <= 16) {
            v = (tw_v[idx1] >> sh) & 0xFFFFu;
        } else {
            v = ((tw_v[idx1] >> sh) | (tw_v[idx0] << (32 - sh))) & 0xFFFFu;
        }
        st[c] = v;
    };
    (set_c(std::integral_constant<int, static_cast<int>(Cs)>{}), ...);
    return mul24_st_to_q8(st);
}

template <int BaseP>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_k8(es::simd<uint32_t, 64> & tw64) {
    constexpr int b1 = (BaseP + 1) * 4 + 1024;
    constexpr int i1 = (b1 - 1) >> 5;
    constexpr int i0 = (b1 - 16) >> 5;
    constexpr int sh = ((i1 + 1) << 5) - b1;
    constexpr int idx1 = i1 & 31;
    constexpr int idx0 = i0 & 31;
    es::simd<uint32_t, 16> v1 = tw64.template select<16, 1>(idx1);
    es::simd<uint32_t, 16> st;
    if constexpr (sh == 0) {
        st = v1 & 0xFFFFu;
    } else if constexpr (sh <= 16) {
        st = (v1 >> sh) & 0xFFFFu;
    } else {
        es::simd<uint32_t, 16> v0 = tw64.template select<16, 1>(idx0);
        st = ((v1 >> sh) | (v0 << (32 - sh))) & 0xFFFFu;
    }
    return mul24_st_to_q8(st);
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_pack4_t(const uint32_t * tile, es::simd<int32_t, 16> w_pack[4]) {
    constexpr int W = 4 * K2;
    es::simd<uint32_t, W> tw_v;
    if constexpr (W == 12) {
        tw_v.template select<8, 1>(0) = es::block_load<uint32_t, 8>(tile);
        tw_v.template select<4, 1>(8) = es::block_load<uint32_t, 4>(tile + 8);
    } else if constexpr (W == 16) {
        tw_v = es::block_load<uint32_t, 16>(tile);
    } else if constexpr (W == 20) {
        tw_v.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile);
        tw_v.template select<4, 1>(16) = es::block_load<uint32_t, 4>(tile + 16);
    } else if constexpr (W == 24) {
        tw_v.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile);
        tw_v.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile + 16);
    } else if constexpr (W == 32) {
        tw_v = es::block_load<uint32_t, 32>(tile);
    }

    if constexpr (K2 == 5) {
        auto decode_half5 = [&](auto base_c, es::simd<int32_t, 16> & wp0, es::simd<int32_t, 16> & wp1) SYCL_ESIMD_FUNCTION {
            constexpr int base = decltype(base_c)::value;
            constexpr int p0i = (base + 19) % 20;
            es::simd<uint32_t, 2> p, t0, t1, t2, t3, t4;
            p[0]  = tw_v[p0i];      p[1]  = tw_v[base + 4];
            t0[0] = tw_v[base + 0]; t0[1] = tw_v[base + 5];
            t1[0] = tw_v[base + 1]; t1[1] = tw_v[base + 6];
            t2[0] = tw_v[base + 2]; t2[1] = tw_v[base + 7];
            t3[0] = tw_v[base + 3]; t3[1] = tw_v[base + 8];
            t4[0] = tw_v[base + 4]; t4[1] = tw_v[base + 9];

            es::simd<uint32_t, 8> we0, we1, wo0, wo1;
            we0.template select<2, 4>(0) = (p  << 16) | (t0 >> 16);
            we1.template select<2, 4>(0) = (p  << 24) | (t0 >>  8);
            we0.template select<2, 4>(1) = (t0 << 24) | (t1 >>  8);
            we1.template select<2, 4>(1) = t1;
            we0.template select<2, 4>(2) = t2;
            we1.template select<2, 4>(2) = (t2 <<  8) | (t3 >> 24);
            we0.template select<2, 4>(3) = (t3 <<  8) | (t4 >> 24);
            we1.template select<2, 4>(3) = (t3 << 16) | (t4 >> 16);

            wo0.template select<2, 4>(0) = t0;
            wo1.template select<2, 4>(0) = (t0 <<  8) | (t1 >> 24);
            wo0.template select<2, 4>(1) = (t1 <<  8) | (t2 >> 24);
            wo1.template select<2, 4>(1) = (t1 << 16) | (t2 >> 16);
            wo0.template select<2, 4>(2) = (t2 << 16) | (t3 >> 16);
            wo1.template select<2, 4>(2) = (t2 << 24) | (t3 >>  8);
            wo0.template select<2, 4>(3) = (t3 << 24) | (t4 >>  8);
            wo1.template select<2, 4>(3) = t4;

            auto row_q = [&](es::simd<uint32_t, 8> se, es::simd<uint32_t, 8> so) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
                es::simd<uint16_t, 16> st;
                st.template select<8, 2>(0) = es::simd<uint16_t, 8>(se);
                st.template select<8, 2>(1) = es::simd<uint16_t, 8>(so);
                return mul24_st_to_q8_i32(st);
            };
            wp0 = pack4_i8_from_i32(
                row_q(we0 >> 14, wo0 >> 10),
                row_q(we0 >> 11, wo0 >> 7),
                row_q(we0 >> 9,  wo0 >> 5),
                row_q(we0 >> 6,  wo0 >> 2));
            wp1 = pack4_i8_from_i32(
                row_q(we0 >> 4,  wo0),
                row_q(we0 >> 1,  wo1 >> 5),
                row_q(we1 >> 7,  wo1 >> 3),
                row_q(we1 >> 4,  wo1));
        };
        decode_half5(std::integral_constant<int, 0>{},  w_pack[0], w_pack[1]);
        decode_half5(std::integral_constant<int, 10>{}, w_pack[2], w_pack[3]);
    } else if constexpr (K2 == 6) {
        auto decode_half6 = [&](auto base_c, es::simd<int32_t, 16> & wp0, es::simd<int32_t, 16> & wp1) SYCL_ESIMD_FUNCTION {
            constexpr int base = decltype(base_c)::value;
            constexpr int p0i = (base + 23) % 24;
            es::simd<uint32_t, 4> prev;
            prev[0] = tw_v[p0i];
            prev[1] = tw_v[base + 2];
            prev[2] = tw_v[base + 5];
            prev[3] = tw_v[base + 8];
            es::simd<uint32_t, 4> t0   = tw_v.template select<4, 3>(base + 0);
            es::simd<uint32_t, 4> t1   = tw_v.template select<4, 3>(base + 1);
            es::simd<uint32_t, 4> t2   = tw_v.template select<4, 3>(base + 2);

            es::simd<uint32_t, 16> w0, w1;
            w0.template select<4, 4>(0) = (prev << 16) | (t0 >> 16);
            w1.template select<4, 4>(0) = t0 >> 8;
            w0.template select<4, 4>(1) = (t0 <<  8) | (t1 >> 24);
            w1.template select<4, 4>(1) = (t0 << 16) | (t1 >> 16);
            w0.template select<4, 4>(2) = t1;
            w1.template select<4, 4>(2) = (t1 <<  8) | (t2 >> 24);
            w0.template select<4, 4>(3) = (t1 << 24) | (t2 >>  8);
            w1.template select<4, 4>(3) = t2;

            wp0 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 13)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 10)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 7)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 4)));
            wp1 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 1)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 6)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 3)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1)));
        };
        decode_half6(std::integral_constant<int, 0>{},  w_pack[0], w_pack[1]);
        decode_half6(std::integral_constant<int, 12>{}, w_pack[2], w_pack[3]);
    } else if constexpr (K2 == 8) {
        es::simd<uint32_t, 64> tw64;
        tw64.template select<32, 1>(0) = tw_v;
        tw64.template select<32, 1>(32) = tw_v;
        auto pack_g = [&](auto h_half_c, auto j0_c) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
            constexpr int bp = decltype(h_half_c)::value * 128 + decltype(j0_c)::value;
            es::simd<uint32_t, 16> q0 = decode_mul24_row_k8<bp + 0>(tw64);
            es::simd<uint32_t, 16> q1 = decode_mul24_row_k8<bp + 1>(tw64);
            es::simd<uint32_t, 16> q2 = decode_mul24_row_k8<bp + 2>(tw64);
            es::simd<uint32_t, 16> q3 = decode_mul24_row_k8<bp + 3>(tw64);
            es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            return pk.template bit_cast_view<int32_t>();
        };
        w_pack[0] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        w_pack[1] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        w_pack[2] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        w_pack[3] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else {
        auto pack_g = [&](auto h_half_c, auto j0_c) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
            constexpr int bp = decltype(h_half_c)::value * 128 + decltype(j0_c)::value;
            es::simd<uint32_t, 16> q0 = decode_mul24_row_t<K2, bp + 0>(tw_v, std::make_index_sequence<16>{});
            es::simd<uint32_t, 16> q1 = decode_mul24_row_t<K2, bp + 1>(tw_v, std::make_index_sequence<16>{});
            es::simd<uint32_t, 16> q2 = decode_mul24_row_t<K2, bp + 2>(tw_v, std::make_index_sequence<16>{});
            es::simd<uint32_t, 16> q3 = decode_mul24_row_t<K2, bp + 3>(tw_v, std::make_index_sequence<16>{});
            es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            return pk.template bit_cast_view<int32_t>();
        };
        w_pack[0] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        w_pack[1] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        w_pack[2] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        w_pack[3] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    }
}

// Fused T=1 decode kernel for EXL3-INT8 MoE UP (IS_UP=true) and MoE DOWN (IS_UP=false).
template <int K2, bool IS_UP>
void launch_exl3_moe_t1_impl(sycl::queue & q,
                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                             const uint16_t * su, const uint16_t * svh,
                             int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                             const float * x_d, float * y_d) {
    constexpr int kSplitK = IS_UP ? 6 : 8;
    constexpr int kTilesPerSplit = (K2 == 3) ? 4 : 8;
    constexpr int kWgSize = kSplitK * kTilesPerSplit;
    constexpr uint32_t kAccSlmBytes = static_cast<uint32_t>(kSplitK * 128 * 4);
    constexpr uint32_t kXPackSlmBase = kAccSlmBytes;
    constexpr uint32_t kSxSlmBase = kXPackSlmBase + static_cast<uint32_t>(kSplitK * 32 * 4);
    constexpr uint32_t kTotalSlm = kSxSlmBase + static_cast<uint32_t>(kSplitK * 4);

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(k), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int slot = static_cast<int>(it.get_group(0));
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = ids_d[slot];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * su_e = su + static_cast<size_t>(eid) * static_cast<size_t>(n_in);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);
                const float * x_src = IS_UP ? x_d : (x_d + static_cast<size_t>(slot) * static_cast<size_t>(n_in));
                float * y_dst = y_d + static_cast<size_t>(slot) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & (kTilesPerSplit - 1);
                const int sk = lid / kTilesPerSplit;

                es::simd<float, 16> acc_f0(0.0f);
                es::simd<float, 16> acc_f1(0.0f);

                for (int blk0 = 0; blk0 < n_blk; blk0 += kSplitK) {
                    const int blk = blk0 + sk;
                    if (ot == 0) {
                        if (blk < n_blk) {
                            const int b0 = blk * 128;
                            es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(su_e + b0);
                            es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
                            es::simd<float, 128> xh = es::block_load<float, 128>(x_src + b0) * sf;
                            had128_vec(xh);
                            es::simd<int32_t, 32> xp;
                            float sx = quantize_128_s8(xh, xp);
                            es::slm_block_store<int32_t, 32>(kXPackSlmBase + static_cast<uint32_t>(sk * 128u), xp);
                            es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kSxSlmBase + static_cast<uint32_t>(sk * 4u)), es::simd<float, 1>(sx));
                        } else {
                            es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kSxSlmBase + static_cast<uint32_t>(sk * 4u)), es::simd<float, 1>(0.0f));
                        }
                    }
                    es::barrier();

                    if (blk < n_blk) {
                        const float sx = es::slm_gather<float, 1>(es::simd<uint32_t, 1>(kSxSlmBase + static_cast<uint32_t>(sk * 4u)))[0];
                        if (sx != 0.0f) {
                            es::simd<int32_t, 32> x_pack = es::slm_block_load<int32_t, 32>(
                                kXPackSlmBase + static_cast<uint32_t>(sk * 128u));
                            if constexpr (K2 == 3) {
                                const int tc0 = (col0 >> 4) + ot * 2;
                                es::simd<int32_t, 16> acc_i0(0), acc_i1(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    const uint32_t * tile0 = trellis + (static_cast<size_t>(ks) * ld + tc0) * 12u;
                                    es::simd<uint32_t, 24> tw_pair;
                                    tw_pair.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile0);
                                    tw_pair.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile0 + 16);
                                    {
                                        es::simd<uint32_t, 12> t0 = tw_pair.template select<12, 1>(0);
                                        mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(0), t0[11]),
                                                           x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i0);
                                        mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(6), t0[5]),
                                                           x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i0);
                                    }
                                    {
                                        es::simd<uint32_t, 12> t1 = tw_pair.template select<12, 1>(12);
                                        mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(0), t1[11]),
                                                           x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i1);
                                        mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(6), t1[5]),
                                                           x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i1);
                                    }
                                }
                                acc_f0 += es::simd<float, 16>(acc_i0) * sx;
                                acc_f1 += es::simd<float, 16>(acc_i1) * sx;
                            } else if constexpr (K2 == 4) {
                                const int tc = (col0 >> 4) + ot;
                                es::simd<int32_t, 16> acc_i(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    es::simd<uint32_t, 16> tw =
                                        es::block_load<uint32_t, 16>(trellis + (static_cast<size_t>(ks) * ld + tc) * 16u);
                                    es::simd<uint32_t, 8> p0;
                                    p0[0] = tw[15];
                                    p0.template select<7, 1>(1) = tw.template select<7, 1>(0);
                                    mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(0), p0),
                                                       x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i);
                                    mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7)),
                                                       x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i);
                                }
                                acc_f0 += es::simd<float, 16>(acc_i) * sx;
                            } else {
                                constexpr int W_tile = 4 * K2;
                                const int tc = (col0 >> 4) + ot;
                                es::simd<int32_t, 16> acc_i(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    const uint32_t * tile = trellis + (static_cast<size_t>(ks) * ld + tc) * static_cast<size_t>(W_tile);
                                    es::simd<int32_t, 16> w_pack[4];
                                    decode_mul24_tile_pack4_t<K2>(tile, w_pack);
                                    #pragma unroll
                                    for (int g = 0; g < 4; ++g) {
                                        es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                                        acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                                    }
                                }
                                acc_f0 += es::simd<float, 16>(acc_i) * sx;
                            }
                        }
                    }
                    if (blk0 + kSplitK < n_blk) {
                        es::barrier();
                    }
                }

                if constexpr (K2 == 3) {
                    es::slm_block_store<float, 16>(
                        static_cast<uint32_t>((sk * 128 + (ot * 2 + 0) * 16) * 4u), unpermute_k3_ni(acc_f0));
                    es::slm_block_store<float, 16>(
                        static_cast<uint32_t>((sk * 128 + (ot * 2 + 1) * 16) * 4u), unpermute_k3_ni(acc_f1));
                } else if constexpr (K2 == 4) {
                    es::slm_block_store<float, 16>(
                        static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k4_ni(acc_f0));
                } else {
                    es::slm_block_store<float, 16>(
                        static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f0);
                }
                es::barrier();

                if (lid == 0) {
                    es::simd<float, 128> out_v;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::simd<float, 32> sum = es::slm_block_load<float, 32>(static_cast<uint32_t>(c * 128u));
                        #pragma unroll
                        for (int s_i = 1; s_i < kSplitK; ++s_i) {
                            sum += es::slm_block_load<float, 32>(static_cast<uint32_t>(s_i * 512u + c * 128u));
                        }
                        out_v.template select<32, 1>(c * 32) = sum;
                    }
                    out_v *= kScale;
                    had128_vec(out_v);
                    es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                    out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                    if constexpr (IS_UP) {
                        out_v = clamped_relu2_128(out_v);
                    } else {
                        out_v *= wts_d[slot];
                    }
                    es::block_store<float, 128>(y_dst + col0, out_v);
                }
            });
    });
}

// Fast tile decoder for XMX DPAS (uses non-interleaved k3/k4 decoders + single post-K unpermute).
template <int K2>
SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_xmx(const uint32_t * tile, es::simd<int32_t, 16> w_pack[4]) {
    if constexpr (K2 == 4) {
        es::simd<uint32_t, 16> tw = es::block_load<uint32_t, 16>(tile);
        es::simd<uint32_t, 8> p0;
        p0[0] = tw[15];
        p0.template select<7, 1>(1) = tw.template select<7, 1>(0);
        es::simd<uint32_t, 16> w0 = k4_half_ni(tw.template select<8, 1>(0), p0);
        es::simd<uint32_t, 16> w1 = k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7));
        w_pack[0] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 14)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 12)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 10)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 8)));
        w_pack[1] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 6)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 4)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 2)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0)));
        w_pack[2] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 14)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 12)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 10)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 8)));
        w_pack[3] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 6)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 4)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 2)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1)));
    } else if constexpr (K2 == 3) {
        es::simd<uint32_t, 12> t0;
        t0.template select<8, 1>(0) = es::block_load<uint32_t, 8>(tile);
        t0.template select<4, 1>(8) = es::block_load<uint32_t, 4>(tile + 8);
        es::simd<uint32_t, 16> w0 = k3_half_ni(t0.template select<6, 1>(0), t0[11]);
        es::simd<uint32_t, 16> w1 = k3_half_ni(t0.template select<6, 1>(6), t0[5]);
        w_pack[0] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 11)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 9)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 8)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 6)));
        w_pack[1] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 5)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 3)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 2)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0)));
        w_pack[2] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 11)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 9)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 8)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 6)));
        w_pack[3] = pack4_i8_from_i32(
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 5)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 3)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 2)),
            mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1)));
    } else if constexpr (K2 == 5) {
        es::simd<uint32_t, 20> tw_v;
        tw_v.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile);
        tw_v.template select<4, 1>(16) = es::block_load<uint32_t, 4>(tile + 16);
        auto decode_half5_ni = [&](auto base_c, es::simd<int32_t, 16> & wp0, es::simd<int32_t, 16> & wp1) SYCL_ESIMD_FUNCTION {
            constexpr int base = decltype(base_c)::value;
            constexpr int p0i = (base + 19) % 20;
            es::simd<uint32_t, 2> p, t0, t1, t2, t3, t4;
            p[0]  = tw_v[p0i];      p[1]  = tw_v[base + 4];
            t0[0] = tw_v[base + 0]; t0[1] = tw_v[base + 5];
            t1[0] = tw_v[base + 1]; t1[1] = tw_v[base + 6];
            t2[0] = tw_v[base + 2]; t2[1] = tw_v[base + 7];
            t3[0] = tw_v[base + 3]; t3[1] = tw_v[base + 8];
            t4[0] = tw_v[base + 4]; t4[1] = tw_v[base + 9];

            es::simd<uint32_t, 8> we0, we1, wo0, wo1;
            we0.template select<2, 1>(0) = (p  << 16) | (t0 >> 16);
            we1.template select<2, 1>(0) = (p  << 24) | (t0 >>  8);
            we0.template select<2, 1>(2) = (t0 << 24) | (t1 >>  8);
            we1.template select<2, 1>(2) = t1;
            we0.template select<2, 1>(4) = t2;
            we1.template select<2, 1>(4) = (t2 <<  8) | (t3 >> 24);
            we0.template select<2, 1>(6) = (t3 <<  8) | (t4 >> 24);
            we1.template select<2, 1>(6) = (t3 << 16) | (t4 >> 16);

            wo0.template select<2, 1>(0) = t0;
            wo1.template select<2, 1>(0) = (t0 <<  8) | (t1 >> 24);
            wo0.template select<2, 1>(2) = (t1 <<  8) | (t2 >> 24);
            wo1.template select<2, 1>(2) = (t1 << 16) | (t2 >> 16);
            wo0.template select<2, 1>(4) = (t2 << 16) | (t3 >> 16);
            wo1.template select<2, 1>(4) = (t2 << 24) | (t3 >>  8);
            wo0.template select<2, 1>(6) = (t3 << 24) | (t4 >>  8);
            wo1.template select<2, 1>(6) = t4;

            es::simd<uint32_t, 16> wA, wB;
            wA.template select<8, 1>(0) = we0 >> 4;
            wA.template select<8, 1>(8) = wo0;
            wB.template select<8, 1>(0) = we1 >> 4;
            wB.template select<8, 1>(8) = wo1;
            es::simd<uint16_t, 16> st5;
            st5.template select<8, 1>(0) = es::simd<uint16_t, 8>(we0 >> 1);
            st5.template select<8, 1>(8) = es::simd<uint16_t, 8>(wo1 >> 5);

            wp0 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wA >> 10)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wA >> 7)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wA >> 5)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wA >> 2)));
            wp1 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wA)),
                mul24_st_to_q8_i32(st5),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wB >> 3)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(wB)));
        };
        decode_half5_ni(std::integral_constant<int, 0>{},  w_pack[0], w_pack[1]);
        decode_half5_ni(std::integral_constant<int, 10>{}, w_pack[2], w_pack[3]);
    } else if constexpr (K2 == 6) {
        es::simd<uint32_t, 24> tw_v;
        tw_v.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile);
        tw_v.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile + 16);
        auto decode_half6_ni = [&](auto base_c, es::simd<int32_t, 16> & wp0, es::simd<int32_t, 16> & wp1) SYCL_ESIMD_FUNCTION {
            constexpr int base = decltype(base_c)::value;
            constexpr int p0i = (base + 23) % 24;
            es::simd<uint32_t, 4> prev;
            prev[0] = tw_v[p0i];
            prev[1] = tw_v[base + 2];
            prev[2] = tw_v[base + 5];
            prev[3] = tw_v[base + 8];
            es::simd<uint32_t, 4> t0 = tw_v.template select<4, 3>(base + 0);
            es::simd<uint32_t, 4> t1 = tw_v.template select<4, 3>(base + 1);
            es::simd<uint32_t, 4> t2 = tw_v.template select<4, 3>(base + 2);

            es::simd<uint32_t, 16> w0, w1;
            w0.template select<4, 1>(0)  = (prev << 16) | (t0 >> 16);
            w1.template select<4, 1>(0)  = t0 >> 8;
            w0.template select<4, 1>(4)  = (t0 <<  8) | (t1 >> 24);
            w1.template select<4, 1>(4)  = (t0 << 16) | (t1 >> 16);
            w0.template select<4, 1>(8)  = t1;
            w1.template select<4, 1>(8)  = (t1 <<  8) | (t2 >> 24);
            w0.template select<4, 1>(12) = (t1 << 24) | (t2 >>  8);
            w1.template select<4, 1>(12) = t2;

            wp0 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 13)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 10)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 7)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 4)));
            wp1 = pack4_i8_from_i32(
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w0 >> 1)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 6)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1 >> 3)),
                mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w1)));
        };
        decode_half6_ni(std::integral_constant<int, 0>{},  w_pack[0], w_pack[1]);
        decode_half6_ni(std::integral_constant<int, 12>{}, w_pack[2], w_pack[3]);
    } else {
        decode_mul24_tile_pack4_t<K2>(tile, w_pack);
    }
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128_m32(
    const uint32_t * tr, int ld, int tc, int blk,
    uint32_t x_slm_base, int sk, int kSplitK_v, int nr,
    es::simd<int32_t, 128> & acc0, es::simd<int32_t, 128> & acc1,
    es::simd<int32_t, 128> & acc2, es::simd<int32_t, 128> & acc3) {
    constexpr int W_m = 4 * K2;
    acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 128> B;
        {
            es::simd<int32_t, 16> w[4];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, w);
            B.template select<16, 1>(0) = w[0];
            B.template select<16, 1>(16) = w[1];
            B.template select<16, 1>(32) = w[2];
            B.template select<16, 1>(48) = w[3];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, w);
            B.template select<16, 1>(64) = w[0];
            B.template select<16, 1>(80) = w[1];
            B.template select<16, 1>(96) = w[2];
            B.template select<16, 1>(112) = w[3];
        }
        auto do_grp = [&](int g_base, es::simd<int32_t, 128> & acc) SYCL_ESIMD_FUNCTION {
            es::simd<int32_t, 64> A;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t slot = static_cast<uint32_t>((g_base + r) * kSplitK_v + sk);
                A.template select<8, 1>(r * 8) =
                    es::slm_block_load<int32_t, 8>(x_slm_base + slot * 128u + static_cast<uint32_t>(p * 32u));
            }
            acc = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                            xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, B, A);
        };
        do_grp(0, acc0);
        if (nr > 8)  do_grp(8, acc1);
        if (nr > 16) do_grp(16, acc2);
        if (nr > 24) do_grp(24, acc3);
    }
}

template <int K2, bool IS_UP>
void launch_exl3_moe_grouped_impl(sycl::queue & q,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  const uint16_t * su, const uint16_t * svh,
                                  int n_in, int n_out, int k,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * x_d, float * y_d) {
    if (max_u <= 0) return;
    constexpr int kSplitK = IS_UP ? 2 : 4;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kXSlmOff = 0u;
    constexpr uint32_t kSxSlmOff = static_cast<uint32_t>(32 * kSplitK * 128u);
    constexpr uint32_t kOutSlmOff = 0u;
    constexpr uint32_t kOutSlmBytes = static_cast<uint32_t>(8 * kSplitK * 128u * 4u);
    constexpr uint32_t kInSlmBytes = kSxSlmOff + static_cast<uint32_t>(kSplitK * 32u * 4u);
    constexpr uint32_t kTotalSlm = (kOutSlmBytes > kInSlmBytes) ? kOutSlmBytes : kInSlmBytes;

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * su_e = su + static_cast<size_t>(eid) * static_cast<size_t>(n_in);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int tc = (col0 >> 4) + ot;

                for (int p_base = p0; p_base < p1; p_base += 32) {
                    const int nr = (p1 - p_base) < 32 ? (p1 - p_base) : 32;

                    es::simd<float, 128> af0(0.0f), af1(0.0f), af2(0.0f), af3(0.0f);

                    for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                        const int blk = blk_base + sk;
                        if (blk < n_blk) {
                            const int b0 = blk * 128;
                            es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(su_e + b0);
                            es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
                            #pragma unroll
                            for (int rh = 0; rh < 4; ++rh) {
                                const int r = rh * 8 + ot;
                                float sx = 0.0f;
                                if (r < nr) {
                                    const int32_t pair = sorted_pairs_d[p_base + r];
                                    const int x_idx = IS_UP ? (pair / k) : pair;
                                    es::simd<float, 128> xh = es::block_load<float, 128>(
                                        x_d + static_cast<size_t>(x_idx) * static_cast<size_t>(n_in) + b0) * sf;
                                    had128_vec(xh);
                                    es::simd<int32_t, 32> xp;
                                    sx = quantize_128_s8(xh, xp);
                                    const uint32_t slot = static_cast<uint32_t>(r * kSplitK + sk);
                                    es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, xp);
                                }
                                es::slm_scatter<float, 1>(
                                    es::simd<uint32_t, 1>(kSxSlmOff + static_cast<uint32_t>((sk * 32 + r) * 4u)),
                                    es::simd<float, 1>(sx));
                            }
                        }
                        es::barrier();

                        if (blk < n_blk) {
                            es::simd<int32_t, 128> a0, a1, a2, a3;
                            xmx_dpas_blk128_m32<K2>(trellis, ld, tc, blk, kXSlmOff, sk, kSplitK, nr, a0, a1, a2, a3);
                            es::simd<float, 32> sx32 = es::slm_block_load<float, 32>(
                                kSxSlmOff + static_cast<uint32_t>(sk * 128u));
                            auto acc_grp = [&](int g_base, es::simd<int32_t, 128> & ai, es::simd<float, 128> & af) SYCL_ESIMD_FUNCTION {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float sr = sx32[g_base + r];
                                    if (sr != 0.0f) {
                                        af.template select<16, 1>(r * 16) += es::simd<float, 16>(ai.template select<16, 1>(r * 16)) * sr;
                                    }
                                }
                            };
                            acc_grp(0, a0, af0);
                            if (nr > 8)  acc_grp(8, a1, af1);
                            if (nr > 16) acc_grp(16, a2, af2);
                            if (nr > 24) acc_grp(24, a3, af3);
                        }
                        es::barrier();
                    }

                    auto flush_grp = [&](int rb, es::simd<float, 128> & af) SYCL_ESIMD_FUNCTION {
                        const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < bn) {
                                const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                                es::simd<float, 16> v = af.template select<16, 1>(r * 16);
                                if constexpr (K2 == 3) {
                                    es::slm_block_store<float, 16>(kOutSlmOff + off, unpermute_k3_ni(v));
                                } else if constexpr (K2 == 4) {
                                    es::slm_block_store<float, 16>(kOutSlmOff + off, unpermute_k4_ni(v));
                                } else if constexpr (K2 == 5) {
                                    es::slm_block_store<float, 16>(kOutSlmOff + off, unpermute_k5_ni(v));
                                } else if constexpr (K2 == 6) {
                                    es::slm_block_store<float, 16>(kOutSlmOff + off, unpermute_k6_ni(v));
                                } else {
                                    es::slm_block_store<float, 16>(kOutSlmOff + off, v);
                                }
                            }
                        }
                        es::barrier();
                        if (lid < bn) {
                            const uint32_t rbase = kOutSlmOff + static_cast<uint32_t>(lid * kSplitK * 512u);
                            es::simd<float, 128> out_v;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                                #pragma unroll
                                for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                    sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                }
                                out_v.template select<32, 1>(c * 32) = sum;
                            }
                            out_v *= kScale;
                            had128_vec(out_v);
                            es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                            out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                            const int32_t pair = sorted_pairs_d[p_base + rb + lid];
                            if constexpr (IS_UP) {
                                out_v = clamped_relu2_128(out_v);
                            } else {
                                out_v *= wts_d[pair];
                            }
                            es::block_store<float, 128>(
                                y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                        }
                        es::barrier();
                    };
                    flush_grp(0, af0);
                    if (nr > 8)  flush_grp(8, af1);
                    if (nr > 16) flush_grp(16, af2);
                    if (nr > 24) flush_grp(24, af3);
                }
            });
    });
}

// Pre-quantize (x * su -> had128 -> s8 + scale) once per (expert_pair, k_block), eliminating
// 12x (UP) / 24x (DOWN) redundant input Hadamard+quantize work and all K-loop SLM barriers.
template <bool IS_UP>
void launch_exl3_prequant_impl(sycl::queue & q,
                               const uint16_t * su, int n_in, int k,
                               const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                               const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                               int n_pairs, const float * x_d,
                               int32_t * xq_d, float * xs_d) {
    const int n_blk = n_in >> 7;
    constexpr int kWg = 8;
    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_blk) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const int blk = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const int b0 = blk * 128;
                const uint16_t * su_e = su + static_cast<size_t>(eid) * static_cast<size_t>(n_in);
                es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(su_e + b0);
                es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
                const size_t blk_pair_base = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs);

                for (int p = p0 + lid; p < p1; p += kWg) {
                    const int32_t pair = sorted_pairs_d[p];
                    const int x_idx = IS_UP ? (pair / k) : pair;
                    es::simd<float, 128> xh = es::block_load<float, 128>(
                        x_d + static_cast<size_t>(x_idx) * static_cast<size_t>(n_in) + b0) * sf;
                    had128_vec(xh);
                    es::simd<int32_t, 32> xp;
                    const float sx = quantize_128_s8(xh, xp);
                    es::block_store<int32_t, 32>(xq_d + (blk_pair_base + static_cast<size_t>(p)) * 32u, xp);
                    xs_d[blk_pair_base + static_cast<size_t>(p)] = sx;
                }
            });
    });
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void mul24_half_dp4a_k3_m4(es::simd<uint32_t, 16> w,
                                                      const es::simd<int32_t, 32> xp[4],
                                                      int g0, int nr,
                                                      es::simd<int32_t, 16> acc_i[4]) {
    es::simd<int32_t, 16> p0 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 11)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 9)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 8)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 6)));
    es::simd<int32_t, 16> p1 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 5)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 3)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> 2)),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w)));
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < nr) {
            acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], p0, es::simd<int32_t, 16>(xp[t][g0 + 0]));
            acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], p1, es::simd<int32_t, 16>(xp[t][g0 + 1]));
        }
    }
}

template <int ShiftStep>
SYCL_ESIMD_FUNCTION inline void mul24_half_dp4a_m4(es::simd<uint32_t, 16> w,
                                                   const es::simd<int32_t, 32> xp[4],
                                                   int g0, int nr,
                                                   es::simd<int32_t, 16> acc_i[4]) {
    es::simd<int32_t, 16> p0 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (7 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (6 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (5 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (4 * ShiftStep))));
    es::simd<int32_t, 16> p1 = pack4_i8_from_i32(
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (3 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (2 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w >> (1 * ShiftStep))),
        mul24_st_to_q8_i32(es::simd<uint16_t, 16>(w)));
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        if (t < nr) {
            acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], p0, es::simd<int32_t, 16>(xp[t][g0 + 0]));
            acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], p1, es::simd<int32_t, 16>(xp[t][g0 + 1]));
        }
    }
}

// Fast small-batch (T = 2..8 MTP verify) EXL3 dp4a grouped kernel: processes <= 4 pairs per expert per pass,
// decoding each expert's EXL3 trellis weights ONCE and avoiding wasted M=32/64 XMX DPAS rows.
template <int K2, bool IS_UP>
void launch_exl3_moe_small_t_impl(sycl::queue & q,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  const uint16_t * su, const uint16_t * svh,
                                  int n_in, int n_out, int k,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * x_d, float * y_d) {
    if (max_u <= 0) return;
    constexpr int kSplitK = IS_UP ? 6 : 8;
    constexpr int kTilesPerSplit = (K2 == 3) ? 4 : 8;
    constexpr int kWgSize = kSplitK * kTilesPerSplit;
    constexpr uint32_t kAccSlmBytes = static_cast<uint32_t>(4 * kSplitK * 128 * 4);
    constexpr uint32_t kXPackSlmBase = kAccSlmBytes;
    constexpr uint32_t kSxSlmBase = kXPackSlmBase + static_cast<uint32_t>(4 * kSplitK * 32 * 4);
    constexpr uint32_t kTotalSlm = kSxSlmBase + static_cast<uint32_t>(4 * kSplitK * 4);

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * su_e = su + static_cast<size_t>(eid) * static_cast<size_t>(n_in);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & (kTilesPerSplit - 1);
                const int sk = lid / kTilesPerSplit;

                for (int p_base = p0; p_base < p1; p_base += 4) {
                    const int nr = (p1 - p_base) < 4 ? (p1 - p_base) : 4;
                    es::simd<float, 16> acc_f0[4], acc_f1[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        acc_f0[t] = 0.0f;
                        acc_f1[t] = 0.0f;
                    }

                    for (int blk0 = 0; blk0 < n_blk; blk0 += kSplitK) {
                        const int blk = blk0 + sk;
                        if (ot < 4) {
                            const int t = ot;
                            float sx = 0.0f;
                            if (blk < n_blk && t < nr) {
                                const int b0 = blk * 128;
                                const int32_t pair = sorted_pairs_d[p_base + t];
                                const int x_idx = IS_UP ? (pair / k) : pair;
                                es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(su_e + b0);
                                es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
                                es::simd<float, 128> xh = es::block_load<float, 128>(
                                    x_d + static_cast<size_t>(x_idx) * static_cast<size_t>(n_in) + b0) * sf;
                                had128_vec(xh);
                                es::simd<int32_t, 32> xp;
                                sx = quantize_128_s8(xh, xp);
                                es::slm_block_store<int32_t, 32>(
                                    kXPackSlmBase + static_cast<uint32_t>((sk * 4 + t) * 128u), xp);
                            }
                            es::slm_scatter<float, 1>(
                                es::simd<uint32_t, 1>(kSxSlmBase + static_cast<uint32_t>((sk * 4 + t) * 4u)), es::simd<float, 1>(sx));
                        }
                        es::barrier();

                        if (blk < n_blk) {
                            es::simd<float, 4> sx4 = es::slm_block_load<float, 4>(
                                kSxSlmBase + static_cast<uint32_t>(sk * 16u));
                            es::simd<int32_t, 32> xp[4];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                if (t < nr) {
                                    xp[t] = es::slm_block_load<int32_t, 32>(
                                        kXPackSlmBase + static_cast<uint32_t>((sk * 4 + t) * 128u));
                                }
                            }
                            if constexpr (K2 == 3) {
                                const int tc0 = (col0 >> 4) + ot * 2;
                                es::simd<int32_t, 16> acc_i0[4], acc_i1[4];
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) { acc_i0[t] = 0; acc_i1[t] = 0; }
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    const uint32_t * tile0 = trellis + (static_cast<size_t>(ks) * ld + tc0) * 12u;
                                    es::simd<uint32_t, 24> tw_pair;
                                    tw_pair.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile0);
                                    tw_pair.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile0 + 16);
                                    {
                                        es::simd<uint32_t, 12> t0 = tw_pair.template select<12, 1>(0);
                                        mul24_half_dp4a_k3_m4<3>(k3_half_ni(t0.template select<6, 1>(0), t0[11]), xp, ks_loc * 4 + 0, nr, acc_i0);
                                        mul24_half_dp4a_k3_m4<3>(k3_half_ni(t0.template select<6, 1>(6), t0[5]),  xp, ks_loc * 4 + 2, nr, acc_i0);
                                    }
                                    {
                                        es::simd<uint32_t, 12> t1 = tw_pair.template select<12, 1>(12);
                                        mul24_half_dp4a_k3_m4<3>(k3_half_ni(t1.template select<6, 1>(0), t1[11]), xp, ks_loc * 4 + 0, nr, acc_i1);
                                        mul24_half_dp4a_k3_m4<3>(k3_half_ni(t1.template select<6, 1>(6), t1[5]),  xp, ks_loc * 4 + 2, nr, acc_i1);
                                    }
                                }
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) {
                                    if (t < nr) {
                                        const float st = static_cast<float>(sx4[t]);
                                        acc_f0[t] += es::simd<float, 16>(acc_i0[t]) * st;
                                        acc_f1[t] += es::simd<float, 16>(acc_i1[t]) * st;
                                    }
                                }
                            } else if constexpr (K2 == 4) {
                                const int tc = (col0 >> 4) + ot;
                                es::simd<int32_t, 16> acc_i[4];
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) acc_i[t] = 0;
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    es::simd<uint32_t, 16> tw =
                                        es::block_load<uint32_t, 16>(trellis + (static_cast<size_t>(ks) * ld + tc) * 16u);
                                    es::simd<uint32_t, 8> p0v;
                                    p0v[0] = tw[15];
                                    p0v.template select<7, 1>(1) = tw.template select<7, 1>(0);
                                    mul24_half_dp4a_m4<2>(k4_half_ni(tw.template select<8, 1>(0), p0v), xp, ks_loc * 4 + 0, nr, acc_i);
                                    mul24_half_dp4a_m4<2>(k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7)), xp, ks_loc * 4 + 2, nr, acc_i);
                                }
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) {
                                    if (t < nr) acc_f0[t] += es::simd<float, 16>(acc_i[t]) * static_cast<float>(sx4[t]);
                                }
                            } else {
                                constexpr int W_tile = 4 * K2;
                                const int tc = (col0 >> 4) + ot;
                                es::simd<int32_t, 16> acc_i[4];
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) acc_i[t] = 0;
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    const uint32_t * tile = trellis + (static_cast<size_t>(ks) * ld + tc) * static_cast<size_t>(W_tile);
                                    es::simd<int32_t, 16> w_pack[4];
                                    decode_mul24_tile_pack4_t<K2>(tile, w_pack);
                                    #pragma unroll
                                    for (int t = 0; t < 4; ++t) {
                                        if (t < nr) {
                                            #pragma unroll
                                            for (int g = 0; g < 4; ++g) {
                                                es::simd<int32_t, 16> xv(xp[t][ks_loc * 4 + g]);
                                                acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], w_pack[g], xv);
                                            }
                                        }
                                    }
                                }
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) {
                                    if (t < nr) acc_f0[t] += es::simd<float, 16>(acc_i[t]) * static_cast<float>(sx4[t]);
                                }
                            }
                        }
                        if (blk0 + kSplitK < n_blk) {
                            es::barrier();
                        }
                    }

                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < nr) {
                            const uint32_t tbase = static_cast<uint32_t>(t * kSplitK * 128);
                            if constexpr (K2 == 3) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(sk * 128 + (ot * 2 + 0) * 16)) * 4u, unpermute_k3_ni(acc_f0[t]));
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(sk * 128 + (ot * 2 + 1) * 16)) * 4u, unpermute_k3_ni(acc_f1[t]));
                            } else if constexpr (K2 == 4) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(sk * 128 + ot * 16)) * 4u, unpermute_k4_ni(acc_f0[t]));
                            } else {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(sk * 128 + ot * 16)) * 4u, acc_f0[t]);
                            }
                        }
                    }
                    es::barrier();

                    if (lid < nr) {
                        const int t = lid;
                        const uint32_t rbase = static_cast<uint32_t>(t * kSplitK * 512u);
                        es::simd<float, 128> out_v;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                        out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                        const int32_t pair = sorted_pairs_d[p_base + t];
                        if constexpr (IS_UP) {
                            out_v = clamped_relu2_128(out_v);
                        } else {
                            out_v *= wts_d[pair];
                        }
                        es::block_store<float, 128>(
                            y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                    }
                    if (p_base + 4 < p1) {
                        es::barrier();
                    }
                }
            });
    });
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128_m32_preq(
    const uint32_t * tr, int ld, int tc, int blk,
    const int32_t * xq_d, int n_pairs, int p_base, int p1, int nr,
    es::simd<int32_t, 128> & acc0, es::simd<int32_t, 128> & acc1,
    es::simd<int32_t, 128> & acc2, es::simd<int32_t, 128> & acc3) {
    constexpr int W_m = 4 * K2;
    const size_t blk_pair_base = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs);
    acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 128> B;
        {
            es::simd<int32_t, 16> w[4];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, w);
            B.template select<16, 1>(0) = w[0];
            B.template select<16, 1>(16) = w[1];
            B.template select<16, 1>(32) = w[2];
            B.template select<16, 1>(48) = w[3];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, w);
            B.template select<16, 1>(64) = w[0];
            B.template select<16, 1>(80) = w[1];
            B.template select<16, 1>(96) = w[2];
            B.template select<16, 1>(112) = w[3];
        }
        auto do_grp = [&](int g_base, es::simd<int32_t, 128> & acc) SYCL_ESIMD_FUNCTION {
            es::simd<int32_t, 64> A;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int row = p_base + g_base + r;
                const int idx = (row < p1) ? row : (p1 - 1);
                A.template select<8, 1>(r * 8) = es::block_load<int32_t, 8>(
                    xq_d + (blk_pair_base + static_cast<size_t>(idx)) * 32u + static_cast<size_t>(p * 8));
            }
            acc = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                            xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, B, A);
        };
        do_grp(0, acc0);
        if (nr > 8)  do_grp(8, acc1);
        if (nr > 16) do_grp(16, acc2);
        if (nr > 24) do_grp(24, acc3);
    }
}

template <int K2, bool IS_UP>
void launch_exl3_moe_grouped_preq_impl(sycl::queue & q,
                                       const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                       const uint16_t * svh,
                                       int n_in, int n_out,
                                       const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                       const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                       int n_pairs, const float * wts_d,
                                       const int32_t * xq_d, const float * xs_d, float * y_d) {
    if (max_u <= 0) return;
    constexpr int kSplitK = IS_UP ? 1 : 2;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kOutSlmBytes = static_cast<uint32_t>(8 * kSplitK * 128u * 4u);

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kOutSlmBytes>();
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int tc = (col0 >> 4) + ot;

                for (int p_base = p0; p_base < p1; p_base += 32) {
                    const int nr = (p1 - p_base) < 32 ? (p1 - p_base) : 32;
                    es::simd<float, 128> af0(0.0f), af1(0.0f), af2(0.0f), af3(0.0f);

                    for (int blk = sk; blk < n_blk; blk += kSplitK) {
                        es::simd<int32_t, 128> a0, a1, a2, a3;
                        xmx_dpas_blk128_m32_preq<K2>(trellis, ld, tc, blk, xq_d, n_pairs, p_base, p1, nr, a0, a1, a2, a3);
                        const float * xs_blk = xs_d + static_cast<size_t>(blk) * static_cast<size_t>(n_pairs) + static_cast<size_t>(p_base);
                        auto acc_grp = [&](int g_base, es::simd<int32_t, 128> & ai, es::simd<float, 128> & af) SYCL_ESIMD_FUNCTION {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = (g_base + r < nr) ? xs_blk[g_base + r] : 0.0f;
                                af.template select<16, 1>(r * 16) += es::simd<float, 16>(ai.template select<16, 1>(r * 16)) * sr;
                            }
                        };
                        acc_grp(0, a0, af0);
                        if (nr > 8)  acc_grp(8, a1, af1);
                        if (nr > 16) acc_grp(16, a2, af2);
                        if (nr > 24) acc_grp(24, a3, af3);
                    }

                    auto flush_grp = [&](int rb, es::simd<float, 128> & af_g) SYCL_ESIMD_FUNCTION {
                        const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < bn) {
                                const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                                es::simd<float, 16> v = af_g.template select<16, 1>(r * 16);
                                if constexpr (K2 == 3) {
                                    es::slm_block_store<float, 16>(off, unpermute_k3_ni(v));
                                } else if constexpr (K2 == 4) {
                                    es::slm_block_store<float, 16>(off, unpermute_k4_ni(v));
                                } else if constexpr (K2 == 5) {
                                    es::slm_block_store<float, 16>(off, unpermute_k5_ni(v));
                                } else if constexpr (K2 == 6) {
                                    es::slm_block_store<float, 16>(off, unpermute_k6_ni(v));
                                } else {
                                    es::slm_block_store<float, 16>(off, v);
                                }
                            }
                        }
                        es::barrier();
                        if (lid < bn) {
                            const uint32_t rbase = static_cast<uint32_t>(lid * kSplitK * 512u);
                            es::simd<float, 128> out_v;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                                if constexpr (kSplitK > 1) {
                                    #pragma unroll
                                    for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                        sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                    }
                                }
                                out_v.template select<32, 1>(c * 32) = sum;
                            }
                            out_v *= kScale;
                            had128_vec(out_v);
                            es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                            out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                            const int32_t pair = sorted_pairs_d[p_base + rb + lid];
                            if constexpr (IS_UP) {
                                out_v = clamped_relu2_128(out_v);
                            } else {
                                out_v *= wts_d[pair];
                            }
                            es::block_store<float, 128>(
                                y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                        }
                        es::barrier();
                    };
                    flush_grp(0, af0);
                    if (nr > 8)  flush_grp(8, af1);
                    if (nr > 16) flush_grp(16, af2);
                    if (nr > 24) flush_grp(24, af3);
                }
            });
    });
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128_m64_preq(
    const uint32_t * tr, int ld, int tc, int blk,
    const int32_t * xq_d, int n_pairs, int p_base, int p1, int nr,
    es::simd<int32_t, 128> acc[8]) {
    constexpr int W_m = 4 * K2;
    const size_t blk_pair_base = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs);
    #pragma unroll
    for (int g = 0; g < 8; ++g) acc[g] = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 128> B;
        {
            es::simd<int32_t, 16> w[4];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, w);
            B.template select<16, 1>(0) = w[0];
            B.template select<16, 1>(16) = w[1];
            B.template select<16, 1>(32) = w[2];
            B.template select<16, 1>(48) = w[3];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, w);
            B.template select<16, 1>(64) = w[0];
            B.template select<16, 1>(80) = w[1];
            B.template select<16, 1>(96) = w[2];
            B.template select<16, 1>(112) = w[3];
        }
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            if (g * 8 < nr) {
                es::simd<int32_t, 64> A;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int row = p_base + g * 8 + r;
                    const int idx = (row < p1) ? row : (p1 - 1);
                    A.template select<8, 1>(r * 8) = es::block_load<int32_t, 8>(
                        xq_d + (blk_pair_base + static_cast<size_t>(idx)) * 32u + static_cast<size_t>(p * 8));
                }
                acc[g] = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                                   xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc[g], B, A);
            }
        }
    }
}

template <int K2, bool IS_UP>
void launch_exl3_moe_grouped_preq64_impl(sycl::queue & q,
                                         const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                         const uint16_t * svh,
                                         int n_in, int n_out,
                                         const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                         const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                         int n_pairs, const float * wts_d,
                                         const int32_t * xq_d, const float * xs_d, float * y_d) {
    if (max_u <= 0) return;
    constexpr int kSplitK = IS_UP ? 1 : 2;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kOutSlmBytes = static_cast<uint32_t>(8 * kSplitK * 128u * 4u);

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kOutSlmBytes>();
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int tc = (col0 >> 4) + ot;

                for (int p_base = p0; p_base < p1; p_base += 64) {
                    const int nr = (p1 - p_base) < 64 ? (p1 - p_base) : 64;
                    es::simd<float, 128> af[8];
                    #pragma unroll
                    for (int g = 0; g < 8; ++g) af[g] = 0.0f;

                    for (int blk = sk; blk < n_blk; blk += kSplitK) {
                        es::simd<int32_t, 128> ai[8];
                        xmx_dpas_blk128_m64_preq<K2>(trellis, ld, tc, blk, xq_d, n_pairs, p_base, p1, nr, ai);
                        const float * xs_blk = xs_d + static_cast<size_t>(blk) * static_cast<size_t>(n_pairs) + static_cast<size_t>(p_base);
                        #pragma unroll
                        for (int g = 0; g < 8; ++g) {
                            if (g * 8 < nr) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float sr = (g * 8 + r < nr) ? xs_blk[g * 8 + r] : 0.0f;
                                    af[g].template select<16, 1>(r * 16) += es::simd<float, 16>(ai[g].template select<16, 1>(r * 16)) * sr;
                                }
                            }
                        }
                    }

                    #pragma unroll
                    for (int g = 0; g < 8; ++g) {
                        const int rb = g * 8;
                        if (rb >= nr) break;
                        const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < bn) {
                                const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                                es::simd<float, 16> v = af[g].template select<16, 1>(r * 16);
                                if constexpr (K2 == 3) {
                                    es::slm_block_store<float, 16>(off, unpermute_k3_ni(v));
                                } else if constexpr (K2 == 4) {
                                    es::slm_block_store<float, 16>(off, unpermute_k4_ni(v));
                                } else if constexpr (K2 == 5) {
                                    es::slm_block_store<float, 16>(off, unpermute_k5_ni(v));
                                } else if constexpr (K2 == 6) {
                                    es::slm_block_store<float, 16>(off, unpermute_k6_ni(v));
                                } else {
                                    es::slm_block_store<float, 16>(off, v);
                                }
                            }
                        }
                        es::barrier();
                        if (lid < bn) {
                            const uint32_t rbase = static_cast<uint32_t>(lid * kSplitK * 512u);
                            es::simd<float, 128> out_v;
                            #pragma unroll
                            for (int c = 0; c < 4; ++c) {
                                es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                                if constexpr (kSplitK > 1) {
                                    #pragma unroll
                                    for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                        sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                    }
                                }
                                out_v.template select<32, 1>(c * 32) = sum;
                            }
                            out_v *= kScale;
                            had128_vec(out_v);
                            es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                            out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                            const int32_t pair = sorted_pairs_d[p_base + rb + lid];
                            if constexpr (IS_UP) {
                                out_v = clamped_relu2_128(out_v);
                            } else {
                                out_v *= wts_d[pair];
                            }
                            es::block_store<float, 128>(
                                y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                        }
                        es::barrier();
                    }
                }
            });
    });
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128_m32_slm(
    const uint32_t * tr, int ld, int tc, int blk,
    uint32_t a_slm_sk_base, int nr,
    es::simd<int32_t, 128> & acc0, es::simd<int32_t, 128> & acc1,
    es::simd<int32_t, 128> & acc2, es::simd<int32_t, 128> & acc3) {
    constexpr int W_m = 4 * K2;
    acc0 = 0; acc1 = 0; acc2 = 0; acc3 = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 128> B;
        {
            es::simd<int32_t, 16> w[4];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, w);
            B.template select<16, 1>(0) = w[0];
            B.template select<16, 1>(16) = w[1];
            B.template select<16, 1>(32) = w[2];
            B.template select<16, 1>(48) = w[3];
            decode_mul24_tile_xmx<K2>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, w);
            B.template select<16, 1>(64) = w[0];
            B.template select<16, 1>(80) = w[1];
            B.template select<16, 1>(96) = w[2];
            B.template select<16, 1>(112) = w[3];
        }
        const uint32_t p_base_slm = a_slm_sk_base + static_cast<uint32_t>(p * 1024u);
        auto do_grp = [&](int g_base, es::simd<int32_t, 128> & acc) SYCL_ESIMD_FUNCTION {
            es::simd<int32_t, 64> A = es::slm_block_load<int32_t, 64>(p_base_slm + static_cast<uint32_t>(g_base * 32u));
            acc = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                            xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc, B, A);
        };
        do_grp(0, acc0);
        if (nr > 8)  do_grp(8, acc1);
        if (nr > 16) do_grp(16, acc2);
        if (nr > 24) do_grp(24, acc3);
    }
}

template <int K2, bool IS_UP, bool FUSE_DN_PREQ = false, bool USE_SLM_A = true, int SPLIT_K_OVR = 0>
void launch_exl3_moe_grouped_preq_tiled_impl(sycl::queue & q,
                                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                             const uint16_t * svh,
                                             int n_in, int n_out,
                                             const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                             const int32_t * sorted_pairs_d,
                                             const int32_t * tile_u_d, const int32_t * tile_c0_d,
                                             const int32_t * n_tiles_d, int max_tiles,
                                             int n_pairs, const float * wts_d,
                                             const int32_t * xq_d, const float * xs_d, float * y_d,
                                             const uint16_t * dn_su = nullptr,
                                             int32_t * dn_xq_d = nullptr, float * dn_xs_d = nullptr) {
    if (max_tiles <= 0) return;
    constexpr int kSplitK = (SPLIT_K_OVR > 0) ? SPLIT_K_OVR : (IS_UP ? 1 : 2);
    constexpr int kWgSize = 8 * kSplitK;
    // kOutSlmBytes == kSplitK * 4096 B == exact size of cooperative A-tile staging [kSplitK][4 p][32 rows][8 int32]!
    // Extra kSplitK * 128 B stages xs_blk[32] in SLM alongside A-tile (1x 128B SLM load vs 32 scalar global loads/blk).
    constexpr uint32_t kOutSlmBytes = static_cast<uint32_t>(8 * kSplitK * 128u * 4u);
    constexpr uint32_t kTotalSlmBytes = USE_SLM_A ? (kOutSlmBytes + static_cast<uint32_t>(kSplitK * 128u)) : kOutSlmBytes;

    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_tiles), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlmBytes>();
                const int ti = static_cast<int>(it.get_group(0));
                if (ti >= n_tiles_d[0]) return;
                const int u = tile_u_d[ti];
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p1 = exp_off_d[u + 1];
                const int p_base = tile_c0_d[ti];
                if (p_base >= p1) return;
                const int nr = (p1 - p_base) < 32 ? (p1 - p_base) : 32;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);

                const int col0 = band * 128;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int tc = (col0 >> 4) + ot;
                const uint32_t a_slm_sk = static_cast<uint32_t>(sk * 4096u);
                const uint32_t xs_slm_sk = kOutSlmBytes + static_cast<uint32_t>(sk * 128u);

                es::simd<float, 128> af0(0.0f), af1(0.0f), af2(0.0f), af3(0.0f);

                if constexpr (USE_SLM_A) {
                    for (int blk0 = 0; blk0 < n_blk; blk0 += kSplitK) {
                        const int blk = blk0 + sk;
                        if (blk < n_blk) {
                            const size_t blk_pair_base = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs);
                            // Cooperatively load 32 rows x 128 B (4 rows per ot) + 4 xs scales into SLM
                            es::simd<float, 4> xs4(0.0f);
                            #pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                const int r = ot * 4 + ri;
                                const int row = p_base + r;
                                const int idx = (row < p1) ? row : (p1 - 1);
                                es::simd<int32_t, 32> xrow = es::block_load<int32_t, 32>(
                                    xq_d + (blk_pair_base + static_cast<size_t>(idx)) * 32u);
                                es::slm_block_store<int32_t, 8>(a_slm_sk + static_cast<uint32_t>(0u * 1024u + r * 32u), xrow.template select<8, 1>(0));
                                es::slm_block_store<int32_t, 8>(a_slm_sk + static_cast<uint32_t>(1u * 1024u + r * 32u), xrow.template select<8, 1>(8));
                                es::slm_block_store<int32_t, 8>(a_slm_sk + static_cast<uint32_t>(2u * 1024u + r * 32u), xrow.template select<8, 1>(16));
                                es::slm_block_store<int32_t, 8>(a_slm_sk + static_cast<uint32_t>(3u * 1024u + r * 32u), xrow.template select<8, 1>(24));
                                if (r < nr) { xs4[ri] = xs_d[blk_pair_base + static_cast<size_t>(row)]; }
                            }
                            es::slm_block_store<float, 4>(xs_slm_sk + static_cast<uint32_t>(ot * 16u), xs4);
                        }
                        es::barrier();
                        if (blk < n_blk) {
                            es::simd<int32_t, 128> a0, a1, a2, a3;
                            xmx_dpas_blk128_m32_slm<K2>(trellis, ld, tc, blk, a_slm_sk, nr, a0, a1, a2, a3);
                            es::simd<float, 32> xs_v = es::slm_block_load<float, 32>(xs_slm_sk);
                            auto acc_grp = [&](int g_base, es::simd<int32_t, 128> & ai, es::simd<float, 128> & af) SYCL_ESIMD_FUNCTION {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    const float sr = xs_v[g_base + r];
                                    af.template select<16, 1>(r * 16) += es::simd<float, 16>(ai.template select<16, 1>(r * 16)) * sr;
                                }
                            };
                            acc_grp(0, a0, af0);
                            if (nr > 8)  acc_grp(8, a1, af1);
                            if (nr > 16) acc_grp(16, a2, af2);
                            if (nr > 24) acc_grp(24, a3, af3);
                        }
                        es::barrier();
                    }
                } else {
                    for (int blk = sk; blk < n_blk; blk += kSplitK) {
                        es::simd<int32_t, 128> a0, a1, a2, a3;
                        xmx_dpas_blk128_m32_preq<K2>(trellis, ld, tc, blk, xq_d, n_pairs, p_base, p1, nr, a0, a1, a2, a3);
                        const float * xs_blk = xs_d + static_cast<size_t>(blk) * static_cast<size_t>(n_pairs) + static_cast<size_t>(p_base);
                        auto acc_grp = [&](int g_base, es::simd<int32_t, 128> & ai, es::simd<float, 128> & af) SYCL_ESIMD_FUNCTION {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = (g_base + r < nr) ? xs_blk[g_base + r] : 0.0f;
                                af.template select<16, 1>(r * 16) += es::simd<float, 16>(ai.template select<16, 1>(r * 16)) * sr;
                            }
                        };
                        acc_grp(0, a0, af0);
                        if (nr > 8)  acc_grp(8, a1, af1);
                        if (nr > 16) acc_grp(16, a2, af2);
                        if (nr > 24) acc_grp(24, a3, af3);
                    }
                }

                // Pre-load svh (and dn_su when fusing UP -> DOWN prequant) once per tile for epilogue threads (lid < 8).
                es::simd<float, 128> sv_f;
                es::simd<float, 128> dn_su_f;
                if (lid < 8) {
                    es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                    sv_f = es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                    if constexpr (IS_UP && FUSE_DN_PREQ) {
                        const uint16_t * dn_su_e = dn_su + static_cast<size_t>(eid) * static_cast<size_t>(n_out);
                        es::simd<uint16_t, 128> dsu16 = es::block_load<uint16_t, 128>(dn_su_e + col0);
                        dn_su_f = es::simd<float, 128>(dsu16.template bit_cast_view<sycl::half>());
                    }
                }

                auto flush_grp = [&](int rb, es::simd<float, 128> & af_g, bool need_post_bar) SYCL_ESIMD_FUNCTION {
                    const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < bn) {
                            const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                            es::simd<float, 16> v = af_g.template select<16, 1>(r * 16);
                            if constexpr (K2 == 3) {
                                es::slm_block_store<float, 16>(off, unpermute_k3_ni(v));
                            } else if constexpr (K2 == 4) {
                                es::slm_block_store<float, 16>(off, unpermute_k4_ni(v));
                            } else if constexpr (K2 == 5) {
                                es::slm_block_store<float, 16>(off, unpermute_k5_ni(v));
                            } else if constexpr (K2 == 6) {
                                es::slm_block_store<float, 16>(off, unpermute_k6_ni(v));
                            } else {
                                es::slm_block_store<float, 16>(off, v);
                            }
                        }
                    }
                    es::barrier();
                    if (lid < bn) {
                        const uint32_t rbase = static_cast<uint32_t>(lid * kSplitK * 512u);
                        es::simd<float, 128> out_v;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            if constexpr (kSplitK > 1) {
                                #pragma unroll
                                for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                    sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                }
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        out_v *= sv_f;
                        if constexpr (IS_UP) {
                            out_v = clamped_relu2_128(out_v);
                            if constexpr (FUSE_DN_PREQ) {
                                out_v *= dn_su_f;
                                had128_vec(out_v);
                                es::simd<int32_t, 32> xp_dn;
                                const float sx_dn = quantize_128_s8(out_v, xp_dn);
                                const size_t dst_idx = static_cast<size_t>(band) * static_cast<size_t>(n_pairs) +
                                                       static_cast<size_t>(p_base + rb + lid);
                                es::block_store<int32_t, 32>(dn_xq_d + dst_idx * 32u, xp_dn);
                                dn_xs_d[dst_idx] = sx_dn;
                            } else {
                                const int32_t pair = sorted_pairs_d[p_base + rb + lid];
                                es::block_store<float, 128>(
                                    y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                            }
                        } else {
                            const int32_t pair = sorted_pairs_d[p_base + rb + lid];
                            out_v *= wts_d[pair];
                            es::block_store<float, 128>(
                                y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                        }
                    }
                    if (need_post_bar) { es::barrier(); }
                };
                flush_grp(0, af0, nr > 8);
                if (nr > 8)  flush_grp(8, af1, nr > 16);
                if (nr > 16) flush_grp(16, af2, nr > 24);
                if (nr > 24) flush_grp(24, af3, false);
            });
    });
}

// Fast T=1 pre-quantization: 1 thread per (slot, blk) -> ZERO redundant had128/su loads across output bands.
template <bool IS_UP>
void launch_exl3_prequant_t1_impl(sycl::queue & q,
                                  const uint16_t * su, int n_in,
                                  const int32_t * ids_d, int k,
                                  const float * x_d, int32_t * xq_d, float * xs_d) {
    const int n_blk = n_in >> 7;
    const int total = k * n_blk;
    constexpr int kWg = 8;
    const int n_wg = (total + kWg - 1) / kWg;
    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_wg) * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int idx = static_cast<int>(it.get_global_id(0));
                if (idx >= total) return;
                const int slot = idx / n_blk;
                const int blk = idx - slot * n_blk;
                const int32_t eid = ids_d[slot];
                if (eid < 0) { xs_d[idx] = 0.0f; return; }
                const int b0 = blk * 128;
                const uint16_t * su_e = su + static_cast<size_t>(eid) * static_cast<size_t>(n_in);
                const float * x_src = IS_UP ? x_d : (x_d + static_cast<size_t>(slot) * static_cast<size_t>(n_in));
                es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(su_e + b0);
                es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
                es::simd<float, 128> xh = es::block_load<float, 128>(x_src + b0) * sf;
                had128_vec(xh);
                es::simd<int32_t, 32> xp;
                const float sx = quantize_128_s8(xh, xp);
                es::block_store<int32_t, 32>(xq_d + static_cast<size_t>(idx) * 32u, xp);
                xs_d[idx] = sx;
            });
    });
}

// Pre-quantized zero-K-barrier low-WG-size (16 threads -> fits 2 WGs/Xe2 core in Large GRF!) T=1 EXL3 GEMV.
template <int K2, bool IS_UP>
void launch_exl3_moe_t1_preq_impl(sycl::queue & q,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  const uint16_t * svh, int n_in, int n_out,
                                  const int32_t * ids_d, const float * wts_d, int k,
                                  const int32_t * xq_d, const float * xs_d, float * y_d) {
    constexpr int kSplitK = IS_UP ? 2 : 4;
    constexpr int kTilesPerSplit = (K2 == 3) ? 4 : 8;
    constexpr int kWgSize = kSplitK * kTilesPerSplit;
    constexpr uint32_t kAccSlmBytes = static_cast<uint32_t>(kSplitK * 128 * 4);
    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(k), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kAccSlmBytes>();
                const int slot = static_cast<int>(it.get_group(0));
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int32_t eid = ids_d[slot];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);
                float * y_dst = y_d + static_cast<size_t>(slot) * static_cast<size_t>(n_out);
                const int col0 = band * 128;
                const int ot = lid & (kTilesPerSplit - 1);
                const int sk = lid / kTilesPerSplit;

                es::simd<float, 16> acc_f0(0.0f);
                es::simd<float, 16> acc_f1(0.0f);

                for (int blk = sk; blk < n_blk; blk += kSplitK) {
                    const int idx = slot * n_blk + blk;
                    const float sx = xs_d[idx];
                    if (sx == 0.0f) continue;
                    es::simd<int32_t, 32> x_pack = es::block_load<int32_t, 32>(xq_d + static_cast<size_t>(idx) * 32u);
                    if constexpr (K2 == 3) {
                        const int tc0 = (col0 >> 4) + ot * 2;
                        es::simd<int32_t, 16> acc_i0(0), acc_i1(0);
                        for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                            const int ks = blk * 8 + ks_loc;
                            const uint32_t * tile0 = trellis + (static_cast<size_t>(ks) * ld + tc0) * 12u;
                            es::simd<uint32_t, 24> tw_pair;
                            tw_pair.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile0);
                            tw_pair.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile0 + 16);
                            {
                                es::simd<uint32_t, 12> t0 = tw_pair.template select<12, 1>(0);
                                mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(0), t0[11]),
                                                   x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i0);
                                mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(6), t0[5]),
                                                   x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i0);
                            }
                            {
                                es::simd<uint32_t, 12> t1 = tw_pair.template select<12, 1>(12);
                                mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(0), t1[11]),
                                                   x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i1);
                                mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(6), t1[5]),
                                                   x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i1);
                            }
                        }
                        acc_f0 += es::simd<float, 16>(acc_i0) * sx;
                        acc_f1 += es::simd<float, 16>(acc_i1) * sx;
                    } else if constexpr (K2 == 4) {
                        const int tc = (col0 >> 4) + ot;
                        es::simd<int32_t, 16> acc_i(0);
                        for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                            const int ks = blk * 8 + ks_loc;
                            es::simd<uint32_t, 16> tw =
                                es::block_load<uint32_t, 16>(trellis + (static_cast<size_t>(ks) * ld + tc) * 16u);
                            es::simd<uint32_t, 8> p0v;
                            p0v[0] = tw[15];
                            p0v.template select<7, 1>(1) = tw.template select<7, 1>(0);
                            mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(0), p0v),
                                               x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i);
                            mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7)),
                                               x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i);
                        }
                        acc_f0 += es::simd<float, 16>(acc_i) * sx;
                    } else {
                        constexpr int W_tile = 4 * K2;
                        const int tc = (col0 >> 4) + ot;
                        es::simd<int32_t, 16> acc_i(0);
                        for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                            const int ks = blk * 8 + ks_loc;
                            const uint32_t * tile = trellis + (static_cast<size_t>(ks) * ld + tc) * static_cast<size_t>(W_tile);
                            es::simd<int32_t, 16> w_pack[4];
                            decode_mul24_tile_xmx<K2>(tile, w_pack);
                            #pragma unroll
                            for (int g = 0; g < 4; ++g) {
                                es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                                acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                            }
                        }
                        acc_f0 += es::simd<float, 16>(acc_i) * sx;
                    }
                }

                if constexpr (K2 == 3) {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + (ot * 2 + 0) * 16) * 4u), unpermute_k3_ni(acc_f0));
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + (ot * 2 + 1) * 16) * 4u), unpermute_k3_ni(acc_f1));
                } else if constexpr (K2 == 4) {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k4_ni(acc_f0));
                } else if constexpr (K2 == 5) {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k5_ni(acc_f0));
                } else if constexpr (K2 == 6) {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k6_ni(acc_f0));
                } else {
                    es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f0);
                }
                es::barrier();

                if (lid == 0) {
                    es::simd<float, 128> out_v;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::simd<float, 32> sum = es::slm_block_load<float, 32>(static_cast<uint32_t>(c * 128u));
                        #pragma unroll
                        for (int s_i = 1; s_i < kSplitK; ++s_i) {
                            sum += es::slm_block_load<float, 32>(static_cast<uint32_t>(s_i * 512u + c * 128u));
                        }
                        out_v.template select<32, 1>(c * 32) = sum;
                    }
                    out_v *= kScale;
                    had128_vec(out_v);
                    es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                    out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                    if constexpr (IS_UP) {
                        out_v = clamped_relu2_128(out_v);
                    } else {
                        out_v *= wts_d[slot];
                    }
                    es::block_store<float, 128>(y_dst + col0, out_v);
                }
            });
    });
}

// Pre-quantized zero-K-barrier small-T (T=2..8) EXL3 dp4a kernel with split-K & register-minimal p1-p0==1 fast path.
template <int K2, bool IS_UP>
void launch_exl3_moe_small_t_preq_impl(sycl::queue & q,
                                       const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                       const uint16_t * svh, int n_in, int n_out,
                                       const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                       const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                       int n_pairs, const float * wts_d,
                                       const int32_t * xq_d, const float * xs_d, float * y_d) {
    if (max_u <= 0) return;
    constexpr int kSplitK = IS_UP ? 2 : 4;
    constexpr int kTilesPerSplit = (K2 == 3) ? 4 : 8;
    constexpr int kWgSize = kSplitK * kTilesPerSplit;
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(4 * kSplitK * 128 * 4);
    const int n_bands = n_out >> 7;
    const int n_blk = n_in >> 7;
    const int ld = n_out >> 4;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(max_u), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int u = static_cast<int>(it.get_group(0));
                if (u >= n_uniq_d[0]) return;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const int ot = lid & (kTilesPerSplit - 1);
                const int sk = lid / kTilesPerSplit;

                const int32_t eid = uniq_eids_d[u];
                if (eid < 0) return;
                const uint8_t * exp_raw = (table != nullptr)
                    ? table[eid]
                    : (W + static_cast<size_t>(eid) * static_cast<size_t>(expert_stride));
                if (exp_raw == nullptr) return;

                const int p0 = exp_off_d[u];
                const int p1 = exp_off_d[u + 1];
                if (p0 >= p1) return;

                const uint32_t * trellis = reinterpret_cast<const uint32_t *>(exp_raw);
                const uint16_t * svh_e = svh + static_cast<size_t>(eid) * static_cast<size_t>(n_out);
                const int col0 = band * 128;

                if (p1 - p0 == 1) {
                    es::simd<float, 16> acc_f0(0.0f), acc_f1(0.0f);
                    for (int blk = sk; blk < n_blk; blk += kSplitK) {
                        const size_t pi = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs) + static_cast<size_t>(p0);
                        const float sx = xs_d[pi];
                        if (sx == 0.0f) continue;
                        es::simd<int32_t, 32> x_pack = es::block_load<int32_t, 32>(xq_d + pi * 32u);
                        if constexpr (K2 == 3) {
                            const int tc0 = (col0 >> 4) + ot * 2;
                            es::simd<int32_t, 16> acc_i0(0), acc_i1(0);
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                const uint32_t * tile0 = trellis + (static_cast<size_t>(ks) * ld + tc0) * 12u;
                                es::simd<uint32_t, 24> tw_pair;
                                tw_pair.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile0);
                                tw_pair.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile0 + 16);
                                {
                                    es::simd<uint32_t, 12> t0 = tw_pair.template select<12, 1>(0);
                                    mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(0), t0[11]), x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i0);
                                    mul24_half_dp4a_k3(k3_half_ni(t0.template select<6, 1>(6), t0[5]),  x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i0);
                                }
                                {
                                    es::simd<uint32_t, 12> t1 = tw_pair.template select<12, 1>(12);
                                    mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(0), t1[11]), x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i1);
                                    mul24_half_dp4a_k3(k3_half_ni(t1.template select<6, 1>(6), t1[5]),  x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i1);
                                }
                            }
                            acc_f0 += es::simd<float, 16>(acc_i0) * sx;
                            acc_f1 += es::simd<float, 16>(acc_i1) * sx;
                        } else if constexpr (K2 == 4) {
                            const int tc = (col0 >> 4) + ot;
                            es::simd<int32_t, 16> acc_i(0);
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                es::simd<uint32_t, 16> tw = es::block_load<uint32_t, 16>(trellis + (static_cast<size_t>(ks) * ld + tc) * 16u);
                                es::simd<uint32_t, 8> p0v;
                                p0v[0] = tw[15];
                                p0v.template select<7, 1>(1) = tw.template select<7, 1>(0);
                                mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(0), p0v), x_pack[ks_loc * 4 + 0], x_pack[ks_loc * 4 + 1], acc_i);
                                mul24_half_dp4a<2>(k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7)), x_pack[ks_loc * 4 + 2], x_pack[ks_loc * 4 + 3], acc_i);
                            }
                            acc_f0 += es::simd<float, 16>(acc_i) * sx;
                        } else {
                            constexpr int W_tile = 4 * K2;
                            const int tc = (col0 >> 4) + ot;
                            es::simd<int32_t, 16> acc_i(0);
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                const uint32_t * tile = trellis + (static_cast<size_t>(ks) * ld + tc) * static_cast<size_t>(W_tile);
                                es::simd<int32_t, 16> w_pack[4];
                                decode_mul24_tile_xmx<K2>(tile, w_pack);
                                #pragma unroll
                                for (int g = 0; g < 4; ++g) {
                                    es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                                }
                            }
                            acc_f0 += es::simd<float, 16>(acc_i) * sx;
                        }
                    }
                    if constexpr (K2 == 3) {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + (ot * 2 + 0) * 16) * 4u), unpermute_k3_ni(acc_f0));
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + (ot * 2 + 1) * 16) * 4u), unpermute_k3_ni(acc_f1));
                    } else if constexpr (K2 == 4) {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k4_ni(acc_f0));
                    } else if constexpr (K2 == 5) {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k5_ni(acc_f0));
                    } else if constexpr (K2 == 6) {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), unpermute_k6_ni(acc_f0));
                    } else {
                        es::slm_block_store<float, 16>(static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f0);
                    }
                    es::barrier();
                    if (lid == 0) {
                        es::simd<float, 128> out_v;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                        out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                        const int32_t pair = sorted_pairs_d[p0];
                        if constexpr (IS_UP) out_v = clamped_relu2_128(out_v);
                        else out_v *= wts_d[pair];
                        es::block_store<float, 128>(y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                    }
                    return;
                }

                for (int p_base = p0; p_base < p1; p_base += 4) {
                    const int nr = (p1 - p_base) < 4 ? (p1 - p_base) : 4;
                    es::simd<float, 16> acc_f0[4], acc_f1[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) { acc_f0[t] = 0.0f; acc_f1[t] = 0.0f; }

                    for (int blk = sk; blk < n_blk; blk += kSplitK) {
                        const size_t blk_base = static_cast<size_t>(blk) * static_cast<size_t>(n_pairs) + static_cast<size_t>(p_base);
                        es::simd<int32_t, 32> xp[4];
                        float sx_arr[4];
                        #pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            if (t < nr) {
                                sx_arr[t] = xs_d[blk_base + static_cast<size_t>(t)];
                                xp[t] = es::block_load<int32_t, 32>(xq_d + (blk_base + static_cast<size_t>(t)) * 32u);
                            } else {
                                sx_arr[t] = 0.0f;
                            }
                        }
                        if constexpr (K2 == 3) {
                            const int tc0 = (col0 >> 4) + ot * 2;
                            es::simd<int32_t, 16> acc_i0[4], acc_i1[4];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) { acc_i0[t] = 0; acc_i1[t] = 0; }
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                const uint32_t * tile0 = trellis + (static_cast<size_t>(ks) * ld + tc0) * 12u;
                                es::simd<uint32_t, 24> tw_pair;
                                tw_pair.template select<16, 1>(0) = es::block_load<uint32_t, 16>(tile0);
                                tw_pair.template select<8, 1>(16) = es::block_load<uint32_t, 8>(tile0 + 16);
                                {
                                    es::simd<uint32_t, 12> t0 = tw_pair.template select<12, 1>(0);
                                    mul24_half_dp4a_k3_m4<3>(k3_half_ni(t0.template select<6, 1>(0), t0[11]), xp, ks_loc * 4 + 0, nr, acc_i0);
                                    mul24_half_dp4a_k3_m4<3>(k3_half_ni(t0.template select<6, 1>(6), t0[5]),  xp, ks_loc * 4 + 2, nr, acc_i0);
                                }
                                {
                                    es::simd<uint32_t, 12> t1 = tw_pair.template select<12, 1>(12);
                                    mul24_half_dp4a_k3_m4<3>(k3_half_ni(t1.template select<6, 1>(0), t1[11]), xp, ks_loc * 4 + 0, nr, acc_i1);
                                    mul24_half_dp4a_k3_m4<3>(k3_half_ni(t1.template select<6, 1>(6), t1[5]),  xp, ks_loc * 4 + 2, nr, acc_i1);
                                }
                            }
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                if (t < nr) { acc_f0[t] += es::simd<float, 16>(acc_i0[t]) * sx_arr[t]; acc_f1[t] += es::simd<float, 16>(acc_i1[t]) * sx_arr[t]; }
                            }
                        } else if constexpr (K2 == 4) {
                            const int tc = (col0 >> 4) + ot;
                            es::simd<int32_t, 16> acc_i[4];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) acc_i[t] = 0;
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                es::simd<uint32_t, 16> tw = es::block_load<uint32_t, 16>(trellis + (static_cast<size_t>(ks) * ld + tc) * 16u);
                                es::simd<uint32_t, 8> p0v;
                                p0v[0] = tw[15];
                                p0v.template select<7, 1>(1) = tw.template select<7, 1>(0);
                                mul24_half_dp4a_m4<2>(k4_half_ni(tw.template select<8, 1>(0), p0v), xp, ks_loc * 4 + 0, nr, acc_i);
                                mul24_half_dp4a_m4<2>(k4_half_ni(tw.template select<8, 1>(8), tw.template select<8, 1>(7)), xp, ks_loc * 4 + 2, nr, acc_i);
                            }
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                if (t < nr) acc_f0[t] += es::simd<float, 16>(acc_i[t]) * sx_arr[t];
                            }
                        } else {
                            constexpr int W_tile = 4 * K2;
                            const int tc = (col0 >> 4) + ot;
                            es::simd<int32_t, 16> acc_i[4];
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) acc_i[t] = 0;
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                const uint32_t * tile = trellis + (static_cast<size_t>(ks) * ld + tc) * static_cast<size_t>(W_tile);
                                es::simd<int32_t, 16> w_pack[4];
                                decode_mul24_tile_xmx<K2>(tile, w_pack);
                                #pragma unroll
                                for (int t = 0; t < 4; ++t) {
                                    if (t < nr) {
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g) {
                                            es::simd<int32_t, 16> xv(xp[t][ks_loc * 4 + g]);
                                            acc_i[t] = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i[t], w_pack[g], xv);
                                        }
                                    }
                                }
                            }
                            #pragma unroll
                            for (int t = 0; t < 4; ++t) {
                                if (t < nr) acc_f0[t] += es::simd<float, 16>(acc_i[t]) * sx_arr[t];
                            }
                        }
                    }

                    #pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        if (t < nr) {
                            const uint32_t tbase = static_cast<uint32_t>((t * kSplitK + sk) * 128);
                            if constexpr (K2 == 3) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>((ot * 2 + 0) * 16)) * 4u, unpermute_k3_ni(acc_f0[t]));
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>((ot * 2 + 1) * 16)) * 4u, unpermute_k3_ni(acc_f1[t]));
                            } else if constexpr (K2 == 4) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(ot * 16)) * 4u, unpermute_k4_ni(acc_f0[t]));
                            } else if constexpr (K2 == 5) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(ot * 16)) * 4u, unpermute_k5_ni(acc_f0[t]));
                            } else if constexpr (K2 == 6) {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(ot * 16)) * 4u, unpermute_k6_ni(acc_f0[t]));
                            } else {
                                es::slm_block_store<float, 16>((tbase + static_cast<uint32_t>(ot * 16)) * 4u, acc_f0[t]);
                            }
                        }
                    }
                    es::barrier();
                    if (lid < nr) {
                        const uint32_t rbase = static_cast<uint32_t>(lid * kSplitK * 512u);
                        es::simd<float, 128> out_v;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh_e + col0);
                        out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
                        const int32_t pair = sorted_pairs_d[p_base + lid];
                        if constexpr (IS_UP) out_v = clamped_relu2_128(out_v);
                        else out_v *= wts_d[pair];
                        es::block_store<float, 128>(y_d + static_cast<size_t>(pair) * static_cast<size_t>(n_out) + col0, out_v);
                    }
                    if (p_base + 4 < p1) es::barrier();
                }
            });
    });
}

}  // namespace

void launch_exl3_moe_up_t1(sycl::queue & q, uint32_t type,
                           const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           const uint16_t * su, const uint16_t * svh,
                           int n_in, int n_out, const int32_t * ids_d, int k,
                           const float * x_d, float * y_d,
                           void * scratch_d, size_t scratch_bytes) {
    static const bool use_preq = maya::platform::env_bool("MAYA_EXL3_T1_PREQ", true, "MAYA_NC_EXL3_T1_PREQ");
    const int n_blk = n_in >> 7;
    const size_t xq_bytes = ((static_cast<size_t>(k) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
    const size_t xs_bytes = static_cast<size_t>(k) * static_cast<size_t>(n_blk) * sizeof(float);
    if (use_preq && scratch_d != nullptr && scratch_bytes >= xq_bytes + xs_bytes) {
        auto * xq_d = reinterpret_cast<int32_t *>(scratch_d);
        auto * xs_d = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_bytes);
        launch_exl3_prequant_t1_impl<true>(q, su, n_in, ids_d, k, x_d, xq_d, xs_d);
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_t1_preq_impl<3, true>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, nullptr, k, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_t1_preq_impl<4, true>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, nullptr, k, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_t1_preq_impl<5, true>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, nullptr, k, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_t1_preq_impl<6, true>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, nullptr, k, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_t1_preq_impl<8, true>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, nullptr, k, xq_d, xs_d, y_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_t1");
        }
    }
    switch (type) {
        case nc::T_EXL3_K3: launch_exl3_moe_t1_impl<3, true>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, nullptr, k, x_d, y_d); break;
        case nc::T_EXL3_K4: launch_exl3_moe_t1_impl<4, true>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, nullptr, k, x_d, y_d); break;
        case nc::T_EXL3_K5: launch_exl3_moe_t1_impl<5, true>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, nullptr, k, x_d, y_d); break;
        case nc::T_EXL3_K6: launch_exl3_moe_t1_impl<6, true>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, nullptr, k, x_d, y_d); break;
        case nc::T_EXL3_K8: launch_exl3_moe_t1_impl<8, true>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, nullptr, k, x_d, y_d); break;
        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_t1");
    }
}

void launch_exl3_moe_down_t1(sycl::queue & q, uint32_t type,
                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                             const uint16_t * su, const uint16_t * svh,
                             int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                             const float * xup_d, float * slot_out_d,
                             void * scratch_d, size_t scratch_bytes) {
    static const bool use_preq = maya::platform::env_bool("MAYA_EXL3_T1_PREQ", true, "MAYA_NC_EXL3_T1_PREQ");
    const int n_blk = n_in >> 7;
    const size_t xq_bytes = ((static_cast<size_t>(k) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
    const size_t xs_bytes = static_cast<size_t>(k) * static_cast<size_t>(n_blk) * sizeof(float);
    if (use_preq && scratch_d != nullptr && scratch_bytes >= xq_bytes + xs_bytes) {
        auto * xq_d = reinterpret_cast<int32_t *>(scratch_d);
        auto * xs_d = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_bytes);
        launch_exl3_prequant_t1_impl<false>(q, su, n_in, ids_d, k, xup_d, xq_d, xs_d);
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_t1_preq_impl<3, false>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, wts_d, k, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_t1_preq_impl<4, false>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, wts_d, k, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_t1_preq_impl<5, false>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, wts_d, k, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_t1_preq_impl<6, false>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, wts_d, k, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_t1_preq_impl<8, false>(q, W, table, expert_stride, svh, n_in, n_out, ids_d, wts_d, k, xq_d, xs_d, slot_out_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_t1");
        }
    }
    switch (type) {
        case nc::T_EXL3_K3: launch_exl3_moe_t1_impl<3, false>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d); break;
        case nc::T_EXL3_K4: launch_exl3_moe_t1_impl<4, false>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d); break;
        case nc::T_EXL3_K5: launch_exl3_moe_t1_impl<5, false>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d); break;
        case nc::T_EXL3_K6: launch_exl3_moe_t1_impl<6, false>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d); break;
        case nc::T_EXL3_K8: launch_exl3_moe_t1_impl<8, false>(q, W, table, expert_stride, su, svh, n_in, n_out, ids_d, wts_d, k, xup_d, slot_out_d); break;
        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_t1");
    }
}

void launch_exl3_moe_up_grouped(sycl::queue & q, uint32_t type,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                const uint16_t * su, const uint16_t * svh,
                                int n_in, int n_out, int k,
                                const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                const float * x_d, float * y_d,
                                void * scratch_d, size_t scratch_bytes, int n_pairs,
                                const int32_t * tile_u_d, const int32_t * tile_c0_d,
                                const int32_t * n_tiles_d, int max_tiles,
                                const uint16_t * dn_su, int32_t * dn_xq_d, float * dn_xs_d) {
    if (n_pairs > 0 && n_pairs <= 128 && max_u > 0) {
        static const bool use_sm_preq = maya::platform::env_bool("MAYA_EXL3_SMALL_PREQ", true, "MAYA_NC_EXL3_SMALL_PREQ");
        const int n_blk_s = n_in >> 7;
        const size_t xq_b = ((static_cast<size_t>(n_pairs) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
        const size_t xs_b = static_cast<size_t>(n_blk_s) * static_cast<size_t>(n_pairs) * sizeof(float);
        if (use_sm_preq && scratch_d != nullptr && scratch_bytes >= xq_b + xs_b) {
            auto * xq_d = reinterpret_cast<int32_t *>(scratch_d);
            auto * xs_d = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_b);
            launch_exl3_prequant_impl<true>(q, su, n_in, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, x_d, xq_d, xs_d);
            switch (type) {
                case nc::T_EXL3_K3: launch_exl3_moe_small_t_preq_impl<3, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K4: launch_exl3_moe_small_t_preq_impl<4, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K5: launch_exl3_moe_small_t_preq_impl<5, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K6: launch_exl3_moe_small_t_preq_impl<6, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K8: launch_exl3_moe_small_t_preq_impl<8, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
            }
        }
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_small_t_impl<3, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_small_t_impl<4, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_small_t_impl<5, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_small_t_impl<6, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_small_t_impl<8, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
        }
    }
    const int n_blk = n_in >> 7;
    const size_t xq_bytes = ((static_cast<size_t>(n_pairs) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
    const size_t xs_bytes = static_cast<size_t>(n_blk) * static_cast<size_t>(n_pairs) * sizeof(float);
    if (scratch_d != nullptr && n_pairs >= 64 && max_u > 0 && scratch_bytes >= xq_bytes + xs_bytes) {
        auto * xq_d = reinterpret_cast<int32_t *>(scratch_d);
        auto * xs_d = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_bytes);
        launch_exl3_prequant_impl<true>(q, su, n_in, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, x_d, xq_d, xs_d);
        static const bool use_tiled = maya::platform::env_bool("MAYA_EXL3_TILED", true, "MAYA_NC_EXL3_TILED", "DS4_EXL3_TILED");
        static const bool use_slm_a = maya::platform::env_bool("MAYA_NC_EXL3_SLM_A", true);
        if (use_tiled && tile_u_d != nullptr && tile_c0_d != nullptr && n_tiles_d != nullptr && max_tiles > 0) {
            const bool fuse_dn = (dn_su != nullptr && dn_xq_d != nullptr && dn_xs_d != nullptr);
            auto dispatch_up_tiled = [&](auto slm_tag) {
                constexpr bool SLMA = decltype(slm_tag)::value;
                if (fuse_dn) {
                    switch (type) {
                        case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq_tiled_impl<3, true, true, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d, dn_su, dn_xq_d, dn_xs_d); return;
                        case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq_tiled_impl<4, true, true, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d, dn_su, dn_xq_d, dn_xs_d); return;
                        case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq_tiled_impl<5, true, true, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d, dn_su, dn_xq_d, dn_xs_d); return;
                        case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq_tiled_impl<6, true, true, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d, dn_su, dn_xq_d, dn_xs_d); return;
                        case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq_tiled_impl<8, true, true, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d, dn_su, dn_xq_d, dn_xs_d); return;
                        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
                    }
                } else {
                    switch (type) {
                        case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq_tiled_impl<3, true, false, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                        case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq_tiled_impl<4, true, false, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                        case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq_tiled_impl<5, true, false, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                        case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq_tiled_impl<6, true, false, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                        case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq_tiled_impl<8, true, false, SLMA>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
                    }
                }
            };
            if (use_slm_a) dispatch_up_tiled(std::true_type{});
            else           dispatch_up_tiled(std::false_type{});
            return;
        }
        static const bool use_m64 = []() {
            const char * e = std::getenv("MAYA_NC_EXL3_M64");
            return (e && e[0] == '1');
        }();
        if (use_m64 && n_pairs >= 2048) {
            switch (type) {
                case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq64_impl<3, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq64_impl<4, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq64_impl<5, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq64_impl<6, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq64_impl<8, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
                default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
            }
        }
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq_impl<3, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq_impl<4, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq_impl<5, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq_impl<6, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq_impl<8, true>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, nullptr, xq_d, xs_d, y_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
        }
    }
    switch (type) {
        case nc::T_EXL3_K3: launch_exl3_moe_grouped_impl<3, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); break;
        case nc::T_EXL3_K4: launch_exl3_moe_grouped_impl<4, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); break;
        case nc::T_EXL3_K5: launch_exl3_moe_grouped_impl<5, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); break;
        case nc::T_EXL3_K6: launch_exl3_moe_grouped_impl<6, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); break;
        case nc::T_EXL3_K8: launch_exl3_moe_grouped_impl<8, true>(q, W, table, expert_stride, su, svh, n_in, n_out, k, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, nullptr, x_d, y_d); break;
        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in up_grouped");
    }
}

void launch_exl3_moe_down_grouped(sycl::queue & q, uint32_t type,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  const uint16_t * su, const uint16_t * svh,
                                  int n_in, int n_out,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * xup_d, float * slot_out_d,
                                  void * scratch_d, size_t scratch_bytes, int n_pairs,
                                  const int32_t * tile_u_d, const int32_t * tile_c0_d,
                                  const int32_t * n_tiles_d, int max_tiles,
                                  const int32_t * preq_xq_d, const float * preq_xs_d) {
    if (n_pairs > 0 && n_pairs <= 128 && max_u > 0) {
        static const bool use_sm_preq_dn = maya::platform::env_bool("MAYA_EXL3_SMALL_PREQ", true, "MAYA_NC_EXL3_SMALL_PREQ");
        const int n_blk_s = n_in >> 7;
        const size_t xq_b = ((static_cast<size_t>(n_pairs) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
        const size_t xs_b = static_cast<size_t>(n_blk_s) * static_cast<size_t>(n_pairs) * sizeof(float);
        if (use_sm_preq_dn && scratch_d != nullptr && scratch_bytes >= xq_b + xs_b) {
            auto * xq_d = reinterpret_cast<int32_t *>(scratch_d);
            auto * xs_d = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_b);
            launch_exl3_prequant_impl<false>(q, su, n_in, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, xup_d, xq_d, xs_d);
            switch (type) {
                case nc::T_EXL3_K3: launch_exl3_moe_small_t_preq_impl<3, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K4: launch_exl3_moe_small_t_preq_impl<4, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K5: launch_exl3_moe_small_t_preq_impl<5, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K6: launch_exl3_moe_small_t_preq_impl<6, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K8: launch_exl3_moe_small_t_preq_impl<8, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
            }
        }
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_small_t_impl<3, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_small_t_impl<4, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_small_t_impl<5, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_small_t_impl<6, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_small_t_impl<8, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
        }
    }
    const int n_blk = n_in >> 7;
    const size_t xq_bytes = ((static_cast<size_t>(n_pairs) * static_cast<size_t>(n_in) + 255u) & ~size_t(255u));
    const size_t xs_bytes = static_cast<size_t>(n_blk) * static_cast<size_t>(n_pairs) * sizeof(float);
    const bool have_preq = (preq_xq_d != nullptr && preq_xs_d != nullptr);
    if ((have_preq || (scratch_d != nullptr && scratch_bytes >= xq_bytes + xs_bytes)) && n_pairs >= 64 && max_u > 0) {
        const int32_t * xq_d = have_preq ? preq_xq_d : reinterpret_cast<int32_t *>(scratch_d);
        const float * xs_d   = have_preq ? preq_xs_d : reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(scratch_d) + xq_bytes);
        if (!have_preq) {
            launch_exl3_prequant_impl<false>(q, su, n_in, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, xup_d,
                                             const_cast<int32_t *>(xq_d), const_cast<float *>(xs_d));
        }
        static const bool use_tiled_dn = maya::platform::env_bool("MAYA_EXL3_TILED", true, "MAYA_NC_EXL3_TILED", "DS4_EXL3_TILED");
        static const bool use_slm_a_dn = maya::platform::env_bool("MAYA_NC_EXL3_SLM_A", true);
        static const bool use_dn_sk1   = maya::platform::env_bool("MAYA_NC_EXL3_DN_SK1", true);
        if (use_tiled_dn && tile_u_d != nullptr && tile_c0_d != nullptr && n_tiles_d != nullptr && max_tiles > 0) {
            auto dispatch_dn_tiled = [&](auto slm_tag, auto sk_tag) {
                constexpr bool SLMA = decltype(slm_tag)::value;
                constexpr int  SK   = decltype(sk_tag)::value;
                switch (type) {
                    case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq_tiled_impl<3, false, false, SLMA, SK>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                    case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq_tiled_impl<4, false, false, SLMA, SK>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                    case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq_tiled_impl<5, false, false, SLMA, SK>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                    case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq_tiled_impl<6, false, false, SLMA, SK>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                    case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq_tiled_impl<8, false, false, SLMA, SK>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, tile_u_d, tile_c0_d, n_tiles_d, max_tiles, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                    default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
                }
            };
            if (use_slm_a_dn) {
                if (use_dn_sk1) dispatch_dn_tiled(std::true_type{}, std::integral_constant<int, 1>{});
                else            dispatch_dn_tiled(std::true_type{}, std::integral_constant<int, 2>{});
            } else {
                dispatch_dn_tiled(std::false_type{}, std::integral_constant<int, 2>{});
            }
            return;
        }
        static const bool use_m64_dn = []() {
            const char * e = std::getenv("MAYA_NC_EXL3_M64");
            return (e && e[0] == '1');
        }();
        if (use_m64_dn && n_pairs >= 2048) {
            switch (type) {
                case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq64_impl<3, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq64_impl<4, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq64_impl<5, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq64_impl<6, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq64_impl<8, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
                default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
            }
        }
        switch (type) {
            case nc::T_EXL3_K3: launch_exl3_moe_grouped_preq_impl<3, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K4: launch_exl3_moe_grouped_preq_impl<4, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K5: launch_exl3_moe_grouped_preq_impl<5, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K6: launch_exl3_moe_grouped_preq_impl<6, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
            case nc::T_EXL3_K8: launch_exl3_moe_grouped_preq_impl<8, false>(q, W, table, expert_stride, svh, n_in, n_out, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, n_pairs, wts_d, xq_d, xs_d, slot_out_d); return;
            default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
        }
    }
    switch (type) {
        case nc::T_EXL3_K3: launch_exl3_moe_grouped_impl<3, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); break;
        case nc::T_EXL3_K4: launch_exl3_moe_grouped_impl<4, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); break;
        case nc::T_EXL3_K5: launch_exl3_moe_grouped_impl<5, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); break;
        case nc::T_EXL3_K6: launch_exl3_moe_grouped_impl<6, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); break;
        case nc::T_EXL3_K8: launch_exl3_moe_grouped_impl<8, false>(q, W, table, expert_stride, su, svh, n_in, n_out, 1, uniq_eids_d, exp_off_d, sorted_pairs_d, n_uniq_d, max_u, wts_d, xup_d, slot_out_d); break;
        default: throw std::runtime_error("nc_sycl_exl3: unsupported EXL3 type in down_grouped");
    }
}

}  // namespace nc_sycl_exl3
