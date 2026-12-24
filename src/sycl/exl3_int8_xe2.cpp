// src/sycl/exl3_int8_xe2.cpp - Intel Xe2 ESIMD kernels for EXL3-INT8 (cb == 3, mul24 = 0x00DCD12D).
// Supports VRAM-resident dense/hot layers and RAM->B70 streamed routed experts (single & mixed bitrates).
#include "maya/kernels/exl3_int8_xe2.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <utility>

namespace maya::kernels::exl3::xe2 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

constexpr uint32_t kMul24 = 0x00DCD12Du;
constexpr float kScale = 4.0f * 887.0f / 131072.0f;
constexpr float kHadNorm = 0.088388347648f;  // 1 / sqrt(128)

struct Q81Block {
    uint16_t d;
    uint16_t s;
    int8_t qs[32];
};

SYCL_ESIMD_FUNCTION inline float f16_bits_to_f32(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

SYCL_ESIMD_FUNCTION inline uint16_t f32_to_f16_bits(float v) {
    return sycl::bit_cast<uint16_t>(static_cast<sycl::half>(v));
}

SYCL_ESIMD_FUNCTION inline uint16_t f32_to_bf16_bits(float v) {
    uint32_t u = sycl::bit_cast<uint32_t>(v);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 128> load_f16_as_f32_128(const uint16_t* p) {
    es::simd<uint16_t, 128> raw = es::block_load<uint16_t, 128>(p);
    return es::simd<float, 128>(raw.template bit_cast_view<sycl::half>());
}

// Fully vectorized 128-point Sylvester Hadamard transform / sqrt(128) (7 vector stages, zero scalar loops).
SYCL_ESIMD_FUNCTION inline void had128_vec(es::simd<float, 128>& v) {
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

// Quantize 128 rotated F32 activations into 32 packed s8x4 words in registers (zero scalar packing).
SYCL_ESIMD_FUNCTION inline float quantize_128_s8(const es::simd<float, 128>& xh, es::simd<int32_t, 32>& x_pack) {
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

SYCL_ESIMD_FUNCTION inline float load_rot_q8_128(const float* xf, const Q81Block* xq, const uint16_t* suh, int b0,
                                                 es::simd<int32_t, 32>& x_pack) {
    es::simd<float, 128> xh;
    es::simd<uint16_t, 128> sh = es::block_load<uint16_t, 128>(suh + b0);
    es::simd<float, 128> sf(sh.template bit_cast_view<sycl::half>());
    if (xf != nullptr) {
        xh = es::block_load<float, 128>(xf + b0) * sf;
    } else {
        const int blk0 = b0 >> 5;
        #pragma unroll
        for (int blk = 0; blk < 4; ++blk) {
            const Q81Block* bp = xq + blk0 + blk;
            float d = f16_bits_to_f32(bp->d);
            es::simd<int8_t, 32> qv = es::block_load<int8_t, 32>(bp->qs);
            xh.template select<32, 1>(blk * 32) = (es::simd<float, 32>(qv) * d) * sf.template select<32, 1>(blk * 32);
        }
    }
    had128_vec(xh);
    return quantize_128_s8(xh, x_pack);
}

SYCL_ESIMD_FUNCTION inline float load_f16_q8_128(const uint16_t* x16, int b0, es::simd<int32_t, 32>& x_pack) {
    es::simd<uint16_t, 128> xh16 = es::block_load<uint16_t, 128>(x16 + b0);
    es::simd<float, 128> xf(xh16.template bit_cast_view<sycl::half>());
    return quantize_128_s8(xf, x_pack);
}

// Compile-time specialized 16x16 mul24 tile decode:
// - Coalesced block_load into registers
// - Compile-time constant indices & shifts (zero runtime % W divisions, zero 64-bit emulated shifts)
template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, N> bswap32_vec(es::simd<uint32_t, N> v) {
    return ((v & 0x000000FFu) << 24) | ((v & 0x0000FF00u) << 8) |
           ((v & 0x00FF0000u) >> 8) | (v >> 24);
}

SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> mul24_st_to_q8(es::simd<uint32_t, 16> st) {
    es::simd<uint32_t, 16> prod = st * kMul24;
    es::simd<uint32_t, 16> b =
        (prod & 0xFFu) + ((prod >> 8) & 0xFFu) + ((prod >> 16) & 0xFFu) + (prod >> 24);
    es::simd<int32_t, 16> q = (es::simd<int32_t, 16>(b) - 509) >> 2;
    return es::simd<uint32_t, 16>(q) & 0xFFu;
}

template <int K2, int BaseP, size_t... Cs>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_t(const es::simd<uint32_t, 4 * K2>& tw_v,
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

// Fully vectorized 16-wide SIMD row decoders for K2 = 2, 3, 4, 8 (eliminates 256 scalar lane inserts/tile).
template <int BaseP>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_k2(es::simd<uint8_t, 64>& b64) {
    constexpr int s0 = BaseP + 241;  // ((BaseP + 1) * 2) / 2 + 256 - 16
    constexpr int byte0 = (s0 >> 3) & 31;
    constexpr int bit0 = s0 & 7;
    es::simd<uint32_t, 16> B0 = b64.template select<16, 1>(byte0);
    es::simd<uint32_t, 16> B1 = b64.template select<16, 1>(byte0 + 1);
    es::simd<uint32_t, 16> st;
    if constexpr (bit0 == 0) {
        st = (B0 << 8) | B1;
    } else {
        es::simd<uint32_t, 16> B2 = b64.template select<16, 1>(byte0 + 2);
        st = (((B0 << 16) | (B1 << 8) | B2) >> (8 - bit0)) & 0xFFFFu;
    }
    return mul24_st_to_q8(st);
}

template <int BaseP>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_k3(es::simd<uint8_t, 96>& b96) {
    constexpr int s0_e = ((BaseP + 1) * 3) / 2 + 368;  // c = 0,2,...,14 (+24 bits = +3 bytes per step)
    constexpr int s0_o = s0_e + 12;                    // c = 1,3,...,15 (+24 bits = +3 bytes per step)
    constexpr int by_e = (s0_e >> 3) % 48;
    constexpr int bt_e = s0_e & 7;
    constexpr int by_o = (s0_o >> 3) % 48;
    constexpr int bt_o = s0_o & 7;

    es::simd<uint32_t, 8> e0 = b96.template select<8, 3>(by_e);
    es::simd<uint32_t, 8> e1 = b96.template select<8, 3>(by_e + 1);
    es::simd<uint32_t, 8> st_e;
    if constexpr (bt_e == 0) {
        st_e = (e0 << 8) | e1;
    } else {
        es::simd<uint32_t, 8> e2 = b96.template select<8, 3>(by_e + 2);
        st_e = (((e0 << 16) | (e1 << 8) | e2) >> (8 - bt_e)) & 0xFFFFu;
    }

    es::simd<uint32_t, 8> o0 = b96.template select<8, 3>(by_o);
    es::simd<uint32_t, 8> o1 = b96.template select<8, 3>(by_o + 1);
    es::simd<uint32_t, 8> st_o;
    if constexpr (bt_o == 0) {
        st_o = (o0 << 8) | o1;
    } else {
        es::simd<uint32_t, 8> o2 = b96.template select<8, 3>(by_o + 2);
        st_o = (((o0 << 16) | (o1 << 8) | o2) >> (8 - bt_o)) & 0xFFFFu;
    }

    es::simd<uint32_t, 16> st;
    st.template select<8, 2>(0) = st_e;
    st.template select<8, 2>(1) = st_o;
    return mul24_st_to_q8(st);
}

template <int BaseP>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_k4(es::simd<uint8_t, 128>& b128) {
    constexpr int s0 = 2 * BaseP + 498;  // ((BaseP + 1) * 4) / 2 + 512 - 16
    constexpr int byte0 = (s0 >> 3) & 63;
    constexpr int bit0 = s0 & 7;
    es::simd<uint32_t, 16> B0 = b128.template select<16, 2>(byte0);
    es::simd<uint32_t, 16> B1 = b128.template select<16, 2>(byte0 + 1);
    es::simd<uint32_t, 16> st;
    if constexpr (bit0 == 0) {
        st = (B0 << 8) | B1;
    } else {
        es::simd<uint32_t, 16> B2 = b128.template select<16, 2>(byte0 + 2);
        st = (((B0 << 16) | (B1 << 8) | B2) >> (8 - bit0)) & 0xFFFFu;
    }
    return mul24_st_to_q8(st);
}

template <int BaseP>
SYCL_ESIMD_FUNCTION inline es::simd<uint32_t, 16> decode_mul24_row_k8(es::simd<uint32_t, 64>& tw64) {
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

template <int K2, bool Vec = false>
SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_pack4_t(const uint32_t* tile, es::simd<int32_t, 16> w_pack[4]) {
    constexpr int W = 4 * K2;
    es::simd<uint32_t, W> tw_v;
    if constexpr (W == 8) {
        tw_v = es::block_load<uint32_t, 8>(tile);
    } else if constexpr (W == 12) {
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
    } else {
        #pragma unroll
        for (int i = 0; i < W; i += 4) tw_v.template select<4, 1>(i) = es::block_load<uint32_t, 4>(tile + i);
    }

    if constexpr (Vec && K2 == 2) {
        es::simd<uint32_t, 8> bw = bswap32_vec<8>(tw_v);
        es::simd<uint8_t, 64> b64;
        b64.template select<32, 1>(0) = bw.template bit_cast_view<uint8_t>();
        b64.template select<32, 1>(32) = bw.template bit_cast_view<uint8_t>();
        auto pack_g = [&](auto h_half_c, auto j0_c) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
            constexpr int bp = decltype(h_half_c)::value * 128 + decltype(j0_c)::value;
            es::simd<uint32_t, 16> q0 = decode_mul24_row_k2<bp + 0>(b64);
            es::simd<uint32_t, 16> q1 = decode_mul24_row_k2<bp + 1>(b64);
            es::simd<uint32_t, 16> q2 = decode_mul24_row_k2<bp + 2>(b64);
            es::simd<uint32_t, 16> q3 = decode_mul24_row_k2<bp + 3>(b64);
            es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            return pk.template bit_cast_view<int32_t>();
        };
        w_pack[0] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        w_pack[1] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        w_pack[2] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        w_pack[3] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else if constexpr (Vec && K2 == 3) {
        es::simd<uint32_t, 12> bw = bswap32_vec<12>(tw_v);
        es::simd<uint8_t, 96> b96;
        b96.template select<48, 1>(0) = bw.template bit_cast_view<uint8_t>();
        b96.template select<48, 1>(48) = bw.template bit_cast_view<uint8_t>();
        auto pack_g = [&](auto h_half_c, auto j0_c) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
            constexpr int bp = decltype(h_half_c)::value * 128 + decltype(j0_c)::value;
            es::simd<uint32_t, 16> q0 = decode_mul24_row_k3<bp + 0>(b96);
            es::simd<uint32_t, 16> q1 = decode_mul24_row_k3<bp + 1>(b96);
            es::simd<uint32_t, 16> q2 = decode_mul24_row_k3<bp + 2>(b96);
            es::simd<uint32_t, 16> q3 = decode_mul24_row_k3<bp + 3>(b96);
            es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            return pk.template bit_cast_view<int32_t>();
        };
        w_pack[0] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        w_pack[1] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        w_pack[2] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        w_pack[3] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else if constexpr (Vec && K2 == 4) {
        es::simd<uint32_t, 16> bw = bswap32_vec<16>(tw_v);
        es::simd<uint8_t, 128> b128;
        b128.template select<64, 1>(0) = bw.template bit_cast_view<uint8_t>();
        b128.template select<64, 1>(64) = bw.template bit_cast_view<uint8_t>();
        auto pack_g = [&](auto h_half_c, auto j0_c) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 16> {
            constexpr int bp = decltype(h_half_c)::value * 128 + decltype(j0_c)::value;
            es::simd<uint32_t, 16> q0 = decode_mul24_row_k4<bp + 0>(b128);
            es::simd<uint32_t, 16> q1 = decode_mul24_row_k4<bp + 1>(b128);
            es::simd<uint32_t, 16> q2 = decode_mul24_row_k4<bp + 2>(b128);
            es::simd<uint32_t, 16> q3 = decode_mul24_row_k4<bp + 3>(b128);
            es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
            return pk.template bit_cast_view<int32_t>();
        };
        w_pack[0] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 0>{});
        w_pack[1] = pack_g(std::integral_constant<int, 0>{}, std::integral_constant<int, 4>{});
        w_pack[2] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 0>{});
        w_pack[3] = pack_g(std::integral_constant<int, 1>{}, std::integral_constant<int, 4>{});
    } else if constexpr (Vec && K2 == 8) {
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

// Generic fallback 16x16 mul24 tile decode: loads tile ONCE into register buffer via block_load<4>.
SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_pack4_dyn(const uint32_t* tile, int k2,
                                                            es::simd<int32_t, 16> w_pack[4]) {
    const int W = 4 * k2;
    const int ring = 128 * k2;
    uint32_t tw[64];
    for (int i = 0; i < W; i += 4) {
        es::simd<uint32_t, 4> chunk = es::block_load<uint32_t, 4>(tile + i);
        tw[i + 0] = chunk[0];
        tw[i + 1] = chunk[1];
        tw[i + 2] = chunk[2];
        tw[i + 3] = chunk[3];
    }

    auto decode_row = [&](int h_half, int j) -> es::simd<uint32_t, 16> {
        es::simd<uint32_t, 16> st;
        const int base_p = h_half * 128 + j;
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            const int p = base_p + c * 8;
            const int b1 = ((p + 1) * k2) / 2 + ring;
            const int i1 = (b1 - 1) >> 5;
            const int i0 = (b1 - 16) >> 5;
            const int sh = ((i1 + 1) << 5) - b1;
            const uint64_t m = (static_cast<uint64_t>(tw[i0 % W]) << 32) | static_cast<uint64_t>(tw[i1 % W]);
            st[c] = static_cast<uint32_t>((m >> sh) & 0xFFFFu);
        }
        es::simd<uint32_t, 16> prod = st * kMul24;
        es::simd<uint32_t, 16> b =
            (prod & 0xFFu) + ((prod >> 8) & 0xFFu) + ((prod >> 16) & 0xFFu) + (prod >> 24);
        es::simd<int32_t, 16> q = (es::simd<int32_t, 16>(b) - 509) >> 2;
        return es::simd<uint32_t, 16>(q) & 0xFFu;
    };

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        const int h_half = g >> 1;
        const int j0 = (g & 1) * 4;
        es::simd<uint32_t, 16> q0 = decode_row(h_half, j0 + 0);
        es::simd<uint32_t, 16> q1 = decode_row(h_half, j0 + 1);
        es::simd<uint32_t, 16> q2 = decode_row(h_half, j0 + 2);
        es::simd<uint32_t, 16> q3 = decode_row(h_half, j0 + 3);
        es::simd<uint32_t, 16> pk = q0 | (q1 << 8) | (q2 << 16) | (q3 << 24);
        w_pack[g] = pk.template bit_cast_view<int32_t>();
    }
}

SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_pack4(const uint32_t* tile, int k2,
                                                        es::simd<int32_t, 16> w_pack[4]) {
    if (k2 == 3) { decode_mul24_tile_pack4_t<3>(tile, w_pack); return; }
    if (k2 == 4) { decode_mul24_tile_pack4_t<4>(tile, w_pack); return; }
    if (k2 == 8) { decode_mul24_tile_pack4_t<8>(tile, w_pack); return; }
    if (k2 == 2) { decode_mul24_tile_pack4_t<2>(tile, w_pack); return; }
    if (k2 == 5) { decode_mul24_tile_pack4_t<5>(tile, w_pack); return; }
    if (k2 == 6) { decode_mul24_tile_pack4_t<6>(tile, w_pack); return; }
    decode_mul24_tile_pack4_dyn(tile, k2, w_pack);
}

template <int K2, bool Vec = false>
SYCL_ESIMD_FUNCTION inline void decode_mul24_tile_pack4_k(const uint32_t* tile, int k2,
                                                          es::simd<int32_t, 16> w_pack[4]) {
    if constexpr (K2 > 0) {
        (void)k2;
        decode_mul24_tile_pack4_t<K2, Vec>(tile, w_pack);
    } else {
        decode_mul24_tile_pack4(tile, k2, w_pack);
    }
}

SYCL_ESIMD_FUNCTION inline int find_mix_class(const MixedLayouts* mx, unsigned long long ptr) {
    for (int c = 0; c < mx->n; ++c) {
        if (ptr >= mx->lo[c] && ptr < mx->hi[c]) return c;
    }
    return 0;
}

const MixedLayouts* stage_mix(sycl::queue& q, const MixedLayouts& mix) {
    if (mix.n <= 0) return nullptr;
    constexpr int kMixCache = 128;
    static MixedLayouts* d_pool = nullptr;
    static MixedLayouts h_pool[kMixCache];
    static int n_used = 0;
    static int next_evict = 0;
    if (d_pool == nullptr) {
        d_pool = sycl::malloc_device<MixedLayouts>(kMixCache, q);
    }
    for (int i = 0; i < n_used; ++i) {
        if (std::memcmp(&h_pool[i], &mix, sizeof(MixedLayouts)) == 0) {
            return d_pool + i;
        }
    }
    const int slot = (n_used < kMixCache) ? (n_used++) : ((next_evict++) & (kMixCache - 1));
    h_pool[slot] = mix;
    q.memcpy(d_pool + slot, &h_pool[slot], sizeof(MixedLayouts));
    return d_pool + slot;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 128> clamped_swiglu_vec(es::simd<float, 128> g, es::simd<float, 128> u,
                                                                   float limit) {
    if (limit > 0.0f) {
        g = es::min<float>(g, limit);
        u = es::max<float>(es::min<float>(u, limit), -limit);
    }
    es::simd<float, 128> sig = 1.0f / (1.0f + es::exp(-g));
    return (g * sig) * u;
}

// Compute 128 output columns [c0 .. c0+127] for 1 activation using mul24 + s8 dp4a.
SYCL_ESIMD_FUNCTION inline es::simd<float, 128> mul24_band_128_one(
    const uint32_t* trellis, int ld, int k, int k2, const uint16_t* suh, const uint16_t* svh,
    int c0, const float* xf, const Q81Block* xq, const uint16_t* x16, bool do_out_rot) {
    const int W = 4 * k2;
    const int tc0 = c0 >> 4;
    const int n_blk = k >> 7;
    es::simd<float, 128> out_v(0.0f);

    for (int blk = 0; blk < n_blk; ++blk) {
        const int b0 = blk * 128;
        es::simd<int32_t, 32> x_pack;
        const float sx = (x16 != nullptr) ? load_f16_q8_128(x16, b0, x_pack)
                                          : load_rot_q8_128(xf, xq, suh, b0, x_pack);
        if (sx == 0.0f) continue;

        for (int ot = 0; ot < 8; ++ot) {
            es::simd<int32_t, 16> acc_i(0);
            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                const int ks = blk * 8 + ks_loc;
                const uint32_t* tile = trellis + (static_cast<size_t>(ks) * ld + (tc0 + ot)) * W;
                es::simd<int32_t, 16> w_pack[4];
                decode_mul24_tile_pack4(tile, k2, w_pack);
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                }
            }
            es::simd<float, 16> cur = out_v.template select<16, 1>(ot * 16);
            cur += es::simd<float, 16>(acc_i) * sx;
            out_v.template select<16, 1>(ot * 16) = cur;
        }
    }

    out_v *= kScale;
    if (do_out_rot) {
        had128_vec(out_v);
        es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(svh + c0);
        out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>());
    }
    return out_v;
}

}  // namespace

struct MvJobFlat {
    const uint32_t* trellis;
    const uint16_t* suh;
    const uint16_t* svh;
    const float* xf;
    const void* xq;
    const float* bias;
    float* y;
    size_t xf_cs;
    size_t xq_cs;
    size_t y_cs;
    int k;
    int n_bands;
    int ld;
    int k2;
    int ncol;
    float alpha;
};

struct MvBatch16 {
    MvJobFlat j[16];
    int count;
};

template <int M, int K2, bool Vec = false>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128(
    const uint32_t* tr, int ld, int tc, int blk, int k2_m,
    uint32_t x_slm_base, int sk, int kSplitK_v, bool row_major_slot,
    es::simd<int32_t, M * 16>& acc_i);

template <int K2>
void launch_mv_batch(sycl::queue& q, const MvBatch16& batch, int max_ncol, int max_bands) {
    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;  // 32 threads per band: ot = lid & 7, sk = lid >> 3
    constexpr uint32_t kXSlmOff = 0u;
    constexpr uint32_t kSxSlmOff = 512u;
    constexpr uint32_t kOutSlmOff = 640u;
    constexpr uint32_t kTotalSlm = 2688u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(batch.count),
                                             static_cast<size_t>(max_ncol),
                                             static_cast<size_t>(max_bands) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int bi = static_cast<int>(it.get_group(0));
                const int tok = static_cast<int>(it.get_group(1));
                const int band = static_cast<int>(it.get_group(2));
                const int lid = static_cast<int>(it.get_local_id(2));
                const MvJobFlat f = batch.j[bi];
                if (tok >= f.ncol || band >= f.n_bands) return;

                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int k2_v = (K2 > 0) ? K2 : f.k2;
                const int W = 4 * k2_v;
                const int n_blk = f.k >> 7;
                const float* xf = f.xf ? (f.xf + static_cast<size_t>(tok) * f.xf_cs) : nullptr;
                const Q81Block* xq = f.xq ? reinterpret_cast<const Q81Block*>(
                                                static_cast<const uint8_t*>(f.xq) + static_cast<size_t>(tok) * f.xq_cs)
                                          : nullptr;

                es::simd<float, 16> acc_f(0.0f);
                for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                    const int blk = blk_base + sk;
                    if (ot == 0 && blk < n_blk) {
                        es::simd<int32_t, 32> xp;
                        const float sx = load_rot_q8_128(xf, xq, f.suh, blk * 128, xp);
                        es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u), xp);
                        es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u),
                                                      es::simd<float, 4>(sx));
                    }
                    es::barrier();
                    if (blk < n_blk) {
                        const float sx = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u))[0];
                        if (sx != 0.0f) {
                            if constexpr (K2 == 2) {
                                es::simd<int32_t, 32> x_pack =
                                    es::slm_block_load<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u));
                                es::simd<int32_t, 16> acc_i(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    const uint32_t* tile = f.trellis + (static_cast<size_t>(ks) * f.ld + tc) * W;
                                    es::simd<int32_t, 16> w_pack[4];
                                    decode_mul24_tile_pack4_t<2, false>(tile, w_pack);
                                    #pragma unroll
                                    for (int g = 0; g < 4; ++g) {
                                        es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                                        acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                                    }
                                }
                                acc_f += es::simd<float, 16>(acc_i) * sx;
                            } else {
                                es::simd<int32_t, 16> acc_i;
                                xmx_dpas_blk128<1, K2, true>(f.trellis, f.ld, tc, blk, f.k2, kXSlmOff, sk, kSplitK, false, acc_i);
                                acc_f += es::simd<float, 16>(acc_i) * sx;
                            }
                        }
                    }
                    es::barrier();
                }

                es::slm_block_store<float, 16>(
                    kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f);
                es::barrier();
                if (lid == 0) {
                    es::simd<float, 128> out_v;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::simd<float, 32> sum = es::slm_block_load<float, 32>(
                            kOutSlmOff + static_cast<uint32_t>(c * 128u));
                        #pragma unroll
                        for (int s_i = 1; s_i < kSplitK; ++s_i) {
                            sum += es::slm_block_load<float, 32>(
                                kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                        }
                        out_v.template select<32, 1>(c * 32) = sum;
                    }
                    out_v *= kScale;
                    had128_vec(out_v);
                    es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(f.svh + col0);
                    out_v *= es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>()) * f.alpha;
                    if (f.bias != nullptr) out_v += es::block_load<float, 128>(f.bias + col0);
                    es::block_store<float, 128>(f.y + static_cast<size_t>(tok) * f.y_cs + col0, out_v);
                }
            });
    });
}

template <int M, int K2, bool Vec>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128(
    const uint32_t* tr, int ld, int tc, int blk, int k2_m,
    uint32_t x_slm_base, int sk, int kSplitK_v, bool row_major_slot,
    es::simd<int32_t, M * 16>& acc_i) {
    const int W_m = (K2 > 0) ? (4 * K2) : (4 * k2_m);
    acc_i = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 16> w0[4], w1[4];
        decode_mul24_tile_pack4_k<K2, Vec>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, k2_m, w0);
        decode_mul24_tile_pack4_k<K2, Vec>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, k2_m, w1);
        es::simd<int32_t, 128> B;
        B.template select<16, 1>(0) = w0[0];
        B.template select<16, 1>(16) = w0[1];
        B.template select<16, 1>(32) = w0[2];
        B.template select<16, 1>(48) = w0[3];
        B.template select<16, 1>(64) = w1[0];
        B.template select<16, 1>(80) = w1[1];
        B.template select<16, 1>(96) = w1[2];
        B.template select<16, 1>(112) = w1[3];

        es::simd<int32_t, M * 8> A;
        #pragma unroll
        for (int r = 0; r < M; ++r) {
            const uint32_t slot = row_major_slot ? static_cast<uint32_t>(r * kSplitK_v + sk)
                                                 : static_cast<uint32_t>(sk * M + r);
            A.template select<8, 1>(r * 8) =
                es::slm_block_load<int32_t, 8>(x_slm_base + slot * 128u + static_cast<uint32_t>(p * 32u));
        }
        acc_i = xmx::dpas<8, M, int32_t, int32_t, int32_t, int32_t,
                          xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc_i, B, A);
    }
}

template <int K2>
SYCL_ESIMD_FUNCTION inline void xmx_dpas_blk128_m16(
    const uint32_t* tr, int ld, int tc, int blk, int k2_m,
    uint32_t x_slm_base, int sk, int kSplitK_v, int nr,
    es::simd<int32_t, 128>& acc_i0, es::simd<int32_t, 128>& acc_i1) {
    const int W_m = (K2 > 0) ? (4 * K2) : (4 * k2_m);
    acc_i0 = 0;
    acc_i1 = 0;
    for (int p = 0; p < 4; ++p) {
        const int ks0 = blk * 8 + p * 2;
        es::simd<int32_t, 16> w0[4], w1[4];
        decode_mul24_tile_pack4_k<K2>(tr + (static_cast<size_t>(ks0 + 0) * ld + tc) * W_m, k2_m, w0);
        decode_mul24_tile_pack4_k<K2>(tr + (static_cast<size_t>(ks0 + 1) * ld + tc) * W_m, k2_m, w1);
        es::simd<int32_t, 128> B;
        B.template select<16, 1>(0) = w0[0];
        B.template select<16, 1>(16) = w0[1];
        B.template select<16, 1>(32) = w0[2];
        B.template select<16, 1>(48) = w0[3];
        B.template select<16, 1>(64) = w1[0];
        B.template select<16, 1>(80) = w1[1];
        B.template select<16, 1>(96) = w1[2];
        B.template select<16, 1>(112) = w1[3];

        es::simd<int32_t, 64> A0;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            const uint32_t slot = static_cast<uint32_t>(r * kSplitK_v + sk);
            A0.template select<8, 1>(r * 8) =
                es::slm_block_load<int32_t, 8>(x_slm_base + slot * 128u + static_cast<uint32_t>(p * 32u));
        }
        acc_i0 = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                           xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc_i0, B, A0);

        if (nr > 8) {
            es::simd<int32_t, 64> A1;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const uint32_t slot = static_cast<uint32_t>((8 + r) * kSplitK_v + sk);
                A1.template select<8, 1>(r * 8) =
                    es::slm_block_load<int32_t, 8>(x_slm_base + slot * 128u + static_cast<uint32_t>(p * 32u));
            }
            acc_i1 = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                               xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(acc_i1, B, A1);
        }
    }
}

template <int K2>
void launch_mv_batch4(sycl::queue& q, const MvBatch16& batch, int max_ncol, int max_bands) {
    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;  // 32 threads per band: ot = lid & 7, sk = lid >> 3
    constexpr uint32_t kXSlmOff = 0u;     // kSplitK * 4 * 128 B = 2048 B
    constexpr uint32_t kSxSlmOff = 2048u; // kSplitK * 4 * 16 B  = 256 B
    constexpr uint32_t kOutSlmOff = 2304u;// kSplitK * 128 * 4 B = 2048 B
    constexpr uint32_t kTotalSlm = 4352u;
    const int n_tgrp = (max_ncol + 3) >> 2;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(batch.count),
                                             static_cast<size_t>(n_tgrp),
                                             static_cast<size_t>(max_bands) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int bi = static_cast<int>(it.get_group(0));
                const int tok0 = static_cast<int>(it.get_group(1)) * 4;
                const int band = static_cast<int>(it.get_group(2));
                const int lid = static_cast<int>(it.get_local_id(2));
                const MvJobFlat f = batch.j[bi];
                if (tok0 >= f.ncol || band >= f.n_bands) return;
                const int nt = (f.ncol - tok0) < 4 ? (f.ncol - tok0) : 4;

                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int k2_v = (K2 > 0) ? K2 : f.k2;
                const int W = 4 * k2_v;
                const int n_blk = f.k >> 7;

                es::simd<float, 16> acc_f[4];
                #pragma unroll
                for (int t = 0; t < 4; ++t) acc_f[t] = 0.0f;

                for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                    const int blk = blk_base + sk;
                    if (ot < nt && blk < n_blk) {
                        const int tok = tok0 + ot;
                        const float* xf = f.xf ? (f.xf + static_cast<size_t>(tok) * f.xf_cs) : nullptr;
                        const Q81Block* xq = f.xq ? reinterpret_cast<const Q81Block*>(
                                                        static_cast<const uint8_t*>(f.xq) + static_cast<size_t>(tok) * f.xq_cs)
                                                  : nullptr;
                        es::simd<int32_t, 32> xp;
                        const float sx = load_rot_q8_128(xf, xq, f.suh, blk * 128, xp);
                        es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>((sk * 4 + ot) * 128u), xp);
                        es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + ot) * 16u),
                                                      es::simd<float, 4>(sx));
                    }
                    es::barrier();
                    if (blk < n_blk) {
                        const float sx0 = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 0) * 16u))[0];
                        const float sx1 = nt >= 2 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 1) * 16u))[0] : 0.0f;
                        const float sx2 = nt >= 3 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 2) * 16u))[0] : 0.0f;
                        const float sx3 = nt >= 4 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 3) * 16u))[0] : 0.0f;
                        if (sx0 != 0.0f || sx1 != 0.0f || sx2 != 0.0f || sx3 != 0.0f) {
                            es::simd<int32_t, 64> acc_i;
                            xmx_dpas_blk128<4, K2, true>(f.trellis, f.ld, tc, blk, f.k2, kXSlmOff, sk, kSplitK, false, acc_i);
                            if (sx0 != 0.0f) acc_f[0] += es::simd<float, 16>(acc_i.template select<16, 1>(0)) * sx0;
                            if (sx1 != 0.0f) acc_f[1] += es::simd<float, 16>(acc_i.template select<16, 1>(16)) * sx1;
                            if (sx2 != 0.0f) acc_f[2] += es::simd<float, 16>(acc_i.template select<16, 1>(32)) * sx2;
                            if (sx3 != 0.0f) acc_f[3] += es::simd<float, 16>(acc_i.template select<16, 1>(48)) * sx3;
                        }
                    }
                    es::barrier();
                }

                es::simd<float, 128> sv_f;
                if (lid == 0) {
                    es::simd<uint16_t, 128> sv16 = es::block_load<uint16_t, 128>(f.svh + col0);
                    sv_f = es::simd<float, 128>(sv16.template bit_cast_view<sycl::half>()) * f.alpha;
                }
                for (int t = 0; t < nt; ++t) {
                    es::slm_block_store<float, 16>(
                        kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f[t]);
                    es::barrier();
                    if (lid == 0) {
                        es::simd<float, 128> out_v;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(
                                kOutSlmOff + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(
                                    kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        out_v *= sv_f;
                        if (f.bias != nullptr) out_v += es::block_load<float, 128>(f.bias + col0);
                        es::block_store<float, 128>(f.y + static_cast<size_t>(tok0 + t) * f.y_cs + col0, out_v);
                    }
                    es::barrier();
                }
            });
    });
}

bool mv(const MvJob* jobs, int n, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    auto dispatch_list = [&](const int* idx, int count, bool use4) {
        for (int base = 0; base < count; base += 16) {
            MvBatch16 batch{};
            batch.count = std::min(16, count - base);
            int max_ncol = 1;
            int max_bands = 1;
            int uniform_k2 = jobs[idx[base]].m->k2;
            for (int bi = 0; bi < batch.count; ++bi) {
                const MvJob& job = jobs[idx[base + bi]];
                const Mat& m = *job.m;
                MvJobFlat& f = batch.j[bi];
                f.trellis = m.trellis;
                f.suh = m.suh;
                f.svh = m.svh;
                f.xf = job.xf;
                f.xq = job.xq;
                f.bias = job.bias;
                f.y = job.y;
                f.xf_cs = job.xf_cs;
                f.xq_cs = job.xq_cs;
                f.y_cs = job.y_cs;
                f.k = m.k;
                f.n_bands = m.n >> 7;
                f.ld = m.ld > 0 ? m.ld : (m.n >> 4);
                f.k2 = m.k2;
                f.ncol = job.ncol;
                f.alpha = job.alpha;
                if (f.ncol > max_ncol) max_ncol = f.ncol;
                if (f.n_bands > max_bands) max_bands = f.n_bands;
                if (f.k2 != uniform_k2) uniform_k2 = 0;
            }
            if (use4) {
                if (uniform_k2 == 2) launch_mv_batch4<2>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 3) launch_mv_batch4<3>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 4) launch_mv_batch4<4>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 8) launch_mv_batch4<8>(q, batch, max_ncol, max_bands);
                else launch_mv_batch4<0>(q, batch, max_ncol, max_bands);
            } else {
                if (uniform_k2 == 2) launch_mv_batch<2>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 3) launch_mv_batch<3>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 4) launch_mv_batch<4>(q, batch, max_ncol, max_bands);
                else if (uniform_k2 == 8) launch_mv_batch<8>(q, batch, max_ncol, max_bands);
                else launch_mv_batch<0>(q, batch, max_ncol, max_bands);
            }
        }
    };
    int idx1[256], idxm[256];
    int n1 = 0, nm = 0;
    for (int i = 0; i < n; ++i) {
        if (jobs[i].ncol <= 1) {
            idx1[n1++] = i;
            if (n1 == 256) { dispatch_list(idx1, n1, false); n1 = 0; }
        } else {
            idxm[nm++] = i;
            if (nm == 256) { dispatch_list(idxm, nm, true); nm = 0; }
        }
    }
    if (n1 > 0) dispatch_list(idx1, n1, false);
    if (nm > 0) dispatch_list(idxm, nm, true);
    return true;
}

struct GuJobFlat {
    const uint32_t* g_tr;
    const uint16_t* g_suh;
    const uint16_t* g_svh;
    const uint32_t* u_tr;
    const uint16_t* u_suh;
    const uint16_t* u_svh;
    const float* xf;
    float* h_out;
    size_t xf_cs;
    size_t h_cs;
    int k;
    int n_bands;
    int g_ld;
    int u_ld;
    int g_k2;
    int u_k2;
    int ncol;
};

struct GuBatch8 {
    GuJobFlat j[8];
    int count;
};

template <int K2>
void launch_gu_swiglu1(sycl::queue& q, const GuBatch8& batch, int max_bands, float limit) {
    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;      // 32 threads: ot = lid & 7, sk = lid >> 3
    constexpr uint32_t kXSlmOff = 0u;         // 4 sk * 128 B = 512 B
    constexpr uint32_t kSxSlmOff = 512u;      // 4 sk * 16 B  = 64 B
    constexpr uint32_t kOutSlmOff = 576u;     // 4 sk * 128 f = 2048 B
    constexpr uint32_t kGateSlmOff = 2624u;   // 128 f = 512 B
    constexpr uint32_t kTotalSlm = 3136u;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(batch.count),
                                             static_cast<size_t>(max_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int bi = static_cast<int>(it.get_group(0));
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const GuJobFlat f = batch.j[bi];
                if (band >= f.n_bands) return;

                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int n_blk = f.k >> 7;

                auto run_proj = [&](const uint32_t* tr, const uint16_t* suh, const uint16_t* svh,
                                    int ld, int k2_m, es::simd<float, 128>& out_v) SYCL_ESIMD_FUNCTION {
                    const int k2_v = (K2 > 0) ? K2 : k2_m;
                    const int W = 4 * k2_v;
                    es::simd<float, 16> acc_f(0.0f);
                    for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                        const int blk = blk_base + sk;
                        if (ot == 0 && blk < n_blk) {
                            es::simd<int32_t, 32> xp;
                            const float sx = load_rot_q8_128(f.xf, nullptr, suh, blk * 128, xp);
                            es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u), xp);
                            es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u),
                                                          es::simd<float, 4>(sx));
                        }
                        es::barrier();
                        if (blk < n_blk) {
                            const float sx = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u))[0];
                            if (sx != 0.0f) {
                                if constexpr (K2 == 2) {
                                    es::simd<int32_t, 32> x_pack =
                                        es::slm_block_load<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u));
                                    es::simd<int32_t, 16> acc_i(0);
                                    for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                        const int ks = blk * 8 + ks_loc;
                                        const uint32_t* tile = tr + (static_cast<size_t>(ks) * ld + tc) * W;
                                        es::simd<int32_t, 16> w_pack[4];
                                        decode_mul24_tile_pack4_t<2, true>(tile, w_pack);
                                        #pragma unroll
                                        for (int g = 0; g < 4; ++g) {
                                            es::simd<int32_t, 16> xv(x_pack[ks_loc * 4 + g]);
                                            acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[g], xv);
                                        }
                                    }
                                    acc_f += es::simd<float, 16>(acc_i) * sx;
                                } else {
                                    es::simd<int32_t, 16> acc_i;
                                    xmx_dpas_blk128<1, K2, true>(tr, ld, tc, blk, k2_m, kXSlmOff, sk, kSplitK, false, acc_i);
                                    acc_f += es::simd<float, 16>(acc_i) * sx;
                                }
                            }
                        }
                        es::barrier();
                    }
                    es::slm_block_store<float, 16>(
                        kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f);
                    es::barrier();
                    if (lid == 0) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(
                                kOutSlmOff + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(
                                    kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        out_v *= load_f16_as_f32_128(svh + col0);
                    }
                };

                es::simd<float, 128> vg;
                run_proj(f.g_tr, f.g_suh, f.g_svh, f.g_ld, f.g_k2, vg);
                if (lid == 0) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::slm_block_store<float, 32>(kGateSlmOff + static_cast<uint32_t>(c * 128u),
                                                       vg.template select<32, 1>(c * 32));
                    }
                }
                es::barrier();

                es::simd<float, 128> vu;
                run_proj(f.u_tr, f.u_suh, f.u_svh, f.u_ld, f.u_k2, vu);
                if (lid == 0) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        vg.template select<32, 1>(c * 32) =
                            es::slm_block_load<float, 32>(kGateSlmOff + static_cast<uint32_t>(c * 128u));
                    }
                    es::block_store<float, 128>(f.h_out + col0, clamped_swiglu_vec(vg, vu, limit));
                }
            });
    });
}

template <int K2>
void launch_gu_swiglu4(sycl::queue& q, const GuBatch8& batch, int max_ncol, int max_bands, float limit) {
    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;       // 32 threads: ot = lid & 7, sk = lid >> 3
    constexpr uint32_t kXSlmOff = 0u;          // 4 sk * 4 tok * 128 B = 2048 B
    constexpr uint32_t kSxSlmOff = 2048u;      // 4 sk * 4 tok * 16 B  = 256 B
    constexpr uint32_t kOutSlmOff = 2304u;     // 4 tok * 4 sk * 128 f = 8192 B
    constexpr uint32_t kGateSlmOff = 10496u;   // 4 tok * 128 f = 2048 B
    constexpr uint32_t kTotalSlm = 12544u;
    const int n_tgrp = (max_ncol + 3) >> 2;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(batch.count),
                                             static_cast<size_t>(n_tgrp),
                                             static_cast<size_t>(max_bands) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int bi = static_cast<int>(it.get_group(0));
                const int tok0 = static_cast<int>(it.get_group(1)) * 4;
                const int band = static_cast<int>(it.get_group(2));
                const int lid = static_cast<int>(it.get_local_id(2));
                const GuJobFlat f = batch.j[bi];
                if (tok0 >= f.ncol || band >= f.n_bands) return;
                const int nt = (f.ncol - tok0) < 4 ? (f.ncol - tok0) : 4;

                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int n_blk = f.k >> 7;

                auto run_proj = [&](const uint32_t* tr, const uint16_t* suh, const uint16_t* svh,
                                    int ld, int k2_m, es::simd<float, 128>& out_v) SYCL_ESIMD_FUNCTION {
                    es::simd<float, 16> acc_f[4];
                    #pragma unroll
                    for (int t = 0; t < 4; ++t) acc_f[t] = 0.0f;

                    for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                        const int blk = blk_base + sk;
                        if (ot < nt && blk < n_blk) {
                            const float* xf = f.xf + static_cast<size_t>(tok0 + ot) * f.xf_cs;
                            es::simd<int32_t, 32> xp;
                            const float sx = load_rot_q8_128(xf, nullptr, suh, blk * 128, xp);
                            es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>((sk * 4 + ot) * 128u), xp);
                            es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + ot) * 16u),
                                                          es::simd<float, 4>(sx));
                        }
                        es::barrier();
                        if (blk < n_blk) {
                            const float sx0 = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 0) * 16u))[0];
                            const float sx1 = nt >= 2 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 1) * 16u))[0] : 0.0f;
                            const float sx2 = nt >= 3 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 2) * 16u))[0] : 0.0f;
                            const float sx3 = nt >= 4 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((sk * 4 + 3) * 16u))[0] : 0.0f;
                            if (sx0 != 0.0f || sx1 != 0.0f || sx2 != 0.0f || sx3 != 0.0f) {
                                es::simd<int32_t, 64> acc_i;
                                xmx_dpas_blk128<4, K2, true>(tr, ld, tc, blk, k2_m, kXSlmOff, sk, kSplitK, false, acc_i);
                                if (sx0 != 0.0f) acc_f[0] += es::simd<float, 16>(acc_i.template select<16, 1>(0)) * sx0;
                                if (sx1 != 0.0f) acc_f[1] += es::simd<float, 16>(acc_i.template select<16, 1>(16)) * sx1;
                                if (sx2 != 0.0f) acc_f[2] += es::simd<float, 16>(acc_i.template select<16, 1>(32)) * sx2;
                                if (sx3 != 0.0f) acc_f[3] += es::simd<float, 16>(acc_i.template select<16, 1>(48)) * sx3;
                            }
                        }
                        es::barrier();
                    }

                    for (int t = 0; t < nt; ++t) {
                        es::slm_block_store<float, 16>(
                            kOutSlmOff + static_cast<uint32_t>(((t * kSplitK + sk) * 128 + ot * 16) * 4u), acc_f[t]);
                    }
                    es::barrier();
                    if (lid < nt) {
                        const uint32_t tbase = kOutSlmOff + static_cast<uint32_t>(lid * kSplitK * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(tbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(tbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            out_v.template select<32, 1>(c * 32) = sum;
                        }
                        out_v *= kScale;
                        had128_vec(out_v);
                        out_v *= load_f16_as_f32_128(svh + col0);
                    }
                };

                es::simd<float, 128> vg;
                run_proj(f.g_tr, f.g_suh, f.g_svh, f.g_ld, f.g_k2, vg);
                if (lid < nt) {
                    const uint32_t gbase = kGateSlmOff + static_cast<uint32_t>(lid * 512u);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::slm_block_store<float, 32>(gbase + static_cast<uint32_t>(c * 128u),
                                                       vg.template select<32, 1>(c * 32));
                    }
                }
                es::barrier();

                es::simd<float, 128> vu;
                run_proj(f.u_tr, f.u_suh, f.u_svh, f.u_ld, f.u_k2, vu);
                if (lid < nt) {
                    const uint32_t gbase = kGateSlmOff + static_cast<uint32_t>(lid * 512u);
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        vg.template select<32, 1>(c * 32) =
                            es::slm_block_load<float, 32>(gbase + static_cast<uint32_t>(c * 128u));
                    }
                    es::block_store<float, 128>(f.h_out + static_cast<size_t>(tok0 + lid) * f.h_cs + col0,
                                                clamped_swiglu_vec(vg, vu, limit));
                }
            });
    });
}

bool mv_gate_up_swiglu(const GateUpSwigluJob* jobs, int n, float limit, cudaStream_t s) {
    if (n <= 0) return true;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    for (int base = 0; base < n; base += 8) {
        GuBatch8 batch{};
        batch.count = std::min(8, n - base);
        int max_ncol = 1;
        int max_bands = 1;
        int uniform_k2 = jobs[base].gate->k2;
        for (int bi = 0; bi < batch.count; ++bi) {
            const GateUpSwigluJob& job = jobs[base + bi];
            const Mat& mg = *job.gate;
            const Mat& mu = *job.up;
            GuJobFlat& f = batch.j[bi];
            f.g_tr = mg.trellis;
            f.g_suh = mg.suh;
            f.g_svh = mg.svh;
            f.u_tr = mu.trellis;
            f.u_suh = mu.suh;
            f.u_svh = mu.svh;
            f.xf = job.xf;
            f.h_out = job.h_out;
            f.xf_cs = job.xf_cs;
            f.h_cs = job.h_cs;
            f.k = mg.k;
            f.n_bands = mg.n >> 7;
            f.g_ld = mg.ld > 0 ? mg.ld : (mg.n >> 4);
            f.u_ld = mu.ld > 0 ? mu.ld : (mu.n >> 4);
            f.g_k2 = mg.k2;
            f.u_k2 = mu.k2;
            f.ncol = job.ncol;
            if (f.ncol > max_ncol) max_ncol = f.ncol;
            if (f.n_bands > max_bands) max_bands = f.n_bands;
            if (f.g_k2 != uniform_k2 || f.u_k2 != uniform_k2) uniform_k2 = 0;
        }
        if (max_ncol <= 1) {
            if (uniform_k2 == 2) launch_gu_swiglu1<2>(q, batch, max_bands, limit);
            else if (uniform_k2 == 3) launch_gu_swiglu1<3>(q, batch, max_bands, limit);
            else if (uniform_k2 == 4) launch_gu_swiglu1<4>(q, batch, max_bands, limit);
            else if (uniform_k2 == 8) launch_gu_swiglu1<8>(q, batch, max_bands, limit);
            else launch_gu_swiglu1<0>(q, batch, max_bands, limit);
        } else {
            if (uniform_k2 == 2) launch_gu_swiglu4<2>(q, batch, max_ncol, max_bands, limit);
            else if (uniform_k2 == 3) launch_gu_swiglu4<3>(q, batch, max_ncol, max_bands, limit);
            else if (uniform_k2 == 4) launch_gu_swiglu4<4>(q, batch, max_ncol, max_bands, limit);
            else if (uniform_k2 == 8) launch_gu_swiglu4<8>(q, batch, max_ncol, max_bands, limit);
            else launch_gu_swiglu4<0>(q, batch, max_ncol, max_bands, limit);
        }
    }
    return true;
}

void moe_gate_up(const MoeArgs& a, const float* x, float* h_out, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int n_bands = a.n_ff >> 7;
    if (a.k <= 0 || n_bands <= 0) return;
    const MixedLayouts* d_mix = stage_mix(q, a.mix);
    const ExpertLayout base_lay = a.lay;
    const unsigned long long* plan_ptr = a.plan_ptr;
    const int n_embd = a.n_embd, n_ff = a.n_ff;
    const float limit = a.limit;

    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;      // 32 threads per (pick, band)
    constexpr uint32_t kXSlmOff = 0u;         // 4 sk * 128 B = 512 B
    constexpr uint32_t kSxSlmOff = 512u;      // 4 sk * 16 B  = 64 B
    constexpr uint32_t kOutSlmOff = 576u;     // 4 sk * 128 floats = 2048 B
    constexpr uint32_t kGateOutSlmOff = 2624u;// 128 floats = 512 B
    constexpr uint32_t kTotalSlm = 3136u;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.k), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int pick = static_cast<int>(it.get_group(0));
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const unsigned long long ptr = plan_ptr[pick];
                if (ptr == 0ull) return;

                const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int ld = n_ff >> 4;
                const int n_blk = n_embd >> 7;

                auto run_one = [&](const uint32_t* tr, const uint16_t* suh, const uint16_t* svh, int k2_m,
                                   es::simd<float, 128>& v_out) SYCL_ESIMD_FUNCTION {
                    const int W_m = 4 * k2_m;
                    es::simd<float, 16> acc_f(0.0f);
                    for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                        const int blk = blk_base + sk;
                        if (ot == 0 && blk < n_blk) {
                            es::simd<int32_t, 32> xp;
                            const float sx = load_rot_q8_128(x, nullptr, suh, blk * 128, xp);
                            es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u), xp);
                            es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u), es::simd<float, 4>(sx));
                        }
                        es::barrier();
                        if (blk < n_blk) {
                            const float sx = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u))[0];
                            if (sx != 0.0f) {
                                es::simd<int32_t, 16> acc_i(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    es::simd<int32_t, 16> w_pack[4];
                                    decode_mul24_tile_pack4(tr + (static_cast<size_t>(ks) * ld + tc) * W_m, k2_m, w_pack);
                                    es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
                                        kXSlmOff + static_cast<uint32_t>(sk * 128u + ks_loc * 16u));
                                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[0], es::simd<int32_t, 16>(x4[0]));
                                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[1], es::simd<int32_t, 16>(x4[1]));
                                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[2], es::simd<int32_t, 16>(x4[2]));
                                    acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[3], es::simd<int32_t, 16>(x4[3]));
                                }
                                acc_f += es::simd<float, 16>(acc_i) * sx;
                            }
                        }
                        es::barrier();
                    }
                    es::slm_block_store<float, 16>(kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f);
                    es::barrier();
                    if (lid == 0) {
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sv = es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sv += es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            v_out.template select<32, 1>(c * 32) = sv;
                        }
                        v_out *= kScale;
                        had128_vec(v_out);
                        v_out *= load_f16_as_f32_128(svh + col0);
                    }
                    es::barrier();
                };

                es::simd<float, 128> vg;
                run_one(reinterpret_cast<const uint32_t*>(blob + lay.trellis[0]),
                        reinterpret_cast<const uint16_t*>(blob + lay.suh[0]),
                        reinterpret_cast<const uint16_t*>(blob + lay.svh[0]), lay.k2[0], vg);
                if (lid == 0) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::slm_block_store<float, 32>(kGateOutSlmOff + static_cast<uint32_t>(c * 128u),
                                                       vg.template select<32, 1>(c * 32));
                    }
                }
                es::barrier();

                es::simd<float, 128> vu;
                run_one(reinterpret_cast<const uint32_t*>(blob + lay.trellis[1]),
                        reinterpret_cast<const uint16_t*>(blob + lay.suh[1]),
                        reinterpret_cast<const uint16_t*>(blob + lay.svh[1]), lay.k2[1], vu);
                if (lid == 0) {
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        vg.template select<32, 1>(c * 32) =
                            es::slm_block_load<float, 32>(kGateOutSlmOff + static_cast<uint32_t>(c * 128u));
                    }
                    es::block_store<float, 128>(h_out + static_cast<size_t>(pick) * n_ff + col0,
                                                clamped_swiglu_vec(vg, vu, limit));
                }
            });
    });
}

void moe_down(const MoeArgs& a, const float* h_in, const float* sh_out, float* out, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int n_bands = a.n_embd >> 7;
    if (a.k <= 0 || n_bands <= 0) return;
    const MixedLayouts* d_mix = stage_mix(q, a.mix);
    const ExpertLayout base_lay = a.lay;
    const unsigned long long* plan_ptr = a.plan_ptr;
    const float* plan_w = a.plan_w;
    const float* cpu_picks = a.cpu_picks;
    const int* cpu_pmask = a.cpu_pmask;
    const size_t cpu_pick_stride = a.cpu_pick_stride;
    const float* cpu_part = a.cpu_part;
    const int* cpu_flag = a.cpu_flag;
    const int k_picks = a.k, n_embd = a.n_embd, n_ff = a.n_ff;

    static float* d_part = nullptr;
    static size_t d_part_cap = 0;
    const size_t need = static_cast<size_t>(k_picks) * static_cast<size_t>(n_embd);
    if (need > d_part_cap) {
        if (d_part != nullptr) sycl::free(d_part, q);
        d_part = sycl::malloc_device<float>(need, q);
        d_part_cap = need;
    }
    float* part_buf = d_part;

    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kXSlmOff = 0u;
    constexpr uint32_t kSxSlmOff = 512u;
    constexpr uint32_t kOutSlmOff = 576u;
    constexpr uint32_t kTotalSlm = 2624u;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(k_picks), static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int pick = static_cast<int>(it.get_group(0));
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const unsigned long long ptr = plan_ptr[pick];
                if (ptr == 0ull) return;

                const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int ld = n_embd >> 4;
                const int n_blk = n_ff >> 7;
                const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + lay.trellis[2]);
                const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + lay.suh[2]);
                const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + lay.svh[2]);
                const int k2 = lay.k2[2];
                const int W = 4 * k2;
                const float* hp = h_in + static_cast<size_t>(pick) * n_ff;

                es::simd<float, 16> acc_f(0.0f);
                for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                    const int blk = blk_base + sk;
                    if (ot == 0 && blk < n_blk) {
                        es::simd<int32_t, 32> xp;
                        const float sx = load_rot_q8_128(hp, nullptr, suh, blk * 128, xp);
                        es::slm_block_store<int32_t, 32>(kXSlmOff + static_cast<uint32_t>(sk * 128u), xp);
                        es::slm_block_store<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u), es::simd<float, 4>(sx));
                    }
                    es::barrier();
                    if (blk < n_blk) {
                        const float sx = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>(sk * 16u))[0];
                        if (sx != 0.0f) {
                            es::simd<int32_t, 16> acc_i(0);
                            for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                const int ks = blk * 8 + ks_loc;
                                es::simd<int32_t, 16> w_pack[4];
                                decode_mul24_tile_pack4(tr + (static_cast<size_t>(ks) * ld + tc) * W, k2, w_pack);
                                es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
                                    kXSlmOff + static_cast<uint32_t>(sk * 128u + ks_loc * 16u));
                                acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[0], es::simd<int32_t, 16>(x4[0]));
                                acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[1], es::simd<int32_t, 16>(x4[1]));
                                acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[2], es::simd<int32_t, 16>(x4[2]));
                                acc_i = es::dp4a<int32_t, int32_t, int32_t, int32_t>(acc_i, w_pack[3], es::simd<int32_t, 16>(x4[3]));
                            }
                            acc_f += es::simd<float, 16>(acc_i) * sx;
                        }
                    }
                    es::barrier();
                }
                es::slm_block_store<float, 16>(kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), acc_f);
                es::barrier();
                if (lid == 0) {
                    es::simd<float, 128> vd;
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        es::simd<float, 32> sv = es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(c * 128u));
                        #pragma unroll
                        for (int s_i = 1; s_i < kSplitK; ++s_i) {
                            sv += es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                        }
                        vd.template select<32, 1>(c * 32) = sv;
                    }
                    vd *= kScale;
                    had128_vec(vd);
                    vd *= load_f16_as_f32_128(svh + col0);
                    es::block_store<float, 128>(part_buf + static_cast<size_t>(pick) * n_embd + col0, vd);
                }
            });
    });

    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<1>(static_cast<size_t>(n_bands)), [=](sycl::id<1> id) SYCL_ESIMD_KERNEL {
            const int col0 = static_cast<int>(id[0]) * 128;
            es::simd<float, 128> total(0.0f);
            if (sh_out != nullptr) total = es::block_load<float, 128>(sh_out + col0);
            for (int pick = 0; pick < k_picks; ++pick) {
                if (plan_ptr[pick] != 0ull) {
                    total += es::block_load<float, 128>(part_buf + static_cast<size_t>(pick) * n_embd + col0) * plan_w[pick];
                } else if (cpu_picks != nullptr && cpu_pmask != nullptr && ((cpu_pmask[0] >> pick) & 1) != 0) {
                    total += es::block_load<float, 128>(cpu_picks + static_cast<size_t>(pick) * cpu_pick_stride + col0);
                }
            }
            if (cpu_part != nullptr && cpu_flag != nullptr && cpu_flag[0] != 0) {
                total += es::block_load<float, 128>(cpu_part + col0);
            }
            es::block_store<float, 128>(out + col0, total);
        });
    });
}

// Zero-spill helper: accumulate 1..4 rows against a single decoded tile weight w_pack[4] using SLM x_pack (0.25 GRF).
template <int NR>
SYCL_ESIMD_FUNCTION inline void dp4a_rows_from_slm(
    uint32_t x_slm_base, int sk, int ks_loc,
    const es::simd<int32_t, 16> w_pack[4],
    float s0, float s1, float s2, float s3,
    es::simd<int32_t, 16>& a0, es::simd<int32_t, 16>& a1,
    es::simd<int32_t, 16>& a2, es::simd<int32_t, 16>& a3) {
    constexpr int kSplitK = 4;
    if (s0 != 0.0f) {
        es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
            x_slm_base + static_cast<uint32_t>((0 * kSplitK + sk) * 128u + ks_loc * 16u));
        a0 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a0, w_pack[0], es::simd<int32_t, 16>(x4[0]));
        a0 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a0, w_pack[1], es::simd<int32_t, 16>(x4[1]));
        a0 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a0, w_pack[2], es::simd<int32_t, 16>(x4[2]));
        a0 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a0, w_pack[3], es::simd<int32_t, 16>(x4[3]));
    }
    if constexpr (NR >= 2) {
        if (s1 != 0.0f) {
            es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
                x_slm_base + static_cast<uint32_t>((1 * kSplitK + sk) * 128u + ks_loc * 16u));
            a1 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a1, w_pack[0], es::simd<int32_t, 16>(x4[0]));
            a1 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a1, w_pack[1], es::simd<int32_t, 16>(x4[1]));
            a1 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a1, w_pack[2], es::simd<int32_t, 16>(x4[2]));
            a1 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a1, w_pack[3], es::simd<int32_t, 16>(x4[3]));
        }
    }
    if constexpr (NR >= 3) {
        if (s2 != 0.0f) {
            es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
                x_slm_base + static_cast<uint32_t>((2 * kSplitK + sk) * 128u + ks_loc * 16u));
            a2 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a2, w_pack[0], es::simd<int32_t, 16>(x4[0]));
            a2 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a2, w_pack[1], es::simd<int32_t, 16>(x4[1]));
            a2 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a2, w_pack[2], es::simd<int32_t, 16>(x4[2]));
            a2 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a2, w_pack[3], es::simd<int32_t, 16>(x4[3]));
        }
    }
    if constexpr (NR >= 4) {
        if (s3 != 0.0f) {
            es::simd<int32_t, 4> x4 = es::slm_block_load<int32_t, 4>(
                x_slm_base + static_cast<uint32_t>((3 * kSplitK + sk) * 128u + ks_loc * 16u));
            a3 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a3, w_pack[0], es::simd<int32_t, 16>(x4[0]));
            a3 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a3, w_pack[1], es::simd<int32_t, 16>(x4[1]));
            a3 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a3, w_pack[2], es::simd<int32_t, 16>(x4[2]));
            a3 = es::dp4a<int32_t, int32_t, int32_t, int32_t>(a3, w_pack[3], es::simd<int32_t, 16>(x4[3]));
        }
    }
}

bool win_experts(const WinArgs& a, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const size_t x_stride = a.x_stride != 0 ? a.x_stride : static_cast<size_t>(a.n_embd);
    const size_t out_stride = a.out_stride != 0 ? a.out_stride : static_cast<size_t>(a.n_embd);
    const size_t cpu_stride = a.cpu_stride != 0 ? a.cpu_stride : static_cast<size_t>(a.n_embd);
    const int groups = (a.max_groups > 0 && a.max_groups < a.T * a.k) ? a.max_groups : (a.T * a.k);
    const MixedLayouts* d_mix = a.do_experts ? stage_mix(q, a.mix) : nullptr;
    const ExpertLayout base_lay = a.lay;
    const int* n_groups = a.n_groups;
    const unsigned long long* grp_ptr = a.grp_ptr;
    const int* grp_start = a.grp_start;
    const int* grp_ent = a.grp_ent;
    const float* x_in = a.x;
    float* h_buf = a.h;
    float* part_buf = a.part;
    const int n_embd = a.n_embd, n_ff = a.n_ff;
    const float limit = a.limit;

    if (a.do_experts) {
        const int ff_bands = n_ff >> 7;
        const int emb_bands = n_embd >> 7;
        constexpr int kSplitK = 4;
        constexpr int kWgSize = 8 * kSplitK;
        constexpr uint32_t kXSlmOff = 0u;
        constexpr uint32_t kSxSlmOff = 2048u;
        constexpr uint32_t kOutSlmOff = 2304u;
        constexpr uint32_t kGateOutSlmOff = 4352u;
        constexpr uint32_t kTotalSlmGU = 6400u;
        constexpr uint32_t kTotalSlmDN = 4352u;

        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), static_cast<size_t>(ff_bands) * kWgSize),
                                  sycl::range<2>(1, kWgSize)),
                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                    es::slm_init<kTotalSlmGU>();
                    const int g = static_cast<int>(it.get_group(0));
                    const int band = static_cast<int>(it.get_group(1));
                    const int lid = static_cast<int>(it.get_local_id(1));
                    if (g >= n_groups[0]) return;
                    const unsigned long long ptr = grp_ptr[g];
                    if (ptr == 0ull) return;
                    const int s0 = grp_start[g], s1 = grp_start[g + 1];
                    if (s1 <= s0) return;

                    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                    const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                    const int ot = lid & 7;
                    const int sk = lid >> 3;
                    const int col0 = band * 128;
                    const int tc = (col0 >> 4) + ot;
                    const int ld = n_ff >> 4;
                    const int n_blk = n_embd >> 7;

                    for (int p_base = s0; p_base < s1; p_base += 4) {
                        const int nr = (s1 - p_base) < 4 ? (s1 - p_base) : 4;
                        auto run_pass = [&](const uint32_t* tr, const uint16_t* suh, int k2_m,
                                            es::simd<float, 16>& af0, es::simd<float, 16>& af1,
                                            es::simd<float, 16>& af2, es::simd<float, 16>& af3) SYCL_ESIMD_FUNCTION {
                            const int W_m = 4 * k2_m;
                            af0 = 0.0f; af1 = 0.0f; af2 = 0.0f; af3 = 0.0f;
                            for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                                const int blk = blk_base + sk;
                                if (blk < n_blk && ot < nr) {
                                    const int ent = grp_ent[p_base + ot];
                                    const float* xp = x_in + static_cast<size_t>(ent / 8) * x_stride;
                                    es::simd<int32_t, 32> xp_q;
                                    const float sx = load_rot_q8_128(xp, nullptr, suh, blk * 128, xp_q);
                                    const uint32_t slot = static_cast<uint32_t>(ot * kSplitK + sk);
                                    es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, xp_q);
                                    es::slm_block_store<float, 4>(kSxSlmOff + slot * 16u, es::simd<float, 4>(sx));
                                }
                                es::barrier();
                                if (blk < n_blk) {
                                    const float sx0 = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((0 * kSplitK + sk) * 16u))[0];
                                    const float sx1 = nr >= 2 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((1 * kSplitK + sk) * 16u))[0] : 0.0f;
                                    const float sx2 = nr >= 3 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((2 * kSplitK + sk) * 16u))[0] : 0.0f;
                                    const float sx3 = nr >= 4 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((3 * kSplitK + sk) * 16u))[0] : 0.0f;
                                    es::simd<int32_t, 16> ai0(0), ai1(0), ai2(0), ai3(0);
                                    for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                        const int ks = blk * 8 + ks_loc;
                                        es::simd<int32_t, 16> w_pack[4];
                                        decode_mul24_tile_pack4(tr + (static_cast<size_t>(ks) * ld + tc) * W_m, k2_m, w_pack);
                                        dp4a_rows_from_slm<4>(kXSlmOff, sk, ks_loc, w_pack, sx0, sx1, sx2, sx3, ai0, ai1, ai2, ai3);
                                    }
                                    if (sx0 != 0.0f) af0 += es::simd<float, 16>(ai0) * sx0;
                                    if (sx1 != 0.0f) af1 += es::simd<float, 16>(ai1) * sx1;
                                    if (sx2 != 0.0f) af2 += es::simd<float, 16>(ai2) * sx2;
                                    if (sx3 != 0.0f) af3 += es::simd<float, 16>(ai3) * sx3;
                                }
                                es::barrier();
                            }
                        };
                        auto reduce_row = [&](es::simd<float, 16> af, const uint16_t* svh, es::simd<float, 128>& v_out) SYCL_ESIMD_FUNCTION {
                            es::slm_block_store<float, 16>(kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), af);
                            es::barrier();
                            if (lid == 0) {
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    es::simd<float, 32> sv = es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(c * 128u));
                                    #pragma unroll
                                    for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                        sv += es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                    }
                                    v_out.template select<32, 1>(c * 32) = sv;
                                }
                                v_out *= kScale;
                                had128_vec(v_out);
                                v_out *= load_f16_as_f32_128(svh + col0);
                            }
                            es::barrier();
                        };

                        es::simd<float, 16> af0, af1, af2, af3;
                        const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + lay.svh[0]);
                        run_pass(reinterpret_cast<const uint32_t*>(blob + lay.trellis[0]),
                                 reinterpret_cast<const uint16_t*>(blob + lay.suh[0]), lay.k2[0], af0, af1, af2, af3);
                        auto save_g = [&](int r, es::simd<float, 16> af) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 128> vg;
                            reduce_row(af, svh_g, vg);
                            if (lid == 0) {
                                const uint32_t goff = kGateOutSlmOff + static_cast<uint32_t>(r * 512u);
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    es::slm_block_store<float, 32>(goff + static_cast<uint32_t>(c * 128u),
                                                                   vg.template select<32, 1>(c * 32));
                                }
                            }
                            es::barrier();
                        };
                        save_g(0, af0);
                        if (nr >= 2) save_g(1, af1);
                        if (nr >= 3) save_g(2, af2);
                        if (nr >= 4) save_g(3, af3);

                        const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + lay.svh[1]);
                        run_pass(reinterpret_cast<const uint32_t*>(blob + lay.trellis[1]),
                                 reinterpret_cast<const uint16_t*>(blob + lay.suh[1]), lay.k2[1], af0, af1, af2, af3);
                        auto finish_u = [&](int r, es::simd<float, 16> af) SYCL_ESIMD_FUNCTION {
                            es::simd<float, 128> vu;
                            reduce_row(af, svh_u, vu);
                            if (lid == 0) {
                                es::simd<float, 128> vg;
                                const uint32_t goff = kGateOutSlmOff + static_cast<uint32_t>(r * 512u);
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    vg.template select<32, 1>(c * 32) =
                                        es::slm_block_load<float, 32>(goff + static_cast<uint32_t>(c * 128u));
                                }
                                const int ent = grp_ent[p_base + r];
                                es::block_store<float, 128>(h_buf + static_cast<size_t>(ent) * n_ff + col0,
                                                            clamped_swiglu_vec(vg, vu, limit));
                            }
                            es::barrier();
                        };
                        finish_u(0, af0);
                        if (nr >= 2) finish_u(1, af1);
                        if (nr >= 3) finish_u(2, af2);
                        if (nr >= 4) finish_u(3, af3);
                    }
                });
        });

        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(groups), static_cast<size_t>(emb_bands) * kWgSize),
                                  sycl::range<2>(1, kWgSize)),
                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                    es::slm_init<kTotalSlmDN>();
                    const int g = static_cast<int>(it.get_group(0));
                    const int band = static_cast<int>(it.get_group(1));
                    const int lid = static_cast<int>(it.get_local_id(1));
                    if (g >= n_groups[0]) return;
                    const unsigned long long ptr = grp_ptr[g];
                    if (ptr == 0ull) return;
                    const int s0 = grp_start[g], s1 = grp_start[g + 1];
                    if (s1 <= s0) return;

                    const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                    const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                    const int ot = lid & 7;
                    const int sk = lid >> 3;
                    const int col0 = band * 128;
                    const int tc = (col0 >> 4) + ot;
                    const int ld = n_embd >> 4;
                    const int n_blk = n_ff >> 7;
                    const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + lay.trellis[2]);
                    const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + lay.suh[2]);
                    const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + lay.svh[2]);
                    const int k2 = lay.k2[2];
                    const int W = 4 * k2;

                    for (int p_base = s0; p_base < s1; p_base += 4) {
                        const int nr = (s1 - p_base) < 4 ? (s1 - p_base) : 4;
                        es::simd<float, 16> af0(0.0f), af1(0.0f), af2(0.0f), af3(0.0f);
                        for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                            const int blk = blk_base + sk;
                            if (blk < n_blk && ot < nr) {
                                const int ent = grp_ent[p_base + ot];
                                const float* hp = h_buf + static_cast<size_t>(ent) * n_ff;
                                es::simd<int32_t, 32> xp_q;
                                const float sx = load_rot_q8_128(hp, nullptr, suh, blk * 128, xp_q);
                                const uint32_t slot = static_cast<uint32_t>(ot * kSplitK + sk);
                                es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, xp_q);
                                es::slm_block_store<float, 4>(kSxSlmOff + slot * 16u, es::simd<float, 4>(sx));
                            }
                            es::barrier();
                            if (blk < n_blk) {
                                const float sx0 = es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((0 * kSplitK + sk) * 16u))[0];
                                const float sx1 = nr >= 2 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((1 * kSplitK + sk) * 16u))[0] : 0.0f;
                                const float sx2 = nr >= 3 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((2 * kSplitK + sk) * 16u))[0] : 0.0f;
                                const float sx3 = nr >= 4 ? es::slm_block_load<float, 4>(kSxSlmOff + static_cast<uint32_t>((3 * kSplitK + sk) * 16u))[0] : 0.0f;
                                es::simd<int32_t, 16> ai0(0), ai1(0), ai2(0), ai3(0);
                                for (int ks_loc = 0; ks_loc < 8; ++ks_loc) {
                                    const int ks = blk * 8 + ks_loc;
                                    es::simd<int32_t, 16> w_pack[4];
                                    decode_mul24_tile_pack4(tr + (static_cast<size_t>(ks) * ld + tc) * W, k2, w_pack);
                                    dp4a_rows_from_slm<4>(kXSlmOff, sk, ks_loc, w_pack, sx0, sx1, sx2, sx3, ai0, ai1, ai2, ai3);
                                }
                                if (sx0 != 0.0f) af0 += es::simd<float, 16>(ai0) * sx0;
                                if (sx1 != 0.0f) af1 += es::simd<float, 16>(ai1) * sx1;
                                if (sx2 != 0.0f) af2 += es::simd<float, 16>(ai2) * sx2;
                                if (sx3 != 0.0f) af3 += es::simd<float, 16>(ai3) * sx3;
                            }
                            es::barrier();
                        }
                        auto finish_d = [&](int r, es::simd<float, 16> af) SYCL_ESIMD_FUNCTION {
                            es::slm_block_store<float, 16>(kOutSlmOff + static_cast<uint32_t>((sk * 128 + ot * 16) * 4u), af);
                            es::barrier();
                            if (lid == 0) {
                                es::simd<float, 128> vd;
                                #pragma unroll
                                for (int c = 0; c < 4; ++c) {
                                    es::simd<float, 32> sv = es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(c * 128u));
                                    #pragma unroll
                                    for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                        sv += es::slm_block_load<float, 32>(kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                                    }
                                    vd.template select<32, 1>(c * 32) = sv;
                                }
                                vd *= kScale;
                                had128_vec(vd);
                                vd *= load_f16_as_f32_128(svh + col0);
                                const int ent = grp_ent[p_base + r];
                                es::block_store<float, 128>(part_buf + static_cast<size_t>(ent) * n_embd + col0, vd);
                            }
                            es::barrier();
                        };
                        finish_d(0, af0);
                        if (nr >= 2) finish_d(1, af1);
                        if (nr >= 3) finish_d(2, af2);
                        if (nr >= 4) finish_d(3, af3);
                    }
                });
        });
    }

    if (a.do_combine) {
        if (a.wait_ptr != nullptr) {
            unsigned* wp = const_cast<unsigned*>(a.wait_ptr);
            const unsigned wv = a.wait_val;
            q.submit([&](sycl::handler& h) {
                h.parallel_for(sycl::range<1>(1), [=](sycl::id<1>) SYCL_ESIMD_KERNEL {
                    while (es::atomic_update<es::atomic_op::load>(wp, es::simd<uint32_t, 1>(0u),
                                                                  es::simd_mask<1>(1))[0] != wv) {}
                });
            });
        }
        const int emb_bands = n_embd >> 7;
        const float* sh_out = a.sh_out;
        const unsigned long long* plan_ptr = a.plan_ptr;
        const float* plan_w = a.plan_w;
        const float* cpu_picks = a.cpu_picks;
        const int* cpu_pmask = a.cpu_pmask;
        const size_t cpu_pick_stride = a.cpu_pick_stride;
        const float* cpu_part = a.cpu_part;
        const int* cpu_flag = a.cpu_flag;
        float* out_buf = a.out;
        const int k_picks = a.k;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(sycl::range<2>(static_cast<size_t>(a.T), static_cast<size_t>(emb_bands)),
                           [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(id[0]);
                const int col0 = static_cast<int>(id[1]) * 128;
                es::simd<float, 128> total(0.0f);
                if (sh_out != nullptr) {
                    total = es::block_load<float, 128>(sh_out + static_cast<size_t>(t) * n_embd + col0);
                }
                for (int i = 0; i < k_picks; ++i) {
                    const int e = t * 8 + i;
                    if (plan_ptr[e] != 0ull) {
                        total += es::block_load<float, 128>(part_buf + static_cast<size_t>(e) * n_embd + col0) * plan_w[e];
                    } else if (cpu_picks != nullptr && cpu_pmask != nullptr && ((cpu_pmask[t] >> i) & 1) != 0) {
                        total += es::block_load<float, 128>(cpu_picks + static_cast<size_t>(e) * cpu_pick_stride + col0);
                    }
                }
                if (cpu_part != nullptr && (cpu_flag == nullptr || cpu_flag[t] != 0)) {
                    total += es::block_load<float, 128>(cpu_part + static_cast<size_t>(t) * cpu_stride + col0);
                }
                es::block_store<float, 128>(out_buf + static_cast<size_t>(t) * out_stride + col0, total);
            });
        });
    }
    return true;
}

template <int K2>
void launch_set_gate_up(sycl::queue& q, const SetArgs& sa, const MixedLayouts* d_mix, const float* x, int ldx,
                        const int* row_idx, uint16_t* h16, int ldh) {
    const int ff_bands = sa.n_ff >> 7;
    const int n_row_tiles = (sa.max_rows + 15) >> 4;
    const ExpertLayout base_lay = sa.lay;
    const int* bounds = sa.bounds;
    const int row0 = sa.row0, skip_ge = sa.skip_ge, n_embd = sa.n_embd, n_ff = sa.n_ff;
    const unsigned long long* eptr = sa.eptr;
    const uint8_t* wbase = sa.wbase;
    const size_t stride = sa.stride;
    const float limit = sa.limit;
    const bool pre_rot_down = sa.pre_rot_down;

    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;       // 32 threads per (expert, 16-row tile, band)
    constexpr uint32_t kXSlmOff = 0u;          // 16 rows * 4 sk * 128 B = 8192 B
    constexpr uint32_t kSxSlmOff = 8192u;      // 16 rows * 4 sk * 16 B  = 1024 B
    constexpr uint32_t kOutSlmOff = 0u;        // aliased during epilogue: 8 rows * 4 sk * 128 f = 16384 B
    constexpr uint32_t kGateOutSlmOff = 16384u;// 16 rows * 128 floats   = 8192 B
    constexpr uint32_t kTotalSlm = 24576u;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(sa.n_exp),
                                             static_cast<size_t>(n_row_tiles),
                                             static_cast<size_t>(ff_bands) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int e = static_cast<int>(it.get_group(0));
                const int rt = static_cast<int>(it.get_group(1));
                const int band = static_cast<int>(it.get_group(2));
                const int lid = static_cast<int>(it.get_local_id(2));
                const int b0 = bounds[e] - row0, b1 = bounds[e + 1] - row0;
                const int p_base = b0 + rt * 16;
                if (b1 <= b0 || p_base >= b1 || (skip_ge > 0 && (b1 - b0) >= skip_ge)) return;
                const unsigned long long ptr =
                    (eptr != nullptr) ? eptr[e]
                                      : (reinterpret_cast<unsigned long long>(wbase) +
                                         static_cast<unsigned long long>(e) * stride);
                if (ptr == 0ull) return;

                const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int ld = n_ff >> 4;
                const int n_blk = n_embd >> 7;
                const int nr = (b1 - p_base) < 16 ? (b1 - p_base) : 16;

                auto run_pass = [&](const uint32_t* tr, const uint16_t* suh, int k2_m,
                                    es::simd<float, 16> af[16]) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) af[r] = 0.0f;
                    for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                        const int blk = blk_base + sk;
                        if (blk < n_blk) {
                            #pragma unroll
                            for (int rh = 0; rh < 2; ++rh) {
                                const int r = rh * 8 + ot;
                                if (r < nr) {
                                    const float* xp = x + static_cast<size_t>(row_idx[p_base + r]) * ldx;
                                    es::simd<int32_t, 32> xp_q;
                                    const float sx = load_rot_q8_128(xp, nullptr, suh, blk * 128, xp_q);
                                    const uint32_t slot = static_cast<uint32_t>(r * kSplitK + sk);
                                    es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, xp_q);
                                    es::slm_block_store<float, 4>(kSxSlmOff + slot * 16u, es::simd<float, 4>(sx));
                                }
                            }
                        }
                        es::barrier();
                        if (blk < n_blk) {
                            es::simd<int32_t, 128> acc_i0, acc_i1;
                            xmx_dpas_blk128_m16<K2>(tr, ld, tc, blk, k2_m, kXSlmOff, sk, kSplitK, nr, acc_i0, acc_i1);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                if (r < nr) {
                                    const float sr = es::slm_block_load<float, 4>(
                                        kSxSlmOff + static_cast<uint32_t>((r * kSplitK + sk) * 16u))[0];
                                    if (sr != 0.0f) af[r] += es::simd<float, 16>(acc_i0.template select<16, 1>(r * 16)) * sr;
                                }
                            }
                            if (nr > 8) {
                                #pragma unroll
                                for (int r = 0; r < 8; ++r) {
                                    if (8 + r < nr) {
                                        const float sr = es::slm_block_load<float, 4>(
                                            kSxSlmOff + static_cast<uint32_t>(((8 + r) * kSplitK + sk) * 16u))[0];
                                        if (sr != 0.0f) af[8 + r] += es::simd<float, 16>(acc_i1.template select<16, 1>(r * 16)) * sr;
                                    }
                                }
                            }
                        }
                        es::barrier();
                    }
                };

                es::simd<float, 16> af[16];
                // Pass 1: gate -> batched 8-row parallel reduce -> store rotated gate output to SLM
                const uint32_t* tr_g = reinterpret_cast<const uint32_t*>(blob + lay.trellis[0]);
                const uint16_t* suh_g = reinterpret_cast<const uint16_t*>(blob + lay.suh[0]);
                const uint16_t* svh_g = reinterpret_cast<const uint16_t*>(blob + lay.svh[0]);
                run_pass(tr_g, suh_g, lay.k2[0], af);
                for (int rb = 0; rb < nr; rb += 8) {
                    const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                    for (int r = 0; r < bn; ++r) {
                        const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                        es::slm_block_store<float, 16>(kOutSlmOff + off, af[rb + r]);
                    }
                    es::barrier();
                    if (lid < bn) {
                        es::simd<float, 128> vg;
                        const uint32_t rbase = kOutSlmOff + static_cast<uint32_t>(lid * kSplitK * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> s_v = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                s_v += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            vg.template select<32, 1>(c * 32) = s_v;
                        }
                        vg *= kScale;
                        had128_vec(vg);
                        vg *= load_f16_as_f32_128(svh_g + col0);
                        const uint32_t goff = kGateOutSlmOff + static_cast<uint32_t>((rb + lid) * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::slm_block_store<float, 32>(goff + static_cast<uint32_t>(c * 128u),
                                                           vg.template select<32, 1>(c * 32));
                        }
                    }
                    es::barrier();
                }

                // Pass 2: up -> batched 8-row parallel reduce -> SwiGLU -> store h16
                const uint32_t* tr_u = reinterpret_cast<const uint32_t*>(blob + lay.trellis[1]);
                const uint16_t* suh_u = reinterpret_cast<const uint16_t*>(blob + lay.suh[1]);
                const uint16_t* svh_u = reinterpret_cast<const uint16_t*>(blob + lay.svh[1]);
                run_pass(tr_u, suh_u, lay.k2[1], af);
                for (int rb = 0; rb < nr; rb += 8) {
                    const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                    for (int r = 0; r < bn; ++r) {
                        const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                        es::slm_block_store<float, 16>(kOutSlmOff + off, af[rb + r]);
                    }
                    es::barrier();
                    if (lid < bn) {
                        es::simd<float, 128> vu;
                        const uint32_t rbase = kOutSlmOff + static_cast<uint32_t>(lid * kSplitK * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> s_v = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                s_v += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            vu.template select<32, 1>(c * 32) = s_v;
                        }
                        vu *= kScale;
                        had128_vec(vu);
                        vu *= load_f16_as_f32_128(svh_u + col0);

                        es::simd<float, 128> vg;
                        const uint32_t goff = kGateOutSlmOff + static_cast<uint32_t>((rb + lid) * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            vg.template select<32, 1>(c * 32) =
                                es::slm_block_load<float, 32>(goff + static_cast<uint32_t>(c * 128u));
                        }
                        es::simd<float, 128> res = clamped_swiglu_vec(vg, vu, limit);
                        if (pre_rot_down) {
                            res *= load_f16_as_f32_128(reinterpret_cast<const uint16_t*>(blob + lay.suh[2]) + col0);
                            had128_vec(res);
                        }
                        es::simd<sycl::half, 128> rh(res);
                        es::block_store<uint16_t, 128>(h16 + static_cast<size_t>(p_base + rb + lid) * ldh + col0,
                                                       rh.template bit_cast_view<uint16_t>());
                    }
                    es::barrier();
                }
            });
    });
}

void set_gate_up(const SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int ff_bands = sa.n_ff >> 7;
    if (sa.n_exp <= 0 || ff_bands <= 0 || sa.max_rows <= 0) return;
    const MixedLayouts* d_mix = stage_mix(q, sa.mix);
    if (d_mix == nullptr && sa.lay.k2[0] == 2 && sa.lay.k2[1] == 2) {
        launch_set_gate_up<2>(q, sa, nullptr, x, ldx, row_idx, h16, ldh);
    } else if (d_mix == nullptr && sa.lay.k2[0] == 3 && sa.lay.k2[1] == 3) {
        launch_set_gate_up<3>(q, sa, nullptr, x, ldx, row_idx, h16, ldh);
    } else if (d_mix == nullptr && sa.lay.k2[0] == 4 && sa.lay.k2[1] == 4) {
        launch_set_gate_up<4>(q, sa, nullptr, x, ldx, row_idx, h16, ldh);
    } else {
        launch_set_gate_up<0>(q, sa, d_mix, x, ldx, row_idx, h16, ldh);
    }
}

template <int K2>
void launch_set_down(sycl::queue& q, const SetArgs& sa, const MixedLayouts* d_mix, const uint16_t* h16, int ldh,
                     float* y, int ldy) {
    const int emb_bands = sa.n_embd >> 7;
    const int n_row_tiles = (sa.max_rows + 15) >> 4;
    const ExpertLayout base_lay = sa.lay;
    const int* bounds = sa.bounds;
    const int row0 = sa.row0, skip_ge = sa.skip_ge, n_embd = sa.n_embd, n_ff = sa.n_ff;
    const unsigned long long* eptr = sa.eptr;
    const uint8_t* wbase = sa.wbase;
    const size_t stride = sa.stride;
    const bool pre_rot_down = sa.pre_rot_down;
    const int* acc_tok = sa.acc_tok;
    const float* acc_w = sa.acc_w;

    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kXSlmOff = 0u;       // 16 rows * 4 sk * 128 B = 8192 B
    constexpr uint32_t kSxSlmOff = 8192u;   // 16 rows * 4 sk * 16 B  = 1024 B
    constexpr uint32_t kOutSlmOff = 0u;     // aliased during epilogue: 8 rows * 4 sk * 128 f = 16384 B
    constexpr uint32_t kTotalSlm = 16384u;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(sa.n_exp),
                                             static_cast<size_t>(n_row_tiles),
                                             static_cast<size_t>(emb_bands) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int e = static_cast<int>(it.get_group(0));
                const int rt = static_cast<int>(it.get_group(1));
                const int band = static_cast<int>(it.get_group(2));
                const int lid = static_cast<int>(it.get_local_id(2));
                const int b0 = bounds[e] - row0, b1 = bounds[e + 1] - row0;
                const int p_base = b0 + rt * 16;
                if (b1 <= b0 || p_base >= b1 || (skip_ge > 0 && (b1 - b0) >= skip_ge)) return;
                const unsigned long long ptr =
                    (eptr != nullptr) ? eptr[e]
                                      : (reinterpret_cast<unsigned long long>(wbase) +
                                         static_cast<unsigned long long>(e) * stride);
                if (ptr == 0ull) return;

                const uint8_t* blob = reinterpret_cast<const uint8_t*>(static_cast<uintptr_t>(ptr));
                const ExpertLayout lay = (d_mix != nullptr) ? d_mix->lay[find_mix_class(d_mix, ptr)] : base_lay;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int ld = n_embd >> 4;
                const int n_blk = n_ff >> 7;
                const uint32_t* tr = reinterpret_cast<const uint32_t*>(blob + lay.trellis[2]);
                const uint16_t* suh = reinterpret_cast<const uint16_t*>(blob + lay.suh[2]);
                const uint16_t* svh = reinterpret_cast<const uint16_t*>(blob + lay.svh[2]);
                const int k2 = lay.k2[2];
                const int nr = (b1 - p_base) < 16 ? (b1 - p_base) : 16;

                es::simd<float, 16> af[16];
                #pragma unroll
                for (int r = 0; r < 16; ++r) af[r] = 0.0f;
                for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                    const int blk = blk_base + sk;
                    if (blk < n_blk) {
                        #pragma unroll
                        for (int rh = 0; rh < 2; ++rh) {
                            const int r = rh * 8 + ot;
                            if (r < nr) {
                                const uint16_t* hp = h16 + static_cast<size_t>(p_base + r) * ldh;
                                es::simd<int32_t, 32> xp;
                                float sx;
                                if (pre_rot_down) {
                                    sx = load_f16_q8_128(hp, blk * 128, xp);
                                } else {
                                    const int off = blk * 128;
                                    es::simd<float, 128> xh = load_f16_as_f32_128(hp + off) * load_f16_as_f32_128(suh + off);
                                    had128_vec(xh);
                                    sx = quantize_128_s8(xh, xp);
                                }
                                const uint32_t slot = static_cast<uint32_t>(r * kSplitK + sk);
                                es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, xp);
                                es::slm_block_store<float, 4>(kSxSlmOff + slot * 16u, es::simd<float, 4>(sx));
                            }
                        }
                    }
                    es::barrier();
                    if (blk < n_blk) {
                        es::simd<int32_t, 128> acc_i0, acc_i1;
                        xmx_dpas_blk128_m16<K2>(tr, ld, tc, blk, k2, kXSlmOff, sk, kSplitK, nr, acc_i0, acc_i1);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < nr) {
                                const float sr = es::slm_block_load<float, 4>(
                                    kSxSlmOff + static_cast<uint32_t>((r * kSplitK + sk) * 16u))[0];
                                if (sr != 0.0f) af[r] += es::simd<float, 16>(acc_i0.template select<16, 1>(r * 16)) * sr;
                            }
                        }
                        if (nr > 8) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                if (8 + r < nr) {
                                    const float sr = es::slm_block_load<float, 4>(
                                        kSxSlmOff + static_cast<uint32_t>(((8 + r) * kSplitK + sk) * 16u))[0];
                                    if (sr != 0.0f) af[8 + r] += es::simd<float, 16>(acc_i1.template select<16, 1>(r * 16)) * sr;
                                }
                            }
                        }
                    }
                    es::barrier();
                }

                for (int rb = 0; rb < nr; rb += 8) {
                    const int bn = (nr - rb) < 8 ? (nr - rb) : 8;
                    for (int r = 0; r < bn; ++r) {
                        const uint32_t off = static_cast<uint32_t>(((r * kSplitK + sk) * 128 + ot * 16) * 4u);
                        es::slm_block_store<float, 16>(kOutSlmOff + off, af[rb + r]);
                    }
                    es::barrier();
                    if (lid < bn) {
                        const int p = p_base + rb + lid;
                        es::simd<float, 128> vd;
                        const uint32_t rbase = kOutSlmOff + static_cast<uint32_t>(lid * kSplitK * 512u);
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(rbase + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            vd.template select<32, 1>(c * 32) = sum;
                        }
                        vd *= kScale;
                        had128_vec(vd);
                        vd *= load_f16_as_f32_128(svh + col0);

                        if (acc_tok != nullptr && acc_w != nullptr) {
                            const int tok = acc_tok[p];
                            const float wt = acc_w[p];
                            vd *= wt;
                            float* yp = y + static_cast<size_t>(tok) * ldy + col0;
                            es::simd<uint32_t, 16> offs(0u, 4u);
                            for (int o = 0; o < 8; ++o) {
                                es::simd<float, 16> seg = vd.template select<16, 1>(o * 16);
                                es::atomic_update<es::atomic_op::fadd>(yp + o * 16, offs, seg, es::simd_mask<16>(1));
                            }
                        } else {
                            es::block_store<float, 128>(y + static_cast<size_t>(p) * ldy + col0, vd);
                        }
                    }
                    es::barrier();
                }
            });
    });
}

void set_down(const SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int emb_bands = sa.n_embd >> 7;
    if (sa.n_exp <= 0 || emb_bands <= 0 || sa.max_rows <= 0) return;
    const MixedLayouts* d_mix = stage_mix(q, sa.mix);
    if (d_mix == nullptr && sa.lay.k2[2] == 2) {
        launch_set_down<2>(q, sa, nullptr, h16, ldh, y, ldy);
    } else if (d_mix == nullptr && sa.lay.k2[2] == 3) {
        launch_set_down<3>(q, sa, nullptr, h16, ldh, y, ldy);
    } else if (d_mix == nullptr && sa.lay.k2[2] == 4) {
        launch_set_down<4>(q, sa, nullptr, h16, ldh, y, ldy);
    } else {
        launch_set_down<0>(q, sa, d_mix, h16, ldh, y, ldy);
    }
}

void gemm_rows(const Mat& m, const uint16_t* x, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int ld = m.ld > 0 ? m.ld : (m.n >> 4);
    const int n_bands = m.n >> 7;
    if (rows <= 0 || n_bands <= 0) return;

    constexpr int kSplitK = 4;
    constexpr int kWgSize = 8 * kSplitK;
    constexpr uint32_t kXSlmOff = 0u;
    constexpr uint32_t kSxSlmOff = 4096u;
    constexpr uint32_t kOutSlmOff = 4608u;
    constexpr uint32_t kTotalSlm = 6656u;
    const int n_rb = (rows + 7) >> 3;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_rb),
                                             static_cast<size_t>(n_bands) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int r_base = static_cast<int>(it.get_group(0)) * 8;
                const int band = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const int nr = (rows - r_base) < 8 ? (rows - r_base) : 8;
                const int ot = lid & 7;
                const int sk = lid >> 3;
                const int col0 = band * 128;
                const int tc = (col0 >> 4) + ot;
                const int n_blk = m.k >> 7;

                es::simd<float, 16> af[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) af[r] = 0.0f;

                for (int blk_base = 0; blk_base < n_blk; blk_base += kSplitK) {
                    const int blk = blk_base + sk;
                    if (blk < n_blk && ot < nr) {
                        const uint16_t* xp = x + static_cast<size_t>(r_base + ot) * ldx;
                        const int off = blk * 128;
                        es::simd<float, 128> xh = load_f16_as_f32_128(xp + off) * load_f16_as_f32_128(m.suh + off);
                        had128_vec(xh);
                        es::simd<int32_t, 32> x_pack;
                        const float sx = quantize_128_s8(xh, x_pack);
                        const uint32_t slot = static_cast<uint32_t>(ot * kSplitK + sk);
                        es::slm_block_store<int32_t, 32>(kXSlmOff + slot * 128u, x_pack);
                        es::slm_block_store<float, 4>(kSxSlmOff + slot * 16u, es::simd<float, 4>(sx));
                    }
                    es::barrier();
                    if (blk < n_blk) {
                        es::simd<int32_t, 128> acc_i;
                        xmx_dpas_blk128<8, 0>(m.trellis, ld, tc, blk, m.k2, kXSlmOff, sk, kSplitK, true, acc_i);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            if (r < nr) {
                                const float sr = es::slm_block_load<float, 4>(
                                    kSxSlmOff + static_cast<uint32_t>((r * kSplitK + sk) * 16u))[0];
                                if (sr != 0.0f) af[r] += es::simd<float, 16>(acc_i.template select<16, 1>(r * 16)) * sr;
                            }
                        }
                    }
                    es::barrier();
                }

                for (int r = 0; r < nr; ++r) {
                    const int r_idx = r_base + r;
                    const uint32_t off = static_cast<uint32_t>((sk * 128 + ot * 16) * 4u);
                    es::slm_block_store<float, 16>(kOutSlmOff + off, af[r]);
                    es::barrier();
                    if (lid == 0) {
                        es::simd<float, 128> res;
                        #pragma unroll
                        for (int c = 0; c < 4; ++c) {
                            es::simd<float, 32> sum = es::slm_block_load<float, 32>(
                                kOutSlmOff + static_cast<uint32_t>(c * 128u));
                            #pragma unroll
                            for (int s_i = 1; s_i < kSplitK; ++s_i) {
                                sum += es::slm_block_load<float, 32>(
                                    kOutSlmOff + static_cast<uint32_t>(s_i * 512u + c * 128u));
                            }
                            res.template select<32, 1>(c * 32) = sum;
                        }
                        res *= kScale;
                        had128_vec(res);
                        res *= load_f16_as_f32_128(m.svh + col0);
                        float* yp = y + static_cast<size_t>(r_idx) * ldy + col0;
                        if (beta != 0.0f) res += es::block_load<float, 128>(yp) * beta;
                        es::block_store<float, 128>(yp, res);
                    }
                    es::barrier();
                }
            });
    });
}

void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int ld = m.ld > 0 ? m.ld : (m.n >> 4);
    const int kt = m.k >> 4, nt = m.n >> 4;
    const int W = 4 * m.k2;
    const int ring = 128 * m.k2;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>(static_cast<size_t>(kt), static_cast<size_t>(nt)),
                       [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int ks = static_cast<int>(id[0]);
            const int tc = static_cast<int>(id[1]);
            const uint32_t* tile = m.trellis + (static_cast<size_t>(ks) * ld + tc) * W;
            for (int h_half = 0; h_half < 2; ++h_half) {
                for (int j = 0; j < 8; ++j) {
                    const int r = ks * 16 + h_half * 8 + j;
                    es::simd<uint16_t, 16> row_out;
                    for (int c = 0; c < 16; ++c) {
                        const int p = h_half * 128 + c * 8 + j;
                        const int b1 = ((p + 1) * m.k2) / 2 + ring;
                        const int i1 = (b1 - 1) >> 5, i0 = (b1 - 16) >> 5;
                        const int sh = ((i1 + 1) << 5) - b1;
                        const uint64_t mv = (static_cast<uint64_t>(tile[i0 % W]) << 32) | static_cast<uint64_t>(tile[i1 % W]);
                        const uint32_t st = static_cast<uint32_t>((mv >> sh) & 0xFFFFu);
                        const uint32_t x = st * kMul24;
                        const int32_t b = static_cast<int32_t>((x & 0xFFu) + ((x >> 8) & 0xFFu) + ((x >> 16) & 0xFFu) + (x >> 24));
                        row_out[c] = f32_to_f16_bits(static_cast<float>((b - 509) >> 2) * kScale);
                    }
                    es::block_store<uint16_t, 16>(dst + static_cast<size_t>(r) * m.n + tc * 16, row_out);
                }
            }
        });
    });
}

void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int ld = m.ld > 0 ? m.ld : (m.n >> 4);
    const int kt = m.k >> 4, nt = m.n >> 4;
    const int W = 4 * m.k2;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::range<2>(static_cast<size_t>(nt), static_cast<size_t>(kt)),
                       [=](sycl::id<2> id) SYCL_ESIMD_KERNEL {
            const int tc = static_cast<int>(id[0]);
            const int ks = static_cast<int>(id[1]);
            const uint32_t* tile = m.trellis + (static_cast<size_t>(ks) * ld + tc) * W;
            es::simd<int32_t, 16> w_pack[4];
            decode_mul24_tile_pack4(tile, m.k2, w_pack);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                es::simd<int32_t, 4> cw;
                cw[0] = w_pack[0][c];
                cw[1] = w_pack[1][c];
                cw[2] = w_pack[2][c];
                cw[3] = w_pack[3][c];
                es::simd<int8_t, 16> qb = cw.template bit_cast_view<int8_t>();
                es::simd<sycl::half, 16> ch(es::simd<float, 16>(qb) * kScale);
                es::block_store<uint16_t, 16>(dst + static_cast<size_t>(tc * 16 + c) * m.k + ks * 16,
                                              ch.template bit_cast_view<uint16_t>());
            }
        });
    });
}

template <int K2>
static void reconstruct_rows_fused_t(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int ld = m.ld > 0 ? m.ld : (m.n >> 4);
    const int n_blks = m.n >> 7;
    const int k_blks = m.k >> 7;
    const int W = (K2 > 0) ? (4 * K2) : (4 * m.k2);
    const int k2_rt = m.k2;
    constexpr int kWgSize = 32;
    constexpr uint32_t kRowStrideB = 272u; // 128*2 + 16 B pad (16B-aligned, reduces Pass 3 SLM bank conflicts)
    constexpr uint32_t kSlmBytes = 128u * kRowStrideB; // 34,816 B

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_blks), static_cast<size_t>(k_blks) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int nb = static_cast<int>(it.get_group(0));
                const int kb = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const int r0 = nb * 128;
                const int c0 = kb * 128;

                // Pass 1: Decode 64 (8x8) trellis tiles directly into SLM (2 tiles per thread)
                #pragma unroll
                for (int t = lid; t < 64; t += kWgSize) {
                    const int tc_rel = t >> 3;
                    const int ks_rel = t & 7;
                    const int tc = nb * 8 + tc_rel;
                    const int ks = kb * 8 + ks_rel;
                    const uint32_t* tile = m.trellis + (static_cast<size_t>(ks) * ld + tc) * W;
                    es::simd<int32_t, 16> w_pack[4];
                    if constexpr (K2 > 0) decode_mul24_tile_pack4_t<K2>(tile, w_pack);
                    else decode_mul24_tile_pack4(tile, k2_rt, w_pack);
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        es::simd<int32_t, 4> cw;
                        cw[0] = w_pack[0][c];
                        cw[1] = w_pack[1][c];
                        cw[2] = w_pack[2][c];
                        cw[3] = w_pack[3][c];
                        es::simd<int8_t, 16> qb = cw.template bit_cast_view<int8_t>();
                        es::simd<sycl::half, 16> ch(es::simd<float, 16>(qb) * kScale);
                        es::slm_block_store<uint16_t, 16>(
                            static_cast<uint32_t>((tc_rel * 16 + c) * kRowStrideB + ks_rel * 32u),
                            ch.template bit_cast_view<uint16_t>());
                    }
                }
                es::barrier();

                // Pass 2: Row-wise 128-point Hadamard + suh along K, in-place in SLM (4 rows per thread)
                es::simd<float, 128> suh = load_f16_as_f32_128(m.suh + c0);
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = i * kWgSize + lid;
                    es::simd<uint16_t, 128> raw = es::slm_block_load<uint16_t, 128>(
                        static_cast<uint32_t>(row * kRowStrideB));
                    es::simd<float, 128> v(raw.template bit_cast_view<sycl::half>());
                    had128_vec(v);
                    v *= suh;
                    es::simd<sycl::half, 128> vh(v);
                    es::slm_block_store<uint16_t, 128>(static_cast<uint32_t>(row * kRowStrideB),
                                                       vh.template bit_cast_view<uint16_t>());
                }
                es::barrier();

                // Pass 3: Col-wise 128-point Hadamard + svh along N, 2 cols packed per uint32_t (2 pairs per thread)
                es::simd<float, 128> svh = load_f16_as_f32_128(m.svh + r0);
                #pragma unroll
                for (int p = 0; p < 2; ++p) {
                    const int pair = p * kWgSize + lid;
                    es::simd<uint32_t, 16> base_offs(static_cast<uint32_t>(pair * 4u), kRowStrideB);
                    es::simd<float, 128> v0, v1;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        es::simd<uint32_t, 16> pk =
                            es::slm_gather<uint32_t, 16>(base_offs + static_cast<uint32_t>(i * 16u * kRowStrideB));
                        auto h16 = pk.template bit_cast_view<uint16_t>();
                        es::simd<uint16_t, 16> lo = h16.template select<16, 2>(0);
                        es::simd<uint16_t, 16> hi = h16.template select<16, 2>(1);
                        v0.template select<16, 1>(i * 16) = es::simd<float, 16>(lo.template bit_cast_view<sycl::half>());
                        v1.template select<16, 1>(i * 16) = es::simd<float, 16>(hi.template bit_cast_view<sycl::half>());
                    }
                    had128_vec(v0);
                    v0 *= svh;
                    had128_vec(v1);
                    v1 *= svh;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        es::simd<float, 16> f0 = v0.template select<16, 1>(i * 16);
                        es::simd<float, 16> f1 = v1.template select<16, 1>(i * 16);
                        es::simd<uint16_t, 16> o0, o1;
                        if (bf16) {
                            es::simd<uint32_t, 16> u0 = f0.template bit_cast_view<uint32_t>();
                            u0 += 0x7FFFu + ((u0 >> 16) & 1u);
                            o0 = es::simd<uint16_t, 16>(u0 >> 16);
                            es::simd<uint32_t, 16> u1 = f1.template bit_cast_view<uint32_t>();
                            u1 += 0x7FFFu + ((u1 >> 16) & 1u);
                            o1 = es::simd<uint16_t, 16>(u1 >> 16);
                        } else {
                            es::simd<sycl::half, 16> h0(f0);
                            es::simd<sycl::half, 16> h1(f1);
                            o0 = h0.template bit_cast_view<uint16_t>();
                            o1 = h1.template bit_cast_view<uint16_t>();
                        }
                        es::simd<uint16_t, 32> interleaved;
                        interleaved.template select<16, 2>(0) = o0;
                        interleaved.template select<16, 2>(1) = o1;
                        es::slm_scatter<uint32_t, 16>(
                            base_offs + static_cast<uint32_t>(i * 16u * kRowStrideB),
                            interleaved.template bit_cast_view<uint32_t>());
                    }
                }
                es::barrier();

                // Pass 4: Coalesced 256-byte burst store from SLM to global VRAM (4 rows per thread)
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    const int row = i * kWgSize + lid;
                    es::simd<uint16_t, 128> out16 = es::slm_block_load<uint16_t, 128>(
                        static_cast<uint32_t>(row * kRowStrideB));
                    es::block_store<uint16_t, 128>(
                        dst + static_cast<size_t>(r0 + row) * m.k + c0, out16);
                }
            });
    });
}

void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s) {
    switch (m.k2) {
        case 2: reconstruct_rows_fused_t<2>(m, dst, bf16, s); return;
        case 3: reconstruct_rows_fused_t<3>(m, dst, bf16, s); return;
        case 4: reconstruct_rows_fused_t<4>(m, dst, bf16, s); return;
        case 8: reconstruct_rows_fused_t<8>(m, dst, bf16, s); return;
        default: reconstruct_rows_fused_t<0>(m, dst, bf16, s); return;
    }
}

}  // namespace maya::kernels::exl3::xe2
