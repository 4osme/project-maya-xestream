#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>

#include "maya/sycl_compat/cuda_runtime.h"

#include <cmath>
#include <cstdint>
#include <cstdlib>

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

namespace maya::ds4::xe2 {
namespace {

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<uint16_t, N> f32_to_bf16_vec(es::simd<float, N> v) {
    es::simd<uint32_t, N> u = v.template bit_cast_view<uint32_t>();
    u += 0x7fffu + ((u >> 16) & 1u);
    return es::simd<uint16_t, N>(u >> 16);
}

// Unpack half of one FP4 compressed KV row (128 bytes nibbles + 16 bytes E4M3 scales)
// into 256 BF16 values stored at SLM offset dst_slm_off using SIMD loads & branchless bit math.
SYCL_ESIMD_FUNCTION inline void unpack_fp4_half_to_slm(const uint8_t* row, uint32_t dst_slm_off, int half) {
    es::simd<uint8_t, 16> sc_b = es::block_load<uint8_t, 16>(row + 256 + half * 16);
    es::simd<uint32_t, 16> q(sc_b);
    es::simd<uint32_t, 16> e = (q >> 3) & 15u;
    es::simd<uint32_t, 16> m = q & 7u;
    es::simd<float, 16> sub = es::simd<float, 16>(m) * 0.001953125f;
    es::simd<uint32_t, 16> norm_u = ((e + 120u) << 23) | (m << 20);
    es::simd<float, 16> scales = norm_u.template bit_cast_view<float>();
    scales.merge(sub, e == 0u);
    scales.merge(-scales, (q & 0x80u) != 0u);
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        es::simd<uint8_t, 64> raw = es::block_load<uint8_t, 64>(row + half * 128 + ch * 64);
        #pragma unroll
        for (int g = 0; g < 8; ++g) {
            const float ks = scales[ch * 8 + g];
            es::simd<uint8_t, 8> b8 = raw.template select<8, 1>(g * 8);
            es::simd<uint32_t, 16> nib;
            nib.template select<8, 2>(0) = es::simd<uint32_t, 8>(b8 & static_cast<uint8_t>(0x0fu));
            nib.template select<8, 2>(1) = es::simd<uint32_t, 8>(b8 >> 4);
            es::simd<uint32_t, 16> e2 = (nib >> 1) & 3u;
            es::simd<uint32_t, 16> m1 = nib & 1u;
            es::simd<uint32_t, 16> u = ((e2 + 126u) << 23) | (m1 << 22);
            es::simd<uint32_t, 16> sub_u = m1 * 0x3f000000u;
            u.merge(sub_u, e2 == 0u);
            u |= (nib & 8u) << 28;
            es::simd<float, 16> vf = u.template bit_cast_view<float>() * ks;
            es::simd<uint16_t, 16> out16 = f32_to_bf16_vec<16>(vf);
            es::slm_block_store<uint16_t, 16>(dst_slm_off + static_cast<uint32_t>((ch * 8 + g) * 32u), out16);
        }
    }
}

}  // namespace

// Xe2 XMX BF16 sparse attention for d == 512, heads % 32 == 0, gen == 1, tree == 0.
// Each workgroup processes 32 heads for 1 query token t using 32 threads:
//   - Q (32 x 512 BF16) cached in SLM (32 KB), 1 head per thread
//   - KV tile (16 x 512 BF16) loaded/unpacked into SLM (16 KB), 2 threads per row
//   - Q * K^T (32 x 512 x 16) via xmx::dpas<8, 8, bf16, bf16> (4 hh x 8 sk, 64 cols/thread)
//   - Two-phase SLM reduction keeping kRedSlm = 8 KB (total SLM = 58.6 KB < 64 KB)
//   - Online softmax across 32 heads in parallel (1 head per thread)
//   - P * V (32 x 16 x 512) via xmx::dpas<8, 8, bf16, bf16> (o_acc[4] = 512 floats/thread)
bool sparse_attn_xmx_bf16(const float* q, const uint16_t* win, const uint8_t* ckv, int ckv_is_fp4,
                          const int* sel, int sel_stride,
                          int t0_base, int win_len, int R, int kcap, long long p0, long long lo,
                          const float* sink, int heads, int T, float scale, float* out, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_XMX_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || heads <= 0 || (heads & 31) != 0 || T <= 0) return false;

    sycl::queue& q_sycl = ::maya::sycl_compat::queue_of(s);
    const int n_hgrp = heads >> 5;
    constexpr int kWgSize = 32;
    // SLM layout (58,624 bytes <= 64 KB):
    //   kQSlm   : 32 * 512 * 2 B = 32768 B  (Q[32, 512] BF16)
    //   kKSlm   : 16 * 512 * 2 B = 16384 B  (K/V[16, 512] BF16)
    //   kRedSlm : 4 * 4 * 128 * 4 B = 8192 B (partial QK^T sums for 4 head-blocks x 4 sk)
    //   kPSlm   : 32 * 16 * 2 B = 1024 B    (softmax probs P[32, 16] BF16)
    //   kTsSlm  : 32 * 4 B = 128 B          (tile_scale[32] float)
    //   kDenSlm : 32 * 4 B = 128 B          (final inv_den[32] float)
    constexpr uint32_t kQSlm = 0u;
    constexpr uint32_t kKSlm = 32768u;
    constexpr uint32_t kRedSlm = 49152u;
    constexpr uint32_t kPSlm = 57344u;
    constexpr uint32_t kTsSlm = 58368u;
    constexpr uint32_t kDenSlm = 58496u;
    constexpr uint32_t kTotalSlm = 58624u;
    constexpr size_t kFp4RowBytes = 288u;

    q_sycl.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T),
                                             static_cast<size_t>(n_hgrp) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int t = static_cast<int>(it.get_group(0));
                const int h0 = static_cast<int>(it.get_group(1)) * 32;
                const int lid = static_cast<int>(it.get_local_id(1));

                const long long ta = static_cast<long long>(t0_base) + t;
                const long long pa = p0 + ta;
                long long first = static_cast<long long>(win_len) - p0;
                if (ta + 1 > first) first = ta + 1;
                if (lo > 0) {
                    const long long flo = static_cast<long long>(win_len) + (lo - p0);
                    if (flo > first) first = flo;
                }
                const int w0 = static_cast<int>(first);
                const int n_win = static_cast<int>(static_cast<long long>(win_len) + ta - first + 1);
                const int n_sel = (R > 0) ? static_cast<int>((pa + 1) / R < kcap ? (pa + 1) / R : kcap) : 0;
                const int total = n_win + n_sel;
                const int* sl = sel ? (sel + static_cast<size_t>(t) * sel_stride) : nullptr;

                // 1. Load Q[h0..h0+31, 0..511] as BF16 into SLM (1 head per thread)
                {
                    const int h_loc = lid;
                    const float* qp = q + (static_cast<size_t>(t) * heads + h0 + h_loc) * 512u;
                    const uint32_t q_off = kQSlm + static_cast<uint32_t>(h_loc * 1024u);
                    #pragma unroll
                    for (int c = 0; c < 512; c += 32) {
                        es::simd<float, 32> qf = es::block_load<float, 32>(qp + c);
                        es::simd<uint16_t, 32> qb = f32_to_bf16_vec<32>(qf);
                        es::slm_block_store<uint16_t, 32>(q_off + static_cast<uint32_t>(c * 2u), qb);
                    }
                }

                // Thread decomposition for XMX DPAS (32 threads/WG):
                //   hh = lid & 3 (0..3: owns 8 heads)
                //   sk = lid >> 2 (0..7: owns 64 cols = 4 tiles of 16)
                const int hh = lid & 3;
                const int sk = lid >> 2;
                const int kv_row = lid >> 1;
                const int kv_half = lid & 1;

                // Output accumulator: 4 tiles of 8x16 floats = 8 heads x 64 cols per thread (half GRFs)
                es::simd<float, 128> o_acc[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) o_acc[c] = 0.0f;

                // Online softmax state (thread lid owns head h0+lid)
                float m_run = -1e30f;
                float den_run = 0.0f;

                es::barrier();

                for (int j0 = 0; j0 < total; j0 += 16) {
                    const int nt = (total - j0) < 16 ? (total - j0) : 16;

                    // 2. Load/unpack KV tile (16 rows x 512 BF16) into kKSlm (2 threads per row)
                    const uint32_t k_off = kKSlm + static_cast<uint32_t>(kv_row * 1024u + kv_half * 512u);
                    if (kv_row < nt) {
                        const int j = j0 + kv_row;
                        if (j < n_win) {
                            const uint16_t* src = win + static_cast<size_t>(w0 + j) * 512u + kv_half * 256;
                            #pragma unroll
                            for (int c = 0; c < 256; c += 64) {
                                es::simd<uint16_t, 64> kv = es::block_load<uint16_t, 64>(src + c);
                                es::slm_block_store<uint16_t, 64>(k_off + static_cast<uint32_t>(c * 2u), kv);
                            }
                        } else if (ckv_is_fp4) {
                            const uint8_t* src = ckv + static_cast<size_t>(sl[j - n_win]) * kFp4RowBytes;
                            unpack_fp4_half_to_slm(src, k_off, kv_half);
                        } else {
                            const uint16_t* src = reinterpret_cast<const uint16_t*>(ckv) +
                                                  static_cast<size_t>(sl[j - n_win]) * 512u + kv_half * 256;
                            #pragma unroll
                            for (int c = 0; c < 256; c += 64) {
                                es::simd<uint16_t, 64> kv = es::block_load<uint16_t, 64>(src + c);
                                es::slm_block_store<uint16_t, 64>(k_off + static_cast<uint32_t>(c * 2u), kv);
                            }
                        }
                    } else {
                        es::simd<uint16_t, 64> z(0u);
                        #pragma unroll
                        for (int c = 0; c < 256; c += 64) {
                            es::slm_block_store<uint16_t, 64>(k_off + static_cast<uint32_t>(c * 2u), z);
                        }
                    }
                    es::barrier();

                    // 3. Q * K^T via Xe2 XMX BF16 DPAS:
                    //    Each thread computes partial 8x16 tile over 64 cols (d0 = sk*64 .. sk*64+63)
                    es::simd<float, 128> acc_s(0.0f);
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        const uint32_t d_byte = static_cast<uint32_t>((sk * 64 + cs * 16) * 2);
                        es::simd<uint32_t, 64> A_u32;
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            A_u32.template select<8, 1>(m * 8) =
                                es::slm_block_load<uint32_t, 8>(kQSlm + static_cast<uint32_t>((hh * 8 + m) * 1024u) + d_byte);
                        }
                        es::simd<uint32_t, 128> B_u32;
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            B_u32.template select<8, 16>(n) =
                                es::slm_block_load<uint32_t, 8>(kKSlm + static_cast<uint32_t>(n * 1024u) + d_byte);
                        }
                        acc_s = xmx::dpas<8, 8, float, float, uint32_t, uint32_t,
                                          xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc_s, B_u32, A_u32);
                    }

                    // Two-phase SLM reduction keeping kRedSlm = 8 KB (total SLM < 64 KB)
                    const uint32_t red_off = kRedSlm + static_cast<uint32_t>((hh * 4 + (sk & 3)) * 512u);
                    if (sk < 4) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            es::slm_block_store<float, 32>(red_off + static_cast<uint32_t>(m * 128u),
                                                           acc_s.template select<32, 1>(m * 32));
                        }
                    }
                    es::barrier();
                    if (sk >= 4) {
                        #pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            es::simd<float, 32> prev = es::slm_block_load<float, 32>(red_off + static_cast<uint32_t>(m * 128u));
                            es::slm_block_store<float, 32>(red_off + static_cast<uint32_t>(m * 128u),
                                                           prev + acc_s.template select<32, 1>(m * 32));
                        }
                    }
                    es::barrier();

                    // 4. Online softmax: thread lid (0..31) reduces & updates 1 head (lid)
                    {
                        const int h_loc = lid;
                        const int my_hh = h_loc >> 3;
                        const int my_m = h_loc & 7;
                        es::simd<float, 16> sc = es::slm_block_load<float, 16>(
                            kRedSlm + static_cast<uint32_t>((my_hh * 4 + 0) * 512u + my_m * 64u));
                        #pragma unroll
                        for (int s_i = 1; s_i < 4; ++s_i) {
                            sc += es::slm_block_load<float, 16>(
                                kRedSlm + static_cast<uint32_t>((my_hh * 4 + s_i) * 512u + my_m * 64u));
                        }
                        sc *= scale;
                        float m_tile = -1e30f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            if (j < nt) {
                                if (sc[j] > m_tile) m_tile = sc[j];
                            } else {
                                sc[j] = -1e30f;
                            }
                        }
                        const float m_new = (m_tile > m_run) ? m_tile : m_run;
                        const float ts = es::exp(es::simd<float, 1>(m_run - m_new))[0];
                        es::simd<float, 16> pv = es::exp(sc - m_new);
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            if (j >= nt) pv[j] = 0.0f;
                        }
                        es::simd<float, 8> s8 = pv.template select<8, 1>(0) + pv.template select<8, 1>(8);
                        es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                        es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                        const float sum_p = s2[0] + s2[1];
                        den_run = den_run * ts + sum_p;
                        m_run = m_new;

                        es::simd<uint16_t, 16> p16 = f32_to_bf16_vec<16>(pv);
                        es::slm_block_store<uint16_t, 16>(kPSlm + static_cast<uint32_t>(h_loc * 32u), p16);
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kTsSlm + static_cast<uint32_t>(h_loc * 4u)),
                                                  es::simd<float, 1>(ts));
                    }
                    es::barrier();

                    // 5. P * V via Xe2 XMX BF16 DPAS:
                    //    Thread (hh, sk) updates its 4 output tiles (8 heads x 64 cols)
                    es::simd<float, 8> ts8 = es::slm_block_load<float, 8>(kTsSlm + static_cast<uint32_t>(hh * 32u));
                    es::simd<uint32_t, 64> P_u32 =
                        es::slm_block_load<uint32_t, 64>(kPSlm + static_cast<uint32_t>(hh * 256u));

                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const float ts_m = ts8[m];
                            o_acc[cs].template select<16, 1>(m * 16) *= ts_m;
                        }
                        const uint32_t d_byte = static_cast<uint32_t>((sk * 64 + cs * 16) * 2);
                        es::simd<uint32_t, 128> V_u32;
                        #pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            es::simd<uint16_t, 16> v0 =
                                es::slm_block_load<uint16_t, 16>(kKSlm + static_cast<uint32_t>((2 * p + 0) * 1024u) + d_byte);
                            es::simd<uint16_t, 16> v1 =
                                es::slm_block_load<uint16_t, 16>(kKSlm + static_cast<uint32_t>((2 * p + 1) * 1024u) + d_byte);
                            V_u32.template select<16, 1>(p * 16) =
                                es::simd<uint32_t, 16>(v0) | (es::simd<uint32_t, 16>(v1) << 16);
                        }
                        o_acc[cs] = xmx::dpas<8, 8, float, float, uint32_t, uint32_t,
                                              xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(o_acc[cs], V_u32, P_u32);
                    }
                    es::barrier();
                }

                // 6. Finalize denominator with sink[h] and store normalized output
                {
                    const int h_loc = lid;
                    const float den = den_run + es::exp(es::simd<float, 1>(sink[h0 + h_loc] - m_run))[0];
                    const float inv_den = 1.0f / den;
                    es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kDenSlm + static_cast<uint32_t>(h_loc * 4u)),
                                              es::simd<float, 1>(inv_den));
                }
                es::barrier();

                es::simd<float, 8> inv8 = es::slm_block_load<float, 8>(kDenSlm + static_cast<uint32_t>(hh * 32u));
                #pragma unroll
                for (int cs = 0; cs < 4; ++cs) {
                    const int col0 = sk * 64 + cs * 16;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const float inv_m = inv8[m];
                        es::simd<float, 16> ov = o_acc[cs].template select<16, 1>(m * 16) * inv_m;
                        float* dst = out + (static_cast<size_t>(t) * heads + h0 + hh * 8 + m) * 512u + col0;
                        es::block_store<float, 16>(dst, ov);
                    }
                }
            });
    });
    return true;
}

}  // namespace maya::ds4::xe2
