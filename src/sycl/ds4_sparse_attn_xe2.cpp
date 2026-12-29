#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/oneapi/experimental/graph.hpp>

#include "maya/sycl_compat/cuda_runtime.h"

#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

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

SYCL_ESIMD_FUNCTION inline float pow2_ceil_f(float x) {
    const uint32_t b = sycl::bit_cast<uint32_t>(x);
    const int e = static_cast<int>((b >> 23) & 0xffu) - 127 + ((b & 0x7fffffu) != 0u ? 1 : 0);
    return sycl::bit_cast<float>(static_cast<uint32_t>(e + 127) << 23);
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 32> e4m3_round_vec32(es::simd<float, 32> v) {
    es::simd<float, 32> a = es::abs(v);
    es::simd<uint32_t, 32> au = a.template bit_cast_view<uint32_t>();
    es::simd<int32_t, 32> exp_e = es::simd<int32_t, 32>((au >> 23) & 0xffu) - 127;
    es::simd<uint32_t, 32> step_u = es::simd<uint32_t, 32>(exp_e - 3 + 127) << 23;
    es::simd<float, 32> step = step_u.template bit_cast_view<float>();
    step.merge(0.001953125f, exp_e < -6);
    es::simd<float, 32> r = es::rnde<float>(es::div_ieee(a, step)) * step;
    r.merge(0.0f, a == 0.0f);
    r = es::min<float>(r, 448.0f);
    r.merge(-r, v < 0.0f);
    return r;
}

// Unpack half of one FP4 compressed KV row (128 bytes nibbles + 16 bytes E4M3 scales)
// into 256 BF16 values stored at SLM offset dst_slm_off using 64B SLM stores.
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
    auto unpack16 = [](es::simd<uint8_t, 8> b8, float ks) SYCL_ESIMD_FUNCTION {
        es::simd<uint32_t, 16> nib;
        nib.template select<8, 2>(0) = es::simd<uint32_t, 8>(b8 & static_cast<uint8_t>(0x0fu));
        nib.template select<8, 2>(1) = es::simd<uint32_t, 8>(b8 >> 4);
        es::simd<uint32_t, 16> e2 = (nib >> 1) & 3u;
        es::simd<uint32_t, 16> m1 = nib & 1u;
        es::simd<uint32_t, 16> u = ((e2 + 126u) << 23) | (m1 << 22);
        es::simd<uint32_t, 16> sub_u = m1 * 0x3f000000u;
        u.merge(sub_u, e2 == 0u);
        u |= (nib & 8u) << 28;
        return f32_to_bf16_vec<16>(u.template bit_cast_view<float>() * ks);
    };
    #pragma unroll
    for (int ch = 0; ch < 2; ++ch) {
        es::simd<uint8_t, 64> raw = es::block_load<uint8_t, 64>(row + half * 128 + ch * 64);
        #pragma unroll
        for (int g = 0; g < 8; g += 2) {
            es::simd<uint16_t, 32> out32;
            out32.template select<16, 1>(0) = unpack16(raw.template select<8, 1>(g * 8), scales[ch * 8 + g]);
            out32.template select<16, 1>(16) = unpack16(raw.template select<8, 1>((g + 1) * 8), scales[ch * 8 + g + 1]);
            es::slm_block_store<uint16_t, 32>(dst_slm_off + static_cast<uint32_t>((ch * 8 + g) * 32u), out32);
        }
    }
}

}  // namespace

// Xe2 XMX BF16 sparse attention v2 for d == 512, heads % 32 == 0, gen == 1, tree == 0.
//   - Q (8 heads x 64 cols BF16 per thread = 1 KB) cached in GRFs (eliminates 32 KB kQSlm + all Q SLM loads!)
//   - kKSlm (16 KB) + 1-phase kRedSlm (16 KB) = exactly 32.0 KB SLM (4 WGs/Xe-core = 2x occupancy!)
//   - Softmax writes P[16] BF16 + ts float directly into its own exclusive s_i==0 kRedSlm slot (4 barriers/tile!)
bool sparse_attn_xmx_bf16(const float* q, const uint16_t* win, const uint8_t* ckv, int ckv_is_fp4,
                          const int* sel, int sel_stride,
                          int t0_base, int win_len, int R, int kcap, long long p0, long long lo,
                          const float* sink, int heads, int T, float scale, float* out,
                          uint16_t* o16, int fin_rd, int fin_pos, const float* fin_freqs, int fin_og,
                          bool* fin_done, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_XMX_ATTN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || heads <= 0 || (heads & 31) != 0 || T <= 0) return false;
    const bool do_fin = (o16 != nullptr) && (fin_rd >= 0) && ((fin_rd & 31) == 0) && (fin_rd <= 512) &&
                        (fin_rd == 0 || fin_freqs != nullptr) && (fin_og == 0 || (heads % fin_og) == 0);
    if (fin_done != nullptr) *fin_done = do_fin;

    sycl::queue& q_sycl = ::maya::sycl_compat::queue_of(s);
    const int n_hgrp = heads >> 5;
    constexpr int kWgSize = 32;
    // SLM layout (exactly 32,768 bytes = 32 KB -> 4 WGs/Xe-core on Xe2):
    //   kKSlm   : 16 * 512 * 2 B = 16384 B   (K/V[16, 512] BF16; reused for kDenSlm[32] after j0 loop)
    //   kRedSlm : 4 * 8 * 128 * 4 B = 16384 B (1-phase QK^T partial sums; s_i==0 slots reused for P[16]+ts)
    constexpr uint32_t kKSlm = 0u;
    constexpr uint32_t kRedSlm = 16384u;
    constexpr uint32_t kTotalSlm = 32768u;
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

                // Thread decomposition for XMX DPAS (32 threads/WG):
                //   hh = lid & 3 (0..3: owns 8 heads)
                //   sk = lid >> 2 (0..7: owns 64 cols = 4 tiles of 16)
                const int hh = lid & 3;
                const int sk = lid >> 2;
                const int kv_row = lid >> 1;
                const int kv_half = lid & 1;

                // 1. Load this thread's Q slice (8 heads x 64 cols BF16) directly into registers (1 KB = 16 GRFs)
                es::simd<uint32_t, 64> Q_reg[4];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float* qp = q + (static_cast<size_t>(t) * heads + h0 + hh * 8 + m) * 512u + sk * 64;
                    es::simd<float, 64> qf = es::block_load<float, 64>(qp);
                    es::simd<uint16_t, 64> qb = f32_to_bf16_vec<64>(qf);
                    es::simd<uint32_t, 32> q32 = qb.template bit_cast_view<uint32_t>();
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        Q_reg[cs].template select<8, 1>(m * 8) = q32.template select<8, 1>(cs * 8);
                    }
                }

                // Output accumulator: 4 tiles of 8x16 floats = 8 heads x 64 cols per thread
                es::simd<float, 128> o_acc[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) o_acc[c] = 0.0f;

                // Online softmax state (thread lid owns head h0+lid)
                float m_run = -1e30f;
                float den_run = 0.0f;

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

                    // 3. Q * K^T via Xe2 XMX BF16 DPAS (Q resident in GRFs, 1-phase store to kRedSlm)
                    es::simd<float, 128> acc_s(0.0f);
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        const uint32_t d_byte = static_cast<uint32_t>((sk * 64 + cs * 16) * 2);
                        es::simd<uint32_t, 128> B_u32;
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            B_u32.template select<8, 16>(n) =
                                es::slm_block_load<uint32_t, 8>(kKSlm + static_cast<uint32_t>(n * 1024u) + d_byte);
                        }
                        acc_s = xmx::dpas<8, 8, float, float, uint32_t, uint32_t,
                                          xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc_s, B_u32, Q_reg[cs]);
                    }

                    const uint32_t red_off = kRedSlm + static_cast<uint32_t>((hh * 8 + sk) * 512u);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        es::slm_block_store<float, 32>(red_off + static_cast<uint32_t>(m * 128u),
                                                       acc_s.template select<32, 1>(m * 32));
                    }
                    es::barrier();

                    // 4. Online softmax: thread lid (0..31) reduces 8 sk slices & writes P[16]+ts into its own s_i==0 slot
                    {
                        const int h_loc = lid;
                        const int my_hh = h_loc >> 3;
                        const int my_m = h_loc & 7;
                        const uint32_t base_off = kRedSlm + static_cast<uint32_t>(my_hh * 4096u + my_m * 64u);
                        es::simd<float, 16> sc = es::slm_block_load<float, 16>(base_off);
                        #pragma unroll
                        for (int s_i = 1; s_i < 8; ++s_i) {
                            sc += es::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(s_i * 512u));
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

                        // Exclusive slot base_off (64 B): [0..31] = p16 (BF16), [32..35] = ts (float)
                        es::simd<uint16_t, 16> p16 = f32_to_bf16_vec<16>(pv);
                        es::slm_block_store<uint16_t, 16>(base_off, p16);
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(base_off + 32u), es::simd<float, 1>(ts));
                    }
                    es::barrier();

                    // 5. P * V via Xe2 XMX BF16 DPAS
                    es::simd<uint32_t, 64> P_u32;
                    es::simd<float, 8> ts8;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint32_t p_off = kRedSlm + static_cast<uint32_t>(hh * 4096u + m * 64u);
                        P_u32.template select<8, 1>(m * 8) = es::slm_block_load<uint32_t, 8>(p_off);
                        ts8[m] = es::slm_gather<float, 1>(es::simd<uint32_t, 1>(p_off + 32u))[0];
                    }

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

                // 6. Finalize denominator with sink[h] (reusing kKSlm offset 0 for inv_den[32])
                {
                    const int h_loc = lid;
                    const float den = den_run + es::exp(es::simd<float, 1>(sink[h0 + h_loc] - m_run))[0];
                    const float inv_den = 1.0f / den;
                    es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>(h_loc * 4u)),
                                              es::simd<float, 1>(inv_den));
                }
                es::barrier();

                es::simd<float, 8> inv8 = es::slm_block_load<float, 8>(static_cast<uint32_t>(hh * 32u));
                if (do_fin) {
                    const int d0 = 512 - fin_rd;
                    const int col_base = sk * 64;
                    const float pos_f = static_cast<float>(fin_pos + t);
                    const bool r0_on = (fin_rd > 0) && (col_base >= d0);
                    const bool r1_on = (fin_rd > 0) && (col_base + 32 >= d0);
                    es::simd<float, 16> c0(1.0f), sn0(0.0f), c1(1.0f), sn1(0.0f);
                    if (r0_on) {
                        es::simd<float, 16> ang0 =
                            es::block_load<float, 16>(fin_freqs + ((col_base - d0) >> 1)) * pos_f;
                        c0 = es::cos(ang0);
                        sn0 = -es::sin(ang0);
                    }
                    if (r1_on) {
                        es::simd<float, 16> ang1 =
                            es::block_load<float, 16>(fin_freqs + ((col_base + 32 - d0) >> 1)) * pos_f;
                        c1 = es::cos(ang1);
                        sn1 = -es::sin(ang1);
                    }
                    auto fp8_round32 = [](es::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
                        const float am = es::hmax<float>(es::abs(v));
                        if (am > 0.0f) {
                            const float sc = pow2_ceil_f(am * 0.002232142857142857f);
                            return e4m3_round_vec32(v * (1.0f / sc)) * sc;
                        }
                        return v;
                    };
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const float inv_m = inv8[m];
                        es::simd<float, 32> v0, v1;
                        v0.template select<16, 1>(0) = o_acc[0].template select<16, 1>(m * 16) * inv_m;
                        v0.template select<16, 1>(16) = o_acc[1].template select<16, 1>(m * 16) * inv_m;
                        v1.template select<16, 1>(0) = o_acc[2].template select<16, 1>(m * 16) * inv_m;
                        v1.template select<16, 1>(16) = o_acc[3].template select<16, 1>(m * 16) * inv_m;
                        if (r0_on) {
                            es::simd<float, 16> a = v0.template select<16, 2>(0);
                            es::simd<float, 16> b = v0.template select<16, 2>(1);
                            v0.template select<16, 2>(0) = a * c0 - b * sn0;
                            v0.template select<16, 2>(1) = a * sn0 + b * c0;
                        }
                        if (r1_on) {
                            es::simd<float, 16> a = v1.template select<16, 2>(0);
                            es::simd<float, 16> b = v1.template select<16, 2>(1);
                            v1.template select<16, 2>(0) = a * c1 - b * sn1;
                            v1.template select<16, 2>(1) = a * sn1 + b * c1;
                        }
                        v0 = fp8_round32(v0);
                        v1 = fp8_round32(v1);
                        const int h_idx = h0 + hh * 8 + m;
                        size_t dv;
                        if (fin_og > 0) {
                            const int hpg = heads / fin_og;
                            const int gi = h_idx / hpg;
                            const int hi = h_idx - gi * hpg;
                            dv = (static_cast<size_t>(gi) * T + t) * hpg + hi;
                        } else {
                            dv = static_cast<size_t>(t) * heads + h_idx;
                        }
                        es::simd<sycl::half, 32> h0v(v0);
                        es::simd<sycl::half, 32> h1v(v1);
                        es::block_store<uint16_t, 32>(o16 + dv * 512u + col_base, h0v.template bit_cast_view<uint16_t>());
                        es::block_store<uint16_t, 32>(o16 + dv * 512u + col_base + 32, h1v.template bit_cast_view<uint16_t>());
                    }
                } else {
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
                }
            });
    });
    return true;
}

struct Q8JobXe2 {
    const uint8_t* w;
    size_t ld;
    const int8_t* xq;
    const float* xd;
    float* y;
    size_t ycs;
    const float* bias;
    float alpha;
    int k, n, ncol;
};

struct Q8JobsXe2 {
    Q8JobXe2 j[8];
    int nj;
};

struct Q8QuantJobXe2 {
    const float* x;
    size_t ldx;
    int8_t* q;
    float* d;
    int k, rows;
};

struct Q8QuantJobsXe2 {
    Q8QuantJobXe2 j[16];
    int nj;
};

namespace {

SYCL_ESIMD_FUNCTION inline float reduce_sum_8(es::simd<float, 8> v) {
    es::simd<float, 4> s4 = v.template select<4, 1>(0) + v.template select<4, 1>(4);
    es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// Evaluate 8 consecutive Q8_0 blocks (256 weights = 68 uint32: u64[0..63] + u4[0..3])
// across NC activation columns using SIMD16 es::dp4a and SIMD8 float accumulation.
template <int NC>
SYCL_ESIMD_FUNCTION inline void eval_8_q8_blocks(
    es::simd<uint32_t, 64> u64,
    es::simd<uint32_t, 4> u4,
    const int8_t* xq,
    const float* xd,
    int kb0,
    int k,
    int nb,
    int nc,
    es::simd<float, 8> acc_v[NC]) {
    es::simd<uint16_t, 8> dh;
    dh[0] = static_cast<uint16_t>(u64[0] & 0xFFFFu);
    dh[1] = static_cast<uint16_t>(u64[8] >> 16);
    dh[2] = static_cast<uint16_t>(u64[17] & 0xFFFFu);
    dh[3] = static_cast<uint16_t>(u64[25] >> 16);
    dh[4] = static_cast<uint16_t>(u64[34] & 0xFFFFu);
    dh[5] = static_cast<uint16_t>(u64[42] >> 16);
    dh[6] = static_cast<uint16_t>(u64[51] & 0xFFFFu);
    dh[7] = static_cast<uint16_t>(u64[59] >> 16);
    es::simd<float, 8> df = es::simd<float, 8>(dh.template bit_cast_view<sycl::half>());

    es::simd<int32_t, 16> w16_0, w16_1, w16_2, w16_3;
    {
        es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(0) >> 16) | (u64.template select<8, 1>(1) << 16);
        es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(9);
        w16_0.template select<8, 1>(0) = w0u.template bit_cast_view<int32_t>();
        w16_0.template select<8, 1>(8) = w1u.template bit_cast_view<int32_t>();
    }
    {
        es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(17) >> 16) | (u64.template select<8, 1>(18) << 16);
        es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(26);
        w16_1.template select<8, 1>(0) = w0u.template bit_cast_view<int32_t>();
        w16_1.template select<8, 1>(8) = w1u.template bit_cast_view<int32_t>();
    }
    {
        es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(34) >> 16) | (u64.template select<8, 1>(35) << 16);
        es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(43);
        w16_2.template select<8, 1>(0) = w0u.template bit_cast_view<int32_t>();
        w16_2.template select<8, 1>(8) = w1u.template bit_cast_view<int32_t>();
    }
    {
        es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(51) >> 16) | (u64.template select<8, 1>(52) << 16);
        w16_3.template select<8, 1>(0) = w0u.template bit_cast_view<int32_t>();
        es::simd<uint32_t, 8> w1u;
        w1u.template select<4, 1>(0) = u64.template select<4, 1>(60);
        w1u.template select<4, 1>(4) = u4;
        w16_3.template select<8, 1>(8) = w1u.template bit_cast_view<int32_t>();
    }

    auto dp_pair = [&](const es::simd<int32_t, 16>& w16, es::simd<int32_t, 16> x16,
                       es::simd<int32_t, 8>& bs, int bp) SYCL_ESIMD_FUNCTION {
        es::simd<int32_t, 16> p = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
            es::simd<int32_t, 16>(0), w16, x16);
        es::simd<int32_t, 8> h8;
        h8.template select<4, 1>(0) = p.template select<4, 1>(0) + p.template select<4, 1>(4);
        h8.template select<4, 1>(4) = p.template select<4, 1>(8) + p.template select<4, 1>(12);
        es::simd<int32_t, 4> h4 = h8.template select<4, 2>(0) + h8.template select<4, 2>(1);
        bs[bp * 2] = h4[0] + h4[1];
        bs[bp * 2 + 1] = h4[2] + h4[3];
    };

    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < nc) {
            const int32_t* xp = reinterpret_cast<const int32_t*>(
                xq + static_cast<size_t>(c) * k + static_cast<size_t>(kb0) * 32u);
            es::simd<int32_t, 64> x64 = es::block_load<int32_t, 64>(xp);
            es::simd<float, 8> xd8 = es::block_load<float, 8>(xd + static_cast<size_t>(c) * nb + kb0);
            es::simd<int32_t, 8> blk_sum;
            dp_pair(w16_0, x64.template select<16, 1>(0).read(), blk_sum, 0);
            dp_pair(w16_1, x64.template select<16, 1>(16).read(), blk_sum, 1);
            dp_pair(w16_2, x64.template select<16, 1>(32).read(), blk_sum, 2);
            dp_pair(w16_3, x64.template select<16, 1>(48).read(), blk_sum, 3);
            acc_v[c] += (df * xd8) * es::simd<float, 8>(blk_sum);
        }
    }
}

// Native Xe2 ESIMD Q8_0 -> FP16/BF16 dequantizer for Prefill GEMMs (replaces scalar 64-bit-div q8_rows_kernel).
// Each ESIMD thread decodes 8 consecutive Q8_0 blocks (256 weights = 272B -> 512B FP16/BF16).
template <bool BF16>
void launch_q8_rows_xe2(sycl::queue& q, const uint8_t* w, size_t ld, int k, int n, uint16_t* dst) {
    const int n_chunks = k >> 8;
    constexpr int kWgSize = 16;
    const int n_wg = (n_chunks + kWgSize - 1) / kWgSize;
    const size_t ld_u32 = ld >> 2;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w);

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n),
                                             static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int row = static_cast<int>(it.get_group(0));
                const int ch = static_cast<int>(it.get_global_id(1));
                if (ch >= n_chunks) return;

                const uint32_t* wp = w_u32 + static_cast<size_t>(row) * ld_u32 + static_cast<size_t>(ch) * 68u;
                es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);

                es::simd<uint16_t, 8> dh;
                dh[0] = static_cast<uint16_t>(u64[0] & 0xFFFFu);
                dh[1] = static_cast<uint16_t>(u64[8] >> 16);
                dh[2] = static_cast<uint16_t>(u64[17] & 0xFFFFu);
                dh[3] = static_cast<uint16_t>(u64[25] >> 16);
                dh[4] = static_cast<uint16_t>(u64[34] & 0xFFFFu);
                dh[5] = static_cast<uint16_t>(u64[42] >> 16);
                dh[6] = static_cast<uint16_t>(u64[51] & 0xFFFFu);
                dh[7] = static_cast<uint16_t>(u64[59] >> 16);
                es::simd<float, 8> df = es::simd<float, 8>(dh.template bit_cast_view<sycl::half>());

                uint16_t* dp = dst + static_cast<size_t>(row) * k + static_cast<size_t>(ch) * 256u;
                auto store_blk = [&](es::simd<uint32_t, 8> wu, float sc, int b_idx) SYCL_ESIMD_FUNCTION {
                    es::simd<int8_t, 32> qi = wu.template bit_cast_view<int8_t>();
                    es::simd<float, 32> vf = es::simd<float, 32>(qi) * sc;
                    if constexpr (BF16) {
                        es::block_store<uint16_t, 32>(dp + b_idx * 32, f32_to_bf16_vec<32>(vf));
                    } else {
                        es::simd<sycl::half, 32> hv(vf);
                        es::simd<uint16_t, 32> h16 = hv.template bit_cast_view<uint16_t>();
                        es::block_store<uint16_t, 32>(dp + b_idx * 32, h16);
                    }
                };

                {
                    es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(0) >> 16) | (u64.template select<8, 1>(1) << 16);
                    es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(9);
                    store_blk(w0u, df[0], 0);
                    store_blk(w1u, df[1], 1);
                }
                {
                    es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(17) >> 16) | (u64.template select<8, 1>(18) << 16);
                    es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(26);
                    store_blk(w0u, df[2], 2);
                    store_blk(w1u, df[3], 3);
                }
                {
                    es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(34) >> 16) | (u64.template select<8, 1>(35) << 16);
                    es::simd<uint32_t, 8> w1u = u64.template select<8, 1>(43);
                    store_blk(w0u, df[4], 4);
                    store_blk(w1u, df[5], 5);
                }
                {
                    es::simd<uint32_t, 8> w0u = (u64.template select<8, 1>(51) >> 16) | (u64.template select<8, 1>(52) << 16);
                    es::simd<uint32_t, 8> w1u;
                    w1u.template select<4, 1>(0) = u64.template select<4, 1>(60);
                    w1u.template select<4, 1>(4) = u4;
                    store_blk(w0u, df[6], 6);
                    store_blk(w1u, df[7], 7);
                }
            });
    });
}

struct HostJobRingXe2 {
    sycl::context ctx;
    uint8_t* base = nullptr;
    size_t cap = 0;
    size_t off = 0;
};

template <typename T>
const T* stage_host_jobs_xe2(sycl::queue& q, const T* src, int count) {
    static std::mutex mu;
    static std::vector<HostJobRingXe2> rings;
    static std::vector<HostJobRingXe2> perm_arenas;
    const size_t bytes = static_cast<size_t>(count) * sizeof(T);
    const size_t stride = (bytes + 127u) & ~size_t(127u);
    const sycl::context ctx = q.get_context();
    const bool rec = (q.ext_oneapi_get_state() == sycl::ext::oneapi::experimental::queue_state::recording);
    uint8_t* dst = nullptr;
    {
        std::lock_guard<std::mutex> lk(mu);
        if (rec) {
            constexpr size_t kPermBytes = 8u << 20;  // 8 MB permanent host-USM for recorded graphs
            HostJobRingXe2* r = nullptr;
            for (auto& e : perm_arenas) {
                if (e.ctx == ctx && e.off + stride <= e.cap) { r = &e; break; }
            }
            if (r == nullptr) {
                uint8_t* mem = sycl::malloc_host<uint8_t>(kPermBytes, q);
                perm_arenas.push_back(HostJobRingXe2{ctx, mem, kPermBytes, 0});
                r = &perm_arenas.back();
            }
            dst = r->base + r->off;
            r->off += stride;
        } else {
            constexpr size_t kArenaBytes = 4u << 20;
            HostJobRingXe2* r = nullptr;
            for (auto& e : rings) {
                if (e.ctx == ctx) { r = &e; break; }
            }
            if (r == nullptr) {
                uint8_t* mem = sycl::malloc_host<uint8_t>(kArenaBytes, q);
                rings.push_back(HostJobRingXe2{ctx, mem, kArenaBytes, 0});
                r = &rings.back();
            }
            if (r->off + stride > r->cap) r->off = 0;
            dst = r->base + r->off;
            r->off += stride;
        }
    }
    std::memcpy(dst, src, bytes);
    std::atomic_thread_fence(std::memory_order_release);
    return reinterpret_cast<const T*>(dst);
}

template <int NC>
void launch_q8_mv_xe2_ks1_one(sycl::queue& q, const Q8JobXe2& b) {
    constexpr int kWgSize = 16;
    const int n_wg = (b.n + kWgSize - 1) / kWgSize;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_wg) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int row = static_cast<int>(it.get_global_id(0));
                if (row >= b.n) return;
                const int nc = (b.ncol < NC) ? b.ncol : NC;
                const int nb = b.k >> 5;
                const int n_chunks = nb >> 3;
                const size_t ld_u32 = b.ld >> 2;
                const uint32_t* row_w = reinterpret_cast<const uint32_t*>(b.w) + static_cast<size_t>(row) * ld_u32;
                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;
                for (int ch = 0; ch < n_chunks; ++ch) {
                    const uint32_t* wp = row_w + static_cast<size_t>(ch) * 68u;
                    es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                    es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);
                    eval_8_q8_blocks<NC>(u64, u4, b.xq, b.xd, ch * 8, b.k, nb, nc, acc_v);
                }
                const float bv = (b.bias != nullptr) ? b.bias[row] : 0.0f;
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * reduce_sum_8(acc_v[c]) + bv;
                }
            });
    });
}

template <int NC, int KS>
void launch_q8_mv_xe2_sk_one(sycl::queue& q, const Q8JobXe2& b) {
    constexpr int kWgSize = 32;
    constexpr int kRowsPerWg = kWgSize / KS;
    constexpr int kPack = (NC <= 4) ? 4 : ((NC <= 8) ? 8 : 16);
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kWgSize * kPack * 4);
    const int n_rgrp = (b.n + kRowsPerWg - 1) / kRowsPerWg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_rgrp) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg_row0 = static_cast<int>(it.get_group(0)) * kRowsPerWg;
                const int lid = static_cast<int>(it.get_local_id(0));
                if (wg_row0 >= b.n) return;
                const int rg = lid / KS;
                const int sk = lid % KS;
                const int row = wg_row0 + rg;
                const bool valid = (row < b.n);
                const int nc = (b.ncol < NC) ? b.ncol : NC;
                const int nb = b.k >> 5;
                const int n_chunks = nb >> 3;
                const size_t ld_u32 = b.ld >> 2;
                const uint32_t* row_w = reinterpret_cast<const uint32_t*>(b.w) + static_cast<size_t>(row) * ld_u32;
                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;
                if (valid) {
                    for (int ch = sk; ch < n_chunks; ch += KS) {
                        const uint32_t* wp = row_w + static_cast<size_t>(ch) * 68u;
                        es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                        es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);
                        eval_8_q8_blocks<NC>(u64, u4, b.xq, b.xd, ch * 8, b.k, nb, nc, acc_v);
                    }
                }
                es::simd<float, kPack> part(0.0f);
                #pragma unroll
                for (int c = 0; c < NC; ++c) part[c] = reduce_sum_8(acc_v[c]);
                es::slm_block_store<float, kPack>(static_cast<uint32_t>((rg * KS + sk) * kPack * 4), part);
                es::barrier();
                if (sk == 0 && valid) {
                    const uint32_t base_off = static_cast<uint32_t>((rg * KS) * kPack * 4);
                    es::simd<float, kPack> tot = es::slm_block_load<float, kPack>(base_off);
                    #pragma unroll
                    for (int s_i = 1; s_i < KS; ++s_i) {
                        tot += es::slm_block_load<float, kPack>(base_off + static_cast<uint32_t>(s_i * kPack * 4));
                    }
                    const float bv = (b.bias != nullptr) ? b.bias[row] : 0.0f;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * tot[c] + bv;
                    }
                }
            });
    });
}

// Native Xe2 ESIMD Q8_0 GEMV v4 (KS=1, zero-SLM, zero-barrier, low-GRF 8-block streaming):
// Used for very large-n matrices at NC=1 (head, wq_b, wo_a, engram.wkv).
template <int NC>
void launch_q8_mv_xe2_ks1(sycl::queue& q, const Q8JobsXe2& J, int max_n) {
    constexpr int kWgSize = 16;
    const int n_wg = (max_n + kWgSize - 1) / kWgSize;
    const Q8JobXe2* d_jobs = stage_host_jobs_xe2(q, J.j, J.nj);

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(J.nj),
                                             static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int bi = static_cast<int>(it.get_group(0));
                const int row = static_cast<int>(it.get_global_id(1));
                const Q8JobXe2 b = d_jobs[bi];
                if (row >= b.n) return;

                const int nc = (b.ncol < NC) ? b.ncol : NC;
                const int nb = b.k >> 5;
                const int n_chunks = nb >> 3;
                const size_t ld_u32 = b.ld >> 2;
                const uint32_t* row_w = reinterpret_cast<const uint32_t*>(b.w) + static_cast<size_t>(row) * ld_u32;

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                for (int ch = 0; ch < n_chunks; ++ch) {
                    const uint32_t* wp = row_w + static_cast<size_t>(ch) * 68u;
                    es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                    es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);
                    eval_8_q8_blocks<NC>(u64, u4, b.xq, b.xd, ch * 8, b.k, nb, nc, acc_v);
                }

                const float bv = (b.bias != nullptr) ? b.bias[row] : 0.0f;
                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * reduce_sum_8(acc_v[c]) + bv;
                    }
                }
            });
    });
}

// Native Xe2 ESIMD Q8_0 GEMV v4 (split-K low-GRF 8-block streaming for wo_b/shared/wq_a/wkv and NC>=2):
template <int NC, int KS>
void launch_q8_mv_xe2_sk(sycl::queue& q, const Q8JobsXe2& J, int max_n) {
    constexpr int kWgSize = 32;
    constexpr int kRowsPerWg = kWgSize / KS;
    constexpr int kPack = (NC <= 4) ? 4 : ((NC <= 8) ? 8 : 16);
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kWgSize * kPack * 4);
    const int n_rgrp = (max_n + kRowsPerWg - 1) / kRowsPerWg;
    const Q8JobXe2* d_jobs = stage_host_jobs_xe2(q, J.j, J.nj);

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(J.nj),
                                             static_cast<size_t>(n_rgrp) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int bi = static_cast<int>(it.get_group(0));
                const int wg_row0 = static_cast<int>(it.get_group(1)) * kRowsPerWg;
                const int lid = static_cast<int>(it.get_local_id(1));
                const Q8JobXe2 b = d_jobs[bi];
                if (wg_row0 >= b.n) return;

                const int rg = lid / KS;
                const int sk = lid % KS;
                const int row = wg_row0 + rg;
                const bool valid = (row < b.n);
                const int nc = (b.ncol < NC) ? b.ncol : NC;
                const int nb = b.k >> 5;
                const int n_chunks = nb >> 3;
                const size_t ld_u32 = b.ld >> 2;
                const uint32_t* row_w = reinterpret_cast<const uint32_t*>(b.w) + static_cast<size_t>(row) * ld_u32;

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                if (valid) {
                    for (int ch = sk; ch < n_chunks; ch += KS) {
                        const uint32_t* wp = row_w + static_cast<size_t>(ch) * 68u;
                        es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                        es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);
                        eval_8_q8_blocks<NC>(u64, u4, b.xq, b.xd, ch * 8, b.k, nb, nc, acc_v);
                    }
                }

                es::simd<float, kPack> part(0.0f);
                #pragma unroll
                for (int c = 0; c < NC; ++c) part[c] = reduce_sum_8(acc_v[c]);
                es::slm_block_store<float, kPack>(static_cast<uint32_t>((rg * KS + sk) * kPack * 4), part);
                es::barrier();

                if (sk == 0 && valid) {
                    const uint32_t base_off = static_cast<uint32_t>((rg * KS) * kPack * 4);
                    es::simd<float, kPack> tot = es::slm_block_load<float, kPack>(base_off);
                    #pragma unroll
                    for (int s_i = 1; s_i < KS; ++s_i) {
                        tot += es::slm_block_load<float, kPack>(base_off + static_cast<uint32_t>(s_i * kPack * 4));
                    }
                    const float bv = (b.bias != nullptr) ? b.bias[row] : 0.0f;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            b.y[static_cast<size_t>(c) * b.ycs + row] = b.alpha * tot[c] + bv;
                        }
                    }
                }
            });
    });
}

}  // namespace

bool q8_rows_xe2(const uint8_t* w, size_t ld, int k, int n, uint16_t* dst, bool bf16, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_Q8_ROWS");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || w == nullptr || dst == nullptr || k < 256 || (k & 255) != 0 || n <= 0 ||
        (ld & 3u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0 || (reinterpret_cast<uintptr_t>(dst) & 3u) != 0) {
        return false;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    if (bf16) launch_q8_rows_xe2<true>(q, w, ld, k, n, dst);
    else launch_q8_rows_xe2<false>(q, w, ld, k, n, dst);
    return true;
}

bool q8_quant_jobs_xe2(const Q8QuantJobsXe2& J, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_Q8_QUANT");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || J.nj <= 0 || J.nj > 16) return false;
    int max_nb = 0, max_rows = 0;
    for (int i = 0; i < J.nj; ++i) {
        const Q8QuantJobXe2& b = J.j[i];
        if (b.k <= 0 || (b.k & 31) != 0 || b.rows <= 0 ||
            (reinterpret_cast<uintptr_t>(b.x) & 3u) != 0 ||
            (reinterpret_cast<uintptr_t>(b.q) & 3u) != 0) {
            return false;
        }
        const int nb = b.k >> 5;
        if (nb > max_nb) max_nb = nb;
        if (b.rows > max_rows) max_rows = b.rows;
    }
    constexpr int kWgSize = 16;
    const int n_wg = (max_nb + kWgSize - 1) / kWgSize;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const Q8QuantJobXe2* d_jobs = stage_host_jobs_xe2(q, J.j, J.nj);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<3>(sycl::range<3>(static_cast<size_t>(J.nj),
                                             static_cast<size_t>(max_rows),
                                             static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<3>(1, 1, kWgSize)),
            [=](sycl::nd_item<3> it) SYCL_ESIMD_KERNEL {
                const int bi = static_cast<int>(it.get_group(0));
                const int r = static_cast<int>(it.get_group(1));
                const int blk = static_cast<int>(it.get_global_id(2));
                const Q8QuantJobXe2 b = d_jobs[bi];
                const int nb = b.k >> 5;
                if (r >= b.rows || blk >= nb) return;

                es::simd<float, 32> vf = es::block_load<float, 32>(
                    b.x + static_cast<size_t>(r) * b.ldx + static_cast<size_t>(blk) * 32u);
                const float am = es::hmax<float>(es::abs(vf));
                es::simd<float, 32> sc_v = es::div_ieee(es::simd<float, 32>(am), es::simd<float, 32>(127.0f));
                const float sc = sc_v[0];
                es::simd<int8_t, 32> q8(0);
                if (am > 0.0f) {
                    es::simd<int32_t, 32> qi = es::rnde<int32_t>(es::div_ieee(vf, sc_v));
                    qi = es::max<int32_t>(qi, -127);
                    qi = es::min<int32_t>(qi, 127);
                    q8 = es::simd<int8_t, 32>(qi);
                }
                es::block_store<int8_t, 32>(b.q + static_cast<size_t>(r) * b.k + static_cast<size_t>(blk) * 32u, q8);
                b.d[static_cast<size_t>(r) * nb + blk] = sc;
            });
    });
    return true;
}

bool q8_mv_xe2(const Q8JobsXe2& J, int max_n, int max_c, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_Q8_MV");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || J.nj <= 0 || J.nj > 8 || max_n <= 0 || max_c <= 0 || max_c > 16) return false;
    int min_k = J.j[0].k;
    for (int i = 0; i < J.nj; ++i) {
        const Q8JobXe2& b = J.j[i];
        if (b.k < 256 || (b.k & 255) != 0 || (b.ld & 3u) != 0 ||
            (reinterpret_cast<uintptr_t>(b.w) & 3u) != 0 || (reinterpret_cast<uintptr_t>(b.xq) & 3u) != 0 ||
            b.n <= 0 || b.ncol <= 0 || b.ncol > 16) {
            return false;
        }
        if (b.k < min_k) min_k = b.k;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const long long total_rows = static_cast<long long>(max_n) * J.nj;
    const bool use_ks1 = (total_rows >= 8192);
    if (max_c == 1) {
        if (J.nj == 1) {
            if (use_ks1) launch_q8_mv_xe2_ks1_one<1>(q, J.j[0]);
            else launch_q8_mv_xe2_sk_one<1, 4>(q, J.j[0]);
        } else {
            if (use_ks1) launch_q8_mv_xe2_ks1<1>(q, J, max_n);
            else launch_q8_mv_xe2_sk<1, 4>(q, J, max_n);
        }
    } else if (max_c == 2) {
        launch_q8_mv_xe2_sk<2, 4>(q, J, max_n);
    } else if (max_c == 3) {
        launch_q8_mv_xe2_sk<3, 4>(q, J, max_n);
    } else if (max_c == 4) {
        launch_q8_mv_xe2_sk<4, 4>(q, J, max_n);
    } else {
        launch_q8_mv_xe2_sk<16, 4>(q, J, max_n);
    }
    return true;
}

namespace {

struct Q8GemmScratchEntry {
    sycl::device dev;
    int8_t* xq = nullptr;
    float* xd = nullptr;
    size_t xq_cap = 0;
    size_t xd_cap = 0;
};

struct Q8GemmScratchView {
    int8_t* xq;
    float* xd;
};

Q8GemmScratchView ensure_q8_gemm_scratch(sycl::queue& q, size_t need_xq, size_t need_xd) {
    static std::mutex mu;
    static std::vector<Q8GemmScratchEntry> entries;
    std::lock_guard<std::mutex> lk(mu);
    const sycl::device dev = q.get_device();
    Q8GemmScratchEntry* e = nullptr;
    for (auto& cur : entries) {
        if (cur.dev == dev) { e = &cur; break; }
    }
    if (e == nullptr) {
        entries.push_back(Q8GemmScratchEntry{dev, nullptr, nullptr, 0, 0});
        e = &entries.back();
    }
    if (need_xq > e->xq_cap) {
        if (e->xq != nullptr) sycl::free(e->xq, q);
        const size_t cap = ((need_xq + (1u << 20) - 1u) / (1u << 20)) * (1u << 20);
        e->xq = sycl::malloc_device<int8_t>(cap, q);
        e->xq_cap = cap;
    }
    if (need_xd > e->xd_cap) {
        if (e->xd != nullptr) sycl::free(e->xd, q);
        const size_t cap = ((need_xd + (1u << 18) - 1u) / (1u << 18)) * (1u << 18);
        e->xd = sycl::malloc_device<float>(cap, q);
        e->xd_cap = cap;
    }
    return {e->xq, e->xd};
}

void quantize_f16_to_q8_xe2(sycl::queue& q, const uint16_t* x16, int ldx, int rows, int rows_pad, int k,
                            int8_t* d_xq, float* d_xd) {
    const int nb = k >> 5;
    constexpr int kWg = 16;
    const int n_wg = (nb + kWg - 1) / kWg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(rows_pad), static_cast<size_t>(n_wg) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int r = static_cast<int>(it.get_group(0));
                const int blk = static_cast<int>(it.get_global_id(1));
                if (blk >= nb) return;
                if (r >= rows) {
                    es::block_store<int8_t, 32>(d_xq + static_cast<size_t>(r) * k + static_cast<size_t>(blk) * 32u,
                                                es::simd<int8_t, 32>(0));
                    d_xd[static_cast<size_t>(r) * nb + blk] = 0.0f;
                    return;
                }
                es::simd<uint16_t, 32> h16 =
                    es::block_load<uint16_t, 32>(x16 + static_cast<size_t>(r) * ldx + static_cast<size_t>(blk) * 32u);
                es::simd<float, 32> vf(h16.template bit_cast_view<sycl::half>());
                const float am = es::hmax<float>(es::abs(vf));
                const float sc = am * (1.0f / 127.0f);
                es::simd<int8_t, 32> q8(0);
                if (am > 0.0f) {
                    es::simd<int32_t, 32> qi = es::rnde<int32_t>(vf * (127.0f / am));
                    qi = es::max<int32_t>(qi, -127);
                    qi = es::min<int32_t>(qi, 127);
                    q8 = es::simd<int8_t, 32>(qi);
                }
                es::block_store<int8_t, 32>(d_xq + static_cast<size_t>(r) * k + static_cast<size_t>(blk) * 32u, q8);
                d_xd[static_cast<size_t>(r) * nb + blk] = sc;
            });
    });
}

// Native Xe2 INT8 XMX DPAS GEMM directly on Q8_0 weights (1 Q8_0 block = 32 elements = 1 INT8 dpas<8,8> K-step!).
// Tile: BM=64 x BN=128 x BK=64 (2 Q8_0 blocks/iter), 16 threads/WG (4x4, each thread computes 2x2 DPAS = 16x32).
template <bool AddBeta>
void launch_q8_gemm_xmx_s8(sycl::queue& q, const uint8_t* w, size_t ld, int k, int n,
                           const int8_t* d_xq, const float* d_xd, int rows, float* y, int ldy) {
    const int n_mt = (rows + 63) >> 6;
    const int n_nt = n >> 7;
    const int n_ch = k >> 6;
    const int nb = k >> 5;
    const int k_i32 = k >> 2;
    const size_t ld_u32 = ld >> 2;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w);
    const int32_t* xq_i32 = reinterpret_cast<const int32_t*>(d_xq);

    constexpr int kWgSize = 16;
    constexpr uint32_t kASlm = 0u;       // 2 * 64 * 32 B = 4096 B
    constexpr uint32_t kAdSlm = 4096u;   // 2 * 64 * 4 B  = 512 B
    constexpr uint32_t kBSlm = 4608u;    // 2 * 8 * 512 B = 8192 B
    constexpr uint32_t kBdSlm = 12800u;  // 2 * 128 * 4 B = 1024 B
    constexpr uint32_t kTotalSlm = 13824u;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_mt),
                                             static_cast<size_t>(n_nt) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int row0 = static_cast<int>(it.get_group(0)) * 64;
                const int col0 = static_cast<int>(it.get_group(1)) * 128;
                const int lid = static_cast<int>(it.get_local_id(1));
                const int tm = lid >> 2;
                const int tn = lid & 3;

                es::simd<float, 128> acc00(0.0f), acc01(0.0f), acc10(0.0f), acc11(0.0f);
                const es::simd<uint32_t, 8> p_offs(0u, 64u);

                for (int ch = 0; ch < n_ch; ++ch) {
                    // 1. Load 64 rows x 64 B of quantized activations into kASlm + scales into kAdSlm
                    es::simd<float, 4> ad0, ad1;
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r_loc = lid * 4 + ri;
                        const int r_glob = row0 + r_loc;
                        es::simd<int32_t, 16> a16 =
                            es::block_load<int32_t, 16>(xq_i32 + static_cast<size_t>(r_glob) * k_i32 + static_cast<size_t>(ch) * 16u);
                        es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>(r_loc * 32u),
                                                        a16.template select<8, 1>(0));
                        es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>((64 + r_loc) * 32u),
                                                        a16.template select<8, 1>(8));
                        const size_t xd_off = static_cast<size_t>(r_glob) * nb + static_cast<size_t>(ch) * 2u;
                        ad0[ri] = d_xd[xd_off];
                        ad1[ri] = d_xd[xd_off + 1u];
                    }
                    es::slm_block_store<float, 4>(kAdSlm + static_cast<uint32_t>(lid * 16u), ad0);
                    es::slm_block_store<float, 4>(kAdSlm + static_cast<uint32_t>(256u + lid * 16u), ad1);

                    // 2. Load 128 cols x 2 Q8_0 blocks (68 B each) and transpose into kBSlm for DPAS B layout
                    #pragma unroll
                    for (int ng = 0; ng < 8; ++ng) {
                        const int c_glob = col0 + ng * 16 + lid;
                        const uint32_t* wp = w_u32 + static_cast<size_t>(c_glob) * ld_u32 + static_cast<size_t>(ch) * 17u;
                        es::simd<uint32_t, 16> u16 = es::block_load<uint32_t, 16>(wp);
                        const uint32_t u_last = wp[16];

                        es::simd<uint16_t, 2> dh2;
                        dh2[0] = static_cast<uint16_t>(u16[0] & 0xFFFFu);
                        dh2[1] = static_cast<uint16_t>(u16[8] >> 16);
                        es::simd<float, 2> df2(dh2.template bit_cast_view<sycl::half>());
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kBdSlm + static_cast<uint32_t>((ng * 16 + lid) * 4u)),
                                                  es::simd<float, 1>(df2[0]));
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kBdSlm + static_cast<uint32_t>((128 + ng * 16 + lid) * 4u)),
                                                  es::simd<float, 1>(df2[1]));

                        es::simd<uint32_t, 8> w0 =
                            (u16.template select<8, 1>(0) >> 16) | (u16.template select<8, 1>(1) << 16);
                        es::simd<uint32_t, 8> w1;
                        w1.template select<7, 1>(0) = u16.template select<7, 1>(9);
                        w1[7] = u_last;

                        const uint32_t b0_base = kBSlm + static_cast<uint32_t>(ng * 512u + lid * 4u);
                        const uint32_t b1_base = kBSlm + static_cast<uint32_t>((8 + ng) * 512u + lid * 4u);
                        es::slm_scatter<uint32_t, 8>(p_offs + b0_base, w0);
                        es::slm_scatter<uint32_t, 8>(p_offs + b1_base, w1);
                    }
                    es::barrier();

                    // 3. 2 k-blocks x 2x2 INT8 XMX DPAS (8 DPAS per barrier, low-GRF single ci reuse)
                    #pragma unroll
                    for (int kb = 0; kb < 2; ++kb) {
                        const uint32_t a_off0 = kASlm + static_cast<uint32_t>((kb * 64 + tm * 16 + 0) * 32u);
                        const uint32_t a_off1 = kASlm + static_cast<uint32_t>((kb * 64 + tm * 16 + 8) * 32u);
                        es::simd<int32_t, 64> A0 = es::slm_block_load<int32_t, 64>(a_off0);
                        es::simd<int32_t, 64> A1 = es::slm_block_load<int32_t, 64>(a_off1);
                        es::simd<float, 16> ad16 =
                            es::slm_block_load<float, 16>(kAdSlm + static_cast<uint32_t>((kb * 64 + tm * 16) * 4u));

                        const uint32_t b_off0 = kBSlm + static_cast<uint32_t>((kb * 8 + tn * 2 + 0) * 512u);
                        const uint32_t b_off1 = kBSlm + static_cast<uint32_t>((kb * 8 + tn * 2 + 1) * 512u);
                        es::simd<int32_t, 128> B0, B1;
                        B0.template select<64, 1>(0) = es::slm_block_load<int32_t, 64>(b_off0);
                        B0.template select<64, 1>(64) = es::slm_block_load<int32_t, 64>(b_off0 + 256u);
                        B1.template select<64, 1>(0) = es::slm_block_load<int32_t, 64>(b_off1);
                        B1.template select<64, 1>(64) = es::slm_block_load<int32_t, 64>(b_off1 + 256u);
                        es::simd<float, 32> bd32 =
                            es::slm_block_load<float, 32>(kBdSlm + static_cast<uint32_t>((kb * 128 + tn * 32) * 4u));
                        es::simd<float, 16> bd0 = bd32.template select<16, 1>(0);
                        es::simd<float, 16> bd1 = bd32.template select<16, 1>(16);

                        const es::simd<int32_t, 128> z(0);
                        {
                            es::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                                                                  xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(z, B0, A0);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = ad16[r];
                                acc00.template select<16, 1>(r * 16) +=
                                    es::simd<float, 16>(ci.template select<16, 1>(r * 16)) * (bd0 * sr);
                            }
                        }
                        {
                            es::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                                                                  xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(z, B1, A0);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = ad16[r];
                                acc01.template select<16, 1>(r * 16) +=
                                    es::simd<float, 16>(ci.template select<16, 1>(r * 16)) * (bd1 * sr);
                            }
                        }
                        {
                            es::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                                                                  xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(z, B0, A1);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = ad16[r + 8];
                                acc10.template select<16, 1>(r * 16) +=
                                    es::simd<float, 16>(ci.template select<16, 1>(r * 16)) * (bd0 * sr);
                            }
                        }
                        {
                            es::simd<int32_t, 128> ci = xmx::dpas<8, 8, int32_t, int32_t, int32_t, int32_t,
                                                                  xmx::dpas_argument_type::s8, xmx::dpas_argument_type::s8>(z, B1, A1);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const float sr = ad16[r + 8];
                                acc11.template select<16, 1>(r * 16) +=
                                    es::simd<float, 16>(ci.template select<16, 1>(r * 16)) * (bd1 * sr);
                            }
                        }
                    }
                    es::barrier();
                }

                // 4. Store 16x32 FP32 output tile
                const int c_out = col0 + tn * 32;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rg0 = row0 + tm * 16 + r;
                    if (rg0 < rows) {
                        float* dst0 = y + static_cast<size_t>(rg0) * ldy + c_out;
                        es::simd<float, 16> v0 = acc00.template select<16, 1>(r * 16);
                        es::simd<float, 16> v1 = acc01.template select<16, 1>(r * 16);
                        if constexpr (AddBeta) {
                            v0 += es::block_load<float, 16>(dst0);
                            v1 += es::block_load<float, 16>(dst0 + 16);
                        }
                        es::block_store<float, 16>(dst0, v0);
                        es::block_store<float, 16>(dst0 + 16, v1);
                    }
                    const int rg1 = row0 + tm * 16 + 8 + r;
                    if (rg1 < rows) {
                        float* dst1 = y + static_cast<size_t>(rg1) * ldy + c_out;
                        es::simd<float, 16> v0 = acc10.template select<16, 1>(r * 16);
                        es::simd<float, 16> v1 = acc11.template select<16, 1>(r * 16);
                        if constexpr (AddBeta) {
                            v0 += es::block_load<float, 16>(dst1);
                            v1 += es::block_load<float, 16>(dst1 + 16);
                        }
                        es::block_store<float, 16>(dst1, v0);
                        es::block_store<float, 16>(dst1 + 16, v1);
                    }
                }
            });
    });
}

}  // namespace

bool q8_gemm_xmx_s8(const uint8_t* w, size_t ld, int k, int n,
                    const uint16_t* x16, int ldx, int rows,
                    float* y, int ldy, float beta, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_Q8_GEMM");
        return e != nullptr && std::atoi(e) != 0;
    }();
    if (!enabled || w == nullptr || x16 == nullptr || y == nullptr ||
        rows < 16 || k < 64 || (k & 63) != 0 || n < 128 || (n & 127) != 0 ||
        (ld & 3u) != 0 || (ldy & 3) != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(x16) & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(y) & 15u) != 0 ||
        (beta != 0.0f && beta != 1.0f)) {
        return false;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int rows_pad = (rows + 63) & ~63;
    const size_t need_xq = static_cast<size_t>(rows_pad) * static_cast<size_t>(k);
    const size_t need_xd = static_cast<size_t>(rows_pad) * static_cast<size_t>(k >> 5);
    Q8GemmScratchView sc = ensure_q8_gemm_scratch(q, need_xq, need_xd);
    quantize_f16_to_q8_xe2(q, x16, ldx, rows, rows_pad, k, sc.xq, sc.xd);
    if (beta == 0.0f) launch_q8_gemm_xmx_s8<false>(q, w, ld, k, n, sc.xq, sc.xd, rows, y, ldy);
    else launch_q8_gemm_xmx_s8<true>(q, w, ld, k, n, sc.xq, sc.xd, rows, y, ldy);
    return true;
}

struct HcMsnXe2 {
    const float* h;
    const float* fn;
    const uint16_t* fn16;
    const float* scale;
    const float* base;
    const float* lag_mix;
    const float* norm_w;
    float* mixes;
    unsigned* cnt;
    float* pre;
    float* post;
    float* comb;
    float* pre_copy;
    float* x;
    int8_t* q;
    float* qd;
    int dim, hc, n_mix, iters, T;
    float eps, hc_eps;
};

struct CombinePostXe2 {
    int n[16];
    int row[16][8];
    float w[16][8];
    int cpu[16];
};

// Native Xe2 ESIMD fused hc_mix + hc_split4 + hc_pre_norm4 + q8_quant (+ pre_copy) in ONE launch.
// Grid: (T, (n_mix + 1) * 32), WG: (1, 32):
//   - bi < n_mix (WGs 0..23): computes row bi of hc_mix; last completing WG runs hc_split4 in 1 thread via L2-coherent atomic
//   - bi == n_mix (WG 24): computes hc_pre_norm4 + optional IEEE-exact Q8_0 quantization in parallel
bool hc_msn_xe2(const HcMsnXe2& a, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_HC_MSN");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || a.hc != 4 || a.n_mix <= 0 || a.n_mix > 32 || a.T <= 0 || a.T > 16 ||
        a.dim <= 0 || (a.dim & 1023) != 0 || a.dim > 8192 ||
        (a.fn == nullptr && a.fn16 == nullptr) || a.cnt == nullptr) {
        return false;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    constexpr int kWgSize = 32;
    constexpr uint32_t kSlmBytes = 256u;  // 32 floats acc + 32 floats ss
    const int n_wg = a.n_mix + 1;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(a.T), static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kSlmBytes>();
                const int t = static_cast<int>(it.get_group(0));
                const int bi = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));
                const int dim = a.dim;
                const int hcdim = 4 * dim;
                const float* h_t = a.h + static_cast<size_t>(t) * hcdim;

                if (bi == a.n_mix) {
                    // WG n_mix: hc_pre_norm4 + inline Q8_0 quantization
                    const float* lmix = a.lag_mix + static_cast<size_t>(t) * 8u;
                    const float m0 = lmix[0], m1 = lmix[1], m2 = lmix[2], m3 = lmix[3];
                    const int n_u = dim >> 10;  // dim / 1024 (5 for dim=5120, <= 8)
                    es::simd<float, 32> rv[8];
                    es::simd<float, 32> ss_v(0.0f);
                    for (int u = 0; u < n_u; ++u) {
                        const int e0 = (u * 32 + lid) * 32;
                        es::simd<float, 32> v = es::block_load<float, 32>(h_t + e0) * m0;
                        v += es::block_load<float, 32>(h_t + dim + e0) * m1;
                        v += es::block_load<float, 32>(h_t + 2 * dim + e0) * m2;
                        v += es::block_load<float, 32>(h_t + 3 * dim + e0) * m3;
                        rv[u] = v;
                        ss_v += v * v;
                    }
                    es::simd<float, 16> s16 = ss_v.template select<16, 1>(0) + ss_v.template select<16, 1>(16);
                    es::simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
                    es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                    es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                    const float ss_loc = s2[0] + s2[1];
                    es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>(lid * 4u)),
                                              es::simd<float, 1>(ss_loc));
                    es::barrier();
                    es::simd<float, 32> all_ss = es::slm_block_load<float, 32>(0u);
                    es::simd<float, 16> t16 = all_ss.template select<16, 1>(0) + all_ss.template select<16, 1>(16);
                    es::simd<float, 8> t8 = t16.template select<8, 1>(0) + t16.template select<8, 1>(8);
                    es::simd<float, 4> t4 = t8.template select<4, 1>(0) + t8.template select<4, 1>(4);
                    es::simd<float, 2> t2 = t4.template select<2, 1>(0) + t4.template select<2, 1>(2);
                    const float inv = es::rsqrt(es::simd<float, 1>((t2[0] + t2[1]) / static_cast<float>(dim) + a.eps))[0];

                    const int nb = dim >> 5;
                    float* x_t = a.x + static_cast<size_t>(t) * dim;
                    int8_t* q_t = a.q != nullptr ? (a.q + static_cast<size_t>(t) * dim) : nullptr;
                    float* qd_t = a.qd != nullptr ? (a.qd + static_cast<size_t>(t) * nb) : nullptr;
                    for (int u = 0; u < n_u; ++u) {
                        const int blk = u * 32 + lid;
                        const int e0 = blk * 32;
                        es::simd<float, 32> vf = (a.norm_w != nullptr)
                                                     ? (rv[u] * inv * es::block_load<float, 32>(a.norm_w + e0))
                                                     : rv[u];
                        es::block_store<float, 32>(x_t + e0, vf);
                        if (q_t != nullptr) {
                            const float am = es::hmax<float>(es::abs(vf));
                            es::simd<float, 32> sc_v = es::div_ieee(es::simd<float, 32>(am), es::simd<float, 32>(127.0f));
                            es::simd<int8_t, 32> q8(0);
                            if (am > 0.0f) {
                                es::simd<int32_t, 32> qi = es::rnde<int32_t>(es::div_ieee(vf, sc_v));
                                qi = es::max<int32_t>(qi, -127);
                                qi = es::min<int32_t>(qi, 127);
                                q8 = es::simd<int8_t, 32>(qi);
                            }
                            es::block_store<int8_t, 32>(q_t + e0, q8);
                            qd_t[blk] = sc_v[0];
                        }
                    }
                    return;
                }

                // WGs 0..n_mix-1: hc_mix row bi
                const int n_chunks = hcdim >> 5;
                es::simd<float, 32> acc_v(0.0f), ss_v(0.0f);
                if (a.fn16 != nullptr) {
                    const uint16_t* w16_row = a.fn16 + static_cast<size_t>(bi) * hcdim;
                    for (int c = lid; c < n_chunks; c += kWgSize) {
                        es::simd<float, 32> hv = es::block_load<float, 32>(h_t + static_cast<size_t>(c) * 32u);
                        es::simd<uint16_t, 32> b16 = es::block_load<uint16_t, 32>(w16_row + static_cast<size_t>(c) * 32u);
                        es::simd<uint32_t, 32> u32 = es::simd<uint32_t, 32>(b16) << 16;
                        es::simd<float, 32> wv = u32.template bit_cast_view<float>();
                        acc_v += hv * wv;
                        ss_v += hv * hv;
                    }
                } else {
                    const float* w_row = a.fn + static_cast<size_t>(bi) * hcdim;
                    for (int c = lid; c < n_chunks; c += kWgSize) {
                        es::simd<float, 32> hv = es::block_load<float, 32>(h_t + static_cast<size_t>(c) * 32u);
                        es::simd<float, 32> wv = es::block_load<float, 32>(w_row + static_cast<size_t>(c) * 32u);
                        acc_v += hv * wv;
                        ss_v += hv * hv;
                    }
                }
                auto red32 = [](es::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
                    es::simd<float, 16> s16 = v.template select<16, 1>(0) + v.template select<16, 1>(16);
                    es::simd<float, 8> s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
                    es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                    es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                    return s2[0] + s2[1];
                };
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>(lid * 4u)),
                                          es::simd<float, 1>(red32(acc_v)));
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>(128u + lid * 4u)),
                                          es::simd<float, 1>(red32(ss_v)));
                es::barrier();

                if (lid == 0) {
                    const float tot_acc = red32(es::slm_block_load<float, 32>(0u));
                    const float tot_ss = red32(es::slm_block_load<float, 32>(128u));
                    const float mix_v = tot_acc * es::rsqrt(es::simd<float, 1>(tot_ss / static_cast<float>(hcdim) + a.eps))[0];
                    const es::properties props_wb{es::cache_hint_L1<es::cache_hint::uncached>,
                                                  es::cache_hint_L2<es::cache_hint::write_back>};
                    es::scatter<float, 1>(a.mixes, es::simd<uint32_t, 1>(static_cast<uint32_t>((t * 32 + bi) * 4u)),
                                          es::simd<float, 1>(mix_v), es::simd_mask<1>(1), props_wb);
                    es::fence<es::memory_kind::global, es::fence_flush_op::none, es::fence_scope::gpu>();
                    const es::simd<uint32_t, 1> cnt_off(static_cast<uint32_t>(t * 4u));
                    const es::simd<uint32_t, 1> prev =
                        es::atomic_update<es::atomic_op::inc>(a.cnt, cnt_off, es::simd_mask<1>(1));
                    if (prev[0] == static_cast<uint32_t>(a.n_mix - 1)) {
                        es::atomic_update<es::atomic_op::store>(a.cnt, cnt_off, es::simd<uint32_t, 1>(0u),
                                                                es::simd_mask<1>(1));
                        const es::properties props_rd{es::cache_hint_L1<es::cache_hint::uncached>,
                                                      es::cache_hint_L2<es::cache_hint::cached>};
                        es::simd<float, 32> mx = es::block_load<float, 32>(a.mixes + static_cast<size_t>(t) * 32u, props_rd);
                        const float sc0 = a.scale[0], sc1 = a.scale[1], sc2 = a.scale[2];
                        es::simd<float, 8> b08 = es::block_load<float, 8>(a.base);
                        es::simd<float, 16> b16 = es::block_load<float, 16>(a.base + 8);

                        es::simd<float, 4> pre4 =
                            1.0f / (1.0f + es::exp(-(mx.template select<4, 1>(0) * sc0 + b08.template select<4, 1>(0)))) +
                            a.hc_eps;
                        es::simd<float, 4> post4 =
                            2.0f / (1.0f + es::exp(-(mx.template select<4, 1>(4) * sc1 + b08.template select<4, 1>(4))));
                        es::block_store<float, 4>(a.pre + static_cast<size_t>(t) * 8u, pre4);
                        es::block_store<float, 4>(a.post + static_cast<size_t>(t) * 8u, post4);
                        if (a.pre_copy != nullptr) {
                            es::block_store<float, 4>(a.pre_copy + static_cast<size_t>(t) * 8u, pre4);
                            es::simd<uint32_t, 4> tail = es::block_load<uint32_t, 4>(
                                reinterpret_cast<const uint32_t*>(a.pre + static_cast<size_t>(t) * 8u + 4u));
                            es::block_store<uint32_t, 4>(
                                reinterpret_cast<uint32_t*>(a.pre_copy + static_cast<size_t>(t) * 8u + 4u), tail);
                        }

                        es::simd<float, 16> c = mx.template select<16, 1>(8) * sc2 + b16;
                        #pragma unroll
                        for (int r = 0; r < 4; ++r) {
                            es::simd<float, 4> row = c.template select<4, 1>(r * 4);
                            const float rm = es::hmax<float>(row);
                            row = es::exp(row - rm);
                            const float rs = row[0] + row[1] + row[2] + row[3];
                            c.template select<4, 1>(r * 4) = row / rs + a.hc_eps;
                        }
                        {
                            es::simd<float, 4> cs = c.template select<4, 1>(0) + c.template select<4, 1>(4) +
                                                    c.template select<4, 1>(8) + c.template select<4, 1>(12) + a.hc_eps;
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) c.template select<4, 1>(r * 4) /= cs;
                        }
                        for (int it_s = 1; it_s < a.iters; ++it_s) {
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) {
                                es::simd<float, 4> row = c.template select<4, 1>(r * 4);
                                const float rs = row[0] + row[1] + row[2] + row[3] + a.hc_eps;
                                c.template select<4, 1>(r * 4) = row / rs;
                            }
                            es::simd<float, 4> cs = c.template select<4, 1>(0) + c.template select<4, 1>(4) +
                                                    c.template select<4, 1>(8) + c.template select<4, 1>(12) + a.hc_eps;
                            #pragma unroll
                            for (int r = 0; r < 4; ++r) c.template select<4, 1>(r * 4) /= cs;
                        }
                        es::block_store<float, 16>(a.comb + static_cast<size_t>(t) * 64u, c);
                    }
                }
            });
    });
    return true;
}

// Native Xe2 ESIMD fused combine + hc_post (+ optional d.pre <- f_pre copy) in ONE launch.
bool combine_hc_post_xe2(const float* ed, const float* cpu, const float* sh, const CombinePostXe2& cm,
                         const float* res, const float* post, const float* comb,
                         const float* f_pre, float* d_pre, int dim, int T, float* out, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_COMB_POST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || dim <= 0 || (dim & 31) != 0 || T <= 0 || T > 16) return false;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const CombinePostXe2* d_cm = stage_host_jobs_xe2(q, &cm, 1);
    const int n_blks = dim >> 5;
    constexpr int kWg = 16;
    const int n_wg = (n_blks + kWg - 1) / kWg;
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T), static_cast<size_t>(n_wg) * kWg),
                              sycl::range<2>(1, kWg)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int t = static_cast<int>(it.get_group(0));
                const int blk = static_cast<int>(it.get_global_id(1));
                if (blk >= n_blks) return;
                const int e0 = blk * 32;

                es::simd<float, 32> y(0.0f);
                const int cnt = d_cm->n[t];
                for (int j = 0; j < cnt; ++j) {
                    const float wj = d_cm->w[t][j];
                    y += es::block_load<float, 32>(ed + static_cast<size_t>(d_cm->row[t][j]) * dim + e0) * wj;
                }
                if (cpu != nullptr && d_cm->cpu[t] != 0) {
                    y += es::block_load<float, 32>(cpu + static_cast<size_t>(t) * dim + e0);
                }
                if (sh != nullptr) {
                    y += es::block_load<float, 32>(sh + static_cast<size_t>(t) * dim + e0);
                }

                const float* rt = res + static_cast<size_t>(t) * 4u * dim + e0;
                es::simd<float, 32> h0 = es::block_load<float, 32>(rt);
                es::simd<float, 32> h1 = es::block_load<float, 32>(rt + dim);
                es::simd<float, 32> h2 = es::block_load<float, 32>(rt + 2 * dim);
                es::simd<float, 32> h3 = es::block_load<float, 32>(rt + 3 * dim);
                es::simd<float, 4> p4 = es::block_load<float, 4>(post + static_cast<size_t>(t) * 8u);
                es::simd<float, 16> c16 = es::block_load<float, 16>(comb + static_cast<size_t>(t) * 64u);
                float* ot = out + static_cast<size_t>(t) * 4u * dim + e0;

                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    const float pk = p4[k];
                    const float c0 = c16[0 * 4 + k], c1 = c16[1 * 4 + k], c2 = c16[2 * 4 + k], c3 = c16[3 * 4 + k];
                    es::simd<float, 32> ok = y * pk + h0 * c0 + h1 * c1 + h2 * c2 + h3 * c3;
                    es::block_store<float, 32>(ot + static_cast<size_t>(k) * dim, ok);
                }
                if (blk == 0 && d_pre != nullptr && f_pre != nullptr) {
                    es::simd<uint32_t, 8> p8 =
                        es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t*>(f_pre + static_cast<size_t>(t) * 8u));
                    es::block_store<uint32_t, 8>(reinterpret_cast<uint32_t*>(d_pre + static_cast<size_t>(t) * 8u), p8);
                }
            });
    });
    return true;
}

namespace {

struct DecAttnScratchEntry {
    sycl::device dev;
    float* part = nullptr;
    float* ml = nullptr;
    size_t cap = 0;
};

struct DecAttnScratchView {
    float* part;
    float* ml;
};

DecAttnScratchView ensure_dec_attn_scratch(sycl::queue& q, size_t need_blocks) {
    static std::mutex mu;
    static std::vector<DecAttnScratchEntry> entries;
    std::lock_guard<std::mutex> lk(mu);
    const sycl::device dev = q.get_device();
    DecAttnScratchEntry* e = nullptr;
    for (auto& cur : entries) {
        if (cur.dev == dev) { e = &cur; break; }
    }
    if (e == nullptr) {
        entries.push_back(DecAttnScratchEntry{dev, nullptr, nullptr, 0});
        e = &entries.back();
    }
    if (need_blocks > e->cap) {
        if (e->part != nullptr) { q.wait(); sycl::free(e->part, q); sycl::free(e->ml, q); }
        const size_t cap = std::max<size_t>(need_blocks, 4096u);
        e->part = sycl::malloc_device<float>(cap * 512u, q);
        e->ml = sycl::malloc_device<float>(cap * 2u, q);
        e->cap = cap;
    }
    return {e->part, e->ml};
}

struct DecAttnMeta {
    int win0[8];
    int nwin[8];
    int nsel[8];
};

}  // namespace

// Native Xe2 XMX BF16 Split-KV Decode sparse attention (d == 512, T == 1..5, heads % 16 == 0, FP4 ckv)
// + 16-thread/head ESIMD merge with folded o inverse RoPE + per-32 FP8-E4M3 rounding (zero barriers/SLM!).
bool sparse_attn_dec_xmx_bf16(const float* q, const uint16_t* win, const uint8_t* ckv,
                              const int* sel, int sel_stride,
                              const int* win0, const int* nwin, const int* nsel,
                              const float* sink, int heads, int T, float scale, float* out,
                              int fin_rd, int fin_pos, int fin_pos_step, const float* fin_freqs,
                              int fin_quant, bool* fin_done, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_XMX_ATTN_DEC");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || heads <= 0 || (heads & 15) != 0 || T <= 0 || T > 5) return false;
    if (fin_rd > 0 && ((fin_rd & 31) != 0 || fin_rd > 512 || fin_freqs == nullptr)) return false;

    int total_max = 0;
    DecAttnMeta meta{};
    for (int t = 0; t < T; ++t) {
        meta.win0[t] = win0[t];
        meta.nwin[t] = nwin[t];
        meta.nsel[t] = nsel[t];
        const int tot = nwin[t] + nsel[t];
        if (tot > total_max) total_max = tot;
    }
    if (total_max <= 0) return false;

    int nsplit = (total_max + 31) / 32;
    if (nsplit < 1) nsplit = 1;
    if (nsplit > 8) nsplit = 8;

    sycl::queue& q_sycl = ::maya::sycl_compat::queue_of(s);
    const DecAttnMeta* d_meta = stage_host_jobs_xe2(q_sycl, &meta, 1);
    const DecAttnScratchView sc = ensure_dec_attn_scratch(q_sycl, static_cast<size_t>(T) * heads * nsplit);
    float* d_part = sc.part;
    float* d_ml = sc.ml;

    const int n_hgrp = heads >> 4;  // 16 heads per WG
    constexpr int kWgSize = 16;
    constexpr uint32_t kKSlm = 0u;       // 16 * 512 * 2 B = 16384 B
    constexpr uint32_t kRedSlm = 16384u; // 2 * 8 * 128 * 4 B = 8192 B
    constexpr uint32_t kTotalSlm = 24576u;
    constexpr size_t kFp4RowBytes = 288u;

    q_sycl.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T) * n_hgrp,
                                             static_cast<size_t>(nsplit) * kWgSize),
                              sycl::range<2>(1, kWgSize)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int g0 = static_cast<int>(it.get_group(0));
                const int t = g0 / n_hgrp;
                const int h0 = (g0 % n_hgrp) * 16;
                const int sp = static_cast<int>(it.get_group(1));
                const int lid = static_cast<int>(it.get_local_id(1));

                const int w0 = d_meta->win0[t];
                const int n_win = d_meta->nwin[t];
                const int n_sel = d_meta->nsel[t];
                const int total = n_win + n_sel;
                const int chunk = (((total + nsplit - 1) / nsplit) + 15) & ~15;
                const int j_begin = sp * chunk;
                const int j_end = (j_begin + chunk < total) ? (j_begin + chunk) : total;

                if (j_begin >= total) {
                    const size_t bi = static_cast<size_t>(t * heads + h0 + lid) * nsplit + sp;
                    d_ml[bi * 2u + 0u] = -1e30f;
                    d_ml[bi * 2u + 1u] = 0.0f;
                    return;
                }

                const int* sl = sel ? (sel + static_cast<size_t>(t) * sel_stride) : nullptr;
                const int hh = lid & 1;   // 0..1 (owns 8 heads)
                const int sk = lid >> 1;  // 0..7 (owns 64 cols = 4 tiles of 16)

                es::simd<uint32_t, 64> Q_reg[4];
                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const float* qp = q + (static_cast<size_t>(t) * heads + h0 + hh * 8 + m) * 512u + sk * 64;
                    es::simd<float, 64> qf = es::block_load<float, 64>(qp);
                    es::simd<uint16_t, 64> qb = f32_to_bf16_vec<64>(qf);
                    es::simd<uint32_t, 32> q32 = qb.template bit_cast_view<uint32_t>();
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        Q_reg[cs].template select<8, 1>(m * 8) = q32.template select<8, 1>(cs * 8);
                    }
                }

                es::simd<float, 128> o_acc[4];
                #pragma unroll
                for (int c = 0; c < 4; ++c) o_acc[c] = 0.0f;

                float m_run = -1e30f;
                float den_run = 0.0f;

                for (int j0 = j_begin; j0 < j_end; j0 += 16) {
                    const int nt = (j_end - j0) < 16 ? (j_end - j0) : 16;
                    const uint32_t k_off = kKSlm + static_cast<uint32_t>(lid * 1024u);
                    if (lid < nt) {
                        const int j = j0 + lid;
                        if (j < n_win) {
                            const uint16_t* src = win + static_cast<size_t>(w0 + j) * 512u;
                            #pragma unroll
                            for (int c = 0; c < 512; c += 64) {
                                es::simd<uint16_t, 64> kv = es::block_load<uint16_t, 64>(src + c);
                                es::slm_block_store<uint16_t, 64>(k_off + static_cast<uint32_t>(c * 2u), kv);
                            }
                        } else {
                            const uint8_t* src = ckv + static_cast<size_t>(sl[j - n_win]) * kFp4RowBytes;
                            unpack_fp4_half_to_slm(src, k_off, 0);
                            unpack_fp4_half_to_slm(src, k_off + 512u, 1);
                        }
                    } else {
                        es::simd<uint16_t, 64> z(0u);
                        #pragma unroll
                        for (int c = 0; c < 512; c += 64) {
                            es::slm_block_store<uint16_t, 64>(k_off + static_cast<uint32_t>(c * 2u), z);
                        }
                    }
                    es::barrier();

                    es::simd<float, 128> acc_s(0.0f);
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        const uint32_t d_byte = static_cast<uint32_t>((sk * 64 + cs * 16) * 2);
                        es::simd<uint32_t, 128> B_u32;
                        #pragma unroll
                        for (int n = 0; n < 16; ++n) {
                            B_u32.template select<8, 16>(n) =
                                es::slm_block_load<uint32_t, 8>(kKSlm + static_cast<uint32_t>(n * 1024u) + d_byte);
                        }
                        acc_s = xmx::dpas<8, 8, float, float, uint32_t, uint32_t,
                                          xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(acc_s, B_u32, Q_reg[cs]);
                    }
                    const uint32_t red_off = kRedSlm + static_cast<uint32_t>((hh * 8 + sk) * 512u);
                    #pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        es::slm_block_store<float, 32>(red_off + static_cast<uint32_t>(m * 128u),
                                                       acc_s.template select<32, 1>(m * 32));
                    }
                    es::barrier();

                    {
                        const int my_hh = lid >> 3;
                        const int my_m = lid & 7;
                        const uint32_t base_off = kRedSlm + static_cast<uint32_t>(my_hh * 4096u + my_m * 64u);
                        es::simd<float, 16> sv = es::slm_block_load<float, 16>(base_off);
                        #pragma unroll
                        for (int s_i = 1; s_i < 8; ++s_i) {
                            sv += es::slm_block_load<float, 16>(base_off + static_cast<uint32_t>(s_i * 512u));
                        }
                        sv *= scale;
                        float m_tile = -1e30f;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            if (j < nt) { if (sv[j] > m_tile) m_tile = sv[j]; }
                            else sv[j] = -1e30f;
                        }
                        const float m_new = (m_tile > m_run) ? m_tile : m_run;
                        const float ts = es::exp(es::simd<float, 1>(m_run - m_new))[0];
                        es::simd<float, 16> pv = es::exp(sv - m_new);
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) if (j >= nt) pv[j] = 0.0f;
                        es::simd<float, 8> s8 = pv.template select<8, 1>(0) + pv.template select<8, 1>(8);
                        es::simd<float, 4> s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                        es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                        den_run = den_run * ts + (s2[0] + s2[1]);
                        m_run = m_new;
                        es::slm_block_store<uint16_t, 16>(base_off, f32_to_bf16_vec<16>(pv));
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(base_off + 32u), es::simd<float, 1>(ts));
                    }
                    es::barrier();

                    es::simd<uint32_t, 64> P_u32;
                    es::simd<float, 8> ts8;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const uint32_t p_off = kRedSlm + static_cast<uint32_t>(hh * 4096u + m * 64u);
                        P_u32.template select<8, 1>(m * 8) = es::slm_block_load<uint32_t, 8>(p_off);
                        ts8[m] = es::slm_gather<float, 1>(es::simd<uint32_t, 1>(p_off + 32u))[0];
                    }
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
                        for (int k2 = 0; k2 < 8; ++k2) {
                            es::simd<uint16_t, 16> r0 = es::slm_block_load<uint16_t, 16>(
                                kKSlm + static_cast<uint32_t>((k2 * 2 + 0) * 1024u) + d_byte);
                            es::simd<uint16_t, 16> r1 = es::slm_block_load<uint16_t, 16>(
                                kKSlm + static_cast<uint32_t>((k2 * 2 + 1) * 1024u) + d_byte);
                            V_u32.template select<16, 1>(k2 * 16) =
                                es::simd<uint32_t, 16>(r0) | (es::simd<uint32_t, 16>(r1) << 16);
                        }
                        o_acc[cs] = xmx::dpas<8, 8, float, float, uint32_t, uint32_t,
                                              xmx::dpas_argument_type::bf16, xmx::dpas_argument_type::bf16>(
                            o_acc[cs], V_u32, P_u32);
                    }
                    es::barrier();
                }

                #pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const size_t bi = static_cast<size_t>(t * heads + h0 + hh * 8 + m) * nsplit + sp;
                    float* dst = d_part + bi * 512u + sk * 64;
                    #pragma unroll
                    for (int cs = 0; cs < 4; ++cs) {
                        es::block_store<float, 16>(dst + cs * 16, o_acc[cs].template select<16, 1>(m * 16));
                    }
                }
                const size_t ml_i = static_cast<size_t>(t * heads + h0 + lid) * nsplit + sp;
                d_ml[ml_i * 2u + 0u] = m_run;
                d_ml[ml_i * 2u + 1u] = den_run;
            });
    });

    const bool do_fin = (fin_quant >= 0);
    q_sycl.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(T) * heads, 16u),
                              sycl::range<2>(1, 16u)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                const int th = static_cast<int>(it.get_group(0));
                const int t = th / heads;
                const int hd = th % heads;
                const int g = static_cast<int>(it.get_local_id(1));
                const int e0 = g * 32;
                const size_t base = static_cast<size_t>(th) * nsplit;

                const float sk_val = sink[hd];
                float M = sk_val;
                float ms[8], ls[8];
                for (int sp = 0; sp < nsplit; ++sp) {
                    ms[sp] = d_ml[(base + sp) * 2u + 0u];
                    ls[sp] = d_ml[(base + sp) * 2u + 1u];
                    if (ls[sp] > 0.0f && ms[sp] > M) M = ms[sp];
                }
                float den = es::exp(es::simd<float, 1>(sk_val - M))[0];
                es::simd<float, 32> acc(0.0f);
                for (int sp = 0; sp < nsplit; ++sp) {
                    if (ls[sp] > 0.0f) {
                        const float w = es::exp(es::simd<float, 1>(ms[sp] - M))[0];
                        den += ls[sp] * w;
                        acc += es::block_load<float, 32>(d_part + (base + sp) * 512u + e0) * w;
                    }
                }
                es::simd<float, 32> v = es::div_ieee(acc, es::simd<float, 32>(den));

                if (do_fin) {
                    if (fin_rd > 0 && e0 >= 512 - fin_rd) {
                        const int i0 = (e0 - (512 - fin_rd)) >> 1;
                        es::simd<float, 16> fr = es::block_load<float, 16>(fin_freqs + i0);
                        es::simd<float, 16> ang = fr * static_cast<float>(fin_pos + t * fin_pos_step);
                        es::simd<float, 16> cs = es::cos(ang);
                        es::simd<float, 16> sn = -es::sin(ang);
                        es::simd<float, 16> re = v.template select<16, 2>(0);
                        es::simd<float, 16> im = v.template select<16, 2>(1);
                        v.template select<16, 2>(0) = re * cs - im * sn;
                        v.template select<16, 2>(1) = im * cs + re * sn;
                    }
                    if (fin_quant == 1) {
                        const float am = es::hmax<float>(es::abs(v));
                        const float sc_f = pow2_ceil_f((am > 1e-4f ? am : 1e-4f) * (1.0f / 448.0f));
                        es::simd<float, 32> qv = es::div_ieee(v, es::simd<float, 32>(sc_f));
                        qv = es::min<float>(es::max<float>(qv, -448.0f), 448.0f);
                        v = e4m3_round_vec32(qv) * sc_f;
                    }
                }
                es::block_store<float, 32>(out + static_cast<size_t>(th) * 512u + e0, v);
            });
    });

    if (do_fin && fin_done != nullptr) *fin_done = true;
    return true;
}

// Native Xe2 ESIMD fused wo_b (Q8_0 GEMV) + 4-stream Attention hc_post for T == 1.
bool q8_mv_hc_post_xe2(const uint8_t* w, size_t ld, int k, int n, const float* x,
                       const float* res, const float* post, const float* comb, float* out, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_WO_HC_POST");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || w == nullptr || x == nullptr || k < 256 || (k & 255) != 0 || n <= 0 ||
        (ld & 3u) != 0 || (reinterpret_cast<uintptr_t>(w) & 3u) != 0) return false;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int nb = k >> 5;
    const Q8GemmScratchView sc = ensure_q8_gemm_scratch(q, static_cast<size_t>(k), static_cast<size_t>(nb));
    Q8QuantJobsXe2 qj{};
    qj.nj = 1;
    qj.j[0] = {x, static_cast<size_t>(k), sc.xq, sc.xd, k, 1};
    if (!q8_quant_jobs_xe2(qj, s)) return false;

    const int8_t* d_xq = sc.xq;
    const float* d_xd = sc.xd;
    constexpr int kWgSize = 32;
    constexpr int KS = 4;
    constexpr int kRowsPerWg = kWgSize / KS;  // 8 rows/WG
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kWgSize * 16);
    const int n_rgrp = (n + kRowsPerWg - 1) / kRowsPerWg;
    const int n_chunks = nb >> 3;
    const size_t ld_u32 = ld >> 2;

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_rgrp) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg_row0 = static_cast<int>(it.get_group(0)) * kRowsPerWg;
                const int lid = static_cast<int>(it.get_local_id(0));
                if (wg_row0 >= n) return;
                const int rg = lid / KS;
                const int sk = lid % KS;
                const int row = wg_row0 + rg;
                const bool valid = (row < n);
                const uint32_t* row_w = reinterpret_cast<const uint32_t*>(w) + static_cast<size_t>(row) * ld_u32;

                es::simd<float, 8> acc_v[1];
                acc_v[0] = 0.0f;
                if (valid) {
                    for (int ch = sk; ch < n_chunks; ch += KS) {
                        const uint32_t* wp = row_w + static_cast<size_t>(ch) * 68u;
                        es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(wp);
                        es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(wp + 64);
                        eval_8_q8_blocks<1>(u64, u4, d_xq, d_xd, ch * 8, k, nb, 1, acc_v);
                    }
                }
                es::simd<float, 4> part(0.0f);
                part[0] = reduce_sum_8(acc_v[0]);
                es::slm_block_store<float, 4>(static_cast<uint32_t>((rg * KS + sk) * 16), part);
                es::barrier();

                if (sk == 0 && valid) {
                    const uint32_t base_off = static_cast<uint32_t>((rg * KS) * 16);
                    float y = es::slm_block_load<float, 4>(base_off)[0];
                    #pragma unroll
                    for (int s_i = 1; s_i < KS; ++s_i) {
                        y += es::slm_block_load<float, 4>(base_off + static_cast<uint32_t>(s_i * 16))[0];
                    }
                    const float h0 = res[row];
                    const float h1 = res[n + row];
                    const float h2 = res[2 * n + row];
                    const float h3 = res[3 * n + row];
                    es::simd<float, 4> p4 = es::block_load<float, 4>(post);
                    es::simd<float, 16> c16 = es::block_load<float, 16>(comb);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        out[static_cast<size_t>(j) * n + row] =
                            y * p4[j] + h0 * c16[0 * 4 + j] + h1 * c16[1 * 4 + j] +
                            h2 * c16[2 * 4 + j] + h3 * c16[3 * 4 + j];
                    }
                }
            });
    });
    return true;
}

// Native Xe2 ESIMD fused shared_expert s1 + s3 (Q8_0) + clamped SwiGLU + IEEE Q8_0 quant for T == 1.
// KS = 2 split-K (64 threads/WG = 32 rows x 2 split-K = 1 Q8_0 block per WG, 4,608 threads on 2304 rows!).
bool q8_mv_gu_swiglu_q8_xe2(const uint8_t* w1, const uint8_t* w3, size_t ld, int k, int n,
                            const int8_t* xq, const float* xd, float lim,
                            int8_t* out_q, float* out_d, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_SYCL_SH_GU_Q8");
        return e == nullptr || std::atoi(e) != 0;
    }();
    if (!enabled || w1 == nullptr || w3 == nullptr || xq == nullptr || xd == nullptr ||
        k < 256 || (k & 255) != 0 || n <= 0 || (n & 31) != 0 || (ld & 3u) != 0 ||
        (reinterpret_cast<uintptr_t>(w1) & 3u) != 0 || (reinterpret_cast<uintptr_t>(w3) & 3u) != 0) return false;

    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int nb = k >> 5;
    const int n_chunks = nb >> 3;
    const size_t ld_u32 = ld >> 2;
    const int n_blks = n >> 5;
    constexpr int KS = 2;
    constexpr int kWgSize = 32 * KS;  // 64 threads/WG

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_blks) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM: [0..255] = g partial (2 x 32 floats), [256..511] = u partial (2 x 32 floats)
                es::slm_init<512u>();
                const int blk = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int r = lid & 31;
                const int sk = lid >> 5;
                const int row = blk * 32 + r;
                const uint32_t* rw1 = reinterpret_cast<const uint32_t*>(w1) + static_cast<size_t>(row) * ld_u32;
                const uint32_t* rw3 = reinterpret_cast<const uint32_t*>(w3) + static_cast<size_t>(row) * ld_u32;

                es::simd<float, 8> ag[1], au[1];
                ag[0] = 0.0f;
                au[0] = 0.0f;
                for (int ch = sk; ch < n_chunks; ch += KS) {
                    const uint32_t* p1 = rw1 + static_cast<size_t>(ch) * 68u;
                    es::simd<uint32_t, 64> g64 = es::block_load<uint32_t, 64>(p1);
                    es::simd<uint32_t, 4> g4 = es::block_load<uint32_t, 4>(p1 + 64);
                    eval_8_q8_blocks<1>(g64, g4, xq, xd, ch * 8, k, nb, 1, ag);
                }
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>((sk * 32 + r) * 4)),
                                          es::simd<float, 1>(reduce_sum_8(ag[0])));
                for (int ch = sk; ch < n_chunks; ch += KS) {
                    const uint32_t* p3 = rw3 + static_cast<size_t>(ch) * 68u;
                    es::simd<uint32_t, 64> u64 = es::block_load<uint32_t, 64>(p3);
                    es::simd<uint32_t, 4> u4 = es::block_load<uint32_t, 4>(p3 + 64);
                    eval_8_q8_blocks<1>(u64, u4, xq, xd, ch * 8, k, nb, 1, au);
                }
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(static_cast<uint32_t>(256u + (sk * 32 + r) * 4)),
                                          es::simd<float, 1>(reduce_sum_8(au[0])));
                es::barrier();

                if (lid == 0) {
                    es::simd<float, 32> gv = es::slm_block_load<float, 32>(0u) + es::slm_block_load<float, 32>(128u);
                    es::simd<float, 32> uv = es::slm_block_load<float, 32>(256u) + es::slm_block_load<float, 32>(384u);
                    if (lim > 0.0f) {
                        gv = es::min<float>(gv, lim);
                        uv = es::max<float>(es::min<float>(uv, lim), -lim);
                    }
                    es::simd<float, 32> vf = (gv / (1.0f + es::exp(-gv))) * uv;
                    const float am = es::hmax<float>(es::abs(vf));
                    es::simd<float, 32> sc_v = es::div_ieee(es::simd<float, 32>(am), es::simd<float, 32>(127.0f));
                    const float sc = sc_v[0];
                    es::simd<int8_t, 32> q8(0);
                    if (am > 0.0f) {
                        es::simd<int32_t, 32> qi = es::rnde<int32_t>(es::div_ieee(vf, sc_v));
                        qi = es::max<int32_t>(qi, -127);
                        qi = es::min<int32_t>(qi, 127);
                        q8 = es::simd<int8_t, 32>(qi);
                    }
                    es::block_store<int8_t, 32>(out_q + static_cast<size_t>(blk) * 32u, q8);
                    out_d[blk] = sc;
                }
            });
    });
    return true;
}

namespace {

namespace sycl_exp = sycl::ext::oneapi::experimental;

struct GraphKeyXe2 {
    const void* q_ptr;
    uint64_t k0, k1, k2;
    bool operator==(const GraphKeyXe2& o) const {
        return q_ptr == o.q_ptr && k0 == o.k0 && k1 == o.k1 && k2 == o.k2;
    }
};

struct GraphKeyHashXe2 {
    size_t operator()(const GraphKeyXe2& x) const {
        size_t h = std::hash<const void*>{}(x.q_ptr);
        h ^= std::hash<uint64_t>{}(x.k0) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(x.k1) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        h ^= std::hash<uint64_t>{}(x.k2) + 0x9e3779b97f4a7c15ULL + (h << 6) + (h >> 2);
        return h;
    }
};

struct GraphCacheStateXe2 {
    std::mutex mu;
    std::unordered_map<GraphKeyXe2, std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::executable>>,
                       GraphKeyHashXe2> execs;
    std::unordered_map<const void*, std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>> active;
};

GraphCacheStateXe2& graph_cache_xe2() {
    static GraphCacheStateXe2 st;
    return st;
}

bool sycl_graph_enabled_xe2() {
    static const bool on = [] {
        const char* e = std::getenv("DS4_SYCL_GRAPH");
        return e != nullptr && std::atoi(e) != 0;
    }();
    return on;
}

}  // namespace

bool graph_begin_or_replay_xe2(uint64_t k0, uint64_t k1, uint64_t k2, cudaStream_t s) {
    if (!sycl_graph_enabled_xe2()) return false;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    if (!q.get_device().has(sycl::aspect::ext_oneapi_limited_graph)) return false;
    const GraphKeyXe2 key{&q, k0, k1, k2};
    auto& st = graph_cache_xe2();
    {
        std::lock_guard<std::mutex> lk(st.mu);
        auto it = st.execs.find(key);
        if (it != st.execs.end()) {
            q.ext_oneapi_graph(*it->second);
            return true;
        }
        auto g = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>>(
            q.get_context(), q.get_device());
        g->begin_recording(q);
        st.active[&q] = std::move(g);
    }
    return false;
}

void graph_end_xe2(uint64_t k0, uint64_t k1, uint64_t k2, cudaStream_t s) {
    if (!sycl_graph_enabled_xe2()) return;
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const GraphKeyXe2 key{&q, k0, k1, k2};
    auto& st = graph_cache_xe2();
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::modifiable>> g;
    {
        std::lock_guard<std::mutex> lk(st.mu);
        auto it = st.active.find(&q);
        if (it == st.active.end()) return;
        g = std::move(it->second);
        st.active.erase(it);
    }
    g->end_recording(q);
    auto exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(g->finalize());
    q.ext_oneapi_graph(*exec);
    {
        std::lock_guard<std::mutex> lk(st.mu);
        st.execs[key] = std::move(exec);
    }
}

namespace {

// Pack 8 consecutive Q8_0 blocks (256 weights = 68 uint32_t = 272B) into one Q4_0_XE2 super-chunk
// (36 uint32_t = 144B):
//   [0..3]  : 8 fp16 scales (d_q4 = max_abs(blk) / 7.0f)
//   [4..35] : 8 blocks x 4 uint32_t (lo nibbles = w[0..15] + 8, hi nibbles = w[16..31] + 8)
// Used ONLY for DSpark draft-side lm_head (1.89x less VRAM read than Q8_0; target verify stays exact Q8_0).
void launch_pack_q8_to_q4_xe2(sycl::queue& q, const uint8_t* w_q8, size_t ld_q8, int k, int n,
                              uint8_t* w_q4, size_t ld_q4) {
    const int n_chunks = k >> 8;
    constexpr int kWgRow = 16;
    const int n_row_wg = (n + kWgRow - 1) / kWgRow;

    // One-time startup packing kernel: standard SYCL SIMT avoids ESIMD non-pow2 unaligned byte-view IGC issues,
    // and tiling rows by 16 keeps group_count_0 (vocab / 16 <= 10K) well within Level Zero's 65535 group limit.
    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>(static_cast<size_t>(n_row_wg) * kWgRow,
                                             static_cast<size_t>(n_chunks)),
                              sycl::range<2>(kWgRow, 1)),
            [=](sycl::nd_item<2> it) {
                const int row = static_cast<int>(it.get_global_id(0));
                const int ch = static_cast<int>(it.get_global_id(1));
                if (row >= n || ch >= n_chunks) return;

                const uint8_t* src_ch = w_q8 + static_cast<size_t>(row) * ld_q8 + static_cast<size_t>(ch) * 272u;
                uint8_t* dst_ch = w_q4 + static_cast<size_t>(row) * ld_q4 + static_cast<size_t>(ch) * 144u;
                sycl::half* dst_d = reinterpret_cast<sycl::half*>(dst_ch);
                uint8_t* dst_q = dst_ch + 16u;

                for (int b = 0; b < 8; ++b) {
                    const uint8_t* bp = src_ch + static_cast<size_t>(b) * 34u;
                    uint16_t dh_bits = static_cast<uint16_t>(bp[0]) | (static_cast<uint16_t>(bp[1]) << 8);
                    sycl::half dh_h;
                    __builtin_memcpy(&dh_h, &dh_bits, sizeof(dh_h));
                    const float sc8 = static_cast<float>(dh_h);

                    float vf[32];
                    float am = 0.0f;
                    for (int i = 0; i < 32; ++i) {
                        const float v = static_cast<float>(static_cast<int8_t>(bp[2 + i])) * sc8;
                        vf[i] = v;
                        const float av = sycl::fabs(v);
                        if (av > am) am = av;
                    }
                    uint8_t* qb = dst_q + static_cast<size_t>(b) * 16u;
                    if (am > 0.0f) {
                        dst_d[b] = static_cast<sycl::half>(am * (1.0f / 7.0f));
                        const float inv = 7.0f / am;
                        for (int i = 0; i < 16; ++i) {
                            int q0 = static_cast<int>(sycl::rint(vf[i] * inv));
                            int q1 = static_cast<int>(sycl::rint(vf[16 + i] * inv));
                            q0 = q0 < -8 ? -8 : (q0 > 7 ? 7 : q0);
                            q1 = q1 < -8 ? -8 : (q1 > 7 ? 7 : q1);
                            qb[i] = static_cast<uint8_t>(((q0 + 8) & 0x0f) | (((q1 + 8) & 0x0f) << 4));
                        }
                    } else {
                        dst_d[b] = static_cast<sycl::half>(0.0f);
                        for (int i = 0; i < 16; ++i) qb[i] = 0x88u;
                    }
                }
            });
    });
}

template <int NC>
void launch_q4_head_mv_xe2_ks1(sycl::queue& q, const uint8_t* w_q4, size_t ld_q4, int k, int n,
                               const int8_t* xq, const float* xd, int nc_in, float* y, size_t y_cs) {
    constexpr int kWgSize = 16;
    const int n_wg = (n + kWgSize - 1) / kWgSize;
    const int nb = k >> 5;
    const int n_chunks = nb >> 3;
    const size_t ld4_u32 = ld_q4 >> 2;
    const uint32_t* w_u32 = reinterpret_cast<const uint32_t*>(w_q4);

    q.submit([&](sycl::handler& h) {
        h.parallel_for(
            sycl::nd_range<1>(static_cast<size_t>(n_wg) * kWgSize, kWgSize),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int row = static_cast<int>(it.get_global_id(0));
                if (row >= n) return;
                const int nc = (nc_in < NC) ? nc_in : NC;
                const uint32_t* row_w = w_u32 + static_cast<size_t>(row) * ld4_u32;

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                for (int ch = 0; ch < n_chunks; ++ch) {
                    const uint32_t* wp = row_w + static_cast<size_t>(ch) * 36u;
                    es::simd<uint32_t, 4> d4 = es::block_load<uint32_t, 4>(wp);
                    es::simd<uint32_t, 32> p32 = es::block_load<uint32_t, 32>(wp + 4);
                    es::simd<float, 8> df(d4.template bit_cast_view<sycl::half>());

                    // Unpack lo/hi nibbles in 32-byte int8 chunks (matches proven 32B IGC-safe pattern)
                    auto sub8_8 = [](es::simd<uint32_t, 8> u) SYCL_ESIMD_FUNCTION -> es::simd<int32_t, 8> {
                        es::simd<int8_t, 32> s = u.template bit_cast_view<int8_t>() - static_cast<int8_t>(8);
                        return s.template bit_cast_view<int32_t>();
                    };
                    es::simd<int32_t, 16> w_lo0, w_hi0, w_lo1, w_hi1;
                    {
                        es::simd<uint32_t, 8> p0a = p32.template select<8, 1>(0);
                        es::simd<uint32_t, 8> p0b = p32.template select<8, 1>(8);
                        w_lo0.template select<8, 1>(0) = sub8_8(p0a & 0x0F0F0F0Fu);
                        w_lo0.template select<8, 1>(8) = sub8_8(p0b & 0x0F0F0F0Fu);
                        w_hi0.template select<8, 1>(0) = sub8_8((p0a >> 4) & 0x0F0F0F0Fu);
                        w_hi0.template select<8, 1>(8) = sub8_8((p0b >> 4) & 0x0F0F0F0Fu);
                    }
                    {
                        es::simd<uint32_t, 8> p1a = p32.template select<8, 1>(16);
                        es::simd<uint32_t, 8> p1b = p32.template select<8, 1>(24);
                        w_lo1.template select<8, 1>(0) = sub8_8(p1a & 0x0F0F0F0Fu);
                        w_lo1.template select<8, 1>(8) = sub8_8(p1b & 0x0F0F0F0Fu);
                        w_hi1.template select<8, 1>(0) = sub8_8((p1a >> 4) & 0x0F0F0F0Fu);
                        w_hi1.template select<8, 1>(8) = sub8_8((p1b >> 4) & 0x0F0F0F0Fu);
                    }

                    const int kb0 = ch * 8;
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < nc) {
                            const int32_t* xp = reinterpret_cast<const int32_t*>(
                                xq + static_cast<size_t>(c) * k + static_cast<size_t>(kb0) * 32u);
                            es::simd<int32_t, 32> xa = es::block_load<int32_t, 32>(xp);
                            es::simd<int32_t, 32> xb = es::block_load<int32_t, 32>(xp + 32);
                            es::simd<float, 8> xd8 = es::block_load<float, 8>(xd + static_cast<size_t>(c) * nb + kb0);

                            es::simd<int32_t, 16> x_lo0, x_hi0, x_lo1, x_hi1;
                            x_lo0.template select<4, 1>(0)  = xa.template select<4, 1>(0);
                            x_hi0.template select<4, 1>(0)  = xa.template select<4, 1>(4);
                            x_lo0.template select<4, 1>(4)  = xa.template select<4, 1>(8);
                            x_hi0.template select<4, 1>(4)  = xa.template select<4, 1>(12);
                            x_lo0.template select<4, 1>(8)  = xa.template select<4, 1>(16);
                            x_hi0.template select<4, 1>(8)  = xa.template select<4, 1>(20);
                            x_lo0.template select<4, 1>(12) = xa.template select<4, 1>(24);
                            x_hi0.template select<4, 1>(12) = xa.template select<4, 1>(28);
                            x_lo1.template select<4, 1>(0)  = xb.template select<4, 1>(0);
                            x_hi1.template select<4, 1>(0)  = xb.template select<4, 1>(4);
                            x_lo1.template select<4, 1>(4)  = xb.template select<4, 1>(8);
                            x_hi1.template select<4, 1>(4)  = xb.template select<4, 1>(12);
                            x_lo1.template select<4, 1>(8)  = xb.template select<4, 1>(16);
                            x_hi1.template select<4, 1>(8)  = xb.template select<4, 1>(20);
                            x_lo1.template select<4, 1>(12) = xb.template select<4, 1>(24);
                            x_hi1.template select<4, 1>(12) = xb.template select<4, 1>(28);
                            es::simd<int32_t, 16> dp0 = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                                es::simd<int32_t, 16>(0), w_lo0, x_lo0);
                            dp0 = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(dp0, w_hi0, x_hi0);
                            es::simd<int32_t, 16> dp1 = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                                es::simd<int32_t, 16>(0), w_lo1, x_lo1);
                            dp1 = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(dp1, w_hi1, x_hi1);

                            es::simd<int32_t, 8> blk_sum;
                            {
                                es::simd<int32_t, 8> s8 = dp0.template select<8, 2>(0) + dp0.template select<8, 2>(1);
                                blk_sum.template select<4, 1>(0) = s8.template select<4, 2>(0) + s8.template select<4, 2>(1);
                            }
                            {
                                es::simd<int32_t, 8> s8 = dp1.template select<8, 2>(0) + dp1.template select<8, 2>(1);
                                blk_sum.template select<4, 1>(4) = s8.template select<4, 2>(0) + s8.template select<4, 2>(1);
                            }
                            acc_v[c] += (df * xd8) * es::simd<float, 8>(blk_sum);
                        }
                    }
                }

                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < nc) {
                        y[static_cast<size_t>(c) * y_cs + row] = reduce_sum_8(acc_v[c]);
                    }
                }
            });
    });
}

}  // namespace

bool pack_q8_to_q4_xe2(const uint8_t* w_q8, size_t ld_q8, int k, int n, uint8_t* w_q4, size_t ld_q4, cudaStream_t s) {
    if (w_q8 == nullptr || w_q4 == nullptr || k < 256 || (k & 255) != 0 || n <= 0 ||
        (ld_q8 & 3u) != 0 || (ld_q4 & 3u) != 0 || ld_q4 < static_cast<size_t>(k >> 8) * 144u) {
        return false;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    launch_pack_q8_to_q4_xe2(q, w_q8, ld_q8, k, n, w_q4, ld_q4);
    return true;
}

bool q4_mv_head_xe2(const uint8_t* w_q4, size_t ld_q4, int k, int n, const float* x, int rows,
                    float* y, size_t y_cs, cudaStream_t s) {
    if (w_q4 == nullptr || x == nullptr || y == nullptr || k < 256 || (k & 255) != 0 ||
        n <= 0 || rows <= 0 || rows > 16 || (ld_q4 & 3u) != 0) {
        return false;
    }
    sycl::queue& q = ::maya::sycl_compat::queue_of(s);
    const int nb = k >> 5;
    Q8GemmScratchView sc = ensure_q8_gemm_scratch(q, static_cast<size_t>(rows) * k, static_cast<size_t>(rows) * nb);
    Q8QuantJobsXe2 qj{};
    qj.nj = 1;
    qj.j[0] = Q8QuantJobXe2{x, static_cast<size_t>(k), sc.xq, sc.xd, k, rows};
    if (!q8_quant_jobs_xe2(qj, s)) return false;

    if (rows == 1) launch_q4_head_mv_xe2_ks1<1>(q, w_q4, ld_q4, k, n, sc.xq, sc.xd, rows, y, y_cs);
    else if (rows == 2) launch_q4_head_mv_xe2_ks1<2>(q, w_q4, ld_q4, k, n, sc.xq, sc.xd, rows, y, y_cs);
    else if (rows <= 4) launch_q4_head_mv_xe2_ks1<4>(q, w_q4, ld_q4, k, n, sc.xq, sc.xd, rows, y, y_cs);
    else if (rows <= 8) launch_q4_head_mv_xe2_ks1<8>(q, w_q4, ld_q4, k, n, sc.xq, sc.xd, rows, y, y_cs);
    else launch_q4_head_mv_xe2_ks1<16>(q, w_q4, ld_q4, k, n, sc.xq, sc.xd, rows, y, y_cs);
    return true;
}

}  // namespace maya::ds4::xe2
