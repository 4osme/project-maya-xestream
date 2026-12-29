// Native Intel Xe2 ESIMD XMX FP16 DPAS kernels for NemoChonk-Nano Sparse-MQA prefill:
//   - DSA Lightning Indexer scores (Ih == 4, Id == 128, F16 idx_k_cache)
//   - Flash MQA Prefill (H <= 16, D == 256, Vd == 256, F16 KV, dense & top-k sparse)

#include "nc_sycl_mqa_xe2.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cmath>
#include <functional>

namespace nc_sycl_mqa {

namespace es = sycl::ext::intel::esimd;

// Pack [K=16, N=16] row-major half into Xe2 XMX VNNI-2 layout [K/2=8, N=16, 2]
static ESIMD_INLINE es::simd<sycl::half, 256> pack_b_vnni2_16x16(es::simd<sycl::half, 256> row_maj) {
    es::simd<sycl::half, 256> out;
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) {
        auto r0 = row_maj.template select<16, 1>((2 * k2 + 0) * 16);
        auto r1 = row_maj.template select<16, 1>((2 * k2 + 1) * 16);
        auto dst = out.template select<32, 1>(k2 * 32);
        dst.template select<16, 2>(0) = r0;
        dst.template select<16, 2>(1) = r1;
    }
    return out;
}

// Transpose [N=16, K=16] row-major half -> VNNI-2 of [K=16, N=16] (B = M^T packed for dpas)
static ESIMD_INLINE es::simd<sycl::half, 256> pack_bt_vnni2_16x16(es::simd<sycl::half, 256> m_nk) {
    auto m_u32 = m_nk.template bit_cast_view<uint32_t>();
    es::simd<uint32_t, 128> out_u32;
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) {
        out_u32.template select<16, 1>(k2 * 16) = m_u32.template select<16, 8>(k2);
    }
    return out_u32.template bit_cast_view<sycl::half>().read();
}

void launch_indexer_scores_xe2_f16(sycl::queue & q,
                                   const float * idx_q, const float * idx_w,
                                   const uint8_t * idx_k_cache, float * scores,
                                   int score_stride, int T, int n_vis_base) {
    const int n_vis_mx = n_vis_base + T - 1;
    const int gx = (n_vis_mx + 63) / 64;
    const int gy = (T + 31) / 32;
    if (gx <= 0 || gy <= 0) return;

    const sycl::half * k_half = reinterpret_cast<const sycl::half *>(idx_k_cache);

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) gy, (size_t) gx * 16u),
                              sycl::range<2>(1u, 16u)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kQSlmBytes = 8u * 2u * 256u * 2u;
                constexpr uint32_t kWSlmOff   = kQSlmBytes;
                es::slm_init<kQSlmBytes + 512u>();

                const int ty   = (int) it.get_group(0);
                const int nx   = (int) it.get_group(1);
                const int lid  = (int) it.get_local_id(1);
                const int wi_n = lid & 7;
                const int wi_t = lid >> 3;

                const int t0   = ty * 32;
                const int n0   = nx * 64;
                const int m_t  = (T - t0 < 32) ? (T - t0) : 32;
                const int n_mx = n_vis_base + t0 + m_t - 1;
                if (n0 >= n_mx) return;

                {
                    const int w_base = lid * 8;
                    es::simd<float, 8> wv = 0.0f;
                    const int dt0 = w_base >> 2;
                    if (dt0 + 1 < m_t) {
                        wv = es::block_load<float, 8>(idx_w + (size_t) (t0 * 4 + w_base));
                    } else {
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            int idx = w_base + i;
                            if ((idx >> 2) < m_t) wv[i] = idx_w[(size_t) (t0 * 4 + idx)];
                        }
                    }
                    es::slm_block_store<float, 8>(kWSlmOff + (uint32_t) w_base * 4u, wv);
                }

                es::simd<float, 128> c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                const int q_rows = m_t * 4;

                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const int k_off = blk * 32;
                    {
                        const int grp = lid >> 1;
                        const int kt  = lid & 1;
                        es::simd<sycl::half, 256> q_nk = 0;
                        #pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            const int qr = grp * 16 + r;
                            if (qr < q_rows) {
                                es::simd<float, 16> qf = es::block_load<float, 16>(
                                    idx_q + (size_t) (t0 * 4 + qr) * 128u + (size_t) (k_off + kt * 16));
                                q_nk.template select<16, 1>(r * 16) = es::simd<sycl::half, 16>(qf);
                            }
                        }
                        es::simd<sycl::half, 256> q_vnni = pack_bt_vnni2_16x16(q_nk);
                        es::slm_block_store<sycl::half, 256>(
                            (uint32_t) ((grp * 2 + kt) * 256) * 2u, q_vnni);
                    }
                    es::barrier();

                    const int kn0 = n0 + wi_n * 8;
                    es::simd<sycl::half, 128> a0 = 0, a1 = 0;
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        const int gn = kn0 + m;
                        if (gn < n_mx) {
                            es::simd<sycl::half, 32> kv = es::block_load<sycl::half, 32>(
                                k_half + (size_t) gn * 128u + (size_t) k_off);
                            a0.template select<16, 1>(m * 16) = kv.template select<16, 1>(0);
                            a1.template select<16, 1>(m * 16) = kv.template select<16, 1>(16);
                        }
                    }

                    const int gbase = wi_t * 4;
                    {
                        auto b0 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 0) * 2 + 0) * 256) * 2u);
                        auto b1 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 1) * 2 + 0) * 256) * 2u);
                        auto b2 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 2) * 2 + 0) * 256) * 2u);
                        auto b3 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 3) * 2 + 0) * 256) * 2u);
                        c0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, b0, a0);
                        c1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, b1, a0);
                        c2 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c2, b2, a0);
                        c3 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c3, b3, a0);
                    }
                    {
                        auto b0 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 0) * 2 + 1) * 256) * 2u);
                        auto b1 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 1) * 2 + 1) * 256) * 2u);
                        auto b2 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 2) * 2 + 1) * 256) * 2u);
                        auto b3 = es::slm_block_load<sycl::half, 256>((uint32_t) (((gbase + 3) * 2 + 1) * 256) * 2u);
                        c0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, b0, a1);
                        c1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, b1, a1);
                        c2 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c2, b2, a1);
                        c3 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c3, b3, a1);
                    }
                    es::barrier();
                }

                const int kn0 = n0 + wi_n * 8;
                auto emit_group = [&](es::simd<float, 128> cg, int grp_idx) SYCL_ESIMD_FUNCTION {
                    const int dt_base = (wi_t * 4 + grp_idx) * 4;
                    es::simd<float, 16> w16 = es::slm_block_load<float, 16>(kWSlmOff + (uint32_t) (dt_base * 4) * 4u);
                    es::simd<float, 128> pos = es::max<float>(cg, 0.0f);
                    #pragma unroll
                    for (int lt = 0; lt < 4; ++lt) {
                        const int dt = dt_base + lt;
                        if (dt >= m_t) break;
                        const int tok = t0 + dt;
                        const int n_vis_t = n_vis_base + tok;
                        if (kn0 >= n_vis_t) continue;
                        es::simd<float, 8> h0 = pos.template select<8, 16>(lt * 4 + 0);
                        es::simd<float, 8> h1 = pos.template select<8, 16>(lt * 4 + 1);
                        es::simd<float, 8> h2 = pos.template select<8, 16>(lt * 4 + 2);
                        es::simd<float, 8> h3 = pos.template select<8, 16>(lt * 4 + 3);
                        float wf0 = (float) w16[lt * 4 + 0];
                        float wf1 = (float) w16[lt * 4 + 1];
                        float wf2 = (float) w16[lt * 4 + 2];
                        float wf3 = (float) w16[lt * 4 + 3];
                        es::simd<float, 8> sc = h0 * wf0 + h1 * wf1 + h2 * wf2 + h3 * wf3;
                        float * dst = scores + (size_t) tok * (size_t) score_stride + (size_t) kn0;
                        if (kn0 + 8 <= n_vis_t) {
                            es::block_store<float, 8>(dst, sc);
                        } else {
                            #pragma unroll
                            for (int m = 0; m < 8; ++m) {
                                if (kn0 + m < n_vis_t) dst[m] = sc[m];
                            }
                        }
                    }
                };
                emit_group(c0, 0);
                emit_group(c1, 1);
                emit_group(c2, 2);
                emit_group(c3, 3);
            });
    });
}

void launch_mqa_flash_prefill_256_xe2_f16(sycl::queue & q,
                                          const float * q_in,
                                          const uint8_t * k_cache, const uint8_t * v_cache,
                                          const int32_t * sel, float * out,
                                          int H, int T, int topk, float attn_scale, int n_vis_base) {
    if (T <= 0 || H <= 0 || H > 16) return;
    const sycl::half * k_half = reinterpret_cast<const sycl::half *>(k_cache);
    const sycl::half * v_half = reinterpret_cast<const sycl::half *>(v_cache);

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * 8u), sycl::range<1>(8u)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kKSlmOff   = 0u;
                constexpr uint32_t kSSlmOff   = 4096u;
                constexpr uint32_t kIdxSlmOff = 8192u;
                es::slm_init<8192u + 256u>();

                const int tok  = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int wi_k = lid & 3;
                const int wi_h = lid >> 2;

                const int n_vis = (sel != nullptr) ? topk : (n_vis_base + tok);
                const int32_t * sel_row = (sel != nullptr) ? (sel + (size_t) tok * (size_t) topk) : nullptr;

                es::simd<sycl::half, 128> q_reg[16];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int hh = wi_h * 8 + r;
                    if (hh < H) {
                        const float * qp = q_in + ((size_t) tok * (size_t) H + (size_t) hh) * 256u;
                        #pragma unroll
                        for (int kt = 0; kt < 16; ++kt) {
                            es::simd<float, 16> qf = es::block_load<float, 16>(qp + kt * 16);
                            q_reg[kt].template select<16, 1>(r * 16) = es::simd<sycl::half, 16>(qf);
                        }
                    } else {
                        #pragma unroll
                        for (int kt = 0; kt < 16; ++kt) {
                            q_reg[kt].template select<16, 1>(r * 16) = 0;
                        }
                    }
                }

                es::simd<float, 128> o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;
                es::simd<float, 16> m_vec = -1e30f;
                es::simd<float, 16> l_vec = 0.0f;

                const int d_off = lid * 32;

                for (int n_base = 0; n_base < n_vis; n_base += 64) {
                    const int tile_n = (n_vis - n_base < 64) ? (n_vis - n_base) : 64;

                    {
                        es::simd<int32_t, 8> iv;
                        const int j0 = lid * 8;
                        if (sel_row != nullptr) {
                            if (j0 + 8 <= tile_n) {
                                iv = es::block_load<int32_t, 8>(sel_row + n_base + j0);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) {
                                    iv[i] = (j0 + i < tile_n) ? sel_row[n_base + j0 + i] : -1;
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 8; ++i) {
                                iv[i] = (j0 + i < tile_n) ? (n_base + j0 + i) : -1;
                            }
                        }
                        es::slm_block_store<int32_t, 8>(kIdxSlmOff + (uint32_t) j0 * 4u, iv);
                    }
                    es::barrier();

                    es::simd<float, 128> s_acc = 0.0f;
                    const int kg = lid >> 1;
                    const int kt_sub = lid & 1;
                    es::simd<int32_t, 16> k_ids = es::slm_block_load<int32_t, 16>(kIdxSlmOff + (uint32_t) (kg * 16) * 4u);

                    #pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        const int k_off = blk * 32 + kt_sub * 16;
                        es::simd<sycl::half, 256> k_nk = 0;
                        #pragma unroll
                        for (int r = 0; r < 16; ++r) {
                            const int gid = k_ids[r];
                            if (gid >= 0) {
                                k_nk.template select<16, 1>(r * 16) =
                                    es::block_load<sycl::half, 16>(k_half + (size_t) gid * 256u + (size_t) k_off);
                            }
                        }
                        es::simd<sycl::half, 256> k_vnni = pack_bt_vnni2_16x16(k_nk);
                        es::slm_block_store<sycl::half, 256>(
                            kKSlmOff + (uint32_t) ((kg * 2 + kt_sub) * 256) * 2u, k_vnni);
                        es::barrier();

                        auto b0 = es::slm_block_load<sycl::half, 256>(kKSlmOff + (uint32_t) ((wi_k * 2 + 0) * 256) * 2u);
                        auto b1 = es::slm_block_load<sycl::half, 256>(kKSlmOff + (uint32_t) ((wi_k * 2 + 1) * 256) * 2u);
                        s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, b0, q_reg[blk * 2 + 0]);
                        s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, b1, q_reg[blk * 2 + 1]);
                        es::barrier();
                    }

                    s_acc *= attn_scale;
                    const int col0 = wi_k * 16;
                    if (col0 + 16 > tile_n) {
                        es::simd<int, 16> cidx(col0, 1);
                        es::simd_mask<16> oob = (cidx >= tile_n);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            auto row = s_acc.template select<16, 1>(r * 16);
                            row.merge(-1e30f, oob);
                        }
                    }
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int hh = wi_h * 8 + r;
                        es::slm_block_store<float, 16>(
                            kSSlmOff + (uint32_t) (hh * 64 + col0) * 4u,
                            s_acc.template select<16, 1>(r * 16));
                    }
                    es::barrier();

                    es::simd<sycl::half, 128> p0[4], p1[4];
                    es::simd<float, 16> alpha;

                    #pragma unroll
                    for (int hh = 0; hh < 16; ++hh) {
                        es::simd<float, 64> sv = es::slm_block_load<float, 64>(kSSlmOff + (uint32_t) (hh * 64) * 4u);
                        float m_tile = es::hmax<float>(sv);
                        float m_old  = m_vec[hh];
                        float m_new  = (m_tile > m_old) ? m_tile : m_old;
                        float a      = (m_old > -1e29f) ? std::exp(m_old - m_new) : 0.0f;
                        m_vec[hh] = m_new;
                        alpha[hh] = a;

                        es::simd<float, 64> pv = es::exp(sv - m_new);
                        float s_tile = es::reduce<float>(pv, std::plus<>{});
                        l_vec[hh] = l_vec[hh] * a + s_tile;

                        es::simd<sycl::half, 64> ph = es::simd<sycl::half, 64>(pv);
                        if (hh < 8) {
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                p0[sub].template select<16, 1>(hh * 16) = ph.template select<16, 1>(sub * 16);
                            }
                        } else {
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                p1[sub].template select<16, 1>((hh - 8) * 16) = ph.template select<16, 1>(sub * 16);
                            }
                        }
                    }

                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        float a0 = alpha[r];
                        float a1 = alpha[8 + r];
                        o00.template select<16, 1>(r * 16) *= a0;
                        o01.template select<16, 1>(r * 16) *= a0;
                        o10.template select<16, 1>(r * 16) *= a1;
                        o11.template select<16, 1>(r * 16) *= a1;
                    }

                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (sub * 16 >= tile_n) break;
                        es::simd<int32_t, 16> v_ids = es::slm_block_load<int32_t, 16>(kIdxSlmOff + (uint32_t) (sub * 16) * 4u);
                        es::simd<sycl::half, 256> v_lo = 0, v_hi = 0;
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            const int gid = v_ids[k];
                            if (gid >= 0) {
                                es::simd<sycl::half, 32> vv = es::block_load<sycl::half, 32>(
                                    v_half + (size_t) gid * 256u + (size_t) d_off);
                                v_lo.template select<16, 1>(k * 16) = vv.template select<16, 1>(0);
                                v_hi.template select<16, 1>(k * 16) = vv.template select<16, 1>(16);
                            }
                        }
                        auto bv0 = pack_b_vnni2_16x16(v_lo);
                        auto bv1 = pack_b_vnni2_16x16(v_hi);
                        o00 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o00, bv0, p0[sub]);
                        o01 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o01, bv1, p0[sub]);
                        o10 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o10, bv0, p1[sub]);
                        o11 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o11, bv1, p1[sub]);
                    }
                    es::barrier();
                }

                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    if (r < H) {
                        float lv = (float) l_vec[r];
                        float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                        float * dst = out + ((size_t) tok * (size_t) H + (size_t) r) * 256u + (size_t) d_off;
                        es::block_store<float, 16>(dst + 0,  o00.template select<16, 1>(r * 16) * inv_l);
                        es::block_store<float, 16>(dst + 16, o01.template select<16, 1>(r * 16) * inv_l);
                    }
                    if (8 + r < H) {
                        float lv = (float) l_vec[8 + r];
                        float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                        float * dst = out + ((size_t) tok * (size_t) H + (size_t) (8 + r)) * 256u + (size_t) d_off;
                        es::block_store<float, 16>(dst + 0,  o10.template select<16, 1>(r * 16) * inv_l);
                        es::block_store<float, 16>(dst + 16, o11.template select<16, 1>(r * 16) * inv_l);
                    }
                }
            });
    });
}

}  // namespace nc_sycl_mqa
