// Native Intel Xe2 ESIMD XMX FP16 DPAS kernels for NemoChonk-Nano Sparse-MQA prefill:
//   - DSA Lightning Indexer scores (Ih == 4, Id == 128, F16 idx_k_cache)
//   - Flash MQA Prefill (H <= 16, D == 256, Vd == 256, F16 KV, dense & top-k sparse)

#include "nc_sycl_mqa_xe2.h"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <cmath>
#include <cstdlib>
#include <functional>

namespace nc_sycl_mqa {

namespace es = sycl::ext::intel::esimd;

static ESIMD_INLINE float mqa_expf(float v) {
    return es::exp(es::simd<float, 1>(v))[0];
}

// 4-byte-aligned LSC block load + dequant of one 34-byte Q8_0 block (32 elements -> sycl::half[32]).
// Row stride is 136 B (Id=128) or 272 B (D=256), both multiples of 8 B:
//   even blk -> blk_ptr is 4B-aligned; odd blk -> blk_ptr + 2 is 4B-aligned.
static ESIMD_INLINE es::simd<sycl::half, 32> load_q8_blk32_as_half(const uint8_t * row_base, int blk) {
    const uint8_t * bp = row_base + (size_t) blk * 34u;
    if ((blk & 1) == 0) {
        es::simd<uint32_t, 8> w8 = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(bp));
        const uint16_t tail = *reinterpret_cast<const uint16_t *>(bp + 32);
        auto w16 = w8.template bit_cast_view<uint16_t>();
        const sycl::half dh = sycl::bit_cast<sycl::half>((uint16_t) w16[0]);
        es::simd<uint16_t, 16> q16;
        q16.template select<15, 1>(0) = w16.template select<15, 1>(1);
        q16[15] = tail;
        es::simd<int8_t, 32> q8 = q16.template bit_cast_view<int8_t>().read();
        return es::simd<sycl::half, 32>(q8) * dh;
    } else {
        const sycl::half dh = sycl::bit_cast<sycl::half>(*reinterpret_cast<const uint16_t *>(bp));
        es::simd<uint32_t, 8> w8 = es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(bp + 2));
        es::simd<int8_t, 32> q8 = w8.template bit_cast_view<int8_t>().read();
        return es::simd<sycl::half, 32>(q8) * dh;
    }
}

static ESIMD_INLINE es::simd<sycl::half, 16> load_q8_half16(const uint8_t * row_base, int blk, int half_idx) {
    es::simd<sycl::half, 32> v32 = load_q8_blk32_as_half(row_base, blk);
    return (half_idx == 0) ? v32.template select<16, 1>(0).read() : v32.template select<16, 1>(16).read();
}

static ESIMD_INLINE const uint8_t * resolve_kv_row(const uint8_t * vram_base, const uint8_t * ram_base,
                                                   int64_t kv_res, int64_t ring_lo, int gid, size_t row_bytes) {
    if (kv_res > 0 && ram_base != nullptr) {
        if ((int64_t) gid >= ring_lo) {
            return vram_base + (size_t) ((int64_t) gid % kv_res) * row_bytes;
        }
        return ram_base + (size_t) gid * row_bytes;
    }
    return vram_base + (size_t) gid * row_bytes;
}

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

template <int Mode>
static void launch_indexer_scores_xe2_impl(sycl::queue & q,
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
                            es::simd<sycl::half, 32> kv;
                            if constexpr (Mode == 2) {
                                kv = load_q8_blk32_as_half(idx_k_cache + (size_t) gn * 136u, blk);
                            } else {
                                kv = es::block_load<sycl::half, 32>(k_half + (size_t) gn * 128u + (size_t) k_off);
                            }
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

void launch_indexer_scores_xe2_f16(sycl::queue & q,
                                   const float * idx_q, const float * idx_w,
                                   const uint8_t * idx_k_cache, float * scores,
                                   int score_stride, int T, int n_vis_base) {
    launch_indexer_scores_xe2_impl<1>(q, idx_q, idx_w, idx_k_cache, scores, score_stride, T, n_vis_base);
}

void launch_indexer_scores_xe2_q8(sycl::queue & q,
                                  const float * idx_q, const float * idx_w,
                                  const uint8_t * idx_k_cache, float * scores,
                                  int score_stride, int T, int n_vis_base) {
    launch_indexer_scores_xe2_impl<2>(q, idx_q, idx_w, idx_k_cache, scores, score_stride, T, n_vis_base);
}

template <int Mode>
static void launch_mqa_flash_dense32_xe2_impl(sycl::queue & q,
                                              const float * q_in,
                                              const uint8_t * k_cache, const uint8_t * v_cache,
                                              float * out,
                                              int H, int T, float attn_scale, int n_vis_base) {
    const int n_q = T * H;
    const int n_wg = (n_q + 31) / 32;
    if (n_wg <= 0) return;
    const sycl::half * k_half = reinterpret_cast<const sycl::half *>(k_cache);
    const sycl::half * v_half = reinterpret_cast<const sycl::half *>(v_cache);

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) n_wg * 16u), sycl::range<1>(16u)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                constexpr uint32_t kQSlmOff  = 0u;      // 32 * 256 * 2 = 16384 B (Q in SLM, zero register spill!)
                constexpr uint32_t kKVSlmOff = 16384u;  // 8192 B (reused for K[4096B], S[8192B], and V[8192B])
                constexpr uint32_t kSSlmOff  = 16384u;  // 32 * 64 * 4 = 8192 B
                constexpr uint32_t kVSlmOff  = 16384u;  // 16 * 256 * 2 = 8192 B
                constexpr uint32_t kPSlmOff  = 24576u;  // 32 * 64 * 2 = 4096 B
                constexpr uint32_t kASlmOff  = 28672u;  // 32 * 4 = 128 B
                constexpr uint32_t kLSlmOff  = 28800u;  // 32 * 4 = 128 B
                es::slm_init<28928u>();

                const int wg   = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);
                const int q0   = wg * 32;
                const int q_last = (q0 + 31 < n_q) ? (q0 + 31) : (n_q - 1);
                const int max_n_vis = n_vis_base + (q_last / H);

                const int wi_m  = lid >> 2;  // 0..3 (8 query rows each for Q@K^T)
                const int wi_k  = lid & 3;   // 0..3 (16 key cols each for Q@K^T)
                const int wi_mo = lid >> 3;  // 0..1 (16 query rows each for P@V)
                const int wi_d  = lid & 7;   // 0..7 (32 output dims each for P@V)

                // Cooperative load of all 32 query rows [32, 256] into SLM as FP16 (2 rows/thread)
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int rr = lid * 2 + j;
                    const int gq = q0 + rr;
                    const uint32_t q_slm_row = kQSlmOff + (uint32_t) (rr * 256) * 2u;
                    if (gq < n_q) {
                        const float * qp = q_in + (size_t) gq * 256u;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            es::simd<float, 32> qf = es::block_load<float, 32>(qp + c * 32);
                            es::slm_block_store<sycl::half, 32>(q_slm_row + (uint32_t) (c * 32) * 2u, es::simd<sycl::half, 32>(qf));
                        }
                    } else {
                        es::simd<sycl::half, 32> z = 0;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            es::slm_block_store<sycl::half, 32>(q_slm_row + (uint32_t) (c * 32) * 2u, z);
                        }
                    }
                }
                es::barrier();

                int n_vis_qk[8];
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gq = q0 + wi_m * 8 + r;
                    n_vis_qk[r] = (gq < n_q) ? (n_vis_base + (gq / H)) : 0;
                }

                // Softmax state for this thread's 2 owned rows (lid*2, lid*2+1)
                float m_reg[2] = {-1e30f, -1e30f};
                float l_reg[2] = {0.0f, 0.0f};
                int n_vis_sm[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int gq = q0 + lid * 2 + j;
                    n_vis_sm[j] = (gq < n_q) ? (n_vis_base + (gq / H)) : 0;
                }

                // Output accumulators for 16 rows x 32 dims
                es::simd<float, 128> o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;

                const int kg = lid >> 1;      // 0..3 when lid < 8
                const int kt_sub = lid & 1;   // 0..1 when lid < 8
                const int v_d_off = wi_d * 32 + wi_mo * 16;

                for (int n_base = 0; n_base < max_n_vis; n_base += 64) {
                    const int tile_n = (max_n_vis - n_base < 64) ? (max_n_vis - n_base) : 64;

                    // 1. S = Q @ K^T ([32, 256] @ [256, 64]) streaming Q from SLM (4 GRFs instead of 64 GRFs!)
                    es::simd<float, 128> s_acc = 0.0f;
                    #pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        if (lid < 8) {
                            const int k_off = blk * 32 + kt_sub * 16;
                            const int kn0 = n_base + kg * 16;
                            es::simd<sycl::half, 256> k_nk = 0;
                            #pragma unroll
                            for (int r = 0; r < 16; ++r) {
                                const int gid = kn0 + r;
                                if (gid < max_n_vis) {
                                    if constexpr (Mode == 2) {
                                        k_nk.template select<16, 1>(r * 16) =
                                            load_q8_half16(k_cache + (size_t) gid * 272u, blk, kt_sub);
                                    } else {
                                        k_nk.template select<16, 1>(r * 16) =
                                            es::block_load<sycl::half, 16>(k_half + (size_t) gid * 256u + (size_t) k_off);
                                    }
                                }
                            }
                            es::simd<sycl::half, 256> k_vnni = pack_bt_vnni2_16x16(k_nk);
                            es::slm_block_store<sycl::half, 256>(
                                kKVSlmOff + (uint32_t) ((kg * 2 + kt_sub) * 256) * 2u, k_vnni);
                        }
                        es::barrier();

                        es::simd<sycl::half, 128> qa0, qa1;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            es::simd<sycl::half, 32> q32 = es::slm_block_load<sycl::half, 32>(
                                kQSlmOff + (uint32_t) ((wi_m * 8 + r) * 256 + blk * 32) * 2u);
                            qa0.template select<16, 1>(r * 16) = q32.template select<16, 1>(0);
                            qa1.template select<16, 1>(r * 16) = q32.template select<16, 1>(16);
                        }
                        auto b0 = es::slm_block_load<sycl::half, 256>(kKVSlmOff + (uint32_t) ((wi_k * 2 + 0) * 256) * 2u);
                        auto b1 = es::slm_block_load<sycl::half, 256>(kKVSlmOff + (uint32_t) ((wi_k * 2 + 1) * 256) * 2u);
                        s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, b0, qa0);
                        s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, b1, qa1);
                        es::barrier();
                    }

                    s_acc *= attn_scale;
                    const int col0 = wi_k * 16;
                    es::simd<int, 16> cidx(n_base + col0, 1);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        auto row = s_acc.template select<16, 1>(r * 16);
                        const int nv_r = n_vis_qk[r];
                        if (n_base + col0 + 16 > nv_r) {
                            es::simd_mask<16> oob = (cidx >= nv_r);
                            row.merge(-1e30f, oob);
                        }
                        es::slm_block_store<float, 16>(
                            kSSlmOff + (uint32_t) ((wi_m * 8 + r) * 64 + col0) * 4u, row);
                    }
                    es::barrier();

                    // 2. Online softmax: each of 16 threads owns only 2 rows
                    #pragma unroll
                    for (int j = 0; j < 2; ++j) {
                        const int rr = lid * 2 + j;
                        const int nv_r = n_vis_sm[j];
                        float a = 1.0f;
                        es::simd<sycl::half, 64> ph = 0;
                        if (n_base < nv_r) {
                            es::simd<float, 64> sv = es::slm_block_load<float, 64>(kSSlmOff + (uint32_t) (rr * 64) * 4u);
                            float m_tile = es::hmax<float>(sv);
                            float m_old  = m_reg[j];
                            float m_new  = (m_tile > m_old) ? m_tile : m_old;
                            a = (m_old > -1e29f) ? mqa_expf(m_old - m_new) : 0.0f;
                            m_reg[j] = m_new;
                            es::simd<float, 64> pv = es::exp(sv - m_new);
                            float s_tile = es::reduce<float>(pv, std::plus<>{});
                            l_reg[j] = l_reg[j] * a + s_tile;
                            ph = es::simd<sycl::half, 64>(pv);
                        }
                        es::slm_block_store<sycl::half, 64>(kPSlmOff + (uint32_t) (rr * 64) * 2u, ph);
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kASlmOff + (uint32_t) rr * 4u), es::simd<float, 1>(a));
                    }
                    es::barrier();

                    // 3. Rescale O accumulators and accumulate P @ V
                    es::simd<float, 16> a16 = es::slm_block_load<float, 16>(kASlmOff + (uint32_t) (wi_mo * 16) * 4u);
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const float a0 = a16[r];
                        const float a1 = a16[8 + r];
                        o00.template select<16, 1>(r * 16) *= a0;
                        o01.template select<16, 1>(r * 16) *= a0;
                        o10.template select<16, 1>(r * 16) *= a1;
                        o11.template select<16, 1>(r * 16) *= a1;
                    }

                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (sub * 16 >= tile_n) break;
                        const int vn0 = n_base + sub * 16;
                        // All 16 threads cooperatively load & pack V[vn0..vn0+15, 0..255]
                        es::simd<sycl::half, 256> v_tile = 0;
                        #pragma unroll
                        for (int k = 0; k < 16; ++k) {
                            const int gid = vn0 + k;
                            if (gid < max_n_vis) {
                                if constexpr (Mode == 2) {
                                    v_tile.template select<16, 1>(k * 16) =
                                        load_q8_half16(v_cache + (size_t) gid * 272u, wi_d, wi_mo);
                                } else {
                                    v_tile.template select<16, 1>(k * 16) =
                                        es::block_load<sycl::half, 16>(v_half + (size_t) gid * 256u + (size_t) v_d_off);
                                }
                            }
                        }
                        es::slm_block_store<sycl::half, 256>(
                            kVSlmOff + (uint32_t) ((wi_d * 2 + wi_mo) * 256) * 2u, pack_b_vnni2_16x16(v_tile));
                        es::barrier();

                        auto bv0 = es::slm_block_load<sycl::half, 256>(kVSlmOff + (uint32_t) ((wi_d * 2 + 0) * 256) * 2u);
                        auto bv1 = es::slm_block_load<sycl::half, 256>(kVSlmOff + (uint32_t) ((wi_d * 2 + 1) * 256) * 2u);

                        es::simd<sycl::half, 128> p0, p1;
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            p0.template select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                                kPSlmOff + (uint32_t) ((wi_mo * 16 + r) * 64 + sub * 16) * 2u);
                            p1.template select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                                kPSlmOff + (uint32_t) ((wi_mo * 16 + 8 + r) * 64 + sub * 16) * 2u);
                        }
                        o00 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o00, bv0, p0);
                        o01 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o01, bv1, p0);
                        o10 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o10, bv0, p1);
                        o11 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o11, bv1, p1);
                        es::barrier();
                    }
                }

                // 4. Normalize and store O
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int rr = lid * 2 + j;
                    es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kLSlmOff + (uint32_t) rr * 4u), es::simd<float, 1>(l_reg[j]));
                }
                es::barrier();
                es::simd<float, 16> l16 = es::slm_block_load<float, 16>(kLSlmOff + (uint32_t) (wi_mo * 16) * 4u);
                const int out_d0 = wi_d * 32;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gq0 = q0 + wi_mo * 16 + r;
                    if (gq0 < n_q) {
                        const float lv = l16[r];
                        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                        float * dst = out + (size_t) gq0 * 256u + (size_t) out_d0;
                        es::block_store<float, 16>(dst + 0,  o00.template select<16, 1>(r * 16) * inv_l);
                        es::block_store<float, 16>(dst + 16, o01.template select<16, 1>(r * 16) * inv_l);
                    }
                    const int gq1 = q0 + wi_mo * 16 + 8 + r;
                    if (gq1 < n_q) {
                        const float lv = l16[8 + r];
                        const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                        float * dst = out + (size_t) gq1 * 256u + (size_t) out_d0;
                        es::block_store<float, 16>(dst + 0,  o10.template select<16, 1>(r * 16) * inv_l);
                        es::block_store<float, 16>(dst + 16, o11.template select<16, 1>(r * 16) * inv_l);
                    }
                }
            });
    });
}

template <int Mode>
static void launch_mqa_flash_prefill_256_xe2_impl(sycl::queue & q,
                                                  const float * q_in,
                                                  const uint8_t * k_cache, const uint8_t * v_cache,
                                                  const int32_t * sel, float * out,
                                                  int H, int T, int topk, float attn_scale, int n_vis_base,
                                                  const uint8_t * k_ram, const uint8_t * v_ram,
                                                  int64_t kv_res, int64_t ring_lo) {
    if (T <= 0 || H <= 0 || H > 16) return;
    static const bool use_dense32 = []() {
        const char * e = std::getenv("MAYA_NC_MQA_DENSE32");
        return !(e && e[0] == '0');
    }();
    if (sel == nullptr && kv_res == 0 && use_dense32 && T * H >= 32) {
        launch_mqa_flash_dense32_xe2_impl<Mode>(q, q_in, k_cache, v_cache, out, H, T, attn_scale, n_vis_base);
        return;
    }
    constexpr size_t kRowBytes = (Mode == 2) ? 272u : 512u;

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
                                const uint8_t * row_p = resolve_kv_row(k_cache, k_ram, kv_res, ring_lo, gid, kRowBytes);
                                if constexpr (Mode == 2) {
                                    k_nk.template select<16, 1>(r * 16) = load_q8_half16(row_p, blk, kt_sub);
                                } else {
                                    k_nk.template select<16, 1>(r * 16) =
                                        es::block_load<sycl::half, 16>(reinterpret_cast<const sycl::half *>(row_p) + (size_t) k_off);
                                }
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
                                const uint8_t * row_p = resolve_kv_row(v_cache, v_ram, kv_res, ring_lo, gid, kRowBytes);
                                es::simd<sycl::half, 32> vv;
                                if constexpr (Mode == 2) {
                                    vv = load_q8_blk32_as_half(row_p, lid);
                                } else {
                                    vv = es::block_load<sycl::half, 32>(reinterpret_cast<const sycl::half *>(row_p) + (size_t) d_off);
                                }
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

void launch_mqa_flash_prefill_256_xe2_f16(sycl::queue & q,
                                          const float * q_in,
                                          const uint8_t * k_cache, const uint8_t * v_cache,
                                          const int32_t * sel, float * out,
                                          int H, int T, int topk, float attn_scale, int n_vis_base,
                                          const uint8_t * k_ram, const uint8_t * v_ram,
                                          int64_t kv_res, int64_t ring_lo) {
    launch_mqa_flash_prefill_256_xe2_impl<1>(q, q_in, k_cache, v_cache, sel, out, H, T, topk, attn_scale, n_vis_base,
                                             k_ram, v_ram, kv_res, ring_lo);
}

void launch_mqa_flash_prefill_256_xe2_q8(sycl::queue & q,
                                         const float * q_in,
                                         const uint8_t * k_cache, const uint8_t * v_cache,
                                         const int32_t * sel, float * out,
                                         int H, int T, int topk, float attn_scale, int n_vis_base,
                                         const uint8_t * k_ram, const uint8_t * v_ram,
                                         int64_t kv_res, int64_t ring_lo) {
    launch_mqa_flash_prefill_256_xe2_impl<2>(q, q_in, k_cache, v_cache, sel, out, H, T, topk, attn_scale, n_vis_base,
                                             k_ram, v_ram, kv_res, ring_lo);
}

}  // namespace nc_sycl_mqa
