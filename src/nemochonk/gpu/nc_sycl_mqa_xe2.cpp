// Native Intel Xe2 ESIMD XMX FP16 DPAS kernels for NemoChonk-Nano Sparse-MQA prefill:
//   - DSA Lightning Indexer scores (Ih == 4, Id == 128, F16 & Q8_0 idx_k_cache, M=32/64/128 + SLM K reuse)
//   - DSA Indexer Top-K (2-pass 128B LSC ESIMD radix + in-SLM exact candidate refinement)
//   - Flash MQA Prefill (H <= 16, D == 256, Vd == 256, F16 & Q8_0 KV, dense32 & low-GRF SLM-Q sparse)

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

// Order-preserving float32 -> uint32_t (exact match to nc_float_to_ord in nc_gpu_backend.cu)
static ESIMD_INLINE es::simd<uint32_t, 32> float_to_ord_32(es::simd<float, 32> f) {
    es::simd<uint32_t, 32> u = f.template bit_cast_view<uint32_t>().read();
    es::simd<uint32_t, 32> abs_u = u & 0x7fffffffu;
    es::simd_mask<32> is_nan  = (abs_u > 0x7f800000u);
    es::simd_mask<32> is_zero = (abs_u == 0u);
    es::simd_mask<32> is_neg  = ((u & 0x80000000u) != 0u);
    es::simd<uint32_t, 32> ord = u | 0x80000000u;
    ord.merge(~u, is_neg);
    ord.merge(0x80000000u, is_zero);
    ord.merge(0u, is_nan);
    return ord;
}

// Order-preserving scalar float32 -> uint32_t (exact match to float_to_ord_32)
static ESIMD_INLINE uint32_t float_to_ord_scalar(float f) {
    const uint32_t u = sycl::bit_cast<uint32_t>(f);
    const uint32_t abs_u = u & 0x7fffffffu;
    if (abs_u > 0x7f800000u) return 0u;
    if (abs_u == 0u) return 0x80000000u;
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// Inverse of float_to_ord_32 for a single non-NaN ordered uint32_t -> float
static ESIMD_INLINE float ord_to_float(uint32_t ord) {
    if (ord == 0x80000000u) return 0.0f;
    const uint32_t u = (ord & 0x80000000u) ? (ord & 0x7fffffffu) : ~ord;
    return sycl::bit_cast<float>(u);
}

// =============================================================================
// 1. DSA Lightning Indexer Scores (Persistent-Q in 32KB SLM + All-4-blk K in 16KB SLM)
//    Loads & VNNI-packs idx_q ONCE per up to 1,024 keys (16x less idx_q traffic),
//    loads all 128 dims of 64 idx_k rows into SLM once per tile, then executes
//    32 back-to-back XMX DPAS with ZERO inner barriers!
// =============================================================================
template <int Mode>
static void launch_indexer_scores_xe2_persistent(sycl::queue & q,
                                                 const float * idx_q, const float * idx_w,
                                                 const uint8_t * idx_k_cache, float * scores,
                                                 int score_stride, int T, int n_vis_base) {
    const int n_vis_mx = n_vis_base + T - 1;
    if (n_vis_mx <= 0 || T <= 0) return;

    const int tiles_per_wg = (n_vis_mx <= 8192) ? 4 : ((n_vis_mx <= 32768) ? 8 : 16);
    const int keys_per_wg  = tiles_per_wg * 64;
    const int gx = (n_vis_mx + keys_per_wg - 1) / keys_per_wg;
    const int gy = (T + 31) / 32;

    const sycl::half * k_half = reinterpret_cast<const sycl::half *>(idx_k_cache);

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<2>(sycl::range<2>((size_t) gy, (size_t) gx * 16u),
                              sycl::range<2>(1u, 16u)),
            [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                // SLM layout (49,664 B = 48.5 KB < 64 KB):
                //   0..32767     : Q VNNI-2 [4 blk * 16 tiles * 256 half] (32768 B)
                //   32768..49151 : K [4 blk * 64 keys * 32 half]          (16384 B)
                //   49152..49663 : W [32 tok * 4 head] float              (512 B)
                constexpr uint32_t kQSlmOff  = 0u;
                constexpr uint32_t kKSlmOff  = 32768u;
                constexpr uint32_t kWSlmOff  = 49152u;
                es::slm_init<49664u>();

                const int ty   = (int) it.get_group(0);
                const int nx   = (int) it.get_group(1);
                const int lid  = (int) it.get_local_id(1);
                const int wi_n = lid & 7;
                const int wi_t = lid >> 3;

                const int t0   = ty * 32;
                const int m_t  = (T - t0 < 32) ? (T - t0) : 32;
                const int n_mx = n_vis_base + t0 + m_t - 1;
                const int wg_n0 = nx * keys_per_wg;
                if (wg_n0 >= n_mx) return;

                // Prologue: load W[32*4] and ALL 4 blks (128 dims) of Q[32*4, 128] ONCE per WG!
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

                const int q_rows = m_t * 4;
                const int grp = lid >> 1;
                const int kt  = lid & 1;
                #pragma unroll
                for (int blk = 0; blk < 4; ++blk) {
                    const int k_off = blk * 32 + kt * 16;
                    es::simd<sycl::half, 256> q_nk = 0;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        const int qr = grp * 16 + r;
                        if (qr < q_rows) {
                            es::simd<float, 16> qf = es::block_load<float, 16>(
                                idx_q + (size_t) (t0 * 4 + qr) * 128u + (size_t) k_off);
                            q_nk.template select<16, 1>(r * 16) = es::simd<sycl::half, 16>(qf);
                        }
                    }
                    es::slm_block_store<sycl::half, 256>(
                        kQSlmOff + (uint32_t) (blk * 8192 + lid * 512), pack_bt_vnni2_16x16(q_nk));
                }

                // Pre-load W for this thread's 16 tokens once in registers (4x16 floats = 2 GRFs)
                es::barrier();
                es::simd<float, 16> w_reg[4];
                #pragma unroll
                for (int g = 0; g < 4; ++g) {
                    const int dt_base = (wi_t * 4 + g) * 4;
                    w_reg[g] = es::slm_block_load<float, 16>(kWSlmOff + (uint32_t) (dt_base * 4) * 4u);
                }

                const int gbase = wi_t * 4;

                // Persistent N-loop over tiles_per_wg x 64 keys
                for (int sub = 0; sub < tiles_per_wg; ++sub) {
                    const int n0 = wg_n0 + sub * 64;
                    if (n0 >= n_mx) break;
                    if (sub > 0) es::barrier();

                    // Load ALL 4 blks (128 dims = 136 B Q8_0 contiguous!) of 64 K rows (4 rows/thread)
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int kr = lid * 4 + ri;
                        const int gn = n0 + kr;
                        if (gn < n_mx) {
                            const uint8_t * kp_q8 = idx_k_cache + (size_t) gn * 136u;
                            const sycl::half * kp_f16 = k_half + (size_t) gn * 128u;
                            #pragma unroll
                            for (int blk = 0; blk < 4; ++blk) {
                                es::simd<sycl::half, 32> kv;
                                if constexpr (Mode == 2) {
                                    kv = load_q8_blk32_as_half(kp_q8, blk);
                                } else {
                                    kv = es::block_load<sycl::half, 32>(kp_f16 + (size_t) (blk * 32));
                                }
                                const uint32_t boff = kKSlmOff + (uint32_t) (blk * 4096 + kr * 32);
                                es::slm_block_store<sycl::half, 16>(boff, kv.template select<16, 1>(0));
                                es::slm_block_store<sycl::half, 16>(boff + 2048u, kv.template select<16, 1>(16));
                            }
                        } else {
                            const es::simd<sycl::half, 16> z = 0;
                            #pragma unroll
                            for (int blk = 0; blk < 4; ++blk) {
                                const uint32_t boff = kKSlmOff + (uint32_t) (blk * 4096 + kr * 32);
                                es::slm_block_store<sycl::half, 16>(boff, z);
                                es::slm_block_store<sycl::half, 16>(boff + 2048u, z);
                            }
                        }
                    }
                    es::barrier();

                    // 32 back-to-back XMX DPAS with ZERO inner barriers!
                    es::simd<float, 128> c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
                    #pragma unroll
                    for (int blk = 0; blk < 4; ++blk) {
                        const uint32_t k_base = kKSlmOff + (uint32_t) (blk * 4096 + wi_n * 256);
                        const uint32_t q_base = kQSlmOff + (uint32_t) (blk * 8192);
                        const es::simd<sycl::half, 128> a0 = es::slm_block_load<sycl::half, 128>(k_base);
                        const es::simd<sycl::half, 128> a1 = es::slm_block_load<sycl::half, 128>(k_base + 2048u);
                        {
                            auto b0 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 0) * 2 + 0) * 512));
                            auto b1 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 1) * 2 + 0) * 512));
                            auto b2 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 2) * 2 + 0) * 512));
                            auto b3 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 3) * 2 + 0) * 512));
                            c0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, b0, a0);
                            c1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, b1, a0);
                            c2 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c2, b2, a0);
                            c3 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c3, b3, a0);
                        }
                        {
                            auto b0 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 0) * 2 + 1) * 512));
                            auto b1 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 1) * 2 + 1) * 512));
                            auto b2 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 2) * 2 + 1) * 512));
                            auto b3 = es::slm_block_load<sycl::half, 256>(q_base + (uint32_t) (((gbase + 3) * 2 + 1) * 512));
                            c0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c0, b0, a1);
                            c1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c1, b1, a1);
                            c2 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c2, b2, a1);
                            c3 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(c3, b3, a1);
                        }
                    }

                    // Stage 32x64 scores into kKSlmOff (8192 B, free after DPAS!) -> 64-byte full-cacheline stores!
                    // Eliminates 32B half-cacheline DRAM RMW write amplification!
                    auto stage_group = [&](es::simd<float, 128> cg, int grp_idx) SYCL_ESIMD_FUNCTION {
                        const int dt_base = (wi_t * 4 + grp_idx) * 4;
                        es::simd<float, 16> w16 = w_reg[grp_idx];
                        es::simd<float, 128> pos = es::max<float>(cg, 0.0f);
                        #pragma unroll
                        for (int lt = 0; lt < 4; ++lt) {
                            const int dt = dt_base + lt;
                            es::simd<float, 8> h0 = pos.template select<8, 16>(lt * 4 + 0);
                            es::simd<float, 8> h1 = pos.template select<8, 16>(lt * 4 + 1);
                            es::simd<float, 8> h2 = pos.template select<8, 16>(lt * 4 + 2);
                            es::simd<float, 8> h3 = pos.template select<8, 16>(lt * 4 + 3);
                            float wf0 = (float) w16[lt * 4 + 0];
                            float wf1 = (float) w16[lt * 4 + 1];
                            float wf2 = (float) w16[lt * 4 + 2];
                            float wf3 = (float) w16[lt * 4 + 3];
                            es::simd<float, 8> sc = h0 * wf0 + h1 * wf1 + h2 * wf2 + h3 * wf3;
                            es::slm_block_store<float, 8>(
                                kKSlmOff + (uint32_t) (dt * 64 + wi_n * 8) * 4u, sc);
                        }
                    };
                    es::barrier(); // Ensure all threads finished reading kKSlmOff before reusing it for score staging
                    stage_group(c0, 0);
                    stage_group(c1, 1);
                    stage_group(c2, 2);
                    stage_group(c3, 3);
                    es::barrier();

                    // 16 threads = 4 col-groups (16 floats = 64B each) x 4 row-groups -> 8 rows per thread!
                    const int s_col_g = lid & 3;   // 0..3 -> col offset s_col_g * 16
                    const int s_row_g = lid >> 2;  // 0..3
                    const int kn16 = n0 + s_col_g * 16;
                    #pragma unroll
                    for (int ri = 0; ri < 8; ++ri) {
                        const int dt = ri * 4 + s_row_g;
                        if (dt < m_t) {
                            const int tok = t0 + dt;
                            const int n_vis_t = n_vis_base + tok;
                            if (kn16 < n_vis_t) {
                                es::simd<float, 16> sc16 = es::slm_block_load<float, 16>(
                                    kKSlmOff + (uint32_t) (dt * 64 + s_col_g * 16) * 4u);
                                float * dst = scores + (size_t) tok * (size_t) score_stride + (size_t) kn16;
                                if (kn16 + 16 <= n_vis_t) {
                                    es::block_store<float, 16>(dst, sc16);
                                } else {
                                    for (int m = 0; m < 16 && kn16 + m < n_vis_t; ++m) dst[m] = sc16[m];
                                }
                            }
                        }
                    }
                }
            });
    });
}

void launch_indexer_scores_xe2_f16(sycl::queue & q,
                                   const float * idx_q, const float * idx_w,
                                   const uint8_t * idx_k_cache, float * scores,
                                   int score_stride, int T, int n_vis_base) {
    launch_indexer_scores_xe2_persistent<1>(q, idx_q, idx_w, idx_k_cache, scores, score_stride, T, n_vis_base);
}

void launch_indexer_scores_xe2_q8(sycl::queue & q,
                                  const float * idx_q, const float * idx_w,
                                  const uint8_t * idx_k_cache, float * scores,
                                  int score_stride, int T, int n_vis_base) {
    launch_indexer_scores_xe2_persistent<2>(q, idx_q, idx_w, idx_k_cache, scores, score_stride, T, n_vis_base);
}

// =============================================================================
// 2. 1-Pass Sample-Bounded Exact ESIMD Xe2 Indexer Top-K (Las Vegas + Radix Fallback)
//    - n_vis <= 4096: loads all elements into SLM in 1 pass & refines in SLM.
//    - n_vis > 4096 : samples S=2048..4096 evenly-spaced values (~5 us), computes
//      a conservative 3.5-sigma lower bound T_lo in SLM, then streams scores[] ONCE
//      at full VRAM bandwidth (3 instructions per 32 floats: load + fcmp + pack_mask!).
//      Verifies topk <= n_cand <= 4096 (100% mathematically exact); if T_lo misses
//      or ties overflow 4096, falls back seamlessly to exact zero-atomic radix passes.
// =============================================================================
void launch_indexer_topk_xe2(sycl::queue & q,
                             const float * scores, int score_stride,
                             int n_vis_base, int T, int topk, int32_t * sel) {
    if (T <= 0 || topk <= 0) return;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * 32u), sycl::range<1>(32u)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM layout (37,632 B = 36.75 KB, WG = 32 threads):
                //   0..4095      : th_hist[32][32] uint32_t (4096 B)
                //   4096..4223   : bin_sum[32]     uint32_t (128 B)
                //   4224..4607   : meta + w_cnt[32] + w_off[32] (384 B)
                //   4864..21247  : cand_ord[4096]  uint32_t (16384 B)
                //   21248..37631 : cand_idx[4096]  int32_t  (16384 B)
                constexpr int      kWg         = 32;
                constexpr int      kStride     = kWg * 32; // 1024 floats/iter
                constexpr uint32_t kThHistOff  = 0u;
                constexpr uint32_t kBinSumOff  = 4096u;
                constexpr uint32_t kMetaOff    = 4224u;
                constexpr uint32_t kWcntOff    = kMetaOff + 0u;    // 32 * 4 = 128 B
                constexpr uint32_t kWoffOff    = kMetaOff + 128u;  // 32 * 4 = 128 B
                constexpr uint32_t kWinBOff    = kMetaOff + 256u;
                constexpr uint32_t kWinRemOff  = kMetaOff + 260u;
                constexpr uint32_t kWinCntOff  = kMetaOff + 264u;
                constexpr uint32_t kGtTotOff   = kMetaOff + 268u;
                constexpr uint32_t kGtCntOff   = kMetaOff + 272u;
                constexpr uint32_t kCandCntOff = kMetaOff + 276u;
                constexpr uint32_t kEqCntOff   = kMetaOff + 280u;
                constexpr uint32_t kCandOrdOff = 4864u;
                constexpr uint32_t kCandIdxOff = 21248u;
                es::slm_init<37632u>();

                const int tok   = (int) it.get_group(0);
                const int lid   = (int) it.get_local_id(0);
                const int n_vis = n_vis_base + tok;
                const float * s_in = scores + (size_t) tok * (size_t) score_stride;
                int32_t * sel_out  = sel + (size_t) tok * (size_t) topk;

                if (n_vis <= topk) {
                    for (int base = lid * 32; base < n_vis; base += kStride) {
                        es::simd<int32_t, 32> idx(base, 1);
                        if (base + 32 <= n_vis) {
                            es::block_store<int32_t, 32>(sel_out + base, idx);
                        } else {
                            for (int j = 0; j < 32 && base + j < n_vis; ++j) sel_out[base + j] = base + j;
                        }
                    }
                    return;
                }

                const es::simd<int32_t, 32> lane_id(0, 1);

                // Reduce per-thread h[0..n_bins-1] (n_bins <= 32) across 32 threads (1 bin per thread!)
                auto reduce_and_find_32 = [&](const es::simd<uint32_t, 32> & h_loc, int n_bins, uint32_t rem,
                                              uint32_t & out_b, uint32_t & out_rem, uint32_t & out_cnt,
                                              uint32_t & out_gt) SYCL_ESIMD_FUNCTION {
                    es::slm_block_store<uint32_t, 32>(kThHistOff + (uint32_t) lid * 128u, h_loc);
                    es::barrier();
                    uint32_t s = 0u;
                    if (lid < n_bins) {
                        const uint32_t boff = (uint32_t) lid * 4u;
                        #pragma unroll
                        for (int t = 0; t < kWg; ++t) {
                            s += es::slm_scalar_load<uint32_t>(kThHistOff + (uint32_t) t * 128u + boff);
                        }
                    }
                    es::slm_scalar_store<uint32_t>(kBinSumOff + (uint32_t) lid * 4u, s);
                    es::barrier();
                    if (lid == 0) {
                        es::simd<uint32_t, 32> bs = es::slm_block_load<uint32_t, 32>(kBinSumOff);
                        uint32_t acc = 0u;
                        uint32_t win_b = 0u, win_c = 0u, win_gt = 0u;
                        for (int b = n_bins - 1; b >= 0; --b) {
                            uint32_t c = bs[b];
                            if (acc < rem && acc + c >= rem) {
                                win_b  = (uint32_t) b;
                                win_c  = c;
                                win_gt = acc;
                                break;
                            }
                            acc += c;
                        }
                        es::slm_scalar_store<uint32_t>(kWinBOff, win_b);
                        es::slm_scalar_store<uint32_t>(kWinRemOff, rem - win_gt);
                        es::slm_scalar_store<uint32_t>(kWinCntOff, win_c);
                        es::slm_scalar_store<uint32_t>(kGtTotOff, win_gt);
                    }
                    es::barrier();
                    out_b   = es::slm_scalar_load<uint32_t>(kWinBOff);
                    out_rem = es::slm_scalar_load<uint32_t>(kWinRemOff);
                    out_cnt = es::slm_scalar_load<uint32_t>(kWinCntOff);
                    out_gt  = es::slm_scalar_load<uint32_t>(kGtTotOff);
                };

                // Ordered ascending sweep for ties `ord == pivot` (early-stops once eq_need filled)
                auto fill_eq_lowest_idx = [&](uint32_t pivot, uint32_t gt_tot, uint32_t eq_need) SYCL_ESIMD_FUNCTION {
                    if (eq_need == 0u) return;
                    if (lid == 0) es::slm_scalar_store<uint32_t>(kEqCntOff, 0u);
                    es::barrier();
                    const int n_chunks = (n_vis + kStride - 1) / kStride;
                    for (int ch = 0; ch < n_chunks; ++ch) {
                        const uint32_t done = es::slm_scalar_load<uint32_t>(kEqCntOff);
                        if (done >= eq_need) break;
                        const int base = ch * kStride + lid * 32;
                        uint32_t cnt = 0u;
                        es::simd<int32_t, 32> buf;
                        if (base < n_vis) {
                            es::simd<float, 32> fv = 0.0f;
                            const int rem_n = n_vis - base;
                            if (rem_n >= 32) {
                                fv = es::block_load<float, 32>(s_in + base);
                            } else {
                                for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                            }
                            es::simd<uint32_t, 32> ord = float_to_ord_32(fv);
                            es::simd_mask<32> is_eq = (ord == pivot) & (lane_id < rem_n);
                            uint32_t em = es::pack_mask(is_eq);
                            while (em) {
                                int j = __builtin_ctz(em);
                                buf[cnt++] = base + j;
                                em &= (em - 1u);
                            }
                        }
                        es::slm_scalar_store<uint32_t>(kWcntOff + (uint32_t) lid * 4u, cnt);
                        es::barrier();
                        if (lid == 0) {
                            es::simd<uint32_t, 32> wc = es::slm_block_load<uint32_t, 32>(kWcntOff);
                            es::simd<uint32_t, 32> wo;
                            uint32_t cur = done;
                            for (int t = 0; t < kWg; ++t) {
                                wo[t] = cur;
                                cur += wc[t];
                            }
                            es::slm_block_store<uint32_t, 32>(kWoffOff, wo);
                            es::slm_scalar_store<uint32_t>(kEqCntOff, cur);
                        }
                        es::barrier();
                        if (cnt > 0u) {
                            const uint32_t pos = es::slm_scalar_load<uint32_t>(kWoffOff + (uint32_t) lid * 4u);
                            for (uint32_t j = 0u; j < cnt; ++j) {
                                if (pos + j < eq_need) sel_out[gt_tot + pos + j] = buf[j];
                            }
                        }
                        es::barrier();
                    }
                };

                // Find `k`-th largest ord in kCandOrd[0..n_cand-1] (n_cand <= 4096) in SLM!
                // stop_bits == 0 gives exact 32-bit pivot; stop_bits > 0 stops early (e.g. 17 -> 15-bit bound in 3 passes!).
                auto find_kth_ord_in_slm = [&](uint32_t n_cand, uint32_t pfx_init, int start_bits, int stop_bits,
                                               uint32_t rem_init, uint32_t & out_rem, uint32_t & out_cnt) SYCL_ESIMD_FUNCTION -> uint32_t {
                    uint32_t pfx = pfx_init;
                    uint32_t rem = rem_init;
                    uint32_t last_cnt = n_cand;
                    int sh = start_bits;
                    while (sh > stop_bits) {
                        const int span_rem = sh - stop_bits;
                        const int bits = (span_rem >= 5) ? 5 : span_rem;
                        sh -= bits;
                        const int n_bins = 1 << bits;
                        const uint32_t bmask = (uint32_t) (n_bins - 1);
                        const uint32_t pmask = (sh + bits >= 32) ? 0u : ~((1u << (sh + bits)) - 1u);

                        es::simd<uint32_t, 32> h_loc(0u);
                        for (uint32_t base = (uint32_t) lid * 32u; base < n_cand; base += (uint32_t) kStride) {
                            const uint32_t rem_c = n_cand - base;
                            es::simd<uint32_t, 32> ov = es::slm_block_load<uint32_t, 32>(kCandOrdOff + base * 4u);
                            es::simd_mask<32> valid = (rem_c >= 32u) ? es::simd_mask<32>(1) : (lane_id < (int) rem_c);
                            uint32_t mm = es::pack_mask(((ov & pmask) == pfx) & valid);
                            if (mm) {
                                es::simd<uint32_t, 32> b = (ov >> sh) & bmask;
                                es::simd<uint32_t, 32> mvec(0u);
                                for (int k = 0; k < n_bins; ++k) {
                                    mvec[k] = es::pack_mask(b == (uint32_t) k) & mm;
                                }
                                h_loc += es::cbit(mvec);
                            }
                        }
                        uint32_t wb = 0u, wrem = 0u, wcnt = 0u, wgt = 0u;
                        reduce_and_find_32(h_loc, n_bins, rem, wb, wrem, wcnt, wgt);
                        pfx |= (wb << sh);
                        rem = wrem;
                        last_cnt = wcnt;
                    }
                    out_rem = rem;
                    out_cnt = last_cnt;
                    return pfx;
                };

                // Refine n_cand <= 4096 candidates in SLM down to exact 32-bit pivot & emit to sel_out!
                auto refine_cand_in_slm = [&](uint32_t n_cand, uint32_t pfx_init, int start_bits,
                                              uint32_t rem_init) SYCL_ESIMD_FUNCTION {
                    uint32_t rem_end = 0u, cnt_end = 0u;
                    const uint32_t pivot = find_kth_ord_in_slm(n_cand, pfx_init, start_bits, 0, rem_init, rem_end, cnt_end);
                    const bool take_all_eq = (cnt_end <= rem_end);
                    for (uint32_t base = (uint32_t) lid * 32u; base < n_cand; base += (uint32_t) kStride) {
                        const uint32_t rem_c = n_cand - base;
                        es::simd<uint32_t, 32> ov = es::slm_block_load<uint32_t, 32>(kCandOrdOff + base * 4u);
                        es::simd<int32_t, 32>  iv = es::slm_block_load<int32_t, 32>(kCandIdxOff + base * 4u);
                        es::simd_mask<32> valid = (rem_c >= 32u) ? es::simd_mask<32>(1) : (lane_id < (int) rem_c);
                        uint32_t pm = es::pack_mask((take_all_eq ? (ov >= pivot) : (ov > pivot)) & valid);
                        if (pm) {
                            uint32_t c_pk = 0u;
                            es::simd<int32_t, 32> buf;
                            while (pm) {
                                int j = __builtin_ctz(pm);
                                buf[c_pk++] = iv[j];
                                pm &= (pm - 1u);
                            }
                            es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                                es::simd<uint32_t, 1>(kGtCntOff),
                                es::simd<uint32_t, 1>(c_pk), es::simd_mask<1>(1));
                            uint32_t pos = off_v[0];
                            for (uint32_t j = 0u; j < c_pk; ++j) sel_out[pos + j] = buf[j];
                        }
                    }
                    es::barrier();
                    if (!take_all_eq) {
                        const uint32_t gt_tot = es::slm_scalar_load<uint32_t>(kGtCntOff);
                        if ((int) gt_tot < topk) {
                            fill_eq_lowest_idx(pivot, gt_tot, (uint32_t) topk - gt_tot);
                        }
                    }
                };

                if (lid == 0) {
                    es::slm_scalar_store<uint32_t>(kGtCntOff, 0u);
                    es::slm_scalar_store<uint32_t>(kCandCntOff, 0u);
                }
                es::barrier();

                // ---- FAST PATH 0: n_vis <= 4096 -> load everything into SLM in 1 pass & refine! ----
                if (n_vis <= 4096) {
                    for (int base = lid * 32; base < n_vis; base += kStride) {
                        const int rem_n = n_vis - base;
                        es::simd<float, 32> fv = 0.0f;
                        if (rem_n >= 32) {
                            fv = es::block_load<float, 32>(s_in + base);
                        } else {
                            for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                        }
                        es::simd<uint32_t, 32> ord = float_to_ord_32(fv);
                        es::simd<int32_t, 32>  iv(base, 1);
                        es::slm_block_store<uint32_t, 32>(kCandOrdOff + (uint32_t) base * 4u, ord);
                        es::slm_block_store<int32_t, 32>(kCandIdxOff + (uint32_t) base * 4u, iv);
                    }
                    es::barrier();
                    refine_cand_in_slm((uint32_t) n_vis, 0u, 32, (uint32_t) topk);
                    return;
                }

                // ---- FAST PATH 1 (99.9% of tokens @ 8K..512K): 1-Pass Sample-Bounded Exact Top-K ----
                // Sample S evenly-spaced values (~5 us), find conservative 3.5-sigma lower bound T_lo_ord
                // in SLM, then stream scores[] ONCE at peak VRAM bandwidth (load + fcmp + pack_mask!).
                const int S = (n_vis <= 32768) ? 2048 : 4096;
                {
                    const uint32_t step_num = (uint32_t) n_vis;
                    const uint32_t step_den = (uint32_t) S;
                    for (int base = lid * 32; base < S; base += kStride) {
                        es::simd<float, 32> sv;
                        #pragma unroll
                        for (int j = 0; j < 32; ++j) {
                            const int si = (int) (((uint64_t) (base + j) * (uint64_t) step_num) / (uint64_t) step_den);
                            sv[j] = s_in[si];
                        }
                        es::slm_block_store<uint32_t, 32>(kCandOrdOff + (uint32_t) base * 4u, float_to_ord_32(sv));
                    }
                    es::barrier();
                }

                const float p_sel = (float) topk / (float) n_vis;
                const float mu_s  = (float) S * p_sel;
                const float sig_s = es::sqrt(es::simd<float, 1>(mu_s * (1.0f - p_sel)))[0];
                int r_lo = (int) (mu_s + 3.5f * sig_s) + 8;
                if (r_lo < 1) r_lo = 1;
                if (r_lo > S) r_lo = S;

                // Only 3 passes (top 15 bits: sign + 8 exp + 6 mantissa) needed for lower bound t_lo_ord!
                // Truncating low 17 bits rounds DOWN monotonically (even safer lower bound!).
                uint32_t s_rem = 0u, s_cnt = 0u;
                const uint32_t t_lo_ord = find_kth_ord_in_slm((uint32_t) S, 0u, 32, 17, (uint32_t) r_lo, s_rem, s_cnt);

                // Only take 1-pass scan if t_lo_ord is not NaN (0)
                if (t_lo_ord > 0u) {
                    const float t_lo_f = ord_to_float(t_lo_ord);
                    // Register-batched collector: flushes to SLM only when >= 24 hits accumulated (10x fewer SLM atomics!)
                    uint32_t loc_cnt = 0u;
                    uint32_t loc_o[32];
                    int32_t  loc_i[32];
                    auto flush_loc = [&]() SYCL_ESIMD_FUNCTION {
                        if (loc_cnt == 0u) return;
                        es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                            es::simd<uint32_t, 1>(kCandCntOff),
                            es::simd<uint32_t, 1>(loc_cnt), es::simd_mask<1>(1));
                        uint32_t pos = off_v[0];
                        if (pos + loc_cnt <= 4096u) {
                            for (uint32_t j = 0u; j < loc_cnt; ++j) {
                                es::slm_scalar_store<uint32_t>(kCandOrdOff + (pos + j) * 4u, loc_o[j]);
                                es::slm_scalar_store<int32_t>(kCandIdxOff + (pos + j) * 4u, loc_i[j]);
                            }
                        }
                        loc_cnt = 0u;
                    };

                    for (int base = lid * 32; base < n_vis; base += kStride) {
                        const int rem_n = n_vis - base;
                        es::simd<float, 32> fv = -3.4e38f;
                        es::simd_mask<32> valid;
                        if (rem_n >= 32) {
                            fv = es::block_load<float, 32>(s_in + base);
                            valid = es::simd_mask<32>(1);
                        } else {
                            for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                            valid = (lane_id < rem_n);
                        }
                        uint32_t hm = es::pack_mask((fv >= t_lo_f) & valid);
                        if (hm) {
                            while (hm) {
                                int j = __builtin_ctz(hm);
                                hm &= (hm - 1u);
                                const uint32_t o = float_to_ord_scalar(fv[j]);
                                if (o >= t_lo_ord) {
                                    loc_o[loc_cnt] = o;
                                    loc_i[loc_cnt] = base + j;
                                    if (++loc_cnt == 32u) flush_loc();
                                }
                            }
                            if (loc_cnt >= 24u) flush_loc();
                        }
                    }
                    flush_loc();
                    es::barrier();
                    const uint32_t n_cand = es::slm_scalar_load<uint32_t>(kCandCntOff);
                    if (n_cand >= (uint32_t) topk && n_cand <= 4096u) {
                        refine_cand_in_slm(n_cand, 0u, 32, (uint32_t) topk);
                        return;
                    }
                }

                // ---- EXACT FALLBACK (< 0.1% of tokens, or massive tie clusters): Zero-Atomic 5-Bit Radix ----
                if (lid == 0) {
                    es::slm_scalar_store<uint32_t>(kGtCntOff, 0u);
                    es::slm_scalar_store<uint32_t>(kCandCntOff, 0u);
                }
                es::barrier();

                uint32_t pfx_cur    = 0u;
                uint32_t rem_cur    = (uint32_t) topk;
                uint32_t cnt_cur    = (uint32_t) n_vis;
                int      rem_bits   = 32;
                uint32_t emitted_lo = 0xffffffffu;
                bool     emitted_any = false;

                while (cnt_cur > 4096u && rem_bits > 0) {
                    const int bits = (rem_bits >= 5) ? 5 : rem_bits;
                    const int sh   = rem_bits - bits;
                    const int n_bins = 1 << bits;
                    const uint32_t bmask = (uint32_t) (n_bins - 1);
                    const uint32_t pmask = (rem_bits >= 32) ? 0u : ~((1u << rem_bits) - 1u);
                    const bool has_hi = (rem_bits < 32) && ((pfx_cur + (1u << rem_bits)) > pfx_cur);
                    const uint32_t cur_hi = has_hi ? (pfx_cur + (1u << rem_bits)) : 0u;

                    es::simd<uint32_t, 32> hp(0u);
                    for (int base = lid * 32; base < n_vis; base += kStride) {
                        const int rem_n = n_vis - base;
                        es::simd<float, 32> fv = 0.0f;
                        es::simd_mask<32> valid;
                        if (rem_n >= 32) {
                            fv = es::block_load<float, 32>(s_in + base);
                            valid = es::simd_mask<32>(1);
                        } else {
                            for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                            valid = (lane_id < rem_n);
                        }
                        es::simd<uint32_t, 32> ord = float_to_ord_32(fv);
                        if (has_hi) {
                            es::simd_mask<32> is_gt = emitted_any
                                ? ((ord >= cur_hi) & (ord < emitted_lo) & valid)
                                : ((ord >= cur_hi) & valid);
                            uint32_t gm = es::pack_mask(is_gt);
                            if (gm) {
                                uint32_t c_gt = 0u;
                                es::simd<int32_t, 32> buf;
                                while (gm) {
                                    int j = __builtin_ctz(gm);
                                    buf[c_gt++] = base + j;
                                    gm &= (gm - 1u);
                                }
                                es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                                    es::simd<uint32_t, 1>(kGtCntOff),
                                    es::simd<uint32_t, 1>(c_gt), es::simd_mask<1>(1));
                                uint32_t pos = off_v[0];
                                for (uint32_t j = 0u; j < c_gt; ++j) sel_out[pos + j] = buf[j];
                            }
                        }
                        uint32_t mm = es::pack_mask(((ord & pmask) == pfx_cur) & valid);
                        if (mm) {
                            es::simd<uint32_t, 32> b = (ord >> sh) & bmask;
                            es::simd<uint32_t, 32> mvec(0u);
                            for (int k = 0; k < n_bins; ++k) {
                                mvec[k] = es::pack_mask(b == (uint32_t) k) & mm;
                            }
                            hp += es::cbit(mvec);
                        }
                    }
                    if (has_hi) {
                        emitted_lo = cur_hi;
                        emitted_any = true;
                    }
                    uint32_t wb = 0u, wrem = 0u, wcnt = 0u, wgt = 0u;
                    reduce_and_find_32(hp, n_bins, rem_cur, wb, wrem, wcnt, wgt);
                    pfx_cur |= (wb << sh);
                    rem_cur  = wrem;
                    cnt_cur  = wcnt;
                    rem_bits = sh;
                }

                if (rem_bits == 0) {
                    const uint32_t pivot = pfx_cur;
                    for (int base = lid * 32; base < n_vis; base += kStride) {
                        const int rem_n = n_vis - base;
                        es::simd<float, 32> fv = 0.0f;
                        es::simd_mask<32> valid;
                        if (rem_n >= 32) {
                            fv = es::block_load<float, 32>(s_in + base);
                            valid = es::simd_mask<32>(1);
                        } else {
                            for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                            valid = (lane_id < rem_n);
                        }
                        es::simd<uint32_t, 32> ord = float_to_ord_32(fv);
                        es::simd_mask<32> is_gt = emitted_any
                            ? ((ord > pivot) & (ord < emitted_lo) & valid)
                            : ((ord > pivot) & valid);
                        uint32_t gm = es::pack_mask(is_gt);
                        if (gm) {
                            uint32_t c_gt = 0u;
                            es::simd<int32_t, 32> buf;
                            while (gm) {
                                int j = __builtin_ctz(gm);
                                buf[c_gt++] = base + j;
                                gm &= (gm - 1u);
                            }
                            es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                                es::simd<uint32_t, 1>(kGtCntOff),
                                es::simd<uint32_t, 1>(c_gt), es::simd_mask<1>(1));
                            uint32_t pos = off_v[0];
                            for (uint32_t j = 0u; j < c_gt; ++j) sel_out[pos + j] = buf[j];
                        }
                    }
                    es::barrier();
                    const uint32_t gt_tot = es::slm_scalar_load<uint32_t>(kGtCntOff);
                    if ((int) gt_tot < topk) {
                        fill_eq_lowest_idx(pivot, gt_tot, (uint32_t) topk - gt_tot);
                    }
                    return;
                }

                const uint32_t span   = 1u << rem_bits;
                const uint32_t cur_hi = pfx_cur + span;
                const bool has_hi     = (cur_hi > pfx_cur);
                const uint32_t pmask  = ~((1u << rem_bits) - 1u);

                for (int base = lid * 32; base < n_vis; base += kStride) {
                    const int rem_n = n_vis - base;
                    es::simd<float, 32> fv = 0.0f;
                    es::simd_mask<32> valid;
                    if (rem_n >= 32) {
                        fv = es::block_load<float, 32>(s_in + base);
                        valid = es::simd_mask<32>(1);
                    } else {
                        for (int j = 0; j < rem_n; ++j) fv[j] = s_in[base + j];
                        valid = (lane_id < rem_n);
                    }
                    es::simd<uint32_t, 32> ord = float_to_ord_32(fv);
                    if (has_hi) {
                        es::simd_mask<32> is_gt = emitted_any
                            ? ((ord >= cur_hi) & (ord < emitted_lo) & valid)
                            : ((ord >= cur_hi) & valid);
                        uint32_t gm = es::pack_mask(is_gt);
                        if (gm) {
                            uint32_t c_gt = 0u;
                            es::simd<int32_t, 32> buf;
                            while (gm) {
                                int j = __builtin_ctz(gm);
                                buf[c_gt++] = base + j;
                                gm &= (gm - 1u);
                            }
                            es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                                es::simd<uint32_t, 1>(kGtCntOff),
                                es::simd<uint32_t, 1>(c_gt), es::simd_mask<1>(1));
                            uint32_t pos = off_v[0];
                            for (uint32_t j = 0u; j < c_gt; ++j) sel_out[pos + j] = buf[j];
                        }
                    }
                    uint32_t cm = es::pack_mask(((ord & pmask) == pfx_cur) & valid);
                    if (cm) {
                        uint32_t c_cd = 0u;
                        es::simd<uint32_t, 32> buf_o;
                        es::simd<int32_t, 32>  buf_i;
                        while (cm) {
                            int j = __builtin_ctz(cm);
                            buf_o[c_cd] = ord[j];
                            buf_i[c_cd] = base + j;
                            ++c_cd;
                            cm &= (cm - 1u);
                        }
                        es::simd<uint32_t, 1> off_v = es::slm_atomic_update<es::atomic_op::add>(
                            es::simd<uint32_t, 1>(kCandCntOff),
                            es::simd<uint32_t, 1>(c_cd), es::simd_mask<1>(1));
                        uint32_t pos = off_v[0];
                        for (uint32_t j = 0u; j < c_cd; ++j) {
                            es::slm_scalar_store<uint32_t>(kCandOrdOff + (pos + j) * 4u, buf_o[j]);
                            es::slm_scalar_store<int32_t>(kCandIdxOff + (pos + j) * 4u, buf_i[j]);
                        }
                    }
                }
                es::barrier();
                const uint32_t n_cand = es::slm_scalar_load<uint32_t>(kCandCntOff);
                refine_cand_in_slm(n_cand, pfx_cur, rem_bits, rem_cur);
            });
    });
}

// =============================================================================
// 3. Dense Flash MQA Prefill (32 queries/WG, Q in SLM, single Q8_0 block load!)
// =============================================================================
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
                constexpr uint32_t kQSlmOff  = 0u;      // 32 * 256 * 2 = 16384 B
                constexpr uint32_t kKVSlmOff = 16384u;  // 8192 B (K[4096B], S[8192B], V[8192B])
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

                float m_reg[2] = {-1e30f, -1e30f};
                float l_reg[2] = {0.0f, 0.0f};
                int n_vis_sm[2];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int gq = q0 + lid * 2 + j;
                    n_vis_sm[j] = (gq < n_q) ? (n_vis_base + (gq / H)) : 0;
                }

                es::simd<float, 128> o00 = 0.0f, o01 = 0.0f, o10 = 0.0f, o11 = 0.0f;

                const int kg_ld    = lid >> 2;   // 0..3 (which 16-row K group)
                const int sub_r_ld = lid & 3;    // 0..3 (4 rows within kg_ld)
                const es::simd<uint32_t, 8> vnni_sc_offs(0u, 64u);

                for (int n_base = 0; n_base < max_n_vis; n_base += 64) {
                    const int tile_n = (max_n_vis - n_base < 64) ? (max_n_vis - n_base) : 64;

                    // 1. S = Q @ K^T: all 16 threads load 4 K rows x 32 dims ONCE (no double Q8_0 load!)
                    es::simd<float, 128> s_acc = 0.0f;
                    #pragma unroll
                    for (int blk = 0; blk < 8; ++blk) {
                        const uint32_t k0_base = kKVSlmOff + (uint32_t) ((kg_ld * 2 + 0) * 256) * 2u;
                        const uint32_t k1_base = kKVSlmOff + (uint32_t) ((kg_ld * 2 + 1) * 256) * 2u;
                        #pragma unroll
                        for (int ri = 0; ri < 4; ++ri) {
                            const int r_in_kg = sub_r_ld * 4 + ri;
                            const int gid = n_base + kg_ld * 16 + r_in_kg;
                            es::simd<sycl::half, 32> kv = 0;
                            if (gid < max_n_vis) {
                                if constexpr (Mode == 2) {
                                    kv = load_q8_blk32_as_half(k_cache + (size_t) gid * 272u, blk);
                                } else {
                                    kv = es::block_load<sycl::half, 32>(k_half + (size_t) gid * 256u + (size_t) (blk * 32));
                                }
                            }
                            auto ku = kv.template bit_cast_view<uint32_t>();
                            es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k0_base + (uint32_t) r_in_kg * 4u),
                                                         ku.template select<8, 1>(0));
                            es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k1_base + (uint32_t) r_in_kg * 4u),
                                                         ku.template select<8, 1>(8));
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

                    // 2. Online softmax (2 rows/thread)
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
                        es::slm_scalar_store<float>(kASlmOff + (uint32_t) rr * 4u, a);
                    }
                    es::barrier();

                    // 3. Rescale O & P @ V (single Q8_0 block load per 32 dims -> contiguous VNNI-2 store!)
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
                        const int vn0 = n_base + sub * 16 + wi_mo * 8;
                        // Load 4 pairs (8 rows) x 32 dims (1 Q8_0 block) -> pack VNNI-2 directly for bv0 & bv1!
                        es::simd<sycl::half, 128> v0_p = 0, v1_p = 0;
                        #pragma unroll
                        for (int k2 = 0; k2 < 4; ++k2) {
                            const int g0 = vn0 + k2 * 2 + 0;
                            const int g1 = vn0 + k2 * 2 + 1;
                            es::simd<sycl::half, 32> r0 = 0, r1 = 0;
                            if (g0 < max_n_vis) {
                                if constexpr (Mode == 2) r0 = load_q8_blk32_as_half(v_cache + (size_t) g0 * 272u, wi_d);
                                else r0 = es::block_load<sycl::half, 32>(v_half + (size_t) g0 * 256u + (size_t) (wi_d * 32));
                            }
                            if (g1 < max_n_vis) {
                                if constexpr (Mode == 2) r1 = load_q8_blk32_as_half(v_cache + (size_t) g1 * 272u, wi_d);
                                else r1 = es::block_load<sycl::half, 32>(v_half + (size_t) g1 * 256u + (size_t) (wi_d * 32));
                            }
                            auto d0 = v0_p.template select<32, 1>(k2 * 32);
                            d0.template select<16, 2>(0) = r0.template select<16, 1>(0);
                            d0.template select<16, 2>(1) = r1.template select<16, 1>(0);
                            auto d1 = v1_p.template select<32, 1>(k2 * 32);
                            d1.template select<16, 2>(0) = r0.template select<16, 1>(16);
                            d1.template select<16, 2>(1) = r1.template select<16, 1>(16);
                        }
                        es::slm_block_store<sycl::half, 128>(
                            kVSlmOff + (uint32_t) ((wi_d * 2 + 0) * 256 + wi_mo * 128) * 2u, v0_p);
                        es::slm_block_store<sycl::half, 128>(
                            kVSlmOff + (uint32_t) ((wi_d * 2 + 1) * 256 + wi_mo * 128) * 2u, v1_p);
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

                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const int rr = lid * 2 + j;
                    es::slm_scalar_store<float>(kLSlmOff + (uint32_t) rr * 4u, l_reg[j]);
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

// =============================================================================
// 4. Low-GRF SLM-Q Sparse Flash MQA Prefill (16 threads/WG, 0 GRF spill,
//    single Q8_0 block load for both K & V, 1-head-per-thread softmax,
//    and H_LE_8 specialization cutting B580 H=4 DPAS & barriers in half!)
// =============================================================================
template <int Mode, bool H_LE_8>
static void launch_mqa_flash_sparse_256_xe2_impl(sycl::queue & q,
                                                 const float * q_in,
                                                 const uint8_t * k_cache, const uint8_t * v_cache,
                                                 const int32_t * sel, float * out,
                                                 int H, int T, int topk, float attn_scale, int n_vis_base,
                                                 const uint8_t * k_ram, const uint8_t * v_ram,
                                                 int64_t kv_res, int64_t ring_lo) {
    constexpr size_t kRowBytes = (Mode == 2) ? 272u : 512u;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>((size_t) T * 16u), sycl::range<1>(16u)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                // SLM layout (18,816 B < 19 KB -> 3 WGs/Xe-Core):
                //   0..8191     : Q_slm [16, 256] half (8192 B)
                //   8192..16383 : Work_slm (8192 B):
                //       Phase 1 (!H_LE_8): K VNNI-2 [4096 B] at 8192..12287 + S_red [4096 B] at 12288..16383
                //       Phase 1 (H_LE_8) : K VNNI-2 2-blk [8192 B] at 8192..16383; then S_red 4x2048 B at 8192..16383
                //       Phase 2          : S [16, 64] float (4096 B) at 8192..12287
                //       Phase 3          : V VNNI-2 [8*2*256 half = 8192 B] at 8192..16383
                //   16384..18431: P_slm [16, 64] half (2048 B)
                //   18432..18687: Idx_slm [64] int32 (256 B)
                //   18688..18751: Alpha_slm [16] float (64 B)
                //   18752..18815: L_slm [16] float (64 B)
                constexpr uint32_t kQSlmOff   = 0u;
                constexpr uint32_t kWorkSlm   = 8192u;
                constexpr uint32_t kSRedOff   = 12288u;
                constexpr uint32_t kPSlmOff   = 16384u;
                constexpr uint32_t kIdxSlmOff = 18432u;
                constexpr uint32_t kASlmOff   = 18688u;
                constexpr uint32_t kLSlmOff   = 18752u;
                es::slm_init<18816u>();

                const int tok  = (int) it.get_group(0);
                const int lid  = (int) it.get_local_id(0);

                const int n_vis = (sel != nullptr) ? topk : (n_vis_base + tok);
                const int32_t * sel_row = (sel != nullptr) ? (sel + (size_t) tok * (size_t) topk) : nullptr;

                // 0. Cooperative load of Q[H, 256] into SLM (1 head per thread!)
                {
                    const uint32_t q_row = kQSlmOff + (uint32_t) (lid * 256) * 2u;
                    if (lid < H) {
                        const float * qp = q_in + ((size_t) tok * (size_t) H + (size_t) lid) * 256u;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            es::simd<float, 32> qf = es::block_load<float, 32>(qp + c * 32);
                            es::slm_block_store<sycl::half, 32>(q_row + (uint32_t) (c * 32) * 2u, es::simd<sycl::half, 32>(qf));
                        }
                    } else if (!H_LE_8 || lid < 8) {
                        const es::simd<sycl::half, 32> z = 0;
                        #pragma unroll
                        for (int c = 0; c < 8; ++c) {
                            es::slm_block_store<sycl::half, 32>(q_row + (uint32_t) (c * 32) * 2u, z);
                        }
                    }
                }
                es::barrier();

                // Softmax state: 1 head per thread!
                float m_reg = -1e30f;
                float l_reg = 0.0f;

                // Output accumulators:
                //   !H_LE_8: wi_d=lid&7 (32 dims), wi_ho=lid>>3 (8 heads) -> o0 (lo 16 dims), o1 (hi 16 dims) [8 GRFs]
                //    H_LE_8: wi_d=lid&7 (32 dims), wi_ho=lid>>3 (0=lo16, 1=hi16) -> o0 ONLY [4 GRFs]
                const int wi_d  = lid & 7;
                const int wi_ho = lid >> 3;
                es::simd<float, 128> o0 = 0.0f;
                es::simd<float, 128> o1 = 0.0f;

                const int kg_ld    = lid >> 2;  // 0..3 (which 16-key group)
                const int sub_r_ld = lid & 3;   // 0..3 (4 rows within kg_ld)
                const es::simd<uint32_t, 8> vnni_sc_offs(0u, 64u);

                for (int n_base = 0; n_base < n_vis; n_base += 64) {
                    const int tile_n = (n_vis - n_base < 64) ? (n_vis - n_base) : 64;

                    // Load 64 selected indices (4 ints per thread)
                    {
                        es::simd<int32_t, 4> iv;
                        const int j0 = lid * 4;
                        if (sel_row != nullptr) {
                            if (j0 + 4 <= tile_n) {
                                iv = es::block_load<int32_t, 4>(sel_row + n_base + j0);
                            } else {
                                #pragma unroll
                                for (int i = 0; i < 4; ++i) {
                                    iv[i] = (j0 + i < tile_n) ? sel_row[n_base + j0 + i] : -1;
                                }
                            }
                        } else {
                            #pragma unroll
                            for (int i = 0; i < 4; ++i) {
                                iv[i] = (j0 + i < tile_n) ? (n_base + j0 + i) : -1;
                            }
                        }
                        es::slm_block_store<int32_t, 4>(kIdxSlmOff + (uint32_t) j0 * 4u, iv);
                    }
                    es::barrier();

                    // Pre-resolve 4 K row pointers for this thread (avoids resolving 8x in blk loop)
                    es::simd<int32_t, 4> r_ids =
                        es::slm_block_load<int32_t, 4>(kIdxSlmOff + (uint32_t) (kg_ld * 16 + sub_r_ld * 4) * 4u);
                    const uint8_t * k_ptrs[4];
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int gid = r_ids[ri];
                        k_ptrs[ri] = (gid >= 0) ? resolve_kv_row(k_cache, k_ram, kv_res, ring_lo, gid, kRowBytes) : nullptr;
                    }

                    // ---- Phase 1: S = Q @ K^T ----
                    if constexpr (H_LE_8) {
                        // H <= 8 (B580 H=4): 4-way K-split across 2 Q8_0 blocks (64 dims) per barrier!
                        // Only 4 loop iterations, 4 DPAS/thread, 100% EU utilization!
                        const int wi_k  = lid & 3;   // 0..3 (16 keys)
                        const int wi_ks = lid >> 2;  // 0..3 (which 16-dim slice of 64 dims)
                        es::simd<float, 128> s_acc = 0.0f;

                        #pragma unroll
                        for (int blk2 = 0; blk2 < 4; ++blk2) {
                            const int b_even = blk2 * 2;
                            const uint32_t k_slm_g = kWorkSlm + (uint32_t) (kg_ld * 4 * 256) * 2u;
                            #pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                const uint8_t * rp = k_ptrs[ri];
                                const uint32_t r_off = (uint32_t) (sub_r_ld * 4 + ri) * 4u;
                                es::simd<sycl::half, 32> kv0 = 0, kv1 = 0;
                                if (rp != nullptr) {
                                    if constexpr (Mode == 2) {
                                        kv0 = load_q8_blk32_as_half(rp, b_even + 0);
                                        kv1 = load_q8_blk32_as_half(rp, b_even + 1);
                                    } else {
                                        const sycl::half * hp = reinterpret_cast<const sycl::half *>(rp);
                                        kv0 = es::block_load<sycl::half, 32>(hp + (size_t) (b_even * 32));
                                        kv1 = es::block_load<sycl::half, 32>(hp + (size_t) ((b_even + 1) * 32));
                                    }
                                }
                                auto ku0 = kv0.template bit_cast_view<uint32_t>();
                                auto ku1 = kv1.template bit_cast_view<uint32_t>();
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k_slm_g + 0u    + r_off), ku0.template select<8, 1>(0));
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k_slm_g + 512u  + r_off), ku0.template select<8, 1>(8));
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k_slm_g + 1024u + r_off), ku1.template select<8, 1>(0));
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k_slm_g + 1536u + r_off), ku1.template select<8, 1>(8));
                            }
                            es::barrier();

                            es::simd<sycl::half, 128> qa;
                            const int q_dim_off = blk2 * 64 + wi_ks * 16;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                qa.template select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                                    kQSlmOff + (uint32_t) (r * 256 + q_dim_off) * 2u);
                            }
                            auto bk = es::slm_block_load<sycl::half, 256>(
                                kWorkSlm + (uint32_t) ((wi_k * 4 + wi_ks) * 256) * 2u);
                            s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, bk, qa);
                            es::barrier();
                        }

                        // Reduce 4 wi_ks splits into kWorkSlm[0..2047] (8 heads x 64 keys x 4B = 2048B)
                        const int col0 = wi_k * 16;
                        if (wi_ks > 0) {
                            const uint32_t slot_off = kWorkSlm + (uint32_t) wi_ks * 2048u;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                es::slm_block_store<float, 16>(
                                    slot_off + (uint32_t) (r * 64 + col0) * 4u,
                                    s_acc.template select<16, 1>(r * 16));
                            }
                        }
                        es::barrier();
                        if (wi_ks == 0) {
                            es::simd<int, 16> cidx(col0, 1);
                            es::simd_mask<16> oob = (cidx >= tile_n);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const uint32_t roff = (uint32_t) (r * 64 + col0) * 4u;
                                es::simd<float, 16> s = s_acc.template select<16, 1>(r * 16);
                                s += es::slm_block_load<float, 16>(kWorkSlm + 2048u + roff);
                                s += es::slm_block_load<float, 16>(kWorkSlm + 4096u + roff);
                                s += es::slm_block_load<float, 16>(kWorkSlm + 6144u + roff);
                                s *= attn_scale;
                                if (col0 + 16 > tile_n) s.merge(-1e30f, oob);
                                es::slm_block_store<float, 16>(kWorkSlm + roff, s);
                            }
                        }
                        es::barrier();
                    } else {
                        // H = 9..16 (B70 H=12): 4 key-tiles x 2 head-tiles x 2 K-halves (lo/hi 16 dims)
                        const int wi_k  = lid & 3;
                        const int wi_h  = (lid >> 2) & 1;
                        const int wi_ks = lid >> 3;  // 0=lo16, 1=hi16
                        es::simd<float, 128> s_acc = 0.0f;

                        #pragma unroll
                        for (int blk = 0; blk < 8; ++blk) {
                            const uint32_t k0_base = kWorkSlm + (uint32_t) ((kg_ld * 2 + 0) * 256) * 2u;
                            const uint32_t k1_base = kWorkSlm + (uint32_t) ((kg_ld * 2 + 1) * 256) * 2u;
                            #pragma unroll
                            for (int ri = 0; ri < 4; ++ri) {
                                const uint8_t * rp = k_ptrs[ri];
                                const uint32_t r_off = (uint32_t) (sub_r_ld * 4 + ri) * 4u;
                                es::simd<sycl::half, 32> kv = 0;
                                if (rp != nullptr) {
                                    if constexpr (Mode == 2) {
                                        kv = load_q8_blk32_as_half(rp, blk);
                                    } else {
                                        kv = es::block_load<sycl::half, 32>(
                                            reinterpret_cast<const sycl::half *>(rp) + (size_t) (blk * 32));
                                    }
                                }
                                auto ku = kv.template bit_cast_view<uint32_t>();
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k0_base + r_off), ku.template select<8, 1>(0));
                                es::slm_scatter<uint32_t, 8>(vnni_sc_offs + (k1_base + r_off), ku.template select<8, 1>(8));
                            }
                            es::barrier();

                            es::simd<sycl::half, 128> qa;
                            const int q_dim_off = blk * 32 + wi_ks * 16;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                qa.template select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                                    kQSlmOff + (uint32_t) ((wi_h * 8 + r) * 256 + q_dim_off) * 2u);
                            }
                            auto bk = es::slm_block_load<sycl::half, 256>(
                                kWorkSlm + (uint32_t) ((wi_k * 2 + wi_ks) * 256) * 2u);
                            s_acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(s_acc, bk, qa);
                            es::barrier();
                        }

                        const int col0 = wi_k * 16;
                        if (wi_ks == 0) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                es::slm_block_store<float, 16>(
                                    kSRedOff + (uint32_t) ((wi_h * 8 + r) * 64 + col0) * 4u,
                                    s_acc.template select<16, 1>(r * 16));
                            }
                        }
                        es::barrier();
                        if (wi_ks == 1) {
                            es::simd<int, 16> cidx(col0, 1);
                            es::simd_mask<16> oob = (cidx >= tile_n);
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                const uint32_t roff = (uint32_t) ((wi_h * 8 + r) * 64 + col0) * 4u;
                                es::simd<float, 16> s = (s_acc.template select<16, 1>(r * 16) +
                                                         es::slm_block_load<float, 16>(kSRedOff + roff)) * attn_scale;
                                if (col0 + 16 > tile_n) s.merge(-1e30f, oob);
                                es::slm_block_store<float, 16>(kWorkSlm + roff, s);
                            }
                        }
                        es::barrier();
                    }

                    // ---- Phase 2: Online Softmax (1 head per thread!) ----
                    {
                        float a = 1.0f;
                        es::simd<sycl::half, 64> ph = 0;
                        if (lid < H) {
                            es::simd<float, 64> sv = es::slm_block_load<float, 64>(kWorkSlm + (uint32_t) (lid * 64) * 4u);
                            float m_tile = es::hmax<float>(sv);
                            float m_old  = m_reg;
                            float m_new  = (m_tile > m_old) ? m_tile : m_old;
                            a = (m_old > -1e29f) ? mqa_expf(m_old - m_new) : 0.0f;
                            m_reg = m_new;
                            es::simd<float, 64> pv = es::exp(sv - m_new);
                            l_reg = l_reg * a + es::reduce<float>(pv, std::plus<>{});
                            ph = es::simd<sycl::half, 64>(pv);
                        }
                        if (!H_LE_8 || lid < 8) {
                            es::slm_block_store<sycl::half, 64>(kPSlmOff + (uint32_t) (lid * 64) * 2u, ph);
                            es::slm_scalar_store<float>(kASlmOff + (uint32_t) lid * 4u, a);
                        }
                    }
                    es::barrier();

                    // ---- Phase 3: Rescale O & P @ V (single Q8_0 V load + contiguous VNNI-2 store!) ----
                    {
                        const uint32_t a_off = H_LE_8 ? kASlmOff : (kASlmOff + (uint32_t) (wi_ho * 8) * 4u);
                        es::simd<float, 8> a8 = es::slm_block_load<float, 8>(a_off);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            const float av = a8[r];
                            o0.template select<16, 1>(r * 16) *= av;
                            if constexpr (!H_LE_8) {
                                o1.template select<16, 1>(r * 16) *= av;
                            }
                        }
                    }

                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        if (sub * 16 >= tile_n) break;
                        es::simd<int32_t, 8> v_ids =
                            es::slm_block_load<int32_t, 8>(kIdxSlmOff + (uint32_t) (sub * 16 + wi_ho * 8) * 4u);
                        es::simd<sycl::half, 128> v0_p = 0, v1_p = 0;
                        #pragma unroll
                        for (int k2 = 0; k2 < 4; ++k2) {
                            const int g0 = v_ids[k2 * 2 + 0];
                            const int g1 = v_ids[k2 * 2 + 1];
                            es::simd<sycl::half, 32> r0 = 0, r1 = 0;
                            if (g0 >= 0) {
                                const uint8_t * rp = resolve_kv_row(v_cache, v_ram, kv_res, ring_lo, g0, kRowBytes);
                                if constexpr (Mode == 2) r0 = load_q8_blk32_as_half(rp, wi_d);
                                else r0 = es::block_load<sycl::half, 32>(reinterpret_cast<const sycl::half *>(rp) + (size_t) (wi_d * 32));
                            }
                            if (g1 >= 0) {
                                const uint8_t * rp = resolve_kv_row(v_cache, v_ram, kv_res, ring_lo, g1, kRowBytes);
                                if constexpr (Mode == 2) r1 = load_q8_blk32_as_half(rp, wi_d);
                                else r1 = es::block_load<sycl::half, 32>(reinterpret_cast<const sycl::half *>(rp) + (size_t) (wi_d * 32));
                            }
                            auto d0 = v0_p.template select<32, 1>(k2 * 32);
                            d0.template select<16, 2>(0) = r0.template select<16, 1>(0);
                            d0.template select<16, 2>(1) = r1.template select<16, 1>(0);
                            auto d1 = v1_p.template select<32, 1>(k2 * 32);
                            d1.template select<16, 2>(0) = r0.template select<16, 1>(16);
                            d1.template select<16, 2>(1) = r1.template select<16, 1>(16);
                        }
                        es::slm_block_store<sycl::half, 128>(
                            kWorkSlm + (uint32_t) ((wi_d * 2 + 0) * 256 + wi_ho * 128) * 2u, v0_p);
                        es::slm_block_store<sycl::half, 128>(
                            kWorkSlm + (uint32_t) ((wi_d * 2 + 1) * 256 + wi_ho * 128) * 2u, v1_p);
                        es::barrier();

                        es::simd<sycl::half, 128> p_tile;
                        const int h_base = H_LE_8 ? 0 : (wi_ho * 8);
                        #pragma unroll
                        for (int r = 0; r < 8; ++r) {
                            p_tile.template select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                                kPSlmOff + (uint32_t) ((h_base + r) * 64 + sub * 16) * 2u);
                        }
                        if constexpr (H_LE_8) {
                            auto bv = es::slm_block_load<sycl::half, 256>(
                                kWorkSlm + (uint32_t) ((wi_d * 2 + wi_ho) * 256) * 2u);
                            o0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o0, bv, p_tile);
                        } else {
                            auto bv0 = es::slm_block_load<sycl::half, 256>(
                                kWorkSlm + (uint32_t) ((wi_d * 2 + 0) * 256) * 2u);
                            auto bv1 = es::slm_block_load<sycl::half, 256>(
                                kWorkSlm + (uint32_t) ((wi_d * 2 + 1) * 256) * 2u);
                            o0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o0, bv0, p_tile);
                            o1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(o1, bv1, p_tile);
                        }
                        es::barrier();
                    }
                }

                // ---- Phase 4: Normalize & Store O ----
                if (!H_LE_8 || lid < 8) {
                    es::slm_scalar_store<float>(kLSlmOff + (uint32_t) lid * 4u, l_reg);
                }
                es::barrier();

                if constexpr (H_LE_8) {
                    es::simd<float, 8> l8 = es::slm_block_load<float, 8>(kLSlmOff);
                    const int d_off = wi_d * 32 + wi_ho * 16;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        if (r < H) {
                            const float lv = l8[r];
                            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                            float * dst = out + ((size_t) tok * (size_t) H + (size_t) r) * 256u + (size_t) d_off;
                            es::block_store<float, 16>(dst, o0.template select<16, 1>(r * 16) * inv_l);
                        }
                    }
                } else {
                    es::simd<float, 8> l8 = es::slm_block_load<float, 8>(kLSlmOff + (uint32_t) (wi_ho * 8) * 4u);
                    const int d_off = wi_d * 32;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int hh = wi_ho * 8 + r;
                        if (hh < H) {
                            const float lv = l8[r];
                            const float inv_l = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
                            float * dst = out + ((size_t) tok * (size_t) H + (size_t) hh) * 256u + (size_t) d_off;
                            es::block_store<float, 16>(dst + 0,  o0.template select<16, 1>(r * 16) * inv_l);
                            es::block_store<float, 16>(dst + 16, o1.template select<16, 1>(r * 16) * inv_l);
                        }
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
    if (H <= 8) {
        launch_mqa_flash_sparse_256_xe2_impl<Mode, true>(q, q_in, k_cache, v_cache, sel, out, H, T, topk,
                                                         attn_scale, n_vis_base, k_ram, v_ram, kv_res, ring_lo);
    } else {
        launch_mqa_flash_sparse_256_xe2_impl<Mode, false>(q, q_in, k_cache, v_cache, sel, out, H, T, topk,
                                                          attn_scale, n_vis_base, k_ram, v_ram, kv_res, ring_lo);
    }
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
