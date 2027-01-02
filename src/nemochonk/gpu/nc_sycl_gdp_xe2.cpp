#include "nc_sycl_gdp_xe2.h"

#include <sycl/ext/intel/esimd.hpp>
#include <cmath>
#include <cstdint>
#include <functional>

namespace nc_sycl {

namespace es = sycl::ext::intel::esimd;
using es::simd;

static constexpr int    kGdpWyCT        = 16;
// Compact Xe2 WY block layout (42,624 B = 10,656 floats vs 18,240 floats):
// Khat/Qhat/Wk/Wq stored directly as FP16 (wy_state only consumes them as FP16), cutting VRAM traffic by 41.6%.
static constexpr size_t kGdpWyBlkBytesXe2 = 42624u;
static constexpr size_t kGdpWyKhatOff     = 0u;      // 48 * 128 half  = 12,288 B
static constexpr size_t kGdpWyQhatOff     = 12288u;  // 16 * 128 half  =  4,096 B
static constexpr size_t kGdpWyWkOff       = 16384u;  // 48 * 128 half  = 12,288 B
static constexpr size_t kGdpWyWqOff       = 28672u;  // 16 *  48 half  =  1,536 B
static constexpr size_t kGdpWyUvOff       = 30208u;  // 48 *  64 float = 12,288 B
static constexpr size_t kGdpWyEgOff       = 42496u;  // 16       float =     64 B
static constexpr size_t kGdpWyDcOff       = 42560u;  // 16       float =     64 B

static SYCL_ESIMD_FUNCTION inline simd<sycl::half, 256> pack_b_vnni2_16x16(simd<sycl::half, 256> src) {
    simd<sycl::half, 256> dst;
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) {
        dst.select<16, 2>(k2 * 32 + 0) = src.select<16, 1>((2 * k2 + 0) * 16);
        dst.select<16, 2>(k2 * 32 + 1) = src.select<16, 1>((2 * k2 + 1) * 16);
    }
    return dst;
}

static SYCL_ESIMD_FUNCTION inline simd<sycl::half, 256> pack_bt_vnni2_16x16(simd<sycl::half, 256> src) {
    auto src32 = src.template bit_cast_view<uint32_t>();
    simd<uint32_t, 128> dst32;
    #pragma unroll
    for (int k2 = 0; k2 < 8; ++k2) {
        dst32.select<16, 1>(k2 * 16) = src32.select<16, 8>(k2);
    }
    return dst32.template bit_cast_view<sycl::half>().read();
}

// =============================================================================
// Stage 1: Xe2 ESIMD XMX FP16 GDP WY Matrix Kernel
// =============================================================================
void launch_gdp_wy_mat_xe2_f16(
    sycl::queue &q,
    const float *conv,
    const float *decay_log,
    const float *beta_log,
    const float *ssm_a,
    const float *dt_bias,
    float *wy_base,
    int G, int Vh, int T)
{
    const int nch = (T + kGdpWyCT - 1) / kGdpWyCT;
    constexpr int WG = 16;
    sycl::nd_range<2> ndr({(size_t)nch, (size_t)G * WG}, {1, (size_t)WG});

    q.parallel_for(ndr, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        // SLM layout (41,088 B -> 41,216 B):
        //   0..16383:     KQ_f16 [64, 128] half (16384 B)
        //   16384..25599: AM_f32 [48, 48] float (9216 B)
        //   25600..34815: TI_f32 [48, 48] float (9216 B)
        //   34816..39423: TI_f16 [48, 48] half  (4608 B)
        //   39424..41087: meta + reduction scratch:
        //     gv[16]  @ 39424 (64)
        //     bv[48]  @ 39488 (192)
        //     eG[16]  @ 39680 (64)
        //     bw[48]  @ 39744 (192)
        //     D[256]  @ 39936 (1024)
        //     sc1[16] @ 40960 (64)
        //     sc2[16] @ 41024 (64)
        constexpr uint32_t KQ_OFF  = 0;
        constexpr uint32_t AM_F32  = 16384;
        constexpr uint32_t TI_F32  = 25600;
        constexpr uint32_t TI_F16  = 34816;
        constexpr uint32_t GV_OFF  = 39424;
        constexpr uint32_t BV_OFF  = 39488;
        constexpr uint32_t EG_OFF  = 39680;
        constexpr uint32_t BW_OFF  = 39744;
        constexpr uint32_t D_OFF   = 39936;
        constexpr uint32_t SC1_OFF = 40960;
        constexpr uint32_t SC2_OFF = 41024;
        es::slm_init<41216>();

        const int c    = (int)it.get_group(0);
        const int head = (int)it.get_group(1);
        const int lid  = (int)it.get_local_id(1);
        const int t0   = c * kGdpWyCT;
        if (t0 >= T) return;
        const int Cc   = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
        const int Mc   = 3 * Cc;

        const int d     = G * 128;
        const int dv    = G * Vh;
        const int v_off = d + 3 * d;
        const int ch    = v_off + 3 * dv;

        uint8_t *blk_b     = reinterpret_cast<uint8_t *>(wy_base) + ((size_t)c * (size_t)G + (size_t)head) * kGdpWyBlkBytesXe2;
        sycl::half *Khat_h = reinterpret_cast<sycl::half *>(blk_b + kGdpWyKhatOff);
        sycl::half *Qhat_h = reinterpret_cast<sycl::half *>(blk_b + kGdpWyQhatOff);
        sycl::half *Wk_h   = reinterpret_cast<sycl::half *>(blk_b + kGdpWyWkOff);
        sycl::half *Wq_h   = reinterpret_cast<sycl::half *>(blk_b + kGdpWyWqOff);
        float *Uv_g        = reinterpret_cast<float *>(blk_b + kGdpWyUvOff);
        float *eG_g        = reinterpret_cast<float *>(blk_b + kGdpWyEgOff);
        float *dC_g        = reinterpret_cast<float *>(blk_b + kGdpWyDcOff);

        // Phase 0: Normalize 48 K rows + 16 Q rows (each WI handles 3 K + 1 Q)
        const float inv_sqrt_k = 1.0f / std::sqrt(128.0f);
        #pragma unroll
        for (int s = 0; s < 3; ++s) {
            const int r = lid + s * 16;
            const int tau = r / 3;
            const int step = r - tau * 3;
            simd<float, 32> v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (tau < Cc) {
                const float *kp = conv + (size_t)(t0 + tau) * ch + (size_t)d + (size_t)step * d + head * 128;
                v0 = es::block_load<float, 32>(kp + 0);
                v1 = es::block_load<float, 32>(kp + 32);
                v2 = es::block_load<float, 32>(kp + 64);
                v3 = es::block_load<float, 32>(kp + 96);
                float ks = es::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
                float inv = 1.0f / std::sqrt(ks + 1e-6f);
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            simd<sycl::half, 32> h0 = es::convert<sycl::half>(v0);
            simd<sycl::half, 32> h1 = es::convert<sycl::half>(v1);
            simd<sycl::half, 32> h2 = es::convert<sycl::half>(v2);
            simd<sycl::half, 32> h3 = es::convert<sycl::half>(v3);
            es::block_store<sycl::half, 32>(Khat_h + (size_t)r * 128 + 0, h0);
            es::block_store<sycl::half, 32>(Khat_h + (size_t)r * 128 + 32, h1);
            es::block_store<sycl::half, 32>(Khat_h + (size_t)r * 128 + 64, h2);
            es::block_store<sycl::half, 32>(Khat_h + (size_t)r * 128 + 96, h3);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)(r * 128 + 0) * 2u, h0);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)(r * 128 + 32) * 2u, h1);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)(r * 128 + 64) * 2u, h2);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)(r * 128 + 96) * 2u, h3);
        }
        {
            const int tau = lid;
            simd<float, 32> v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            if (tau < Cc) {
                const float *qp = conv + (size_t)(t0 + tau) * ch + head * 128;
                v0 = es::block_load<float, 32>(qp + 0);
                v1 = es::block_load<float, 32>(qp + 32);
                v2 = es::block_load<float, 32>(qp + 64);
                v3 = es::block_load<float, 32>(qp + 96);
                float qs = es::reduce<float>(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3, std::plus<>{});
                float inv = (1.0f / std::sqrt(qs + 1e-6f)) * inv_sqrt_k;
                v0 *= inv; v1 *= inv; v2 *= inv; v3 *= inv;
            }
            simd<sycl::half, 32> h0 = es::convert<sycl::half>(v0);
            simd<sycl::half, 32> h1 = es::convert<sycl::half>(v1);
            simd<sycl::half, 32> h2 = es::convert<sycl::half>(v2);
            simd<sycl::half, 32> h3 = es::convert<sycl::half>(v3);
            es::block_store<sycl::half, 32>(Qhat_h + (size_t)tau * 128 + 0, h0);
            es::block_store<sycl::half, 32>(Qhat_h + (size_t)tau * 128 + 32, h1);
            es::block_store<sycl::half, 32>(Qhat_h + (size_t)tau * 128 + 64, h2);
            es::block_store<sycl::half, 32>(Qhat_h + (size_t)tau * 128 + 96, h3);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)((48 + tau) * 128 + 0) * 2u, h0);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)((48 + tau) * 128 + 32) * 2u, h1);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)((48 + tau) * 128 + 64) * 2u, h2);
            es::slm_block_store<sycl::half, 32>(KQ_OFF + (uint32_t)((48 + tau) * 128 + 96) * 2u, h3);
        }

        // gv[16] & bv[48]
        {
            float gv_val = 0.0f;
            if (lid < Cc) {
                float dl = decay_log[(size_t)(t0 + lid) * G + head] + dt_bias[head];
                float sp = dl > 20.0f ? dl : std::log1p(std::exp(dl));
                float g = ssm_a[head] * sp;
                gv_val = g > -80.0f ? g : -80.0f;
            }
            es::slm_scalar_store<float>(GV_OFF + (uint32_t)lid * 4u, gv_val);

            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                int idx = lid + s * 16;
                int tau = idx / 3;
                int step = idx - tau * 3;
                float bval = 0.0f;
                if (tau < Cc) {
                    float bl = beta_log[(size_t)(t0 + tau) * (G * 3) + step * G + head];
                    bval = 1.0f / (1.0f + std::exp(-bl));
                }
                es::slm_scalar_store<float>(BV_OFF + (uint32_t)idx * 4u, bval);
            }
        }
        es::barrier();

        // D[16, 16], eG[16], dC[16]
        {
            const int tau = lid;
            simd<float, 16> drow = 0.0f;
            float eg = 0.0f;
            if (tau < Cc) {
                simd<float, 16> gv_all = es::slm_block_load<float, 16>(GV_OFF);
                drow[tau] = 1.0f;
                float sr = 0.0f;
                for (int sig = tau - 1; sig >= 0; --sig) {
                    sr += gv_all[sig + 1];
                    drow[sig] = std::exp(sr);
                }
                eg = std::exp(sr + (float)gv_all[0]);
                if (tau == Cc - 1) {
                    es::block_store<float, 16>(dC_g, drow);
                }
            }
            es::slm_block_store<float, 16>(D_OFF + (uint32_t)(tau * 16) * 4u, drow);
            es::slm_scalar_store<float>(EG_OFF + (uint32_t)tau * 4u, eg);
            eG_g[tau] = eg;
        }
        es::barrier();

        // bw[48] = bv[idx] * eG[idx / 3]
        {
            simd<float, 16> eg_all = es::slm_block_load<float, 16>(EG_OFF);
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                int idx = lid + s * 16;
                float bv = es::slm_scalar_load<float>(BV_OFF + (uint32_t)idx * 4u);
                es::slm_scalar_store<float>(BW_OFF + (uint32_t)idx * 4u, bv * (float)eg_all[idx / 3]);
            }
        }
        es::barrier();

        // Phase 1: [Khat; Qhat] (64 x 128) * Khat^T (128 x 48) -> 64 x 48 (Khat/Qhat are L2-normalized <= 1)
        auto compute_p1_tile = [&](int m_tile, int n_tile) SYCL_ESIMD_FUNCTION {
            simd<float, 128> acc = 0.0f;
            for (int k0 = 0; k0 < 128; k0 += 16) {
                simd<sycl::half, 128> A;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                        KQ_OFF + (uint32_t)((m_tile * 8 + r) * 128 + k0) * 2u);
                }
                simd<sycl::half, 256> B_raw;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    B_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                        KQ_OFF + (uint32_t)((n_tile * 16 + r) * 128 + k0) * 2u);
                }
                acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, pack_bt_vnni2_16x16(B_raw), A);
            }
            const int c0 = n_tile * 16;
            if (m_tile < 6) {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int gr = m_tile * 8 + r;
                    const int tr = gr / 3;
                    const float br = es::slm_scalar_load<float>(BV_OFF + (uint32_t)gr * 4u);
                    simd<float, 16> drow = es::slm_block_load<float, 16>(D_OFF + (uint32_t)(tr * 16) * 4u);
                    simd<float, 16> row = acc.select<16, 1>(r * 16);
                    simd<float, 16> out = 0.0f;
                    if (gr < Mc) {
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int col = c0 + j;
                            if (col < gr) {
                                out[j] = br * (float)drow[col / 3] * (float)row[j];
                            }
                        }
                    }
                    es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(gr * 48 + c0) * 4u, out);
                }
            } else {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tau = (m_tile - 6) * 8 + r;
                    simd<float, 16> drow = es::slm_block_load<float, 16>(D_OFF + (uint32_t)(tau * 16) * 4u);
                    simd<float, 16> row = acc.select<16, 1>(r * 16);
                    simd<float, 16> out = 0.0f;
                    if (tau < Cc) {
                        const int lim = 3 * tau + 2;
                        #pragma unroll
                        for (int j = 0; j < 16; ++j) {
                            const int col = c0 + j;
                            if (col <= lim) {
                                out[j] = (float)drow[col / 3] * (float)row[j];
                            }
                        }
                    }
                    es::block_store<sycl::half, 16>(Wq_h + (size_t)tau * 48 + c0, es::convert<sycl::half>(out));
                }
            }
        };

        compute_p1_tile(lid & 7, lid >> 3);
        if (lid < 8) {
            compute_p1_tile(lid, 2);
        }
        es::barrier();

        // Phase 2: TI = (I + A)^-1 via 3x16 block triangular inverse (exact FP32)
        #pragma unroll
        for (int blk_i = 0; blk_i < 3; ++blk_i) {
            const int b0 = blk_i * 16;
            const int gc = b0 + lid;
            for (int r = 0; r < lid; ++r) {
                es::slm_scalar_store<float>(TI_F32 + (uint32_t)((b0 + r) * 48 + gc) * 4u, 0.0f);
            }
            es::slm_scalar_store<float>(TI_F32 + (uint32_t)(gc * 48 + gc) * 4u, (gc < Mc) ? 1.0f : 0.0f);
            for (int r = lid + 1; r < 16; ++r) {
                const int gr = b0 + r;
                float val = 0.0f;
                if (gr < Mc) {
                    float s_ = 0.0f;
                    for (int s = lid; s < r; ++s) {
                        s_ += es::slm_scalar_load<float>(AM_F32 + (uint32_t)(gr * 48 + b0 + s) * 4u)
                            * es::slm_scalar_load<float>(TI_F32 + (uint32_t)((b0 + s) * 48 + gc) * 4u);
                    }
                    val = -s_;
                }
                es::slm_scalar_store<float>(TI_F32 + (uint32_t)(gr * 48 + gc) * 4u, val);
            }
        }
        es::barrier();

        {
            const int ty = lid;
            simd<float, 16> x10 = 0.0f, x21 = 0.0f;
            simd<float, 16> b10 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)((16 + ty) * 48 + 0) * 4u);
            simd<float, 16> b21 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)((32 + ty) * 48 + 16) * 4u);
            for (int s = 0; s < 16; ++s) {
                simd<float, 16> t00_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(s * 48 + 0) * 4u);
                simd<float, 16> t11_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((16 + s) * 48 + 16) * 4u);
                x10 += (float)b10[s] * t00_s;
                x21 += (float)b21[s] * t11_s;
            }
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)(ty * 48 + 16) * 4u, x10);
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)(ty * 48 + 32) * 4u, x21);
        }
        es::barrier();

        {
            const int ty = lid;
            simd<float, 16> t10 = 0.0f, t21 = 0.0f;
            simd<float, 16> t11 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((16 + ty) * 48 + 16) * 4u);
            simd<float, 16> t22 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((32 + ty) * 48 + 32) * 4u);
            for (int s = 0; s <= ty; ++s) {
                simd<float, 16> x10_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(s * 48 + 16) * 4u);
                simd<float, 16> x21_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(s * 48 + 32) * 4u);
                t10 += (float)t11[s] * x10_s;
                t21 += (float)t22[s] * x21_s;
            }
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)((16 + ty) * 48 + 0) * 4u, -t10);
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)((32 + ty) * 48 + 16) * 4u, -t21);
        }
        es::barrier();

        {
            const int ty = lid;
            simd<float, 16> x20 = 0.0f;
            simd<float, 16> b20 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)((32 + ty) * 48 + 0) * 4u);
            simd<float, 16> b21 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)((32 + ty) * 48 + 16) * 4u);
            for (int s = 0; s < 16; ++s) {
                simd<float, 16> t00_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(s * 48 + 0) * 4u);
                simd<float, 16> t10_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((16 + s) * 48 + 0) * 4u);
                x20 += (float)b20[s] * t00_s + (float)b21[s] * t10_s;
            }
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)((16 + ty) * 48 + 32) * 4u, x20);
        }
        es::barrier();

        {
            const int ty = lid;
            simd<float, 16> t20 = 0.0f;
            simd<float, 16> t22 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((32 + ty) * 48 + 32) * 4u);
            for (int s = 0; s <= ty; ++s) {
                simd<float, 16> x20_s = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)((16 + s) * 48 + 32) * 4u);
                t20 += (float)t22[s] * x20_s;
            }
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)((32 + ty) * 48 + 0) * 4u, -t20);
        }
        es::barrier();

        {
            const int ty = lid;
            simd<float, 16> z = 0.0f;
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)(ty * 48 + 16) * 4u, z);
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)(ty * 48 + 32) * 4u, z);
            es::slm_block_store<float, 16>(TI_F32 + (uint32_t)((16 + ty) * 48 + 32) * 4u, z);
        }
        es::barrier();

        // Phase 3a: Wk[48, 128] = (TI * diag(bw))[48, 48] * Khat[48, 128]
        // Compute max-abs of TI * bw for overflow-free FP16 scaling
        float ti_bw_scale = 1.0f;
        {
            simd<float, 16> bw0 = es::slm_block_load<float, 16>(BW_OFF + 0u);
            simd<float, 16> bw1 = es::slm_block_load<float, 16>(BW_OFF + 64u);
            simd<float, 16> bw2 = es::slm_block_load<float, 16>(BW_OFF + 128u);
            float lmax = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int r = lid + s * 16;
                simd<float, 16> t0 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 0) * 4u) * bw0;
                simd<float, 16> t1 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 16) * 4u) * bw1;
                simd<float, 16> t2 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 32) * 4u) * bw2;
                float m = es::hmax<float>(es::max(es::max(es::abs(t0), es::abs(t1)), es::abs(t2)));
                if (m > lmax) lmax = m;
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 0) * 4u, t0);
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 16) * 4u, t1);
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 32) * 4u, t2);
            }
            es::slm_scalar_store<float>(SC1_OFF + (uint32_t)lid * 4u, lmax);
            es::barrier();
            float gmax = es::hmax<float>(es::slm_block_load<float, 16>(SC1_OFF));
            ti_bw_scale = (gmax > 1e-6f) ? (gmax * (1.0f / 256.0f)) : 1.0f;
            float inv_s = 1.0f / ti_bw_scale;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int r = lid + s * 16;
                simd<float, 16> t0 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 0) * 4u) * inv_s;
                simd<float, 16> t1 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 16) * 4u) * inv_s;
                simd<float, 16> t2 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 32) * 4u) * inv_s;
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 0) * 2u, es::convert<sycl::half>(t0));
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 16) * 2u, es::convert<sycl::half>(t1));
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 32) * 2u, es::convert<sycl::half>(t2));
            }
        }
        es::barrier();

        {
            const int n_tile = lid & 7;
            const int m_base = (lid >> 3) * 3;
            simd<float, 128> acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                simd<sycl::half, 256> B_raw;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    B_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                        KQ_OFF + (uint32_t)((kb * 16 + r) * 128 + n_tile * 16) * 2u);
                }
                simd<sycl::half, 256> B = pack_b_vnni2_16x16(B_raw);

                auto load_A = [&](int mt) SYCL_ESIMD_FUNCTION {
                    simd<sycl::half, 128> A;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            TI_F16 + (uint32_t)((mt * 8 + r) * 48 + kb * 16) * 2u);
                    }
                    return A;
                };
                acc0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc0, B, load_A(m_base + 0));
                acc1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc1, B, load_A(m_base + 1));
                acc2 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc2, B, load_A(m_base + 2));
            }
            acc0 *= ti_bw_scale;
            acc1 *= ti_bw_scale;
            acc2 *= ti_bw_scale;
            auto store_wk = [&](int mt, simd<float, 128> &acc) SYCL_ESIMD_FUNCTION {
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::block_store<sycl::half, 16>(
                        Wk_h + (size_t)(mt * 8 + r) * 128 + n_tile * 16,
                        es::convert<sycl::half>(simd<float, 16>(acc.select<16, 1>(r * 16))));
                }
            };
            store_wk(m_base + 0, acc0);
            store_wk(m_base + 1, acc1);
            store_wk(m_base + 2, acc2);
        }
        es::barrier();

        // Phase 3b: Uv[48, 64] = (TI * diag(bv))[48, 48] * V[48, 64]
        // Dynamically scale BOTH TI*bv and V to prevent any FP16 overflow/underflow!
        float uv_scale = 1.0f;
        {
            simd<float, 16> bv0 = es::slm_block_load<float, 16>(BV_OFF + 0u);
            simd<float, 16> bv1 = es::slm_block_load<float, 16>(BV_OFF + 64u);
            simd<float, 16> bv2 = es::slm_block_load<float, 16>(BV_OFF + 128u);
            float lmax_ti = 0.0f;
            float lmax_v  = 0.0f;
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int r = lid + s * 16;
                simd<float, 16> ti0 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 0) * 4u) * bv0;
                simd<float, 16> ti1 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 16) * 4u) * bv1;
                simd<float, 16> ti2 = es::slm_block_load<float, 16>(TI_F32 + (uint32_t)(r * 48 + 32) * 4u) * bv2;
                float mt = es::hmax<float>(es::max(es::max(es::abs(ti0), es::abs(ti1)), es::abs(ti2)));
                if (mt > lmax_ti) lmax_ti = mt;
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 0) * 4u, ti0);
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 16) * 4u, ti1);
                es::slm_block_store<float, 16>(AM_F32 + (uint32_t)(r * 48 + 32) * 4u, ti2);

                const int tau = r / 3;
                const int step = r - tau * 3;
                simd<float, 32> v0 = 0.0f, v1 = 0.0f;
                if (tau < Cc) {
                    const float *vp = conv + (size_t)(t0 + tau) * ch + (size_t)v_off + (size_t)step * dv + head * Vh;
                    v0 = es::block_load<float, 32>(vp + 0);
                    v1 = es::block_load<float, 32>(vp + 32);
                }
                float mv = es::hmax<float>(es::max(es::abs(v0), es::abs(v1)));
                if (mv > lmax_v) lmax_v = mv;
                // Store V_f32 temporarily in KQ_OFF (16384 B >= 48*64*4 = 12288 B!)
                es::slm_block_store<float, 32>(KQ_OFF + (uint32_t)(r * 64 + 0) * 4u, v0);
                es::slm_block_store<float, 32>(KQ_OFF + (uint32_t)(r * 64 + 32) * 4u, v1);
            }
            es::slm_scalar_store<float>(SC1_OFF + (uint32_t)lid * 4u, lmax_ti);
            es::slm_scalar_store<float>(SC2_OFF + (uint32_t)lid * 4u, lmax_v);
            es::barrier();

            float gmax_ti = es::hmax<float>(es::slm_block_load<float, 16>(SC1_OFF));
            float gmax_v  = es::hmax<float>(es::slm_block_load<float, 16>(SC2_OFF));
            float s_ti = (gmax_ti > 1e-6f) ? (gmax_ti * (1.0f / 256.0f)) : 1.0f;
            float s_v  = (gmax_v  > 1e-6f) ? (gmax_v  * (1.0f / 256.0f)) : 1.0f;
            uv_scale = s_ti * s_v;
            float inv_ti = 1.0f / s_ti;
            float inv_v  = 1.0f / s_v;

            // Convert TI*bv -> TI_F16, and V_f32 -> TI_F32 (no longer needed! 9216 B >= 6144 B!)
            #pragma unroll
            for (int s = 0; s < 3; ++s) {
                const int r = lid + s * 16;
                simd<float, 16> t0 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 0) * 4u) * inv_ti;
                simd<float, 16> t1 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 16) * 4u) * inv_ti;
                simd<float, 16> t2 = es::slm_block_load<float, 16>(AM_F32 + (uint32_t)(r * 48 + 32) * 4u) * inv_ti;
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 0) * 2u, es::convert<sycl::half>(t0));
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 16) * 2u, es::convert<sycl::half>(t1));
                es::slm_block_store<sycl::half, 16>(TI_F16 + (uint32_t)(r * 48 + 32) * 2u, es::convert<sycl::half>(t2));

                simd<float, 32> v0 = es::slm_block_load<float, 32>(KQ_OFF + (uint32_t)(r * 64 + 0) * 4u) * inv_v;
                simd<float, 32> v1 = es::slm_block_load<float, 32>(KQ_OFF + (uint32_t)(r * 64 + 32) * 4u) * inv_v;
                es::slm_block_store<sycl::half, 32>(TI_F32 + (uint32_t)(r * 64 + 0) * 2u, es::convert<sycl::half>(v0));
                es::slm_block_store<sycl::half, 32>(TI_F32 + (uint32_t)(r * 64 + 32) * 2u, es::convert<sycl::half>(v1));
            }
        }
        es::barrier();

        auto compute_uv_tile = [&](int mt, int nt) SYCL_ESIMD_FUNCTION {
            simd<float, 128> acc = 0.0f;
            #pragma unroll
            for (int kb = 0; kb < 3; ++kb) {
                simd<sycl::half, 128> A;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                        TI_F16 + (uint32_t)((mt * 8 + r) * 48 + kb * 16) * 2u);
                }
                simd<sycl::half, 256> B_raw;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    B_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                        TI_F32 + (uint32_t)((kb * 16 + r) * 64 + nt * 16) * 2u);
                }
                acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, pack_b_vnni2_16x16(B_raw), A);
            }
            acc *= uv_scale;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                es::block_store<float, 16>(
                    Uv_g + (size_t)(mt * 8 + r) * Vh + nt * 16,
                    acc.select<16, 1>(r * 16));
            }
        };
        {
            const int nt = lid & 3;
            const int mg = lid >> 2;
            compute_uv_tile(mg, nt);
            if (mg < 2) {
                compute_uv_tile(mg + 4, nt);
            }
        }
    });
}

// =============================================================================
// Stage 2: Xe2 ESIMD XMX FP16 GDP WY State Recurrence Kernel
// Full FP32 state S[32, 128] in SLM + dynamic max-abs FP16 scaling on S, Wk, U.
// =============================================================================
void launch_gdp_wy_state_xe2_f16(
    sycl::queue &q,
    const float *wy_base,
    float *S,
    float *o_all,
    int G, int Vh, int T)
{
    constexpr int WG = 16;
    const int n_vtiles = (Vh + 31) / 32;
    const int nch = (T + kGdpWyCT - 1) / kGdpWyCT;
    sycl::nd_range<2> ndr({(size_t)G, (size_t)n_vtiles * WG}, {1, (size_t)WG});

    q.parallel_for(ndr, [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
        // SLM layout (53,248 B = 52 KB):
        //   0..16383:     S_f32  [32, 128] float (16384 B)
        //   16384..24575: S_f16  [32, 128] half  (8192 B)
        //   24576..40959: A_f16  [64, 128] half  (16384 B)
        //   40960..47103: U_f32  [48, 32]  float (6144 B)
        //   47104..49151: Yq_f32 [16, 32]  float (2048 B)
        //   49152..52223: U_f16  [48, 32]  half  (3072 B)
        //   52224..52479: eG[16], dC[16], sc1[16], sc2[16]
        constexpr uint32_t S_F32   = 0;
        constexpr uint32_t S_F16   = 16384;
        constexpr uint32_t A_F16   = 24576;
        constexpr uint32_t U_F32   = 40960;
        constexpr uint32_t YQ_F32  = 47104;
        constexpr uint32_t U_F16   = 49152;
        constexpr uint32_t EG_OFF  = 52224;
        constexpr uint32_t DC_OFF  = 52288;
        constexpr uint32_t SC1_OFF = 52352;
        constexpr uint32_t SC2_OFF = 52416;
        es::slm_init<53248>();

        const int head = (int)it.get_group(0);
        const int v0   = (int)it.get_group(1) * 32;
        const int lid  = (int)it.get_local_id(1);
        const int dv   = G * Vh;

        float *Sh = S + (size_t)head * Vh * 128;

        // Load S[32, 128] into SLM (2 rows per WI) and compute initial max-abs
        float lmax_s = 0.0f;
        #pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
            const int lv = lid + r2 * 16;
            const int gv = v0 + lv;
            simd<float, 32> s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
            if (gv < Vh) {
                const float *sp = Sh + (size_t)gv * 128;
                s0 = es::block_load<float, 32>(sp + 0);
                s1 = es::block_load<float, 32>(sp + 32);
                s2 = es::block_load<float, 32>(sp + 64);
                s3 = es::block_load<float, 32>(sp + 96);
            }
            float m = es::hmax<float>(es::max(es::max(es::abs(s0), es::abs(s1)), es::max(es::abs(s2), es::abs(s3))));
            if (m > lmax_s) lmax_s = m;
            es::slm_block_store<float, 32>(S_F32 + (uint32_t)(lv * 128 + 0) * 4u, s0);
            es::slm_block_store<float, 32>(S_F32 + (uint32_t)(lv * 128 + 32) * 4u, s1);
            es::slm_block_store<float, 32>(S_F32 + (uint32_t)(lv * 128 + 64) * 4u, s2);
            es::slm_block_store<float, 32>(S_F32 + (uint32_t)(lv * 128 + 96) * 4u, s3);
        }
        es::slm_scalar_store<float>(SC1_OFF + (uint32_t)lid * 4u, lmax_s);
        es::barrier();

        for (int c = 0; c < nch; ++c) {
            const int t0 = c * kGdpWyCT;
            const int Cc = (T - t0 < kGdpWyCT) ? (T - t0) : kGdpWyCT;
            const int Mc = 3 * Cc;

            const uint8_t *blk_b     = reinterpret_cast<const uint8_t *>(wy_base) + ((size_t)c * (size_t)G + (size_t)head) * kGdpWyBlkBytesXe2;
            const sycl::half *Khat_h = reinterpret_cast<const sycl::half *>(blk_b + kGdpWyKhatOff);
            const sycl::half *Qhat_h = reinterpret_cast<const sycl::half *>(blk_b + kGdpWyQhatOff);
            const sycl::half *Wk_h   = reinterpret_cast<const sycl::half *>(blk_b + kGdpWyWkOff);
            const sycl::half *Wq_h   = reinterpret_cast<const sycl::half *>(blk_b + kGdpWyWqOff);
            const float *Uv_g        = reinterpret_cast<const float *>(blk_b + kGdpWyUvOff);
            const float *eG_g        = reinterpret_cast<const float *>(blk_b + kGdpWyEgOff);
            const float *dC_g        = reinterpret_cast<const float *>(blk_b + kGdpWyDcOff);

            // Compute S scale from SC1_OFF (already populated by init or previous chunk's Step 2c)
            float gmax_s = es::hmax<float>(es::slm_block_load<float, 16>(SC1_OFF));
            float s_scale = (gmax_s > 1e-6f) ? (gmax_s * (1.0f / 256.0f)) : 1.0f;
            float inv_s = 1.0f / s_scale;

            // 1. Pack S_f32 * inv_s -> S_f16 VNNI-2 [8 K-tiles x 2 V-tiles x 256 half]
            {
                const int kt = lid >> 1;
                const int vt = lid & 1;
                simd<sycl::half, 256> raw;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    simd<float, 16> sv = es::slm_block_load<float, 16>(
                        S_F32 + (uint32_t)((vt * 16 + r) * 128 + kt * 16) * 4u) * inv_s;
                    raw.select<16, 1>(r * 16) = es::convert<sycl::half>(sv);
                }
                es::slm_block_store<sycl::half, 256>(S_F16 + (uint32_t)(lid * 256) * 2u, pack_bt_vnni2_16x16(raw));
            }

            // 2. Load [Wk_h; Qhat_h] directly as FP16 -> A_F16 (zero FP32->FP16 conversion, 2x wider bursts)
            #pragma unroll
            for (int r4 = 0; r4 < 4; ++r4) {
                const int r = lid + r4 * 16;
                const sycl::half *src = (r < 48) ? (Wk_h + (size_t)r * 128) : (Qhat_h + (size_t)(r - 48) * 128);
                simd<sycl::half, 64> h0 = es::block_load<sycl::half, 64>(src + 0);
                simd<sycl::half, 64> h1 = es::block_load<sycl::half, 64>(src + 64);
                es::slm_block_store<sycl::half, 64>(A_F16 + (uint32_t)(r * 128 + 0) * 2u, h0);
                es::slm_block_store<sycl::half, 64>(A_F16 + (uint32_t)(r * 128 + 64) * 2u, h1);
            }
            if (lid == 0) {
                es::slm_block_store<float, 16>(EG_OFF, es::block_load<float, 16>(eG_g));
                es::slm_block_store<float, 16>(DC_OFF, es::block_load<float, 16>(dC_g));
            }
            es::barrier();

            // Step 2a: Y[64, 32] = [Wk; Qhat] * S^T
            float lmax_u = 0.0f;
            {
                const int mt = lid >> 1;
                const int vt = lid & 1;
                simd<float, 128> acc = 0.0f;
                #pragma unroll
                for (int kt = 0; kt < 8; ++kt) {
                    simd<sycl::half, 128> A;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            A_F16 + (uint32_t)((mt * 8 + r) * 128 + kt * 16) * 2u);
                    }
                    simd<sycl::half, 256> B = es::slm_block_load<sycl::half, 256>(
                        S_F16 + (uint32_t)((kt * 2 + vt) * 256) * 2u);
                    acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, B, A);
                }
                acc *= s_scale;

                if (mt < 6) {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int gr = mt * 8 + r;
                        simd<float, 16> uval = 0.0f;
                        if (gr < Mc) {
                            simd<float, 16> uv = es::block_load<float, 16>(
                                Uv_g + (size_t)gr * Vh + v0 + vt * 16);
                            uval = uv - acc.select<16, 1>(r * 16);
                        }
                        float m = es::hmax<float>(es::abs(uval));
                        if (m > lmax_u) lmax_u = m;
                        es::slm_block_store<float, 16>(U_F32 + (uint32_t)(gr * 32 + vt * 16) * 4u, uval);
                    }
                } else {
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        const int tau = (mt - 6) * 8 + r;
                        es::slm_block_store<float, 16>(
                            YQ_F32 + (uint32_t)(tau * 32 + vt * 16) * 4u,
                            acc.select<16, 1>(r * 16));
                    }
                }
            }
            es::slm_scalar_store<float>(SC2_OFF + (uint32_t)lid * 4u, lmax_u);
            es::barrier();

            float gmax_u = es::hmax<float>(es::slm_block_load<float, 16>(SC2_OFF));
            float u_scale = (gmax_u > 1e-6f) ? (gmax_u * (1.0f / 256.0f)) : 1.0f;
            float inv_u = 1.0f / u_scale;

            // Convert U_f32 * inv_u -> U_f16 (3 rows x 32 floats per WI) and load Wq_h -> A_F16 + 12288 (disjoint from Khat_h [0..12287])
            constexpr uint32_t WQ_SLM = A_F16 + 12288u;
            #pragma unroll
            for (int r3 = 0; r3 < 3; ++r3) {
                const int gr = lid + r3 * 16;
                simd<float, 32> uv = es::slm_block_load<float, 32>(U_F32 + (uint32_t)(gr * 32) * 4u) * inv_u;
                es::slm_block_store<sycl::half, 32>(U_F16 + (uint32_t)(gr * 32) * 2u, es::convert<sycl::half>(uv));
            }
            {
                simd<sycl::half, 32> w01 = es::block_load<sycl::half, 32>(Wq_h + (size_t)lid * 48 + 0);
                simd<sycl::half, 16> w2  = es::block_load<sycl::half, 16>(Wq_h + (size_t)lid * 48 + 32);
                es::slm_block_store<sycl::half, 32>(WQ_SLM + (uint32_t)(lid * 48 + 0) * 2u, w01);
                es::slm_block_store<sycl::half, 16>(WQ_SLM + (uint32_t)(lid * 48 + 32) * 2u, w2);
            }
            es::barrier();

            // Step 2b (lid < 4): O[16, 32] = eG * Yq + Wq[16, 48] * U[48, 32]
            // Overlapped with (lid >= 4): load Khat_h[48, 128] FP16 -> A_F16[0..12287] (12 WIs x 4 rows = 48 rows!)
            if (lid < 4) {
                const int mt = lid >> 1;
                const int vt = lid & 1;
                simd<float, 128> acc = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < 3; ++kb) {
                    simd<sycl::half, 128> A;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            WQ_SLM + (uint32_t)((mt * 8 + r) * 48 + kb * 16) * 2u);
                    }
                    simd<sycl::half, 256> B_raw;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        B_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            U_F16 + (uint32_t)((kb * 16 + r) * 32 + vt * 16) * 2u);
                    }
                    acc = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc, pack_b_vnni2_16x16(B_raw), A);
                }
                acc *= u_scale;
                simd<float, 16> eg_all = es::slm_block_load<float, 16>(EG_OFF);
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int tau = mt * 8 + r;
                    if (tau < Cc) {
                        simd<float, 16> yq = es::slm_block_load<float, 16>(
                            YQ_F32 + (uint32_t)(tau * 32 + vt * 16) * 4u);
                        simd<float, 16> oval = (float)eg_all[tau] * yq + acc.select<16, 1>(r * 16);
                        es::block_store<float, 16>(
                            o_all + (size_t)(t0 + tau) * dv + head * Vh + v0 + vt * 16, oval);
                    }
                }
            } else {
                const int k_wid = lid - 4;  // 0..11
                #pragma unroll
                for (int r4 = 0; r4 < 4; ++r4) {
                    const int r = k_wid + r4 * 12;
                    const sycl::half *kp = Khat_h + (size_t)r * 128;
                    es::slm_block_store<sycl::half, 64>(A_F16 + (uint32_t)(r * 128 + 0) * 2u, es::block_load<sycl::half, 64>(kp + 0));
                    es::slm_block_store<sycl::half, 64>(A_F16 + (uint32_t)(r * 128 + 64) * 2u, es::block_load<sycl::half, 64>(kp + 64));
                }
            }
            es::barrier();

            // Step 2c: Vectorized U^T * diag(dC) * inv_u via 16-lane slm_gather (6 SIMD gathers instead of 96 scalar loads!)
            {
                simd<float, 16> dc_all = es::slm_block_load<float, 16>(DC_OFF);
                simd<float, 16> dc0, dc1, dc2;
                #pragma unroll
                for (int s = 0; s < 16; ++s) {
                    dc0[s] = (s + 0 < Mc)  ? ((float)dc_all[(s + 0) / 3]  * inv_u) : 0.0f;
                    dc1[s] = (s + 16 < Mc) ? ((float)dc_all[(s + 16) / 3] * inv_u) : 0.0f;
                    dc2[s] = (s + 32 < Mc) ? ((float)dc_all[(s + 32) / 3] * inv_u) : 0.0f;
                }
                const simd<uint32_t, 16> row_stride_offs(0u, 128u);  // 0, 128, 256, ..., 1920 bytes (32 floats/row)
                #pragma unroll
                for (int r2 = 0; r2 < 2; ++r2) {
                    const int lv = lid + r2 * 16;
                    const uint32_t col_off = U_F32 + (uint32_t)lv * 4u;
                    simd<float, 16> u0 = es::slm_gather<float, 16>(row_stride_offs + col_off) * dc0;
                    simd<float, 16> u1 = es::slm_gather<float, 16>(row_stride_offs + (col_off + 16u * 128u)) * dc1;
                    simd<float, 16> u2 = es::slm_gather<float, 16>(row_stride_offs + (col_off + 32u * 128u)) * dc2;
                    es::slm_block_store<sycl::half, 16>(U_F16 + (uint32_t)(lv * 48 + 0) * 2u, es::convert<sycl::half>(u0));
                    es::slm_block_store<sycl::half, 16>(U_F16 + (uint32_t)(lv * 48 + 16) * 2u, es::convert<sycl::half>(u1));
                    es::slm_block_store<sycl::half, 16>(U_F16 + (uint32_t)(lv * 48 + 32) * 2u, es::convert<sycl::half>(u2));
                }
            }
            es::barrier();

            {
                const int vm = lid >> 2;
                const int kn = lid & 3;
                const float egl = es::slm_scalar_load<float>(EG_OFF + (uint32_t)(Cc - 1) * 4u);

                simd<float, 128> acc0 = 0.0f, acc1 = 0.0f;
                #pragma unroll
                for (int kb = 0; kb < 3; ++kb) {
                    simd<sycl::half, 128> A;
                    #pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        A.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            U_F16 + (uint32_t)((vm * 8 + r) * 48 + kb * 16) * 2u);
                    }
                    simd<sycl::half, 256> B0_raw, B1_raw;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) {
                        B0_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            A_F16 + (uint32_t)((kb * 16 + r) * 128 + (kn * 2 + 0) * 16) * 2u);
                        B1_raw.select<16, 1>(r * 16) = es::slm_block_load<sycl::half, 16>(
                            A_F16 + (uint32_t)((kb * 16 + r) * 128 + (kn * 2 + 1) * 16) * 2u);
                    }
                    acc0 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc0, pack_b_vnni2_16x16(B0_raw), A);
                    acc1 = es::xmx::dpas<8, 8, float, float, sycl::half, sycl::half>(acc1, pack_b_vnni2_16x16(B1_raw), A);
                }
                acc0 *= u_scale;
                acc1 *= u_scale;

                float new_lmax = 0.0f;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    simd<float, 16> s0 = es::slm_block_load<float, 16>(
                        S_F32 + (uint32_t)((vm * 8 + r) * 128 + (kn * 2 + 0) * 16) * 4u) * egl + acc0.select<16, 1>(r * 16);
                    simd<float, 16> s1 = es::slm_block_load<float, 16>(
                        S_F32 + (uint32_t)((vm * 8 + r) * 128 + (kn * 2 + 1) * 16) * 4u) * egl + acc1.select<16, 1>(r * 16);
                    float m = es::hmax<float>(es::max(es::abs(s0), es::abs(s1)));
                    if (m > new_lmax) new_lmax = m;
                    es::slm_block_store<float, 16>(
                        S_F32 + (uint32_t)((vm * 8 + r) * 128 + (kn * 2 + 0) * 16) * 4u, s0);
                    es::slm_block_store<float, 16>(
                        S_F32 + (uint32_t)((vm * 8 + r) * 128 + (kn * 2 + 1) * 16) * 4u, s1);
                }
                es::slm_scalar_store<float>(SC1_OFF + (uint32_t)lid * 4u, new_lmax);
            }
            es::barrier();
        }

        // Store S[32, 128] back to global memory
        #pragma unroll
        for (int r2 = 0; r2 < 2; ++r2) {
            const int lv = lid + r2 * 16;
            const int gv = v0 + lv;
            if (gv < Vh) {
                float *sp = Sh + (size_t)gv * 128;
                es::block_store<float, 32>(sp + 0, es::slm_block_load<float, 32>(S_F32 + (uint32_t)(lv * 128 + 0) * 4u));
                es::block_store<float, 32>(sp + 32, es::slm_block_load<float, 32>(S_F32 + (uint32_t)(lv * 128 + 32) * 4u));
                es::block_store<float, 32>(sp + 64, es::slm_block_load<float, 32>(S_F32 + (uint32_t)(lv * 128 + 64) * 4u));
                es::block_store<float, 32>(sp + 96, es::slm_block_load<float, 32>(S_F32 + (uint32_t)(lv * 128 + 96) * 4u));
            }
        }
    });
}

} // namespace nc_sycl
