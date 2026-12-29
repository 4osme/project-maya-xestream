// Native Intel Xe2 ESIMD kernels for packed Q8_0 weights (q8_q + q8_d) in maya-nemochonk.
#include "nc_sycl_q8_xe2.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace nc_sycl_q8 {
namespace {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;

SYCL_ESIMD_FUNCTION inline bool esimd_isfinite(float v) {
    const uint32_t u = sycl::bit_cast<uint32_t>(v);
    return (u & 0x7F800000u) != 0x7F800000u;
}

SYCL_ESIMD_FUNCTION inline float esimd_expf(float v) {
    return es::exp(es::simd<float, 1>(v))[0];
}

SYCL_ESIMD_FUNCTION inline float clamped_relu2_f(float v) {
    if (v <= 0.0f) return 0.0f;
    const float em2 = esimd_expf(v * (-2.0f / 16.0f));
    const float tv = 16.0f * ((1.0f - em2) / (1.0f + em2));
    return tv * tv;
}

template <int N>
SYCL_ESIMD_FUNCTION inline es::simd<float, N> clamped_relu2_vec(es::simd<float, N> v) {
    es::simd<float, N> pos = es::max<float>(v, 0.0f);
    es::simd<float, N> em2 = es::exp(pos * (-2.0f / 16.0f));
    es::simd<float, N> tv = 16.0f * ((1.0f - em2) / (1.0f + em2));
    return tv * tv;
}

SYCL_ESIMD_FUNCTION inline float reduce_sum_8(es::simd<float, 8> v) {
    es::simd<float, 4> s4 = v.template select<4, 1>(0) + v.template select<4, 1>(4);
    es::simd<float, 2> s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// Evaluate 8 consecutive packed Q8_0 blocks (256 weights = 64 int32_t + 8 half scales) across NC columns.
template <int NC>
SYCL_ESIMD_FUNCTION inline void eval_8_packed_q8(
    const int32_t * row_wq,
    const uint16_t * row_wd,
    const int32_t * xq,
    const float * xd,
    int ch,
    int k_i32,
    int nb,
    int nc,
    es::simd<float, 8> acc_v[NC]) {
    const int kb0 = ch * 8;
    es::simd<int32_t, 64> w64 = es::block_load<int32_t, 64>(row_wq + static_cast<size_t>(ch) * 64u);
    es::simd<uint16_t, 8> dh8 = es::block_load<uint16_t, 8>(row_wd + kb0);
    es::simd<float, 8> df = es::simd<float, 8>(dh8.template bit_cast_view<sycl::half>());

    auto dp_pair = [&](es::simd<int32_t, 16> w16, es::simd<int32_t, 16> x16,
                       es::simd<int32_t, 8> & bs, int bp) SYCL_ESIMD_FUNCTION {
        es::simd<int32_t, 16> p = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
            es::simd<int32_t, 16>(0), w16, x16);
        es::simd<int32_t, 8> h8;
        h8.template select<4, 1>(0) = p.template select<4, 1>(0) + p.template select<4, 1>(4);
        h8.template select<4, 1>(4) = p.template select<4, 1>(8) + p.template select<4, 1>(12);
        es::simd<int32_t, 4> h4 = h8.template select<4, 2>(0) + h8.template select<4, 2>(1);
        bs[bp * 2] = h4[0] + h4[1];
        bs[bp * 2 + 1] = h4[2] + h4[3];
    };

    es::simd<int32_t, 16> w0 = w64.template select<16, 1>(0);
    es::simd<int32_t, 16> w1 = w64.template select<16, 1>(16);
    es::simd<int32_t, 16> w2 = w64.template select<16, 1>(32);
    es::simd<int32_t, 16> w3 = w64.template select<16, 1>(48);

    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < nc) {
            es::simd<int32_t, 64> x64 =
                es::block_load<int32_t, 64>(xq + static_cast<size_t>(c) * k_i32 + static_cast<size_t>(ch) * 64u);
            es::simd<float, 8> xd8 = es::block_load<float, 8>(xd + static_cast<size_t>(c) * nb + kb0);
            es::simd<int32_t, 8> blk_sum;
            dp_pair(w0, x64.template select<16, 1>(0).read(), blk_sum, 0);
            dp_pair(w1, x64.template select<16, 1>(16).read(), blk_sum, 1);
            dp_pair(w2, x64.template select<16, 1>(32).read(), blk_sum, 2);
            dp_pair(w3, x64.template select<16, 1>(48).read(), blk_sum, 3);
            acc_v[c] += (df * xd8) * es::simd<float, 8>(blk_sum);
        }
    }
}

// Tail evaluator for 1 packed Q8_0 block (32 weights = 8 int32_t + 1 half scale).
template <int NC>
SYCL_ESIMD_FUNCTION inline void eval_1_packed_q8(
    const int32_t * row_wq,
    const uint16_t * row_wd,
    const int32_t * xq,
    const float * xd,
    int b,
    int k_i32,
    int nb,
    int nc,
    es::simd<float, 8> acc_v[NC]) {
    const es::simd<int32_t, 8> w8 = es::block_load<int32_t, 8>(row_wq + static_cast<size_t>(b) * 8u);
    es::simd<uint16_t, 1> dh1(row_wd[b]);
    const float df = es::simd<float, 1>(dh1.template bit_cast_view<sycl::half>())[0];
    #pragma unroll
    for (int c = 0; c < NC; ++c) {
        if (c < nc) {
            const es::simd<int32_t, 8> x8 =
                es::block_load<int32_t, 8>(xq + static_cast<size_t>(c) * k_i32 + static_cast<size_t>(b) * 8u);
            es::simd<int32_t, 8> p = es::dp4a<int32_t, int32_t, int32_t, int32_t, 8>(
                es::simd<int32_t, 8>(0), w8, x8);
            es::simd<int32_t, 4> h4 = p.template select<4, 1>(0) + p.template select<4, 1>(4);
            const int32_t sum = (h4[0] + h4[1]) + (h4[2] + h4[3]);
            acc_v[c][0] += (df * xd[static_cast<size_t>(c) * nb + b]) * static_cast<float>(sum);
        }
    }
}

template <int NC, bool RELU2>
void launch_q8_gemv_ks1(sycl::queue & q,
                        const int32_t * Wq, const uint16_t * Wd,
                        const int32_t * xq, const float * xd,
                        float * y, int y_stride,
                        int n_out, int n_in, int T) {
    constexpr int kWgSize = 16;
    const int n_wg = (n_out + kWgSize - 1) / kWgSize;
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int row = static_cast<int>(it.get_global_id(0));
                if (row >= n_out) return;

                const int32_t * row_wq = Wq + static_cast<size_t>(row) * k_i32;
                const uint16_t * row_wd = Wd + static_cast<size_t>(row) * nb;

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                for (int ch = 0; ch < n_chunks; ++ch) {
                    eval_8_packed_q8<NC>(row_wq, row_wd, xq, xd, ch, k_i32, nb, T, acc_v);
                }
                for (int b = n_chunks * 8; b < nb; ++b) {
                    eval_1_packed_q8<NC>(row_wq, row_wd, xq, xd, b, k_i32, nb, T, acc_v);
                }

                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < T) {
                        float v = reduce_sum_8(acc_v[c]);
                        if constexpr (RELU2) v = clamped_relu2_f(v);
                        y[static_cast<size_t>(c) * y_stride + row] = v;
                    }
                }
            });
    });
}

template <int NC, int KS, bool RELU2>
void launch_q8_gemv_sk(sycl::queue & q,
                       const int32_t * Wq, const uint16_t * Wd,
                       const int32_t * xq, const float * xd,
                       float * y, int y_stride,
                       int n_out, int n_in, int T) {
    constexpr int kWgSize = 32;
    constexpr int kRowsPerWg = kWgSize / KS;
    constexpr int kPack = (NC <= 4) ? 4 : 8;
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kWgSize * kPack * 4);
    const int n_rgrp = (n_out + kRowsPerWg - 1) / kRowsPerWg;
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_rgrp) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg_row0 = static_cast<int>(it.get_group(0)) * kRowsPerWg;
                const int lid = static_cast<int>(it.get_local_id(0));
                const int rg = lid / KS;
                const int sk = lid % KS;
                const int row = wg_row0 + rg;
                const bool valid = (row < n_out);

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                if (valid) {
                    const int32_t * row_wq = Wq + static_cast<size_t>(row) * k_i32;
                    const uint16_t * row_wd = Wd + static_cast<size_t>(row) * nb;
                    for (int ch = sk; ch < n_chunks; ch += KS) {
                        eval_8_packed_q8<NC>(row_wq, row_wd, xq, xd, ch, k_i32, nb, T, acc_v);
                    }
                    if (sk == 0) {
                        for (int b = n_chunks * 8; b < nb; ++b) {
                            eval_1_packed_q8<NC>(row_wq, row_wd, xq, xd, b, k_i32, nb, T, acc_v);
                        }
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
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < T) {
                            float v = tot[c];
                            if constexpr (RELU2) v = clamped_relu2_f(v);
                            y[static_cast<size_t>(c) * y_stride + row] = v;
                        }
                    }
                }
            });
    });
}

template <int NC, bool RELU2>
void dispatch_q8_gemv_nc(sycl::queue & q,
                         const int32_t * Wq, const uint16_t * Wd,
                         const int32_t * xq, const float * xd,
                         float * y, int y_stride,
                         int n_out, int n_in, int T) {
    const int n_chunks = n_in >> 8;
    if (n_out >= 16384 || n_chunks < 2) {
        launch_q8_gemv_ks1<NC, RELU2>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    } else if (n_out <= 1536 && n_chunks >= 4) {
        launch_q8_gemv_sk<NC, 4, RELU2>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    } else {
        launch_q8_gemv_sk<NC, 2, RELU2>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    }
}

template <int NC>
void launch_q8_gemv_multi_ks1(sycl::queue & q, const Q8MultiDesc & desc,
                              const int32_t * xq, const float * xd,
                              int n_in, int T) {
    const int tot_out = desc.cum_out[desc.n_mats];
    constexpr int kWgSize = 16;
    const int n_wg = (tot_out + kWgSize - 1) / kWgSize;
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int g_row = static_cast<int>(it.get_global_id(0));
                if (g_row >= tot_out) return;

                int mi = 0;
                #pragma unroll
                for (int m = 0; m < 6; ++m) {
                    if (m < desc.n_mats && g_row >= desc.cum_out[m]) mi = m;
                }
                const int row = g_row - desc.cum_out[mi];
                const int32_t * row_wq = desc.Wq[mi] + static_cast<size_t>(row) * k_i32;
                const uint16_t * row_wd = desc.Wd[mi] + static_cast<size_t>(row) * nb;
                float * y_dst = desc.y[mi];
                const int y_ld = desc.y_stride[mi];

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                for (int ch = 0; ch < n_chunks; ++ch) {
                    eval_8_packed_q8<NC>(row_wq, row_wd, xq, xd, ch, k_i32, nb, T, acc_v);
                }
                for (int b = n_chunks * 8; b < nb; ++b) {
                    eval_1_packed_q8<NC>(row_wq, row_wd, xq, xd, b, k_i32, nb, T, acc_v);
                }

                #pragma unroll
                for (int c = 0; c < NC; ++c) {
                    if (c < T) {
                        y_dst[static_cast<size_t>(c) * y_ld + row] = reduce_sum_8(acc_v[c]);
                    }
                }
            });
    });
}

template <int NC, int KS>
void launch_q8_gemv_multi_sk(sycl::queue & q, const Q8MultiDesc & desc,
                             const int32_t * xq, const float * xd,
                             int n_in, int T) {
    const int tot_out = desc.cum_out[desc.n_mats];
    constexpr int kWgSize = 32;
    constexpr int kRowsPerWg = kWgSize / KS;
    constexpr int kPack = (NC <= 4) ? 4 : 8;
    constexpr uint32_t kTotalSlm = static_cast<uint32_t>(kWgSize * kPack * 4);
    const int n_rgrp = (tot_out + kRowsPerWg - 1) / kRowsPerWg;
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_rgrp) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg_row0 = static_cast<int>(it.get_group(0)) * kRowsPerWg;
                const int lid = static_cast<int>(it.get_local_id(0));
                const int rg = lid / KS;
                const int sk = lid % KS;
                const int g_row = wg_row0 + rg;
                const bool valid = (g_row < tot_out);

                int mi = 0;
                int row = 0;
                if (valid) {
                    #pragma unroll
                    for (int m = 0; m < 6; ++m) {
                        if (m < desc.n_mats && g_row >= desc.cum_out[m]) mi = m;
                    }
                    row = g_row - desc.cum_out[mi];
                }

                es::simd<float, 8> acc_v[NC];
                #pragma unroll
                for (int c = 0; c < NC; ++c) acc_v[c] = 0.0f;

                if (valid) {
                    const int32_t * row_wq = desc.Wq[mi] + static_cast<size_t>(row) * k_i32;
                    const uint16_t * row_wd = desc.Wd[mi] + static_cast<size_t>(row) * nb;
                    for (int ch = sk; ch < n_chunks; ch += KS) {
                        eval_8_packed_q8<NC>(row_wq, row_wd, xq, xd, ch, k_i32, nb, T, acc_v);
                    }
                    if (sk == 0) {
                        for (int b = n_chunks * 8; b < nb; ++b) {
                            eval_1_packed_q8<NC>(row_wq, row_wd, xq, xd, b, k_i32, nb, T, acc_v);
                        }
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
                    float * y_dst = desc.y[mi];
                    const int y_ld = desc.y_stride[mi];
                    #pragma unroll
                    for (int c = 0; c < NC; ++c) {
                        if (c < T) {
                            y_dst[static_cast<size_t>(c) * y_ld + row] = tot[c];
                        }
                    }
                }
            });
    });
}

template <int NC>
void dispatch_q8_multi_nc(sycl::queue & q, const Q8MultiDesc & desc,
                          const int32_t * xq, const float * xd, int n_in, int T) {
    const int tot_out = desc.cum_out[desc.n_mats];
    const int n_chunks = n_in >> 8;
    if (tot_out >= 12288 || n_chunks < 2) {
        launch_q8_gemv_multi_ks1<NC>(q, desc, xq, xd, n_in, T);
    } else {
        launch_q8_gemv_multi_sk<NC, 2>(q, desc, xq, xd, n_in, T);
    }
}

template <int NT>
void launch_q8_output_argmax_impl(sycl::queue & q,
                                  const int32_t * Wq, const uint16_t * Wd,
                                  const int32_t * xq, const float * xd,
                                  int n_out, int n_in, int parts,
                                  float * part_max, int32_t * part_id) {
    constexpr int kWgSize = 32;
    constexpr uint32_t kValSlm = 0u;
    constexpr uint32_t kIdSlm = static_cast<uint32_t>(NT * kWgSize * 4);
    constexpr uint32_t kTotalSlm = kIdSlm + static_cast<uint32_t>(NT * kWgSize * 4);
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;
    const int stride = parts * kWgSize;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(parts) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int gtid = wg * kWgSize + lid;

                float bv[NT];
                int32_t bi[NT];
                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    bv[t] = -3.402823466e+38f;
                    bi[t] = 0x7fffffff;
                }

                for (int row = gtid; row < n_out; row += stride) {
                    const int32_t * row_wq = Wq + static_cast<size_t>(row) * k_i32;
                    const uint16_t * row_wd = Wd + static_cast<size_t>(row) * nb;
                    es::simd<float, 8> acc_v[NT];
                    #pragma unroll
                    for (int t = 0; t < NT; ++t) acc_v[t] = 0.0f;

                    for (int ch = 0; ch < n_chunks; ++ch) {
                        eval_8_packed_q8<NT>(row_wq, row_wd, xq, xd, ch, k_i32, nb, NT, acc_v);
                    }
                    for (int b = n_chunks * 8; b < nb; ++b) {
                        eval_1_packed_q8<NT>(row_wq, row_wd, xq, xd, b, k_i32, nb, NT, acc_v);
                    }

                    #pragma unroll
                    for (int t = 0; t < NT; ++t) {
                        const float v = reduce_sum_8(acc_v[t]);
                        if (esimd_isfinite(v)) {
                            if (bi[t] == 0x7fffffff || v > bv[t] || (v == bv[t] && row < bi[t])) {
                                bv[t] = v;
                                bi[t] = row;
                            }
                        }
                    }
                }

                #pragma unroll
                for (int t = 0; t < NT; ++t) {
                    es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kValSlm + static_cast<uint32_t>((t * kWgSize + lid) * 4)), es::simd<float, 1>(bv[t]));
                    es::slm_scatter<int32_t, 1>(es::simd<uint32_t, 1>(kIdSlm + static_cast<uint32_t>((t * kWgSize + lid) * 4)), es::simd<int32_t, 1>(bi[t]));
                }
                es::barrier();

                if (lid < NT) {
                    const int t = lid;
                    es::simd<float, kWgSize> vs = es::slm_block_load<float, kWgSize>(kValSlm + static_cast<uint32_t>(t * kWgSize * 4));
                    es::simd<int32_t, kWgSize> ids = es::slm_block_load<int32_t, kWgSize>(kIdSlm + static_cast<uint32_t>(t * kWgSize * 4));
                    float fv = -3.402823466e+38f;
                    int32_t fi = 0x7fffffff;
                    for (int i = 0; i < kWgSize; ++i) {
                        const int32_t ri = ids[i];
                        const float rv = vs[i];
                        if (ri != 0x7fffffff && (fi == 0x7fffffff || rv > fv || (rv == fv && ri < fi))) {
                            fv = rv;
                            fi = ri;
                        }
                    }
                    part_max[static_cast<size_t>(t) * parts + wg] = fv;
                    part_id[static_cast<size_t>(t) * parts + wg] = fi;
                }
            });
    });
}

template <bool RELU2>
void launch_q8_gemm_xmx_s8_impl(sycl::queue & q,
                                const int32_t * Wq, const uint16_t * Wd,
                                const int32_t * xq, const float * xd,
                                float * y, int y_stride,
                                int n_out, int n_in, int T) {
    const int n_mt = (T + 63) >> 6;
    const int n_nt = (n_out + 127) >> 7;
    const int n_ch = n_in >> 6;  // 64 elements = 2 Q8_0 blocks per K-step
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const uint32_t * w_u32 = reinterpret_cast<const uint32_t *>(Wq);

    constexpr int kWgSize = 16;
    constexpr uint32_t kASlm = 0u;       // 2 * 64 * 32 B = 4096 B
    constexpr uint32_t kAdSlm = 4096u;   // 2 * 64 * 4 B  = 512 B
    constexpr uint32_t kBSlm = 4608u;    // 2 * 8 * 512 B = 8192 B
    constexpr uint32_t kBdSlm = 12800u;  // 2 * 128 * 4 B = 1024 B
    constexpr uint32_t kTotalSlm = 13824u;

    q.submit([&](sycl::handler & h) {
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
                    es::simd<float, 4> ad0(0.0f), ad1(0.0f);
                    #pragma unroll
                    for (int ri = 0; ri < 4; ++ri) {
                        const int r_loc = lid * 4 + ri;
                        const int r_glob = row0 + r_loc;
                        if (r_glob < T) {
                            es::simd<int32_t, 16> a16 = es::block_load<int32_t, 16>(
                                xq + static_cast<size_t>(r_glob) * k_i32 + static_cast<size_t>(ch) * 16u);
                            es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>(r_loc * 32u),
                                                            a16.template select<8, 1>(0));
                            es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>((64 + r_loc) * 32u),
                                                            a16.template select<8, 1>(8));
                            const size_t xd_off = static_cast<size_t>(r_glob) * nb + static_cast<size_t>(ch) * 2u;
                            ad0[ri] = xd[xd_off];
                            ad1[ri] = xd[xd_off + 1u];
                        } else {
                            const es::simd<int32_t, 8> z8(0);
                            es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>(r_loc * 32u), z8);
                            es::slm_block_store<int32_t, 8>(kASlm + static_cast<uint32_t>((64 + r_loc) * 32u), z8);
                        }
                    }
                    es::slm_block_store<float, 4>(kAdSlm + static_cast<uint32_t>(lid * 16u), ad0);
                    es::slm_block_store<float, 4>(kAdSlm + static_cast<uint32_t>(256u + lid * 16u), ad1);

                    // 2. Load 128 cols x 2 packed Q8_0 blocks (64 B contiguous!) and transpose into kBSlm
                    #pragma unroll
                    for (int ng = 0; ng < 8; ++ng) {
                        const int c_glob = col0 + ng * 16 + lid;
                        es::simd<uint32_t, 8> w0(0u), w1(0u);
                        float d0 = 0.0f, d1 = 0.0f;
                        if (c_glob < n_out) {
                            es::simd<uint32_t, 16> w16 = es::block_load<uint32_t, 16>(
                                w_u32 + static_cast<size_t>(c_glob) * k_i32 + static_cast<size_t>(ch) * 16u);
                            w0 = w16.template select<8, 1>(0);
                            w1 = w16.template select<8, 1>(8);
                            es::simd<uint16_t, 2> dh2 = es::block_load<uint16_t, 2>(
                                Wd + static_cast<size_t>(c_glob) * nb + static_cast<size_t>(ch) * 2u);
                            es::simd<float, 2> df2(dh2.template bit_cast_view<sycl::half>());
                            d0 = df2[0];
                            d1 = df2[1];
                        }
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kBdSlm + static_cast<uint32_t>((ng * 16 + lid) * 4u)),
                                                  es::simd<float, 1>(d0));
                        es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kBdSlm + static_cast<uint32_t>((128 + ng * 16 + lid) * 4u)),
                                                  es::simd<float, 1>(d1));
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
                        const es::simd<int32_t, 64> A0 = es::slm_block_load<int32_t, 64>(a_off0);
                        const es::simd<int32_t, 64> A1 = es::slm_block_load<int32_t, 64>(a_off1);
                        const es::simd<float, 16> ad16 =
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

                // 4. Store 16x32 FP32 output tile with optional fused clamped_relu2
                const int c_out = col0 + tn * 32;
                auto store16 = [&](int rg, int cg, es::simd<float, 16> v) SYCL_ESIMD_FUNCTION {
                    if constexpr (RELU2) v = clamped_relu2_vec<16>(v);
                    if (cg + 16 <= n_out) {
                        es::block_store<float, 16>(y + static_cast<size_t>(rg) * y_stride + cg, v);
                    } else if (cg < n_out) {
                        for (int j = 0; j < 16 && cg + j < n_out; ++j) {
                            y[static_cast<size_t>(rg) * y_stride + cg + j] = v[j];
                        }
                    }
                };
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    const int rg0 = row0 + tm * 16 + r;
                    if (rg0 < T) {
                        store16(rg0, c_out, acc00.template select<16, 1>(r * 16));
                        store16(rg0, c_out + 16, acc01.template select<16, 1>(r * 16));
                    }
                    const int rg1 = row0 + tm * 16 + 8 + r;
                    if (rg1 < T) {
                        store16(rg1, c_out, acc10.template select<16, 1>(r * 16));
                        store16(rg1, c_out + 16, acc11.template select<16, 1>(r * 16));
                    }
                }
            });
    });
}

}  // namespace

void launch_q8_quant_x_xe2(sycl::queue & q,
                           const float * x, int x_stride,
                           int32_t * xq, float * xd,
                           int n_in, int T) {
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const size_t total = static_cast<size_t>(T) * static_cast<size_t>(nb);
    constexpr size_t kWg = 32;
    const size_t n_wg = (total + kWg - 1) / kWg;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t idx = it.get_global_id(0);
                if (idx >= total) return;
                const int t = static_cast<int>(idx / static_cast<size_t>(nb));
                const int b = static_cast<int>(idx % static_cast<size_t>(nb));
                const es::simd<float, 32> v =
                    es::block_load<float, 32>(x + static_cast<size_t>(t) * x_stride + static_cast<size_t>(b) * 32u);
                const float amax = es::hmax<float>(es::abs(v));
                const float d = amax * (1.0f / 127.0f);
                es::simd<int32_t, 8> pack(0);
                if (amax > 0.0f) {
                    es::simd<int32_t, 32> qi = es::rnde<int32_t>(v * (127.0f / amax));
                    qi = es::max<int32_t>(qi, -127);
                    qi = es::min<int32_t>(qi, 127);
                    es::simd<int8_t, 32> qb(qi);
                    pack = qb.template bit_cast_view<int32_t>();
                }
                es::block_store<int32_t, 8>(xq + static_cast<size_t>(t) * k_i32 + static_cast<size_t>(b) * 8u, pack);
                xd[static_cast<size_t>(t) * nb + b] = d;
            });
    });
}

void launch_q8_gemv_xe2(sycl::queue & q,
                        const int32_t * Wq, const uint16_t * Wd,
                        const int32_t * xq, const float * xd,
                        float * y, int y_stride,
                        int n_out, int n_in, int T, bool relu2) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) return;
    if (relu2) {
        if (T == 1)      dispatch_q8_gemv_nc<1, true>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else if (T == 2) dispatch_q8_gemv_nc<2, true>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else if (T <= 4) dispatch_q8_gemv_nc<4, true>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else             dispatch_q8_gemv_nc<8, true>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    } else {
        if (T == 1)      dispatch_q8_gemv_nc<1, false>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else if (T == 2) dispatch_q8_gemv_nc<2, false>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else if (T <= 4) dispatch_q8_gemv_nc<4, false>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
        else             dispatch_q8_gemv_nc<8, false>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    }
}

void launch_q8_gemv_multi_xe2(sycl::queue & q,
                              const Q8MultiDesc & desc,
                              const int32_t * xq, const float * xd,
                              int n_in, int T) {
    if (T <= 0 || desc.n_mats <= 0 || desc.cum_out[desc.n_mats] <= 0) return;
    if (T == 1)      dispatch_q8_multi_nc<1>(q, desc, xq, xd, n_in, T);
    else if (T == 2) dispatch_q8_multi_nc<2>(q, desc, xq, xd, n_in, T);
    else if (T <= 4) dispatch_q8_multi_nc<4>(q, desc, xq, xd, n_in, T);
    else             dispatch_q8_multi_nc<8>(q, desc, xq, xd, n_in, T);
}

void launch_q8_output_argmax_xe2(sycl::queue & q,
                                 const int32_t * Wq, const uint16_t * Wd,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int T, int parts,
                                 float * part_max, int32_t * part_id) {
    if (T == 1)      launch_q8_output_argmax_impl<1>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 2) launch_q8_output_argmax_impl<2>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 3) launch_q8_output_argmax_impl<3>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 4) launch_q8_output_argmax_impl<4>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 5) launch_q8_output_argmax_impl<5>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 6) launch_q8_output_argmax_impl<6>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else if (T == 7) launch_q8_output_argmax_impl<7>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
    else             launch_q8_output_argmax_impl<8>(q, Wq, Wd, xq, xd, n_out, n_in, parts, part_max, part_id);
}

void launch_q8_output_online_xe2(sycl::queue & q,
                                 const int32_t * Wq, const uint16_t * Wd,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int parts,
                                 float * part_max, int32_t * part_id, float * part_sum) {
    constexpr int kWgSize = 32;
    constexpr uint32_t kValSlm = 0u;
    constexpr uint32_t kIdSlm = kWgSize * 4u;
    constexpr uint32_t kSumSlm = kWgSize * 8u;
    constexpr uint32_t kTotalSlm = kWgSize * 12u;
    const int nb = n_in >> 5;
    const int k_i32 = n_in >> 2;
    const int n_chunks = nb >> 3;
    const int stride = parts * kWgSize;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(parts) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int gtid = wg * kWgSize + lid;

                float bv = -3.402823466e+38f;
                int32_t bi = 0x7fffffff;
                float bs = 0.0f;

                for (int row = gtid; row < n_out; row += stride) {
                    const int32_t * row_wq = Wq + static_cast<size_t>(row) * k_i32;
                    const uint16_t * row_wd = Wd + static_cast<size_t>(row) * nb;
                    es::simd<float, 8> acc_v[1];
                    acc_v[0] = 0.0f;
                    for (int ch = 0; ch < n_chunks; ++ch) {
                        eval_8_packed_q8<1>(row_wq, row_wd, xq, xd, ch, k_i32, nb, 1, acc_v);
                    }
                    for (int b = n_chunks * 8; b < nb; ++b) {
                        eval_1_packed_q8<1>(row_wq, row_wd, xq, xd, b, k_i32, nb, 1, acc_v);
                    }
                    const float v = reduce_sum_8(acc_v[0]);
                    if (esimd_isfinite(v)) {
                        if (bi == 0x7fffffff) {
                            bv = v; bi = row; bs = 1.0f;
                        } else if (v > bv) {
                            bs = bs * esimd_expf(bv - v) + 1.0f;
                            bv = v; bi = row;
                        } else {
                            if (v == bv && row < bi) bi = row;
                            bs += esimd_expf(v - bv);
                        }
                    }
                }

                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kValSlm + static_cast<uint32_t>(lid * 4)), es::simd<float, 1>(bv));
                es::slm_scatter<int32_t, 1>(es::simd<uint32_t, 1>(kIdSlm + static_cast<uint32_t>(lid * 4)), es::simd<int32_t, 1>(bi));
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kSumSlm + static_cast<uint32_t>(lid * 4)), es::simd<float, 1>(bs));
                es::barrier();

                if (lid == 0) {
                    es::simd<float, kWgSize> vs = es::slm_block_load<float, kWgSize>(kValSlm);
                    es::simd<int32_t, kWgSize> ids = es::slm_block_load<int32_t, kWgSize>(kIdSlm);
                    es::simd<float, kWgSize> sums = es::slm_block_load<float, kWgSize>(kSumSlm);
                    float fv = -3.402823466e+38f;
                    int32_t fi = 0x7fffffff;
                    float fs = 0.0f;
                    for (int i = 0; i < kWgSize; ++i) {
                        const int32_t ri = ids[i];
                        const float rv = vs[i];
                        const float rs = sums[i];
                        if (ri == 0x7fffffff) continue;
                        if (fi == 0x7fffffff) {
                            fv = rv; fi = ri; fs = rs;
                        } else if (rv > fv) {
                            fs = fs * esimd_expf(fv - rv) + rs;
                            fv = rv; fi = ri;
                        } else {
                            if (rv == fv && ri < fi) fi = ri;
                            fs += rs * esimd_expf(rv - fv);
                        }
                    }
                    part_max[wg] = fv;
                    part_id[wg] = fi;
                    part_sum[wg] = fs;
                }
            });
    });
}

void launch_q8_to_q4_pack_xe2(sycl::queue & q,
                              const int32_t * Wq, const uint16_t * Wd,
                              uint32_t * Wq4, uint16_t * Wd4,
                              int n_out, int n_in) {
    // Pack each 32-element Q8_0 block (8 int32_t) into 4 uint32_t:
    //   lo nibbles = elements 0..15 (packed as 4 uint32_t, 1 nibble per byte in low 4 bits)
    //   hi nibbles = elements 16..31 (packed as 4 uint32_t, 1 nibble per byte in high 4 bits)
    // Value stored = clamp(round(w_i8 * (7.0f / amax_i8)) + 8, 1, 15) -> symmetric [-7, +7] + 8.
    const int nb = n_in >> 5;
    const size_t total = static_cast<size_t>(n_out) * static_cast<size_t>(nb);
    constexpr size_t kWg = 64;
    const size_t n_wg = (total + kWg - 1) / kWg;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(n_wg * kWg), sycl::range<1>(kWg)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const size_t idx = it.get_global_id(0);
                if (idx >= total) return;
                es::simd<int32_t, 8> w8 = es::block_load<int32_t, 8>(Wq + idx * 8u);
                es::simd<int8_t, 32> wb = w8.template bit_cast_view<int8_t>();
                es::simd<float, 32> wf(wb);
                const float amax = es::hmax<float>(es::abs(wf));
                es::simd<uint16_t, 1> dh1(Wd[idx]);
                const float d_q8 = es::simd<float, 1>(dh1.template bit_cast_view<sycl::half>())[0];
                const float d4 = d_q8 * (amax * (1.0f / 7.0f));
                es::simd<uint32_t, 4> p4(0x88888888u);
                if (amax > 0.0f) {
                    es::simd<int32_t, 32> q = es::rnde<int32_t>(wf * (7.0f / amax)) + 8;
                    q = es::max<int32_t>(q, 1);
                    q = es::min<int32_t>(q, 15);
                    es::simd<uint8_t, 16> lo(q.template select<16, 1>(0));
                    es::simd<uint8_t, 16> hi(q.template select<16, 1>(16));
                    es::simd<uint8_t, 16> packed = lo | (hi << 4);
                    p4 = packed.template bit_cast_view<uint32_t>();
                }
                es::block_store<uint32_t, 4>(Wq4 + idx * 4u, p4);
                es::simd<sycl::half, 1> d4h(d4);
                Wd4[idx] = d4h.template bit_cast_view<uint16_t>()[0];
            });
    });
}

void launch_q4_output_online_xe2(sycl::queue & q,
                                 const uint32_t * Wq4, const uint16_t * Wd4,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int parts,
                                 float * part_max, int32_t * part_id, float * part_sum) {
    // Each 8 blocks (256 weights) is only 128 bytes (32 uint32_t) -> 1x 128B LSC burst!
    // Uses signed s8 x s8 dp4a with values in [1..15], correcting by -8 * sum(xq_block).
    constexpr int kWgSize = 32;
    constexpr uint32_t kValSlm = 0u;
    constexpr uint32_t kIdSlm = kWgSize * 4u;
    constexpr uint32_t kSumSlm = kWgSize * 8u;
    constexpr uint32_t kTotalSlm = kWgSize * 12u;
    const int nb = n_in >> 5;
    const int k_u32_q4 = n_in >> 3;
    const int n_chunks = nb >> 3;
    const int stride = parts * kWgSize;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(parts) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                es::slm_init<kTotalSlm>();
                const int wg = static_cast<int>(it.get_group(0));
                const int lid = static_cast<int>(it.get_local_id(0));
                const int gtid = wg * kWgSize + lid;

                float bv = -3.402823466e+38f;
                int32_t bi = 0x7fffffff;
                float bs = 0.0f;

                const es::simd<int32_t, 16> ones16(0x01010101);
                const es::simd<uint32_t, 32> mask0f(0x0F0F0F0Fu);

                for (int row = gtid; row < n_out; row += stride) {
                    const uint32_t * row_w4 = Wq4 + static_cast<size_t>(row) * k_u32_q4;
                    const uint16_t * row_d4 = Wd4 + static_cast<size_t>(row) * nb;
                    es::simd<float, 8> acc_v(0.0f);

                    for (int ch = 0; ch < n_chunks; ++ch) {
                        const int kb0 = ch * 8;
                        es::simd<uint32_t, 32> p32 = es::block_load<uint32_t, 32>(row_w4 + static_cast<size_t>(ch) * 32u);
                        es::simd<uint16_t, 8> dh8 = es::block_load<uint16_t, 8>(row_d4 + kb0);
                        es::simd<float, 8> df = es::simd<float, 8>(dh8.template bit_cast_view<sycl::half>());
                        es::simd<int32_t, 64> x64 = es::block_load<int32_t, 64>(xq + static_cast<size_t>(ch) * 64u);
                        es::simd<float, 8> xd8 = es::block_load<float, 8>(xd + kb0);

                        es::simd<uint32_t, 32> lo_u = p32 & mask0f;
                        es::simd<uint32_t, 32> hi_u = (p32 >> 4) & mask0f;
                        es::simd<int32_t, 32> lo32 = lo_u.template bit_cast_view<int32_t>();
                        es::simd<int32_t, 32> hi32 = hi_u.template bit_cast_view<int32_t>();

                        es::simd<int32_t, 8> blk_sum;
                        #pragma unroll
                        for (int bp = 0; bp < 4; ++bp) {
                            es::simd<int32_t, 16> w16;
                            w16.template select<4, 1>(0) = lo32.template select<4, 1>(bp * 8 + 0);
                            w16.template select<4, 1>(4) = hi32.template select<4, 1>(bp * 8 + 0);
                            w16.template select<4, 1>(8) = lo32.template select<4, 1>(bp * 8 + 4);
                            w16.template select<4, 1>(12) = hi32.template select<4, 1>(bp * 8 + 4);
                            es::simd<int32_t, 16> x16 = x64.template select<16, 1>(bp * 16);
                            es::simd<int32_t, 16> p = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                                es::simd<int32_t, 16>(0), w16, x16);
                            es::simd<int32_t, 16> sx = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                                es::simd<int32_t, 16>(0), ones16, x16);
                            es::simd<int32_t, 16> d = p - (sx << 3);
                            es::simd<int32_t, 8> h8;
                            h8.template select<4, 1>(0) = d.template select<4, 1>(0) + d.template select<4, 1>(4);
                            h8.template select<4, 1>(4) = d.template select<4, 1>(8) + d.template select<4, 1>(12);
                            es::simd<int32_t, 4> h4 = h8.template select<4, 2>(0) + h8.template select<4, 2>(1);
                            blk_sum[bp * 2] = h4[0] + h4[1];
                            blk_sum[bp * 2 + 1] = h4[2] + h4[3];
                        }
                        acc_v += (df * xd8) * es::simd<float, 8>(blk_sum);
                    }
                    const float v = reduce_sum_8(acc_v);
                    if (esimd_isfinite(v)) {
                        if (bi == 0x7fffffff) {
                            bv = v; bi = row; bs = 1.0f;
                        } else if (v > bv) {
                            bs = bs * esimd_expf(bv - v) + 1.0f;
                            bv = v; bi = row;
                        } else {
                            if (v == bv && row < bi) bi = row;
                            bs += esimd_expf(v - bv);
                        }
                    }
                }

                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kValSlm + static_cast<uint32_t>(lid * 4)), es::simd<float, 1>(bv));
                es::slm_scatter<int32_t, 1>(es::simd<uint32_t, 1>(kIdSlm + static_cast<uint32_t>(lid * 4)), es::simd<int32_t, 1>(bi));
                es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kSumSlm + static_cast<uint32_t>(lid * 4)), es::simd<float, 1>(bs));
                es::barrier();

                if (lid == 0) {
                    es::simd<float, kWgSize> vs = es::slm_block_load<float, kWgSize>(kValSlm);
                    es::simd<int32_t, kWgSize> ids = es::slm_block_load<int32_t, kWgSize>(kIdSlm);
                    es::simd<float, kWgSize> sums = es::slm_block_load<float, kWgSize>(kSumSlm);
                    float fv = -3.402823466e+38f;
                    int32_t fi = 0x7fffffff;
                    float fs = 0.0f;
                    for (int i = 0; i < kWgSize; ++i) {
                        const int32_t ri = ids[i];
                        const float rv = vs[i];
                        const float rs = sums[i];
                        if (ri == 0x7fffffff) continue;
                        if (fi == 0x7fffffff) {
                            fv = rv; fi = ri; fs = rs;
                        } else if (rv > fv) {
                            fs = fs * esimd_expf(fv - rv) + rs;
                            fv = rv; fi = ri;
                        } else {
                            if (rv == fv && ri < fi) fi = ri;
                            fs += rs * esimd_expf(rv - fv);
                        }
                    }
                    part_max[wg] = fv;
                    part_id[wg] = fi;
                    part_sum[wg] = fs;
                }
            });
    });
}

void launch_q4_output_logits_xe2(sycl::queue & q,
                                 const uint32_t * Wq4, const uint16_t * Wd4,
                                 const int32_t * xq, const float * xd,
                                 float * logits_out, int n_out, int n_in) {
    constexpr int kWgSize = 32;
    const int n_wg = (n_out + kWgSize - 1) / kWgSize;
    const int nb = n_in >> 5;
    const int k_u32_q4 = n_in >> 3;
    const int n_chunks = nb >> 3;

    q.submit([&](sycl::handler & h) {
        h.parallel_for(
            sycl::nd_range<1>(sycl::range<1>(static_cast<size_t>(n_wg) * kWgSize),
                              sycl::range<1>(kWgSize)),
            [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                const int row = static_cast<int>(it.get_global_id(0));
                if (row >= n_out) return;
                const es::simd<int32_t, 16> ones16(0x01010101);
                const es::simd<uint32_t, 32> mask0f(0x0F0F0F0Fu);
                const uint32_t * row_w4 = Wq4 + static_cast<size_t>(row) * k_u32_q4;
                const uint16_t * row_d4 = Wd4 + static_cast<size_t>(row) * nb;
                es::simd<float, 8> acc_v(0.0f);
                for (int ch = 0; ch < n_chunks; ++ch) {
                    const int kb0 = ch * 8;
                    es::simd<uint32_t, 32> p32 = es::block_load<uint32_t, 32>(row_w4 + static_cast<size_t>(ch) * 32u);
                    es::simd<uint16_t, 8> dh8 = es::block_load<uint16_t, 8>(row_d4 + kb0);
                    es::simd<float, 8> df = es::simd<float, 8>(dh8.template bit_cast_view<sycl::half>());
                    es::simd<int32_t, 64> x64 = es::block_load<int32_t, 64>(xq + static_cast<size_t>(ch) * 64u);
                    es::simd<float, 8> xd8 = es::block_load<float, 8>(xd + kb0);
                    es::simd<uint32_t, 32> lo_u = p32 & mask0f;
                    es::simd<uint32_t, 32> hi_u = (p32 >> 4) & mask0f;
                    es::simd<int32_t, 32> lo32 = lo_u.template bit_cast_view<int32_t>();
                    es::simd<int32_t, 32> hi32 = hi_u.template bit_cast_view<int32_t>();
                    es::simd<int32_t, 8> blk_sum;
                    #pragma unroll
                    for (int bp = 0; bp < 4; ++bp) {
                        es::simd<int32_t, 16> w16;
                        w16.template select<4, 1>(0) = lo32.template select<4, 1>(bp * 8 + 0);
                        w16.template select<4, 1>(4) = hi32.template select<4, 1>(bp * 8 + 0);
                        w16.template select<4, 1>(8) = lo32.template select<4, 1>(bp * 8 + 4);
                        w16.template select<4, 1>(12) = hi32.template select<4, 1>(bp * 8 + 4);
                        es::simd<int32_t, 16> x16 = x64.template select<16, 1>(bp * 16);
                        es::simd<int32_t, 16> p = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                            es::simd<int32_t, 16>(0), w16, x16);
                        es::simd<int32_t, 16> sx = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(
                            es::simd<int32_t, 16>(0), ones16, x16);
                        es::simd<int32_t, 16> d = p - (sx << 3);
                        es::simd<int32_t, 8> h8;
                        h8.template select<4, 1>(0) = d.template select<4, 1>(0) + d.template select<4, 1>(4);
                        h8.template select<4, 1>(4) = d.template select<4, 1>(8) + d.template select<4, 1>(12);
                        es::simd<int32_t, 4> h4 = h8.template select<4, 2>(0) + h8.template select<4, 2>(1);
                        blk_sum[bp * 2] = h4[0] + h4[1];
                        blk_sum[bp * 2 + 1] = h4[2] + h4[3];
                    }
                    acc_v += (df * xd8) * es::simd<float, 8>(blk_sum);
                }
                logits_out[row] = reduce_sum_8(acc_v);
            });
    });
}

void launch_q8_gemm_xmx_s8_xe2(sycl::queue & q,
                               const int32_t * Wq, const uint16_t * Wd,
                               const int32_t * xq, const float * xd,
                               float * y, int y_stride,
                               int n_out, int n_in, int T, bool relu2) {
    if (T <= 0 || n_out <= 0 || n_in <= 0) return;
    if (relu2) {
        launch_q8_gemm_xmx_s8_impl<true>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    } else {
        launch_q8_gemm_xmx_s8_impl<false>(q, Wq, Wd, xq, xd, y, y_stride, n_out, n_in, T);
    }
}

}  // namespace nc_sycl_q8
