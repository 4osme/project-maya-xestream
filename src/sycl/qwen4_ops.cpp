#include "qwen4_ops.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/math.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace maya::qwen4 {
namespace {
namespace es = sycl::ext::intel::esimd;
constexpr std::size_t wg_width = 128;
constexpr std::size_t sg_width = 16;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

float sigmoid(float x) {
    const float z = sycl::exp(-sycl::fabs(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

float silu(float x) { return x * sigmoid(x); }

float softplus(float x) {
    return x > 20.0f ? x : sycl::log1p(sycl::exp(x));
}

unsigned precision_index(xmx::Bits bits) {
    switch (bits) {
        case xmx::Bits::i2: return 0;
        case xmx::Bits::i4: return 1;
        case xmx::Bits::i8: return 2;
        case xmx::Bits::bf16: return 3;
    }
    throw std::invalid_argument("invalid XMX expert precision");
}

constexpr std::size_t row_pad(std::size_t rows) {
    return rows == 1 ? 1 : rows <= 4 ? 4 : (rows + 7) / 8 * 8;
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::invalid_argument("invalid Qwen4 matrix dimensions");
    }
    return a * b;
}
} // namespace

sycl::event rmsnorm_and_quantize(sycl::queue& queue, std::size_t width, const float* x,
                                 const float* weights, float* fp_out, xmx::Activation* bf_out,
                                 xmx::IntegerScratch* scratch, std::size_t rows,
                                 const Events& deps, bool zero_centered, std::size_t group_size,
                                 float* post_streams,
                                 const float* post_branch_out,
                                 const float* post_branch_scale,
                                 const float* inject_w,
                                 float* branch_partial,
                                 xmx::Activation* streams_bf) {
    const std::size_t slice = group_size ? group_size : width;
    if (!rows || !width || width % xmx::group_k != 0 || slice % xmx::group_k != 0 ||
        width % slice != 0 || !x || !weights || (!fp_out && !bf_out)) {
        throw std::invalid_argument("invalid Qwen4 rmsnorm_and_quantize arguments");
    }
    const bool fuse_post = (post_streams && post_branch_out && post_branch_scale);
    if (fuse_post && (width != hc_width || slice != hidden)) {
        throw std::invalid_argument("fused hc_post + rmsnorm_and_quantize requires hc_width/hidden");
    }
    const std::size_t num_slices = width / slice;
    const std::size_t groups_per_slice = slice / xmx::group_k;
    const std::size_t groups_per_row = width / xmx::group_k;
    constexpr std::size_t sg_per_wg = 16;
    constexpr std::size_t threads = sg_per_wg * sg_width; // 256
    const auto padded = scratch ? row_pad(rows) : rows;
    if (scratch) {
        const auto need = padded * groups_per_row;
        if (!scratch->values || !scratch->scales || need > scratch->groups ||
            reinterpret_cast<std::uintptr_t>(scratch->values) % 16) {
            throw std::invalid_argument("insufficient or unaligned integer scratch for Qwen4 rmsnorm_and_quantize");
        }
    }
    Events all_deps = deps;
    if (scratch && scratch->busy) all_deps.push_back(*scratch->busy);
    std::int8_t* q_vals = scratch ? scratch->values : nullptr;
    float* q_scales = scratch ? scratch->scales : nullptr;

    // Fast ESIMD 256-byte LSC block-load/store path for Hyper-Connection RMSNorm + Group-128 INT8 quantize.
    if (width == hc_width && slice == hidden && ((fp_out != nullptr) != (bf_out != nullptr)) &&
        q_vals != nullptr && zero_centered) {
        const bool write_bf = (bf_out != nullptr);
        const bool fuse_inject_flag = (inject_w != nullptr && branch_partial != nullptr);
        auto done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(all_deps);
            handler.parallel_for(
                sycl::nd_range<2>({padded * hc_streams, 16u}, {1u, 16u}),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    // SLM: [0..256) = 16 x float4 for sum_sq; [256..512) = 16 x float4 for inj_dot[4]
                    es::slm_init<512u>();
                    const std::size_t wg_id = item.get_group(0);
                    const std::size_t row = wg_id / hc_streams;
                    const std::size_t sl = wg_id % hc_streams;
                    const std::size_t sg = item.get_local_id(1); // 0..15
                    const std::size_t col0 = sl * hidden + sg * xmx::group_k;
                    const std::size_t base = row * hc_width + col0;
                    const std::size_t grp_idx = row * (hc_width / xmx::group_k) + sl * 16u + sg;

                    if (row >= rows) {
                        es::simd<std::uint32_t, 16> z16(0u);
                        auto* qdst = reinterpret_cast<std::uint32_t*>(q_vals + grp_idx * xmx::group_k);
                        es::block_store<std::uint32_t, 16>(qdst, z16);
                        es::block_store<std::uint32_t, 16>(qdst + 16u, z16);
                        q_scales[grp_idx] = 0.0f;
                        return;
                    }

                    auto sum64 = [](es::simd<float, 64> v) SYCL_ESIMD_FUNCTION -> float {
                        es::simd<float, 32> s32 = v.template select<32, 1>(0).read() + v.template select<32, 1>(32).read();
                        es::simd<float, 16> s16 = s32.template select<16, 1>(0).read() + s32.template select<16, 1>(16).read();
                        es::simd<float, 8>  s8  = s16.template select<8, 1>(0).read() + s16.template select<8, 1>(8).read();
                        es::simd<float, 4>  s4  = s8.template select<4, 1>(0).read() + s8.template select<4, 1>(4).read();
                        return (s4[0] + s4[1]) + (s4[2] + s4[3]);
                    };

                    es::simd<float, 64> x0, x1;
                    if (streams_bf) {
                        x0 = es::block_load<xmx::Activation, 64>(streams_bf + base);
                        x1 = es::block_load<xmx::Activation, 64>(streams_bf + base + 64u);
                        if (fuse_post) {
                            const float bscale = post_branch_scale[row * hc_streams + sl];
                            const std::size_t bbase = row * hidden + sg * xmx::group_k;
                            x0 += bscale * es::block_load<float, 64>(post_branch_out + bbase);
                            x1 += bscale * es::block_load<float, 64>(post_branch_out + bbase + 64u);
                            es::block_store<xmx::Activation, 64>(streams_bf + base, es::simd<xmx::Activation, 64>(x0));
                            es::block_store<xmx::Activation, 64>(streams_bf + base + 64u, es::simd<xmx::Activation, 64>(x1));
                        }
                    } else if (fuse_post) {
                        const float bscale = post_branch_scale[row * hc_streams + sl];
                        const std::size_t bbase = row * hidden + sg * xmx::group_k;
                        x0 = es::block_load<float, 64>(post_streams + base) +
                             bscale * es::block_load<float, 64>(post_branch_out + bbase);
                        x1 = es::block_load<float, 64>(post_streams + base + 64u) +
                             bscale * es::block_load<float, 64>(post_branch_out + bbase + 64u);
                        es::block_store<float, 64>(post_streams + base, x0);
                        es::block_store<float, 64>(post_streams + base + 64u, x1);
                    } else {
                        x0 = es::block_load<float, 64>(x + base);
                        x1 = es::block_load<float, 64>(x + base + 64u);
                    }

                    const float lsum = sum64(x0 * x0 + x1 * x1);
                    es::simd<float, 4> ps(0.0f);
                    ps[0] = lsum;
                    es::slm_block_store<float, 4>(static_cast<std::uint32_t>(sg * 16u), ps);
                    es::barrier();

                    float norm2 = 0.0f;
                    #pragma unroll
                    for (std::uint32_t i = 0; i < 16u; ++i) {
                        norm2 += es::slm_block_load<float, 4>(i * 16u)[0];
                    }
                    const float scale = es::rsqrt(norm2 / static_cast<float>(hidden) + rms_eps);

                    es::simd<float, 64> w0 = es::block_load<float, 64>(weights + col0);
                    es::simd<float, 64> w1 = es::block_load<float, 64>(weights + col0 + 64u);
                    es::simd<float, 64> z0 = x0 * (scale * (1.0f + w0));
                    es::simd<float, 64> z1 = x1 * (scale * (1.0f + w1));
                    if (write_bf) {
                        es::block_store<xmx::Activation, 64>(bf_out + base, es::simd<xmx::Activation, 64>(z0));
                        es::block_store<xmx::Activation, 64>(bf_out + base + 64u, es::simd<xmx::Activation, 64>(z1));
                    } else {
                        es::block_store<float, 64>(fp_out + base, z0);
                        es::block_store<float, 64>(fp_out + base + 64u, z1);
                    }

                    if (fuse_inject_flag) {
                        es::simd<float, 4> inj(0.0f);
                        #pragma unroll
                        for (std::size_t s = 0; s < hc_streams; ++s) {
                            auto iw0 = es::block_load<float, 64>(inject_w + s * hc_width + col0);
                            auto iw1 = es::block_load<float, 64>(inject_w + s * hc_width + col0 + 64u);
                            inj[s] = sum64(z0 * iw0 + z1 * iw1);
                        }
                        es::slm_block_store<float, 4>(static_cast<std::uint32_t>(256u + sg * 16u), inj);
                        es::barrier();
                        if (sg == 0) {
                            es::simd<float, 4> tot(0.0f);
                            #pragma unroll
                            for (std::uint32_t i = 0; i < 16u; ++i) {
                                tot += es::slm_block_load<float, 4>(256u + i * 16u);
                            }
                            #pragma unroll
                            for (std::size_t s = 0; s < hc_streams; ++s) {
                                branch_partial[row * (hc_streams * hc_streams) + s * hc_streams + sl] = tot[s];
                            }
                        }
                    }

                    es::simd<xmx::Activation, 64> bf0 = z0;
                    es::simd<xmx::Activation, 64> bf1 = z1;
                    es::simd<float, 64> qf0 = bf0;
                    es::simd<float, 64> qf1 = bf1;
                    es::simd<float, 64> am = es::max(es::abs(qf0), es::abs(qf1));
                    es::simd<float, 32> m32 = es::max(am.template select<32, 1>(0).read(), am.template select<32, 1>(32).read());
                    es::simd<float, 16> m16 = es::max(m32.template select<16, 1>(0).read(), m32.template select<16, 1>(16).read());
                    es::simd<float, 8>  m8  = es::max(m16.template select<8, 1>(0).read(), m16.template select<8, 1>(8).read());
                    es::simd<float, 4>  m4  = es::max(m8.template select<4, 1>(0).read(), m8.template select<4, 1>(4).read());
                    float peak = m4[0];
                    if (m4[1] > peak) peak = m4[1];
                    if (m4[2] > peak) peak = m4[2];
                    if (m4[3] > peak) peak = m4[3];
                    const bool valid_p = (peak > 0.0f) && (peak < 1e30f);
                    es::simd<std::int8_t, 64> qi0(0), qi1(0);
                    if (valid_p) {
                        const float inv = 127.0f / peak;
                        qi0 = es::rnde<float>(es::min(es::max(qf0 * inv, -127.0f), 127.0f));
                        qi1 = es::rnde<float>(es::min(es::max(qf1 * inv, -127.0f), 127.0f));
                    }
                    auto* qdst = reinterpret_cast<std::uint32_t*>(q_vals + grp_idx * xmx::group_k);
                    es::block_store<std::uint32_t, 16>(qdst, qi0.template bit_cast_view<std::uint32_t>().read());
                    es::block_store<std::uint32_t, 16>(qdst + 16u, qi1.template bit_cast_view<std::uint32_t>().read());
                    q_scales[grp_idx] = valid_p ? (peak / 127.0f)
                        : ((peak == 0.0f) ? 0.0f : std::numeric_limits<float>::quiet_NaN());
                });
        });
        scratch->prepared = done;
        scratch->busy = done;
        return done;
    }

    auto done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(all_deps);
        handler.parallel_for(sycl::nd_range<1>(padded * num_slices * threads, threads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto wg_id = item.get_group_linear_id();
                const auto row = wg_id / num_slices;
                const auto sl = wg_id % num_slices;
                const auto sg = item.get_sub_group();
                const auto sg_id = sg.get_group_linear_id();
                const auto lane = sg.get_local_linear_id();
                const auto slice_col_base = sl * slice;
                const auto slice_grp_base = sl * groups_per_slice;
                if (row >= rows) {
                    if (q_vals) {
                        for (std::size_t lg = sg_id; lg < groups_per_slice; lg += sg_per_wg) {
                            const auto grp_idx = row * groups_per_row + slice_grp_base + lg;
                            for (std::size_t t = 0; t < 8; ++t) {
                                q_vals[grp_idx * xmx::group_k + t * sg_width + lane] = 0;
                            }
                            if (sg.leader()) q_scales[grp_idx] = 0.0f;
                        }
                    }
                    return;
                }
                // Register-cached single-pass path when slice == 2048 (16 groups == sg_per_wg).
                const bool single_pass = (groups_per_slice == sg_per_wg);
                float cached_x[8];
                float sum = 0.0f;
                if (single_pass) {
                    const auto base = row * width + slice_col_base + sg_id * xmx::group_k;
                    const float bscale = fuse_post ? post_branch_scale[row * hc_streams + sl] : 0.0f;
                    const auto bbase = row * hidden + sg_id * xmx::group_k;
                    for (std::size_t t = 0; t < 8; ++t) {
                        const auto off = t * sg_width + lane;
                        float v;
                        if (fuse_post) {
                            v = sycl::fma(bscale, post_branch_out[bbase + off], post_streams[base + off]);
                            post_streams[base + off] = v;
                        } else {
                            v = x[base + off];
                        }
                        cached_x[t] = v;
                        sum = sycl::fma(v, v, sum);
                    }
                } else {
                    for (std::size_t lg = sg_id; lg < groups_per_slice; lg += sg_per_wg) {
                        const auto base = row * width + slice_col_base + lg * xmx::group_k;
                        for (std::size_t t = 0; t < 8; ++t) {
                            const float v = x[base + t * sg_width + lane];
                            sum = sycl::fma(v, v, sum);
                        }
                    }
                }
                const float norm2 = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
                const float scale = sycl::rsqrt(norm2 / static_cast<float>(slice) + rms_eps);
                const bool fuse_inject = (inject_w != nullptr && branch_partial != nullptr && width == hc_width);
                float inj_dot[hc_streams]{};

                for (std::size_t lg = sg_id; lg < groups_per_slice; lg += sg_per_wg) {
                    const auto g = slice_grp_base + lg;
                    const auto base = row * width + g * xmx::group_k;
                    const auto grp_idx = row * groups_per_row + g;
                    float qv[8];
                    float peak = 0.0f;
                    bool bad = false;
                    for (std::size_t t = 0; t < 8; ++t) {
                        const auto col = g * xmx::group_k + t * sg_width + lane;
                        const float w = zero_centered ? (1.0f + weights[col]) : weights[col];
                        const float xv = single_pass ? cached_x[t] : x[base + t * sg_width + lane];
                        const float z = xv * scale * w;
                        if (fp_out) fp_out[row * width + col] = z;
                        if (fuse_inject) {
                            #pragma unroll
                            for (std::size_t s = 0; s < hc_streams; ++s) {
                                inj_dot[s] = sycl::fma(z, inject_w[s * hc_width + col], inj_dot[s]);
                            }
                        }
                        const auto bf = xmx::Activation(z);
                        if (bf_out) bf_out[row * width + col] = bf;
                        if (q_vals) {
                            const float bff = static_cast<float>(bf);
                            qv[t] = bff;
                            bad |= !sycl::isfinite(bff);
                            peak = sycl::fmax(peak, sycl::fabs(bff));
                        }
                    }
                    if (q_vals) {
                        peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
                        const bool invalid = sycl::any_of_group(sg, bad);
                        const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
                        for (std::size_t t = 0; t < 8; ++t) {
                            const auto off = t * sg_width + lane;
                            q_vals[grp_idx * xmx::group_k + off] = (peak > 0.0f && !invalid)
                                ? static_cast<std::int8_t>(sycl::rint(qv[t] * inv))
                                : static_cast<std::int8_t>(0);
                        }
                        if (sg.leader()) {
                            q_scales[grp_idx] = invalid ? sycl::nan(0u) : peak / 127.0f;
                        }
                    }
                }
                if (fuse_inject) {
                    #pragma unroll
                    for (std::size_t s = 0; s < hc_streams; ++s) {
                        const float partial = sycl::reduce_over_group(item.get_group(), inj_dot[s], sycl::plus<float>());
                        if (item.get_local_linear_id() == 0) {
                            branch_partial[row * (hc_streams * hc_streams) + s * hc_streams + sl] = partial;
                        }
                    }
                }
            });
    });
    if (scratch) {
        scratch->prepared = done;
        scratch->busy = done;
    }
    return done;
}

sycl::event cast_fp32_to_bf16(sycl::queue& queue, const float* src, xmx::Activation* dst,
                              std::size_t count, const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            dst[i] = xmx::Activation(src[i]);
        });
    });
}

sycl::event hc_silu_div_bf16(sycl::queue& queue, const float* src, xmx::Activation* dst,
                             std::size_t count, const Events& deps) {
    constexpr float inv_streams = 1.0f / static_cast<float>(hc_streams);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
            dst[i] = xmx::Activation(silu(src[i] * inv_streams));
        });
    });
}

sycl::event hc_silu_div_quant(sycl::queue& queue, std::size_t rows, const float* src,
                              xmx::Activation* bf_out, xmx::IntegerScratch& out_scratch,
                              const Events& deps,
                              const float* branch_partial,
                              float* branch_scale) {
    constexpr float inv_streams = 1.0f / static_cast<float>(hc_streams);
    constexpr std::size_t groups_per_row = hc_lowrank / xmx::group_k; // 256 / 128 = 2
    const auto padded = row_pad(rows);
    if (!rows || !src || !out_scratch.values || !out_scratch.scales ||
        padded * groups_per_row > out_scratch.groups) {
        throw std::invalid_argument("invalid Qwen4 hc_silu_div_quant arguments");
    }
    Events all_deps = deps;
    if (out_scratch.busy) all_deps.push_back(*out_scratch.busy);
    std::int8_t* q_vals = out_scratch.values;
    float* q_scales = out_scratch.scales;

    auto done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(all_deps);
        handler.parallel_for(
            sycl::nd_range<1>(padded * groups_per_row * sg_width, sg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto grp_idx = item.get_group_linear_id();
                const auto row = grp_idx / groups_per_row;
                const auto g = grp_idx % groups_per_row;
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();

                if (row >= rows) {
                    for (std::size_t t = 0; t < 8; ++t) {
                        q_vals[grp_idx * xmx::group_k + t * sg_width + lane] = 0;
                    }
                    if (sg.leader()) q_scales[grp_idx] = 0.0f;
                    return;
                }

                float qv[8];
                float peak = 0.0f;
                bool bad = false;
                for (std::size_t t = 0; t < 8; ++t) {
                    const auto col = g * xmx::group_k + t * sg_width + lane;
                    const float val = silu(src[row * hc_lowrank + col] * inv_streams);
                    const auto bf = xmx::Activation(val);
                    if (bf_out) bf_out[row * hc_lowrank + col] = bf;
                    const float bff = static_cast<float>(bf);
                    qv[t] = bff;
                    bad |= !sycl::isfinite(bff);
                    peak = sycl::fmax(peak, sycl::fabs(bff));
                }
                peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
                const bool invalid = sycl::any_of_group(sg, bad);
                const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
                for (std::size_t t = 0; t < 8; ++t) {
                    q_vals[grp_idx * xmx::group_k + t * sg_width + lane] =
                        (peak > 0.0f && !invalid)
                            ? static_cast<std::int8_t>(sycl::rint(qv[t] * inv)) : 0;
                }
                if (sg.leader()) {
                    q_scales[grp_idx] = invalid ? sycl::nan(0u) : peak / 127.0f;
                }
                if (branch_partial && branch_scale && g == 0 && lane < hc_streams) {
                    const float* bp = branch_partial + row * (hc_streams * hc_streams) + lane * hc_streams;
                    const float sum = (bp[0] + bp[1]) + (bp[2] + bp[3]);
                    branch_scale[row * hc_streams + lane] = 2.0f * sigmoid(sum * inv_streams);
                }
            });
    });
    out_scratch.prepared = done;
    out_scratch.busy = done;
    return done;
}

sycl::event hc_pre_mix(sycl::queue& queue, std::size_t rows, const float* hc_normed,
                       const float* hc_up_logits, const float* inject_w, float* layer_in,
                       float* branch_scale, const Events& deps,
                       xmx::Activation* bf_out,
                       xmx::IntegerScratch* scratch) {
    constexpr float inv_streams = 1.0f / static_cast<float>(hc_streams);
    if (inject_w && branch_scale) {
        constexpr std::size_t groups_per_quarter = (hidden / hc_streams) / xmx::group_k; // 512 / 128 = 4
        constexpr std::size_t groups_per_row = hidden / xmx::group_k;                    // 2048 / 128 = 16
        const auto padded = scratch ? row_pad(rows) : rows;
        if (scratch) {
            const auto need = padded * groups_per_row;
            if (!scratch->values || !scratch->scales || need > scratch->groups ||
                reinterpret_cast<std::uintptr_t>(scratch->values) % 16) {
                throw std::invalid_argument("insufficient or unaligned integer scratch for Qwen4 hc_pre_mix");
            }
        }
        Events all_deps = deps;
        if (scratch && scratch->busy) all_deps.push_back(*scratch->busy);
        std::int8_t* q_vals = scratch ? scratch->values : nullptr;
        float* q_scales = scratch ? scratch->scales : nullptr;

        auto done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(all_deps);
            handler.parallel_for(sycl::nd_range<1>(padded * hc_streams * wg_width, wg_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto gid = item.get_group_linear_id();
                    const auto row = gid / hc_streams;
                    const auto s = gid % hc_streams;
                    const auto lane = item.get_local_linear_id();
                    const auto sg = item.get_sub_group();
                    const auto sg_id = sg.get_group_linear_id();
                    const auto sg_lane = sg.get_local_linear_id();

                    if (row >= rows) {
                        if (q_vals && sg_id < groups_per_quarter) {
                            const auto g = s * groups_per_quarter + sg_id;
                            const auto grp_idx = row * groups_per_row + g;
                            for (std::size_t t = 0; t < 8; ++t) {
                                q_vals[grp_idx * xmx::group_k + t * sg_width + sg_lane] = 0;
                            }
                            if (sg.leader()) q_scales[grp_idx] = 0.0f;
                        }
                        return;
                    }

                    if (q_vals || bf_out) {
                        if (sg_id < groups_per_quarter) {
                            const auto g = s * groups_per_quarter + sg_id;
                            const auto grp_idx = row * groups_per_row + g;
                            float qv[8];
                            float peak = 0.0f;
                            bool bad = false;
                            for (std::size_t t = 0; t < 8; ++t) {
                                const auto col = g * xmx::group_k + t * sg_width + sg_lane;
                                float acc = 0.0f;
                                #pragma unroll
                                for (std::size_t stream = 0; stream < hc_streams; ++stream) {
                                    const auto off = row * hc_width + stream * hidden + col;
                                    acc = sycl::fma(sigmoid(hc_up_logits[off]), hc_normed[off], acc);
                                }
                                const float val = acc * inv_streams;
                                layer_in[row * hidden + col] = val;
                                const auto bf = xmx::Activation(val);
                                if (bf_out) bf_out[row * hidden + col] = bf;
                                if (q_vals) {
                                    const float bff = static_cast<float>(bf);
                                    qv[t] = bff;
                                    bad |= !sycl::isfinite(bff);
                                    peak = sycl::fmax(peak, sycl::fabs(bff));
                                }
                            }
                            if (q_vals) {
                                peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
                                const bool invalid = sycl::any_of_group(sg, bad);
                                const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
                                for (std::size_t t = 0; t < 8; ++t) {
                                    q_vals[grp_idx * xmx::group_k + t * sg_width + sg_lane] =
                                        (peak > 0.0f && !invalid)
                                            ? static_cast<std::int8_t>(sycl::rint(qv[t] * inv)) : 0;
                                }
                                if (sg.leader()) {
                                    q_scales[grp_idx] = invalid ? sycl::nan(0u) : peak / 127.0f;
                                }
                            }
                        }
                    } else {
                        constexpr auto cols_per_group = hidden / hc_streams;
                        for (std::size_t c = lane; c < cols_per_group; c += wg_width) {
                            const auto col = s * cols_per_group + c;
                            float acc = 0.0f;
                            #pragma unroll
                            for (std::size_t stream = 0; stream < hc_streams; ++stream) {
                                const auto off = row * hc_width + stream * hidden + col;
                                acc = sycl::fma(sigmoid(hc_up_logits[off]), hc_normed[off], acc);
                            }
                            layer_in[row * hidden + col] = acc * inv_streams;
                        }
                    }

                    const float* f = hc_normed + row * hc_width;
                    const float* w = inject_w + s * hc_width;
                    float dot = 0.0f;
                    for (std::size_t k = lane; k < hc_width; k += wg_width) {
                        dot = sycl::fma(f[k], w[k], dot);
                    }
                    const float sum = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
                    if (lane == 0) branch_scale[row * hc_streams + s] = 2.0f * sigmoid(sum * inv_streams);
                });
        });
        if (scratch) {
            scratch->prepared = done;
            scratch->busy = done;
        }
        return done;
    }
    auto mix_ev = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * hidden), [=](sycl::id<1> idx) {
            const auto i = idx[0];
            const auto row = i / hidden;
            const auto col = i % hidden;
            float acc = 0.0f;
            #pragma unroll
            for (std::size_t s = 0; s < hc_streams; ++s) {
                const auto off = row * hc_width + s * hidden + col;
                acc = sycl::fma(sigmoid(hc_up_logits[off]), hc_normed[off], acc);
            }
            layer_in[i] = acc * inv_streams;
        });
    });
    return mix_ev;
}

sycl::event argmax_rows(sycl::queue& queue, std::size_t rows, std::size_t cols,
                        const float* logits, std::uint32_t* out_ids, const Events& deps,
                        float* out_top1_prob) {
    if (!rows || !cols || !logits || !out_ids) {
        throw std::invalid_argument("invalid Qwen4 argmax_rows arguments");
    }
    constexpr std::size_t threads = 256;
    constexpr std::size_t num_sg = threads / sg_width; // 16
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> sg_val(num_sg, handler);
        sycl::local_accessor<std::uint32_t, 1> sg_idx(num_sg, handler);
        handler.parallel_for(sycl::nd_range<1>(rows * threads, threads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto row = item.get_group_linear_id();
                const auto lane = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const auto sg_id = sg.get_group_linear_id();
                const auto group = item.get_group();
                const float* row_ptr = logits + row * cols;

                float best_v = neg_inf;
                std::uint32_t best_i = 0;
                for (std::size_t j = lane; j < cols; j += threads) {
                    const float v = row_ptr[j];
                    if (v > best_v) {
                        best_v = v;
                        best_i = static_cast<std::uint32_t>(j);
                    }
                }
                const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                const std::uint32_t cand = (best_v == sg_max) ? best_i : static_cast<std::uint32_t>(cols);
                const std::uint32_t sg_pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                if (sg.leader()) {
                    sg_val[sg_id] = sg_max;
                    sg_idx[sg_id] = sg_pick;
                }
                sycl::group_barrier(group);
                if (lane == 0) {
                    float top_v = sg_val[0];
                    std::uint32_t top_i = sg_idx[0];
                    for (std::size_t s = 1; s < num_sg; ++s) {
                        if (sg_val[s] > top_v || (sg_val[s] == top_v && sg_idx[s] < top_i)) {
                            top_v = sg_val[s];
                            top_i = sg_idx[s];
                        }
                    }
                    out_ids[row] = top_i;
                    sg_val[0] = top_v;
                }
                if (out_top1_prob) {
                    sycl::group_barrier(group);
                    const float row_max = sg_val[0];
                    float local_sum = 0.0f;
                    for (std::size_t j = lane; j < cols; j += threads) {
                        local_sum += sycl::exp(row_ptr[j] - row_max);
                    }
                    const float sg_sum = sycl::reduce_over_group(sg, local_sum, sycl::plus<float>());
                    if (sg.leader()) sg_val[sg_id] = sg_sum;
                    sycl::group_barrier(group);
                    if (lane == 0) {
                        float total = 0.0f;
                        for (std::size_t s = 0; s < num_sg; ++s) total += sg_val[s];
                        out_top1_prob[row] = (total > 0.0f) ? (1.0f / total) : 0.0f;
                    }
                }
            });
    });
}

sycl::event hc_post_mix(sycl::queue& queue, std::size_t rows, float* streams,
                        const float* branch_out, const float* branch_scale,
                        const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(rows * hc_width), [=](sycl::id<1> idx) {
            const auto i = idx[0];
            const auto row = i / hc_width;
            const auto local = i % hc_width;
            const auto s = local / hidden;
            const auto col = local % hidden;
            streams[i] = sycl::fma(branch_scale[row * hc_streams + s], branch_out[row * hidden + col], streams[i]);
        });
    });
}

sycl::event hc_final_collapse(sycl::queue& queue, std::size_t rows, const float* hc_normed,
                              const float* hc_up_logits, float* out, const Events& deps) {
    return hc_pre_mix(queue, rows, hc_normed, hc_up_logits, nullptr, out, nullptr, deps);
}

static sycl::event gdn_rows(sycl::queue& queue, GdnArgs args, std::size_t rows, const Events& deps,
                     float* out_history = nullptr, float* out_state = nullptr,
                     GdnChunkScratch wy_scratch = {}, bool xmx_prefill = true,
                     GdnProfile* prof = nullptr) {
    // When out_history/out_state are provided with rows >= 2 (MTP speculative verification),
    // each intermediate row r < rows - 1 writes a rollback snapshot into out_history/out_state slot r,
    // and the final row writes directly into args.history/args.state (zero copy on full accept).
    const bool split_ckpt = (rows >= 2 && out_history && out_state);
    // Stage 1: Fused 8192-channel causal 4-tap Conv1d + SiLU on qkv [rows, 8192].
    // For prefill (rows > gdn_wy_chunk with scratch available), tile rows in 32-row chunks across
    // (num_tiles * 64) WGs after snapshotting the 3 halo rows per tile boundary into wy_scratch.w_bf
    // (0 extra VRAM, 1x memory traffic, bit-identical to serial Conv1d).
    const std::size_t conv_tiles = GdnChunkScratch::chunks_for(rows);
    const bool use_2d_conv = (!split_ckpt && rows > gdn_wy_chunk && wy_scratch.valid() &&
                              conv_tiles <= wy_scratch.max_chunks);
    sycl::event conv_done;
    if (use_2d_conv) {
        float* halo = reinterpret_cast<float*>(wy_scratch.w_bf);
        const std::size_t n_halos = conv_tiles - 1;
        auto halo_ev = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({n_halos, gdn_qkv_width}, {1, wg_width}),
                [=](sycl::nd_item<2> item) {
                    const auto h_idx = item.get_group(0);
                    const auto ch = item.get_global_id(1);
                    const std::size_t r_end = (h_idx + 1) * gdn_wy_chunk;
                    float* dst = halo + h_idx * (3 * gdn_qkv_width) + ch;
                    dst[0] = args.qkv[(r_end - 3) * gdn_qkv_width + ch];
                    dst[gdn_qkv_width] = args.qkv[(r_end - 2) * gdn_qkv_width + ch];
                    dst[2 * gdn_qkv_width] = args.qkv[(r_end - 1) * gdn_qkv_width + ch];
                });
        });
        if (prof) prof->conv.push_back(halo_ev);

        conv_done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(halo_ev);
            handler.parallel_for(
                sycl::nd_range<2>({conv_tiles, gdn_qkv_width}, {1, gdn_head_dim}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto t = item.get_group(0);
                    const auto ch = item.get_global_id(1);
                    const bool is_q = ch < gdn_k_width;
                    const bool is_k = (ch >= gdn_k_width) && (ch < 2 * gdn_k_width);
                    const bool do_norm = is_q || is_k;
                    const float* w = args.conv + ch * gdn_conv_taps;
                    const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                    const float* h_src = (t == 0)
                        ? (args.history + ch)
                        : (halo + (t - 1) * (3 * gdn_qkv_width) + ch);
                    float h0 = h_src[0];
                    float h1 = h_src[gdn_qkv_width];
                    float h2 = h_src[2 * gdn_qkv_width];
                    const std::size_t r0 = t * gdn_wy_chunk;
                    const std::size_t r1 = std::min(rows, r0 + gdn_wy_chunk);
                    for (std::size_t r = r0; r < r1; ++r) {
                        const auto off = r * gdn_qkv_width + ch;
                        const float x = args.qkv[off];
                        const float val = sycl::fma(h0, w0, sycl::fma(h1, w1, sycl::fma(h2, w2, x * w3)));
                        h0 = h1;
                        h1 = h2;
                        h2 = x;
                        float out_v = silu(val);
                        if (do_norm) {
                            const float sum2 = sycl::reduce_over_group(item.get_group(), out_v * out_v, sycl::plus<float>());
                            const float inv = is_k
                                ? sycl::rsqrt(sum2 + 1e-6f)
                                : sycl::rsqrt((sum2 + 1e-6f) * static_cast<float>(gdn_head_dim));
                            out_v *= inv;
                        }
                        args.qkv[off] = out_v;
                    }
                    if (t + 1 == conv_tiles) {
                        float* h_dst = args.history + ch;
                        h_dst[0] = h0;
                        h_dst[gdn_qkv_width] = h1;
                        h_dst[2 * gdn_qkv_width] = h2;
                    }
                });
        });
        if (prof) prof->conv.push_back(conv_done);
    } else {
        conv_done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::nd_range<1>(gdn_qkv_width, wg_width), [=](sycl::nd_item<1> item) {
                const auto ch = item.get_global_linear_id();
                const float* w = args.conv + ch * gdn_conv_taps;
                const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
                float* h = args.history + ch;
                float h0 = h[0];
                float h1 = h[gdn_qkv_width];
                float h2 = h[2 * gdn_qkv_width];
                for (std::size_t r = 0; r < rows; ++r) {
                    const auto off = r * gdn_qkv_width + ch;
                    const float x = args.qkv[off];
                    const float val = sycl::fma(h0, w0, sycl::fma(h1, w1, sycl::fma(h2, w2, x * w3)));
                    h0 = h1;
                    h1 = h2;
                    h2 = x;
                    args.qkv[off] = silu(val);
                    if (split_ckpt && r + 1 < rows) {
                        constexpr std::size_t h_stride = gdn_qkv_width * (gdn_conv_taps - 1);
                        float* h_ckpt = out_history + r * h_stride + ch;
                        h_ckpt[0] = h0;
                        h_ckpt[gdn_qkv_width] = h1;
                        h_ckpt[2 * gdn_qkv_width] = h2;
                    }
                }
                h[0] = h0;
                h[gdn_qkv_width] = h1;
                h[2 * gdn_qkv_width] = h2;
            });
        });
        if (prof) prof->conv.push_back(conv_done);
    }

    // Stage 2: Xe2 high-occupancy zero-spill GDN recurrence (adapted from Strata gdn_xe.hpp):
    // 32 v_heads x 8 col_blocks = 256 WGs (8 WGs/Xe2-core on B70), 64 threads/WG (4 sub-groups of 16).
    // For prefill (rows >= 16), hoist Q/K L2-norm and decay/beta out of the serial loop into a fully
    // parallel pre-pass (in-place on scratch qkv/a/b) and prefetch 8 tokens per SLM barrier (24x fewer barriers).
    constexpr std::size_t cb_cols = 16;
    constexpr std::size_t n_cb = gdn_head_dim / cb_cols; // 8
    constexpr std::size_t gdn_wg = cb_cols * 4;          // 64 threads (4 sub-groups of 16)
    constexpr std::size_t rpg = gdn_head_dim / 4;        // 32 state rows per thread
    sycl::event rec_done;
    if (rows >= 16) {
        const std::size_t num_chunks = GdnChunkScratch::chunks_for(rows);
        const bool use_wy_xmx = (rows >= gdn_wy_chunk && xmx_prefill && wy_scratch.valid() &&
                                 num_chunks <= wy_scratch.max_chunks && !out_history && !out_state);
        // Stage 1.5a: Parallel Q/K L2-norm in-place on args.qkv (already fused into conv_done when use_2d_conv).
        sycl::event norm_qk = conv_done;
        if (!use_2d_conv) {
            norm_qk = queue.submit([&](sycl::handler& handler) {
                handler.depends_on(conv_done);
                handler.parallel_for(
                    sycl::nd_range<1>(rows * 2 * gdn_k_heads * gdn_head_dim, gdn_head_dim),
                    [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                        const auto gid = item.get_group_linear_id();
                        const auto lane = item.get_local_linear_id();
                        const auto row = gid / (2 * gdn_k_heads);
                        const auto rem = gid % (2 * gdn_k_heads);
                        const bool is_k = rem >= gdn_k_heads;
                        const auto kh = is_k ? (rem - gdn_k_heads) : rem;
                        float* ptr = args.qkv + row * gdn_qkv_width + (is_k ? gdn_k_width : 0) + kh * gdn_head_dim;
                        const float x = ptr[lane];
                        const float sum2 = sycl::reduce_over_group(item.get_group(), x * x, sycl::plus<float>());
                        const float inv = is_k
                            ? sycl::rsqrt(sum2 + 1e-6f)
                            : sycl::rsqrt((sum2 + 1e-6f) * static_cast<float>(gdn_head_dim));
                        ptr[lane] = x * inv;
                    });
            });
            if (prof) prof->prep.push_back(norm_qk);
        }
        // Stage 1.5b: Parallel log-decay (for WY) or linear-decay (for scalar FP32) + beta precompute
        auto prep_ab = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::range<1>(rows * gdn_v_heads), [=](sycl::id<1> idx) {
                const auto i = idx[0];
                const auto vh = i % gdn_v_heads;
                const float rate = sycl::exp(args.a_log[vh]);
                const float log_dec = -rate * softplus(args.a[i] + args.dt_bias[vh]);
                args.a[i] = use_wy_xmx ? log_dec : sycl::exp(log_dec);
                args.b[i] = sigmoid(args.b[i]);
            });
        });

        if (prof) {
            prof->prep.push_back(prep_ab);
        }

        if (use_wy_xmx) {
            // Stage 2a: Paired K/Q-head ESIMD XMX BF16 DPAS Chunked WY preparation.
            // Because gdn_v_heads (32) = 2 * gdn_k_heads (16), each WG processes 1 K-head paired with
            // its 2 V-heads (vh0=2*kh, vh1=2*kh+1), sharing Q/K global loads and KK/QK XMX DPAS (2x fewer).
            static_assert(gdn_head_dim == 128 && gdn_wy_chunk == 32 && gdn_v_heads == 2 * gdn_k_heads);
            const auto grf_props = sycl::ext::oneapi::experimental::properties{
                sycl::ext::intel::experimental::grf_size<256>};
            auto wy_prep = queue.submit([&](sycl::handler& handler) {
                handler.depends_on({norm_qk, prep_ab});
                handler.parallel_for(
                    sycl::nd_range<2>({num_chunks * gdn_k_heads, 8}, {1, 8}), grf_props,
                    [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                        // SLM: 2 v_heads x (G, B, EXPG, EXPT = 512B) = 1024B + KBF(8192) + QBF(8192) + A(4096) + T(4096)
                        constexpr std::uint32_t OFF_G0    = 0u;
                        constexpr std::uint32_t OFF_B0    = 128u;
                        constexpr std::uint32_t OFF_EXPG0 = 256u;
                        constexpr std::uint32_t OFF_EXPT0 = 384u;
                        constexpr std::uint32_t OFF_G1    = 512u;
                        constexpr std::uint32_t OFF_B1    = 640u;
                        constexpr std::uint32_t OFF_EXPG1 = 768u;
                        constexpr std::uint32_t OFF_EXPT1 = 896u;
                        constexpr std::uint32_t OFF_KBF   = 1024u;   // 32x128 bf16 (8192 B)
                        constexpr std::uint32_t OFF_QBF   = 9216u;   // 32x128 bf16 (8192 B)
                        constexpr std::uint32_t OFF_A     = 17408u;  // 32x32 f32 (4096 B)
                        constexpr std::uint32_t OFF_T     = 21504u;  // 32x32 f32 (4096 B)
                        es::slm_init<25600u>();

                        const auto pgid = item.get_group(0);
                        const auto tid = item.get_local_id(1); // 0..7
                        const auto c = pgid / gdn_k_heads;
                        const auto kh = pgid % gdn_k_heads;
                        const auto vh0 = kh * 2u;
                        const std::size_t r0 = c * gdn_wy_chunk;
                        const std::size_t L = std::min<std::size_t>(gdn_wy_chunk, rows - r0);
                        const std::size_t col = tid * 16;

                        // Step 1: Parallel prefix sum for both paired v_heads (tid 0 -> vh0, tid 1 -> vh1).
                        if (tid < 2u) {
                            const auto vh = vh0 + tid;
                            const auto gid = c * gdn_v_heads + vh;
                            const std::uint32_t base_off = static_cast<std::uint32_t>(tid) * 512u;
                            es::simd<float, 32> g_v(0.0f), b_v(0.0f);
                            float acc = 0.0f;
                            for (std::size_t i = 0; i < gdn_wy_chunk; ++i) {
                                if (i < L) {
                                    acc += args.a[(r0 + i) * gdn_v_heads + vh];
                                    b_v[i] = args.b[(r0 + i) * gdn_v_heads + vh];
                                } else {
                                    b_v[i] = 0.0f;
                                }
                                g_v[i] = acc;
                            }
                            es::simd<float, 32> eg_v = es::exp(g_v);
                            es::simd<float, 32> et_v = es::exp(es::simd<float, 32>(acc) - g_v);
                            wy_scratch.g_last[gid] = static_cast<float>(eg_v[gdn_wy_chunk - 1]);
                            es::slm_block_store<float, 32>(base_off + 0u, g_v);
                            es::slm_block_store<float, 32>(base_off + 128u, b_v);
                            es::slm_block_store<float, 32>(base_off + 256u, eg_v);
                            es::slm_block_store<float, 32>(base_off + 384u, et_v);
                        }
                        es::barrier();

                        es::simd<float, 32> eg0 = es::slm_block_load<float, 32>(OFF_EXPG0);
                        es::simd<float, 32> et0 = es::slm_block_load<float, 32>(OFF_EXPT0);
                        es::simd<float, 32> eg1 = es::slm_block_load<float, 32>(OFF_EXPG1);
                        es::simd<float, 32> et1 = es::slm_block_load<float, 32>(OFF_EXPT1);

                        // Step 2: Load K & Q ONCE -> BF16 SLM, and write qg_bf / kgt_bf for both paired v_heads.
                        const auto gid0 = c * gdn_v_heads + vh0;
                        const auto gid1 = gid0 + 1u;
                        xmx::Activation* kgt_dst0 = wy_scratch.kgt_bf + gid0 * (gdn_head_dim * gdn_wy_chunk);
                        xmx::Activation* kgt_dst1 = wy_scratch.kgt_bf + gid1 * (gdn_head_dim * gdn_wy_chunk);
                        xmx::Activation* qg_dst0 = wy_scratch.qg_bf + gid0 * (gdn_wy_chunk * gdn_head_dim);
                        xmx::Activation* qg_dst1 = wy_scratch.qg_bf + gid1 * (gdn_wy_chunk * gdn_head_dim);
                        for (std::size_t i = 0; i < gdn_wy_chunk; ++i) {
                            es::simd<float, 16> qf(0.0f), kf(0.0f);
                            if (i < L) {
                                const auto rb = (r0 + i) * gdn_qkv_width;
                                qf = es::block_load<float, 16>(args.qkv + rb + kh * gdn_head_dim + col);
                                kf = es::block_load<float, 16>(args.qkv + rb + gdn_k_width + kh * gdn_head_dim + col);
                            }
                            es::simd<xmx::Activation, 16> kb = kf;
                            es::simd<xmx::Activation, 16> qb = qf;
                            es::slm_block_store<xmx::Activation, 16>(
                                static_cast<std::uint32_t>(OFF_KBF + (i * gdn_head_dim + col) * 2), kb);
                            es::slm_block_store<xmx::Activation, 16>(
                                static_cast<std::uint32_t>(OFF_QBF + (i * gdn_head_dim + col) * 2), qb);
                            es::block_store<xmx::Activation, 16>(
                                qg_dst0 + i * gdn_head_dim + col, es::simd<xmx::Activation, 16>(qf * static_cast<float>(eg0[i])));
                            es::block_store<xmx::Activation, 16>(
                                qg_dst1 + i * gdn_head_dim + col, es::simd<xmx::Activation, 16>(qf * static_cast<float>(eg1[i])));
                        }
                        es::barrier();
                        {
                            // Transpose K from OFF_KBF [32, 128] -> kgt_dst{0,1} [128, 32] without 2KB register spill.
                            const es::simd<std::uint32_t, 16> row_off(OFF_KBF, static_cast<std::uint32_t>(gdn_head_dim * 2u));
                            #pragma unroll
                            for (std::size_t p = 0; p < 8u; ++p) {
                                const std::uint32_t c_byte = static_cast<std::uint32_t>((col + 2u * p) * 2u);
                                es::simd<std::uint32_t, 16> lo = es::slm_gather<std::uint32_t, 16>(row_off + c_byte);
                                es::simd<std::uint32_t, 16> hi = es::slm_gather<std::uint32_t, 16>(row_off + (16u * gdn_head_dim * 2u + c_byte));
                                es::simd<std::uint16_t, 32> c0_u16, c1_u16;
                                auto lo16 = lo.template bit_cast_view<std::uint16_t>();
                                auto hi16 = hi.template bit_cast_view<std::uint16_t>();
                                c0_u16.template select<16, 1>(0)  = lo16.template select<16, 2>(0);
                                c0_u16.template select<16, 1>(16) = hi16.template select<16, 2>(0);
                                c1_u16.template select<16, 1>(0)  = lo16.template select<16, 2>(1);
                                c1_u16.template select<16, 1>(16) = hi16.template select<16, 2>(1);
                                es::simd<float, 32> c0_f = c0_u16.template bit_cast_view<xmx::Activation>().read();
                                es::simd<float, 32> c1_f = c1_u16.template bit_cast_view<xmx::Activation>().read();
                                es::block_store<xmx::Activation, 32>(
                                    kgt_dst0 + (col + 2u * p) * gdn_wy_chunk, es::simd<xmx::Activation, 32>(c0_f * et0));
                                es::block_store<xmx::Activation, 32>(
                                    kgt_dst0 + (col + 2u * p + 1u) * gdn_wy_chunk, es::simd<xmx::Activation, 32>(c1_f * et0));
                                es::block_store<xmx::Activation, 32>(
                                    kgt_dst1 + (col + 2u * p) * gdn_wy_chunk, es::simd<xmx::Activation, 32>(c0_f * et1));
                                es::block_store<xmx::Activation, 32>(
                                    kgt_dst1 + (col + 2u * p + 1u) * gdn_wy_chunk, es::simd<xmx::Activation, 32>(c1_f * et1));
                            }
                        }

                        // Step 3: XMX BF16 DPAS for KK = K @ K^T and QK = Q @ K^T ONCE (shared by both v_heads!).
                        const std::size_t mt = tid / 2; // 0..3
                        const std::size_t nt = tid % 2; // 0..1
                        const bool upper_empty = (nt * 16 > mt * 8 + 7);
                        es::simd<float, 128> kk_acc(0.0f), qk_acc(0.0f);
                        if (!upper_empty) {
                            for (std::size_t ks = 0; ks < 8; ++ks) {
                                es::simd<std::uint32_t, 128> bk_u32;
                                #pragma unroll
                                for (int n = 0; n < 16; ++n) {
                                    const std::size_t row_j = nt * 16 + static_cast<std::size_t>(n);
                                    auto pairs = es::slm_block_load<std::uint32_t, 8>(
                                        static_cast<std::uint32_t>(OFF_KBF + (row_j * gdn_head_dim + ks * 16) * 2));
                                    bk_u32.template select<8, 16>(n) = pairs;
                                }
                                auto b_tile = bk_u32.template bit_cast_view<xmx::Activation>().read();

                                es::simd<xmx::Activation, 128> ka, qa;
                                #pragma unroll
                                for (std::size_t r = 0; r < 8; ++r) {
                                    const std::size_t row_i = mt * 8 + r;
                                    ka.template select<16, 1>(r * 16) = es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_KBF + (row_i * gdn_head_dim + ks * 16) * 2));
                                    qa.template select<16, 1>(r * 16) = es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_QBF + (row_i * gdn_head_dim + ks * 16) * 2));
                                }
                                kk_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                       es::xmx::dpas_argument_type::bf16,
                                                       es::xmx::dpas_argument_type::bf16>(kk_acc, b_tile, ka);
                                qk_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                       es::xmx::dpas_argument_type::bf16,
                                                       es::xmx::dpas_argument_type::bf16>(qk_acc, b_tile, qa);
                            }
                        }

                        auto pack_pair_vnni = [](es::simd<float, 16>& r0_v,
                                                 es::simd<float, 16>& r1_v) SYCL_ESIMD_FUNCTION {
                            es::simd<xmx::Activation, 16> b0 = r0_v;
                            es::simd<xmx::Activation, 16> b1 = r1_v;
                            es::simd<std::uint16_t, 32> pair_u16;
                            pair_u16.template select<16, 2>(0) = b0.template bit_cast_view<std::uint16_t>();
                            pair_u16.template select<16, 2>(1) = b1.template bit_cast_view<std::uint16_t>();
                            return pair_u16.template bit_cast_view<std::uint32_t>().read();
                        };

                        // Step 4 & 5: Per-v_head A, M, T_wy = (I+A)^{-1}, W = T@K, U = T@V reusing kk_acc & qk_acc.
                        for (std::size_t pair_i = 0; pair_i < 2u; ++pair_i) {
                            const auto vh = vh0 + pair_i;
                            const auto gid = c * gdn_v_heads + vh;
                            const std::uint32_t base_off = static_cast<std::uint32_t>(pair_i) * 512u;
                            es::simd<float, 32> G_vec = es::slm_block_load<float, 32>(base_off + 0u);
                            es::simd<float, 32> b_vec = es::slm_block_load<float, 32>(base_off + 128u);
                            es::simd<float, 32> eg_vec = es::slm_block_load<float, 32>(base_off + 256u);
                            xmx::Activation* m_dst = wy_scratch.m_bf + gid * (gdn_wy_chunk * gdn_wy_chunk);

                            if (upper_empty) {
                                es::simd<float, 16> zf(0.0f);
                                es::simd<xmx::Activation, 16> zb(xmx::Activation(0.0f));
                                #pragma unroll
                                for (std::size_t r = 0; r < 8; ++r) {
                                    const std::size_t i = mt * 8 + r;
                                    es::slm_block_store<float, 16>(static_cast<std::uint32_t>(OFF_A + (i * 32 + nt * 16) * 4), zf);
                                    es::slm_block_store<float, 16>(static_cast<std::uint32_t>(OFF_T + (i * 32 + nt * 16) * 4), zf);
                                    es::block_store<xmx::Activation, 16>(m_dst + i * 32 + nt * 16, zb);
                                }
                            } else {
                                es::simd<float, 16> g_j = G_vec.template select<16, 1>(nt * 16).read();
                                es::simd<std::uint32_t, 16> j_idx(static_cast<std::uint32_t>(nt * 16), 1u);
                                #pragma unroll
                                for (std::size_t r = 0; r < 8; ++r) {
                                    const std::size_t i = mt * 8 + r;
                                    es::simd<float, 16> a_row(0.0f), t_row(0.0f), m_row(0.0f);
                                    if (i < L) {
                                        const float gi = static_cast<float>(G_vec[i]);
                                        const float bi = static_cast<float>(b_vec[i]);
                                        es::simd<float, 16> dec = es::exp(es::simd<float, 16>(gi) - g_j);
                                        const auto ui = static_cast<std::uint32_t>(i);
                                        es::simd_mask<16> lt_m = (j_idx < ui);
                                        es::simd_mask<16> le_m = (j_idx <= ui);
                                        es::simd_mask<16> eq_m = (j_idx == ui);
                                        a_row.merge(kk_acc.template select<16, 1>(r * 16).read() * (bi * dec), lt_m);
                                        t_row.merge(es::simd<float, 16>(1.0f), eq_m);
                                        m_row.merge(qk_acc.template select<16, 1>(r * 16).read() * dec, le_m);
                                    }
                                    es::slm_block_store<float, 16>(static_cast<std::uint32_t>(OFF_A + (i * 32 + nt * 16) * 4), a_row);
                                    es::slm_block_store<float, 16>(static_cast<std::uint32_t>(OFF_T + (i * 32 + nt * 16) * 4), t_row);
                                    es::block_store<xmx::Activation, 16>(m_dst + i * 32 + nt * 16, es::simd<xmx::Activation, 16>(m_row));
                                }
                            }
                            es::barrier();

                            // Balanced 2x2 block 16x16 FP32 inversion T_wy = (I + A)^{-1} (zero register spill).
                            {
                                const std::size_t blk = tid / 4u;      // 0: T_00 (0..15), 1: T_11 (16..31)
                                const std::size_t sub_tid = tid % 4u;  // 0..3 (4 cols each)
                                const std::size_t r_base = blk * 16u;
                                const std::size_t c_sub = sub_tid * 4u;
                                const std::size_t c_off = r_base + c_sub;
                                const std::size_t lim = (L > r_base) ? std::min<std::size_t>(16u, L - r_base) : 0u;
                                for (std::size_t i = c_sub + 1u; i < lim; ++i) {
                                    es::simd<float, 16> a_row = es::slm_block_load<float, 16>(
                                        static_cast<std::uint32_t>(OFF_A + ((r_base + i) * 32u + r_base) * 4u));
                                    es::simd<float, 4> acc(0.0f);
                                    for (std::size_t m = c_sub; m < i; ++m) {
                                        es::simd<float, 4> tm = es::slm_block_load<float, 4>(
                                            static_cast<std::uint32_t>(OFF_T + ((r_base + m) * 32u + c_off) * 4u));
                                        acc -= static_cast<float>(a_row[m]) * tm;
                                    }
                                    if (i < c_sub + 4u) {
                                        acc[i - c_sub] = 1.0f;
                                    }
                                    es::slm_block_store<float, 4>(
                                        static_cast<std::uint32_t>(OFF_T + ((r_base + i) * 32u + c_off) * 4u), acc);
                                }
                                es::barrier();
                                // Bottom-left 16x16 block: T_10 = -T_11 @ (A_10 @ T_00), 2 rows per thread.
                                if (L > 16u) {
                                    #pragma unroll
                                    for (std::size_t rr = 0; rr < 2u; ++rr) {
                                        const std::size_t r = tid * 2u + rr;
                                        if (16u + r < L) {
                                            es::simd<float, 16> a10 = es::slm_block_load<float, 16>(
                                                static_cast<std::uint32_t>(OFF_A + ((16u + r) * 32u) * 4u));
                                            es::simd<float, 16> acc(0.0f);
                                            #pragma unroll
                                            for (std::size_t m = 0; m < 16u; ++m) {
                                                es::simd<float, 16> t0m = es::slm_block_load<float, 16>(
                                                    static_cast<std::uint32_t>(OFF_T + (m * 32u) * 4u));
                                                acc -= static_cast<float>(a10[m]) * t0m;
                                            }
                                            es::slm_block_store<float, 16>(
                                                static_cast<std::uint32_t>(OFF_A + ((16u + r) * 32u) * 4u), acc);
                                        }
                                    }
                                    es::barrier();
                                    #pragma unroll
                                    for (std::size_t rr = 0; rr < 2u; ++rr) {
                                        const std::size_t r = tid * 2u + rr;
                                        if (16u + r < L) {
                                            es::simd<float, 16> t11 = es::slm_block_load<float, 16>(
                                                static_cast<std::uint32_t>(OFF_T + ((16u + r) * 32u + 16u) * 4u));
                                            es::simd<float, 16> acc(0.0f);
                                            for (std::size_t m = 0; m <= r; ++m) {
                                                es::simd<float, 16> tm = es::slm_block_load<float, 16>(
                                                    static_cast<std::uint32_t>(OFF_A + ((16u + m) * 32u) * 4u));
                                                acc += static_cast<float>(t11[m]) * tm;
                                            }
                                            es::slm_block_store<float, 16>(
                                                static_cast<std::uint32_t>(OFF_T + ((16u + r) * 32u) * 4u), acc);
                                        }
                                    }
                                }
                            }
                            es::barrier();

                            // W = T_wy @ (beta * exp(G) * K) and U = T_wy @ (beta * V).
                            es::simd<std::uint32_t, 128> bk0_u32, bk1_u32, bv0_u32, bv1_u32;
                            #pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                const std::size_t j0 = static_cast<std::size_t>(2 * p);
                                const std::size_t j1 = j0 + 1;
                                es::simd<float, 16> k0 = es::simd<float, 16>(
                                    es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_KBF + (j0 * gdn_head_dim + col) * 2))) *
                                    (static_cast<float>(b_vec[j0]) * static_cast<float>(eg_vec[j0]));
                                es::simd<float, 16> k1 = es::simd<float, 16>(
                                    es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_KBF + (j1 * gdn_head_dim + col) * 2))) *
                                    (static_cast<float>(b_vec[j1]) * static_cast<float>(eg_vec[j1]));
                                bk0_u32.template select<16, 1>(p * 16) = pack_pair_vnni(k0, k1);

                                es::simd<float, 16> v0(0.0f), v1(0.0f);
                                if (j0 < L) {
                                    v0 = es::block_load<float, 16>(
                                        args.qkv + (r0 + j0) * gdn_qkv_width + 2 * gdn_k_width + vh * gdn_head_dim + col) *
                                        static_cast<float>(b_vec[j0]);
                                }
                                if (j1 < L) {
                                    v1 = es::block_load<float, 16>(
                                        args.qkv + (r0 + j1) * gdn_qkv_width + 2 * gdn_k_width + vh * gdn_head_dim + col) *
                                        static_cast<float>(b_vec[j1]);
                                }
                                bv0_u32.template select<16, 1>(p * 16) = pack_pair_vnni(v0, v1);
                            }
                            #pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                const std::size_t j0 = 16 + static_cast<std::size_t>(2 * p);
                                const std::size_t j1 = j0 + 1;
                                es::simd<float, 16> k0 = es::simd<float, 16>(
                                    es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_KBF + (j0 * gdn_head_dim + col) * 2))) *
                                    (static_cast<float>(b_vec[j0]) * static_cast<float>(eg_vec[j0]));
                                es::simd<float, 16> k1 = es::simd<float, 16>(
                                    es::slm_block_load<xmx::Activation, 16>(
                                        static_cast<std::uint32_t>(OFF_KBF + (j1 * gdn_head_dim + col) * 2))) *
                                    (static_cast<float>(b_vec[j1]) * static_cast<float>(eg_vec[j1]));
                                bk1_u32.template select<16, 1>(p * 16) = pack_pair_vnni(k0, k1);

                                es::simd<float, 16> v0(0.0f), v1(0.0f);
                                if (j0 < L) {
                                    v0 = es::block_load<float, 16>(
                                        args.qkv + (r0 + j0) * gdn_qkv_width + 2 * gdn_k_width + vh * gdn_head_dim + col) *
                                        static_cast<float>(b_vec[j0]);
                                }
                                if (j1 < L) {
                                    v1 = es::block_load<float, 16>(
                                        args.qkv + (r0 + j1) * gdn_qkv_width + 2 * gdn_k_width + vh * gdn_head_dim + col) *
                                        static_cast<float>(b_vec[j1]);
                                }
                                bv1_u32.template select<16, 1>(p * 16) = pack_pair_vnni(v0, v1);
                            }
                            auto bk0 = bk0_u32.template bit_cast_view<xmx::Activation>().read();
                            auto bk1 = bk1_u32.template bit_cast_view<xmx::Activation>().read();
                            auto bv0 = bv0_u32.template bit_cast_view<xmx::Activation>().read();
                            auto bv1 = bv1_u32.template bit_cast_view<xmx::Activation>().read();

                            xmx::Activation* w_dst = wy_scratch.w_bf + gid * (gdn_wy_chunk * gdn_head_dim);
                            xmx::Activation* u_dst = wy_scratch.u_bf + gid * (gdn_wy_chunk * gdn_head_dim);
                            for (std::size_t m = 0; m < 4; ++m) {
                                es::simd<xmx::Activation, 128> t0;
                                #pragma unroll
                                for (std::size_t r = 0; r < 8; ++r) {
                                    es::simd<float, 16> tf = es::slm_block_load<float, 16>(
                                        static_cast<std::uint32_t>(OFF_T + ((m * 8 + r) * 32) * 4));
                                    t0.template select<16, 1>(r * 16) = tf;
                                }
                                es::simd<float, 128> w_acc(0.0f), u_acc(0.0f);
                                w_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                      es::xmx::dpas_argument_type::bf16,
                                                      es::xmx::dpas_argument_type::bf16>(w_acc, bk0, t0);
                                u_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                      es::xmx::dpas_argument_type::bf16,
                                                      es::xmx::dpas_argument_type::bf16>(u_acc, bv0, t0);
                                if (m >= 2) {
                                    es::simd<xmx::Activation, 128> t1;
                                    #pragma unroll
                                    for (std::size_t r = 0; r < 8; ++r) {
                                        es::simd<float, 16> tf = es::slm_block_load<float, 16>(
                                            static_cast<std::uint32_t>(OFF_T + ((m * 8 + r) * 32 + 16) * 4));
                                        t1.template select<16, 1>(r * 16) = tf;
                                    }
                                    w_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                          es::xmx::dpas_argument_type::bf16,
                                                          es::xmx::dpas_argument_type::bf16>(w_acc, bk1, t1);
                                    u_acc = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                          es::xmx::dpas_argument_type::bf16,
                                                          es::xmx::dpas_argument_type::bf16>(u_acc, bv1, t1);
                                }
                                #pragma unroll
                                for (std::size_t r = 0; r < 8; ++r) {
                                    const std::size_t i = m * 8 + r;
                                    es::block_store<xmx::Activation, 16>(
                                        w_dst + i * gdn_head_dim + col,
                                        es::simd<xmx::Activation, 16>(w_acc.template select<16, 1>(r * 16).read()));
                                    es::block_store<xmx::Activation, 16>(
                                        u_dst + i * gdn_head_dim + col,
                                        es::simd<xmx::Activation, 16>(u_acc.template select<16, 1>(r * 16).read()));
                                }
                            }
                            if (pair_i == 0u) es::barrier();
                        }
                    });
            });
            if (prof) prof->wy_prep.push_back(wy_prep);

            // Stage 2b: 2-thread-per-column-block ESIMD XMX BF16 DPAS Chunked Recurrence.
            // Splits FP32 S_col [128, 16] across 2 threads (each owns S_tile[8] = 64 GRFs) and separates
            // W@S and Q_g@S phases so peak live GRFs fit cleanly inside 128 GRFs without spilling, while
            // doubling parallelism to 512 ESIMD threads (16 threads/Xe2-core) and keeping full FP32 state.
            rec_done = queue.submit([&](sycl::handler& handler) {
                handler.depends_on(wy_prep);
                handler.parallel_for(
                    sycl::nd_range<2>({gdn_v_heads * n_cb, 2}, {1, 2}), grf_props,
                    [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                        constexpr std::uint32_t OFF_WS  = 0u;     // 32x16 f32  (2048 B)
                        constexpr std::uint32_t OFF_QS  = 2048u;  // 32x16 f32  (2048 B)
                        constexpr std::uint32_t OFF_BV0 = 4096u;  // 16x16 bf16 (512 B)
                        constexpr std::uint32_t OFF_BV1 = 4608u;  // 16x16 bf16 (512 B)
                        constexpr std::uint32_t OFF_SB  = 5120u;  // 2 threads x 4 ks x 16x16 bf16 (4096 B)
                        es::slm_init<9216u>();

                        const auto gid = item.get_group(0);
                        const auto tid = item.get_local_id(1); // 0: rows 0..63, 1: rows 64..127
                        const auto vh = gid / n_cb;
                        const auto cb = gid % n_cb;
                        const auto col = cb * cb_cols;
                        const std::size_t row_off = tid * 64;
                        const std::size_t ks_off = tid * 4;

                        float* state_base = args.state + vh * gdn_head_dim * gdn_head_dim + col;
                        es::simd<float, 128> S_tile[8];
                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                S_tile[t].template select<16, 1>(r * 16) =
                                    es::block_load<float, 16>(state_base + (row_off + static_cast<std::size_t>(t * 8 + r)) * gdn_head_dim);
                            }
                        }

                        auto pack_vnni_16x16 = [](es::simd<float, 128>& top,
                                                  es::simd<float, 128>& bot) SYCL_ESIMD_FUNCTION {
                            es::simd<std::uint32_t, 128> b_u32;
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                es::simd<xmx::Activation, 16> r0 = top.template select<16, 1>((2 * p) * 16);
                                es::simd<xmx::Activation, 16> r1 = top.template select<16, 1>((2 * p + 1) * 16);
                                es::simd<std::uint16_t, 32> pair_u16;
                                pair_u16.template select<16, 2>(0) = r0.template bit_cast_view<std::uint16_t>();
                                pair_u16.template select<16, 2>(1) = r1.template bit_cast_view<std::uint16_t>();
                                b_u32.template select<16, 1>(p * 16) = pair_u16.template bit_cast_view<std::uint32_t>();
                            }
                            #pragma unroll
                            for (int p = 0; p < 4; ++p) {
                                es::simd<xmx::Activation, 16> r0 = bot.template select<16, 1>((2 * p) * 16);
                                es::simd<xmx::Activation, 16> r1 = bot.template select<16, 1>((2 * p + 1) * 16);
                                es::simd<std::uint16_t, 32> pair_u16;
                                pair_u16.template select<16, 2>(0) = r0.template bit_cast_view<std::uint16_t>();
                                pair_u16.template select<16, 2>(1) = r1.template bit_cast_view<std::uint16_t>();
                                b_u32.template select<16, 1>((4 + p) * 16) = pair_u16.template bit_cast_view<std::uint32_t>();
                            }
                            return b_u32.template bit_cast_view<xmx::Activation>().read();
                        };

                        auto load_a_8x16 = [](const xmx::Activation* base, std::size_t row0,
                                              std::size_t col0, std::size_t ld) SYCL_ESIMD_FUNCTION {
                            es::simd<xmx::Activation, 128> a;
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                a.template select<16, 1>(r * 16) =
                                    es::block_load<xmx::Activation, 16>(base + (row0 + static_cast<std::size_t>(r)) * ld + col0);
                            }
                            return a;
                        };

                        for (std::size_t c = 0; c < num_chunks; ++c) {
                            const std::size_t cg = c * gdn_v_heads + vh;
                            const xmx::Activation* w_ptr = wy_scratch.w_bf + cg * (gdn_wy_chunk * gdn_head_dim);
                            const xmx::Activation* u_ptr = wy_scratch.u_bf + cg * (gdn_wy_chunk * gdn_head_dim);
                            const xmx::Activation* qg_ptr = wy_scratch.qg_bf + cg * (gdn_wy_chunk * gdn_head_dim);
                            const xmx::Activation* kgt_ptr = wy_scratch.kgt_bf + cg * (gdn_head_dim * gdn_wy_chunk);
                            const xmx::Activation* m_ptr = wy_scratch.m_bf + cg * (gdn_wy_chunk * gdn_wy_chunk);
                            const float dec_c = wy_scratch.g_last[cg];

                            // Phase A: W @ S_half -> merge in SLM -> V_tilde = U - W @ S -> pack bv0/bv1.
                            es::simd<xmx::Activation, 256> bv0, bv1;
                            {
                                es::simd<float, 128> ws[4];
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) ws[m] = 0.0f;
                                for (int ks = 0; ks < 4; ++ks) {
                                    auto b_tile = pack_vnni_16x16(S_tile[2 * ks], S_tile[2 * ks + 1]);
                                    const std::uint32_t sb_off = static_cast<std::uint32_t>(OFF_SB + tid * 2048u + ks * 512u);
                                    auto bt_u = b_tile.template bit_cast_view<std::uint32_t>().read();
                                    es::slm_block_store<std::uint32_t, 64>(sb_off, bt_u.template select<64, 1>(0).read());
                                    es::slm_block_store<std::uint32_t, 64>(sb_off + 256u, bt_u.template select<64, 1>(64).read());
                                    const std::size_t k_col = (ks_off + static_cast<std::size_t>(ks)) * 16;
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        auto wa = load_a_8x16(w_ptr, static_cast<std::size_t>(m * 8), k_col, gdn_head_dim);
                                        ws[m] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                              es::xmx::dpas_argument_type::bf16,
                                                              es::xmx::dpas_argument_type::bf16>(ws[m], b_tile, wa);
                                    }
                                }
                                if (tid == 0) {
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        es::slm_block_store<float, 64>(static_cast<std::uint32_t>(OFF_WS + m * 512),
                                                                       ws[m].template select<64, 1>(0).read());
                                        es::slm_block_store<float, 64>(static_cast<std::uint32_t>(OFF_WS + m * 512 + 256),
                                                                       ws[m].template select<64, 1>(64).read());
                                    }
                                }
                                es::barrier();
                                if (tid == 1) {
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        es::simd<float, 128> u_tile;
                                        #pragma unroll
                                        for (int r = 0; r < 8; ++r) {
                                            es::simd<xmx::Activation, 16> ub =
                                                es::block_load<xmx::Activation, 16>(u_ptr + static_cast<std::size_t>(m * 8 + r) * gdn_head_dim + col);
                                            u_tile.template select<16, 1>(r * 16) = es::simd<float, 16>(ub);
                                        }
                                        es::simd<float, 128> ws0;
                                        ws0.template select<64, 1>(0) = es::slm_block_load<float, 64>(static_cast<std::uint32_t>(OFF_WS + m * 512));
                                        ws0.template select<64, 1>(64) = es::slm_block_load<float, 64>(static_cast<std::uint32_t>(OFF_WS + m * 512 + 256));
                                        ws[m] = u_tile - (ws[m] + ws0);
                                    }
                                    bv0 = pack_vnni_16x16(ws[0], ws[1]);
                                    bv1 = pack_vnni_16x16(ws[2], ws[3]);
                                    auto bv0_u = bv0.template bit_cast_view<std::uint32_t>().read();
                                    auto bv1_u = bv1.template bit_cast_view<std::uint32_t>().read();
                                    es::slm_block_store<std::uint32_t, 64>(OFF_BV0, bv0_u.template select<64, 1>(0).read());
                                    es::slm_block_store<std::uint32_t, 64>(OFF_BV0 + 256u, bv0_u.template select<64, 1>(64).read());
                                    es::slm_block_store<std::uint32_t, 64>(OFF_BV1, bv1_u.template select<64, 1>(0).read());
                                    es::slm_block_store<std::uint32_t, 64>(OFF_BV1 + 256u, bv1_u.template select<64, 1>(64).read());
                                }
                                es::barrier();
                                if (tid == 0) {
                                    es::simd<std::uint32_t, 128> bv0_u, bv1_u;
                                    bv0_u.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(OFF_BV0);
                                    bv0_u.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(OFF_BV0 + 256u);
                                    bv1_u.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(OFF_BV1);
                                    bv1_u.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(OFF_BV1 + 256u);
                                    bv0 = bv0_u.template bit_cast_view<xmx::Activation>().read();
                                    bv1 = bv1_u.template bit_cast_view<xmx::Activation>().read();
                                }
                            }

                            // Phase B: Q_g @ S_half -> merge in SLM -> O = Q_g @ S + M_attn @ V_tilde -> store output.
                            {
                                es::simd<float, 128> qs[4];
                                #pragma unroll
                                for (int m = 0; m < 4; ++m) qs[m] = 0.0f;
                                for (int ks = 0; ks < 4; ++ks) {
                                    const std::uint32_t sb_off = static_cast<std::uint32_t>(OFF_SB + tid * 2048u + ks * 512u);
                                    es::simd<std::uint32_t, 128> bt_u;
                                    bt_u.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(sb_off);
                                    bt_u.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(sb_off + 256u);
                                    auto b_tile = bt_u.template bit_cast_view<xmx::Activation>().read();
                                    const std::size_t k_col = (ks_off + static_cast<std::size_t>(ks)) * 16;
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        auto qa = load_a_8x16(qg_ptr, static_cast<std::size_t>(m * 8), k_col, gdn_head_dim);
                                        qs[m] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                              es::xmx::dpas_argument_type::bf16,
                                                              es::xmx::dpas_argument_type::bf16>(qs[m], b_tile, qa);
                                    }
                                }
                                if (tid == 0) {
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        es::slm_block_store<float, 64>(static_cast<std::uint32_t>(OFF_QS + m * 512),
                                                                       qs[m].template select<64, 1>(0).read());
                                        es::slm_block_store<float, 64>(static_cast<std::uint32_t>(OFF_QS + m * 512 + 256),
                                                                       qs[m].template select<64, 1>(64).read());
                                    }
                                }
                                es::barrier();
                                if (tid == 1) {
                                    const std::size_t r0 = c * gdn_wy_chunk;
                                    #pragma unroll
                                    for (int m = 0; m < 4; ++m) {
                                        es::simd<float, 128> qs0;
                                        qs0.template select<64, 1>(0) = es::slm_block_load<float, 64>(static_cast<std::uint32_t>(OFF_QS + m * 512));
                                        qs0.template select<64, 1>(64) = es::slm_block_load<float, 64>(static_cast<std::uint32_t>(OFF_QS + m * 512 + 256));
                                        qs[m] += qs0;
                                        auto m0 = load_a_8x16(m_ptr, static_cast<std::size_t>(m * 8), 0, gdn_wy_chunk);
                                        qs[m] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                              es::xmx::dpas_argument_type::bf16,
                                                              es::xmx::dpas_argument_type::bf16>(qs[m], bv0, m0);
                                        if (m >= 2) {
                                            auto m1 = load_a_8x16(m_ptr, static_cast<std::size_t>(m * 8), 16, gdn_wy_chunk);
                                            qs[m] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                                  es::xmx::dpas_argument_type::bf16,
                                                                  es::xmx::dpas_argument_type::bf16>(qs[m], bv1, m1);
                                        }
                                        #pragma unroll
                                        for (int r = 0; r < 8; ++r) {
                                            const std::size_t gr = r0 + static_cast<std::size_t>(m * 8 + r);
                                            if (gr < rows) {
                                                es::block_store<float, 16>(
                                                    args.output + gr * gdn_v_width + vh * gdn_head_dim + col,
                                                    qs[m].template select<16, 1>(r * 16).read());
                                            }
                                        }
                                    }
                                }
                            }

                            // Phase C: Parallel FP32 state update S_half = dec_c * S_half + K_g^T_half @ V_tilde.
                            for (int t = 0; t < 8; ++t) {
                                S_tile[t] *= dec_c;
                                const std::size_t k_row = row_off + static_cast<std::size_t>(t * 8);
                                auto k0 = load_a_8x16(kgt_ptr, k_row, 0, gdn_wy_chunk);
                                auto k1 = load_a_8x16(kgt_ptr, k_row, 16, gdn_wy_chunk);
                                S_tile[t] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                          es::xmx::dpas_argument_type::bf16,
                                                          es::xmx::dpas_argument_type::bf16>(S_tile[t], bv0, k0);
                                S_tile[t] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                          es::xmx::dpas_argument_type::bf16,
                                                          es::xmx::dpas_argument_type::bf16>(S_tile[t], bv1, k1);
                            }
                            if (c + 1 < num_chunks) es::barrier();
                        }

                        #pragma unroll
                        for (int t = 0; t < 8; ++t) {
                            #pragma unroll
                            for (int r = 0; r < 8; ++r) {
                                es::block_store<float, 16>(
                                    state_base + (row_off + static_cast<std::size_t>(t * 8 + r)) * gdn_head_dim,
                                    S_tile[t].template select<16, 1>(r * 16).read());
                            }
                        }
                    });
            });
        } else {
        constexpr std::size_t tile_r = 8;
        rec_done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on({norm_qk, prep_ab});
            sycl::local_accessor<float, 1> qk_slm(tile_r * 2 * gdn_head_dim, handler); // 8 KB SLM
            handler.parallel_for(sycl::nd_range<1>(gdn_v_heads * n_cb * gdn_wg, gdn_wg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto sg = item.get_sub_group();
                    const auto lane = sg.get_local_linear_id();
                    const auto rg = lane / 4;
                    const auto c = lane % 4;
                    const auto tid = item.get_local_linear_id(); // 0..63
                    const auto gid = item.get_group_linear_id();
                    const auto v_head = gid / n_cb;
                    const auto cb = gid % n_cb;
                    const auto k_head = v_head / (gdn_v_heads / gdn_k_heads);
                    const auto col = cb * cb_cols + sg.get_group_linear_id() * 4 + c;

                    float* base = args.state + v_head * gdn_head_dim * gdn_head_dim + (rg * rpg) * gdn_head_dim + col;
                    float s[rpg];
                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        s[j] = base[j * gdn_head_dim];
                    }

                    auto sum4 = [&](float x) {
                        const float p0 = sycl::select_from_group(sg, x, c);
                        const float p1 = sycl::select_from_group(sg, x, c + 4);
                        const float p2 = sycl::select_from_group(sg, x, c + 8);
                        const float p3 = sycl::select_from_group(sg, x, c + 12);
                        return (p0 + p1) + (p2 + p3);
                    };

                    for (std::size_t r0 = 0; r0 < rows; r0 += tile_r) {
                        const std::size_t step_r = std::min(tile_r, rows - r0);
                        // Collaboratively load up to 8 tokens of pre-normalized Q & K into SLM (1 barrier / 8 tokens)
                        for (std::size_t rr = 0; rr < step_r; ++rr) {
                            const auto row_base = (r0 + rr) * gdn_qkv_width;
                            const auto slm_off = rr * (2 * gdn_head_dim);
                            qk_slm[slm_off + tid] = args.qkv[row_base + k_head * gdn_head_dim + tid];
                            qk_slm[slm_off + tid + gdn_wg] = args.qkv[row_base + k_head * gdn_head_dim + tid + gdn_wg];
                            qk_slm[slm_off + gdn_head_dim + tid] = args.qkv[row_base + gdn_k_width + k_head * gdn_head_dim + tid];
                            qk_slm[slm_off + gdn_head_dim + tid + gdn_wg] = args.qkv[row_base + gdn_k_width + k_head * gdn_head_dim + tid + gdn_wg];
                        }
                        item.barrier(sycl::access::fence_space::local_space);

                        for (std::size_t rr = 0; rr < step_r; ++rr) {
                            const auto r = r0 + rr;
                            const auto slm_off = rr * (2 * gdn_head_dim);
                            const float v_val = args.qkv[r * gdn_qkv_width + 2 * gdn_k_width + v_head * gdn_head_dim + col];
                            const float decay = args.a[r * gdn_v_heads + v_head];
                            const float beta = args.b[r * gdn_v_heads + v_head];

                            float kv = 0.0f;
                            #pragma unroll
                            for (std::size_t j = 0; j < rpg; ++j) {
                                const float sd = s[j] * decay;
                                s[j] = sd;
                                kv = sycl::fma(sd, qk_slm[slm_off + gdn_head_dim + rg * rpg + j], kv);
                            }
                            const float delta = (v_val - sum4(kv)) * beta;
                            float o = 0.0f;
                            #pragma unroll
                            for (std::size_t j = 0; j < rpg; ++j) {
                                const float sv = sycl::fma(qk_slm[slm_off + gdn_head_dim + rg * rpg + j], delta, s[j]);
                                s[j] = sv;
                                o = sycl::fma(sv, qk_slm[slm_off + rg * rpg + j], o);
                            }
                            const float oc = sum4(o);
                            if (rg == 0) {
                                args.output[r * gdn_v_width + v_head * gdn_head_dim + col] = oc;
                            }
                        }
                        if (r0 + tile_r < rows) item.barrier(sycl::access::fence_space::local_space);
                    }

                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        base[j * gdn_head_dim] = s[j];
                    }
                });
        });
        }
    } else if (rows <= 6 && !args.q_scratch && !prof && (std::getenv("MAYA_NO_FUSED_GDN") == nullptr)) {
        // Strata-inspired fused GDN decode kernel: combines recurrence + state update +
        // per-head RMSNorm + sigmoid(z) gate + BF16 store in 1 kernel (eliminates Stage 3
        // launch + VRAM round-trip across all 30 GDN layers, and cuts q/k L2-norm loads 8x).
        // 32 WGs (1 per v_head) x 512 threads (RG=4 row-groups x 128 cols, rpg=32).
        constexpr std::size_t fused_wg = 4 * gdn_head_dim; // 512 threads = 32 sub-groups of 16
        auto fused_done = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(conv_done);
            sycl::local_accessor<float, 1> sq(gdn_head_dim, handler);
            sycl::local_accessor<float, 1> sk(gdn_head_dim, handler);
            sycl::local_accessor<float, 1> red(4 * gdn_head_dim, handler);
            sycl::local_accessor<float, 1> wsum(gdn_head_dim / sg_width, handler); // 8 sub-groups
            handler.parallel_for(
                sycl::nd_range<1>(gdn_v_heads * fused_wg, fused_wg),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto sg = item.get_sub_group();
                    const auto lane = sg.get_local_linear_id();
                    const auto tid = item.get_local_linear_id(); // 0..511
                    const auto v_head = item.get_group_linear_id(); // 0..31
                    const auto k_head = v_head / (gdn_v_heads / gdn_k_heads); // 0..15
                    const auto rg = tid / gdn_head_dim;  // 0..3
                    const auto col = tid % gdn_head_dim; // 0..127

                    const float rate = sycl::exp(args.a_log[v_head]);
                    const float dt_b = args.dt_bias[v_head];
                    float* base = args.state + v_head * gdn_head_dim * gdn_head_dim + (rg * rpg) * gdn_head_dim + col;

                    float s[rpg];
                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        s[j] = base[j * gdn_head_dim];
                    }

                    for (std::size_t r = 0; r < rows; ++r) {
                        const auto row_base = r * gdn_qkv_width;
                        // rg==0 loads q[0..127], rg==1 loads k[0..127]; reduce L2 norm across 8 sub-groups
                        if (rg == 0) {
                            const float qv = args.qkv[row_base + k_head * gdn_head_dim + col];
                            sq[col] = qv;
                            const float p = sycl::reduce_over_group(sg, qv * qv, sycl::plus<float>());
                            if (lane == 0) wsum[col / sg_width] = p;
                        } else if (rg == 1) {
                            const float kv_in = args.qkv[row_base + gdn_k_width + k_head * gdn_head_dim + col];
                            sk[col] = kv_in;
                            const float p = sycl::reduce_over_group(sg, kv_in * kv_in, sycl::plus<float>());
                            if (lane == 0) red[col / sg_width] = p;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                        if (rg == 0) {
                            float q2 = 0.0f;
                            #pragma unroll
                            for (std::size_t b = 0; b < gdn_head_dim / sg_width; ++b) q2 += wsum[b];
                            sq[col] *= sycl::rsqrt((q2 + 1e-6f) * static_cast<float>(gdn_head_dim));
                        } else if (rg == 1) {
                            float k2 = 0.0f;
                            #pragma unroll
                            for (std::size_t b = 0; b < gdn_head_dim / sg_width; ++b) k2 += red[b];
                            sk[col] *= sycl::rsqrt(k2 + 1e-6f);
                        }
                        const float v_val = args.qkv[row_base + 2 * gdn_k_width + v_head * gdn_head_dim + col];
                        const float decay = sycl::exp(-rate * softplus(args.a[r * gdn_v_heads + v_head] + dt_b));
                        const float beta = sigmoid(args.b[r * gdn_v_heads + v_head]);
                        item.barrier(sycl::access::fence_space::local_space);

                        float kv = 0.0f;
                        #pragma unroll
                        for (std::size_t j = 0; j < rpg; ++j) {
                            const float sd = s[j] * decay;
                            s[j] = sd;
                            kv = sycl::fma(sd, sk[rg * rpg + j], kv);
                        }
                        red[rg * gdn_head_dim + col] = kv;
                        item.barrier(sycl::access::fence_space::local_space);
                        const float kv_sum = (red[col] + red[gdn_head_dim + col]) +
                                             (red[2 * gdn_head_dim + col] + red[3 * gdn_head_dim + col]);
                        const float delta = (v_val - kv_sum) * beta;

                        float o = 0.0f;
                        #pragma unroll
                        for (std::size_t j = 0; j < rpg; ++j) {
                            const float sv = sycl::fma(sk[rg * rpg + j], delta, s[j]);
                            s[j] = sv;
                            o = sycl::fma(sv, sq[rg * rpg + j], o);
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                        red[rg * gdn_head_dim + col] = o;
                        item.barrier(sycl::access::fence_space::local_space);

                        float oc = 0.0f;
                        if (rg == 0) {
                            oc = (red[col] + red[gdn_head_dim + col]) +
                                 (red[2 * gdn_head_dim + col] + red[3 * gdn_head_dim + col]);
                            const float s2 = sycl::reduce_over_group(sg, oc * oc, sycl::plus<float>());
                            if (lane == 0) wsum[col / sg_width] = s2;
                        }
                        item.barrier(sycl::access::fence_space::local_space);
                        if (rg == 0) {
                            float sum2 = 0.0f;
                            #pragma unroll
                            for (std::size_t b = 0; b < gdn_head_dim / sg_width; ++b) sum2 += wsum[b];
                            const float rrms = sycl::rsqrt(sum2 / static_cast<float>(gdn_head_dim) + rms_eps);
                            const std::size_t out_idx = r * gdn_v_width + v_head * gdn_head_dim + col;
                            float out_val = oc * rrms * args.norm[col] * sigmoid(args.z[out_idx]);
                            if (!sycl::isfinite(out_val)) out_val = 0.0f;
                            args.output[out_idx] = out_val;
                            if (args.bf_output) {
                                args.bf_output[out_idx] = xmx::Activation(out_val);
                            }
                        }
                        if (split_ckpt && r + 1 < rows) {
                            constexpr std::size_t s_stride = gdn_v_heads * gdn_head_dim * gdn_head_dim;
                            float* s_ckpt = out_state + r * s_stride +
                                            v_head * gdn_head_dim * gdn_head_dim + (rg * rpg) * gdn_head_dim + col;
                            #pragma unroll
                            for (std::size_t j = 0; j < rpg; ++j) {
                                s_ckpt[j * gdn_head_dim] = s[j];
                            }
                        }
                        if (r + 1 < rows) item.barrier(sycl::access::fence_space::local_space);
                    }

                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        base[j * gdn_head_dim] = s[j];
                    }
                });
        });
        return fused_done;
    } else {
        rec_done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(conv_done);
        sycl::local_accessor<float, 1> qk_slm(2 * 2 * gdn_head_dim, handler); // double-buffered [2][q(128), k(128)]
        handler.parallel_for(sycl::nd_range<1>(gdn_v_heads * n_cb * gdn_wg, gdn_wg),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const auto rg = lane / 4; // 0..3 row group
                const auto c = lane % 4;  // 0..3 column in sub-group
                const auto tid = item.get_local_linear_id(); // 0..63
                const auto gid = item.get_group_linear_id();
                const auto v_head = gid / n_cb;
                const auto cb = gid % n_cb;
                const auto k_head = v_head / (gdn_v_heads / gdn_k_heads); // 0..15
                const auto col = cb * cb_cols + sg.get_group_linear_id() * 4 + c;
                const auto group = item.get_group();

                const float rate = sycl::exp(args.a_log[v_head]);
                const float dt_b = args.dt_bias[v_head];
                float* base = args.state + v_head * gdn_head_dim * gdn_head_dim + (rg * rpg) * gdn_head_dim + col;

                float s[rpg];
                #pragma unroll
                for (std::size_t j = 0; j < rpg; ++j) {
                    s[j] = base[j * gdn_head_dim];
                }

                auto sum4 = [&](float x) {
                    const float p0 = sycl::select_from_group(sg, x, c);
                    const float p1 = sycl::select_from_group(sg, x, c + 4);
                    const float p2 = sycl::select_from_group(sg, x, c + 8);
                    const float p3 = sycl::select_from_group(sg, x, c + 12);
                    return (p0 + p1) + (p2 + p3);
                };

                for (std::size_t r = 0; r < rows; ++r) {
                    const auto row_base = r * gdn_qkv_width;
                    const std::size_t bank = (r & 1u) * (2 * gdn_head_dim);
                    // 64 threads collaboratively load & L2-normalize 128-dim q and k (2 elems/thread)
                    const float q0 = args.qkv[row_base + k_head * gdn_head_dim + tid];
                    const float q1 = args.qkv[row_base + k_head * gdn_head_dim + tid + gdn_wg];
                    const float k0 = args.qkv[row_base + gdn_k_width + k_head * gdn_head_dim + tid];
                    const float k1 = args.qkv[row_base + gdn_k_width + k_head * gdn_head_dim + tid + gdn_wg];
                    const float q2 = sycl::reduce_over_group(group, sycl::fma(q0, q0, q1 * q1), sycl::plus<float>());
                    const float k2 = sycl::reduce_over_group(group, sycl::fma(k0, k0, k1 * k1), sycl::plus<float>());
                    const float q_inv = sycl::rsqrt((q2 + 1e-6f) * static_cast<float>(gdn_head_dim));
                    const float k_inv = sycl::rsqrt(k2 + 1e-6f);
                    qk_slm[bank + tid] = q0 * q_inv;
                    qk_slm[bank + tid + gdn_wg] = q1 * q_inv;
                    qk_slm[bank + gdn_head_dim + tid] = k0 * k_inv;
                    qk_slm[bank + gdn_head_dim + tid + gdn_wg] = k1 * k_inv;
                    const float v_val = args.qkv[row_base + 2 * gdn_k_width + v_head * gdn_head_dim + col];
                    const float decay = sycl::exp(-rate * softplus(args.a[r * gdn_v_heads + v_head] + dt_b));
                    const float beta = sigmoid(args.b[r * gdn_v_heads + v_head]);
                    item.barrier(sycl::access::fence_space::local_space);

                    float kv = 0.0f;
                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        const float sd = s[j] * decay;
                        s[j] = sd;
                        kv = sycl::fma(sd, qk_slm[bank + gdn_head_dim + rg * rpg + j], kv);
                    }
                    const float delta = (v_val - sum4(kv)) * beta;
                    float o = 0.0f;
                    #pragma unroll
                    for (std::size_t j = 0; j < rpg; ++j) {
                        const float sv = sycl::fma(qk_slm[bank + gdn_head_dim + rg * rpg + j], delta, s[j]);
                        s[j] = sv;
                        o = sycl::fma(sv, qk_slm[bank + rg * rpg + j], o);
                    }
                    const float oc = sum4(o);
                    if (rg == 0) {
                        args.output[r * gdn_v_width + v_head * gdn_head_dim + col] = oc;
                    }
                    if (split_ckpt && r + 1 < rows) {
                        constexpr std::size_t s_stride = gdn_v_heads * gdn_head_dim * gdn_head_dim;
                        float* s_ckpt = out_state + r * s_stride +
                                        v_head * gdn_head_dim * gdn_head_dim + (rg * rpg) * gdn_head_dim + col;
                        #pragma unroll
                        for (std::size_t j = 0; j < rpg; ++j) {
                            s_ckpt[j * gdn_head_dim] = s[j];
                        }
                    }
                }

                #pragma unroll
                for (std::size_t j = 0; j < rpg; ++j) {
                    base[j * gdn_head_dim] = s[j];
                }
            });
    });

    }

    if (prof) prof->rec.push_back(rec_done);

    // Stage 3: Per-head RMSNorm (plain weight) + sigmoid(z) gate + optional fused group-128 INT8 quant
    const auto padded = args.q_scratch ? row_pad(rows) : rows;
    std::int8_t* q_vals = args.q_scratch ? args.q_scratch->values : nullptr;
    float* q_scales = args.q_scratch ? args.q_scratch->scales : nullptr;
    Events norm_deps{rec_done};
    if (args.q_scratch && args.q_scratch->busy) norm_deps.push_back(*args.q_scratch->busy);
    // Barrier-free 1-subgroup (16 lanes x 8 elems = 128) per head GDN RMSNorm + SiLU gate + INT8 quantize.
    constexpr std::size_t norm_sg_per_wg = 16; // 256 threads = 16 heads per WG
    const std::size_t total_heads = padded * gdn_v_heads;
    const std::size_t norm_global = ((total_heads + norm_sg_per_wg - 1) / norm_sg_per_wg) * (norm_sg_per_wg * sg_width);
    auto norm_done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(norm_deps);
        handler.parallel_for(sycl::nd_range<1>(norm_global, norm_sg_per_wg * sg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const std::size_t head_id = item.get_group_linear_id() * norm_sg_per_wg + sg.get_group_linear_id();
                if (head_id >= total_heads) return;
                const std::size_t base = head_id * gdn_head_dim;
                if (head_id >= rows * gdn_v_heads) {
                    if (q_vals) {
                        #pragma unroll
                        for (std::size_t t = 0; t < 8; ++t) {
                            q_vals[base + t * sg_width + lane] = 0;
                        }
                        if (lane == 0) q_scales[head_id] = 0.0f;
                    }
                    return;
                }
                float vals[8];
                float sum2 = 0.0f;
                #pragma unroll
                for (std::size_t t = 0; t < 8; ++t) {
                    const float v = args.output[base + t * sg_width + lane];
                    vals[t] = v;
                    sum2 = sycl::fma(v, v, sum2);
                }
                sum2 = sycl::reduce_over_group(sg, sum2, sycl::plus<float>());
                const float rrms = sycl::rsqrt(sum2 / static_cast<float>(gdn_head_dim) + rms_eps);
                if (q_vals) {
                    float qv[8];
                    float peak = 0.0f;
                    bool bad = false;
                    #pragma unroll
                    for (std::size_t t = 0; t < 8; ++t) {
                        const std::size_t col = t * sg_width + lane;
                        const float out_val = vals[t] * rrms * args.norm[col] * sigmoid(args.z[base + col]);
                        const float bff = static_cast<float>(xmx::Activation(out_val));
                        qv[t] = bff;
                        bad |= !sycl::isfinite(bff);
                        peak = sycl::fmax(peak, sycl::fabs(bff));
                    }
                    peak = sycl::reduce_over_group(sg, peak, sycl::maximum<float>());
                    const bool invalid = sycl::any_of_group(sg, bad);
                    const float inv = (!invalid && peak > 0.0f) ? (127.0f / peak) : 0.0f;
                    #pragma unroll
                    for (std::size_t t = 0; t < 8; ++t) {
                        const int q = invalid ? 0 : static_cast<int>(sycl::clamp(sycl::rint(qv[t] * inv), -127.0f, 127.0f));
                        q_vals[base + t * sg_width + lane] = static_cast<std::int8_t>(q);
                    }
                    if (lane == 0) q_scales[head_id] = invalid ? 0.0f : (peak / 127.0f);
                } else {
                    #pragma unroll
                    for (std::size_t t = 0; t < 8; ++t) {
                        const std::size_t col = t * sg_width + lane;
                        float out_val = vals[t] * rrms * args.norm[col] * sigmoid(args.z[base + col]);
                        if (!sycl::isfinite(out_val)) out_val = 0.0f;
                        args.output[base + col] = out_val;
                        if (args.bf_output) {
                            args.bf_output[base + col] = xmx::Activation(out_val);
                        }
                    }
                }
            });
    });
    if (args.q_scratch) {
        args.q_scratch->prepared = norm_done;
        args.q_scratch->busy = norm_done;
    }
    if (prof) prof->norm.push_back(norm_done);
    return norm_done;
}

sycl::event gdn_step(sycl::queue& queue, GdnArgs args, const Events& deps) {
    return gdn_rows(queue, args, 1, deps);
}

sycl::event gdn_chunk(sycl::queue& queue, GdnArgs args, std::size_t rows, const Events& deps,
                      float* out_history, float* out_state,
                      GdnChunkScratch wy_scratch, bool xmx_prefill,
                      GdnProfile* prof) {
    if (rows <= 1 || rows > xmx::max_indirect_rows) throw std::invalid_argument("invalid Qwen4 GDN chunk size");
    return gdn_rows(queue, args, rows, deps, out_history, out_state, wy_scratch, xmx_prefill, prof);
}

sycl::event qsa_append_q8(sycl::queue& queue, std::size_t position, std::size_t rows,
                          float* q_gate, const float* k, const float* v, float* idx_qk,
                          const float* q_norm, const float* k_norm,
                          const float* idx_q_norm, const float* idx_k_norm,
                          QsaCache cache, const Events& deps) {
    constexpr float log2_rope_theta = 23.253497f; // log2(10_000_000)
    // Groups per row: 16 Q + 2 K + 2 V + 4 idx_Q + 1 idx_K = 25 work-groups
    constexpr std::size_t groups_per_row = qsa_q_heads + 2 * qsa_kv_heads + qsa_idx_q_heads + qsa_idx_k_heads;
    auto prep = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> tmp(qsa_head_dim, handler);
        handler.parallel_for(
            sycl::nd_range<1>(rows * groups_per_row * wg_width, wg_width),
            [=](sycl::nd_item<1> item) {
                const auto gid = item.get_group_linear_id();
                const auto row = gid / groups_per_row;
                const auto kind = gid % groups_per_row;
                const auto lane = item.get_local_linear_id();
                const auto group = item.get_group();
                const auto pos = position + row;

                if (kind < qsa_q_heads) {
                    if (!q_gate) return;
                    // Main Q [row, q_head, 2, 256]: q_proj is head-interleaved [Q_h(256), Gate_h(256)] per head
                    float* q_ptr = q_gate + row * qsa_q_gate_width + kind * (2 * qsa_head_dim);
                    float sum2 = 0.0f;
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        const float x = q_ptr[j];
                        tmp[j] = x;
                        sum2 = sycl::fma(x, x, sum2);
                    }
                    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, sum2, sycl::plus<float>()) /
                                                  static_cast<float>(qsa_head_dim) + rms_eps);
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        tmp[j] = tmp[j] * inv * (1.0f + q_norm[j]);
                    }
                    sycl::group_barrier(group);
                    if (lane < qsa_rope_dim / 2) {
                        const float angle = static_cast<float>(pos) *
                            sycl::exp2(-2.0f * static_cast<float>(lane) / static_cast<float>(qsa_rope_dim) * log2_rope_theta);
                        const float s = sycl::sin(angle), c = sycl::cos(angle);
                        constexpr std::size_t half_r = qsa_rope_dim / 2;
                        const float x0 = tmp[lane], x1 = tmp[lane + half_r];
                        tmp[lane] = x0 * c - x1 * s;
                        tmp[lane + half_r] = x1 * c + x0 * s;
                    }
                    sycl::group_barrier(group);
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        q_ptr[j] = tmp[j];
                    }
                    return;
                }

                if (kind < qsa_q_heads + qsa_kv_heads) {
                    // Main K [row, kv_h, 256]: RMSNorm + partial RoPE -> Q8_0 cache
                    const auto kv_h = kind - qsa_q_heads;
                    const float* k_src = k + (row * qsa_kv_heads + kv_h) * qsa_head_dim;
                    float sum2 = 0.0f;
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        const float x = k_src[j];
                        tmp[j] = x;
                        sum2 = sycl::fma(x, x, sum2);
                    }
                    const float inv = sycl::rsqrt(sycl::reduce_over_group(group, sum2, sycl::plus<float>()) /
                                                  static_cast<float>(qsa_head_dim) + rms_eps);
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        tmp[j] = tmp[j] * inv * (1.0f + k_norm[j]);
                    }
                    sycl::group_barrier(group);
                    if (lane < qsa_rope_dim / 2) {
                        const float angle = static_cast<float>(pos) *
                            sycl::exp2(-2.0f * static_cast<float>(lane) / static_cast<float>(qsa_rope_dim) * log2_rope_theta);
                        const float s = sycl::sin(angle), c = sycl::cos(angle);
                        constexpr std::size_t half_r = qsa_rope_dim / 2;
                        const float x0 = tmp[lane], x1 = tmp[lane + half_r];
                        tmp[lane] = x0 * c - x1 * s;
                        tmp[lane + half_r] = x1 * c + x0 * s;
                    }
                    sycl::group_barrier(group);
                    float peak = 0.0f;
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        peak = sycl::fmax(peak, sycl::fabs(tmp[j]));
                    }
                    peak = sycl::reduce_over_group(group, peak, sycl::maximum<float>());
                    const auto slot = pos * qsa_kv_heads + kv_h;
                    if (cache.kv_bits == 4) {
                        const float sc = peak / 7.0f;
                        const float inv_sc = peak > 0.0f ? 7.0f / peak : 0.0f;
                        if (lane == 0) cache.k_scale[slot] = static_cast<sycl::half>(sc);
                        auto* dst4 = reinterpret_cast<std::uint8_t*>(cache.k_i8) + slot * (qsa_head_dim / 2);
                        for (std::size_t j = lane; j < qsa_head_dim / 2; j += wg_width) {
                            const int q0 = sycl::clamp(static_cast<int>(sycl::rint(tmp[2 * j] * inv_sc)), -7, 7);
                            const int q1 = sycl::clamp(static_cast<int>(sycl::rint(tmp[2 * j + 1] * inv_sc)), -7, 7);
                            dst4[j] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                        }
                    } else {
                        const float sc = peak / 127.0f;
                        const float inv_sc = peak > 0.0f ? 127.0f / peak : 0.0f;
                        if (lane == 0) cache.k_scale[slot] = static_cast<sycl::half>(sc);
                        std::int8_t* dst = cache.k_i8 + slot * qsa_head_dim;
                        for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                            const int qv = static_cast<int>(sycl::rint(tmp[j] * inv_sc));
                            dst[j] = static_cast<std::int8_t>(sycl::clamp(qv, -127, 127));
                        }
                    }
                    return;
                }

                if (kind < qsa_q_heads + 2 * qsa_kv_heads) {
                    // Main V [row, kv_h, 256] -> Q8_0 / Q4_0 cache
                    const auto kv_h = kind - (qsa_q_heads + qsa_kv_heads);
                    const float* v_src = v + (row * qsa_kv_heads + kv_h) * qsa_head_dim;
                    float peak = 0.0f;
                    for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                        const float x = v_src[j];
                        tmp[j] = x;
                        peak = sycl::fmax(peak, sycl::fabs(x));
                    }
                    peak = sycl::reduce_over_group(group, peak, sycl::maximum<float>());
                    const auto slot = pos * qsa_kv_heads + kv_h;
                    if (cache.kv_bits == 4) {
                        const float sc = peak / 7.0f;
                        const float inv_sc = peak > 0.0f ? 7.0f / peak : 0.0f;
                        if (lane == 0) cache.v_scale[slot] = static_cast<sycl::half>(sc);
                        auto* dst4 = reinterpret_cast<std::uint8_t*>(cache.v_i8) + slot * (qsa_head_dim / 2);
                        for (std::size_t j = lane; j < qsa_head_dim / 2; j += wg_width) {
                            const int q0 = sycl::clamp(static_cast<int>(sycl::rint(tmp[2 * j] * inv_sc)), -7, 7);
                            const int q1 = sycl::clamp(static_cast<int>(sycl::rint(tmp[2 * j + 1] * inv_sc)), -7, 7);
                            dst4[j] = static_cast<std::uint8_t>((q0 & 0x0F) | ((q1 & 0x0F) << 4));
                        }
                    } else {
                        const float sc = peak / 127.0f;
                        const float inv_sc = peak > 0.0f ? 127.0f / peak : 0.0f;
                        if (lane == 0) cache.v_scale[slot] = static_cast<sycl::half>(sc);
                        std::int8_t* dst = cache.v_i8 + slot * qsa_head_dim;
                        for (std::size_t j = lane; j < qsa_head_dim; j += wg_width) {
                            const int qv = static_cast<int>(sycl::rint(tmp[j] * inv_sc));
                            dst[j] = static_cast<std::int8_t>(sycl::clamp(qv, -127, 127));
                        }
                    }
                    return;
                }

                // Indexer Q (4 heads x 128) and K (1 head x 128): RMSNorm + RoPE (64)
                const auto idx_h = kind - (qsa_q_heads + 2 * qsa_kv_heads);
                const bool is_idx_k = (idx_h == qsa_idx_q_heads);
                float* vec = idx_qk + row * qsa_idx_qk_width + idx_h * qsa_idx_dim;
                const float* nw = is_idx_k ? idx_k_norm : idx_q_norm;
                const float x = vec[lane];
                const float sum2 = sycl::reduce_over_group(group, x * x, sycl::plus<float>());
                const float inv = sycl::rsqrt(sum2 / static_cast<float>(qsa_idx_dim) + rms_eps);
                tmp[lane] = x * inv * (1.0f + nw[lane]);
                sycl::group_barrier(group);
                if (lane < qsa_rope_dim / 2) {
                    const float angle = static_cast<float>(pos) *
                        sycl::exp2(-2.0f * static_cast<float>(lane) / static_cast<float>(qsa_rope_dim) * log2_rope_theta);
                    const float s = sycl::sin(angle), c = sycl::cos(angle);
                    constexpr std::size_t half_r = qsa_rope_dim / 2;
                    const float x0 = tmp[lane], x1 = tmp[lane + half_r];
                    tmp[lane] = x0 * c - x1 * s;
                    tmp[lane + half_r] = x1 * c + x0 * s;
                }
                sycl::group_barrier(group);
                vec[lane] = tmp[lane];
            });
    });

    // Compress completed 4-token blocks of Indexer K into Q8_0 block keys.
    // For aligned prefill (rows >= 16 and position % 4 == 0), compress all completed 4-token blocks
    // in parallel across work-groups (1 WG per block instead of 1 WG serially looping over all rows).
    if (rows >= 16 && (position % qsa_block_tokens) == 0) {
        const std::size_t n_full = rows / qsa_block_tokens;
        const std::size_t tail_start = n_full * qsa_block_tokens;
        const std::size_t tail_n = rows - tail_start;
        const std::size_t total_wgs = n_full + (tail_n ? 1 : 0);
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(prep);
            handler.parallel_for(
                sycl::nd_range<1>(total_wgs * qsa_idx_dim, qsa_idx_dim),
                [=](sycl::nd_item<1> item) {
                    const auto wg = item.get_group_linear_id();
                    const auto lane = item.get_local_linear_id();
                    const auto group = item.get_group();
                    if (wg < n_full) {
                        const std::size_t r0 = wg * qsa_block_tokens;
                        float avg = 0.0f;
                        #pragma unroll
                        for (std::size_t t = 0; t < qsa_block_tokens; ++t) {
                            avg += idx_qk[(r0 + t) * qsa_idx_qk_width + qsa_idx_q_heads * qsa_idx_dim + lane];
                        }
                        avg *= (1.0f / static_cast<float>(qsa_block_tokens));
                        const float peak = sycl::reduce_over_group(group, sycl::fabs(avg), sycl::maximum<float>());
                        const float sc = peak / 127.0f;
                        const float inv_sc = peak > 0.0f ? 127.0f / peak : 0.0f;
                        const auto blk = (position + r0) / qsa_block_tokens;
                        if (lane == 0) cache.idx_k_scale[blk] = sc;
                        const int qv = static_cast<int>(sycl::rint(avg * inv_sc));
                        cache.idx_k_i8[blk * qsa_idx_dim + lane] =
                            static_cast<std::int8_t>(sycl::clamp(qv, -127, 127));
                        return;
                    }
                    for (std::size_t t = 0; t < tail_n; ++t) {
                        cache.idx_k_accum[t * qsa_idx_dim + lane] =
                            idx_qk[(tail_start + t) * qsa_idx_qk_width + qsa_idx_q_heads * qsa_idx_dim + lane];
                    }
                });
        });
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(prep);
        handler.parallel_for(sycl::nd_range<1>(qsa_idx_dim, qsa_idx_dim), [=](sycl::nd_item<1> item) {
            const auto lane = item.get_local_linear_id();
            const auto group = item.get_group();
            for (std::size_t r = 0; r < rows; ++r) {
                const auto pos = position + r;
                const auto slot = pos % qsa_block_tokens;
                const float kv = idx_qk[r * qsa_idx_qk_width + qsa_idx_q_heads * qsa_idx_dim + lane];
                cache.idx_k_accum[slot * qsa_idx_dim + lane] = kv;
                if (slot == qsa_block_tokens - 1) {
                    float avg = 0.0f;
                    #pragma unroll
                    for (std::size_t t = 0; t < qsa_block_tokens; ++t) {
                        avg += cache.idx_k_accum[t * qsa_idx_dim + lane];
                    }
                    avg *= (1.0f / static_cast<float>(qsa_block_tokens));
                    const float peak = sycl::reduce_over_group(group, sycl::fabs(avg), sycl::maximum<float>());
                    const float sc = peak / 127.0f;
                    const float inv_sc = peak > 0.0f ? 127.0f / peak : 0.0f;
                    const auto blk = pos / qsa_block_tokens;
                    if (lane == 0) cache.idx_k_scale[blk] = sc;
                    const int qv = static_cast<int>(sycl::rint(avg * inv_sc));
                    cache.idx_k_i8[blk * qsa_idx_dim + lane] =
                        static_cast<std::int8_t>(sycl::clamp(qv, -127, 127));
                }
                if (r + 1 < rows) sycl::group_barrier(group);
            }
        });
    });
}

namespace {
inline std::uint32_t float_to_sortable_u32(float x) {
    // Normalize NaN, -inf, and -0.0f/+0.0f purely in integer bit space so SYCL/icpx
    // default fast-math flags (-fno-signed-zeros, -ffinite-math-only) cannot elide it.
    const std::uint32_t b = sycl::bit_cast<std::uint32_t>(x);
    const std::uint32_t abs_b = b & 0x7FFFFFFFu;
    if (abs_b > 0x7F800000u || b == 0xFF800000u) return 0u;
    if (abs_b == 0u) return 0x80000000u;
    return (b & 0x80000000u) ? ~b : (b ^ 0x80000000u);
}
} // namespace

namespace {
inline bool topk_comes_before(std::uint32_t kA, std::uint32_t iA,
                              std::uint32_t kB, std::uint32_t iB) {
    constexpr std::uint32_t invalid_idx = 0xFFFFFFFFu;
    if (iA == invalid_idx) return false;
    if (iB == invalid_idx) return true;
    return (kA > kB) || (kA == kB && iA < iB);
}

// Single-WG-per-row exact 4-pass 8-bit radix top-512 + 45-stage bitonic sort in SLM.
// Launches 1 kernel for all active_rows simultaneously (up to qsa_topk_single_wg_max blocks/row).
sycl::event qsa_topk_single_wg_rows(sycl::queue& queue, std::size_t tokens, std::size_t rows,
                                    bool per_row, std::size_t score_stride,
                                    const float* block_scores, std::uint32_t* selected_blocks,
                                    const Events& deps, Events* prof_events) {
    const std::size_t active_rows = per_row ? rows : 1;
    auto ev = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<std::uint32_t, 1> lhist(qsa_topk_hist_bins, handler);
        sycl::local_accessor<std::uint32_t, 1> s_state(4, handler);
        sycl::local_accessor<std::uint32_t, 1> s_key(qsa_max_blocks, handler);
        sycl::local_accessor<std::uint32_t, 1> s_idx(qsa_max_blocks, handler);
        handler.parallel_for(
            sycl::nd_range<2>({active_rows, 256}, {1, 256}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto r = item.get_group(0);
                const auto tid = item.get_local_id(1);
                const auto group = item.get_group();

                const std::size_t num_blocks = per_row
                    ? ((tokens - rows + 1 + r) / qsa_block_tokens)
                    : (tokens / qsa_block_tokens);
                const float* scores_row = block_scores + r * score_stride;
                std::uint32_t* sel_row = selected_blocks + r * qsa_max_blocks;

                if (num_blocks <= qsa_max_blocks) {
                    for (std::size_t i = tid; i < num_blocks; i += 256) {
                        sel_row[i] = static_cast<std::uint32_t>(i);
                    }
                    return;
                }

                const std::size_t recent_keep = per_row
                    ? std::min<std::size_t>(qsa_max_blocks, 2)
                    : std::min<std::size_t>(qsa_max_blocks,
                                            (rows + qsa_block_tokens - 1) / qsa_block_tokens + 1);
                const std::size_t avail = num_blocks - recent_keep;
                const std::size_t need = qsa_max_blocks - recent_keep;

                for (std::size_t i = tid; i < recent_keep; i += 256) {
                    sel_row[i] = static_cast<std::uint32_t>(num_blocks - recent_keep + i);
                }
                lhist[tid] = 0u;
                if (tid < 4) s_state[tid] = 0u;
                sycl::group_barrier(group);
                if (need == 0) return;

                // 4-pass 8-bit radix histogram in SLM to determine exact 32-bit threshold key.
                for (int pass = 0; pass < 4; ++pass) {
                    const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
                    const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
                    const std::uint32_t prefix = s_state[0];
                    for (std::size_t b = tid; b < avail; b += 256) {
                        const std::uint32_t u = float_to_sortable_u32(scores_row[b]);
                        if (pass == 0 || ((u & mask) == prefix)) {
                            const std::uint32_t bin = (u >> shift) & 0xFFu;
                            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(lhist[bin]).fetch_add(1u);
                        }
                    }
                    sycl::group_barrier(group);
                    if (tid == 0) {
                        std::uint32_t above = s_state[1];
                        for (int bin = 255; bin >= 0; --bin) {
                            const std::uint32_t c = lhist[bin];
                            if (above + c >= static_cast<std::uint32_t>(need)) {
                                s_state[0] = prefix | (static_cast<std::uint32_t>(bin) << shift);
                                s_state[1] = above;
                                if (pass == 3) s_state[3] = static_cast<std::uint32_t>(need) - above;
                                break;
                            }
                            above += c;
                        }
                    }
                    sycl::group_barrier(group);
                    lhist[tid] = 0u;
                    sycl::group_barrier(group);
                }

                // Single scan collecting all u > thresh and exact lowest-index ties (u == thresh).
                const std::uint32_t thresh = s_state[0];
                const std::uint32_t strict_above = s_state[1];
                const std::uint32_t ties_needed = s_state[3];
                std::uint32_t emitted_ties = 0u;
                for (std::size_t base = 0; base < avail; base += 256) {
                    const std::size_t b = base + tid;
                    const bool valid = (b < avail);
                    const std::uint32_t u = valid ? float_to_sortable_u32(scores_row[b]) : 0u;
                    const bool is_gt = valid && (u > thresh);
                    const bool is_eq = valid && (u == thresh) && (emitted_ties < ties_needed);
                    if (is_gt) {
                        const std::uint32_t pos =
                            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::work_group,
                                             sycl::access::address_space::local_space>(s_state[2]).fetch_add(1u);
                        if (pos < strict_above) {
                            s_key[pos] = u;
                            s_idx[pos] = static_cast<std::uint32_t>(b);
                        }
                    }
                    const std::uint32_t eq_flag = is_eq ? 1u : 0u;
                    const std::uint32_t rank = sycl::exclusive_scan_over_group(
                        group, eq_flag, 0u, sycl::plus<std::uint32_t>());
                    const std::uint32_t step_ties = sycl::reduce_over_group(
                        group, eq_flag, sycl::plus<std::uint32_t>());
                    if (is_eq && (emitted_ties + rank) < ties_needed) {
                        const std::uint32_t pos = strict_above + emitted_ties + rank;
                        s_key[pos] = thresh;
                        s_idx[pos] = static_cast<std::uint32_t>(b);
                    }
                    emitted_ties += step_ties;
                }
                sycl::group_barrier(group);

                // Pad [need .. 511] with sentinel and run 45-stage bitonic sort in SLM.
                constexpr std::uint32_t invalid_idx = 0xFFFFFFFFu;
                for (std::size_t i = need + tid; i < qsa_max_blocks; i += 256) {
                    s_key[i] = 0u;
                    s_idx[i] = invalid_idx;
                }
                sycl::group_barrier(group);

                for (std::size_t k = 2; k <= qsa_max_blocks; k <<= 1) {
                    for (std::size_t j = k >> 1; j > 0; j >>= 1) {
                        const std::size_t mask = j - 1;
                        const std::size_t ix0 = ((tid & ~mask) << 1) | (tid & mask);
                        const std::size_t ix1 = ix0 | j;
                        const bool want_desc = ((ix0 & k) == 0);
                        const std::uint32_t k0 = s_key[ix0], i0 = s_idx[ix0];
                        const std::uint32_t k1 = s_key[ix1], i1 = s_idx[ix1];
                        const bool ab = topk_comes_before(k0, i0, k1, i1);
                        if (want_desc ? !ab : ab) {
                            s_key[ix0] = k1;
                            s_idx[ix0] = i1;
                            s_key[ix1] = k0;
                            s_idx[ix1] = i0;
                        }
                        sycl::group_barrier(group);
                    }
                }
                for (std::size_t i = tid; i < need; i += 256) {
                    sel_row[recent_keep + i] = s_idx[i];
                }
            });
    });
    if (prof_events) prof_events->push_back(ev);
    return ev;
}
} // namespace

sycl::event qsa_topk_blocks(sycl::queue& queue, std::size_t num_blocks, std::size_t rows,
                            float* block_scores, std::uint32_t* selected_blocks,
                            QsaTopkScratch scratch, const Events& deps,
                            Events* prof_events) {
    auto record = [&](sycl::event ev) {
        if (prof_events) prof_events->push_back(ev);
        return ev;
    };
    if (num_blocks <= qsa_max_blocks) {
        return record(queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::range<1>(num_blocks), [=](sycl::id<1> i) {
                selected_blocks[i] = static_cast<std::uint32_t>(i[0]);
            });
        }));
    }
    if (num_blocks <= qsa_topk_single_wg_max) {
        return qsa_topk_single_wg_rows(queue, num_blocks * qsa_block_tokens, rows, false,
                                       num_blocks, block_scores, selected_blocks, deps, prof_events);
    }

    const std::size_t recent_keep = std::min<std::size_t>(
        qsa_max_blocks, (rows + qsa_block_tokens - 1) / qsa_block_tokens + 1);
    const std::size_t avail = num_blocks - recent_keep;
    const std::size_t need = qsa_max_blocks - recent_keep;

    if (!scratch.valid()) {
        return qsa_topk_single_wg_rows(queue, num_blocks * qsa_block_tokens, rows, false,
                                       num_blocks, block_scores, selected_blocks, deps, prof_events);
    }

    // Step 1: Pin recent_keep blocks and zero radix histogram/state.
    auto cur = record(queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> item) {
            const auto tid = item.get_local_linear_id();
            for (std::size_t r = tid; r < recent_keep; r += 256) {
                selected_blocks[r] = static_cast<std::uint32_t>(num_blocks - recent_keep + r);
            }
            scratch.hist[tid] = 0u;
            if (tid < 8) scratch.state[tid] = 0u;
        });
    }));
    if (need == 0) return cur;

    // Step 2: Exact 4-pass 8-bit parallel radix select across all Xe2 cores to find exact 32-bit threshold key.
    const std::size_t hist_wgs = std::min<std::size_t>(128, (avail + wg_width - 1) / wg_width);
    const std::size_t hist_threads = hist_wgs * wg_width;
    for (int pass = 0; pass < 4; ++pass) {
        const std::uint32_t shift = static_cast<std::uint32_t>(24 - pass * 8);
        const std::uint32_t mask = (pass == 0) ? 0u : (~0u << (shift + 8u));
        auto h_ev = record(queue.submit([&](sycl::handler& handler) {
            handler.depends_on(cur);
            sycl::local_accessor<std::uint32_t, 1> lhist(qsa_topk_hist_bins, handler);
            handler.parallel_for(sycl::nd_range<1>(hist_threads, wg_width), [=](sycl::nd_item<1> item) {
                const auto lid = item.get_local_linear_id();
                const auto gid = item.get_global_linear_id();
                const auto group = item.get_group();
                for (std::size_t i = lid; i < qsa_topk_hist_bins; i += wg_width) lhist[i] = 0u;
                sycl::group_barrier(group);

                const std::uint32_t prefix = scratch.state[0];
                for (std::size_t b = gid; b < avail; b += hist_threads) {
                    const std::uint32_t u = float_to_sortable_u32(block_scores[b]);
                    if (pass == 0 || ((u & mask) == prefix)) {
                        const std::uint32_t bin = (u >> shift) & 0xFFu;
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(lhist[bin]).fetch_add(1u);
                    }
                }
                sycl::group_barrier(group);
                for (std::size_t i = lid; i < qsa_topk_hist_bins; i += wg_width) {
                    const std::uint32_t c = lhist[i];
                    if (c) {
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>(scratch.hist[i]).fetch_add(c);
                    }
                }
            });
        }));

        cur = record(queue.submit([&](sycl::handler& handler) {
            handler.depends_on(h_ev);
            handler.parallel_for(sycl::nd_range<1>(256, 256), [=](sycl::nd_item<1> item) {
                const auto tid = item.get_local_linear_id();
                const auto group = item.get_group();
                if (tid == 0) {
                    std::uint32_t prefix = scratch.state[0];
                    std::uint32_t above = scratch.state[1];
                    for (int bin = 255; bin >= 0; --bin) {
                        const std::uint32_t c = scratch.hist[bin];
                        if (above + c >= static_cast<std::uint32_t>(need)) {
                            prefix |= (static_cast<std::uint32_t>(bin) << shift);
                            scratch.state[0] = prefix;
                            scratch.state[1] = above;
                            if (pass == 3) {
                                scratch.state[3] = static_cast<std::uint32_t>(need) - above;
                            }
                            break;
                        }
                        above += c;
                    }
                }
                sycl::group_barrier(group);
                scratch.hist[tid] = 0u;
            });
        }));
    }

    // Step 3: Collect all strictly-greater (u > thresh_u) blocks and count ties (u == thresh_u) per contiguous chunk.
    const std::size_t num_chunks = std::min<std::size_t>(qsa_topk_chunks, (avail + wg_width - 1) / wg_width);
    const std::size_t chunk_len = (avail + num_chunks - 1) / num_chunks;
    auto c1 = record(queue.submit([&](sycl::handler& handler) {
        handler.depends_on(cur);
        handler.parallel_for(sycl::nd_range<1>(num_chunks * wg_width, wg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto w = item.get_group_linear_id();
                const auto lid = item.get_local_linear_id();
                const auto group = item.get_group();
                const std::uint32_t thresh = scratch.state[0];
                const std::size_t b_begin = w * chunk_len;
                const std::size_t b_end = std::min(avail, b_begin + chunk_len);
                std::uint32_t local_ties = 0u;
                for (std::size_t b = b_begin + lid; b < b_end; b += wg_width) {
                    const std::uint32_t u = float_to_sortable_u32(block_scores[b]);
                    if (u > thresh) {
                        const std::uint32_t pos =
                            sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>(scratch.state[2]).fetch_add(1u);
                        if (pos < qsa_max_blocks) {
                            scratch.cand_keys[pos] = u;
                            scratch.cand_idx[pos] = static_cast<std::uint32_t>(b);
                        }
                    } else if (u == thresh) {
                        ++local_ties;
                    }
                }
                const std::uint32_t wg_ties = sycl::reduce_over_group(group, local_ties, sycl::plus<std::uint32_t>());
                if (lid == 0) scratch.tie_counts[w] = wg_ties;
            });
    }));

    // Step 4: Exclusive prefix sum over chunk tie counts (<= 256 chunks).
    auto c2 = record(queue.submit([&](sycl::handler& handler) {
        handler.depends_on(c1);
        handler.parallel_for(sycl::nd_range<1>(qsa_topk_chunks, qsa_topk_chunks),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto lid = item.get_local_linear_id();
                const std::uint32_t val = (lid < num_chunks) ? scratch.tie_counts[lid] : 0u;
                const std::uint32_t pre = sycl::exclusive_scan_over_group(
                    item.get_group(), val, 0u, sycl::plus<std::uint32_t>());
                if (lid < num_chunks) scratch.tie_prefix[lid] = pre;
            });
    }));

    // Step 5: Deterministically emit the exact (need - strict_above) lowest-index tied blocks (lock-free).
    auto c3 = record(queue.submit([&](sycl::handler& handler) {
        handler.depends_on(c2);
        handler.parallel_for(sycl::nd_range<1>(num_chunks * wg_width, wg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto w = item.get_group_linear_id();
                const auto lid = item.get_local_linear_id();
                const auto group = item.get_group();
                const std::uint32_t ties_needed = scratch.state[3];
                const std::uint32_t pre = scratch.tie_prefix[w];
                const std::uint32_t cnt = scratch.tie_counts[w];
                if (cnt == 0u || pre >= ties_needed) return;

                const std::uint32_t take = std::min(cnt, ties_needed - pre);
                const std::uint32_t thresh = scratch.state[0];
                const std::uint32_t strict_above = scratch.state[1];
                const std::size_t b_begin = w * chunk_len;
                const std::size_t b_end = std::min(avail, b_begin + chunk_len);
                std::uint32_t emitted = 0u;
                for (std::size_t base = b_begin; base < b_end && emitted < take; base += wg_width) {
                    const std::size_t b = base + lid;
                    const std::uint32_t is_tie =
                        (b < b_end && float_to_sortable_u32(block_scores[b]) == thresh) ? 1u : 0u;
                    const std::uint32_t rank = sycl::exclusive_scan_over_group(
                        group, is_tie, 0u, sycl::plus<std::uint32_t>());
                    const std::uint32_t step_sum = sycl::reduce_over_group(group, is_tie, sycl::plus<std::uint32_t>());
                    if (is_tie && (emitted + rank) < take) {
                        const std::uint32_t pos = strict_above + pre + emitted + rank;
                        scratch.cand_keys[pos] = thresh;
                        scratch.cand_idx[pos] = static_cast<std::uint32_t>(b);
                    }
                    emitted += step_sum;
                }
            });
    }));

    // Step 6: Exact 1-WG 45-stage bitonic sort of the <= 512 candidates in SLM by (key desc, block_idx asc).
    return record(queue.submit([&](sycl::handler& handler) {
        handler.depends_on(c3);
        sycl::local_accessor<std::uint32_t, 1> s_key(qsa_max_blocks, handler);
        sycl::local_accessor<std::uint32_t, 1> s_idx(qsa_max_blocks, handler);
        handler.parallel_for(sycl::nd_range<1>(256, 256),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto tid = item.get_local_linear_id();
                const auto group = item.get_group();
                constexpr std::uint32_t invalid_idx = 0xFFFFFFFFu;
                for (std::size_t i = tid; i < qsa_max_blocks; i += 256) {
                    if (i < need) {
                        s_key[i] = scratch.cand_keys[i];
                        s_idx[i] = scratch.cand_idx[i];
                    } else {
                        s_key[i] = 0u;
                        s_idx[i] = invalid_idx;
                    }
                }
                sycl::group_barrier(group);

                for (std::size_t k = 2; k <= qsa_max_blocks; k <<= 1) {
                    for (std::size_t j = k >> 1; j > 0; j >>= 1) {
                        const std::size_t mask = j - 1;
                        const std::size_t ix0 = ((tid & ~mask) << 1) | (tid & mask);
                        const std::size_t ix1 = ix0 | j;
                        const bool want_desc = ((ix0 & k) == 0);
                        const std::uint32_t k0 = s_key[ix0], i0 = s_idx[ix0];
                        const std::uint32_t k1 = s_key[ix1], i1 = s_idx[ix1];
                        const bool ab = topk_comes_before(k0, i0, k1, i1);
                        if (want_desc ? !ab : ab) {
                            s_key[ix0] = k1;
                            s_idx[ix0] = i1;
                            s_key[ix1] = k0;
                            s_idx[ix1] = i0;
                        }
                        sycl::group_barrier(group);
                    }
                }
                for (std::size_t i = tid; i < need; i += 256) {
                    selected_blocks[recent_keep + i] = s_idx[i];
                }
            });
    }));
}

sycl::event qsa_select_blocks_q8(sycl::queue& queue, std::size_t tokens, std::size_t rows,
                                 const float* idx_qk, QsaCache cache,
                                 float* block_scores, std::uint32_t* selected_blocks,
                                 std::size_t* selected_count, const Events& deps,
                                 QsaTopkScratch topk_scratch,
                                 QsaSelectProfile* prof) {
    const bool per_row = (rows <= 6);
    const std::size_t active_rows = per_row ? rows : 1;
    const std::size_t max_num_blocks = tokens / qsa_block_tokens;
    const std::size_t keep = std::min(max_num_blocks, qsa_max_blocks);
    *selected_count = keep;
    if (keep == 0) {
        return deps.empty() ? queue.submit([](sycl::handler& h) { h.single_task([]() {}); }) : deps.front();
    }
    if (max_num_blocks <= qsa_max_blocks) {
        auto ev = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::range<2>(active_rows, max_num_blocks), [=](sycl::id<2> idx) {
                const auto r = idx[0];
                const auto b = idx[1];
                const std::size_t row_blocks = per_row
                    ? ((tokens - rows + 1 + r) / qsa_block_tokens)
                    : max_num_blocks;
                if (b < row_blocks) {
                    selected_blocks[r * qsa_max_blocks + b] = static_cast<std::uint32_t>(b);
                }
            });
        });
        if (prof) prof->topk.push_back(ev);
        return ev;
    }

    // Score causal blocks per active row (16-lane sub-group per block, 8 blocks/WG).
    // When rows <= 4, each row r scores its own causal blocks using idx_qk[r]; otherwise uses last row.
    constexpr std::size_t blocks_per_wg = wg_width / sg_width; // 8
    constexpr std::size_t dims_per_lane = qsa_idx_dim / sg_width; // 8
    const std::size_t score_wgs = (max_num_blocks + blocks_per_wg - 1) / blocks_per_wg;
    auto scored = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({active_rows, score_wgs * wg_width}, {1, wg_width}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto r = item.get_group(0);
                const auto sg = item.get_sub_group();
                const auto blk = item.get_group(1) * blocks_per_wg + sg.get_group_linear_id();
                const std::size_t row_blocks = per_row
                    ? ((tokens - rows + 1 + r) / qsa_block_tokens)
                    : max_num_blocks;
                if (blk >= row_blocks) return;
                const std::size_t q_row = per_row ? r : (rows - 1);
                const float* row_idx_q = idx_qk + q_row * qsa_idx_qk_width;
                const auto lane = sg.get_local_linear_id();
                const float ks = cache.idx_k_scale[blk];
                const std::int8_t* kp = cache.idx_k_i8 + blk * qsa_idx_dim;
                float dot = 0.0f;
                #pragma unroll
                for (std::size_t d = 0; d < dims_per_lane; ++d) {
                    const auto col = d * sg_width + lane;
                    const float k_val = static_cast<float>(kp[col]) * ks;
                    #pragma unroll
                    for (std::size_t h = 0; h < qsa_idx_q_heads; ++h) {
                        dot = sycl::fma(row_idx_q[h * qsa_idx_dim + col], k_val, dot);
                    }
                }
                const float total = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (sg.leader()) block_scores[r * max_num_blocks + blk] = total;
            });
    });
    if (prof) prof->score.push_back(scored);

    if (max_num_blocks <= qsa_topk_single_wg_max) {
        return qsa_topk_single_wg_rows(queue, tokens, rows, per_row, max_num_blocks,
                                       block_scores, selected_blocks, {scored},
                                       prof ? &prof->topk : nullptr);
    }

    if (!per_row) {
        return qsa_topk_blocks(queue, max_num_blocks, rows, block_scores, selected_blocks,
                               topk_scratch, {scored}, prof ? &prof->topk : nullptr);
    }
    sycl::event cur = scored;
    for (std::size_t r = 0; r < rows; ++r) {
        const std::size_t row_blocks = (tokens - rows + 1 + r) / qsa_block_tokens;
        cur = qsa_topk_blocks(queue, row_blocks, 1,
                              block_scores + r * max_num_blocks,
                              selected_blocks + r * qsa_max_blocks,
                              topk_scratch, {cur}, prof ? &prof->topk : nullptr);
    }
    return cur;
}

sycl::event qsa_context_q8(sycl::queue& queue, std::size_t tokens, std::size_t rows,
                           const float* q_gate, QsaCache cache,
                           const std::uint32_t* selected_blocks, std::size_t selected_count,
                           float* output, xmx::Activation* bf_output, const Events& deps,
                           float* split_out, float* split_ms, bool xmx_prefill,
                           std::size_t selected_stride) {
    // Barrier-free 1-subgroup (16-lane) QSA attention with Flash-Decoding Split-KV for decode/MTP:
    // When rows <= 4 and selected_count >= 16, split KV blocks across 16 partitions per (row, q_head)
    // (256-512 sub-groups across all 32 Xe2 cores on B70) and merge partial online-softmax states.
    const float scale = 1.0f / std::sqrt(static_cast<float>(qsa_head_dim));
    const std::size_t tail_start = (tokens / qsa_block_tokens) * qsa_block_tokens;
    constexpr std::size_t elems_per_lane = qsa_head_dim / sg_width; // 256 / 16 = 16
    if (rows <= 6 && split_out && split_ms && selected_count >= qsa_decode_splits) {
        constexpr std::size_t num_splits = qsa_decode_splits;
        auto part = queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::nd_range<1>(rows * qsa_q_heads * num_splits * sg_width, sg_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto gid = item.get_group_linear_id();
                    const auto sp = gid % num_splits;
                    const auto rh = gid / num_splits;
                    const auto row = rh / qsa_q_heads;
                    const auto head = rh % qsa_q_heads;
                    const auto kv_h = head / (qsa_q_heads / qsa_kv_heads);
                    const auto sg = item.get_sub_group();
                    const auto lane = sg.get_local_linear_id();
                    const auto d_base = lane * elems_per_lane;
                    const std::size_t visible = tokens - rows + 1 + row;

                    const float* q_ptr = q_gate + row * qsa_q_gate_width + head * (2 * qsa_head_dim);
                    float q_reg[elems_per_lane];
                    #pragma unroll
                    for (std::size_t c = 0; c < elems_per_lane; ++c) {
                        q_reg[c] = q_ptr[d_base + c];
                    }

                    float row_max = neg_inf;
                    float row_sum = 0.0f;
                    float acc[elems_per_lane]{};

                    auto attend_token = [&](std::size_t t) {
                        if (t >= visible) return;
                        const auto slot = t * qsa_kv_heads + kv_h;
                        const float ks = static_cast<float>(cache.k_scale[slot]);
                        float dot = 0.0f;
                        if (cache.kv_bits == 4) {
                            const auto kp = *reinterpret_cast<const sycl::vec<std::uint8_t, 8>*>(
                                reinterpret_cast<const std::uint8_t*>(cache.k_i8) + slot * (qsa_head_dim / 2) + (d_base >> 1));
                            #pragma unroll
                            for (std::size_t c = 0; c < 8; ++c) {
                                const std::uint8_t b = kp[c];
                                const int q0 = static_cast<int>(static_cast<std::int8_t>(b << 4)) >> 4;
                                const int q1 = static_cast<int>(static_cast<std::int8_t>(b)) >> 4;
                                dot = sycl::fma(q_reg[2 * c], static_cast<float>(q0) * ks, dot);
                                dot = sycl::fma(q_reg[2 * c + 1], static_cast<float>(q1) * ks, dot);
                            }
                        } else {
                            const auto kvec = *reinterpret_cast<const sycl::vec<std::int8_t, 16>*>(
                                cache.k_i8 + slot * qsa_head_dim + d_base);
                            #pragma unroll
                            for (std::size_t c = 0; c < elems_per_lane; ++c) {
                                dot = sycl::fma(q_reg[c], static_cast<float>(kvec[c]) * ks, dot);
                            }
                        }
                        const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                        const float new_max = sycl::fmax(row_max, score);
                        const float alpha = (row_max == neg_inf) ? 0.0f : sycl::exp(row_max - new_max);
                        const float p = sycl::exp(score - new_max);
                        row_sum = row_sum * alpha + p;
                        row_max = new_max;
                        const float pvs = p * static_cast<float>(cache.v_scale[slot]);
                        if (cache.kv_bits == 4) {
                            const auto vp = *reinterpret_cast<const sycl::vec<std::uint8_t, 8>*>(
                                reinterpret_cast<const std::uint8_t*>(cache.v_i8) + slot * (qsa_head_dim / 2) + (d_base >> 1));
                            #pragma unroll
                            for (std::size_t c = 0; c < 8; ++c) {
                                const std::uint8_t b = vp[c];
                                const int q0 = static_cast<int>(static_cast<std::int8_t>(b << 4)) >> 4;
                                const int q1 = static_cast<int>(static_cast<std::int8_t>(b)) >> 4;
                                acc[2 * c] = sycl::fma(pvs, static_cast<float>(q0), acc[2 * c] * alpha);
                                acc[2 * c + 1] = sycl::fma(pvs, static_cast<float>(q1), acc[2 * c + 1] * alpha);
                            }
                        } else {
                            const auto vvec = *reinterpret_cast<const sycl::vec<std::int8_t, 16>*>(
                                cache.v_i8 + slot * qsa_head_dim + d_base);
                            #pragma unroll
                            for (std::size_t c = 0; c < elems_per_lane; ++c) {
                                acc[c] = sycl::fma(pvs, static_cast<float>(vvec[c]), acc[c] * alpha);
                            }
                        }
                    };

                    const std::size_t row_blocks = visible / qsa_block_tokens;
                    const std::size_t row_count = selected_stride
                        ? std::min(row_blocks, qsa_max_blocks) : selected_count;
                    const std::size_t row_tail_start = selected_stride
                        ? (row_blocks * qsa_block_tokens) : tail_start;
                    const std::uint32_t* row_sel = selected_stride
                        ? (selected_blocks + row * selected_stride) : selected_blocks;
                    for (std::size_t b = sp; b < row_count; b += num_splits) {
                        const std::size_t base = static_cast<std::size_t>(row_sel[b]) * qsa_block_tokens;
                        for (std::size_t t = 0; t < qsa_block_tokens; ++t) attend_token(base + t);
                    }
                    if (sp == (row_count % num_splits)) {
                        for (std::size_t t = row_tail_start; t < visible; ++t) attend_token(t);
                    }

                    const auto out_base = gid * qsa_head_dim + d_base;
                    #pragma unroll
                    for (std::size_t c = 0; c < elems_per_lane; ++c) {
                        split_out[out_base + c] = acc[c];
                    }
                    if (lane == 0) {
                        split_ms[gid * 2 + 0] = row_max;
                        split_ms[gid * 2 + 1] = row_sum;
                    }
                });
        });

        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(part);
            handler.parallel_for(sycl::nd_range<1>(rows * qsa_q_heads * sg_width, sg_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto rh = item.get_group_linear_id();
                    const auto row = rh / qsa_q_heads;
                    const auto head = rh % qsa_q_heads;
                    const auto sg = item.get_sub_group();
                    const auto lane = sg.get_local_linear_id();
                    const auto d_base = lane * elems_per_lane;
                    const auto sp_base = rh * num_splits;

                    float gmax = neg_inf;
                    for (std::size_t sp = 0; sp < num_splits; ++sp) {
                        gmax = sycl::fmax(gmax, split_ms[(sp_base + sp) * 2 + 0]);
                    }
                    float gsum = 0.0f;
                    float acc[elems_per_lane]{};
                    for (std::size_t sp = 0; sp < num_splits; ++sp) {
                        const float m = split_ms[(sp_base + sp) * 2 + 0];
                        const float s = split_ms[(sp_base + sp) * 2 + 1];
                        if (m == neg_inf || s == 0.0f) continue;
                        const float w = sycl::exp(m - gmax);
                        gsum = sycl::fma(s, w, gsum);
                        const float* p_out = split_out + (sp_base + sp) * qsa_head_dim + d_base;
                        #pragma unroll
                        for (std::size_t c = 0; c < elems_per_lane; ++c) {
                            acc[c] = sycl::fma(p_out[c], w, acc[c]);
                        }
                    }
                    const float inv_sum = gsum > 0.0f ? (1.0f / gsum) : 0.0f;
                    const float* g_ptr = q_gate + row * qsa_q_gate_width + head * (2 * qsa_head_dim) + qsa_head_dim;
                    const auto out_base = (row * qsa_q_heads + head) * qsa_head_dim + d_base;
                    #pragma unroll
                    for (std::size_t c = 0; c < elems_per_lane; ++c) {
                        const float out_v = acc[c] * inv_sum * sigmoid(g_ptr[d_base + c]);
                        if (output) output[out_base + c] = out_v;
                        if (bf_output) bf_output[out_base + c] = xmx::Activation(out_v);
                    }
                });
        });
    }
    if (rows >= 16 && xmx_prefill) {
        // Battlemage Xe2 Multi-Row GQA-8 ESIMD XMX BF16 DPAS Prefill QSA:
        // R_WG=8 consecutive Q rows x 4 D-splits (32 ESIMD threads/WG) cooperatively load,
        // dequantize (int8 -> bf16), and VNNI-pack each 16-token K/V tile into SLM ONCE
        // (8x less K/V global load, dequant, and packing), then all 8 rows run Q.K & P.V on dpas<8, 8>.
        static_assert(qsa_q_heads / qsa_kv_heads == 8 && qsa_head_dim == 256 && qsa_block_tokens == 4);
        constexpr std::size_t r_wg = 8;
        const std::size_t row_tiles = (rows + r_wg - 1) / r_wg;
        const auto grf_props = sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<256>};
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({row_tiles * qsa_kv_heads, r_wg * 4}, {1, r_wg * 4}), grf_props,
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    // SLM layout (32 KiB total):
                    //   [0 .. 16 KiB):     s_slm[r_local][tid][128 floats]
                    //   [16 KiB .. 24 KiB): k_slm[tid][ks=0..3][128 u32] (VNNI-packed BF16 K)
                    //   [24 KiB .. 32 KiB): v_slm[tid][nt=0..3][128 u32] (VNNI-packed BF16 V)
                    constexpr std::uint32_t s_slm_bytes = r_wg * 4u * 128u * sizeof(float);       // 16384
                    constexpr std::uint32_t k_slm_off = s_slm_bytes;                              // 16384
                    constexpr std::uint32_t k_slm_bytes = 4u * 4u * 128u * sizeof(std::uint32_t); // 8192
                    constexpr std::uint32_t v_slm_off = k_slm_off + k_slm_bytes;                  // 24576
                    constexpr std::uint32_t v_slm_bytes = 4u * 4u * 128u * sizeof(std::uint32_t); // 8192
                    es::slm_init<s_slm_bytes + k_slm_bytes + v_slm_bytes>();

                    const auto wg_id = item.get_group(0);
                    const auto row_tile = wg_id / qsa_kv_heads;
                    const auto kv_h = wg_id % qsa_kv_heads;
                    const auto lid = item.get_local_id(1);
                    const auto r_local = lid / 4u;
                    const auto tid = lid % 4u;
                    const auto row0 = row_tile * r_wg;
                    const auto row = row0 + r_local;
                    const bool row_active = (row < rows);
                    const auto d_base = tid * 64u;
                    const std::size_t last_row = (row0 + r_wg - 1 < rows) ? (row0 + r_wg - 1) : (rows - 1);
                    const std::size_t wg_max_visible = tokens - rows + 1 + last_row;
                    const std::size_t visible = row_active ? (tokens - rows + 1 + row) : 0;

                    es::simd<xmx::Activation, 4 * 128> q_bf(xmx::Activation(0.0f));
                    if (row_active) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const auto qh = kv_h * 8 + static_cast<std::size_t>(m);
                            const float* q_ptr = q_gate + row * qsa_q_gate_width + qh * (2 * qsa_head_dim) + d_base;
                            #pragma unroll
                            for (int ks = 0; ks < 4; ++ks) {
                                es::simd<float, 16> qv = es::block_load<float, 16>(q_ptr + ks * 16);
                                q_bf.template select<16, 1>((ks * 8 + m) * 16) = qv;
                            }
                        }
                    }

                    float row_max[8];
                    float row_sum[8];
                    #pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        row_max[m] = neg_inf;
                        row_sum[m] = 0.0f;
                    }
                    es::simd<float, 128> o_acc[4];
                    #pragma unroll
                    for (int nt = 0; nt < 4; ++nt) o_acc[nt] = 0.0f;

                    const std::uint32_t k_tid_base = k_slm_off + static_cast<std::uint32_t>(tid) * 2048u;
                    const std::uint32_t v_tid_base = v_slm_off + static_cast<std::uint32_t>(tid) * 2048u;
                    const std::uint32_t s_row_base = static_cast<std::uint32_t>(r_local) * 2048u;
                    const es::simd<std::uint32_t, 16> lane16(0, 1);
                    const std::uint32_t n0 = static_cast<std::uint32_t>(r_local) * 2u;
                    const std::uint32_t n1 = n0 + 1u;
                    const es::simd<std::uint32_t, 16> k_off0_lo = k_tid_base + (lane16 * 16u + n0) * 4u;
                    const es::simd<std::uint32_t, 16> k_off0_hi = k_off0_lo + 16u * 16u * 4u;
                    const es::simd<std::uint32_t, 16> k_off1_lo = k_tid_base + (lane16 * 16u + n1) * 4u;
                    const es::simd<std::uint32_t, 16> k_off1_hi = k_off1_lo + 16u * 16u * 4u;

                    auto process_kv16 = [&](const std::size_t (&tok_ids)[16], std::uint32_t wg_mask) SYCL_ESIMD_FUNCTION {
                        if (!wg_mask) return;

                        auto load_kv64 = [&](const std::int8_t* base, std::size_t slot) SYCL_ESIMD_FUNCTION {
                            if (cache.kv_bits == 4) {
                                es::simd<std::uint8_t, 32> raw = es::block_load<std::uint8_t, 32>(
                                    reinterpret_cast<const std::uint8_t*>(base) + slot * (qsa_head_dim / 2) + (d_base >> 1));
                                es::simd<std::uint8_t, 32> shl = raw << 4;
                                es::simd<std::int8_t, 64> out;
                                out.template select<32, 2>(0) = shl.template bit_cast_view<std::int8_t>().read() >> 4;
                                out.template select<32, 2>(1) = raw.template bit_cast_view<std::int8_t>().read() >> 4;
                                return out;
                            }
                            return es::block_load<std::int8_t, 64>(base + slot * qsa_head_dim + d_base);
                        };

                        // Step 1: Each r_local (0..7) loads & dequantizes 2 K tokens (n0, n1) into VNNI SLM.
                        es::simd<std::uint32_t, 32> kp0(0u);
                        es::simd<std::uint32_t, 32> kp1(0u);
                        if ((wg_mask >> n0) & 1u) {
                            const auto slot = tok_ids[n0] * qsa_kv_heads + kv_h;
                            es::simd<std::int8_t, 64> ki = load_kv64(cache.k_i8, slot);
                            es::simd<xmx::Activation, 64> kb = es::simd<float, 64>(ki) * static_cast<float>(cache.k_scale[slot]);
                            kp0 = kb.template bit_cast_view<std::uint32_t>().read();
                        }
                        if ((wg_mask >> n1) & 1u) {
                            const auto slot = tok_ids[n1] * qsa_kv_heads + kv_h;
                            es::simd<std::int8_t, 64> ki = load_kv64(cache.k_i8, slot);
                            es::simd<xmx::Activation, 64> kb = es::simd<float, 64>(ki) * static_cast<float>(cache.k_scale[slot]);
                            kp1 = kb.template bit_cast_view<std::uint32_t>().read();
                        }
                        es::slm_scatter<std::uint32_t, 16>(k_off0_lo, kp0.template select<16, 1>(0).read());
                        es::slm_scatter<std::uint32_t, 16>(k_off0_hi, kp0.template select<16, 1>(16).read());
                        es::slm_scatter<std::uint32_t, 16>(k_off1_lo, kp1.template select<16, 1>(0).read());
                        es::slm_scatter<std::uint32_t, 16>(k_off1_hi, kp1.template select<16, 1>(16).read());
                        es::barrier();

                        // Step 2: All 8 rows read shared VNNI K from SLM and run Q.K DPAS, then store partial scores.
                        if (row_active) {
                            es::simd<float, 128> s_part(0.0f);
                            #pragma unroll
                            for (int ks = 0; ks < 4; ++ks) {
                                es::simd<std::uint32_t, 128> bk_u32;
                                bk_u32.template select<64, 1>(0) =
                                    es::slm_block_load<std::uint32_t, 64>(k_tid_base + static_cast<std::uint32_t>(ks) * 512u);
                                bk_u32.template select<64, 1>(64) =
                                    es::slm_block_load<std::uint32_t, 64>(k_tid_base + static_cast<std::uint32_t>(ks) * 512u + 256u);
                                auto a_tile = q_bf.template select<128, 1>(ks * 128).read();
                                auto b_tile = bk_u32.template bit_cast_view<xmx::Activation>().read();
                                s_part = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                       es::xmx::dpas_argument_type::bf16,
                                                       es::xmx::dpas_argument_type::bf16>(s_part, b_tile, a_tile);
                            }
                            const std::uint32_t s_dst = s_row_base + static_cast<std::uint32_t>(tid) * 512u;
                            es::slm_block_store<float, 64>(s_dst, s_part.template select<64, 1>(0).read());
                            es::slm_block_store<float, 64>(s_dst + 256u, s_part.template select<64, 1>(64).read());
                        }

                        // Overlap Step 3a: Cooperatively load & VNNI-pack 2 V tokens (n0, n1) into V SLM
                        // before the score barrier (v_slm is free since last iter finished reading it before step 1 barrier).
                        es::simd<xmx::Activation, 64> v0(xmx::Activation(0.0f));
                        es::simd<xmx::Activation, 64> v1(xmx::Activation(0.0f));
                        if ((wg_mask >> n0) & 1u) {
                            const auto slot = tok_ids[n0] * qsa_kv_heads + kv_h;
                            es::simd<std::int8_t, 64> vi = load_kv64(cache.v_i8, slot);
                            v0 = es::simd<float, 64>(vi) * static_cast<float>(cache.v_scale[slot]);
                        }
                        if ((wg_mask >> n1) & 1u) {
                            const auto slot = tok_ids[n1] * qsa_kv_heads + kv_h;
                            es::simd<std::int8_t, 64> vi = load_kv64(cache.v_i8, slot);
                            v1 = es::simd<float, 64>(vi) * static_cast<float>(cache.v_scale[slot]);
                        }
                        #pragma unroll
                        for (int nt = 0; nt < 4; ++nt) {
                            es::simd<std::uint16_t, 32> pair_u16;
                            pair_u16.template select<16, 2>(0) =
                                v0.template select<16, 1>(nt * 16).template bit_cast_view<std::uint16_t>();
                            pair_u16.template select<16, 2>(1) =
                                v1.template select<16, 1>(nt * 16).template bit_cast_view<std::uint16_t>();
                            const std::uint32_t v_dst = v_tid_base + static_cast<std::uint32_t>(nt) * 512u +
                                static_cast<std::uint32_t>(r_local) * 64u;
                            es::slm_block_store<std::uint32_t, 16>(
                                v_dst, pair_u16.template bit_cast_view<std::uint32_t>().read());
                        }
                        es::barrier();

                        // Step 3b + 4: Reduce scores, online softmax, and P.V DPAS using shared VNNI V from SLM.
                        if (row_active) {
                            std::uint32_t row_mask = 0;
                            #pragma unroll
                            for (int n = 0; n < 16; ++n) {
                                if (((wg_mask >> n) & 1u) && tok_ids[n] < visible) row_mask |= (1u << n);
                            }
                            if (row_mask) {
                                es::simd<float, 128> scores(0.0f);
                                #pragma unroll
                                for (int p = 0; p < 4; ++p) {
                                    scores.template select<64, 1>(0) +=
                                        es::slm_block_load<float, 64>(s_row_base + static_cast<std::uint32_t>(p) * 512u);
                                    scores.template select<64, 1>(64) +=
                                        es::slm_block_load<float, 64>(s_row_base + static_cast<std::uint32_t>(p) * 512u + 256u);
                                }
                                scores *= scale;

                                es::simd_mask<16> vmask = ((es::simd<std::uint32_t, 16>(row_mask) >> lane16) & 1u) != 0u;
                                es::simd<xmx::Activation, 128> p_bf;
                                #pragma unroll
                                for (int m = 0; m < 8; ++m) {
                                    es::simd<float, 16> sc = scores.template select<16, 1>(m * 16).read();
                                    sc.merge(es::simd<float, 16>(neg_inf), !vmask);
                                    const float bmax = es::hmax<float>(sc);
                                    if (bmax == neg_inf) {
                                        p_bf.template select<16, 1>(m * 16) = xmx::Activation(0.0f);
                                    } else {
                                        const float new_max = (row_max[m] > bmax) ? row_max[m] : bmax;
                                        const float alpha = (row_max[m] == neg_inf)
                                            ? 0.0f
                                            : es::exp(es::simd<float, 1>(row_max[m] - new_max))[0];
                                        es::simd<float, 16> pr = es::exp(sc - new_max);
                                        pr.merge(es::simd<float, 16>(0.0f), !vmask);
                                        auto s8 = pr.template select<8, 1>(0) + pr.template select<8, 1>(8);
                                        auto s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
                                        auto s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
                                        row_sum[m] = row_sum[m] * alpha + (s2[0] + s2[1]);
                                        row_max[m] = new_max;
                                        #pragma unroll
                                        for (int nt = 0; nt < 4; ++nt) {
                                            o_acc[nt].template select<16, 1>(m * 16) *= alpha;
                                        }
                                        p_bf.template select<16, 1>(m * 16) = pr;
                                    }
                                }

                                #pragma unroll
                                for (int nt = 0; nt < 4; ++nt) {
                                    es::simd<std::uint32_t, 128> bv_u32;
                                    bv_u32.template select<64, 1>(0) =
                                        es::slm_block_load<std::uint32_t, 64>(v_tid_base + static_cast<std::uint32_t>(nt) * 512u);
                                    bv_u32.template select<64, 1>(64) =
                                        es::slm_block_load<std::uint32_t, 64>(v_tid_base + static_cast<std::uint32_t>(nt) * 512u + 256u);
                                    auto b_tile = bv_u32.template bit_cast_view<xmx::Activation>().read();
                                    o_acc[nt] = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                              es::xmx::dpas_argument_type::bf16,
                                                              es::xmx::dpas_argument_type::bf16>(o_acc[nt], b_tile, p_bf);
                                }
                            }
                        }
                        es::barrier();
                    };

                    for (std::size_t b0 = 0; b0 < selected_count; b0 += 4) {
                        std::size_t tok_ids[16]{};
                        std::uint32_t wg_mask = 0;
                        for (std::size_t bi = 0; bi < 4 && b0 + bi < selected_count; ++bi) {
                            const std::size_t base = static_cast<std::size_t>(selected_blocks[b0 + bi]) * qsa_block_tokens;
                            for (std::size_t t = 0; t < qsa_block_tokens; ++t) {
                                const std::size_t tok = base + t;
                                const std::size_t idx = bi * qsa_block_tokens + t;
                                tok_ids[idx] = tok;
                                if (tok < wg_max_visible) wg_mask |= (1u << idx);
                            }
                        }
                        process_kv16(tok_ids, wg_mask);
                    }
                    if (tail_start < wg_max_visible) {
                        std::size_t tok_ids[16]{};
                        std::uint32_t wg_mask = 0;
                        const std::size_t tail_n = wg_max_visible - tail_start;
                        for (std::size_t t = 0; t < tail_n && t < 16; ++t) {
                            tok_ids[t] = tail_start + t;
                            wg_mask |= (1u << t);
                        }
                        process_kv16(tok_ids, wg_mask);
                    }

                    if (row_active) {
                        #pragma unroll
                        for (int m = 0; m < 8; ++m) {
                            const auto qh = kv_h * 8 + static_cast<std::size_t>(m);
                            const float inv_sum = row_sum[m] > 0.0f ? (1.0f / row_sum[m]) : 0.0f;
                            const float* g_ptr = q_gate + row * qsa_q_gate_width + qh * (2 * qsa_head_dim) + qsa_head_dim + d_base;
                            const auto out_base = (row * qsa_q_heads + qh) * qsa_head_dim + d_base;
                            #pragma unroll
                            for (int nt = 0; nt < 4; ++nt) {
                                es::simd<float, 16> gv = es::block_load<float, 16>(g_ptr + nt * 16);
                                es::simd<float, 16> gz = es::exp(-es::abs(gv));
                                es::simd<float, 16> sig = gz / (1.0f + gz);
                                sig.merge(1.0f / (1.0f + gz), gv >= 0.0f);
                                es::simd<float, 16> out_v = o_acc[nt].template select<16, 1>(m * 16).read() * inv_sum * sig;
                                if (output) es::block_store<float, 16>(output + out_base + nt * 16, out_v);
                                if (bf_output) {
                                    es::block_store<xmx::Activation, 16>(bf_output + out_base + nt * 16,
                                                                         es::simd<xmx::Activation, 16>(out_v));
                                }
                            }
                        }
                    }
                });
        });
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(rows * qsa_q_heads * sg_width, sg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto gid = item.get_group_linear_id();
                const auto row = gid / qsa_q_heads;
                const auto head = gid % qsa_q_heads;
                const auto kv_h = head / (qsa_q_heads / qsa_kv_heads);
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const auto d_base = lane * elems_per_lane;
                const std::size_t visible = tokens - rows + 1 + row;

                // q_proj is head-interleaved: [Q_h(256), Gate_h(256)] for each head h in 0..15
                const float* q_ptr = q_gate + row * qsa_q_gate_width + head * (2 * qsa_head_dim);
                const float* g_ptr = q_ptr + qsa_head_dim;
                float q_reg[elems_per_lane];
                #pragma unroll
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    q_reg[c] = q_ptr[d_base + c];
                }

                float row_max = neg_inf;
                float row_sum = 0.0f;
                float acc[elems_per_lane]{};

                auto attend_token = [&](std::size_t t) {
                    if (t >= visible) return;
                    const auto slot = t * qsa_kv_heads + kv_h;
                    const float ks = static_cast<float>(cache.k_scale[slot]);
                    float dot = 0.0f;
                    if (cache.kv_bits == 4) {
                        const auto kp = *reinterpret_cast<const sycl::vec<std::uint8_t, 8>*>(
                            reinterpret_cast<const std::uint8_t*>(cache.k_i8) + slot * (qsa_head_dim / 2) + (d_base >> 1));
                        #pragma unroll
                        for (std::size_t c = 0; c < 8; ++c) {
                            const std::uint8_t b = kp[c];
                            const int q0 = static_cast<int>(static_cast<std::int8_t>(b << 4)) >> 4;
                            const int q1 = static_cast<int>(static_cast<std::int8_t>(b)) >> 4;
                            dot = sycl::fma(q_reg[2 * c], static_cast<float>(q0) * ks, dot);
                            dot = sycl::fma(q_reg[2 * c + 1], static_cast<float>(q1) * ks, dot);
                        }
                    } else {
                        const auto kvec = *reinterpret_cast<const sycl::vec<std::int8_t, 16>*>(
                            cache.k_i8 + slot * qsa_head_dim + d_base);
                        #pragma unroll
                        for (std::size_t c = 0; c < elems_per_lane; ++c) {
                            dot = sycl::fma(q_reg[c], static_cast<float>(kvec[c]) * ks, dot);
                        }
                    }
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                    const float new_max = sycl::fmax(row_max, score);
                    const float alpha = (row_max == neg_inf) ? 0.0f : sycl::exp(row_max - new_max);
                    const float p = sycl::exp(score - new_max);
                    row_sum = row_sum * alpha + p;
                    row_max = new_max;
                    const float pvs = p * static_cast<float>(cache.v_scale[slot]);
                    if (cache.kv_bits == 4) {
                        const auto vp = *reinterpret_cast<const sycl::vec<std::uint8_t, 8>*>(
                            reinterpret_cast<const std::uint8_t*>(cache.v_i8) + slot * (qsa_head_dim / 2) + (d_base >> 1));
                        #pragma unroll
                        for (std::size_t c = 0; c < 8; ++c) {
                            const std::uint8_t b = vp[c];
                            const int q0 = static_cast<int>(static_cast<std::int8_t>(b << 4)) >> 4;
                            const int q1 = static_cast<int>(static_cast<std::int8_t>(b)) >> 4;
                            acc[2 * c] = sycl::fma(pvs, static_cast<float>(q0), acc[2 * c] * alpha);
                            acc[2 * c + 1] = sycl::fma(pvs, static_cast<float>(q1), acc[2 * c + 1] * alpha);
                        }
                    } else {
                        const auto vvec = *reinterpret_cast<const sycl::vec<std::int8_t, 16>*>(
                            cache.v_i8 + slot * qsa_head_dim + d_base);
                        #pragma unroll
                        for (std::size_t c = 0; c < elems_per_lane; ++c) {
                            acc[c] = sycl::fma(pvs, static_cast<float>(vvec[c]), acc[c] * alpha);
                        }
                    }
                };

                const std::size_t row_blocks = visible / qsa_block_tokens;
                const std::size_t row_count = selected_stride
                    ? std::min(row_blocks, qsa_max_blocks) : selected_count;
                const std::size_t row_tail_start = selected_stride
                    ? (row_blocks * qsa_block_tokens) : tail_start;
                const std::uint32_t* row_sel = selected_stride
                    ? (selected_blocks + row * selected_stride) : selected_blocks;
                for (std::size_t b = 0; b < row_count; ++b) {
                    const std::size_t base = static_cast<std::size_t>(row_sel[b]) * qsa_block_tokens;
                    for (std::size_t t = 0; t < qsa_block_tokens; ++t) attend_token(base + t);
                }
                for (std::size_t t = row_tail_start; t < visible; ++t) attend_token(t);

                const float inv_sum = row_sum > 0.0f ? (1.0f / row_sum) : 0.0f;
                const auto out_base = (row * qsa_q_heads + head) * qsa_head_dim + d_base;
                #pragma unroll
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    const float out_v = acc[c] * inv_sum * sigmoid(g_ptr[d_base + c]);
                    if (output) output[out_base + c] = out_v;
                    if (bf_output) bf_output[out_base + c] = xmx::Activation(out_v);
                }
            });
    });
}

sycl::event ple_fuse(sycl::queue& queue, std::size_t rows, float* streams,
                     float* ple_key_proj, const float* ple_val_proj,
                     const float* ple_conv_w, const float* norm_conv,
                     const float* norm_key, const float* norm_query,
                     float* ple_history, float* conv_scratch, const Events& deps) {
    // Stage 1: Qwen4ExpTextPLELayer per-stream grouped zero-centered RMSNorms (norm_key, norm_query, norm_conv)
    // and scalar signed-sqrt sigmoid gate per stream:
    //   key_normed   = RMSNorm_zc(key_proj(E), norm_key)        [rows, 4, 2048]
    //   query_normed = RMSNorm_zc(streams, norm_query)          [rows, 4, 2048]
    //   raw          = dot(key_normed, query_normed) / sqrt(H)  [rows, 4]
    //   gate         = sign(raw) * sqrt(max(|raw|, 1e-6))
    //   gated_value  = sigmoid(gate) * value_proj(E)            -> stored in ple_key_proj
    //   conv_in      = RMSNorm_zc(gated_value, norm_conv)       -> stored in conv_scratch
    const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(hidden));
    constexpr std::size_t elems_per_lane = hidden / wg_width; // 2048 / 128 = 16
    auto gated_done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>(rows * hc_streams * wg_width, wg_width),
            [=](sycl::nd_item<1> item) {
                const auto gid = item.get_group_linear_id();
                const auto row = gid / hc_streams;
                const auto s = gid % hc_streams;
                const auto lane = item.get_local_linear_id();
                const auto group = item.get_group();
                const auto base = row * ple_width + s * hidden;
                const auto w_base = s * hidden;
                const auto v_base = row * hidden;

                float k_reg[elems_per_lane];
                float q_reg[elems_per_lane];
                float k_sum2 = 0.0f;
                float q_sum2 = 0.0f;
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    const auto j = lane + c * wg_width;
                    const float kv = ple_key_proj[base + j];
                    const float qv = streams[base + j];
                    k_reg[c] = kv;
                    q_reg[c] = qv;
                    k_sum2 = sycl::fma(kv, kv, k_sum2);
                    q_sum2 = sycl::fma(qv, qv, q_sum2);
                }
                const float k_inv = sycl::rsqrt(
                    sycl::reduce_over_group(group, k_sum2, sycl::plus<float>()) / static_cast<float>(hidden) + rms_eps);
                const float q_inv = sycl::rsqrt(
                    sycl::reduce_over_group(group, q_sum2, sycl::plus<float>()) / static_cast<float>(hidden) + rms_eps);

                float dot = 0.0f;
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    const auto j = lane + c * wg_width;
                    const float kn = k_reg[c] * k_inv * (1.0f + norm_key[w_base + j]);
                    const float qn = q_reg[c] * q_inv * (1.0f + norm_query[w_base + j]);
                    dot = sycl::fma(kn, qn, dot);
                }
                const float raw_gate = sycl::reduce_over_group(group, dot, sycl::plus<float>()) * inv_sqrt_h;
                const float sign = raw_gate > 0.0f ? 1.0f : (raw_gate < 0.0f ? -1.0f : 0.0f);
                const float gate = sigmoid(sign * sycl::sqrt(sycl::fmax(sycl::fabs(raw_gate), 1e-6f)));

                float gv_reg[elems_per_lane];
                float gv_sum2 = 0.0f;
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    const auto j = lane + c * wg_width;
                    const float gv = gate * ple_val_proj[v_base + j];
                    gv_reg[c] = gv;
                    ple_key_proj[base + j] = gv;
                    gv_sum2 = sycl::fma(gv, gv, gv_sum2);
                }
                const float gv_inv = sycl::rsqrt(
                    sycl::reduce_over_group(group, gv_sum2, sycl::plus<float>()) / static_cast<float>(hidden) + rms_eps);
                for (std::size_t c = 0; c < elems_per_lane; ++c) {
                    const auto j = lane + c * wg_width;
                    conv_scratch[base + j] = gv_reg[c] * gv_inv * (1.0f + norm_conv[w_base + j]);
                }
            });
    });

    // Stage 2: Causal dilated depthwise Conv1d (kernel_size=4, dilation=3, state_len=9) + SiLU + residual add:
    //   streams += gated_value + silu(conv1d(norm_conv(gated_value)))
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(gated_done);
        handler.parallel_for(sycl::nd_range<1>(ple_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto ch = item.get_global_linear_id();
            const float* w = ple_conv_w + ch * ple_conv_taps;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            float* hist = ple_history + ch;
            float h[ple_conv_state_len];
            for (std::size_t k = 0; k < ple_conv_state_len; ++k) {
                h[k] = hist[k * ple_width];
            }
            for (std::size_t r = 0; r < rows; ++r) {
                const auto off = r * ple_width + ch;
                const float x = conv_scratch[off];
                const float conv_v = sycl::fma(
                    h[0], w0,
                    sycl::fma(h[ple_conv_dilation], w1,
                              sycl::fma(h[2 * ple_conv_dilation], w2, x * w3)));
                for (std::size_t k = 0; k + 1 < ple_conv_state_len; ++k) {
                    h[k] = h[k + 1];
                }
                h[ple_conv_state_len - 1] = x;
                streams[off] += ple_key_proj[off] + silu(conv_v);
            }
            for (std::size_t k = 0; k < ple_conv_state_len; ++k) {
                hist[k * ple_width] = h[k];
            }
        });
    });
}

sycl::event router_logits(sycl::queue& queue, std::size_t tokens, std::size_t input_width,
                          const float* input, const float* weights, float* logits, const Events& deps,
                          const float* shared_gate_w, float* shared_gate_out) {
    const auto total = checked_mul(tokens, expert_count);
    checked_mul(tokens, input_width);
    checked_mul(expert_count, input_width);
    if (tokens >= 16 && input_width % 32 == 0) {
        // Double-buffered Battlemage Xe2 ESIMD XMX BF16 DPAS router (K_STEP=32, 128B loads, 2x fewer barriers):
        // 4x4 WG (64 tokens x 64 experts, MR=2) -> 2x B reuse, 1 barrier per 32 K.
        constexpr int M_DPAS = 8, MR = 2, WG_M = 4, WG_N = 4, K_UNROLL = 2;
        constexpr int m_block = MR * M_DPAS;     // 16 tokens/thread
        constexpr int wg_rows = WG_M * m_block;  // 64 tokens/wg
        constexpr int wg_ntiles = WG_N;          // 4 N-tiles (64 experts)/wg
        constexpr int wg_cols = wg_ntiles * 16;  // 64 experts/wg
        constexpr std::uint32_t a_step_bytes = wg_rows * 16u * sizeof(xmx::Activation);  // 2048 B
        constexpr std::uint32_t b_step_bytes = wg_ntiles * 128u * sizeof(std::uint32_t); // 2048 B
        constexpr std::uint32_t a_slm_bytes = K_UNROLL * a_step_bytes;                   // 4096 B
        constexpr std::uint32_t b_slm_bytes = K_UNROLL * b_step_bytes;                   // 4096 B
        constexpr std::uint32_t buf_stride = a_slm_bytes + b_slm_bytes;                  // 8192 B
        const auto m_wgs = (tokens + wg_rows - 1) / wg_rows;
        const auto n_wgs = expert_count / wg_cols; // 256 / 64 = 4
        const auto k_blks = input_width / (16 * K_UNROLL);
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({m_wgs * WG_M, n_wgs * WG_N}, {WG_M, WG_N}),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    es::slm_init<2u * buf_stride>();
                    const auto tm = item.get_local_id(0);
                    const auto tn = item.get_local_id(1);
                    const auto tid = tm * WG_N + tn;
                    const auto row_wg = item.get_group(0) * wg_rows;
                    const auto col_wg = item.get_group(1) * wg_cols;
                    const auto row = row_wg + tm * m_block;
                    const bool active_row = row < tokens;
                    const bool has_hi = row + M_DPAS < tokens;

                    es::simd<float, M_DPAS * 16> acc0(0.0f);
                    es::simd<float, M_DPAS * 16> acc1(0.0f);
                    const es::simd<std::uint32_t, 8> kp_idx(0, 1);

                    auto load_store = [&](std::size_t k, std::uint32_t buf_base) SYCL_ESIMD_FUNCTION {
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const auto lr = tid * 4 + ar;
                            const auto gr = row_wg + lr;
                            es::simd<xmx::Activation, 32> av(xmx::Activation(0.0f));
                            if (gr < tokens) {
                                es::simd<float, 32> vf = es::block_load<float, 32>(input + gr * input_width + k);
                                av = vf;
                            }
                            es::slm_block_store<xmx::Activation, 16>(
                                buf_base + static_cast<std::uint32_t>(lr * 32u),
                                av.template select<16, 1>(0).read());
                            es::slm_block_store<xmx::Activation, 16>(
                                buf_base + a_step_bytes + static_cast<std::uint32_t>(lr * 32u),
                                av.template select<16, 1>(16).read());
                        }
                        #pragma unroll
                        for (int er = 0; er < 4; ++er) {
                            const auto lc = tid * 4 + er;
                            const auto gc = col_wg + lc;
                            es::simd<float, 32> vf = es::block_load<float, 32>(weights + gc * input_width + k);
                            es::simd<xmx::Activation, 32> vb = vf;
                            auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                            const std::uint32_t nt = static_cast<std::uint32_t>(lc / 16);
                            const std::uint32_t nl = static_cast<std::uint32_t>(lc % 16);
                            const std::uint32_t base_b0 = buf_base + a_slm_bytes + (nt * 128u + nl) * 4u;
                            es::slm_scatter<std::uint32_t, 8>(base_b0 + kp_idx * 64u, pairs.template select<8, 1>(0).read());
                            es::slm_scatter<std::uint32_t, 8>(base_b0 + b_step_bytes + kp_idx * 64u, pairs.template select<8, 1>(8).read());
                        }
                    };

                    load_store(0, 0u);
                    es::barrier();

                    for (std::size_t kb = 0; kb < k_blks; ++kb) {
                        const std::uint32_t cur_base = static_cast<std::uint32_t>(kb & 1u) * buf_stride;
                        const std::uint32_t next_base = static_cast<std::uint32_t>((kb + 1u) & 1u) * buf_stride;
                        if (active_row) {
                            #pragma unroll
                            for (int ku = 0; ku < K_UNROLL; ++ku) {
                                const std::uint32_t a_off = cur_base + static_cast<std::uint32_t>(ku) * a_step_bytes;
                                const std::uint32_t b_off = cur_base + a_slm_bytes + static_cast<std::uint32_t>(ku) * b_step_bytes +
                                                            static_cast<std::uint32_t>(tn * 512u);
                                auto a0 = es::slm_block_load<xmx::Activation, M_DPAS * 16>(
                                    a_off + static_cast<std::uint32_t>((tm * m_block) * 32u));
                                es::simd<std::uint32_t, 128> bu;
                                bu.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(b_off);
                                bu.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(b_off + 256u);
                                auto bw = bu.template bit_cast_view<xmx::Activation>().read();
                                acc0 = es::xmx::dpas<8, M_DPAS, float, float, xmx::Activation, xmx::Activation,
                                                     es::xmx::dpas_argument_type::bf16,
                                                     es::xmx::dpas_argument_type::bf16>(acc0, bw, a0);
                                if (has_hi) {
                                    auto a1 = es::slm_block_load<xmx::Activation, M_DPAS * 16>(
                                        a_off + static_cast<std::uint32_t>((tm * m_block + M_DPAS) * 32u));
                                    acc1 = es::xmx::dpas<8, M_DPAS, float, float, xmx::Activation, xmx::Activation,
                                                         es::xmx::dpas_argument_type::bf16,
                                                         es::xmx::dpas_argument_type::bf16>(acc1, bw, a1);
                                }
                            }
                        }
                        if (kb + 1 < k_blks) {
                            load_store((kb + 1) * (16 * K_UNROLL), next_base);
                            es::barrier();
                        }
                    }

                    if (!active_row) return;
                    #pragma unroll
                    for (int r = 0; r < M_DPAS; ++r) {
                        if (row + r < tokens) {
                            es::simd<float, 16> val = acc0.template select<16, 1>(r * 16).read();
                            es::block_store<float, 16>(
                                logits + (row + r) * expert_count + col_wg + tn * 16, val);
                        }
                    }
                    if (has_hi) {
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (row + M_DPAS + r < tokens) {
                                es::simd<float, 16> val = acc1.template select<16, 1>(r * 16).read();
                                es::block_store<float, 16>(
                                    logits + (row + M_DPAS + r) * expert_count + col_wg + tn * 16, val);
                            }
                        }
                    }
                });
        });
    }
    if (tokens >= 1 && tokens <= 6 && input_width % 64 == 0) {
        // ESIMD 256-byte LSC block-load FP32 router GEMV (+ optional fused shared_gate_dot) for Decode/MTP (rows=1..6):
        // 256 (+1) WGs x KS=8 K-split threads.
        constexpr std::size_t KS = 8;
        const std::size_t k_chunks = input_width / 64;
        const bool fuse_sg = (shared_gate_w != nullptr && shared_gate_out != nullptr);
        const std::size_t n_wgs = expert_count + (fuse_sg ? 1u : 0u);
        auto run_esimd = [&]<std::size_t R>() {
            constexpr std::size_t r_pad = (R <= 4u) ? 4u : 8u;
            return queue.submit([&](sycl::handler& handler) {
                handler.depends_on(deps);
                handler.parallel_for(
                    sycl::nd_range<2>({n_wgs, KS}, {1, KS}),
                    [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                        es::slm_init<static_cast<std::uint32_t>(KS * r_pad * sizeof(float))>();
                        const std::size_t e = item.get_group(0);
                        const std::size_t ks = item.get_local_id(1);
                        const float* w_row = (e < expert_count) ? (weights + e * input_width) : shared_gate_w;

                        es::simd<float, 64> acc[R];
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) acc[r] = 0.0f;

                        for (std::size_t ch = ks; ch < k_chunks; ch += KS) {
                            auto wv = es::block_load<float, 64>(w_row + ch * 64u);
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                auto xv = es::block_load<float, 64>(input + r * input_width + ch * 64u);
                                acc[r] += xv * wv;
                            }
                        }

                        es::simd<float, r_pad> partial(0.0f);
                        #pragma unroll
                        for (std::size_t r = 0; r < R; ++r) {
                            es::simd<float, 32> s32 = acc[r].template select<32, 1>(0).read() + acc[r].template select<32, 1>(32).read();
                            es::simd<float, 16> s16 = s32.template select<16, 1>(0).read() + s32.template select<16, 1>(16).read();
                            es::simd<float, 8>  s8  = s16.template select<8, 1>(0).read() + s16.template select<8, 1>(8).read();
                            es::simd<float, 4>  s4  = s8.template select<4, 1>(0).read() + s8.template select<4, 1>(4).read();
                            partial[r] = (s4[0] + s4[1]) + (s4[2] + s4[3]);
                        }
                        es::slm_block_store<float, r_pad>(static_cast<std::uint32_t>(ks * r_pad * 4u), partial);
                        es::barrier();

                        if (ks == 0) {
                            es::simd<float, r_pad> sum = partial;
                            #pragma unroll
                            for (std::size_t s = 1; s < KS; ++s) {
                                sum += es::slm_block_load<float, r_pad>(static_cast<std::uint32_t>(s * r_pad * 4u));
                            }
                            if (e < expert_count) {
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    logits[r * expert_count + e] = sum[r];
                                }
                            } else {
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    shared_gate_out[r] = sum[r];
                                }
                            }
                        }
                    });
            });
        };
        if (tokens == 1) return run_esimd.template operator()<1>();
        if (tokens == 2) return run_esimd.template operator()<2>();
        if (tokens == 3) return run_esimd.template operator()<3>();
        if (tokens == 4) return run_esimd.template operator()<4>();
        if (tokens == 5) return run_esimd.template operator()<5>();
        return run_esimd.template operator()<6>();
    }
    if (input_width % 4 == 0) {
        const auto width4 = input_width / 4;
        if (tokens >= 2 && tokens <= 4) {
            auto run_multi = [&]<std::size_t R>() {
                const auto work = checked_mul(expert_count, sg_width);
                return queue.submit([&](sycl::handler& handler) {
                    handler.depends_on(deps);
                    handler.parallel_for(sycl::nd_range<1>(work, wg_width),
                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                            const auto sg = item.get_sub_group();
                            const auto e = item.get_global_linear_id() / sg_width;
                            const auto* w4 = reinterpret_cast<const sycl::float4*>(weights + e * input_width);
                            sycl::float4 dot4[R];
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) dot4[r] = sycl::float4(0.0f);
                            for (std::size_t k = sg.get_local_linear_id(); k < width4; k += sg_width) {
                                const sycl::float4 wv = w4[k];
                                #pragma unroll
                                for (std::size_t r = 0; r < R; ++r) {
                                    const auto* x4 = reinterpret_cast<const sycl::float4*>(input + r * input_width);
                                    dot4[r] = sycl::fma(x4[k], wv, dot4[r]);
                                }
                            }
                            #pragma unroll
                            for (std::size_t r = 0; r < R; ++r) {
                                const float dot = dot4[r].x() + dot4[r].y() + dot4[r].z() + dot4[r].w();
                                const float val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                                if (sg.leader()) logits[r * expert_count + e] = val;
                            }
                        });
                });
            };
            if (tokens == 2) return run_multi.template operator()<2>();
            if (tokens == 3) return run_multi.template operator()<3>();
            return run_multi.template operator()<4>();
        }
        const auto work = checked_mul(total, sg_width);
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::nd_range<1>(work, wg_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto sg = item.get_sub_group();
                    const auto row = item.get_global_linear_id() / sg_width;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(input + (row / expert_count) * input_width);
                    const auto* w4 = reinterpret_cast<const sycl::float4*>(weights + (row % expert_count) * input_width);
                    sycl::float4 dot4(0.0f);
                    for (std::size_t k = sg.get_local_linear_id(); k < width4; k += sg_width) {
                        dot4 = sycl::fma(x4[k], w4[k], dot4);
                    }
                    const float dot = dot4.x() + dot4.y() + dot4.z() + dot4.w();
                    const float val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (sg.leader()) logits[row] = val;
                });
        });
    }
    const auto work = checked_mul(total, sg_width);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(work, wg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto sg = item.get_sub_group();
                const auto row = item.get_global_linear_id() / sg_width;
                const auto* x = input + (row / expert_count) * input_width;
                const auto* w = weights + (row % expert_count) * input_width;
                float dot = 0.0f;
                for (std::size_t k = sg.get_local_linear_id(); k < input_width; k += sg_width) {
                    dot = sycl::fma(x[k], w[k], dot);
                }
                const float val = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (sg.leader()) logits[row] = val;
            });
    });
}

sycl::event select_experts(sycl::queue& queue, std::size_t tokens, const float* logits,
                           Selection* selection, const Events& deps) {
    static_assert(expert_count % sg_width == 0);
    constexpr std::size_t elems_per_lane = expert_count / sg_width; // 16 experts/lane in GRF registers
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>(tokens * sg_width, sg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto t = item.get_group_linear_id();
                const auto sg = item.get_sub_group();
                const auto lane = sg.get_local_linear_id();
                const float* in = logits + t * expert_count;

                float v[elems_per_lane];
                float lane_max = neg_inf;
                #pragma unroll
                for (std::size_t i = 0; i < elems_per_lane; ++i) {
                    const float x = in[i * sg_width + lane];
                    v[i] = x;
                    lane_max = sycl::fmax(lane_max, x);
                }
                const float max_v = sycl::reduce_over_group(sg, lane_max, sycl::maximum<float>());

                float lane_sum = 0.0f;
                #pragma unroll
                for (std::size_t i = 0; i < elems_per_lane; ++i) {
                    const float p = sycl::exp(v[i] - max_v);
                    v[i] = p;
                    lane_sum += p;
                }
                const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
                const float inv_sum = 1.0f / sum;
                #pragma unroll
                for (std::size_t i = 0; i < elems_per_lane; ++i) {
                    v[i] *= inv_sum;
                }

                Selection out{};
                float norm = 0.0f;
                for (std::size_t r = 0; r < routes; ++r) {
                    float best_v = neg_inf;
                    std::uint32_t best_e = static_cast<std::uint32_t>(expert_count);
                    #pragma unroll
                    for (std::size_t i = 0; i < elems_per_lane; ++i) {
                        const std::uint32_t e = static_cast<std::uint32_t>(i * sg_width + lane);
                        if (v[i] > best_v) {
                            best_v = v[i];
                            best_e = e;
                        }
                    }
                    const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                    const std::uint32_t cand = (best_v == sg_max) ? best_e : static_cast<std::uint32_t>(expert_count);
                    const std::uint32_t pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                    if ((pick % sg_width) == lane) {
                        v[pick / sg_width] = neg_inf;
                    }
                    if (lane == 0) {
                        out.id[r] = pick;
                        out.weight[r] = sg_max;
                        norm += sg_max;
                    }
                }
                if (lane == 0) {
                    const float inv_norm = 1.0f / (norm + 1e-20f);
                    for (auto& w : out.weight) w *= inv_norm;
                    selection[t] = out;
                }
            });
    });
}

sycl::event shared_gate_dot(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const float* input, const float* gate_w, float* out_logits,
                            const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(tokens * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto t = item.get_group_linear_id();
            const auto lane = item.get_local_linear_id();
            const float* x = input + t * width;
            float dot = 0.0f;
            for (std::size_t j = lane; j < width; j += wg_width) {
                dot = sycl::fma(x[j], gate_w[j], dot);
            }
            const float sum = sycl::reduce_over_group(item.get_group(), dot, sycl::plus<float>());
            if (lane == 0) out_logits[t] = sum;
        });
    });
}

sycl::event expert_ffn(sycl::queue& queue, Expert expert, std::size_t rows,
                       std::size_t width, std::size_t intermediate, const xmx::Activation* input,
                       ExpertScratch scratch, float* output, const Events& deps,
                       xmx::Dot dot, xmx::IntegerScratch* integer,
                       xmx::IntegerScratch* down_integer, bool input_prepared) {
    if (dot != xmx::Dot::bf16 && integer && down_integer &&
        intermediate % xmx::group_k == 0 && expert.gate.bits == expert.up.bits &&
        expert.gate.bits != xmx::Bits::bf16 && expert.down.bits != xmx::Bits::bf16 &&
        (dot == xmx::Dot::subbyte || (expert.gate.bits == xmx::Bits::i8 && expert.down.bits == xmx::Bits::i8))) {
        Events prep = deps;
        if (!input_prepared) {
            prep = {xmx::prepare_integer(queue, rows, width, input, *integer, deps)};
        }
        std::array fjobs{xmx::FusedSwigluJob{expert.gate.packed, expert.up.packed, 0, 0, 0.0f, rows}};
        auto fused = xmx::fused_swiglu_quant_indirect(
            queue, expert.gate.bits, rows, intermediate, width, fjobs, *integer, *down_integer, false, prep);
        std::array djobs{xmx::PreparedJob{expert.down.packed, output, 0, rows}};
        auto done = xmx::multiply_indirect_prepared(
            queue, expert.down.bits, rows, width, intermediate, djobs, *down_integer, {fused}, dot);
        down_integer->busy = done;
        integer->busy = fused;
        return done;
    }

    auto gate = xmx::multiply(queue, expert.gate.bits, rows, intermediate, width, input,
                              expert.gate.packed, scratch.gate, deps, dot, integer);
    auto up = xmx::multiply(queue, expert.up.bits, rows, intermediate, width, input,
                            expert.up.packed, scratch.up, deps, dot, integer);
    auto act = queue.submit([&](sycl::handler& h) {
        h.depends_on({gate, up});
        const float* gp = scratch.gate;
        const float* up_p = scratch.up;
        xmx::Activation* ip = scratch.inner;
        h.parallel_for(sycl::range<1>(rows * intermediate), [=](sycl::id<1> i) {
            ip[i] = xmx::Activation(silu(gp[i]) * up_p[i]);
        });
    });
    return xmx::multiply(queue, expert.down.bits, rows, width, intermediate, scratch.inner,
                         expert.down.packed, output, {act}, dot, integer);
}

sycl::event expert_ffn_batch(sycl::queue& queue, std::span<const ExpertJob> jobs, std::size_t rows,
                             std::size_t width, std::size_t intermediate, const Events& deps,
                             xmx::Dot dot, xmx::IntegerScratch* integer,
                             std::size_t* kernel_submissions,
                             xmx::IntegerScratch* down_integer, bool input_prepared,
                             bool per_job_prepared, MoeProfileEvents* prof_events,
                             const MoeUsmJobs* usm_jobs) {
    constexpr std::array bits{xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8, xmx::Bits::bf16};
    constexpr std::size_t max = xmx::max_jobs;
    const bool use_usm = usm_jobs && usm_jobs->fused_dev && usm_jobs->fused_host &&
                         usm_jobs->down_dev && usm_jobs->down_host && per_job_prepared;
    const std::size_t limit_jobs = use_usm ? usm_jobs->capacity : max;
    if (jobs.empty() || jobs.size() > limit_jobs || !rows || rows > xmx::max_indirect_rows) {
        throw std::invalid_argument("invalid Qwen4 expert batch");
    }
    const bool can_fuse = (dot != xmx::Dot::bf16) && integer && down_integer &&
        (intermediate % xmx::group_k == 0) &&
        std::all_of(jobs.begin(), jobs.end(), [&](const ExpertJob& t) {
            return t.expert.gate.bits == t.expert.up.bits &&
                   t.expert.gate.bits != xmx::Bits::bf16 &&
                   t.expert.down.bits != xmx::Bits::bf16 &&
                   (dot == xmx::Dot::subbyte ||
                    (t.expert.gate.bits == xmx::Bits::i8 && t.expert.down.bits == xmx::Bits::i8));
        });

    if (can_fuse) {
        std::array<std::vector<xmx::FusedSwigluJob>, bits.size()> fused_gu;
        std::array<std::vector<xmx::PreparedJob>, bits.size()> down;
        Events prep = deps;
        if (use_usm) {
            for (std::size_t j = 0; j < jobs.size(); ++j) {
                const auto& t = jobs[j];
                const auto live = t.rows ? t.rows : rows;
                fused_gu[precision_index(t.expert.gate.bits)].push_back(
                    {t.expert.gate.packed, t.expert.up.packed, j, j, 0.0f, live});
                down[precision_index(t.expert.down.bits)].push_back(
                    {t.expert.down.packed, t.output, j, live});
            }
            std::size_t f_off = 0, d_off = 0;
            std::array<std::size_t, bits.size()> f_base{}, d_base{};
            for (unsigned b = 0; b < bits.size(); ++b) {
                f_base[b] = f_off;
                for (const auto& fj : fused_gu[b]) usm_jobs->fused_host[f_off++] = fj;
                d_base[b] = d_off;
                for (const auto& dj : down[b]) usm_jobs->down_host[d_off++] = dj;
            }
            auto f_up = queue.memcpy(usm_jobs->fused_dev, usm_jobs->fused_host,
                                     f_off * sizeof(xmx::FusedSwigluJob));
            auto d_up = queue.memcpy(usm_jobs->down_dev, usm_jobs->down_host,
                                     d_off * sizeof(xmx::PreparedJob));
            Events f_deps = prep;
            f_deps.push_back(f_up);
            Events fused_done;
            for (unsigned b = 0; b < bits.size(); ++b) {
                if (!fused_gu[b].empty()) {
                    auto fe = xmx::fused_swiglu_quant_indirect_dev(
                        queue, bits[b], rows, intermediate, width,
                        usm_jobs->fused_dev + f_base[b], fused_gu[b].size(),
                        *integer, *down_integer, false, f_deps);
                    fused_done.push_back(fe);
                    if (prof_events) prof_events->swiglu.push_back(fe);
                    if (kernel_submissions) ++*kernel_submissions;
                }
            }
            integer->busy = fused_done.size() == 1 ? fused_done.front() : queue.ext_oneapi_submit_barrier(fused_done);
            Events d_deps = fused_done;
            d_deps.push_back(d_up);
            Events done;
            for (unsigned b = 0; b < bits.size(); ++b) {
                if (!down[b].empty()) {
                    auto de = xmx::multiply_indirect_prepared_dev(
                        queue, bits[b], rows, width, intermediate,
                        usm_jobs->down_dev + d_base[b], down[b].size(),
                        *down_integer, d_deps, dot);
                    done.push_back(de);
                    if (prof_events) prof_events->down.push_back(de);
                    if (kernel_submissions) ++*kernel_submissions;
                }
            }
            auto finish = done.size() == 1 ? done.front() : queue.ext_oneapi_submit_barrier(done);
            down_integer->busy = finish;
            return finish;
        }
        std::array<xmx::ActivationSlot, max> slots{};
        std::array<std::size_t, max> job_input_slot{};
        std::size_t slot_count = 0;
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto live = jobs[j].rows ? jobs[j].rows : rows;
            if (per_job_prepared) {
                job_input_slot[j] = j;
            } else if (input_prepared) {
                job_input_slot[j] = 0;
            } else {
                std::size_t s = 0;
                for (; s < slot_count; ++s) {
                    if (slots[s].input == jobs[j].input && slots[s].rows == live) break;
                }
                if (s == slot_count) slots[slot_count++] = {jobs[j].input, live};
                job_input_slot[j] = s;
            }
        }
        if (!input_prepared && !per_job_prepared) {
            auto pe = xmx::prepare_integer_slots(queue, rows, width, std::span(slots).first(slot_count), *integer, deps);
            prep = {pe};
            if (prof_events) prof_events->prep.push_back(pe);
            if (kernel_submissions) ++*kernel_submissions;
        }
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto& t = jobs[j];
            const auto live = t.rows ? t.rows : rows;
            fused_gu[precision_index(t.expert.gate.bits)].push_back(
                {t.expert.gate.packed, t.expert.up.packed, job_input_slot[j], j, 0.0f, live});
            down[precision_index(t.expert.down.bits)].push_back(
                {t.expert.down.packed, t.output, j, live});
        }
        Events fused_done;
        for (unsigned b = 0; b < bits.size(); ++b) {
            if (!fused_gu[b].empty()) {
                auto fe = xmx::fused_swiglu_quant_indirect(
                    queue, bits[b], rows, intermediate, width, fused_gu[b], *integer, *down_integer, false, prep);
                fused_done.push_back(fe);
                if (prof_events) prof_events->swiglu.push_back(fe);
                if (kernel_submissions) ++*kernel_submissions;
            }
        }
        integer->busy = fused_done.size() == 1 ? fused_done.front() : queue.ext_oneapi_submit_barrier(fused_done);
        Events done;
        for (unsigned b = 0; b < bits.size(); ++b) {
            if (!down[b].empty()) {
                auto de = xmx::multiply_indirect_prepared(
                    queue, bits[b], rows, width, intermediate, down[b], *down_integer, fused_done, dot);
                done.push_back(de);
                if (prof_events) prof_events->down.push_back(de);
                if (kernel_submissions) ++*kernel_submissions;
            }
        }
        auto finish = done.size() == 1 ? done.front() : queue.ext_oneapi_submit_barrier(done);
        down_integer->busy = finish;
        return finish;
    }

    const auto n = checked_mul(rows, intermediate);
    struct Activate {
        ExpertScratch scratch;
        std::size_t elements;
    };
    std::array<Activate, max> tasks{};
    std::array<std::vector<xmx::Job>, bits.size()> gu, down;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto& t = jobs[j];
        if (!t.scratch.gate || !t.scratch.up || !t.scratch.inner || t.rows > rows) {
            throw std::invalid_argument("invalid Qwen4 unfused expert job");
        }
        const auto live = t.rows ? t.rows : rows;
        tasks[j] = {t.scratch, live * intermediate};
        gu[precision_index(t.expert.gate.bits)].push_back({t.input, t.expert.gate.packed, t.scratch.gate, live});
        gu[precision_index(t.expert.up.bits)].push_back({t.input, t.expert.up.packed, t.scratch.up, live});
        down[precision_index(t.expert.down.bits)].push_back({t.scratch.inner, t.expert.down.packed, t.output, live});
    }
    Events prepared;
    for (unsigned b = 0; b < bits.size(); ++b) {
        for (std::size_t off = 0; off < gu[b].size(); off += xmx::max_jobs) {
            const auto take = std::min(xmx::max_jobs, gu[b].size() - off);
            const auto cur_deps = (integer && !prepared.empty()) ? Events{prepared.back()} : deps;
            prepared.push_back(xmx::multiply_indirect(queue, bits[b], rows, intermediate, width,
                                                      std::span(gu[b]).subspan(off, take), cur_deps, dot, integer));
            if (kernel_submissions) ++*kernel_submissions;
        }
    }
    const auto count = jobs.size();
    const auto activated = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(prepared);
        handler.parallel_for(sycl::range<2>(count, n), [=](sycl::id<2> i) {
            const auto& t = tasks[i[0]];
            const auto j = i[1];
            if (j < t.elements) {
                t.scratch.inner[j] = xmx::Activation(silu(t.scratch.gate[j]) * t.scratch.up[j]);
            }
        });
    });
    if (kernel_submissions) ++*kernel_submissions;
    Events done;
    for (unsigned b = 0; b < bits.size(); ++b) {
        for (std::size_t off = 0; off < down[b].size(); off += xmx::max_jobs) {
            const auto take = std::min(xmx::max_jobs, down[b].size() - off);
            const auto cur_deps = (integer && !done.empty()) ? Events{done.back()} : Events{activated};
            done.push_back(xmx::multiply_indirect(queue, bits[b], rows, width, intermediate,
                                                  std::span(down[b]).subspan(off, take), cur_deps, dot, integer));
            if (kernel_submissions) ++*kernel_submissions;
        }
    }
    return done.size() == 1 ? done.front() : queue.ext_oneapi_submit_barrier(done);
}

sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const Selection* selected, const float* routed,
                            const float* shared, const float* shared_gate_logits,
                            float* output, const Events& deps,
                            const std::uint16_t* route_to_pool) {
    const auto size = checked_mul(tokens, width);
    const bool vec4 = (width % 4 == 0) &&
        (((reinterpret_cast<std::uintptr_t>(routed) |
           reinterpret_cast<std::uintptr_t>(shared) |
           reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0);
    if (vec4 && (width / 4) == 2 * wg_width) {
        const auto vec_width = width / 4; // 512
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({tokens, wg_width}, {1, wg_width}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto token = item.get_global_id(0);
                    const auto c0 = item.get_local_id(1);
                    const auto c1 = c0 + wg_width;
                    const auto base = token * vec_width;
                    const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
                    const auto* r_vec = reinterpret_cast<const sycl::float4*>(routed);
                    const auto* s_vec = reinterpret_cast<const sycl::float4*>(shared);
                    sycl::float4 v0 = s_vec[base + c0] * sg;
                    sycl::float4 v1 = s_vec[base + c1] * sg;
                    const auto w = selected[token].weight;
                    std::size_t r_idx[routes];
                    #pragma unroll
                    for (std::size_t slot = 0; slot < routes; ++slot) {
                        r_idx[slot] = route_to_pool
                            ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                            : (token * routes + slot);
                    }
                    #pragma unroll
                    for (std::size_t slot = 0; slot < routes; ++slot) {
                        const sycl::float4 ws(w[slot]);
                        const std::size_t rbase = r_idx[slot] * vec_width;
                        v0 = sycl::fma(ws, r_vec[rbase + c0], v0);
                        v1 = sycl::fma(ws, r_vec[rbase + c1], v1);
                    }
                    auto* o_vec = reinterpret_cast<sycl::float4*>(output);
                    o_vec[base + c0] = v0;
                    o_vec[base + c1] = v1;
                });
        });
    }
    if (vec4 && (width / 4) % wg_width == 0) {
        const auto vec_width = width / 4;
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({tokens, vec_width}, {1, wg_width}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto token = item.get_global_id(0);
                    const auto col = item.get_global_id(1);
                    const auto i = token * vec_width + col;
                    const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
                    const auto* r_vec = reinterpret_cast<const sycl::float4*>(routed);
                    sycl::float4 value = reinterpret_cast<const sycl::float4*>(shared)[i] * sg;
                    const auto w = selected[token].weight;
                    #pragma unroll
                    for (std::size_t slot = 0; slot < routes; ++slot) {
                        const std::size_t r_idx = route_to_pool
                            ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                            : (token * routes + slot);
                        value = sycl::fma(sycl::float4(w[slot]),
                                          r_vec[r_idx * vec_width + col], value);
                    }
                    reinterpret_cast<sycl::float4*>(output)[i] = value;
                });
        });
    }
    if (vec4) {
        const auto vec_width = width / 4;
        const auto vec_size = tokens * vec_width;
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::range<1>(vec_size), [=](sycl::id<1> idx) {
                const auto i = idx[0];
                const auto token = i / vec_width;
                const auto col = i % vec_width;
                const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
                const auto* r_vec = reinterpret_cast<const sycl::float4*>(routed);
                sycl::float4 value = reinterpret_cast<const sycl::float4*>(shared)[i] * sg;
                const auto w = selected[token].weight;
                #pragma unroll
                for (std::size_t slot = 0; slot < routes; ++slot) {
                    const std::size_t r_idx = route_to_pool
                        ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                        : (token * routes + slot);
                    value = sycl::fma(sycl::float4(w[slot]),
                                      r_vec[r_idx * vec_width + col], value);
                }
                reinterpret_cast<sycl::float4*>(output)[i] = value;
            });
        });
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(size), [=](sycl::id<1> idx) {
            const auto i = idx[0];
            const auto token = i / width;
            const auto col = i % width;
            const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
            float value = shared[i] * sg;
            for (std::size_t slot = 0; slot < routes; ++slot) {
                const std::size_t r_idx = route_to_pool
                    ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                    : (token * routes + slot);
                value = sycl::fma(selected[token].weight[slot],
                                  routed[r_idx * width + col], value);
            }
            output[i] = value;
        });
    });
}

sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const Selection* selected, const xmx::Activation* routed,
                            const float* shared, const float* shared_gate_logits,
                            float* output, const Events& deps,
                            const std::uint16_t* route_to_pool) {
    const auto vec_width = width / 4;
    if (width % 4 == 0 && vec_width % wg_width == 0) {
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({tokens, vec_width}, {1, wg_width}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto token = item.get_global_id(0);
                    const auto col = item.get_global_id(1);
                    const auto i = token * vec_width + col;
                    const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
                    const auto* r_u16 = reinterpret_cast<const sycl::vec<std::uint16_t, 4>*>(routed);
                    sycl::float4 value = reinterpret_cast<const sycl::float4*>(shared)[i] * sg;
                    const auto w = selected[token].weight;
                    #pragma unroll
                    for (std::size_t slot = 0; slot < routes; ++slot) {
                        const std::size_t r_idx = route_to_pool
                            ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                            : (token * routes + slot);
                        const auto b4 = r_u16[r_idx * vec_width + col];
                        sycl::float4 rv(
                            sycl::bit_cast<float>(static_cast<std::uint32_t>(b4[0]) << 16),
                            sycl::bit_cast<float>(static_cast<std::uint32_t>(b4[1]) << 16),
                            sycl::bit_cast<float>(static_cast<std::uint32_t>(b4[2]) << 16),
                            sycl::bit_cast<float>(static_cast<std::uint32_t>(b4[3]) << 16));
                        value = sycl::fma(sycl::float4(w[slot]), rv, value);
                    }
                    reinterpret_cast<sycl::float4*>(output)[i] = value;
                });
        });
    }
    const auto size = checked_mul(tokens, width);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(size), [=](sycl::id<1> idx) {
            const auto i = idx[0];
            const auto token = i / width;
            const auto col = i % width;
            const float sg = shared_gate_logits ? sigmoid(shared_gate_logits[token]) : 1.0f;
            float value = shared[i] * sg;
            for (std::size_t slot = 0; slot < routes; ++slot) {
                const std::size_t r_idx = route_to_pool
                    ? static_cast<std::size_t>(route_to_pool[token * routes + slot])
                    : (token * routes + slot);
                value = sycl::fma(selected[token].weight[slot],
                                  static_cast<float>(routed[r_idx * width + col]), value);
            }
            output[i] = value;
        });
    });
}

} // namespace maya::qwen4
