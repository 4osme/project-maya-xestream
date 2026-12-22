#include "muse_ops.hpp"

#include <cmath>
#include <limits>
#include <stdexcept>

namespace maya::muse {

namespace {
constexpr std::size_t kNormWg = 256;
constexpr std::size_t kAttnWg = 128; // matches head_dim = 128
constexpr float kInvSqrt128 = 0.08838834764831845f; // 1 / sqrt(128)

// In-SLM 128-point normalized FWHT for 128 threads (`[[sycl::reqd_sub_group_size(16)]]`).
// Uses register subgroup XOR shuffles for stages 1,2,4,8 (0 barriers) and ping-pong SLM for stages 16,32,64 (4 barriers total).
template <typename Group, typename SubGroup, typename Acc>
inline float fwht128_step(Group g, SubGroup sg, std::size_t tid, float v, Acc& blk_a, Acc& blk_b) {
    // Stages 1, 2, 4, 8 within 16-lane subgroup
    #pragma unroll
    for (unsigned s = 1u; s < 16u; s <<= 1u) {
        const float pv = sycl::permute_group_by_xor(sg, v, s);
        v = ((tid & s) == 0u) ? (v + pv) : (pv - v);
    }
    blk_a[tid] = v;
    sycl::group_barrier(g);
    // Stage 16: blk_a -> blk_b
    {
        const float a = blk_a[tid];
        const float b = blk_a[tid ^ 16u];
        blk_b[tid] = ((tid & 16u) == 0u) ? (a + b) : (b - a);
    }
    sycl::group_barrier(g);
    // Stage 32: blk_b -> blk_a
    {
        const float a = blk_b[tid];
        const float b = blk_b[tid ^ 32u];
        blk_a[tid] = ((tid & 32u) == 0u) ? (a + b) : (b - a);
    }
    sycl::group_barrier(g);
    // Stage 64: blk_a -> register (no trailing write/barrier needed)
    {
        const float a = blk_a[tid];
        const float b = blk_a[tid ^ 64u];
        v = ((tid & 64u) == 0u) ? (a + b) : (b - a);
    }
    sycl::group_barrier(g);
    return v * kInvSqrt128;
}
} // namespace

sycl::event rmsnorm_noweight_inplace(sycl::queue& queue, std::size_t rows, std::size_t width,
                                     float* x, float eps,
                                     const std::vector<sycl::event>& deps) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::nd_range<1>{rows * kNormWg, kNormWg},
            [=](sycl::nd_item<1> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                float* ptr = x + row * width;
                float sum = 0.0f;
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    const float v = ptr[i];
                    sum += v * v;
                }
                sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum / static_cast<float>(width) + eps);
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    ptr[i] *= inv;
                }
            });
    });
}

sycl::event rmsnorm_to_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                            const float* x, const float* w, xmx::Activation* out_bf,
                            float eps, bool unit_offset,
                            const std::vector<sycl::event>& deps) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::nd_range<1>{rows * kNormWg, kNormWg},
            [=](sycl::nd_item<1> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                const float* src = x + row * width;
                xmx::Activation* dst = out_bf + row * width;
                float sum = 0.0f;
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    const float v = src[i];
                    sum += v * v;
                }
                sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum / static_cast<float>(width) + eps);
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    const float scale = unit_offset ? (1.0f + w[i]) : w[i];
                    dst[i] = xmx::Activation{src[i] * inv * scale};
                }
            });
    });
}

sycl::event rmsnorm_residual_add(sycl::queue& queue, std::size_t rows, std::size_t width,
                                 float* residual, const float* branch, const float* w,
                                 float eps,
                                 const std::vector<sycl::event>& deps) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::nd_range<1>{rows * kNormWg, kNormWg},
            [=](sycl::nd_item<1> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                float* res = residual + row * width;
                const float* br = branch + row * width;
                float sum = 0.0f;
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    const float v = br[i];
                    sum += v * v;
                }
                sum = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum / static_cast<float>(width) + eps);
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    res[i] += br[i] * inv * (1.0f + w[i]);
                }
            });
    });
}

sycl::event quantize_per_token_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                                    const xmx::Activation* src_bf,
                                    std::int8_t* out_q, float* out_scale,
                                    const std::vector<sycl::event>& deps) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::nd_range<1>{rows * kNormWg, kNormWg},
            [=](sycl::nd_item<1> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                const xmx::Activation* src = src_bf + row * width;
                std::int8_t* dst = out_q + row * width;
                float local_max = 0.0f;
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    local_max = sycl::fmax(local_max, sycl::fabs(static_cast<float>(src[i])));
                }
                const float row_max = sycl::reduce_over_group(item.get_group(), local_max, sycl::maximum<float>{});
                const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
                const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                if (lid == 0) {
                    out_scale[row] = scale;
                }
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    const float qf = sycl::rint(static_cast<float>(src[i]) * inv_scale);
                    const float clamped = sycl::fmin(sycl::fmax(qf, -127.0f), 127.0f);
                    dst[i] = static_cast<std::int8_t>(clamped);
                }
            });
    });
}

sycl::event rmsnorm_fwht128_quant_i8(sycl::queue& queue, std::size_t rows, std::size_t width,
                                     const float* x, const float* w,
                                     std::int8_t* out_q, float* out_scale,
                                     float eps, bool unit_offset, bool do_hadamard,
                                     const std::vector<sycl::event>& deps) {
    if (width % hadamard_block != 0 || width > hidden_size) {
        throw std::invalid_argument("rmsnorm_fwht128_quant_i8: unsupported width");
    }
    const std::size_t n_blocks = width / hadamard_block;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<xmx::Activation, 1> row_smem(sycl::range<1>{width}, h);
        sycl::local_accessor<float, 1> blk_a(sycl::range<1>{hadamard_block}, h);
        sycl::local_accessor<float, 1> blk_b(sycl::range<1>{hadamard_block}, h);
        h.parallel_for(
            sycl::nd_range<1>{rows * hadamard_block, hadamard_block},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group(0);
                const std::size_t tid = item.get_local_id(0);
                const auto g = item.get_group();
                const auto sg = item.get_sub_group();
                const float* src = x + row * width;
                std::int8_t* dst = out_q + row * width;

                float sum = 0.0f;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const float v = src[b * hadamard_block + tid];
                    sum += v * v;
                }
                sum = sycl::reduce_over_group(g, sum, sycl::plus<float>{});
                const float inv = sycl::rsqrt(sum / static_cast<float>(width) + eps);

                float local_max = 0.0f;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const std::size_t idx = b * hadamard_block + tid;
                    const float sc = unit_offset ? (1.0f + w[idx]) : w[idx];
                    // Match BF16 rounding of rmsnorm_to_bf16 before FWHT
                    float v = static_cast<float>(xmx::Activation{src[idx] * inv * sc});
                    if (do_hadamard) {
                        v = fwht128_step(g, sg, tid, v, blk_a, blk_b);
                    }
                    const xmx::Activation vb{v};
                    row_smem[idx] = vb;
                    local_max = sycl::fmax(local_max, sycl::fabs(static_cast<float>(vb)));
                }
                const float row_max = sycl::reduce_over_group(g, local_max, sycl::maximum<float>{});
                const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
                const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                if (tid == 0) out_scale[row] = scale;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const std::size_t idx = b * hadamard_block + tid;
                    const float qf = sycl::rint(static_cast<float>(row_smem[idx]) * inv_scale);
                    dst[idx] = static_cast<std::int8_t>(sycl::fmin(sycl::fmax(qf, -127.0f), 127.0f));
                }
            });
    });
}

template <typename SrcT>
sycl::event fwht128_quant_i8_impl(sycl::queue& queue, std::size_t rows, std::size_t width,
                                  const SrcT* src_all,
                                  std::int8_t* out_q, float* out_scale, bool do_hadamard,
                                  const std::vector<sycl::event>& deps) {
    if (width % hadamard_block != 0 || width > hidden_size) {
        throw std::invalid_argument("fwht128_quant_i8: unsupported width");
    }
    const std::size_t n_blocks = width / hadamard_block;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<xmx::Activation, 1> row_smem(sycl::range<1>{width}, h);
        sycl::local_accessor<float, 1> blk_a(sycl::range<1>{hadamard_block}, h);
        sycl::local_accessor<float, 1> blk_b(sycl::range<1>{hadamard_block}, h);
        h.parallel_for(
            sycl::nd_range<1>{rows * hadamard_block, hadamard_block},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t row = item.get_group(0);
                const std::size_t tid = item.get_local_id(0);
                const auto g = item.get_group();
                const auto sg = item.get_sub_group();
                const SrcT* src = src_all + row * width;
                std::int8_t* dst = out_q + row * width;

                float local_max = 0.0f;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const std::size_t idx = b * hadamard_block + tid;
                    float v = static_cast<float>(src[idx]);
                    if (do_hadamard) {
                        v = fwht128_step(g, sg, tid, v, blk_a, blk_b);
                    }
                    const xmx::Activation vb{v};
                    row_smem[idx] = vb;
                    local_max = sycl::fmax(local_max, sycl::fabs(static_cast<float>(vb)));
                }
                const float row_max = sycl::reduce_over_group(g, local_max, sycl::maximum<float>{});
                const float scale = (row_max > 0.0f) ? (row_max / 127.0f) : 1.0f;
                const float inv_scale = (row_max > 0.0f) ? (127.0f / row_max) : 0.0f;
                if (tid == 0) out_scale[row] = scale;
                for (std::size_t b = 0; b < n_blocks; ++b) {
                    const std::size_t idx = b * hadamard_block + tid;
                    const float qf = sycl::rint(static_cast<float>(row_smem[idx]) * inv_scale);
                    dst[idx] = static_cast<std::int8_t>(sycl::fmin(sycl::fmax(qf, -127.0f), 127.0f));
                }
            });
    });
}

sycl::event fwht128_quant_i8_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                                  const xmx::Activation* src_bf,
                                  std::int8_t* out_q, float* out_scale, bool do_hadamard,
                                  const std::vector<sycl::event>& deps) {
    return fwht128_quant_i8_impl(queue, rows, width, src_bf, out_q, out_scale, do_hadamard, deps);
}

sycl::event fwht128_quant_i8_f32(sycl::queue& queue, std::size_t rows, std::size_t width,
                                 const float* src_f32,
                                 std::int8_t* out_q, float* out_scale, bool do_hadamard,
                                 const std::vector<sycl::event>& deps) {
    return fwht128_quant_i8_impl(queue, rows, width, src_f32, out_q, out_scale, do_hadamard, deps);
}

sycl::event sum_experts_rmsnorm_residual_add(sycl::queue& queue, std::size_t count,
                                             std::size_t rows, std::size_t width,
                                             float* residual, const float* exp_out,
                                             const float* w, float eps,
                                             const std::vector<sycl::event>& deps) {
    const std::size_t expert_stride = rows * width;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(
            sycl::nd_range<1>{rows * kNormWg, kNormWg},
            [=](sycl::nd_item<1> item) {
                const std::size_t row = item.get_group(0);
                const std::size_t lid = item.get_local_id(0);
                float* res = residual + row * width;
                float ss = 0.0f;
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    float s = 0.0f;
                    const std::size_t off = row * width + i;
                    for (std::size_t e = 0; e < count; ++e) s += exp_out[e * expert_stride + off];
                    ss += s * s;
                }
                ss = sycl::reduce_over_group(item.get_group(), ss, sycl::plus<float>{});
                const float inv = sycl::rsqrt(ss / static_cast<float>(width) + eps);
                for (std::size_t i = lid; i < width; i += kNormWg) {
                    float s = 0.0f;
                    const std::size_t off = row * width + i;
                    for (std::size_t e = 0; e < count; ++e) s += exp_out[e * expert_stride + off];
                    res[i] += s * inv * (1.0f + w[i]);
                }
            });
    });
}

sycl::event qk_norm_rope_kv_write(sycl::queue& queue, std::size_t rows, std::size_t start_pos,
                                  std::size_t cache_slots, bool sliding,
                                  const float* q_in, const float* k_in, const float* v_in,
                                  xmx::Activation* q_out,
                                  xmx::Activation* k_cache, xmx::Activation* v_cache,
                                  const std::vector<sycl::event>& deps) {
    // Launch (rows * (q_heads + kv_heads)) workgroups of size head_dim (128).
    // Group index g = row * (q_heads + kv_heads) + h_idx:
    //   h_idx < q_heads: Q head h_idx
    //   h_idx >= q_heads: KV head (h_idx - q_heads) (handles both K and V)
    constexpr std::size_t total_heads = q_heads + kv_heads;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<float, 1> smem(sycl::range<1>{head_dim}, h);
        h.parallel_for(
            sycl::nd_range<1>{rows * total_heads * head_dim, head_dim},
            [=](sycl::nd_item<1> item) {
                const std::size_t g = item.get_group(0);
                const std::size_t d = item.get_local_id(0);
                const std::size_t row = g / total_heads;
                const std::size_t h_idx = g % total_heads;
                const std::size_t pos = start_pos + row;

                if (h_idx < q_heads) {
                    const float val = q_in[row * q_width + h_idx * head_dim + d];
                    const float ss = sycl::reduce_over_group(item.get_group(), val * val, sycl::plus<float>{});
                    const float inv = sycl::rsqrt(ss / static_cast<float>(head_dim) + rms_norm_eps);
                    // Per glimmer-model.md: bf16(rmsnorm_noweight_fp32(q) * 3.87) before RoPE
                    const float qn = static_cast<float>(xmx::Activation{val * inv * qk_scale_factor});
                    if (sliding) {
                        smem[d] = qn;
                        sycl::group_barrier(item.get_group());
                        const std::size_t half = head_dim / 2;
                        const std::size_t pair = (d < half) ? d : (d - half);
                        const float freq = sycl::pow(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
                        const float angle = static_cast<float>(pos) * freq;
                        const float c = sycl::cos(angle);
                        const float s = sycl::sin(angle);
                        const float x0 = smem[pair];
                        const float x1 = smem[pair + half];
                        const float rot = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                        q_out[row * q_width + h_idx * head_dim + d] = xmx::Activation{rot};
                    } else {
                        q_out[row * q_width + h_idx * head_dim + d] = xmx::Activation{qn};
                    }
                } else {
                    const std::size_t kv = h_idx - q_heads;
                    const std::size_t slot = sliding ? (pos % cache_slots) : pos;
                    const std::size_t cache_idx = (slot * kv_heads + kv) * head_dim + d;

                    const float kval = k_in[row * kv_width + kv * head_dim + d];
                    const float ss = sycl::reduce_over_group(item.get_group(), kval * kval, sycl::plus<float>{});
                    const float inv = sycl::rsqrt(ss / static_cast<float>(head_dim) + rms_norm_eps);
                    const float kn = static_cast<float>(xmx::Activation{kval * inv});
                    if (sliding) {
                        smem[d] = kn;
                        sycl::group_barrier(item.get_group());
                        const std::size_t half = head_dim / 2;
                        const std::size_t pair = (d < half) ? d : (d - half);
                        const float freq = sycl::pow(rope_theta, -2.0f * static_cast<float>(pair) / static_cast<float>(head_dim));
                        const float angle = static_cast<float>(pos) * freq;
                        const float c = sycl::cos(angle);
                        const float s = sycl::sin(angle);
                        const float x0 = smem[pair];
                        const float x1 = smem[pair + half];
                        const float rot = (d < half) ? (x0 * c - x1 * s) : (x1 * c + x0 * s);
                        k_cache[cache_idx] = xmx::Activation{rot};
                    } else {
                        k_cache[cache_idx] = xmx::Activation{kn};
                    }
                    v_cache[cache_idx] = xmx::Activation{v_in[row * kv_width + kv * head_dim + d]};
                }
            });
    });
}

sycl::event gqa_attention_gated(sycl::queue& queue, std::size_t rows, std::size_t start_pos,
                                std::size_t cache_slots, bool sliding,
                                const xmx::Activation* q, const float* gate,
                                const xmx::Activation* k_cache, const xmx::Activation* v_cache,
                                xmx::Activation* out_bf,
                                const std::vector<sycl::event>& deps) {
    constexpr float attn_scale_log2e = 0.08838834764831845f * 1.4426950408889634f; // (1 / sqrt(128)) * log2(e)
    constexpr std::size_t kv_group = q_heads / kv_heads; // 16
    constexpr std::size_t kSg = 16;
    constexpr std::size_t kElems = head_dim / kSg; // 8 elements per lane

    // Flash-Decoding split-KV fast path (rows <= 4):
    // 1 WG of 256 threads (16 subgroups) per (row, q_head) = 512 subgroups for rows=1,
    // saturating all 32 Xe2 cores with 16x occupancy and 16-way parallel KV reduction!
    if (rows <= 4) {
        constexpr std::size_t kSplits = 16;
        constexpr std::size_t kDecWg = kSplits * kSg; // 256
        return queue.submit([&](sycl::handler& h) {
            h.depends_on(deps);
            sycl::local_accessor<float, 1> m_smem(sycl::range<1>{kSplits}, h);
            sycl::local_accessor<float, 1> l_smem(sycl::range<1>{kSplits}, h);
            sycl::local_accessor<float, 1> acc_smem(sycl::range<1>{kSplits * head_dim}, h);
            h.parallel_for(
                sycl::nd_range<1>{rows * q_heads * kDecWg, kDecWg},
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t g_id = item.get_group(0);
                    const std::size_t tid = item.get_local_id(0);
                    const auto g = item.get_group();
                    const auto sg = item.get_sub_group();
                    const std::size_t sg_id = tid / kSg; // 0..15 split index
                    const std::size_t lane = tid % kSg;  // 0..15

                    const std::size_t row = g_id / q_heads;
                    const std::size_t qh = g_id % q_heads;
                    const std::size_t kv = qh / kv_group;
                    const std::size_t pos = start_pos + row;

                    const std::size_t t_end = pos + 1;
                    const std::size_t t_start = (sliding && t_end > sliding_window) ? (t_end - sliding_window) : 0;

                    float q_reg[kElems];
                    float acc[kElems];
                    const std::size_t q_base = row * q_width + qh * head_dim;
                    #pragma unroll
                    for (std::size_t k = 0; k < kElems; ++k) {
                        q_reg[k] = static_cast<float>(q[q_base + k * kSg + lane]);
                        acc[k] = 0.0f;
                    }

                    float m = -1e30f;
                    float l = 0.0f;

                    for (std::size_t t = t_start + sg_id; t < t_end; t += kSplits) {
                        const std::size_t slot = sliding ? (t % cache_slots) : t;
                        const std::size_t c_base = (slot * kv_heads + kv) * head_dim;
                        float dot = 0.0f;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            dot += q_reg[k] * static_cast<float>(k_cache[c_base + k * kSg + lane]);
                        }
                        dot = sycl::reduce_over_group(sg, dot, sycl::plus<float>{});
                        const float score = dot * attn_scale_log2e;

                        const float m_new = sycl::fmax(m, score);
                        const float alpha = (l > 0.0f) ? sycl::native::exp2(m - m_new) : 0.0f;
                        const float p = sycl::native::exp2(score - m_new);
                        l = l * alpha + p;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            acc[k] = acc[k] * alpha + p * static_cast<float>(v_cache[c_base + k * kSg + lane]);
                        }
                        m = m_new;
                    }

                    if (lane == 0) {
                        m_smem[sg_id] = m;
                        l_smem[sg_id] = l;
                    }
                    #pragma unroll
                    for (std::size_t k = 0; k < kElems; ++k) {
                        acc_smem[sg_id * head_dim + k * kSg + lane] = acc[k];
                    }
                    sycl::group_barrier(g);

                    if (sg_id == 0) {
                        float m_tot = -1e30f;
                        float l_tot = 0.0f;
                        float out_acc[kElems];
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) out_acc[k] = 0.0f;

                        #pragma unroll
                        for (std::size_t s = 0; s < kSplits; ++s) {
                            const float ls = l_smem[s];
                            if (ls <= 0.0f) continue;
                            const float ms = m_smem[s];
                            const float m_new = sycl::fmax(m_tot, ms);
                            const float a_prev = (l_tot > 0.0f) ? sycl::native::exp2(m_tot - m_new) : 0.0f;
                            const float a_cur = sycl::native::exp2(ms - m_new);
                            l_tot = l_tot * a_prev + ls * a_cur;
                            #pragma unroll
                            for (std::size_t k = 0; k < kElems; ++k) {
                                out_acc[k] = out_acc[k] * a_prev + acc_smem[s * head_dim + k * kSg + lane] * a_cur;
                            }
                            m_tot = m_new;
                        }

                        const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            const std::size_t idx = q_base + k * kSg + lane;
                            const float gval = gate[idx];
                            const float sig = 1.0f / (1.0f + sycl::native::exp2(-gval * 1.4426950408889634f));
                            out_bf[idx] = xmx::Activation{(out_acc[k] * inv_l) * sig};
                        }
                    }
                });
        });
    }

    // Prefill path (rows > 4): 16x KV-shared FlashAttention-2 with 4-way register micro-tiling
    // (1 WG of 256 threads per (row, kv_head), kBc=16 BF16 SLM -> 8 KB SLM, ZERO scratch spills).
    constexpr std::size_t kWg = kv_group * kSg; // 256
    constexpr std::size_t kBc = 16;             // 16 KV positions per BF16 SLM tile (8 KB total SLM)

    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        sycl::local_accessor<xmx::Activation, 1> k_smem(sycl::range<1>{kBc * head_dim}, h);
        sycl::local_accessor<xmx::Activation, 1> v_smem(sycl::range<1>{kBc * head_dim}, h);
        h.parallel_for(
            sycl::nd_range<1>{rows * kv_heads * kWg, kWg},
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                const std::size_t g_id = item.get_group(0);
                const std::size_t tid = item.get_local_id(0);
                const auto g = item.get_group();
                const auto sg = item.get_sub_group();
                const std::size_t sg_id = tid / kSg;   // 0..15 -> Q head within KV group
                const std::size_t lane = tid % kSg;    // 0..15

                const std::size_t row = g_id / kv_heads;
                const std::size_t kv = g_id % kv_heads;
                const std::size_t qh = kv * kv_group + sg_id;
                const std::size_t pos = start_pos + row;

                const std::size_t t_end = pos + 1;
                const std::size_t t_start = (sliding && t_end > sliding_window) ? (t_end - sliding_window) : 0;

                float q_reg[kElems];
                float acc[kElems];
                const std::size_t q_base = row * q_width + qh * head_dim;
                #pragma unroll
                for (std::size_t k = 0; k < kElems; ++k) {
                    q_reg[k] = static_cast<float>(q[q_base + k * kSg + lane]);
                    acc[k] = 0.0f;
                }

                float m = -1e30f;
                float l = 0.0f;

                for (std::size_t t0 = t_start; t0 < t_end; t0 += kBc) {
                    const std::size_t tile_n = sycl::min(kBc, t_end - t0);
                    // Cooperatively load tile_n x 128 K and V into BF16 SLM
                    const std::size_t total_load = tile_n * head_dim;
                    for (std::size_t idx = tid; idx < total_load; idx += kWg) {
                        const std::size_t j = idx / head_dim;
                        const std::size_t d = idx % head_dim;
                        const std::size_t slot = sliding ? ((t0 + j) % cache_slots) : (t0 + j);
                        const std::size_t c_idx = (slot * kv_heads + kv) * head_dim + d;
                        k_smem[idx] = k_cache[c_idx];
                        v_smem[idx] = v_cache[c_idx];
                    }
                    sycl::group_barrier(g);

                    // 4-way register micro-tiling: zero register spills, 4x fewer rescalings
                    std::size_t j = 0;
                    for (; j + 4 <= tile_n; j += 4) {
                        const std::size_t o0 = (j + 0) * head_dim;
                        const std::size_t o1 = (j + 1) * head_dim;
                        const std::size_t o2 = (j + 2) * head_dim;
                        const std::size_t o3 = (j + 3) * head_dim;
                        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            const float qv = q_reg[k];
                            const std::size_t d_idx = k * kSg + lane;
                            d0 += qv * static_cast<float>(k_smem[o0 + d_idx]);
                            d1 += qv * static_cast<float>(k_smem[o1 + d_idx]);
                            d2 += qv * static_cast<float>(k_smem[o2 + d_idx]);
                            d3 += qv * static_cast<float>(k_smem[o3 + d_idx]);
                        }
                        const float s0 = sycl::reduce_over_group(sg, d0, sycl::plus<float>{}) * attn_scale_log2e;
                        const float s1 = sycl::reduce_over_group(sg, d1, sycl::plus<float>{}) * attn_scale_log2e;
                        const float s2 = sycl::reduce_over_group(sg, d2, sycl::plus<float>{}) * attn_scale_log2e;
                        const float s3 = sycl::reduce_over_group(sg, d3, sycl::plus<float>{}) * attn_scale_log2e;

                        const float m_blk = sycl::fmax(sycl::fmax(s0, s1), sycl::fmax(s2, s3));
                        const float m_new = sycl::fmax(m, m_blk);
                        const float alpha = (l > 0.0f) ? sycl::native::exp2(m - m_new) : 0.0f;
                        const float p0 = sycl::native::exp2(s0 - m_new);
                        const float p1 = sycl::native::exp2(s1 - m_new);
                        const float p2 = sycl::native::exp2(s2 - m_new);
                        const float p3 = sycl::native::exp2(s3 - m_new);
                        l = l * alpha + (p0 + p1 + p2 + p3);
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            const std::size_t d_idx = k * kSg + lane;
                            acc[k] = acc[k] * alpha
                                   + p0 * static_cast<float>(v_smem[o0 + d_idx])
                                   + p1 * static_cast<float>(v_smem[o1 + d_idx])
                                   + p2 * static_cast<float>(v_smem[o2 + d_idx])
                                   + p3 * static_cast<float>(v_smem[o3 + d_idx]);
                        }
                        m = m_new;
                    }
                    for (; j < tile_n; ++j) {
                        const std::size_t off = j * head_dim;
                        float dot = 0.0f;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            dot += q_reg[k] * static_cast<float>(k_smem[off + k * kSg + lane]);
                        }
                        const float sc = sycl::reduce_over_group(sg, dot, sycl::plus<float>{}) * attn_scale_log2e;
                        const float m_new = sycl::fmax(m, sc);
                        const float alpha = (l > 0.0f) ? sycl::native::exp2(m - m_new) : 0.0f;
                        const float p = sycl::native::exp2(sc - m_new);
                        l = l * alpha + p;
                        #pragma unroll
                        for (std::size_t k = 0; k < kElems; ++k) {
                            acc[k] = acc[k] * alpha + p * static_cast<float>(v_smem[off + k * kSg + lane]);
                        }
                        m = m_new;
                    }
                    sycl::group_barrier(g);
                }

                const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
                #pragma unroll
                for (std::size_t k = 0; k < kElems; ++k) {
                    const std::size_t idx = q_base + k * kSg + lane;
                    const float gval = gate[idx];
                    const float sig = 1.0f / (1.0f + sycl::native::exp2(-gval * 1.4426950408889634f));
                    out_bf[idx] = xmx::Activation{(acc[k] * inv_l) * sig};
                }
            });
    });
}

sycl::event swiglu_f32_to_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                               const float* gate, const float* up, xmx::Activation* out_bf,
                               const std::vector<sycl::event>& deps) {
    const std::size_t n = rows * width;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> idx) {
            const std::size_t i = idx[0];
            const float g = gate[i];
            const float silu = g / (1.0f + sycl::exp(-g));
            out_bf[i] = xmx::Activation{silu * up[i]};
        });
    });
}

sycl::event sum_experts_f32(sycl::queue& queue, std::size_t count, std::size_t n,
                            const float* src, float* dst,
                            const std::vector<sycl::event>& deps) {
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> idx) {
            const std::size_t i = idx[0];
            float s = 0.0f;
            for (std::size_t e = 0; e < count; ++e) {
                s += src[e * n + i];
            }
            dst[i] = s;
        });
    });
}

sycl::event apply_logit_softcap(sycl::queue& queue, std::size_t n, float* logits,
                                const std::vector<sycl::event>& deps) {
    constexpr float cap = final_logit_softcapping;
    constexpr float scale = output_multiplier / cap;
    return queue.submit([&](sycl::handler& h) {
        h.depends_on(deps);
        h.parallel_for(sycl::range<1>{n}, [=](sycl::id<1> idx) {
            const std::size_t i = idx[0];
            logits[i] = cap * sycl::tanh(logits[i] * scale);
        });
    });
}

} // namespace maya::muse
