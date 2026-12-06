#include "ling_ops.hpp"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>

#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace maya::ling {
namespace {
namespace es = sycl::ext::intel::esimd;
constexpr std::size_t wg_width = 128;
constexpr std::size_t sg_width = 16;
constexpr std::size_t mla_partition = 256;
constexpr std::size_t router_groups = 8;
constexpr std::size_t keep_groups = 4;
constexpr std::size_t group_experts = expert_count / router_groups;
constexpr float rope_base = 6000000.0f;
constexpr float neg_inf = -std::numeric_limits<float>::infinity();

float sigmoid(float x) {
    const float z = sycl::exp(-sycl::fabs(x));
    return x >= 0.0f ? 1.0f / (1.0f + z) : z / (1.0f + z);
}

float activate(float gate, float up, float limit, SwiGluLimit mode) {
    const float g = gate * sigmoid(gate);
    if (limit == 0.0f) return g * up;
    if (mode == SwiGluLimit::checkpoint) return sycl::fmin(g, limit) * sycl::clamp(up, -limit, limit);
    return sycl::clamp(g * up, -limit, limit);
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

std::size_t partitions(std::size_t tokens) {
    if (!tokens || tokens > context_limit) {
        throw std::invalid_argument("Ling MLA tokens must be in [1, 524288]");
    }
    return (tokens + mla_partition - 1) / mla_partition;
}

std::size_t checked_mul(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::invalid_argument("invalid Ling matrix dimensions");
    }
    return a * b;
}

constexpr std::size_t row_pad(std::size_t rows) {
    return rows == 1 ? 1 : rows <= 4 ? 4 : (rows + 7) / 8 * 8;
}
} // namespace

template <bool Chunk>
static sycl::event kda_rows(sycl::queue& queue, Kda args, std::size_t rows, const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> local_q(kda_dim, handler), local_k(kda_dim, handler),
                                      decay(kda_dim, handler);
        handler.parallel_for(sycl::nd_range<1>(kda_width, kda_dim), [=](sycl::nd_item<1> item) {
            const auto lane = item.get_local_linear_id();
            const auto head = item.get_group_linear_id();
            const auto channel = item.get_global_linear_id();
            const auto group = item.get_group();
            const float rate = sycl::exp(args.a_log[head]);
            auto* column = args.state + head * kda_dim * kda_dim + lane;

            // Keep recurrent state resident in registers for both prefill chunk
            // and single-step decode (avoids 2nd global state read in kda_step).
            float state_col[kda_dim];
            for (std::size_t j = 0; j < kda_dim; ++j) {
                state_col[j] = column[j * kda_dim];
            }
            float hist[Chunk ? 3 : 1][Chunk ? (conv_taps - 1) : 1];
            if constexpr (Chunk) {
                for (std::size_t i = 0; i < 3; ++i) {
                    const auto* oldest = args.history + i * (conv_taps - 1) * kda_width + channel;
                    for (std::size_t t = 0; t < conv_taps - 1; ++t) {
                        hist[i][t] = oldest[t * kda_width];
                    }
                }
            }

            const float norm_w = args.norm[lane];
            const float dt_b = args.dt_bias[channel];
            float cw[Chunk ? 3 : 1][Chunk ? conv_taps : 1];
            if constexpr (Chunk) {
                for (std::size_t i = 0; i < 3; ++i) {
                    const auto* w = args.conv + (i * kda_width + channel) * conv_taps;
                    for (std::size_t t = 0; t < conv_taps; ++t) cw[i][t] = w[t];
                }
            }
            for (std::size_t row = 0; row < (Chunk ? rows : 1); ++row) {
                const auto offset = row * kda_width + channel;
                const float* projected[] = {args.q, args.k, args.v};
                float qkv[3];
                for (std::size_t i = 0; i < 3; ++i) {
                    const float x = projected[i][offset];
                    float value;
                    if constexpr (Chunk) {
                        value = x * cw[i][conv_taps - 1];
                        for (std::size_t t = 0; t < conv_taps - 1; ++t) {
                            value = sycl::fma(hist[i][t], cw[i][t], value);
                            hist[i][t] = (t + 1 == conv_taps - 1) ? x : hist[i][t + 1];
                        }
                    } else {
                        const auto* weights = args.conv + (i * kda_width + channel) * conv_taps;
                        value = x * weights[conv_taps - 1];
                        auto* oldest = args.history + i * (conv_taps - 1) * kda_width + channel;
                        for (std::size_t t = 0; t < conv_taps - 1; ++t) {
                            value = sycl::fma(oldest[t * kda_width], weights[t], value);
                            oldest[t * kda_width] = t + 1 == conv_taps - 1 ? x : oldest[(t + 1) * kda_width];
                        }
                    }
                    qkv[i] = value * sigmoid(value);
                }
                const float q2 = sycl::reduce_over_group(group, qkv[0] * qkv[0], sycl::plus<float>());
                const float k2 = sycl::reduce_over_group(group, qkv[1] * qkv[1], sycl::plus<float>());
                local_q[lane] = qkv[0] * sycl::rsqrt((q2 + 1e-6f) * static_cast<float>(kda_dim));
                local_k[lane] = qkv[1] * sycl::rsqrt(k2 + 1e-6f);
                decay[lane] = sycl::exp(-5.0f * sigmoid(rate * (args.f[offset] + dt_b)));
                sycl::group_barrier(group);

                float predicted = 0.0f;
                for (std::size_t j = 0; j < kda_dim; ++j) {
                    const float sd = state_col[j] * decay[j];
                    state_col[j] = sd;
                    predicted = sycl::fma(sd, local_k[j], predicted);
                }
                const float delta = (qkv[2] - predicted) * sigmoid(args.beta[row * heads + head]);
                float out = 0.0f;
                for (std::size_t j = 0; j < kda_dim; ++j) {
                    const float s = sycl::fma(local_k[j], delta, state_col[j]);
                    state_col[j] = s;
                    out = sycl::fma(s, local_q[j], out);
                }
                const float sum2 = sycl::reduce_over_group(group, out * out, sycl::plus<float>());
                const float out_val = out * sycl::rsqrt(sum2 / kda_dim + rms_eps) *
                                      norm_w * sigmoid(args.gate[offset]);
                args.output[offset] = out_val;
                if (args.bf_output) {
                    args.bf_output[offset] = xmx::Activation(out_val);
                }
                if constexpr (Chunk) {
                    if (row + 1 < rows) sycl::group_barrier(group);
                }
            }

            for (std::size_t j = 0; j < kda_dim; ++j) {
                column[j * kda_dim] = state_col[j];
            }
            if constexpr (Chunk) {
                for (std::size_t i = 0; i < 3; ++i) {
                    auto* oldest = args.history + i * (conv_taps - 1) * kda_width + channel;
                    for (std::size_t t = 0; t < conv_taps - 1; ++t) {
                        oldest[t * kda_width] = hist[i][t];
                    }
                }
            }
        });
    });
}

sycl::event kda_step(sycl::queue& queue, Kda args, const Events& deps) {
    return kda_rows<false>(queue, args, 1, deps);
}

ESIMD_INLINE es::simd<float, 16> esimd_sigmoid(es::simd<float, 16> x) {
    auto z = es::exp(-es::abs(x));
    auto pos = 1.0f / (1.0f + z);
    auto neg = z / (1.0f + z);
    es::simd_mask<16> m = x >= 0.0f;
    neg.merge(pos, m);
    return neg;
}

ESIMD_INLINE float esimd_hsum16(es::simd<float, 16> v) {
    auto s8 = v.template select<8, 1>(0) + v.template select<8, 1>(8);
    auto s4 = s8.template select<4, 1>(0) + s8.template select<4, 1>(4);
    auto s2 = s4.template select<2, 1>(0) + s4.template select<2, 1>(2);
    return s2[0] + s2[1];
}

// Battlemage Xe2 ESIMD KDA chunk kernel: keeps [128][128] recurrent state in 64 KB SLM
// (zero register spills), hoists conv weights out of the token loop, and vectorizes 16 lanes/thread.
static sycl::event kda_chunk_esimd(sycl::queue& queue, Kda args, std::size_t rows, const Events& deps) {
    constexpr std::uint32_t state_slm_bytes = kda_dim * kda_dim * sizeof(float); // 65536 B
    constexpr std::uint32_t q_slm_off = state_slm_bytes;                         // 512 B
    constexpr std::uint32_t k_slm_off = q_slm_off + kda_dim * sizeof(float);     // 512 B
    constexpr std::uint32_t d_slm_off = k_slm_off + kda_dim * sizeof(float);     // 512 B
    constexpr std::uint32_t red_slm_off = d_slm_off + kda_dim * sizeof(float);   // 128 B
    constexpr std::uint32_t total_slm = red_slm_off + 32u * sizeof(float);       // 67200 B
    constexpr int threads_per_head = kda_dim / 16; // 8

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<1>(heads * threads_per_head, threads_per_head),
            [=](sycl::nd_item<1> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const auto head = item.get_group_linear_id();
                const auto tid = item.get_local_linear_id(); // 0..7
                const auto lane_base = tid * 16;
                const auto ch_base = head * kda_dim + lane_base;
                const float rate = es::exp(args.a_log[head]);
                const auto norm_w = es::block_load<float, 16>(args.norm + lane_base);
                const auto dt_b = es::block_load<float, 16>(args.dt_bias + ch_base);

                // Hoist state [128][128] into SLM
                auto* state_head = args.state + head * kda_dim * kda_dim + lane_base;
                for (int j = 0; j < static_cast<int>(kda_dim); ++j) {
                    auto sv = es::block_load<float, 16>(state_head + j * kda_dim);
                    es::slm_block_store<float, 16>(static_cast<std::uint32_t>((j * kda_dim + lane_base) * 4u), sv);
                }

                // Hoist conv history [3][3] and conv weights [3][4] into registers
                es::simd<float, 16> hist[3][conv_taps - 1];
                es::simd<float, 16> cw[3][conv_taps];
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    const auto* oldest = args.history + i * (conv_taps - 1) * kda_width + ch_base;
                    #pragma unroll
                    for (int t = 0; t < static_cast<int>(conv_taps - 1); ++t) {
                        hist[i][t] = es::block_load<float, 16>(oldest + t * kda_width);
                    }
                    auto raw_w = es::block_load<float, 64>(args.conv + (i * kda_width + ch_base) * conv_taps);
                    #pragma unroll
                    for (int t = 0; t < static_cast<int>(conv_taps); ++t) {
                        cw[i][t] = raw_w.template select<16, 4>(t);
                    }
                }

                for (std::size_t row = 0; row < rows; ++row) {
                    const auto off = row * kda_width + ch_base;
                    es::simd<float, 16> qkv[3];
                    const float* src_ptrs[3] = {args.q + off, args.k + off, args.v + off};
                    #pragma unroll
                    for (int i = 0; i < 3; ++i) {
                        auto x = es::block_load<float, 16>(src_ptrs[i]);
                        auto val = x * cw[i][conv_taps - 1];
                        #pragma unroll
                        for (int t = 0; t < static_cast<int>(conv_taps - 1); ++t) {
                            val += hist[i][t] * cw[i][t];
                            hist[i][t] = (t + 1 == static_cast<int>(conv_taps - 1)) ? x : hist[i][t + 1];
                        }
                        qkv[i] = val * esimd_sigmoid(val);
                    }

                    es::simd<float, 4> red_v(0.0f);
                    red_v[0] = esimd_hsum16(qkv[0] * qkv[0]);
                    red_v[1] = esimd_hsum16(qkv[1] * qkv[1]);
                    es::slm_block_store<float, 4>(red_slm_off + static_cast<std::uint32_t>(tid * 16u), red_v);
                    es::barrier();

                    auto all_red = es::slm_block_load<float, 32>(red_slm_off);
                    float q2 = 0.0f, k2 = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < threads_per_head; ++t) {
                        q2 += all_red[t * 4];
                        k2 += all_red[t * 4 + 1];
                    }
                    auto qn = qkv[0] * es::rsqrt((q2 + 1e-6f) * static_cast<float>(kda_dim));
                    auto kn = qkv[1] * es::rsqrt(k2 + 1e-6f);
                    auto f_val = es::block_load<float, 16>(args.f + off);
                    auto dec = es::exp(-5.0f * esimd_sigmoid(rate * (f_val + dt_b)));

                    es::slm_block_store<float, 16>(q_slm_off + static_cast<std::uint32_t>(lane_base * 4u), qn);
                    es::slm_block_store<float, 16>(k_slm_off + static_cast<std::uint32_t>(lane_base * 4u), kn);
                    es::slm_block_store<float, 16>(d_slm_off + static_cast<std::uint32_t>(lane_base * 4u), dec);
                    es::barrier();

                    // Pass 1: decay state in SLM and accumulate predicted = sum_j (state[j] * decay[j]) * k[j]
                    es::simd<float, 16> predicted(0.0f);
                    for (int jb = 0; jb < static_cast<int>(kda_dim); jb += 16) {
                        auto d16 = es::slm_block_load<float, 16>(d_slm_off + static_cast<std::uint32_t>(jb * 4u));
                        auto k16 = es::slm_block_load<float, 16>(k_slm_off + static_cast<std::uint32_t>(jb * 4u));
                        #pragma unroll
                        for (int jj = 0; jj < 16; ++jj) {
                            const std::uint32_t s_off = static_cast<std::uint32_t>(((jb + jj) * kda_dim + lane_base) * 4u);
                            const float dj = d16[jj];
                            const float kj = k16[jj];
                            auto sd = es::slm_block_load<float, 16>(s_off) * dj;
                            es::slm_block_store<float, 16>(s_off, sd);
                            predicted += sd * kj;
                        }
                    }

                    const float beta_raw = args.beta[row * heads + head];
                    const float beta_sig = beta_raw >= 0.0f
                        ? 1.0f / (1.0f + es::exp(-beta_raw))
                        : es::exp(beta_raw) / (1.0f + es::exp(beta_raw));
                    auto delta = (qkv[2] - predicted) * beta_sig;

                    // Pass 2: update state[j] += delta * k[j] and accumulate out = sum_j state[j] * q[j]
                    es::simd<float, 16> out(0.0f);
                    for (int jb = 0; jb < static_cast<int>(kda_dim); jb += 16) {
                        auto k16 = es::slm_block_load<float, 16>(k_slm_off + static_cast<std::uint32_t>(jb * 4u));
                        auto q16 = es::slm_block_load<float, 16>(q_slm_off + static_cast<std::uint32_t>(jb * 4u));
                        #pragma unroll
                        for (int jj = 0; jj < 16; ++jj) {
                            const std::uint32_t s_off = static_cast<std::uint32_t>(((jb + jj) * kda_dim + lane_base) * 4u);
                            const float kj = k16[jj];
                            const float qj = q16[jj];
                            auto s = es::slm_block_load<float, 16>(s_off) + delta * kj;
                            es::slm_block_store<float, 16>(s_off, s);
                            out += s * qj;
                        }
                    }

                    red_v[0] = esimd_hsum16(out * out);
                    es::slm_block_store<float, 4>(red_slm_off + static_cast<std::uint32_t>(tid * 16u), red_v);
                    es::barrier();

                    all_red = es::slm_block_load<float, 32>(red_slm_off);
                    float sum2 = 0.0f;
                    #pragma unroll
                    for (int t = 0; t < threads_per_head; ++t) sum2 += all_red[t * 4];

                    auto gate = es::block_load<float, 16>(args.gate + off);
                    auto out_val = out * es::rsqrt(sum2 / static_cast<float>(kda_dim) + rms_eps) *
                                   norm_w * esimd_sigmoid(gate);
                    es::block_store<float, 16>(args.output + off, out_val);
                    if (args.bf_output) {
                        es::simd<xmx::Activation, 16> bf = out_val;
                        es::block_store<xmx::Activation, 16>(args.bf_output + off, bf);
                    }
                    if (row + 1 < rows) es::barrier();
                }

                // Store final state and conv history back to global memory
                for (int j = 0; j < static_cast<int>(kda_dim); ++j) {
                    auto sv = es::slm_block_load<float, 16>(static_cast<std::uint32_t>((j * kda_dim + lane_base) * 4u));
                    es::block_store<float, 16>(state_head + j * kda_dim, sv);
                }
                #pragma unroll
                for (int i = 0; i < 3; ++i) {
                    auto* oldest = args.history + i * (conv_taps - 1) * kda_width + ch_base;
                    #pragma unroll
                    for (int t = 0; t < static_cast<int>(conv_taps - 1); ++t) {
                        es::block_store<float, 16>(oldest + t * kda_width, hist[i][t]);
                    }
                }
            });
    });
}

// 4-stage high-occupancy KDA chunk prefill:
// 1) Conv1D + SiLU across 3*4096 independent channels (in-place, updates history)
// 2) Fully parallel L2-norm(q, k) + decay(f) + sigmoid(beta) across all rows x heads
// 3) 4x-occupancy (128 WGs x 32 lanes) pure-FMA state recurrence with 8-token SLM tiling
// 4) Fully parallel output RMSNorm + gate + BF16 cast across all rows x heads
static sycl::event kda_chunk_fast(sycl::queue& queue, Kda args, std::size_t rows, const Events& deps) {
    auto* q_mut = const_cast<float*>(args.q);
    auto* k_mut = const_cast<float*>(args.k);
    auto* v_mut = const_cast<float*>(args.v);
    auto* f_mut = const_cast<float*>(args.f);
    auto* beta_mut = const_cast<float*>(args.beta);
    // Stage 1: Conv1D + SiLU per channel (3 * 4096 = 12,288 work-items)
    auto s1 = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(3 * kda_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto gid = item.get_global_linear_id();
            const auto i = gid / kda_width; // 0=q, 1=k, 2=v
            const auto ch = gid % kda_width;
            float* buf = (i == 0) ? q_mut : (i == 1) ? k_mut : v_mut;
            const auto* w = args.conv + (i * kda_width + ch) * conv_taps;
            const float w0 = w[0], w1 = w[1], w2 = w[2], w3 = w[3];
            auto* oldest = args.history + i * (conv_taps - 1) * kda_width + ch;
            float h0 = oldest[0], h1 = oldest[kda_width], h2 = oldest[2 * kda_width];
            for (std::size_t row = 0; row < rows; ++row) {
                const auto off = row * kda_width + ch;
                const float x = buf[off];
                const float val = sycl::fma(h0, w0, sycl::fma(h1, w1, sycl::fma(h2, w2, x * w3)));
                h0 = h1;
                h1 = h2;
                h2 = x;
                buf[off] = val * sigmoid(val);
            }
            oldest[0] = h0;
            oldest[kda_width] = h1;
            oldest[2 * kda_width] = h2;
        });
    });

    // Stage 2: Parallel L2-norm(q, k) + decay(f) + sigmoid(beta)
    auto s2 = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(s1);
        handler.parallel_for(sycl::nd_range<2>({rows, kda_width}, {1, kda_dim}), [=](sycl::nd_item<2> item) {
            const auto row = item.get_group(0);
            const auto head = item.get_group(1);
            const auto lane = item.get_local_id(1);
            const auto ch = head * kda_dim + lane;
            const auto off = row * kda_width + ch;
            const auto group = item.get_group();
            const float qv = q_mut[off];
            const float kv = k_mut[off];
            const float q2 = sycl::reduce_over_group(group, qv * qv, sycl::plus<float>());
            const float k2 = sycl::reduce_over_group(group, kv * kv, sycl::plus<float>());
            q_mut[off] = qv * sycl::rsqrt((q2 + 1e-6f) * static_cast<float>(kda_dim));
            k_mut[off] = kv * sycl::rsqrt(k2 + 1e-6f);
            const float rate = sycl::exp(args.a_log[head]);
            f_mut[off] = sycl::exp(-5.0f * sigmoid(rate * (f_mut[off] + args.dt_bias[ch])));
            if (lane == 0) {
                const auto bi = row * heads + head;
                beta_mut[bi] = sigmoid(beta_mut[bi]);
            }
        });
    });

    // Stage 3: Pure-FMA state recurrence split 4-way across value columns (128 WGs x 32 lanes),
    // loading T=8 tokens of (q, k, d) into SLM per barrier (24x fewer barriers, 4x occupancy).
    constexpr std::size_t V_SPLITS = 4;
    constexpr std::size_t V_WG = kda_dim / V_SPLITS; // 32 lanes/WG
    constexpr std::size_t T_BLK = 8;
    auto s3 = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(s2);
        sycl::local_accessor<float, 1> q_slm(T_BLK * kda_dim, handler);
        sycl::local_accessor<float, 1> k_slm(T_BLK * kda_dim, handler);
        sycl::local_accessor<float, 1> d_slm(T_BLK * kda_dim, handler);
        sycl::local_accessor<float, 1> b_slm(T_BLK, handler);
        handler.parallel_for(
            sycl::nd_range<2>({heads, kda_dim}, {1, V_WG}),
            [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto head = item.get_group(0);
                const auto lane_in_wg = item.get_local_id(1); // 0..31
                const auto v_lane = item.get_global_id(1);    // 0..127
                const auto ch = head * kda_dim + v_lane;
                const auto group = item.get_group();
                auto* column = args.state + head * kda_dim * kda_dim + v_lane;

                float state_col[kda_dim];
                for (std::size_t j = 0; j < kda_dim; ++j) {
                    state_col[j] = column[j * kda_dim];
                }

                for (std::size_t r0 = 0; r0 < rows; r0 += T_BLK) {
                    const std::size_t take = (r0 + T_BLK <= rows) ? T_BLK : (rows - r0);
                    // 32 threads cooperatively load take * 128 elements (4 elements/thread per token)
                    for (std::size_t t = 0; t < take; ++t) {
                        const auto base = (r0 + t) * kda_width + head * kda_dim;
                        #pragma unroll
                        for (std::size_t c = 0; c < 4; ++c) {
                            const auto j = lane_in_wg + c * V_WG;
                            q_slm[t * kda_dim + j] = args.q[base + j];
                            k_slm[t * kda_dim + j] = args.k[base + j];
                            d_slm[t * kda_dim + j] = args.f[base + j];
                        }
                        if (lane_in_wg == 0) b_slm[t] = args.beta[(r0 + t) * heads + head];
                    }
                    sycl::group_barrier(group);

                    for (std::size_t t = 0; t < take; ++t) {
                        const auto off = (r0 + t) * kda_width + ch;
                        const float* qt = &q_slm[t * kda_dim];
                        const float* kt = &k_slm[t * kda_dim];
                        const float* dt = &d_slm[t * kda_dim];
                        float predicted = 0.0f;
                        for (std::size_t j = 0; j < kda_dim; ++j) {
                            const float sd = state_col[j] * dt[j];
                            state_col[j] = sd;
                            predicted = sycl::fma(sd, kt[j], predicted);
                        }
                        const float delta = (args.v[off] - predicted) * b_slm[t];
                        float out = 0.0f;
                        for (std::size_t j = 0; j < kda_dim; ++j) {
                            const float s = sycl::fma(kt[j], delta, state_col[j]);
                            state_col[j] = s;
                            out = sycl::fma(s, qt[j], out);
                        }
                        args.output[off] = out;
                    }
                    if (r0 + T_BLK < rows) sycl::group_barrier(group);
                }

                for (std::size_t j = 0; j < kda_dim; ++j) {
                    column[j * kda_dim] = state_col[j];
                }
            });
    });

    // Stage 4: Parallel output RMSNorm + gate + BF16 cast
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(s3);
        handler.parallel_for(sycl::nd_range<2>({rows, kda_width}, {1, kda_dim}), [=](sycl::nd_item<2> item) {
            const auto row = item.get_group(0);
            const auto head = item.get_group(1);
            const auto lane = item.get_local_id(1);
            const auto off = row * kda_width + head * kda_dim + lane;
            const auto group = item.get_group();
            const float out = args.output[off];
            const float sum2 = sycl::reduce_over_group(group, out * out, sycl::plus<float>());
            const float out_val = out * sycl::rsqrt(sum2 / kda_dim + rms_eps) *
                                  args.norm[lane] * sigmoid(args.gate[off]);
            args.output[off] = out_val;
            if (args.bf_output) {
                args.bf_output[off] = xmx::Activation(out_val);
            }
        });
    });
}

sycl::event kda_chunk(sycl::queue& queue, Kda args, std::size_t rows, const Events& deps) {
    if (rows <= 1 || rows > xmx::max_indirect_rows) throw std::invalid_argument("invalid Ling KDA chunk size");
    return kda_rows<true>(queue, args, rows, deps);
}

sycl::event norm_and_quantize(sycl::queue& queue, float* x, const float* weights,
                              float* fp_out, xmx::Activation* bf_out,
                              xmx::IntegerScratch* scratch, std::size_t rows,
                              const Events& deps, const float* residual) {
    if (!rows || !x || !weights || !fp_out) {
        throw std::invalid_argument("invalid Ling norm_and_quantize arguments");
    }
    constexpr std::size_t groups_per_row = hidden / xmx::group_k; // 20
    constexpr std::size_t threads = groups_per_row * sg_width;    // 320
    static_assert(hidden % xmx::group_k == 0 && xmx::group_k / sg_width == 8);
    const auto padded = scratch ? row_pad(rows) : rows;
    if (scratch) {
        const auto need = padded * groups_per_row;
        if (!scratch->values || !scratch->scales || need > scratch->groups ||
            reinterpret_cast<std::uintptr_t>(scratch->values) % 16) {
            throw std::invalid_argument("insufficient or unaligned integer scratch for norm_and_quantize");
        }
    }
    Events all_deps = deps;
    if (scratch && scratch->busy) all_deps.push_back(*scratch->busy);
    std::int8_t* q_vals = scratch ? scratch->values : nullptr;
    float* q_scales = scratch ? scratch->scales : nullptr;

    auto done = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(all_deps);
        handler.parallel_for(sycl::nd_range<1>(padded * threads, threads),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto row = item.get_group_linear_id();
                const auto sg = item.get_sub_group();
                const auto g = sg.get_group_linear_id();
                const auto lane = sg.get_local_linear_id();
                const auto grp_idx = row * groups_per_row + g;
                if (row >= rows) {
                    if (q_vals) {
                        for (std::size_t t = 0; t < 8; ++t) {
                            q_vals[grp_idx * xmx::group_k + t * sg_width + lane] = 0;
                        }
                        if (sg.leader()) q_scales[grp_idx] = 0.0f;
                    }
                    return;
                }
                const auto base = row * hidden + g * xmx::group_k;
                float vx[8];
                float sum = 0.0f;
                for (std::size_t t = 0; t < 8; ++t) {
                    const auto idx = base + t * sg_width + lane;
                    float v = x[idx];
                    if (residual) {
                        v += residual[idx];
                        x[idx] = v;
                    }
                    vx[t] = v;
                    sum = sycl::fma(v, v, sum);
                }
                const float norm2 = sycl::reduce_over_group(item.get_group(), sum, sycl::plus<float>());
                const float scale = sycl::rsqrt(norm2 / hidden + rms_eps);
                float qv[8];
                float peak = 0.0f;
                bool bad = false;
                for (std::size_t t = 0; t < 8; ++t) {
                    const auto col = g * xmx::group_k + t * sg_width + lane;
                    const float z = vx[t] * scale * weights[col];
                    fp_out[row * hidden + col] = z;
                    const auto bf = xmx::Activation(z);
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
                        q_vals[grp_idx * xmx::group_k + t * sg_width + lane] =
                            (peak > 0.0f && !invalid)
                                ? static_cast<std::int8_t>(sycl::rint(qv[t] * inv)) : 0;
                    }
                    if (sg.leader()) {
                        q_scales[grp_idx] = invalid ? sycl::nan(0u) : peak / 127.0f;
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

template<bool Batch = false>
static sycl::event mla_prepare(sycl::queue& queue, std::size_t position, const float* q,
                               const float* kv, const float* kv_norm, float* dest, float* q_rot,
                               const Events& deps, std::size_t rows = 1) {
    if (!rows || position >= context_limit || rows > context_limit - position) {
        throw std::invalid_argument("Ling MLA cache position exceeds context limit");
    }
    constexpr float log2_rope_base = 22.516537f; // std::log2(6000000.0f) = 22.516537334f
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(rows * (heads + 1) * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto lane = item.get_local_linear_id();
            const auto id = item.get_group_linear_id();
            const auto row = Batch ? id / (heads + 1) : 0;
            const auto head = Batch ? id % (heads + 1) : id;
            const auto* kv_row = kv + row * mla_cache_width;
            auto* dest_row = dest + row * mla_cache_width;
            const bool key = head == heads;
            if (key) {
                float sum2 = 0.0f;
                for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                    sum2 = sycl::fma(kv_row[j], kv_row[j], sum2);
                }
                const auto total = sycl::reduce_over_group(item.get_group(), sum2, sycl::plus<float>());
                const float inv = sycl::rsqrt(total / mla_latent + rms_eps);
                for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                    dest_row[j] = kv_row[j] * inv * kv_norm[j];
                }
            }
            if (lane < mla_rope / 2) {
                const auto* x = key ? kv_row + mla_latent : q + (row * heads + head) * (mla_nope + mla_rope) + mla_nope;
                auto* y = key ? dest_row + mla_latent : q_rot + (row * heads + head) * mla_rope;
                const float angle = static_cast<float>(position + row) *
                                    sycl::exp2(-2.0f * static_cast<float>(lane) / mla_rope * log2_rope_base);
                const float s = sycl::sin(angle), c = sycl::cos(angle);
                y[2 * lane] = x[2 * lane] * c - x[2 * lane + 1] * s;
                y[2 * lane + 1] = x[2 * lane + 1] * c + x[2 * lane] * s;
            }
        });
    });
}

sycl::event mla_append(sycl::queue& queue, std::size_t position, const float* q, const float* kv,
                       const float* kv_norm, float* cache, float* q_rot, const Events& deps) {
    if (position >= context_limit) throw std::invalid_argument("Ling MLA cache position exceeds context limit");
    return mla_prepare(queue, position, q, kv, kv_norm, cache + position * mla_cache_width, q_rot, deps);
}

sycl::event mla_append_batch(sycl::queue& queue, std::size_t position, std::size_t rows, const float* q,
                             const float* kv, const float* kv_norm, float* cache, float* q_rot, const Events& deps) {
    if (position >= context_limit) throw std::invalid_argument("Ling MLA cache position exceeds context limit");
    return mla_prepare<true>(queue, position, q, kv, kv_norm, cache + position * mla_cache_width, q_rot, deps, rows);
}

template<bool Batch = false>
static sycl::event mla_prepare_i8(sycl::queue& queue, std::size_t position, const float* q,
                                  const float* kv, const float* kv_norm, std::int8_t* cache, float* q_rot,
                                  const Events& deps, std::size_t rows = 1) {
    if (!rows || position >= context_limit || rows > context_limit - position) {
        throw std::invalid_argument("Ling MLA cache position exceeds context limit");
    }
    constexpr float log2_rope_base = 22.516537f;
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> tmp(mla_cache_width, handler);
        handler.parallel_for(sycl::nd_range<1>(rows * (heads + 1) * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto lane = item.get_local_linear_id();
            const auto id = item.get_group_linear_id();
            const auto row = Batch ? id / (heads + 1) : 0;
            const auto head = Batch ? id % (heads + 1) : id;
            const auto* kv_row = kv + row * mla_cache_width;
            const bool key = head == heads;
            if (!key) {
                if (lane < mla_rope / 2) {
                    const auto* x = q + (row * heads + head) * (mla_nope + mla_rope) + mla_nope;
                    auto* y = q_rot + (row * heads + head) * mla_rope;
                    const float angle = static_cast<float>(position + row) *
                                        sycl::exp2(-2.0f * static_cast<float>(lane) / mla_rope * log2_rope_base);
                    const float s = sycl::sin(angle), c = sycl::cos(angle);
                    y[2 * lane] = x[2 * lane] * c - x[2 * lane + 1] * s;
                    y[2 * lane + 1] = x[2 * lane + 1] * c + x[2 * lane] * s;
                }
                return;
            }
            const auto group = item.get_group();
            float sum2 = 0.0f;
            for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                sum2 = sycl::fma(kv_row[j], kv_row[j], sum2);
            }
            const auto total = sycl::reduce_over_group(group, sum2, sycl::plus<float>());
            const float inv_rms = sycl::rsqrt(total / mla_latent + rms_eps);
            for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                tmp[j] = kv_row[j] * inv_rms * kv_norm[j];
            }
            if (lane < mla_rope / 2) {
                const auto* x = kv_row + mla_latent;
                const float angle = static_cast<float>(position + row) *
                                    sycl::exp2(-2.0f * static_cast<float>(lane) / mla_rope * log2_rope_base);
                const float s = sycl::sin(angle), c = sycl::cos(angle);
                tmp[mla_latent + 2 * lane] = x[2 * lane] * c - x[2 * lane + 1] * s;
                tmp[mla_latent + 2 * lane + 1] = x[2 * lane + 1] * c + x[2 * lane] * s;
            }
            sycl::group_barrier(group);
            auto* dst_row = cache + (position + row) * mla_i8_row_bytes;
            auto* dst_scales = reinterpret_cast<float*>(dst_row + mla_cache_width);
            constexpr std::size_t num_groups = mla_cache_width / mla_i8_group;
            for (std::size_t g = 0; g < num_groups; ++g) {
                const float v = lane < mla_i8_group ? tmp[g * mla_i8_group + lane] : 0.0f;
                const float peak = sycl::reduce_over_group(group, sycl::fabs(v), sycl::maximum<float>());
                const float scale = peak / 127.0f;
                const float inv = peak > 0.0f ? 127.0f / peak : 0.0f;
                if (lane == 0) dst_scales[g] = scale;
                if (lane < mla_i8_group) {
                    const int qv = static_cast<int>(sycl::rint(v * inv));
                    dst_row[g * mla_i8_group + lane] = static_cast<std::int8_t>(sycl::clamp(qv, -127, 127));
                }
            }
        });
    });
}

sycl::event mla_append_i8(sycl::queue& queue, std::size_t position, const float* q, const float* kv,
                          const float* kv_norm, std::int8_t* cache, float* q_rot, const Events& deps) {
    return mla_prepare_i8<false>(queue, position, q, kv, kv_norm, cache, q_rot, deps, 1);
}

sycl::event mla_append_batch_i8(sycl::queue& queue, std::size_t position, std::size_t rows, const float* q,
                                const float* kv, const float* kv_norm, std::int8_t* cache, float* q_rot,
                                const Events& deps) {
    return mla_prepare_i8<true>(queue, position, q, kv, kv_norm, cache, q_rot, deps, rows);
}

sycl::event mla_append_i4(sycl::queue& queue, std::size_t position, const float* q,
                          const float* kv, const float* kv_norm, std::uint32_t* cache,
                          float* row_scratch, float* q_rot, const Events& deps) {
    static_assert(mla_cache_width % mla_i4_group == 0);
    auto prep = mla_prepare(queue, position, q, kv, kv_norm, row_scratch, q_rot, deps);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(prep);
        handler.parallel_for(sycl::nd_range<1>(mla_cache_width, mla_i4_group), [=](sycl::nd_item<1> item) {
            const auto tile = item.get_group_linear_id();
            const auto lane = item.get_local_linear_id();
            const auto group = item.get_group();
            const auto* src = row_scratch + tile * mla_i4_group;
            auto* dst = cache + position * mla_i4_words + tile * (1 + mla_i4_group / 8);
            const float val = src[lane];
            const float high = sycl::reduce_over_group(group, sycl::fmax(0.0f, val), sycl::maximum<float>());
            const float low = sycl::reduce_over_group(group, sycl::fmin(0.0f, val), sycl::minimum<float>());
            const float scale = sycl::fmax(high / 7.0f, low / -8.0f);
            if (lane == 0) dst[0] = sycl::bit_cast<std::uint32_t>(scale);
            if (lane < mla_i4_group / 8) {
                std::uint32_t word = 0;
                if (scale > 0.0f) {
                    for (unsigned j = 0; j < 8; ++j) {
                        const int q = static_cast<int>(sycl::round(src[lane * 8 + j] / scale));
                        word |= (static_cast<std::uint32_t>(sycl::clamp(q, -8, 7)) & 15) << (j * 4);
                    }
                }
                dst[lane + 1] = word;
            }
        });
    });
}

std::size_t mla_scratch_floats(std::size_t tokens) {
    return partitions(tokens) * heads * (mla_latent + 2);
}

template <typename Word>
static float cache_at(const Word* cache, std::size_t token, std::size_t j) {
    if constexpr (std::is_same_v<Word, float>) {
        return cache[token * mla_cache_width + j];
    } else if constexpr (std::is_same_v<Word, std::int8_t>) {
        const auto* row = cache + token * mla_i8_row_bytes;
        const float scale = reinterpret_cast<const float*>(row + mla_cache_width)[j / mla_i8_group];
        return scale * static_cast<float>(row[j]);
    } else {
        const auto* group = cache + token * mla_i4_words + j / mla_i4_group * (1 + mla_i4_group / 8);
        const auto shift = (j % 8) * 4;
        const auto code = static_cast<int>((group[1 + j % mla_i4_group / 8] >> shift) & 15u);
        return sycl::bit_cast<float>(group[0]) * static_cast<float>((code ^ 8) - 8);
    }
}

template <bool Batch = false, typename Word>
static sycl::event mla_context_impl(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                                     const float* q_rot, const Word* cache, float* scratch, float* context,
                                     const Events& deps, std::size_t head_stride, std::size_t rows = 1) {
    if (!tokens || tokens > context_limit || !rows || rows > context_limit - tokens + 1) {
        throw std::invalid_argument("invalid MLA context batch");
    }
    const auto max_parts = partitions(tokens + rows - 1);
    auto partial = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> weights(mla_partition, handler), query(mla_cache_width, handler);
        handler.parallel_for(sycl::nd_range<1>(rows * heads * max_parts * wg_width, wg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto index = item.get_group_linear_id();
                const auto row = Batch ? index / (heads * max_parts) : 0;
                const auto head = Batch ? index / max_parts % heads : index / max_parts;
                const auto begin = index % max_parts * mla_partition;
                const auto visible = tokens + row;
                if constexpr (Batch) {
                    if (begin >= visible) return;
                }
                const auto length = sycl::min(mla_partition, visible - begin);
                const auto lane = item.get_local_linear_id();
                const auto sg = item.get_sub_group();
                const auto group = item.get_group();
                for (std::size_t j = lane; j < mla_cache_width; j += wg_width) {
                    query[j] = j < mla_latent ? q_abs[head * head_stride + row * mla_latent + j] :
                                               q_rot[(row * heads + head) * mla_rope + j - mla_latent];
                }
                sycl::group_barrier(group);
                for (std::size_t ts = sg.get_group_linear_id(); ts < length; ts += wg_width / sg_width) {
                    float dot = 0.0f;
                    for (std::size_t j = sg.get_local_linear_id(); j < mla_cache_width; j += sg_width) {
                        dot = sycl::fma(query[j], cache_at(cache, begin + ts, j), dot);
                    }
                    const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (sg.leader()) {
                        weights[ts] = score * sycl::rsqrt(static_cast<float>(mla_nope + mla_rope));
                    }
                }
                sycl::group_barrier(group);
                float local_max = neg_inf;
                for (std::size_t ts = lane; ts < length; ts += wg_width) {
                    local_max = sycl::fmax(local_max, weights[ts]);
                }
                const float maximum = sycl::reduce_over_group(group, local_max, sycl::maximum<float>());
                float denominator = 0.0f;
                for (std::size_t ts = lane; ts < length; ts += wg_width) {
                    const float w = sycl::exp(weights[ts] - maximum);
                    weights[ts] = w;
                    denominator += w;
                }
                const float sum = sycl::reduce_over_group(group, denominator, sycl::plus<float>());
                sycl::group_barrier(group);
                auto* out = scratch + index * (mla_latent + 2);
                for (std::size_t j = lane * 4; j < mla_latent; j += wg_width * 4) {
                    float x0 = 0.0f, x1 = 0.0f, x2 = 0.0f, x3 = 0.0f;
                    for (std::size_t ts = 0; ts < length; ++ts) {
                        x0 = sycl::fma(weights[ts], cache_at(cache, begin + ts, j), x0);
                        x1 = sycl::fma(weights[ts], cache_at(cache, begin + ts, j + 1), x1);
                        x2 = sycl::fma(weights[ts], cache_at(cache, begin + ts, j + 2), x2);
                        x3 = sycl::fma(weights[ts], cache_at(cache, begin + ts, j + 3), x3);
                    }
                    out[j] = x0;
                    out[j + 1] = x1;
                    out[j + 2] = x2;
                    out[j + 3] = x3;
                }
                if (lane == 0) {
                    out[mla_latent] = maximum;
                    out[mla_latent + 1] = sum;
                }
            });
    });

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(partial);
        sycl::local_accessor<float, 1> factors(max_parts, handler);
        handler.parallel_for(sycl::nd_range<1>(rows * heads * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto id = item.get_group_linear_id();
            const auto row = Batch ? id / heads : 0;
            const auto head = Batch ? id % heads : id;
            const auto count = Batch ? (tokens + row + mla_partition - 1) / mla_partition : max_parts;
            const auto lane = item.get_local_linear_id();
            const auto group = item.get_group();
            const auto* parts = scratch + id * max_parts * (mla_latent + 2);
            float local_max = neg_inf;
            for (std::size_t p = lane; p < count; p += wg_width) {
                local_max = sycl::fmax(local_max, parts[p * (mla_latent + 2) + mla_latent]);
            }
            const float maximum = sycl::reduce_over_group(group, local_max, sycl::maximum<float>());
            float total = 0.0f;
            for (std::size_t p = lane; p < count; p += wg_width) {
                const auto* part = parts + p * (mla_latent + 2);
                const float factor = sycl::exp(part[mla_latent] - maximum);
                factors[p] = factor;
                total = sycl::fma(factor, part[mla_latent + 1], total);
            }
            const float denominator = sycl::reduce_over_group(group, total, sycl::plus<float>());
            sycl::group_barrier(group);
            for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                float result = 0.0f;
                for (std::size_t p = 0; p < count; ++p) {
                    result = sycl::fma(factors[p], parts[p * (mla_latent + 2) + j], result);
                }
                context[head * head_stride + row * mla_latent + j] = result / denominator;
            }
        });
    });
}

sycl::event mla_context(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                        const float* q_rot, const float* cache, float* scratch, float* context,
                        const Events& deps, std::size_t latent_head_stride) {
    return mla_context_impl(queue, tokens, q_abs, q_rot, cache, scratch, context, deps, latent_head_stride);
}

sycl::event mla_context_batch(sycl::queue& queue, std::size_t first_tokens, std::size_t rows,
                              const float* q_abs, const float* q_rot, const float* cache,
                              float* scratch, float* context, const Events& deps, std::size_t latent_head_stride) {
    return mla_context_impl<true>(queue, first_tokens, q_abs, q_rot, cache, scratch, context, deps,
                                  latent_head_stride, rows);
}

// Single-pass Battlemage Xe2 ESIMD BF16 Flash-MLA prefill.
// Swapped K @ Q^T formulation: Q[16, 576] is transposed into VNNI SLM ONCE per workgroup
// (~24.8 KB total SLM -> 4-5 concurrent workgroups per Xe2 core, ZERO slm_scatter inside
// the KV loop, zero K_slm/V_slm traffic, and 2x query reuse of K and V).
template <bool Int8>
static sycl::event mla_context_batch_xmx_impl(sycl::queue& queue, std::size_t first_tokens, std::size_t rows,
                                              const float* q_abs, const float* q_rot,
                                              const float* cache_fp, const std::int8_t* cache_i8,
                                              float* context, const Events& deps, std::size_t latent_head_stride) {
    if (!first_tokens || first_tokens > context_limit || !rows || rows > context_limit - first_tokens + 1) {
        throw std::invalid_argument("invalid MLA XMX context batch");
    }
    constexpr int MQ = 16;
    constexpr int NK = 64;
    constexpr int H_GRP = 2;       // 2 heads share each KV load & int8 dequant per work-group
    constexpr int sub_threads = 8; // 8 threads per head
    constexpr int wg_threads = H_GRP * sub_threads; // 16 threads per WG
    constexpr int k_tiles_total = mla_cache_width / 16;                                        // 36
    constexpr std::uint32_t q_head_bytes = k_tiles_total * 8 * MQ * sizeof(std::uint32_t);     // 18,432 B
    constexpr std::uint32_t s_head_bytes = MQ * NK * sizeof(float);                            // 4,096 B
    constexpr std::uint32_t p_head_bytes = MQ * NK * sizeof(xmx::Activation);                  // 2,048 B
    constexpr std::uint32_t m_head_bytes = MQ * 4 * sizeof(float);                             // 256 B
    constexpr std::uint32_t q_slm_bytes = H_GRP * q_head_bytes;                                // 36,864 B
    constexpr std::uint32_t s_slm_bytes = H_GRP * s_head_bytes;                                // 8,192 B
    constexpr std::uint32_t p_slm_bytes = H_GRP * p_head_bytes;                                // 4,096 B
    constexpr std::uint32_t m_slm_bytes = H_GRP * m_head_bytes;                                // 512 B
    constexpr std::uint32_t total_slm = q_slm_bytes + s_slm_bytes + p_slm_bytes + m_slm_bytes; // 49,664 B
    constexpr std::uint32_t s_off = q_slm_bytes;
    constexpr std::uint32_t p_off = s_off + s_slm_bytes;
    constexpr std::uint32_t m_off = p_off + p_slm_bytes;

    const auto q_blocks = (rows + MQ - 1) / MQ;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(mla_nope + mla_rope));

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({q_blocks, (heads / H_GRP) * wg_threads}, {1, wg_threads}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const auto q_blk = item.get_group(0);
                const auto head_grp = item.get_group(1);
                const auto tid = item.get_local_id(1);
                const auto hg = tid / sub_threads; // 0 or 1
                const auto lt = tid % sub_threads; // 0..7
                const auto head0 = head_grp * H_GRP;
                const auto head = head0 + hg;
                const auto q_base = q_blk * MQ;
                const std::uint32_t q_off_hg = static_cast<std::uint32_t>(hg) * q_head_bytes;
                const std::uint32_t s_off_hg = s_off + static_cast<std::uint32_t>(hg) * s_head_bytes;
                const std::uint32_t p_off_hg = p_off + static_cast<std::uint32_t>(hg) * p_head_bytes;
                const std::uint32_t m_off_hg = m_off + static_cast<std::uint32_t>(hg) * m_head_bytes;

                // Load Q[2 heads x 16 queries, 576] once into Q_slm VNNI layout.
                {
                    const es::simd<std::uint32_t, 8> kp_idx(0, 1);
                    for (int qi = 0; qi < 2; ++qi) {
                        const int r = static_cast<int>(lt) * 2 + qi;
                        const std::size_t qr = q_base + r;
                        if (qr < rows) {
                            const float* qa_src = q_abs + head * latent_head_stride + qr * mla_latent;
                            for (int kt = 0; kt < 32; ++kt) {
                                es::simd<float, 16> vf = es::block_load<float, 16>(qa_src + kt * 16);
                                es::simd<xmx::Activation, 16> vb = vf;
                                auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                                const std::uint32_t base_dw = q_off_hg + (static_cast<std::uint32_t>(kt) * 128u + r) * 4u;
                                es::slm_scatter<std::uint32_t, 8>(base_dw + kp_idx * 64u, pairs);
                            }
                            const float* qr_src = q_rot + (qr * heads + head) * mla_rope;
                            for (int c = 0; c < 4; ++c) {
                                const int kt = 32 + c;
                                es::simd<float, 16> vf = es::block_load<float, 16>(qr_src + c * 16);
                                es::simd<xmx::Activation, 16> vb = vf;
                                auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                                const std::uint32_t base_dw = q_off_hg + (static_cast<std::uint32_t>(kt) * 128u + r) * 4u;
                                es::slm_scatter<std::uint32_t, 8>(base_dw + kp_idx * 64u, pairs);
                            }
                        } else {
                            es::simd<std::uint32_t, 8> z(0u);
                            for (int kt = 0; kt < k_tiles_total; ++kt) {
                                const std::uint32_t base_dw = q_off_hg + (static_cast<std::uint32_t>(kt) * 128u + r) * 4u;
                                es::slm_scatter<std::uint32_t, 8>(base_dw + kp_idx * 64u, z);
                            }
                        }
                    }
                }
                es::barrier();

                // Each thread owns 4 N-tiles (64 cols of 512) across 2 x 8 query rows for its head.
                es::simd<float, 2 * 4 * 8 * 16> o_acc(0.0f);
                float row_max0 = neg_inf;
                float row_max1 = neg_inf;
                float row_sum0 = 0.0f;
                float row_sum1 = 0.0f;

                const std::size_t q_last = std::min<std::size_t>(q_base + MQ - 1, rows - 1);
                const std::size_t max_visible = first_tokens + q_last;

                for (std::size_t t_base = 0; t_base < max_visible; t_base += NK) {
                    // 1. K[4 keys per thread, 576] x Q^T[576, 16 queries] for BOTH heads (2x less KV load/dequant!).
                    const std::size_t key_base = t_base + tid * 4;
                    es::simd<float, 4 * 16> s_t0(0.0f), s_t1(0.0f);
                    if (key_base < max_visible) {
                        const int valid_k = static_cast<int>(std::min<std::size_t>(4, max_visible - key_base));
                        for (int kt64 = 0; kt64 < 9; ++kt64) {
                            es::simd<xmx::Activation, 4 * 64> ak_blk(xmx::Activation(0.0f));
                            for (int kr = 0; kr < valid_k; ++kr) {
                                es::simd<float, 64> vf;
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + (key_base + kr) * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + kt64 * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + kt64 * 64);
                                    vf = qv;
                                    vf *= sc;
                                } else {
                                    vf = es::block_load<float, 64>(cache_fp + (key_base + kr) * mla_cache_width + kt64 * 64);
                                }
                                ak_blk.template select<64, 1>(kr * 64) = vf;
                            }
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int kt = kt64 * 4 + sub;
                                es::simd<xmx::Activation, 4 * 16> ak;
                                #pragma unroll
                                for (int kr = 0; kr < 4; ++kr) {
                                    ak.template select<16, 1>(kr * 16) = ak_blk.template select<16, 1>(kr * 64 + sub * 16);
                                }
                                const std::uint32_t bq_off0 = static_cast<std::uint32_t>(kt) * 128u * 4u;
                                es::simd<std::uint32_t, 128> bq_u0;
                                bq_u0.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(bq_off0);
                                bq_u0.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(bq_off0 + 256);
                                auto bq0 = bq_u0.template bit_cast_view<xmx::Activation>().read();
                                s_t0 = es::xmx::dpas<8, 4, float, float, xmx::Activation, xmx::Activation,
                                                     es::xmx::dpas_argument_type::bf16,
                                                     es::xmx::dpas_argument_type::bf16>(s_t0, bq0, ak);

                                const std::uint32_t bq_off1 = q_head_bytes + bq_off0;
                                es::simd<std::uint32_t, 128> bq_u1;
                                bq_u1.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(bq_off1);
                                bq_u1.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(bq_off1 + 256);
                                auto bq1 = bq_u1.template bit_cast_view<xmx::Activation>().read();
                                s_t1 = es::xmx::dpas<8, 4, float, float, xmx::Activation, xmx::Activation,
                                                     es::xmx::dpas_argument_type::bf16,
                                                     es::xmx::dpas_argument_type::bf16>(s_t1, bq1, ak);
                            }
                        }
                    }
                    // Write S_t0, S_t1[4 keys, 16 queries] transposed into S_slm[hg=0..1][q=16][k=64].
                    for (int q = 0; q < MQ; ++q) {
                        es::simd<float, 4> col0 = s_t0.template select<4, 16>(q).read();
                        es::slm_block_store<float, 4>(s_off + (q * NK + static_cast<int>(tid) * 4) * 4, col0);
                        es::simd<float, 4> col1 = s_t1.template select<4, 16>(q).read();
                        es::slm_block_store<float, 4>(s_off + s_head_bytes + (q * NK + static_cast<int>(tid) * 4) * 4, col1);
                    }
                    es::barrier();

                    // 2. Online softmax: each thread processes 2 queries `r = lt*2 + {0, 1}` of its head over NK=64 keys.
                    const es::simd<std::uint32_t, NK> k_idx(0, 1);
                    for (int qi = 0; qi < 2; ++qi) {
                        const int r = static_cast<int>(lt) * 2 + qi;
                        const std::size_t visible = first_tokens + q_base + r;
                        es::simd<float, NK> scores = es::slm_block_load<float, NK>(s_off_hg + r * NK * 4);
                        scores *= inv_sqrt_d;
                        es::simd_mask<NK> masked = (t_base + k_idx) >= visible;
                        scores.merge(neg_inf, masked);

                        float tile_max = es::hmax<float>(scores);
                        float old_max = qi == 0 ? row_max0 : row_max1;
                        float new_max = tile_max > old_max ? tile_max : old_max;
                        float alpha = (old_max == neg_inf || new_max == neg_inf) ? 0.0f : es::exp(old_max - new_max);
                        es::simd<float, NK> probs(0.0f);
                        if (new_max != neg_inf) {
                            probs = es::exp(scores - new_max);
                            probs.merge(0.0f, masked);
                        }
                        auto s32 = probs.template select<32, 1>(0) + probs.template select<32, 1>(32);
                        auto s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
                        auto s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
                        float tile_sum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) tile_sum += s8[j];
                        if (qi == 0) {
                            row_sum0 = row_sum0 * alpha + tile_sum;
                            row_max0 = new_max;
                        } else {
                            row_sum1 = row_sum1 * alpha + tile_sum;
                            row_max1 = new_max;
                        }

                        es::simd<xmx::Activation, NK> p_bf = probs;
                        es::slm_block_store<xmx::Activation, NK>(p_off_hg + r * NK * 2, p_bf);
                        es::simd<float, 4> meta_v(0.0f);
                        meta_v[0] = alpha;
                        meta_v[1] = qi == 0 ? row_sum0 : row_sum1;
                        es::slm_block_store<float, 4>(m_off_hg + r * 16, meta_v);
                    }
                    es::barrier();

                    // 3. Rescale O_acc across 16 rows and accumulate P[16, 64] x V[64, 512] via XMX DPAS (L1-shared V across 2 heads).
                    for (int r = 0; r < MQ; ++r) {
                        const float alpha = es::slm_block_load<float, 4>(m_off_hg + r * 16)[0];
                        const int qb = r / 8;
                        const int lr = r % 8;
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            o_acc.template select<16, 1>((qb * 4 * 8 + n * 8 + lr) * 16) *= alpha;
                        }
                    }

                    const int col_base = static_cast<int>(lt) * 64;
                    for (int kt_v = 0; kt_v < 4; ++kt_v) {
                        const std::size_t key_start = t_base + kt_v * 16;
                        if (key_start >= max_visible) break;
                        es::simd<xmx::Activation, 8 * 16> ap0, ap1;
                        #pragma unroll
                        for (int lr = 0; lr < 8; ++lr) {
                            ap0.template select<16, 1>(lr * 16) =
                                es::slm_block_load<xmx::Activation, 16>(p_off_hg + (lr * NK + kt_v * 16) * 2);
                            ap1.template select<16, 1>(lr * 16) =
                                es::slm_block_load<xmx::Activation, 16>(p_off_hg + ((8 + lr) * NK + kt_v * 16) * 2);
                        }
                        es::simd<xmx::Activation, 4 * 16 * 16> bv;
                        #pragma unroll
                        for (int kp = 0; kp < 8; ++kp) {
                            const std::size_t k0 = key_start + kp * 2;
                            const std::size_t k1 = k0 + 1;
                            es::simd<xmx::Activation, 64> vb0(xmx::Activation(0.0f));
                            es::simd<xmx::Activation, 64> vb1(xmx::Activation(0.0f));
                            if (k0 < max_visible) {
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + k0 * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + static_cast<int>(lt) * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + col_base);
                                    es::simd<float, 64> vf = qv;
                                    vb0 = vf * sc;
                                } else {
                                    vb0 = es::block_load<float, 64>(cache_fp + k0 * mla_cache_width + col_base);
                                }
                            }
                            if (k1 < max_visible) {
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + k1 * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + static_cast<int>(lt) * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + col_base);
                                    es::simd<float, 64> vf = qv;
                                    vb1 = vf * sc;
                                } else {
                                    vb1 = es::block_load<float, 64>(cache_fp + k1 * mla_cache_width + col_base);
                                }
                            }
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                auto dst = bv.template select<32, 1>(n * 256 + kp * 32);
                                dst.template select<16, 2>(0) = vb0.template select<16, 1>(n * 16);
                                dst.template select<16, 2>(1) = vb1.template select<16, 1>(n * 16);
                            }
                        }
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            auto bvn = bv.template select<16 * 16, 1>(n * 256).read();
                            auto o0 = o_acc.template select<8 * 16, 1>(n * 8 * 16);
                            o0 = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                               es::xmx::dpas_argument_type::bf16,
                                               es::xmx::dpas_argument_type::bf16>(o0.read(), bvn, ap0);
                            auto o1 = o_acc.template select<8 * 16, 1>((4 + n) * 8 * 16);
                            o1 = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                               es::xmx::dpas_argument_type::bf16,
                                               es::xmx::dpas_argument_type::bf16>(o1.read(), bvn, ap1);
                        }
                    }
                    es::barrier();
                }

                const int col_base = static_cast<int>(lt) * 64;
                const bool ctx_aligned = (reinterpret_cast<std::uintptr_t>(context) % 16 == 0) &&
                                         (latent_head_stride % 4 == 0);
                es::simd<std::uint32_t, 16> lanes(0, 1);
                for (int r = 0; r < MQ; ++r) {
                    const std::size_t qr = q_base + r;
                    if (qr >= rows) break;
                    const float denom = es::slm_block_load<float, 4>(m_off_hg + r * 16)[1];
                    const float inv_sum = 1.0f / denom;
                    const int qb = r / 8;
                    const int lr = r % 8;
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        es::simd<float, 16> val =
                            o_acc.template select<16, 1>((qb * 4 * 8 + n * 8 + lr) * 16).read() * inv_sum;
                        float* dst = context + head * latent_head_stride + qr * mla_latent + col_base + n * 16;
                        if (ctx_aligned) {
                            es::block_store<float, 16>(dst, val);
                        } else {
                            es::scatter<float, 16>(dst, lanes * sizeof(float), val);
                        }
                    }
                }
            });
    });
}

// Xe2 ESIMD XMX Flash-MLA Decode: groups 16 heads per work-group (2 WGs/partition, L2-shared KV)
// with Split-K over seq_len (<= 128 partitions) to eliminate the 64x KV re-read bottleneck at 32K..1M ctx.
template <bool Int8>
static sycl::event mla_context_decode_xmx_impl(sycl::queue& queue, std::size_t tokens,
                                               const float* q_abs, const float* q_rot,
                                               const float* cache_fp, const std::int8_t* cache_i8,
                                               float* scratch, float* context,
                                               const Events& deps, std::size_t head_stride) {
    if (!tokens || tokens > context_limit) {
        throw std::invalid_argument("invalid MLA XMX decode context");
    }
    constexpr int MH = 16;   // 16 heads per WG (2 WGs cover all 32 heads)
    constexpr int NK = 64;   // 64 KV tokens per tile
    constexpr int wg_threads = 8;
    constexpr int k_tiles_total = mla_cache_width / 16;                                // 36
    constexpr std::uint32_t q_slm_bytes = k_tiles_total * 8 * MH * sizeof(std::uint32_t); // 18,432 B
    constexpr std::uint32_t s_slm_bytes = MH * NK * sizeof(float);                        // 4,096 B
    constexpr std::uint32_t p_slm_bytes = MH * NK * sizeof(xmx::Activation);              // 2,048 B
    constexpr std::uint32_t m_slm_bytes = MH * 4 * sizeof(float);                         // 256 B
    constexpr std::uint32_t total_slm = q_slm_bytes + s_slm_bytes + p_slm_bytes + m_slm_bytes; // 24,832 B
    constexpr std::uint32_t s_off = q_slm_bytes;
    constexpr std::uint32_t p_off = s_off + s_slm_bytes;
    constexpr std::uint32_t m_off = p_off + p_slm_bytes;

    const auto max_parts = partitions(tokens);
    const std::size_t num_parts = std::min<std::size_t>(max_parts, 128);
    const std::size_t part_tokens = (tokens + num_parts - 1) / num_parts;
    const float inv_sqrt_d = 1.0f / std::sqrt(static_cast<float>(mla_nope + mla_rope));

    auto partial = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(
            sycl::nd_range<2>({num_parts, (heads / MH) * wg_threads}, {1, wg_threads}),
            [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                es::slm_init<total_slm>();
                const auto part = item.get_group(0);
                const auto hb = item.get_group(1); // 0 or 1
                const auto tid = item.get_local_id(1);
                const auto h_base = hb * MH;
                const std::size_t p_begin = part * part_tokens;
                const std::size_t p_end = std::min<std::size_t>(p_begin + part_tokens, tokens);

                if (p_begin >= p_end) {
                    if (tid == 0) {
                        for (int r = 0; r < MH; ++r) {
                            auto* out = scratch + ((h_base + r) * num_parts + part) * (mla_latent + 2);
                            out[mla_latent] = neg_inf;
                            out[mla_latent + 1] = 0.0f;
                        }
                    }
                    return;
                }

                // Load Q[16 heads, 576] once into Q_slm VNNI layout [kt=36][kp=8][h_lane=16] uint32_t.
                {
                    const es::simd<std::uint32_t, 8> kp_idx(0, 1);
                    for (int qi = 0; qi < 2; ++qi) {
                        const int r = static_cast<int>(tid) * 2 + qi;
                        const std::size_t h = h_base + r;
                        const float* qa_src = q_abs + h * head_stride;
                        for (int kt = 0; kt < 32; ++kt) {
                            es::simd<float, 16> vf = es::block_load<float, 16>(qa_src + kt * 16);
                            es::simd<xmx::Activation, 16> vb = vf;
                            auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                            const std::uint32_t base_dw = (static_cast<std::uint32_t>(kt) * 128u + r) * 4u;
                            es::slm_scatter<std::uint32_t, 8>(base_dw + kp_idx * 64u, pairs);
                        }
                        const float* qr_src = q_rot + h * mla_rope;
                        for (int c = 0; c < 4; ++c) {
                            const int kt = 32 + c;
                            es::simd<float, 16> vf = es::block_load<float, 16>(qr_src + c * 16);
                            es::simd<xmx::Activation, 16> vb = vf;
                            auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                            const std::uint32_t base_dw = (static_cast<std::uint32_t>(kt) * 128u + r) * 4u;
                            es::slm_scatter<std::uint32_t, 8>(base_dw + kp_idx * 64u, pairs);
                        }
                    }
                }
                es::barrier();

                es::simd<float, 2 * 4 * 8 * 16> o_acc(0.0f);
                float row_max0 = neg_inf;
                float row_max1 = neg_inf;
                float row_sum0 = 0.0f;
                float row_sum1 = 0.0f;

                for (std::size_t t_base = p_begin; t_base < p_end; t_base += NK) {
                    const std::size_t key_base = t_base + tid * 8;
                    es::simd<float, 8 * 16> s_t(0.0f);
                    if (key_base < p_end) {
                        const int valid_k = static_cast<int>(std::min<std::size_t>(8, p_end - key_base));
                        for (int kt64 = 0; kt64 < 9; ++kt64) {
                            es::simd<xmx::Activation, 8 * 64> ak_blk(xmx::Activation(0.0f));
                            for (int kr = 0; kr < valid_k; ++kr) {
                                es::simd<float, 64> vf;
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + (key_base + kr) * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + kt64 * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + kt64 * 64);
                                    vf = qv;
                                    vf *= sc;
                                } else {
                                    vf = es::block_load<float, 64>(cache_fp + (key_base + kr) * mla_cache_width + kt64 * 64);
                                }
                                ak_blk.template select<64, 1>(kr * 64) = vf;
                            }
                            #pragma unroll
                            for (int sub = 0; sub < 4; ++sub) {
                                const int kt = kt64 * 4 + sub;
                                es::simd<xmx::Activation, 8 * 16> ak;
                                #pragma unroll
                                for (int kr = 0; kr < 8; ++kr) {
                                    ak.template select<16, 1>(kr * 16) = ak_blk.template select<16, 1>(kr * 64 + sub * 16);
                                }
                                const std::uint32_t bq_off = static_cast<std::uint32_t>(kt) * 128u * 4u;
                                es::simd<std::uint32_t, 128> bq_u;
                                bq_u.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(bq_off);
                                bq_u.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(bq_off + 256);
                                auto bq = bq_u.template bit_cast_view<xmx::Activation>().read();
                                s_t = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                                    es::xmx::dpas_argument_type::bf16,
                                                    es::xmx::dpas_argument_type::bf16>(s_t, bq, ak);
                            }
                        }
                    }
                    for (int h = 0; h < MH; ++h) {
                        es::simd<float, 8> col = s_t.template select<8, 16>(h).read();
                        es::slm_block_store<float, 8>(s_off + (h * NK + static_cast<int>(tid) * 8) * 4, col);
                    }
                    es::barrier();

                    const es::simd<std::uint32_t, NK> k_idx(0, 1);
                    for (int qi = 0; qi < 2; ++qi) {
                        const int r = static_cast<int>(tid) * 2 + qi;
                        es::simd<float, NK> scores = es::slm_block_load<float, NK>(s_off + r * NK * 4);
                        scores *= inv_sqrt_d;
                        es::simd_mask<NK> masked = (t_base + k_idx) >= p_end;
                        scores.merge(neg_inf, masked);

                        float tile_max = es::hmax<float>(scores);
                        float old_max = qi == 0 ? row_max0 : row_max1;
                        float new_max = tile_max > old_max ? tile_max : old_max;
                        float alpha = (old_max == neg_inf || new_max == neg_inf) ? 0.0f : es::exp(old_max - new_max);
                        es::simd<float, NK> probs(0.0f);
                        if (new_max != neg_inf) {
                            probs = es::exp(scores - new_max);
                            probs.merge(0.0f, masked);
                        }
                        auto s32 = probs.template select<32, 1>(0) + probs.template select<32, 1>(32);
                        auto s16 = s32.template select<16, 1>(0) + s32.template select<16, 1>(16);
                        auto s8 = s16.template select<8, 1>(0) + s16.template select<8, 1>(8);
                        float tile_sum = 0.0f;
                        #pragma unroll
                        for (int j = 0; j < 8; ++j) tile_sum += s8[j];
                        if (qi == 0) {
                            row_sum0 = row_sum0 * alpha + tile_sum;
                            row_max0 = new_max;
                        } else {
                            row_sum1 = row_sum1 * alpha + tile_sum;
                            row_max1 = new_max;
                        }

                        es::simd<xmx::Activation, NK> p_bf = probs;
                        es::slm_block_store<xmx::Activation, NK>(p_off + r * NK * 2, p_bf);
                        es::simd<float, 4> meta_v(0.0f);
                        meta_v[0] = alpha;
                        meta_v[1] = qi == 0 ? row_max0 : row_max1;
                        meta_v[2] = qi == 0 ? row_sum0 : row_sum1;
                        es::slm_block_store<float, 4>(m_off + r * 16, meta_v);
                    }
                    es::barrier();

                    for (int r = 0; r < MH; ++r) {
                        const float alpha = es::slm_block_load<float, 4>(m_off + r * 16)[0];
                        const int qb = r / 8;
                        const int lr = r % 8;
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            o_acc.template select<16, 1>((qb * 4 * 8 + n * 8 + lr) * 16) *= alpha;
                        }
                    }

                    const int col_base = static_cast<int>(tid) * 64;
                    for (int kt_v = 0; kt_v < 4; ++kt_v) {
                        const std::size_t key_start = t_base + kt_v * 16;
                        if (key_start >= p_end) break;
                        es::simd<xmx::Activation, 8 * 16> ap0, ap1;
                        #pragma unroll
                        for (int lr = 0; lr < 8; ++lr) {
                            ap0.template select<16, 1>(lr * 16) =
                                es::slm_block_load<xmx::Activation, 16>(p_off + (lr * NK + kt_v * 16) * 2);
                            ap1.template select<16, 1>(lr * 16) =
                                es::slm_block_load<xmx::Activation, 16>(p_off + ((8 + lr) * NK + kt_v * 16) * 2);
                        }
                        es::simd<xmx::Activation, 4 * 16 * 16> bv;
                        #pragma unroll
                        for (int kp = 0; kp < 8; ++kp) {
                            const std::size_t k0 = key_start + kp * 2;
                            const std::size_t k1 = k0 + 1;
                            es::simd<xmx::Activation, 64> vb0(xmx::Activation(0.0f));
                            es::simd<xmx::Activation, 64> vb1(xmx::Activation(0.0f));
                            if (k0 < p_end) {
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + k0 * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + static_cast<int>(tid) * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + col_base);
                                    es::simd<float, 64> vf = qv;
                                    vb0 = vf * sc;
                                } else {
                                    vb0 = es::block_load<float, 64>(cache_fp + k0 * mla_cache_width + col_base);
                                }
                            }
                            if (k1 < p_end) {
                                if constexpr (Int8) {
                                    const auto* row_ptr = cache_i8 + k1 * mla_i8_row_bytes;
                                    const float sc = *reinterpret_cast<const float*>(row_ptr + mla_cache_width + static_cast<int>(tid) * sizeof(float));
                                    es::simd<std::int8_t, 64> qv = es::block_load<std::int8_t, 64>(row_ptr + col_base);
                                    es::simd<float, 64> vf = qv;
                                    vb1 = vf * sc;
                                } else {
                                    vb1 = es::block_load<float, 64>(cache_fp + k1 * mla_cache_width + col_base);
                                }
                            }
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                auto dst = bv.template select<32, 1>(n * 256 + kp * 32);
                                dst.template select<16, 2>(0) = vb0.template select<16, 1>(n * 16);
                                dst.template select<16, 2>(1) = vb1.template select<16, 1>(n * 16);
                            }
                        }
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            auto bvn = bv.template select<16 * 16, 1>(n * 256).read();
                            auto o0 = o_acc.template select<8 * 16, 1>(n * 8 * 16);
                            o0 = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                               es::xmx::dpas_argument_type::bf16,
                                               es::xmx::dpas_argument_type::bf16>(o0.read(), bvn, ap0);
                            auto o1 = o_acc.template select<8 * 16, 1>((4 + n) * 8 * 16);
                            o1 = es::xmx::dpas<8, 8, float, float, xmx::Activation, xmx::Activation,
                                               es::xmx::dpas_argument_type::bf16,
                                               es::xmx::dpas_argument_type::bf16>(o1.read(), bvn, ap1);
                        }
                    }
                    es::barrier();
                }

                const int col_base = static_cast<int>(tid) * 64;
                for (int r = 0; r < MH; ++r) {
                    const int qb = r / 8;
                    const int lr = r % 8;
                    float* out = scratch + ((h_base + r) * num_parts + part) * (mla_latent + 2);
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        es::simd<float, 16> val =
                            o_acc.template select<16, 1>((qb * 4 * 8 + n * 8 + lr) * 16).read();
                        es::block_store<float, 16>(out + col_base + n * 16, val);
                    }
                    if (tid == 0) {
                        auto meta_v = es::slm_block_load<float, 4>(m_off + r * 16);
                        out[mla_latent] = meta_v[1];
                        out[mla_latent + 1] = meta_v[2];
                    }
                }
            });
    });

    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(partial);
        sycl::local_accessor<float, 1> factors(num_parts, handler);
        handler.parallel_for(sycl::nd_range<1>(heads * wg_width, wg_width), [=](sycl::nd_item<1> item) {
            const auto head = item.get_group_linear_id();
            const auto lane = item.get_local_linear_id();
            const auto group = item.get_group();
            const auto* parts = scratch + head * num_parts * (mla_latent + 2);
            float local_max = neg_inf;
            for (std::size_t p = lane; p < num_parts; p += wg_width) {
                local_max = sycl::fmax(local_max, parts[p * (mla_latent + 2) + mla_latent]);
            }
            const float maximum = sycl::reduce_over_group(group, local_max, sycl::maximum<float>());
            float total = 0.0f;
            for (std::size_t p = lane; p < num_parts; p += wg_width) {
                const auto* part = parts + p * (mla_latent + 2);
                const float factor = (part[mla_latent] == neg_inf) ? 0.0f : sycl::exp(part[mla_latent] - maximum);
                factors[p] = factor;
                total = sycl::fma(factor, part[mla_latent + 1], total);
            }
            const float denominator = sycl::reduce_over_group(group, total, sycl::plus<float>());
            sycl::group_barrier(group);
            for (std::size_t j = lane; j < mla_latent; j += wg_width) {
                float result = 0.0f;
                for (std::size_t p = 0; p < num_parts; ++p) {
                    result = sycl::fma(factors[p], parts[p * (mla_latent + 2) + j], result);
                }
                context[head * head_stride + j] = result / denominator;
            }
        });
    });
}

sycl::event mla_context_batch_xmx(sycl::queue& queue, std::size_t first_tokens, std::size_t rows, const float* q_abs,
                                  const float* q_rot, const float* cache, float* context,
                                  const Events& deps, std::size_t latent_head_stride) {
    return mla_context_batch_xmx_impl<false>(queue, first_tokens, rows, q_abs, q_rot, cache, nullptr,
                                             context, deps, latent_head_stride);
}

sycl::event mla_context_batch_xmx_i8(sycl::queue& queue, std::size_t first_tokens, std::size_t rows, const float* q_abs,
                                     const float* q_rot, const std::int8_t* cache, float* context,
                                     const Events& deps, std::size_t latent_head_stride) {
    return mla_context_batch_xmx_impl<true>(queue, first_tokens, rows, q_abs, q_rot, nullptr, cache,
                                            context, deps, latent_head_stride);
}

sycl::event mla_context_i8(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                           const float* q_rot, const std::int8_t* cache, float* scratch, float* context,
                           const Events& deps, std::size_t latent_head_stride) {
    if (tokens >= 64) {
        return mla_context_decode_xmx_impl<true>(queue, tokens, q_abs, q_rot, nullptr, cache,
                                                 scratch, context, deps, latent_head_stride);
    }
    return mla_context_impl(queue, tokens, q_abs, q_rot, cache, scratch, context, deps, latent_head_stride);
}

sycl::event mla_context_i4(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                           const float* q_rot, const std::uint32_t* cache, float* scratch, float* context,
                           const Events& deps, std::size_t latent_head_stride) {
    return mla_context_impl(queue, tokens, q_abs, q_rot, cache, scratch, context, deps, latent_head_stride);
}

sycl::event mla_gate(sycl::queue& queue, const float* gate, float* projected_values, const Events& deps) {
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(heads * mla_value), [=](sycl::id<1> i) {
            projected_values[i] *= sigmoid(gate[i[0] / mla_value]);
        });
    });
}

sycl::event mla_gate_transpose(sycl::queue& queue, std::size_t rows, const float* gate,
                               const float* head_major_values, float* token_major_values, const Events& deps) {
    const auto size = checked_mul(rows, heads * mla_value);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(size), [=](sycl::id<1> idx) {
            const auto i = idx[0], token = i / (heads * mla_value), head = i / mla_value % heads;
            const auto at = (head * rows + token) * mla_value + i % mla_value;
            token_major_values[i] = head_major_values[at] * sigmoid(gate[token * heads + head]);
        });
    });
}

sycl::event router_logits(sycl::queue& queue, std::size_t tokens, std::size_t input_width,
                          const float* input, const float* weights, float* logits, const Events& deps) {
    const auto rows = checked_mul(tokens, expert_count);
    checked_mul(tokens, input_width);
    checked_mul(expert_count, input_width);
    if (tokens >= 16 && input_width % 16 == 0) {
        // Battlemage Xe2 ESIMD XMX BF16 DPAS router: 4x4 WG (64 tokens x 128 experts), FP32 accumulation.
        constexpr int M_DPAS = 8, MR = 2, NR = 2, WG_M = 4, WG_N = 4;
        constexpr int m_block = MR * M_DPAS;     // 16 tokens/thread
        constexpr int wg_rows = WG_M * m_block;  // 64 tokens/wg
        constexpr int wg_ntiles = WG_N * NR;     // 8 N-tiles (128 experts)/wg
        constexpr int wg_cols = wg_ntiles * 16;  // 128 experts/wg
        constexpr std::uint32_t a_slm_bytes = wg_rows * 16u * sizeof(xmx::Activation);   // 2048 B
        constexpr std::uint32_t b_slm_bytes = wg_ntiles * 128u * sizeof(std::uint32_t);  // 4096 B
        const auto m_wgs = (tokens + wg_rows - 1) / wg_rows;
        const auto n_wgs = expert_count / wg_cols; // 512 / 128 = 4
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(
                sycl::nd_range<2>({m_wgs * WG_M, n_wgs * WG_N}, {WG_M, WG_N}),
                [=](sycl::nd_item<2> item) SYCL_ESIMD_KERNEL {
                    es::slm_init<a_slm_bytes + b_slm_bytes>();
                    const auto tm = item.get_local_id(0);
                    const auto tn = item.get_local_id(1);
                    const auto tid = tm * WG_N + tn;
                    const auto row_wg = item.get_group(0) * wg_rows;
                    const auto col_wg = item.get_group(1) * wg_cols;
                    const auto row = row_wg + tm * m_block;
                    const bool active_row = row < tokens;
                    const bool has_hi = row + M_DPAS < tokens;

                    es::simd<float, MR * NR * M_DPAS * 16> acc(0.0f);
                    const es::simd<std::uint32_t, 8> kp_idx(0, 1);

                    for (std::size_t k = 0; k < input_width; k += 16) {
                        // Cooperative load A: 64 rows / 16 threads = 4 rows/thread
                        #pragma unroll
                        for (int ar = 0; ar < 4; ++ar) {
                            const auto lr = tid * 4 + ar;
                            const auto gr = row_wg + lr;
                            es::simd<xmx::Activation, 16> av(xmx::Activation(0.0f));
                            if (gr < tokens) {
                                es::simd<float, 16> vf = es::block_load<float, 16>(input + gr * input_width + k);
                                av = vf;
                            }
                            es::slm_block_store<xmx::Activation, 16>(static_cast<std::uint32_t>(lr * 32u), av);
                        }
                        // Cooperative load B: 128 expert rows / 16 threads = 8 rows/thread -> VNNI in SLM
                        #pragma unroll
                        for (int er = 0; er < 8; ++er) {
                            const auto lc = tid * 8 + er;
                            const auto gc = col_wg + lc;
                            es::simd<float, 16> vf = es::block_load<float, 16>(weights + gc * input_width + k);
                            es::simd<xmx::Activation, 16> vb = vf;
                            auto pairs = vb.template bit_cast_view<std::uint32_t>().read();
                            const std::uint32_t nt = static_cast<std::uint32_t>(lc / 16);
                            const std::uint32_t nl = static_cast<std::uint32_t>(lc % 16);
                            const std::uint32_t base_b = a_slm_bytes + (nt * 128u + nl) * 4u;
                            es::slm_scatter<std::uint32_t, 8>(base_b + kp_idx * 64u, pairs);
                        }
                        es::barrier();

                        if (active_row) {
                            auto a_lo = es::slm_block_load<xmx::Activation, M_DPAS * 16>(
                                static_cast<std::uint32_t>((tm * m_block) * 32u));
                            es::simd<xmx::Activation, M_DPAS * 16> a_hi;
                            if (has_hi) {
                                a_hi = es::slm_block_load<xmx::Activation, M_DPAS * 16>(
                                    static_cast<std::uint32_t>((tm * m_block + M_DPAS) * 32u));
                            }
                            #pragma unroll
                            for (int n = 0; n < NR; ++n) {
                                const std::uint32_t b_off = a_slm_bytes + static_cast<std::uint32_t>((tn * NR + n) * 512u);
                                es::simd<std::uint32_t, 128> bu;
                                bu.template select<64, 1>(0) = es::slm_block_load<std::uint32_t, 64>(b_off);
                                bu.template select<64, 1>(64) = es::slm_block_load<std::uint32_t, 64>(b_off + 256u);
                                auto bw = bu.template bit_cast_view<xmx::Activation>().read();
                                auto c0 = acc.template select<M_DPAS * 16, 1>(n * M_DPAS * 16);
                                c0 = es::xmx::dpas<8, M_DPAS, float, float, xmx::Activation, xmx::Activation,
                                                   es::xmx::dpas_argument_type::bf16,
                                                   es::xmx::dpas_argument_type::bf16>(c0.read(), bw, a_lo);
                                if (has_hi) {
                                    auto c1 = acc.template select<M_DPAS * 16, 1>((NR + n) * M_DPAS * 16);
                                    c1 = es::xmx::dpas<8, M_DPAS, float, float, xmx::Activation, xmx::Activation,
                                                       es::xmx::dpas_argument_type::bf16,
                                                       es::xmx::dpas_argument_type::bf16>(c1.read(), bw, a_hi);
                                }
                            }
                        }
                        es::barrier();
                    }

                    if (!active_row) return;
                    #pragma unroll
                    for (int m = 0; m < MR; ++m) {
                        if (m == 1 && !has_hi) break;
                        const auto rbase = row + m * M_DPAS;
                        #pragma unroll
                        for (int r = 0; r < M_DPAS; ++r) {
                            if (rbase + r < tokens) {
                                #pragma unroll
                                for (int n = 0; n < NR; ++n) {
                                    const int idx = ((m * NR + n) * M_DPAS + r) * 16;
                                    es::simd<float, 16> val = acc.template select<16, 1>(idx).read();
                                    es::block_store<float, 16>(
                                        logits + (rbase + r) * expert_count + col_wg + (tn * NR + n) * 16, val);
                                }
                            }
                        }
                    }
                });
        });
    }
    if (tokens >= 8) {
        // Tile 8 tokens x 8 experts per 128-thread WG (8 sub-groups of 16), reusing
        // each token activation and router weight 8x in registers/SLM.
        constexpr std::size_t TM = 8, TN = 8;
        const auto m_tiles = (tokens + TM - 1) / TM;
        const auto n_tiles = expert_count / TN; // 64
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            sycl::local_accessor<float, 1> ws(TN * sg_width, handler);
            handler.parallel_for(
                sycl::nd_range<2>({m_tiles, n_tiles * wg_width}, {1, wg_width}),
                [=](sycl::nd_item<2> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto t0 = item.get_group(0) * TM;
                    const auto e0 = item.get_group(1) * TN;
                    const auto sg = item.get_sub_group();
                    const auto sg_id = sg.get_group_linear_id(); // 0..7
                    const auto lane = sg.get_local_linear_id();  // 0..15
                    const auto token = t0 + sg_id;
                    const bool valid_t = token < tokens;
                    float acc[TN]{};
                    for (std::size_t k = 0; k < input_width; k += sg_width) {
                        const bool valid_k = k + lane < input_width;
                        const float xv = (valid_t && valid_k) ? input[token * input_width + k + lane] : 0.0f;
                        ws[sg_id * sg_width + lane] = valid_k ? weights[(e0 + sg_id) * input_width + k + lane] : 0.0f;
                        sycl::group_barrier(item.get_group());
                        #pragma unroll
                        for (std::size_t e = 0; e < TN; ++e) {
                            acc[e] = sycl::fma(xv, ws[e * sg_width + lane], acc[e]);
                        }
                        sycl::group_barrier(item.get_group());
                    }
                    #pragma unroll
                    for (std::size_t e = 0; e < TN; ++e) {
                        const float value = sycl::reduce_over_group(sg, acc[e], sycl::plus<float>());
                        if (sg.leader() && valid_t) {
                            logits[token * expert_count + e0 + e] = value;
                        }
                    }
                });
        });
    }

    if (input_width % 4 == 0) {
        const auto work = checked_mul(rows, sg_width);
        const auto width4 = input_width / 4;
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::nd_range<1>(work, wg_width),
                [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                    const auto sg = item.get_sub_group();
                    const auto row = item.get_global_linear_id() / sg_width;
                    const auto* x4 = reinterpret_cast<const sycl::float4*>(input + row / expert_count * input_width);
                    const auto* w4 = reinterpret_cast<const sycl::float4*>(weights + row % expert_count * input_width);
                    sycl::float4 dot4(0.0f);
                    for (std::size_t k = sg.get_local_linear_id(); k < width4; k += sg_width) {
                        dot4 = sycl::fma(x4[k], w4[k], dot4);
                    }
                    const float dot = dot4.x() + dot4.y() + dot4.z() + dot4.w();
                    const float value = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                    if (sg.leader()) {
                        logits[row] = value;
                    }
                });
        });
    }

    const auto work = checked_mul(rows, sg_width);
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::nd_range<1>(work, wg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto sg = item.get_sub_group();
                const auto row = item.get_global_linear_id() / sg_width;
                const auto* x = input + row / expert_count * input_width;
                const auto* w = weights + row % expert_count * input_width;
                float dot = 0.0f;
                for (std::size_t k = sg.get_local_linear_id(); k < input_width; k += sg_width) {
                    dot = sycl::fma(x[k], w[k], dot);
                }
                const float value = sycl::reduce_over_group(sg, dot, sycl::plus<float>());
                if (sg.leader()) {
                    logits[row] = value;
                }
            });
    });
}

sycl::event select_experts(sycl::queue& queue, std::size_t tokens, const float* logits,
                           const float* bias, Selection* selection, const Events& deps) {
    if (!tokens || tokens > context_limit) {
        throw std::invalid_argument("invalid Ling router token count");
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        sycl::local_accessor<float, 1> top_scores(router_groups * routes, handler);
        sycl::local_accessor<std::uint32_t, 1> top_ids(router_groups * routes, handler);
        handler.parallel_for(sycl::nd_range<1>(tokens * router_groups * sg_width, router_groups * sg_width),
            [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(sg_width)]] {
                const auto token = item.get_group_linear_id();
                const auto sg = item.get_sub_group();
                const auto group_index = sg.get_group_linear_id();
                const auto lane = sg.get_local_linear_id();
                const auto first = group_index * group_experts;
                const auto* input = logits + token * expert_count;
                float scores[group_experts / sg_width];
                for (std::size_t j = 0; j < group_experts / sg_width; ++j) {
                    const auto id = first + lane + j * sg_width;
                    scores[j] = sigmoid(input[id]) + bias[id];
                }
                for (std::size_t rank = 0; rank < routes; ++rank) {
                    std::size_t own = 0;
                    for (std::size_t j = 1; j < group_experts / sg_width; ++j) {
                        if (scores[j] > scores[own]) {
                            own = j;
                        }
                    }
                    const float best = sycl::reduce_over_group(sg, scores[own], sycl::maximum<float>());
                    auto id = static_cast<std::uint32_t>(first + lane + own * sg_width);
                    auto pick = sycl::reduce_over_group(sg, scores[own] == best ? id :
                        static_cast<std::uint32_t>(expert_count), sycl::minimum<std::uint32_t>());
                    if (sg.leader()) {
                        top_scores[group_index * routes + rank] = best;
                        top_ids[group_index * routes + rank] = pick;
                    }
                    if (pick == id) {
                        scores[own] = neg_inf;
                    }
                }
                sycl::group_barrier(item.get_group());
                if (item.get_local_linear_id() == 0) {
                    std::size_t group_cursor[keep_groups]{};
                    std::size_t chosen[keep_groups]{};
                    float group_scores[router_groups];
                    for (std::size_t g = 0; g < router_groups; ++g) {
                        group_scores[g] = top_scores[g * routes] + top_scores[g * routes + 1];
                    }
                    for (std::size_t i = 0; i < keep_groups; ++i) {
                        std::size_t g = 0;
                        for (std::size_t j = 1; j < router_groups; ++j) {
                            if (group_scores[j] > group_scores[g]) {
                                g = j;
                            }
                        }
                        chosen[i] = g;
                        group_scores[g] = neg_inf;
                    }
                    Selection out{};
                    float norm = 0.0f;
                    for (std::size_t i = 0; i < routes; ++i) {
                        std::size_t take = 0, idx = chosen[0] * routes + group_cursor[0];
                        for (std::size_t j = 1; j < keep_groups; ++j) {
                            const auto other = chosen[j] * routes + group_cursor[j];
                            if (top_scores[other] > top_scores[idx] ||
                                (top_scores[other] == top_scores[idx] && top_ids[other] < top_ids[idx])) {
                                take = j;
                                idx = other;
                            }
                        }
                        ++group_cursor[take];
                        out.id[i] = top_ids[idx];
                        if (out.id[i] < expert_count) {
                            out.weight[i] = sigmoid(input[out.id[i]]);
                        }
                        norm += out.weight[i];
                    }
                    for (auto& value : out.weight) {
                        value = 2.5f * value / (norm + 1e-20f);
                    }
                    selection[token] = out;
                }
            });
    });
}

sycl::event swiglu(sycl::queue& queue, const float* gate, const float* up,
                  xmx::Activation* inner, std::size_t elements, float limit,
                  SwiGluLimit mode, const Events& deps) {
    if (!elements || !(limit >= 0.0f)) {
        throw std::invalid_argument("invalid Ling SwiGLU shape or limit");
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(elements), [=](sycl::id<1> i) {
            inner[i] = xmx::Activation(activate(gate[i], up[i], limit, mode));
        });
    });
}

sycl::event expert_ffn(sycl::queue& queue, Expert expert, std::size_t rows,
                      std::size_t width, std::size_t intermediate, const xmx::Activation* input,
                      ExpertScratch scratch, float* output, float limit, SwiGluLimit mode,
                      const Events& deps, xmx::Dot dot, xmx::IntegerScratch* integer,
                      xmx::IntegerScratch* down_integer, bool input_prepared) {
    const auto n = checked_mul(rows, intermediate);
    if (dot != xmx::Dot::bf16 && integer && down_integer &&
        intermediate % xmx::group_k == 0 && expert.gate.bits == expert.up.bits &&
        expert.gate.bits != xmx::Bits::bf16 && expert.down.bits != xmx::Bits::bf16 &&
        (dot == xmx::Dot::subbyte || (expert.gate.bits == xmx::Bits::i8 && expert.down.bits == xmx::Bits::i8))) {
        Events prep = deps;
        if (!input_prepared) {
            prep = {xmx::prepare_integer(queue, rows, width, input, *integer, deps)};
        }
        std::array fjobs{xmx::FusedSwigluJob{expert.gate.packed, expert.up.packed, 0, 0, limit, rows}};
        auto fused = xmx::fused_swiglu_quant_indirect(
            queue, expert.gate.bits, rows, intermediate, width, fjobs, *integer, *down_integer,
            mode == SwiGluLimit::product, prep);
        std::array djobs{xmx::PreparedJob{expert.down.packed, output, 0, rows}};
        auto done = xmx::multiply_indirect_prepared(
            queue, expert.down.bits, rows, width, intermediate, djobs, *down_integer, {fused}, dot);
        down_integer->busy = done;
        integer->busy = fused;
        return done;
    }

    auto gate = (input_prepared && integer && dot != xmx::Dot::bf16 && expert.gate.bits != xmx::Bits::bf16)
        ? xmx::multiply_prepared(queue, expert.gate.bits, 1, rows, intermediate, width,
                                 expert.gate.packed, scratch.gate, 0, deps, dot, *integer)
        : xmx::multiply(queue, expert.gate.bits, rows, intermediate, width, input, expert.gate.packed,
                        scratch.gate, deps, dot, integer);
    auto up = (input_prepared && integer && dot != xmx::Dot::bf16 && expert.up.bits != xmx::Bits::bf16)
        ? xmx::multiply_prepared(queue, expert.up.bits, 1, rows, intermediate, width,
                                 expert.up.packed, scratch.up, 0, deps, dot, *integer)
        : xmx::multiply(queue, expert.up.bits, rows, intermediate, width, input, expert.up.packed,
                        scratch.up, deps, dot, integer);
    auto activation = swiglu(queue, scratch.gate, scratch.up, scratch.inner, n, limit, mode, {gate, up});
    return xmx::multiply(queue, expert.down.bits, rows, width, intermediate, scratch.inner, expert.down.packed,
                         output, {activation}, dot, integer);
}

sycl::event expert_ffn_batch(sycl::queue& queue, std::span<const ExpertJob> jobs, std::size_t rows,
                             std::size_t width, std::size_t intermediate, SwiGluLimit mode, const Events& deps,
                             xmx::Dot dot, xmx::IntegerScratch* integer, std::size_t* kernel_submissions,
                             xmx::IntegerScratch* down_integer, bool input_prepared) {
    constexpr std::array bits{xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8, xmx::Bits::bf16};
    constexpr std::size_t max = xmx::max_jobs;
    if (jobs.empty() || jobs.size() > max || !rows || rows > xmx::max_indirect_rows) {
        throw std::invalid_argument("invalid Ling expert batch");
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
        std::array<xmx::ActivationSlot, max> slots{};
        std::array<std::size_t, max> job_input_slot{};
        std::size_t slot_count = 0;
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto live = jobs[j].rows ? jobs[j].rows : rows;
            if (input_prepared) {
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
        Events prep = deps;
        if (!input_prepared) {
            prep = {xmx::prepare_integer_slots(queue, rows, width, std::span(slots).first(slot_count), *integer, deps)};
            if (kernel_submissions) ++*kernel_submissions;
        }
        std::array<std::vector<xmx::FusedSwigluJob>, bits.size()> fused_gu;
        std::array<std::vector<xmx::PreparedJob>, bits.size()> down;
        for (std::size_t j = 0; j < jobs.size(); ++j) {
            const auto& t = jobs[j];
            if (!(t.limit >= 0) || t.rows > rows) throw std::invalid_argument("invalid Ling expert job");
            const auto live = t.rows ? t.rows : rows;
            fused_gu[precision_index(t.expert.gate.bits)].push_back(
                {t.expert.gate.packed, t.expert.up.packed, job_input_slot[j], j, t.limit, live});
            down[precision_index(t.expert.down.bits)].push_back(
                {t.expert.down.packed, t.output, j, live});
        }
        Events fused_done;
        for (unsigned b = 0; b < bits.size(); ++b) {
            if (!fused_gu[b].empty()) {
                fused_done.push_back(xmx::fused_swiglu_quant_indirect(
                    queue, bits[b], rows, intermediate, width, fused_gu[b], *integer, *down_integer,
                    mode == SwiGluLimit::product, prep));
                if (kernel_submissions) ++*kernel_submissions;
            }
        }
        integer->busy = fused_done.size() == 1 ? fused_done.front() : queue.ext_oneapi_submit_barrier(fused_done);
        Events done;
        for (unsigned b = 0; b < bits.size(); ++b) {
            if (!down[b].empty()) {
                done.push_back(xmx::multiply_indirect_prepared(
                    queue, bits[b], rows, width, intermediate, down[b], *down_integer, fused_done, dot));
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
        float limit;
        std::size_t elements;
    };
    std::array<Activate, max> tasks{};
    std::array<std::vector<xmx::Job>, bits.size()> gu, down;
    for (std::size_t j = 0; j < jobs.size(); ++j) {
        const auto& t = jobs[j];
        if (!(t.limit >= 0) || !t.scratch.inner || t.rows > rows) throw std::invalid_argument("invalid Ling expert job");
        const auto live = t.rows ? t.rows : rows;
        tasks[j] = {t.scratch, t.limit, live * intermediate};
        gu[precision_index(t.expert.gate.bits)].push_back({t.input, t.expert.gate.packed, t.scratch.gate, live});
        gu[precision_index(t.expert.up.bits)].push_back({t.input, t.expert.up.packed, t.scratch.up, live});
        down[precision_index(t.expert.down.bits)].push_back({t.scratch.inner, t.expert.down.packed, t.output, live});
    }
    auto count_matmul = [&](xmx::Bits bits) {
        if (kernel_submissions) *kernel_submissions += 1 + (bits != xmx::Bits::bf16 && dot != xmx::Dot::bf16 && integer);
    };
    Events prepared;
    for (unsigned b = 0; b < bits.size(); ++b) {
        for (std::size_t off = 0; off < gu[b].size(); off += xmx::max_jobs) {
            const auto take = std::min(xmx::max_jobs, gu[b].size() - off);
            const auto cur_deps = (integer && !prepared.empty()) ? Events{prepared.back()} : deps;
            prepared.push_back(xmx::multiply_indirect(queue, bits[b], rows, intermediate, width,
                                                      std::span(gu[b]).subspan(off, take), cur_deps, dot, integer));
            count_matmul(bits[b]);
        }
    }
    const auto count = jobs.size();
    const auto activated = queue.submit([&](sycl::handler& handler) {
        handler.depends_on(prepared);
        handler.parallel_for(sycl::range<2>(count, n), [=](sycl::id<2> i) {
            const auto& t = tasks[i[0]];
            const auto j = i[1];
            if (j < t.elements) {
                t.scratch.inner[j] = xmx::Activation(activate(t.scratch.gate[j], t.scratch.up[j], t.limit, mode));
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
            count_matmul(bits[b]);
        }
    }
    if (done.size() == 1) return done.front();
    return queue.ext_oneapi_submit_barrier(done);
}

sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                           const Selection* selected, const float* routed, const float* shared,
                           float* output, const Events& deps, bool accumulate) {
    const auto size = checked_mul(tokens, width);
    checked_mul(size, routes);
    const bool vec4 = (width % 4 == 0) &&
        (((reinterpret_cast<std::uintptr_t>(routed) |
           reinterpret_cast<std::uintptr_t>(shared) |
           reinterpret_cast<std::uintptr_t>(output)) & 15u) == 0);
    if (vec4) {
        const auto vec_width = width / 4;
        const auto vec_size = tokens * vec_width;
        return queue.submit([&](sycl::handler& handler) {
            handler.depends_on(deps);
            handler.parallel_for(sycl::range<1>(vec_size), [=](sycl::id<1> index) {
                const auto i = index[0];
                const auto token = i / vec_width;
                const auto col = i % vec_width;
                const auto* r_vec = reinterpret_cast<const sycl::float4*>(routed);
                sycl::float4 value = reinterpret_cast<const sycl::float4*>(shared)[i];
                const auto w = selected[token].weight;
                #pragma unroll
                for (std::size_t slot = 0; slot < routes; ++slot) {
                    value = sycl::fma(sycl::float4(w[slot]), r_vec[(token * routes + slot) * vec_width + col], value);
                }
                auto* dst = reinterpret_cast<sycl::float4*>(output);
                dst[i] = accumulate ? (dst[i] + value) : value;
            });
        });
    }
    return queue.submit([&](sycl::handler& handler) {
        handler.depends_on(deps);
        handler.parallel_for(sycl::range<1>(size), [=](sycl::id<1> index) {
            const auto i = index[0];
            const auto token = i / width;
            const auto col = i % width;
            float value = shared[i];
            for (std::size_t slot = 0; slot < routes; ++slot) {
                value = sycl::fma(selected[token].weight[slot], routed[(token * routes + slot) * width + col],
                                  value);
            }
            output[i] = accumulate ? (output[i] + value) : value;
        });
    });
}

} // namespace maya::ling
