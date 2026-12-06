#pragma once

#include "xmx_quant.hpp"

#include <cstddef>
#include <cstdint>

namespace maya::ling {

inline constexpr std::size_t layers = 42;
inline constexpr std::size_t hidden = 2560;
inline constexpr std::size_t vocab = 157184;
inline constexpr std::size_t dense_intermediate = 6144;
inline constexpr std::size_t expert_intermediate = 768;
inline constexpr std::size_t heads = 32;
inline constexpr std::size_t kda_dim = 128;
inline constexpr std::size_t kda_width = heads * kda_dim;
inline constexpr std::size_t conv_taps = 4;
inline constexpr std::size_t mla_latent = 512;
inline constexpr std::size_t mla_nope = 128;
inline constexpr std::size_t mla_rope = 64;
inline constexpr std::size_t mla_value = 128;
inline constexpr std::size_t mla_cache_width = mla_latent + mla_rope;
inline constexpr std::size_t expert_count = 512;
inline constexpr std::size_t routes = 8;
inline constexpr std::size_t context_limit = 512 * 1024;
inline constexpr float rms_eps = 1e-6f;

enum class SwiGluLimit {
    checkpoint, // min(silu(gate), L) * clamp(up, -L, L), HF + PR #1224
    product,    // clamp(silu(gate) * up, -L, L), AGENTS.md
};

constexpr bool mla_layer(std::size_t layer) { return (layer + 1) % 6 == 0; }
constexpr std::size_t attention_gate_rows(std::size_t layer) { return mla_layer(layer) ? heads : kda_width; }
constexpr float routed_limit(std::size_t layer) { return layer >= 35 ? 4.0f : 0.0f; }
constexpr float shared_limit(std::size_t layer, SwiGluLimit mode) {
    const auto start = mode == SwiGluLimit::checkpoint ? 34u : 35u;
    return layer >= 40 ? 7.0f : layer >= start ? 5.0f : 0.0f;
}

using Events = std::vector<sycl::event>;

// All buffers are queue-accessible USM. The caller owns their lifetime and
// must sequence read/write dependencies across tokens and queue submissions.
struct Kda {
    // Each projection is [heads][kda_dim], except beta [heads].
    const float* q;
    const float* k;
    const float* v;
    const float* f;
    const float* beta;
    const float* gate;
    const float* a_log;  // [heads], native checkpoint representation (not pre-exponentiated)
    const float* dt_bias; // [heads][kda_dim]
    const float* conv; // [q/k/v][heads][kda_dim][conv_taps], oldest weight first
    const float* norm; // [kda_dim], shared across heads
    float* history; // [q/k/v][conv_taps - 1][heads][kda_dim], initially zero
    float* state; // [heads][key][value], initially zero
    float* output; // [heads][value], before o_proj
    xmx::Activation* bf_output = nullptr; // optional direct BF16 output
};
sycl::event kda_step(sycl::queue& queue, Kda args, const Events& deps = {});
// Consecutive rows of one sequence. Projection/output strides are their
// per-token widths; history and recurrent state are shared across rows.
sycl::event kda_chunk(sycl::queue& queue, Kda args, std::size_t rows, const Events& deps = {});

// Fused (optional residual add) + RMSNorm + BF16 + optional int8 IntegerScratch (slot 0) quantization.
sycl::event norm_and_quantize(sycl::queue& queue, float* x, const float* weights,
                              float* fp_out, xmx::Activation* bf_out,
                              xmx::IntegerScratch* scratch, std::size_t rows,
                              const Events& deps = {}, const float* residual = nullptr);

// q: [heads][192], kv: [576] (raw q_proj and kv_a_proj_with_mqa outputs).
// Cache rows use fp32, preserving the normalized latent and rotated key.
// q_rot is [heads][64]. Only the rotary channels of q are read here.
sycl::event mla_append(sycl::queue& queue, std::size_t position, const float* q,
                       const float* kv, const float* kv_norm, float* cache, float* q_rot,
                       const Events& deps = {});
sycl::event mla_append_batch(sycl::queue& queue, std::size_t position, std::size_t rows, const float* q,
                             const float* kv, const float* kv_norm, float* cache, float* q_rot, const Events& deps = {});

// q_abs [heads][512] is W_K^T applied to the non-rotary portion of each query.
// Writes the [heads][512] weighted latent. Apply W_V and the sigmoid of the
// [heads] gate projection before the final output projection.
std::size_t mla_scratch_floats(std::size_t tokens);
sycl::event mla_context(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                        const float* q_rot, const float* cache, float* scratch, float* context,
                        const Events& deps = {}, std::size_t latent_head_stride = mla_latent);
// Contiguous causal queries. Scratch must fit rows * mla_scratch_floats(first_tokens + rows - 1).
sycl::event mla_context_batch(sycl::queue& queue, std::size_t first_tokens, std::size_t rows, const float* q_abs,
                              const float* q_rot, const float* cache, float* scratch, float* context,
                              const Events& deps, std::size_t latent_head_stride);
// Single-pass Battlemage XMX BF16 Flash-MLA causal prefill (writes BF16 or FP32 context).
sycl::event mla_context_batch_xmx(sycl::queue& queue, std::size_t first_tokens, std::size_t rows, const float* q_abs,
                                  const float* q_rot, const float* cache, float* context,
                                  const Events& deps, std::size_t latent_head_stride);
// Optional int8 cache storage; softmax and accumulation are still fp32.
// 576 signed int8 values (9 groups of 64) followed by 9 fp32 scales padded to 64 B (640 B/token).
inline constexpr std::size_t mla_i8_group = 64;
inline constexpr std::size_t mla_i8_row_bytes = mla_cache_width + 64;
sycl::event mla_append_i8(sycl::queue& queue, std::size_t position, const float* q,
                          const float* kv, const float* kv_norm, std::int8_t* cache,
                          float* q_rot, const Events& deps = {});
sycl::event mla_append_batch_i8(sycl::queue& queue, std::size_t position, std::size_t rows, const float* q,
                                const float* kv, const float* kv_norm, std::int8_t* cache,
                                float* q_rot, const Events& deps = {});
sycl::event mla_context_i8(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                           const float* q_rot, const std::int8_t* cache, float* scratch, float* context,
                           const Events& deps = {}, std::size_t latent_head_stride = mla_latent);
sycl::event mla_context_batch_xmx_i8(sycl::queue& queue, std::size_t first_tokens, std::size_t rows, const float* q_abs,
                                     const float* q_rot, const std::int8_t* cache, float* context,
                                     const Events& deps, std::size_t latent_head_stride);
// Optional lossy cache storage; softmax and accumulation are still fp32.
// One fp32 scale + eight words of signed nibbles per 64 cached values.
inline constexpr std::size_t mla_i4_group = 64;
inline constexpr std::size_t mla_i4_words = mla_cache_width / mla_i4_group * (1 + mla_i4_group / 8);
sycl::event mla_append_i4(sycl::queue& queue, std::size_t position, const float* q,
                          const float* kv, const float* kv_norm, std::uint32_t* cache,
                          float* row_scratch, float* q_rot, const Events& deps = {});
sycl::event mla_context_i4(sycl::queue& queue, std::size_t tokens, const float* q_abs,
                           const float* q_rot, const std::uint32_t* cache, float* scratch, float* context,
                            const Events& deps = {}, std::size_t latent_head_stride = mla_latent);
sycl::event mla_gate(sycl::queue& queue, const float* gate, float* projected_values,
                      const Events& deps = {});
sycl::event mla_gate_transpose(sycl::queue& queue, std::size_t rows, const float* gate,
                               const float* head_major_values, float* token_major_values,
                               const Events& deps = {});

struct Selection {
    std::uint32_t id[routes];
    float weight[routes];
};
// Router projection accumulates in fp32; weights are [512][input_width].
sycl::event router_logits(sycl::queue& queue, std::size_t tokens, std::size_t input_width,
                          const float* input, const float* weights, float* logits,
                          const Events& deps = {});
sycl::event select_experts(sycl::queue& queue, std::size_t tokens, const float* logits,
                           const float* bias, Selection* selection, const Events& deps = {});

sycl::event swiglu(sycl::queue& queue, const float* gate, const float* up,
                  xmx::Activation* inner, std::size_t elements, float limit,
                  SwiGluLimit mode, const Events& deps = {});

struct Projection {
    xmx::Bits bits;
    const std::uint32_t* packed;
};
struct Expert {
    Projection gate;
    Projection up;
    Projection down;
};
struct ExpertScratch {
    float* gate;
    float* up;
    xmx::Activation* inner; // all three scratch arrays: [rows][intermediate]
};
sycl::event expert_ffn(sycl::queue& queue, Expert expert, std::size_t rows,
                      std::size_t width, std::size_t intermediate, const xmx::Activation* input,
                      ExpertScratch scratch, float* output, float limit, SwiGluLimit mode,
                      const Events& deps = {}, xmx::Dot dot = xmx::Dot::bf16,
                      xmx::IntegerScratch* integer = nullptr,
                      xmx::IntegerScratch* down_integer = nullptr,
                      bool input_prepared = false);

struct ExpertJob {
    Expert expert;
    const xmx::Activation* input;
    ExpertScratch scratch;
    float* output;
    float limit;
    std::size_t rows = 0; // zero uses the submission row count
};
// Batch independent expert jobs by precision, sharing the dispatch for
// gate/up, the activation kernel, and the dispatch for down projection.
sycl::event expert_ffn_batch(sycl::queue& queue, std::span<const ExpertJob> jobs, std::size_t rows,
                            std::size_t width, std::size_t intermediate, SwiGluLimit mode,
                            const Events& deps = {}, xmx::Dot dot = xmx::Dot::bf16,
                            xmx::IntegerScratch* integer = nullptr, std::size_t* kernel_submissions = nullptr,
                            xmx::IntegerScratch* down_integer = nullptr, bool input_prepared = false);

// Each routed row is in router-selection order; reductions use the unbiased
// normalized weights from Selection. Layout for routed: [tokens][8][width].
sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                           const Selection* selected, const float* routed, const float* shared,
                           float* output, const Events& deps = {}, bool accumulate = false);

} // namespace maya::ling
