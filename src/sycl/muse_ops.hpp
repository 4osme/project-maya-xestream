#pragma once

#include "xmx_quant.hpp"

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <vector>

namespace maya::muse {

inline constexpr std::size_t num_layers = 52;
inline constexpr std::size_t hidden_size = 6656;
inline constexpr std::size_t intermediate_size = 19968;
inline constexpr std::size_t moe4_experts = 4;
inline constexpr std::size_t moe4_inter = intermediate_size / moe4_experts; // 4992 = 39 * 128
inline constexpr std::size_t vocab_size = 202048;
inline constexpr std::size_t q_heads = 32;
inline constexpr std::size_t kv_heads = 2;
inline constexpr std::size_t head_dim = 128;
inline constexpr std::size_t q_width = q_heads * head_dim;   // 4096
inline constexpr std::size_t kv_width = kv_heads * head_dim; // 256
inline constexpr std::size_t sliding_window = 2048;
inline constexpr std::size_t hadamard_block = 128;

inline constexpr float rms_norm_eps = 1e-5f;
inline constexpr float post_norm_eps = 1e-8f;
inline constexpr float rope_theta = 500000.0f;
inline constexpr float qk_scale_factor = 3.87f;
inline constexpr float output_multiplier = 0.19611613513818404f;
inline constexpr float final_logit_softcapping = 20.0f;

inline constexpr bool is_global_layer(std::size_t layer) noexcept {
    return (layer + 1) % 4 == 0; // layers 3, 7, 11, ..., 51
}

// x = rmsnorm_noweight(x, eps) in-place on FP32 [rows, width]
sycl::event rmsnorm_noweight_inplace(sycl::queue& queue, std::size_t rows, std::size_t width,
                                     float* x, float eps,
                                     const std::vector<sycl::event>& deps = {});

// out_bf = bf16(rmsnorm(x, 1 + w, eps)) if unit_offset else bf16(rmsnorm(x, w, eps))
sycl::event rmsnorm_to_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                            const float* x, const float* w, xmx::Activation* out_bf,
                            float eps, bool unit_offset,
                            const std::vector<sycl::event>& deps = {});

// residual += rmsnorm(branch, 1 + w, eps)
sycl::event rmsnorm_residual_add(sycl::queue& queue, std::size_t rows, std::size_t width,
                                 float* residual, const float* branch, const float* w,
                                 float eps,
                                 const std::vector<sycl::event>& deps = {});

// Per-token symmetric INT8 quantization from BF16 [rows, width] -> int8 [rows, width] + scale [rows]
sycl::event quantize_per_token_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                                    const xmx::Activation* src_bf,
                                    std::int8_t* out_q, float* out_scale,
                                    const std::vector<sycl::event>& deps = {});

// Fused RMSNorm + optional block-128 FWHT + per-token symmetric INT8 quantization (1 kernel, SLM).
// Supports width <= 6656 (must be a multiple of 128).
sycl::event rmsnorm_fwht128_quant_i8(sycl::queue& queue, std::size_t rows, std::size_t width,
                                     const float* x, const float* w,
                                     std::int8_t* out_q, float* out_scale,
                                     float eps, bool unit_offset, bool do_hadamard,
                                     const std::vector<sycl::event>& deps = {});

// Fused optional block-128 FWHT + per-token symmetric INT8 quantization from BF16 [rows, width] (width <= 6656).
sycl::event fwht128_quant_i8_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                                  const xmx::Activation* src_bf,
                                  std::int8_t* out_q, float* out_scale, bool do_hadamard,
                                  const std::vector<sycl::event>& deps = {});

// Fused optional block-128 FWHT + per-token symmetric INT8 quantization from FP32 [rows, width] (width <= 6656).
sycl::event fwht128_quant_i8_f32(sycl::queue& queue, std::size_t rows, std::size_t width,
                                 const float* src_f32,
                                 std::int8_t* out_q, float* out_scale, bool do_hadamard,
                                 const std::vector<sycl::event>& deps = {});

// Fused sum of `count` expert outputs [count, rows, width] + post-FFN RMSNorm residual add into residual [rows, width].
sycl::event sum_experts_rmsnorm_residual_add(sycl::queue& queue, std::size_t count,
                                             std::size_t rows, std::size_t width,
                                             float* residual, const float* exp_out,
                                             const float* w, float eps,
                                             const std::vector<sycl::event>& deps = {});

// Fused Q/K per-head FP32 RMSNorm (no weight, Q*=3.87, BF16 round) + optional NEOX RoPE + KV cache write.
// q_in: FP32 [rows, 4096], k_in/v_in: FP32 [rows, 256]
// q_out: BF16 [rows, 4096]
// k_cache, v_cache: BF16 [cache_slots, kv_heads, head_dim]
sycl::event qk_norm_rope_kv_write(sycl::queue& queue, std::size_t rows, std::size_t start_pos,
                                  std::size_t cache_slots, bool sliding,
                                  const float* q_in, const float* k_in, const float* v_in,
                                  xmx::Activation* q_out,
                                  xmx::Activation* k_cache, xmx::Activation* v_cache,
                                  const std::vector<sycl::event>& deps = {});

// Causal GQA attention (32 Q heads, 2 KV heads, head_dim=128) + fused sigmoid(gate) output gating.
// q: BF16 [rows, 4096], gate: FP32 [rows, 4096], k_cache/v_cache: BF16 [cache_slots, 2, 128]
// out_bf: BF16 [rows, 4096]
sycl::event gqa_attention_gated(sycl::queue& queue, std::size_t rows, std::size_t start_pos,
                                std::size_t cache_slots, bool sliding,
                                const xmx::Activation* q, const float* gate,
                                const xmx::Activation* k_cache, const xmx::Activation* v_cache,
                                xmx::Activation* out_bf,
                                const std::vector<sycl::event>& deps = {});

// out_bf = bf16(silu(gate) * up) for FP32 [rows, width]
sycl::event swiglu_f32_to_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                               const float* gate, const float* up, xmx::Activation* out_bf,
                               const std::vector<sycl::event>& deps = {});

// dst[i] = sum_{e=0..count-1} weight[e] * src[e * n + i]
sycl::event sum_experts_f32(sycl::queue& queue, std::size_t count, std::size_t n,
                            const float* src, float* dst,
                            const std::vector<sycl::event>& deps = {});

// logits[i] = 20.0 * tanh(logits[i] * output_multiplier / 20.0) in-place
sycl::event apply_logit_softcap(sycl::queue& queue, std::size_t n, float* logits,
                                const std::vector<sycl::event>& deps = {});

} // namespace maya::muse
