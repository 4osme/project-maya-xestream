#pragma once

#include "xmx_quant.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

namespace maya::qwen4 {

inline constexpr std::size_t layers = 40;
inline constexpr std::size_t hidden = 2048;
inline constexpr std::size_t vocab = 248320;
inline constexpr std::size_t expert_intermediate = 512;
inline constexpr std::size_t shared_intermediate = 512;
inline constexpr std::size_t expert_count = 256;
inline constexpr std::size_t routes = 8;

// 4-Stream Low-Rank Hyper-Connections
inline constexpr std::size_t hc_streams = 4;
inline constexpr std::size_t hc_width = hc_streams * hidden; // 8192
inline constexpr std::size_t hc_lowrank = 256;

// Gated DeltaNet (30 layers: (l + 1) % 4 != 0)
inline constexpr std::size_t gdn_k_heads = 16;
inline constexpr std::size_t gdn_v_heads = 32;
inline constexpr std::size_t gdn_head_dim = 128;
inline constexpr std::size_t gdn_k_width = gdn_k_heads * gdn_head_dim; // 2048
inline constexpr std::size_t gdn_v_width = gdn_v_heads * gdn_head_dim; // 4096
inline constexpr std::size_t gdn_qkv_width = 2 * gdn_k_width + gdn_v_width; // 8192
inline constexpr std::size_t gdn_conv_taps = 4;

// Qwen Sparse Attention (10 layers: (l + 1) % 4 == 0)
inline constexpr std::size_t qsa_q_heads = 16;
inline constexpr std::size_t qsa_kv_heads = 2;
inline constexpr std::size_t qsa_head_dim = 256;
inline constexpr std::size_t qsa_rope_dim = 64; // partial_rotary_factor = 0.25
inline constexpr std::size_t qsa_q_width = qsa_q_heads * qsa_head_dim;     // 4096
inline constexpr std::size_t qsa_q_gate_width = 2 * qsa_q_width;           // 8192
inline constexpr std::size_t qsa_kv_width = qsa_kv_heads * qsa_head_dim;   // 512
inline constexpr std::size_t qsa_idx_q_heads = 4;
inline constexpr std::size_t qsa_idx_k_heads = 1;
inline constexpr std::size_t qsa_idx_dim = 128;
inline constexpr std::size_t qsa_idx_qk_width = (qsa_idx_q_heads + qsa_idx_k_heads) * qsa_idx_dim; // 640
inline constexpr std::size_t qsa_block_tokens = 4;
inline constexpr std::size_t qsa_max_blocks = 512; // 2048 selected tokens + causal tail
inline constexpr std::size_t qsa_decode_splits = 16; // Flash-Decoding split-KV partitions for decode/MTP
inline constexpr float qsa_rope_theta = 10000000.0f;

// Layer-1 PLE N-gram SSD streaming
inline constexpr std::size_t ple_layer = 1;
inline constexpr std::size_t ple_width = 8192;
inline constexpr std::size_t ple_ngram = 3;
inline constexpr std::size_t ple_heads = 16;
inline constexpr std::size_t ple_head_dim = 128;
inline constexpr std::size_t ple_conv_taps = 4;
inline constexpr std::size_t ple_conv_dilation = 3;
inline constexpr std::size_t ple_conv_state_len = (ple_conv_taps - 1) * ple_conv_dilation; // 9
inline constexpr std::size_t ple_shards = 128;

inline constexpr std::size_t context_limit = 1024 * 1024;
inline constexpr float rms_eps = 1e-6f;

constexpr bool qsa_layer(std::size_t layer) { return (layer + 1) % 4 == 0; }

using Events = std::vector<sycl::event>;

// Fused (optionally per-stream grouped & zero-centered) RMSNorm + BF16 + optional int8 IntegerScratch quantization.
// When group_size > 0 (e.g. hidden=2048 on width=8192), RMS is computed independently per group_size slice.
// When zero_centered == true (Qwen4ExpTextRMSNorm), multiplies by (1.0f + weights[col]).
sycl::event rmsnorm_and_quantize(sycl::queue& queue, std::size_t width, const float* x,
                                 const float* weights, float* fp_out, xmx::Activation* bf_out,
                                 xmx::IntegerScratch* scratch, std::size_t rows,
                                 const Events& deps = {}, bool zero_centered = true,
                                 std::size_t group_size = 0,
                                 float* post_streams = nullptr,
                                 const float* post_branch_out = nullptr,
                                 const float* post_branch_scale = nullptr,
                                 const float* inject_w = nullptr,
                                 float* branch_partial = nullptr,
                                 xmx::Activation* streams_bf = nullptr);

sycl::event cast_fp32_to_bf16(sycl::queue& queue, const float* src, xmx::Activation* dst,
                              std::size_t count, const Events& deps = {});

// Computes Activation(silu(src[i] / hc_streams)) for Qwen4ExpTextGatedResidual low-rank bottleneck.
sycl::event hc_silu_div_bf16(sycl::queue& queue, const float* src, xmx::Activation* dst,
                             std::size_t count, const Events& deps = {});

// Fused silu(src / hc_streams) -> BF16 + group-128 INT8 quantization into out_scratch,
// optionally finalizing branch_scale[row, s] = 2 * sigmoid(0.25 * sum_sl branch_partial[row, s, sl]).
sycl::event hc_silu_div_quant(sycl::queue& queue, std::size_t rows, const float* src,
                              xmx::Activation* bf_out, xmx::IntegerScratch& out_scratch,
                              const Events& deps = {},
                              const float* branch_partial = nullptr,
                              float* branch_scale = nullptr);

// 4-Stream Low-Rank Gated Residual (Qwen4ExpTextGatedResidual):
// mixed_input[r, d] = (1/4) * sum_s sigmoid(hc_up[r, s, d]) * hc_normed[r, s, d]
// If inject_w != nullptr and branch_scale != nullptr:
//   branch_scale[r, s] = 2 * sigmoid((inject_w[s] . hc_normed[r]) / 4)
sycl::event hc_pre_mix(sycl::queue& queue, std::size_t rows, const float* hc_normed,
                       const float* hc_up_logits, const float* inject_w, float* layer_in,
                       float* branch_scale, const Events& deps = {},
                       xmx::Activation* bf_out = nullptr,
                       xmx::IntegerScratch* scratch = nullptr);

// GPU-side greedy argmax over [rows, cols] FP32 logits (tie-breaks toward lowest index).
sycl::event argmax_rows(sycl::queue& queue, std::size_t rows, std::size_t cols,
                        const float* logits, std::uint32_t* out_ids, const Events& deps = {},
                        float* out_top1_prob = nullptr);

// Adds branch_out [rows, 2048] back into 4-stream residual [rows, 8192] using 4 per-token scalars branch_scale [rows, 4].
sycl::event hc_post_mix(sycl::queue& queue, std::size_t rows, float* streams,
                        const float* branch_out, const float* branch_scale,
                        const Events& deps = {});

// Final 4-Stream collapse: out[r, d] = (1/4) * sum_s sigmoid(hc_up[r, s, d]) * hc_normed[r, s, d].
sycl::event hc_final_collapse(sycl::queue& queue, std::size_t rows, const float* hc_normed,
                              const float* hc_up_logits, float* out, const Events& deps = {});

// Gated DeltaNet (fused in_proj_qkv [rows, 8192], in_proj_z [rows, 4096], in_proj_a/b [rows, 32])
struct GdnArgs {
    float* qkv;           // [rows, 8192] (q=2048, k=2048, v=4096), updated in-place by conv1d+silu
    const float* z;       // [rows, 4096] (sigmoid output gate)
    float* a;             // [rows, 32]   (decay pre-act; updated in-place for rows >= 16)
    float* b;             // [rows, 32]   (beta pre-act; updated in-place for rows >= 16)
    const float* a_log;   // [32]
    const float* dt_bias; // [32]
    const float* conv;    // [8192, 4]
    const float* norm;    // [128]
    float* history;       // [8192 * 3]
    float* state;         // [32, 128, 128]
    float* output;        // [rows, 4096]
    xmx::Activation* bf_output = nullptr;
    xmx::IntegerScratch* q_scratch = nullptr; // optional: fuse group-128 INT8 quant into Stage 3 norm
};

inline constexpr std::size_t gdn_wy_chunk = 32;

// Scratch buffers for Chunked WY + XMX BF16 DPAS Prefill GDN (~17 MiB @ batch=512, ~34 MiB @ batch=1024).
struct GdnChunkScratch {
    xmx::Activation* w_bf{};    // [max_chunks, gdn_v_heads, 32, 128]
    xmx::Activation* u_bf{};    // [max_chunks, gdn_v_heads, 32, 128]
    xmx::Activation* qg_bf{};   // [max_chunks, gdn_v_heads, 32, 128]
    xmx::Activation* kgt_bf{};  // [max_chunks, gdn_v_heads, 128, 32]
    xmx::Activation* m_bf{};    // [max_chunks, gdn_v_heads, 32, 32]
    float* g_last{};            // [max_chunks, gdn_v_heads]
    std::size_t max_chunks = 0;

    static constexpr std::size_t chunks_for(std::size_t rows) noexcept {
        return (rows + gdn_wy_chunk - 1) / gdn_wy_chunk;
    }
    static constexpr std::size_t bf_elems_per_chunk() noexcept {
        return gdn_v_heads * (4 * gdn_wy_chunk * gdn_head_dim + gdn_wy_chunk * gdn_wy_chunk);
    }
    static GdnChunkScratch from_buffers(xmx::Activation* bf_base, float* g_base,
                                        std::size_t chunks) noexcept {
        GdnChunkScratch sc{};
        if (!bf_base || !g_base || chunks == 0) return sc;
        const std::size_t mat_sz = chunks * gdn_v_heads * gdn_wy_chunk * gdn_head_dim;
        sc.w_bf = bf_base;
        sc.u_bf = sc.w_bf + mat_sz;
        sc.qg_bf = sc.u_bf + mat_sz;
        sc.kgt_bf = sc.qg_bf + mat_sz;
        sc.m_bf = sc.kgt_bf + mat_sz;
        sc.g_last = g_base;
        sc.max_chunks = chunks;
        return sc;
    }
    bool valid() const noexcept { return w_bf != nullptr && g_last != nullptr && max_chunks > 0; }
};

struct GdnProfile {
    Events conv;
    Events prep;
    Events wy_prep;
    Events rec;
    Events norm;
};

sycl::event gdn_step(sycl::queue& queue, GdnArgs args, const Events& deps = {});
sycl::event gdn_chunk(sycl::queue& queue, GdnArgs args, std::size_t rows, const Events& deps = {},
                      float* out_history = nullptr, float* out_state = nullptr,
                      GdnChunkScratch wy_scratch = {}, bool xmx_prefill = true,
                      GdnProfile* prof = nullptr);

// QSA Q8_0 KV Cache + Indexer (1M context ~10.2GB VRAM across 10 QSA layers)
struct QsaCache {
    std::int8_t* k_i8{};        // [context, 2, 256]
    sycl::half* k_scale{};      // [context, 2]
    std::int8_t* v_i8{};        // [context, 2, 256]
    sycl::half* v_scale{};      // [context, 2]
    std::int8_t* idx_k_i8{};    // [context / 4 + 1, 128] (4-token block compressed indexer key)
    float* idx_k_scale{};       // [context / 4 + 1]
    float* idx_k_accum{};       // [4, 128] (staging ring for current incomplete 4-token block)
    std::uint8_t kv_bits = 8;   // 8 = Q8_0 (256 B/head), 4 = Q4_0 packed nibbles (128 B/head)
};

// Applies q_norm/k_norm + partial RoPE (64/256), quantizes K/V to Q8_0 cache,
// and applies idx_q_norm/idx_k_norm + RoPE + 4-token block compression to QsaCache.
sycl::event qsa_append_q8(sycl::queue& queue, std::size_t position, std::size_t rows,
                          float* q_gate, const float* k, const float* v, float* idx_qk,
                          const float* q_norm, const float* k_norm,
                          const float* idx_q_norm, const float* idx_k_norm,
                          QsaCache cache, const Events& deps = {});

inline constexpr std::size_t qsa_topk_hist_bins = 256;
inline constexpr std::size_t qsa_topk_chunks = 256;

// Compact (~7.2 KiB) GPU scratch for exact multi-WG parallel top-512 selection up to 1M context (262,144 blocks).
struct QsaTopkScratch {
    std::uint32_t* hist{};       // [256]
    std::uint32_t* state{};      // [8]: 0=prefix, 1=strict_above, 2=cand_count, 3=ties_needed
    std::uint32_t* tie_counts{}; // [256]
    std::uint32_t* tie_prefix{}; // [256]
    std::uint32_t* cand_keys{};  // [qsa_max_blocks]
    std::uint32_t* cand_idx{};   // [qsa_max_blocks]

    static constexpr std::size_t total_u32() noexcept {
        return qsa_topk_hist_bins + 8 + 2 * qsa_topk_chunks + 2 * qsa_max_blocks;
    }
    static constexpr std::size_t total_bytes() noexcept {
        return total_u32() * sizeof(std::uint32_t);
    }
    static QsaTopkScratch from_buffer(std::uint32_t* base) noexcept {
        QsaTopkScratch s{};
        if (!base) return s;
        s.hist = base;
        s.state = s.hist + qsa_topk_hist_bins;
        s.tie_counts = s.state + 8;
        s.tie_prefix = s.tie_counts + qsa_topk_chunks;
        s.cand_keys = s.tie_prefix + qsa_topk_chunks;
        s.cand_idx = s.cand_keys + qsa_max_blocks;
        return s;
    }
    bool valid() const noexcept { return hist != nullptr; }
};

struct QsaSelectProfile {
    Events score;
    Events topk;
};

// Exact parallel GPU top-512 over precomputed block_scores[0..num_blocks-1] (pins recent_keep tail blocks,
// breaks ties strictly toward lowest block index, identical order to single-WG reference).
sycl::event qsa_topk_blocks(sycl::queue& queue, std::size_t num_blocks, std::size_t rows,
                            float* block_scores, std::uint32_t* selected_blocks,
                            QsaTopkScratch scratch, const Events& deps = {},
                            Events* prof_events = nullptr);

inline constexpr std::size_t qsa_topk_single_wg_max = 65536;

// Scores all causal 4-token blocks using Indexer Q [rows, 4, 128] vs block K [blocks, 128]
// and selects top-512 causal blocks (2048 tokens).
// When rows <= 4 (decode / MTP), scores and selects independently per query row into
// selected_blocks[row * qsa_max_blocks ..] using each row's own causal block count so rows=2
// matches sequential rows=1 decode bit-for-bit. When rows > 4 (prefill), shares selection
// from the chunk's last query row.
sycl::event qsa_select_blocks_q8(sycl::queue& queue, std::size_t tokens, std::size_t rows,
                                 const float* idx_qk, QsaCache cache,
                                 float* block_scores, std::uint32_t* selected_blocks,
                                 std::size_t* selected_count, const Events& deps = {},
                                 QsaTopkScratch topk_scratch = {},
                                 QsaSelectProfile* prof = nullptr);

// Sparse GQA over selected Q8_0 blocks + incomplete causal tail, with head-interleaved sigmoid gates.
// xmx_prefill=false retains the scalar FP32 reference for numerical A/B tests.
// When selected_stride > 0 (e.g. qsa_max_blocks for rows <= 4), each row r reads its own
// selected_blocks[r * selected_stride ..] and causal tail_start = (visible_r / 4) * 4.
sycl::event qsa_context_q8(sycl::queue& queue, std::size_t tokens, std::size_t rows,
                           const float* q_gate, QsaCache cache,
                           const std::uint32_t* selected_blocks, std::size_t selected_count,
                           float* output, xmx::Activation* bf_output, const Events& deps = {},
                           float* split_out = nullptr, float* split_ms = nullptr,
                           bool xmx_prefill = true, std::size_t selected_stride = 0);

// Layer-1 PLE N-gram fusion: applies norm_query/norm_key/norm_conv + 4-tap conv1d + gated residual add.
sycl::event ple_fuse(sycl::queue& queue, std::size_t rows, float* streams,
                     float* ple_key_proj, const float* ple_val_proj,
                     const float* ple_conv_w, const float* norm_conv,
                     const float* norm_key, const float* norm_query,
                     float* ple_history, float* conv_scratch, const Events& deps = {});

// Router + Top-8 Selection (256 experts, top-8, norm_topk_prob) + shared expert gate dot product
struct Selection {
    std::uint32_t id[routes];
    float weight[routes];
};

sycl::event router_logits(sycl::queue& queue, std::size_t tokens, std::size_t input_width,
                          const float* input, const float* weights, float* logits,
                          const Events& deps = {},
                          const float* shared_gate_w = nullptr,
                          float* shared_gate_out = nullptr);
sycl::event select_experts(sycl::queue& queue, std::size_t tokens, const float* logits,
                           Selection* selection, const Events& deps = {});
sycl::event shared_gate_dot(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const float* input, const float* gate_w, float* out_logits,
                            const Events& deps = {});

// MoE Expert FFN (Battlemage XMX int2/int4/int8 DPAS + Fused SwiGLU)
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
    xmx::Activation* inner;
};
struct ExpertJob {
    Expert expert;
    const xmx::Activation* input;
    ExpertScratch scratch;
    float* output;
    std::size_t rows = 0;
};

sycl::event expert_ffn(sycl::queue& queue, Expert expert, std::size_t rows,
                       std::size_t width, std::size_t intermediate, const xmx::Activation* input,
                       ExpertScratch scratch, float* output, const Events& deps = {},
                       xmx::Dot dot = xmx::Dot::subbyte, xmx::IntegerScratch* integer = nullptr,
                       xmx::IntegerScratch* down_integer = nullptr, bool input_prepared = false);

struct MoeProfileEvents {
    Events prep;
    Events swiglu;
    Events down;
};

struct MoeUsmJobs {
    xmx::FusedSwigluJob* fused_dev{};
    xmx::FusedSwigluJob* fused_host{};
    xmx::PreparedJob* down_dev{};
    xmx::PreparedJob* down_host{};
    std::size_t capacity = 0;
};

sycl::event expert_ffn_batch(sycl::queue& queue, std::span<const ExpertJob> jobs, std::size_t rows,
                             std::size_t width, std::size_t intermediate, const Events& deps = {},
                             xmx::Dot dot = xmx::Dot::subbyte, xmx::IntegerScratch* integer = nullptr,
                             std::size_t* kernel_submissions = nullptr,
                             xmx::IntegerScratch* down_integer = nullptr, bool input_prepared = false,
                             bool per_job_prepared = false, MoeProfileEvents* prof_events = nullptr,
                             const MoeUsmJobs* usm_jobs = nullptr);

// Combines 8 routed experts + gated shared expert (sigmoid(shared_gate) * shared_out)
sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const Selection* selected, const float* routed,
                            const float* shared, const float* shared_gate_logits,
                            float* output, const Events& deps = {},
                            const std::uint16_t* route_to_pool = nullptr);

sycl::event combine_experts(sycl::queue& queue, std::size_t tokens, std::size_t width,
                            const Selection* selected, const xmx::Activation* routed,
                            const float* shared, const float* shared_gate_logits,
                            float* output, const Events& deps = {},
                            const std::uint16_t* route_to_pool = nullptr);

} // namespace maya::qwen4
