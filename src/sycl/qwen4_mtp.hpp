#pragma once

#include "qwen4_ops.hpp"
#include "qwen4_sidecar.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace maya::qwen4 {

// 1-layer Multi-Token Prediction (MTP) module running on Battlemage XMX.
// Supports BF16 (mtp_bf16) and quantized XMX int8/int4 routed experts (mtp_w8 / mtp_w4).
class MtpModule {
public:
    MtpModule(sycl::queue& compute_q, sycl::queue& copy_q,
              const std::filesystem::path& pack_dir, std::size_t context,
              std::size_t sequences, std::size_t max_batch = 128,
              const std::string& quant_mode = "bf16", std::uint8_t kv_bits = 8);
    ~MtpModule();
    MtpModule(const MtpModule&) = delete;
    MtpModule& operator=(const MtpModule&) = delete;

    struct MemoryStats {
        std::size_t weights = 0;
        std::size_t kv = 0;
        std::size_t scratch = 0;
    };

    bool active() const noexcept;
    MemoryStats memory_stats() const noexcept;

    // Batched prefill priming: appends `rows` committed (token_emb [rows, 2048], target_streams [rows, 8192])
    // pairs directly into the MTP QSA KV cache in one pass (skips MoE/attention output).
    sycl::event prime_chunk(std::size_t sequence, std::size_t position, std::size_t rows,
                            const float* token_embs_dev, const float* target_streams_dev,
                            const Events& deps = {});

    // Advance MTP QSA cache on a committed token (embedding [2048] + target 4-stream hidden [8192]).
    // When `output_hidden_out` is non-null, writes the [2048] post-HC hidden state ready for lm_head.
    sycl::event step(std::size_t sequence, std::size_t position,
                     const float* token_emb_dev, const float* target_streams_dev,
                     float* output_hidden_out, const Events& deps = {});

    // Device pointer to the post-layer 4-stream hidden state [hc_width] written by step(),
    // used to chain autoregressive multi-step MTP draft predictions.
    const float* streams_dev() const noexcept;

    struct CacheSnapshot {
        std::size_t pos = 0;
        std::uint8_t kv_bits = 8;
        std::vector<std::int8_t> k_i8;
        std::vector<sycl::half> k_scale;
        std::vector<std::int8_t> v_i8;
        std::vector<sycl::half> v_scale;
        std::vector<std::int8_t> idx_k_i8;
        std::vector<float> idx_k_scale;
        std::vector<float> idx_k_accum;
        std::size_t bytes() const noexcept {
            return k_i8.size() + k_scale.size() * sizeof(sycl::half) +
                   v_i8.size() + v_scale.size() * sizeof(sycl::half) +
                   idx_k_i8.size() + idx_k_scale.size() * sizeof(float) +
                   idx_k_accum.size() * sizeof(float);
        }
    };

    void save_sequence_cache(std::size_t sequence, std::size_t pos, CacheSnapshot& out) const;
    void restore_sequence_cache(std::size_t sequence, const CacheSnapshot& in);

    void reset_sequence(std::size_t sequence);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maya::qwen4
