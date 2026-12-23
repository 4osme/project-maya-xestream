#pragma once

#include "qwen4_ops.hpp"
#include "qwen4_vision.hpp"

#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <utility>
#include <vector>

namespace maya::qwen4 {

inline constexpr std::size_t max_sequences = 4;
inline constexpr std::size_t max_prefill_batch = xmx::max_indirect_rows;

struct Settings {
    std::size_t context = 4096;
    // Prompt chunk width. 16 cost ~7x the prefill throughput of 256 on a 1K-token prompt because
    // every chunk pays routing/submission overhead, and below gdn_wy_chunk (32) GDN also falls back
    // to the FP32 reference path. 256 keeps the scratch buffer at ~190 MiB on the B70, which still
    // leaves room for a 1M KV cache when the caller does not override it.
    std::size_t prefill_batch = 256;
    std::size_t sequences = 1;
    std::size_t host_bytes = 64ull << 30;
    std::vector<std::size_t> vram_bytes;
    std::vector<std::size_t> layers_per_gpu; // e.g. {28, 12} for B70 + B580; empty = auto VRAM ratio split
    std::size_t hot_per_layer = expert_count;
    std::filesystem::path hot_profile;       // optional "layer expert count" lines for VRAM pinning
    std::filesystem::path ple_path;          // optional override for ple_ngram.{bin,json} directory
    bool ple_ram = false;                    // mmap + MADV_WILLNEED ple_ngram.bin into host DRAM (zero pread syscalls)
    bool ssd_direct = false;                 // use O_DIRECT unbuffered NVMe reads + small RAM cache for PLE & Engram
    bool graph_replay = true;                // use SYCL command_graph decode replay on single-GPU hot decode
    xmx::Dot dot = xmx::Dot::subbyte;        // Battlemage native int2/int4/int8 DPAS
    bool mixed_projections = false;          // allow int2/int4/int8 attention, HC, and shared FFN tensors
    bool peer_access = true;
    bool boundary_bf16 = true;               // compress multi-GPU prefill boundary streams FP32->BF16 (halves PCIe traffic)
    bool allow_ram_offload = false;          // opt-in pinned host RAM cold-expert streaming (e.g. 12GB B580)
    std::string cpu_cold_experts = "auto";   // cold expert execution: auto (PCIe vs CPU AVX-VNNI cost model), on, off
    bool coalesce_cold_dma = true;           // merge cold expert gate/up/down into 1 transfer
    bool ragged_experts = true;              // group unequal prefill expert row counts by DPAS M tile
    bool xve_decode = false;                 // use XVE W4A16/W8A16 GEMV for decode (rows <= 4)
    bool enable_mtp = true;
    std::string mtp_quant = "bf16";          // MTP sidecar precision: bf16, w8, w4, or auto
    std::size_t mtp_steps = 2;               // autoregressive MTP draft tokens per verify step (1-5)
    float mtp_min_p = 0.0f;                  // confidence gate: stop drafting when top-1 prob < mtp_min_p (0 = off)
    bool trace_mtp = false;                  // trace speculative MTP tokens/logits
    bool profile = false;                    // collect per-phase GPU timing breakdown
    bool qsa_xmx_prefill = true;              // false: FP32 prefill reference for A/B validation
    bool gdn_xmx_prefill = true;              // false: FP32 scalar prefill GDN for A/B validation
    bool fused_hc = true;                     // false: unfused hc_up + hc_pre_mix for A/B validation
    bool enable_vision = true;               // load vision_bf16.{bin,json} sidecar on GPU 0 if present
    std::uint8_t kv_bits = 8;                // QSA KV cache bit-width: 8 (Q8_0) or 4 (Q4_0 packed nibbles)
    bool emb_host = false;                   // keep INT8 embedding table (~500 MiB) in host RAM, gather on CPU
    std::filesystem::path capture_calibration; // optional dir to dump Hadamard-space prefill activations for GPTQ
    // Optional Layer-1 DeepSeek-V4.1 Engram grafting (NVMe SSD + small RAM clock cache)
    std::filesystem::path engram_graft;
    std::filesystem::path engram_table;
    float engram_alpha = 0.80f;
    float engram_tau = 0.05f;
    std::size_t engram_cache_mib = 256;
    bool engram_shuffled = false;
    std::filesystem::path dump_l1_dir;       // optional dir to dump Layer-1 post-PLE mean-stream hidden states
};

struct Counters {
    std::size_t hot_hits = 0;
    std::size_t routed_experts = 0;
    std::size_t cold_bytes = 0;
    std::size_t boundary_bytes = 0;
    std::size_t ple_reads = 0;
    std::size_t ple_bytes = 0;
    std::size_t routed_ffn_kernels = 0;
    std::size_t mtp_drafts = 0;
    std::size_t mtp_accepted = 0;
};

struct DecodeItem {
    std::size_t sequence;
    std::uint32_t token;
};

struct SpeculativeStep {
    std::vector<std::uint32_t> committed; // 1 token on reject/non-MTP, 2 tokens on accept
    std::vector<float> logits;            // next-token logits after the last committed token
};

struct SpeculativeGreedyStep {
    std::vector<std::uint32_t> committed; // 1 token on reject/non-MTP, 2 tokens on accept
    std::uint32_t next_token = 0;         // GPU-argmax next token after the last committed token
};

std::uint32_t greedy_token(std::span<const float> logits);

class Engine {
public:
    Engine(const std::filesystem::path& pack, std::vector<sycl::device> devices, const Settings& settings);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    std::vector<float> prefill(std::size_t sequence, std::span<const std::uint32_t> tokens, bool logits);
    std::vector<float> prefill_multimodal(std::size_t sequence, std::span<const std::uint32_t> tokens,
                                          std::span<const float> vision_embeds, bool logits);
    std::vector<float> decode(std::span<const DecodeItem> items);
    std::uint32_t decode_greedy(std::size_t sequence, std::uint32_t token);
    SpeculativeStep decode_speculative(std::size_t sequence, std::uint32_t expected_token);
    SpeculativeGreedyStep decode_speculative_greedy(std::size_t sequence, std::uint32_t expected_token);
    using SpeculativeVerifyFn = std::function<std::pair<bool, std::uint32_t>(
        std::size_t step_idx, std::uint32_t draft_token, std::span<const float> logits)>;
    struct FilteredCandidate {
        float logit = 0.0f;
        std::uint32_t id = 0;
    };
    using SpeculativeFilteredVerifyFn = std::function<std::pair<bool, std::uint32_t>(
        std::size_t step_idx, std::uint32_t draft_token,
        std::span<const FilteredCandidate> candidates, std::uint32_t best_id)>;
    SpeculativeGreedyStep decode_speculative_sampled(std::size_t sequence, std::uint32_t expected_token,
                                                     const SpeculativeVerifyFn& verify_fn);
    SpeculativeGreedyStep decode_speculative_sampled_fast(std::size_t sequence, std::uint32_t expected_token,
                                                          float filter_margin, std::size_t min_k,
                                                          const SpeculativeFilteredVerifyFn& fast_verify_fn,
                                                          const SpeculativeVerifyFn& fallback_verify_fn);

    // Encode preprocessed patches [N_patches, 1536] -> [N_merged_tokens, 2048] on GPU 0 (B70).
    std::vector<float> encode_vision(std::span<const float> patches,
                                     std::size_t grid_t, std::size_t grid_h, std::size_t grid_w);

    struct SequenceSnapshot;

    bool mtp_enabled() const;
    bool vision_enabled() const;
    void reset_sequence(std::size_t sequence);
    std::shared_ptr<SequenceSnapshot> save_snapshot(std::size_t sequence) const;
    void restore_snapshot(std::size_t sequence, const std::shared_ptr<SequenceSnapshot>& snapshot);
    static std::size_t snapshot_bytes(const std::shared_ptr<SequenceSnapshot>& snapshot);
    std::size_t position(std::size_t sequence) const;
    Counters counters() const;
    void print_profile() const;
    void print_engram_stats() const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<sycl::device> arc_devices();

} // namespace maya::qwen4
