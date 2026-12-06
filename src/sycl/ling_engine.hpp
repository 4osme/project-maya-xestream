#pragma once

#include "ling_ops.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <utility>

namespace maya::ling {

inline constexpr std::size_t max_sequences = 4;
inline constexpr std::size_t max_speculative_tokens = 4;
inline constexpr std::size_t max_prefill_batch = xmx::max_indirect_rows;

struct Settings {
    std::size_t context = 2048;
    std::size_t prefill_batch = 4;
    std::size_t workspace_row_kib = 1024; // experimental reserve tuning above width 16
    std::size_t sequences = 1;
    std::size_t host_bytes = 96ull << 30;
    std::vector<std::size_t> vram_bytes; // empty: query each GPU and leave a driver reserve
    std::vector<std::size_t> layers_per_gpu; // empty: automatic contiguous split
    std::size_t hot_per_layer = expert_count;
    std::filesystem::path hot_profile;  // optional "layer expert count" text lines
    std::filesystem::path calibration_dir;
    std::filesystem::path nextn_pack;
    std::vector<std::size_t> calibration_layers; // empty: all routed layers
    SwiGluLimit clamp = SwiGluLimit::checkpoint;
    xmx::Dot dot = xmx::Dot::bf16;
    bool mixed_projections = false;
    bool speculative = false; // reserve one device-side KDA checkpoint per layer
    bool trace = false;
    bool trace_decode_layers = false; // intrusive blocking diagnostics
    bool peer_access = true;
    bool kv_int4 = false;
    bool kv_int8 = false;
    bool profile_cold_dma = false;
    bool profile_prefill = false;
    bool kda_chunked = true;
    bool nextn_speculate = false; // one proposal following a known target token
    bool coalesce_cold_dma = false;
    bool pipeline_cold_dma = false;
    bool ragged_experts = false;
    bool mla_batch_projections = true;
    bool mla_batch_context = true;
    bool mla_xmx = true; // default Battlemage XMX BF16 Flash-MLA prefill; --mla-fp32 disables
    std::size_t mla_query_batch = 16; // capped by 64 MiB reduction scratch
    // Opt-in: run cold int4 Experts with at most this many rows on the CPU
    // lane of a slow-link GPU. 0 keeps every routed Expert on XMX.
    std::size_t cpu_cold_rows = 0;
    // -1 chooses the B580 when present; otherwise an explicit GPU index.
    std::size_t cpu_cold_gpu = static_cast<std::size_t>(-1);
    bool cpu_overlap = false; // experimental separate activation copy queue
    std::size_t cpu_cold_max = 0; // 0: no per-layer cap
};

struct ColdDmaCounters {
    std::size_t bytes = 0;
    std::size_t copies = 0;
    std::uint64_t active_ns = 0; // sum of copy event durations, not wall time
};

struct PrefillCounters {
    std::size_t layer_chunks = 0;
    std::uint64_t kda_ns = 0, mla_ns = 0, dense_ns = 0, moe_ns = 0;
    std::uint64_t router_gpu_ns = 0, router_wait_ns = 0, route_submit_ns = 0;
};

struct Counters {
    std::size_t hot_hits = 0;
    std::size_t routed_experts = 0;
    std::size_t cold_bytes = 0;
    std::size_t boundary_bytes = 0;
    std::size_t router_bytes = 0;
    std::size_t logits_bytes = 0;
    std::size_t routed_ffn_kernels = 0;
    std::size_t mla_head_projections = 0;
    std::size_t mla_context_submissions = 0;
    std::size_t cpu_cold_experts = 0;
    std::size_t cpu_cold_rows = 0;
    std::uint64_t cpu_cold_ns = 0;
    std::size_t nextn_predictions = 0;
    std::size_t nextn_matches = 0;
    std::size_t nextn_rewinds = 0;
    std::size_t nextn_cold_bytes = 0;
    std::size_t nextn_cold_copies = 0;
    std::vector<ColdDmaCounters> cold_by_gpu;
    std::vector<PrefillCounters> prefill_by_gpu;
};

struct DecodeItem {
    std::size_t sequence;
    std::uint32_t token;
};

struct GreedyVerification {
    std::vector<std::uint32_t> committed;
    std::vector<float> logits; // target cursor after the last committed token
    std::size_t accepted = 0;
    bool rolled_back = false;
};

struct NextnWindow {
    std::vector<std::uint32_t> committed;
    std::vector<float> logits; // one target row per committed token
};

std::uint32_t greedy_token(std::span<const float> logits);

// Contiguous [begin, end) layers per device. All base weights and state
// must fit on their assigned device before any hot experts are admitted.
std::vector<std::pair<std::size_t, std::size_t>> split_layers(
    std::span<const std::size_t> layer_bytes, std::span<const std::size_t> budgets,
    std::span<const std::size_t> per_device, std::size_t embedding_bytes, std::size_t head_bytes);

struct KdaSnapshot {
    std::size_t position = 0;
    std::vector<float> data;
};

class Engine {
public:
    Engine(const std::filesystem::path& pack, std::vector<sycl::device> devices, const Settings& settings);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    // Consume one text token at the current position. Empty result if logits
    // were omitted, e.g. earlier prompt tokens. Not thread-safe.
    std::vector<float> step(std::uint32_t token, bool logits);
    std::vector<float> prefill(std::span<const std::uint32_t> tokens, bool logits);
    std::vector<float> prefill(std::size_t sequence, std::span<const std::uint32_t> tokens, bool logits);
    // One token per distinct active sequence. Logits are [items][vocab] in input order.
    std::vector<float> decode(std::span<const DecodeItem> items);
    // Experimental startup diagnostic. Only valid before consuming tokens.
    // Executes representative layers on zero activations, then resets their states.
    void warmup_attention(std::size_t sequences);
    // Single-sequence NextN mode. `expected` must be the target's current
    // greedy token. If allowed, verify one additional proposal behind it.
    NextnWindow nextn_window(std::uint32_t expected, bool allow_proposal);
    // Proposals are for one sequence at its current position. `expected`
    // must be the target's greedy token from that sequence's current logits.
    // On rejection, commits only the accepted prefix and the target correction.
    GreedyVerification verify_greedy(std::size_t sequence, std::span<const std::uint32_t> proposals,
                                     std::uint32_t expected);
    bool speculative_enabled() const;
    // Reuse a slot for an unrelated request without reloading weights.
    // Preserves cumulative telemetry; call only after successful operations.
    void reset_sequence(std::size_t sequence);
    KdaSnapshot save_kda_snapshot(std::size_t sequence) const;
    void restore_kda_snapshot(std::size_t sequence, const KdaSnapshot& snap);
    std::size_t position(std::size_t sequence) const;
    std::size_t remaining(std::size_t sequence) const;
    Counters counters() const;
    void write_profile(const std::filesystem::path& path) const;
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<sycl::device> arc_devices();

} // namespace maya::ling
