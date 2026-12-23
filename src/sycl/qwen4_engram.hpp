#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace maya::qwen4 {

struct EngramConfig {
    std::filesystem::path graft_path;  // engram_graft_qwen4.bin (QWEN4ENG)
    std::filesystem::path table_path;  // engram_l1.q4_0 on NVMe SSD
    float alpha0 = 0.80f;              // NemoSand M4-Sparse scale
    float tau = 0.05f;                 // NemoSand M4-Sparse sentinel threshold
    std::size_t cache_mib = 256;       // Small RAM clock cache (MiB); table stays on NVMe SSD
    bool shuffled = false;             // Negative control: salt hashes
    bool direct_io = false;            // Use O_DIRECT unbuffered NVMe reads (zero Linux page cache bloat)
};

struct EngramStats {
    std::uint64_t calls = 0;
    std::uint64_t active = 0;
    std::uint64_t cache_hits = 0;
    std::uint64_t cache_misses = 0;
    double sum_cos = 0.0;
    double sum_gate = 0.0;
};

class EngramGraft {
public:
    EngramGraft(sycl::queue& q, const EngramConfig& cfg);
    ~EngramGraft();
    EngramGraft(const EngramGraft&) = delete;
    EngramGraft& operator=(const EngramGraft&) = delete;

    // Reset causal UTF-8 token history for a sequence.
    void reset(std::size_t sequence);

    // Snapshot save/restore of causal token history for context caching.
    std::vector<std::uint32_t> save_state(std::size_t sequence) const;
    void restore_state(std::size_t sequence, const std::vector<std::uint32_t>& state);

    // MTP checkpoint / rollback support for Layer-1 token history.
    void restore_checkpoint(std::size_t sequence, std::size_t slot);

    // CPU-side NVMe pread + clock cache lookup (safe to run via std::async overlapping Layer 0).
    // Returns host buffer of [rows, 6144] float32 dequantized Engram vectors.
    void fetch_host(std::size_t sequence, std::span<const std::uint32_t> tokens,
                    std::vector<float>& e_host, bool save_checkpoints);

    // GPU-side projection + M4-Sparse sentinel gate on Qwen4 4-stream residual [rows, 4, 2048].
    // Non-blocking: returns event for Layer-1 hc_attn dependency without host sync.
    sycl::event apply_streams(sycl::queue& q, const std::vector<float>& e_host, std::size_t rows,
                              float* streams_dev, const std::vector<sycl::event>& deps);

    EngramStats stats() const;
    void print_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maya::qwen4
