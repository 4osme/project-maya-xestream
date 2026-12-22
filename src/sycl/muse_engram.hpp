#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace maya::muse {

struct EngramConfig {
    std::filesystem::path graft_path;  // engram_graft.bin (MUSEENG1)
    std::filesystem::path table_path;  // engram_l1.q4_0
    float alpha0 = 0.80f;              // NemoSand M4-Sparse scale
    float tau = 0.05f;                 // NemoSand M4-Sparse sentinel threshold
    bool shuffled = false;             // Negative control: salt hashes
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

    // Reset causal UTF-8 token history (call on Engine::reset() or rollback)
    void reset();
    void rollback(std::size_t new_pos);

    // Apply Layer-1 Engram grafting in-place to hidden_dev [rows, 6656] for the given Muse tokens.
    void apply_layer1(sycl::queue& q, std::span<const std::uint32_t> tokens, float* hidden_dev);

    EngramStats stats() const noexcept;
    void print_stats() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maya::muse
