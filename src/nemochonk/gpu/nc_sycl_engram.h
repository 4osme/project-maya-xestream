#pragma once
// Experimental cross-model DeepSeek-V4.1 Layer-1 Engram grafting for maya-nemochonk (SYCL / Xe2).
// Reads NCENG001 graft pack + DeepSeek-V4.1 Q6_K safetensors (model-engram-01.safetensors) with
// O_DIRECT 8-thread async NVMe prefetch overlapping Layer 0 GPU execution, Clock RowCache,
// Causal UTF-8 Suffix Bridge, ESIMD dp4a K/V projection, and NemoSand M4-Sparse sentinel gating.

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace nc_sycl_engram {

struct EngramConfig {
    std::string graft_path;
    std::string table_path;
    float alpha0 = 0.80f;
    float tau = 0.05f;
    bool shuffled = false;
};

struct EngramStats {
    uint64_t calls = 0;
    uint64_t active = 0;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;
    double sum_cos = 0.0;
    double sum_gate = 0.0;
};

class EngramGraft {
  public:
    EngramGraft(sycl::queue & q, const EngramConfig & cfg);
    ~EngramGraft();
    EngramGraft(const EngramGraft &) = delete;
    EngramGraft & operator=(const EngramGraft &) = delete;

    // Reset or truncate causal UTF-8 token history (on conversation reset / speculative rollback).
    void reset();
    void rollback(size_t new_pos);

    // Start asynchronous NVMe Q6_K fetch + dequant for tokens[0..n_tokens-1] (call before Layer 0).
    void prefetch_async(const int32_t * tokens, size_t n_tokens);

    // Finish pending prefetch and inject M4-Sparse gated Engram residual into streams_dev [T, S, E].
    void apply_layer1_prefetched(sycl::queue & q, size_t T, float * streams_dev, int S, int E);

    EngramStats stats() const;
    void print_stats() const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace nc_sycl_engram
