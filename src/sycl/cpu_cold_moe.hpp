#pragma once

#include <cstddef>
#include <cstdint>
#include <span>

namespace maya::qwen4 {

struct CpuColdJob {
    const std::uint32_t* gate{};
    const std::uint32_t* up{};
    const std::uint32_t* down{};
    std::uint8_t gate_bits = 4;
    std::uint8_t up_bits = 4;
    std::uint8_t down_bits = 4;
    const float* input{};   // [hidden] FP32
    float* output{};        // [hidden] FP32
    bool hadamard = false;  // true for Per-Channel Hadamard (LINGPACK 2)
};

struct CpuColdPrefillJob {
    const std::uint32_t* gate{};
    const std::uint32_t* up{};
    const std::uint32_t* down{};
    std::uint8_t gate_bits = 4;
    std::uint8_t up_bits = 4;
    std::uint8_t down_bits = 4;
    const std::uint16_t* tok_indices{}; // [count] indices into pc_in_q / pc_in_sc
    std::size_t count = 0;
    float* out_base{};                  // [count * hidden] contiguous FP32 output
};

// Persistent multi-threaded CPU AVX-VNNI / AVX2 executor for native XMX packed
// INT4/INT8 MoE experts stored in host RAM.
class CpuColdMoeExecutor {
public:
    explicit CpuColdMoeExecutor(std::size_t threads = 0);
    ~CpuColdMoeExecutor();
    CpuColdMoeExecutor(const CpuColdMoeExecutor&) = delete;
    CpuColdMoeExecutor& operator=(const CpuColdMoeExecutor&) = delete;

    // Run a batch of independent single-row cold expert FFNs in parallel on CPU.
    void run_batch(std::span<const CpuColdJob> jobs, std::size_t hidden, std::size_t intermediate);

    // Run a batch of multi-row Per-Channel Hadamard cold experts in parallel on CPU using
    // pre-quantized (FWHT + per-token INT8) inputs from GPU.
    void run_prefill_batch(std::span<const CpuColdPrefillJob> jobs,
                           const std::int8_t* pc_in_q, const float* pc_in_sc,
                           std::size_t total_rows, std::size_t hidden, std::size_t intermediate);

    // Returns true if AVX-VNNI is active on this CPU.
    bool has_avx_vnni() const noexcept;
    std::size_t thread_count() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace maya::qwen4
