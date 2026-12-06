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

    // Returns true if AVX-VNNI is active on this CPU.
    bool has_avx_vnni() const noexcept;
    std::size_t thread_count() const noexcept;

private:
    struct Impl;
    Impl* impl_;
};

} // namespace maya::qwen4
