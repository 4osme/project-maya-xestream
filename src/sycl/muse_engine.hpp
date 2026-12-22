#pragma once

#include "muse_engram.hpp"
#include "muse_ops.hpp"

#include <filesystem>
#include <memory>
#include <span>
#include <vector>

namespace maya::muse {

struct Settings {
    std::size_t context = 4096;
    std::size_t prefill_batch = 1024;
    std::vector<std::size_t> layers_per_gpu; // empty = put all 52 layers on GPU 0 if it fits, else split
    std::size_t moe_top_k = 4;               // MoE-4 active experts on middle layers (1..4, default 4 = exact)
    bool profile = false;
    std::string dump_l1_path;                // Optional: dump Layer-1 input hidden states [T, 6656] f32 for Engram calib
    EngramConfig engram;                     // Optional NemoSand Layer-1 Engram graft
};

class Engine {
public:
    Engine(const std::filesystem::path& pack_dir, std::vector<sycl::device> devices, const Settings& settings);
    ~Engine();
    Engine(const Engine&) = delete;
    Engine& operator=(const Engine&) = delete;

    std::vector<float> prefill(std::span<const std::uint32_t> tokens, bool want_logits = true);
    std::vector<float> decode(std::uint32_t token);
    // Batched forward returning logits for EVERY token in `tokens` (for lossless n-gram speculative verify)
    std::vector<std::vector<float>> forward_all_logits(std::span<const std::uint32_t> tokens);

    void reset();
    void rollback(std::size_t new_pos);
    std::size_t position() const noexcept;
    bool is_moe4() const noexcept;
    void print_profile() const;

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<sycl::device> arc_devices();

} // namespace maya::muse
