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

inline constexpr std::uint32_t image_token_id = 248056;
inline constexpr std::size_t vision_depth = 27;
inline constexpr std::size_t vision_hidden = 1152;
inline constexpr std::size_t vision_heads = 16;
inline constexpr std::size_t vision_head_dim = 72;
inline constexpr std::size_t vision_intermediate = 4304;
inline constexpr std::size_t vision_in_channels = 3;
inline constexpr std::size_t vision_patch_size = 16;
inline constexpr std::size_t vision_temporal_patch = 2;
inline constexpr std::size_t vision_patch_dim =
    vision_in_channels * vision_temporal_patch * vision_patch_size * vision_patch_size; // 1536
inline constexpr std::size_t vision_spatial_merge = 2;
inline constexpr std::size_t vision_num_pos_embed = 2304; // 48 x 48
inline constexpr std::size_t vision_merged_dim =
    vision_spatial_merge * vision_spatial_merge * vision_hidden; // 4608

// 27-layer BF16 Vision Encoder running on Battlemage XMX (device 0 / B70).
// Loaded from <pack>/vision_bf16.{bin,json}; safely inactive if sidecar is absent.
class VisionEncoder {
public:
    VisionEncoder(sycl::queue& compute_q, sycl::queue& copy_q,
                  const std::filesystem::path& pack_dir);
    ~VisionEncoder();
    VisionEncoder(const VisionEncoder&) = delete;
    VisionEncoder& operator=(const VisionEncoder&) = delete;

    bool active() const noexcept;
    std::size_t vram_bytes() const noexcept;

    // Encode preprocessed patches [grid_t * grid_h * grid_w, 1536] ->
    // [grid_t * (grid_h / 2) * (grid_w / 2), 2048] text-space embeddings.
    std::vector<float> encode(std::span<const float> patches,
                              std::size_t grid_t, std::size_t grid_h, std::size_t grid_w);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace maya::qwen4
