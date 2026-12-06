#pragma once

#include "xmx_quant.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace maya::qwen4 {

struct SidecarTensor {
    std::string name;
    std::vector<std::size_t> shape;
    std::size_t offset = 0;
    std::size_t nbytes = 0;
};

// Reader for QWEN4_BF16_SIDECAR_V1 (<stem>.json + <stem>.bin) with mmap backing
// and BF16 -> XMX VNNI / FP32 conversion helpers.
class Bf16Sidecar {
public:
    Bf16Sidecar() = default;
    ~Bf16Sidecar();
    Bf16Sidecar(const Bf16Sidecar&) = delete;
    Bf16Sidecar& operator=(const Bf16Sidecar&) = delete;

    // Returns false if <dir>/<stem>.json or <dir>/<stem>.bin does not exist.
    bool open(const std::filesystem::path& dir, std::string_view stem);
    void release() noexcept;
    bool is_open() const noexcept { return mapped_ != nullptr; }
    bool has(std::string_view name) const;
    int expert_bits() const noexcept { return expert_bits_; }

    const SidecarTensor& tensor(std::string_view name) const;
    const std::uint16_t* raw_bf16(const SidecarTensor& t) const;
    const std::byte* raw_bytes(const SidecarTensor& t) const;

    // Convert a 1D/ND BF16 sidecar tensor to FP32 on host.
    std::vector<float> decode_f32(std::string_view name, std::size_t expected_elems = 0) const;

    // Pack a 2D [outputs, inputs] BF16 matrix into XMX VNNI uint32_t words for maya::xmx::multiply_bf16.
    std::vector<std::uint32_t> pack_vnni_2d(std::string_view name,
                                            std::size_t outputs, std::size_t inputs) const;

    // Pack a single [outputs, inputs] slice from a 3D [E, R, C] BF16 tensor into XMX VNNI words.
    std::vector<std::uint32_t> pack_vnni_3d_slice(std::string_view name,
                                                  std::size_t slice_idx, std::size_t slice_row_offset,
                                                  std::size_t total_slice_rows,
                                                  std::size_t outputs, std::size_t inputs) const;

    static std::vector<std::uint32_t> pack_bf16_matrix_to_vnni(const std::uint16_t* src,
                                                               std::size_t outputs, std::size_t inputs);

private:
    const std::byte* mapped_ = nullptr;
    std::size_t file_size_ = 0;
    int expert_bits_ = 0;
    std::unordered_map<std::string, SidecarTensor> tensors_;
};

} // namespace maya::qwen4
