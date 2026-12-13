#pragma once

#include "xmx_quant.hpp"

#include <filesystem>
#include <string>
#include <string_view>
#include <unordered_map>

namespace maya::ling {

struct Tensor {
    unsigned bits; // 0 = fp32; 16 = NextN BF16 VNNI; otherwise packed signed integers
    std::size_t batches;
    std::size_t outputs;
    std::size_t inputs;
    std::size_t offset;
    std::size_t bytes;
    bool per_channel = false;
    std::size_t hadamard_block_size = 0;
};

class Pack {
public:
    enum class Kind { target, nextn };
    static constexpr unsigned bf16_bits = static_cast<unsigned>(xmx::Bits::bf16);
    explicit Pack(const std::filesystem::path& root, Kind kind = Kind::target);
    ~Pack();
    Pack(const Pack&) = delete;
    Pack& operator=(const Pack&) = delete;
    const Tensor& tensor(std::string_view name, std::size_t outputs, std::size_t inputs,
                         std::size_t batches = 1) const;
    const void* data(const Tensor& tensor) const;
    void read_into(const Tensor& tensor, std::size_t sub_offset, void* dst, std::size_t len) const;
    void release_payload() noexcept;
    bool expert_per_channel() const noexcept { return expert_per_channel_; }
    bool non_routed_per_channel() const noexcept { return non_routed_per_channel_; }
    bool i2_odd() const noexcept { return i2_mode_ == 1; }
    int i2_mode() const noexcept { return i2_mode_; }
    std::size_t hadamard_gate_up() const noexcept { return hadamard_gate_up_; }
    std::size_t hadamard_down() const noexcept { return hadamard_down_; }
    std::size_t hadamard_non_routed() const noexcept { return hadamard_non_routed_; }
    std::size_t hadamard_o_proj() const noexcept { return hadamard_o_proj_; }
    std::size_t hadamard_shared_down() const noexcept { return hadamard_shared_down_; }
    const std::string& format_name() const noexcept { return format_name_; }
private:
    void validate_nextn() const;
    void ensure_mapped() const;
    mutable const std::byte* mapped_ = nullptr;
    void* file_handle_ = nullptr; // Win32 HANDLE when _WIN32
    int fd_ = -1;                 // POSIX fd when !_WIN32
    std::size_t size_ = 0;
    std::unordered_map<std::string, Tensor> index_;
    bool expert_per_channel_ = false;
    bool non_routed_per_channel_ = false;
    int i2_mode_ = 0; // 0 = even, 1 = odd, 2 = vq4d
    std::size_t hadamard_gate_up_ = 0;
    std::size_t hadamard_down_ = 0;
    std::size_t hadamard_non_routed_ = 0;
    std::size_t hadamard_o_proj_ = 0;
    std::size_t hadamard_shared_down_ = 0;
    std::string format_name_;
};

} // namespace maya::ling
