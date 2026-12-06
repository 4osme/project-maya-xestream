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
    void release_payload() noexcept;
private:
    void validate_nextn() const;
    const std::byte* mapped_ = nullptr;
    std::size_t size_ = 0;
    std::unordered_map<std::string, Tensor> index_;
};

} // namespace maya::ling
