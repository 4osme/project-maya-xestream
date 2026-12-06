#include "ling_pack.hpp"
#include "ling_ops.hpp"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <bit>
#include <cerrno>
#include <fstream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <system_error>

namespace maya::ling {
namespace {
std::size_t mul(std::size_t a, std::size_t b) {
    if (!a || !b || a > std::numeric_limits<std::size_t>::max() / b) {
        throw std::runtime_error("invalid Ling pack tensor size");
    }
    return a * b;
}
} // namespace

Pack::Pack(const std::filesystem::path& root, Kind kind) {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    std::ifstream file(root / "index.txt");
    std::string line;
    const bool nextn = kind == Kind::nextn;
    const std::string_view header = nextn ? "LINGNEXTN 1" : "LINGPACK 1";
    if (!std::getline(file, line) || line != header) {
        throw std::runtime_error("expected " + std::string(header) + " at " + (root / "index.txt").string());
    }
    const auto bytes = std::filesystem::file_size(root / "weights.bin");
    if (bytes == 0 || bytes > std::numeric_limits<std::ptrdiff_t>::max()) {
        throw std::runtime_error("invalid Ling weights.bin length");
    }
    size_ = static_cast<std::size_t>(bytes);
    std::size_t previous_end = 0;
    while (std::getline(file, line)) {
        Tensor t{};
        std::istringstream row(line);
        std::string name;
        if (nextn) {
            std::string type;
            row >> name >> type;
            if (type == "bf16_vnni") t.bits = bf16_bits;
            else if (type != "f32") throw std::runtime_error("invalid NextN tensor type: " + name);
        } else {
            row >> name >> t.bits;
        }
        if (!(row >> t.batches >> t.outputs >> t.inputs >> t.offset) ||
            (row >> std::ws).peek() != std::char_traits<char>::eof() || t.offset % 64 != 0) {
            throw std::runtime_error("invalid Ling tensor index line: " + line.substr(0, 160));
        }
        if (t.bits == 0) {
            t.bytes = mul(mul(mul(t.batches, t.outputs), t.inputs), sizeof(float));
        } else if (nextn) {
            t.bytes = mul(mul(xmx::bf16_word_count(t.outputs, t.inputs), t.batches), sizeof(std::uint32_t));
        } else {
            t.bytes = mul(mul(xmx::packed_word_count(t.outputs, t.inputs, static_cast<xmx::Bits>(t.bits)),
                              t.batches), sizeof(std::uint32_t));
        }
        if (t.offset > size_ || t.bytes > size_ - t.offset || !index_.emplace(name, t).second) {
            throw std::runtime_error("duplicate or out-of-bounds Ling tensor: " + name);
        }
        if (nextn) {
            if (t.offset < previous_end) throw std::runtime_error("unordered or overlapping NextN tensor: " + name);
            previous_end = t.offset + t.bytes;
        }
    }
    if (file.bad() || index_.empty()) {
        throw std::runtime_error("cannot read Ling pack index");
    }
    if (nextn) {
        if (previous_end != size_) throw std::runtime_error("unexpected trailing NextN bytes");
        validate_nextn();
    }

    const int fd = open((root / "weights.bin").c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::system_error(errno, std::generic_category(), "open Ling weights.bin");
    }
    struct stat info{};
    const int stat_status = fstat(fd, &info);
    if (stat_status || !S_ISREG(info.st_mode) || static_cast<std::uintmax_t>(info.st_size) != bytes) {
        close(fd);
        throw std::runtime_error("Ling weights.bin changed during open");
    }
    const auto address = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int error = errno;
    close(fd);
    if (address == MAP_FAILED) {
        throw std::system_error(error, std::generic_category(), "mmap Ling weights.bin");
    }
    mapped_ = static_cast<const std::byte*>(address);
}

void Pack::validate_nextn() const {
    auto require = [&](std::string_view name, unsigned bits, std::size_t out,
                       std::size_t in, std::size_t batch = 1) {
        if (tensor(name, out, in, batch).bits != bits) {
            throw std::runtime_error("wrong precision in NextN pack: " + std::string(name));
        }
    };
    require("eh", bf16_bits, hidden, 2 * hidden);
    for (auto name : {"enorm", "hnorm", "final_norm", "attn_norm", "ffn_norm"}) require(name, 0, 1, hidden);
    require("attn.kv_norm", 0, 1, mla_latent);
    require("attn.q", bf16_bits, heads * (mla_nope + mla_rope), hidden);
    require("attn.kv", bf16_bits, mla_cache_width, hidden);
    require("attn.g", bf16_bits, heads, hidden);
    require("attn.o", bf16_bits, hidden, heads * mla_value);
    require("attn.wk", bf16_bits, mla_latent, mla_nope, heads);
    require("attn.wv", bf16_bits, mla_value, mla_latent, heads);
    require("router", 0, expert_count, hidden);
    require("router_bias", 0, 1, expert_count);
    auto expert = [&](const std::string& prefix) {
        require(prefix + ".g", bf16_bits, expert_intermediate, hidden);
        require(prefix + ".u", bf16_bits, expert_intermediate, hidden);
        require(prefix + ".d", bf16_bits, hidden, expert_intermediate);
    };
    expert("ff");
    for (std::size_t i = 0; i < expert_count; ++i) expert("e." + std::to_string(i));
    if (index_.size() != 18 + 3 * expert_count) throw std::runtime_error("unexpected NextN tensor count");
}

Pack::~Pack() {
    release_payload();
}

void Pack::release_payload() noexcept {
    if (mapped_) {
        munmap(const_cast<std::byte*>(mapped_), size_);
        mapped_ = nullptr;
    }
}

const Tensor& Pack::tensor(std::string_view name, std::size_t outputs, std::size_t inputs,
                           std::size_t batches) const {
    auto it = index_.find(std::string(name));
    if (it == index_.end()) {
        throw std::runtime_error("missing native Ling tensor: " + std::string(name));
    }
    const auto& t = it->second;
    if (t.outputs != outputs || t.inputs != inputs || t.batches != batches) {
        throw std::runtime_error("unexpected Ling tensor shape: " + std::string(name));
    }
    return t;
}

const void* Pack::data(const Tensor& t) const {
    if (!mapped_) throw std::logic_error("Ling pack payload is no longer mapped");
    return mapped_ + t.offset;
}

} // namespace maya::ling
