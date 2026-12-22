#include "ling_pack.hpp"
#include "ling_ops.hpp"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstring>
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
    bool is_v2 = false;
    if (!std::getline(file, line)) {
        throw std::runtime_error("cannot read header at " + (root / "index.txt").string());
    }
    if (nextn) {
        if (line != "LINGNEXTN 1") {
            throw std::runtime_error("expected LINGNEXTN 1 at " + (root / "index.txt").string());
        }
    } else if (line == "LINGPACK 2") {
        is_v2 = true;
    } else if (line != "LINGPACK 1") {
        throw std::runtime_error("expected LINGPACK 1 or LINGPACK 2 at " + (root / "index.txt").string());
    }
    const auto bytes = std::filesystem::file_size(root / "weights.bin");
    if (bytes == 0 || bytes > std::numeric_limits<std::ptrdiff_t>::max()) {
        throw std::runtime_error("invalid Ling weights.bin length");
    }
    size_ = static_cast<std::size_t>(bytes);
    std::size_t previous_end = 0;
    auto is_routed_expert = [](std::string_view name) {
        return name.find(".e.") != std::string_view::npos &&
               (name.ends_with(".g") || name.ends_with(".u") || name.ends_with(".d"));
    };
    auto is_non_routed_pc = [](std::string_view name) {
        return name.ends_with(".attn.qkv") || name.ends_with(".attn.z") ||
               name.ends_with(".attn.a") || name.ends_with(".attn.b") ||
               name.ends_with(".attn.q") || name.ends_with(".attn.g") ||
               name.ends_with(".attn.q_gate") || name.ends_with(".attn.k") ||
               name.ends_with(".attn.v") || name.ends_with(".attn.idx_qk") ||
               name.ends_with(".attn.o") || name.ends_with(".ff.g") ||
               name.ends_with(".ff.u") || name.ends_with(".ff.d");
    };
    while (std::getline(file, line)) {
        if (line.empty()) continue;
        if (is_v2 && line.starts_with("meta ")) {
            std::istringstream mrow(line.substr(5));
            std::string key, val;
            if (!(mrow >> key >> val)) {
                throw std::runtime_error("invalid LINGPACK 2 meta line: " + line.substr(0, 160));
            }
            if (key == "format") format_name_ = val;
            else if (key == "expert_quant") expert_per_channel_ = (val == "per_channel");
            else if (key == "non_routed_quant") non_routed_per_channel_ = (val == "per_channel");
            else if (key == "i2_grid") i2_mode_ = (val == "odd") ? 1 : (val == "vq4d") ? 2 : 0;
            else if (key == "hadamard_gate_up") hadamard_gate_up_ = std::stoull(val);
            else if (key == "hadamard_down") hadamard_down_ = std::stoull(val);
            else if (key == "hadamard_non_routed") hadamard_non_routed_ = std::stoull(val);
            else if (key == "hadamard_o_proj") hadamard_o_proj_ = std::stoull(val);
            else if (key == "hadamard_shared_down") hadamard_shared_down_ = std::stoull(val);
            continue;
        }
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
        } else if (expert_per_channel_ && is_routed_expert(name)) {
            t.per_channel = true;
            t.hadamard_block_size = name.ends_with(".d") ? hadamard_down_ : hadamard_gate_up_;
            t.bytes = mul(mul(xmx::per_channel_word_count(t.outputs, t.inputs, static_cast<xmx::Bits>(t.bits)),
                              t.batches), sizeof(std::uint32_t));
        } else if (non_routed_per_channel_ && is_non_routed_pc(name)) {
            t.per_channel = true;
            if (name.ends_with(".attn.o")) t.hadamard_block_size = hadamard_o_proj_;
            else if (name.ends_with(".ff.d")) t.hadamard_block_size = hadamard_shared_down_;
            else t.hadamard_block_size = hadamard_non_routed_;
            t.bytes = mul(mul(xmx::per_channel_word_count(t.outputs, t.inputs, static_cast<xmx::Bits>(t.bits)),
                              t.batches), sizeof(std::uint32_t));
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

#ifdef _WIN32
    const auto bin_path = root / "weights.bin";
    HANDLE file_handle = ::CreateFileW(bin_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL | FILE_FLAG_SEQUENTIAL_SCAN, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                "open Ling weights.bin");
    }
    LARGE_INTEGER file_sz{};
    if (!::GetFileSizeEx(file_handle, &file_sz) || file_sz.QuadPart <= 0 ||
        static_cast<std::uintmax_t>(file_sz.QuadPart) != bytes) {
        ::CloseHandle(file_handle);
        throw std::runtime_error("Ling weights.bin changed during open");
    }
    file_handle_ = file_handle;
#else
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
    fd_ = fd;
#endif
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
#ifdef _WIN32
        ::UnmapViewOfFile(mapped_);
#else
        munmap(const_cast<std::byte*>(mapped_), size_);
#endif
        mapped_ = nullptr;
    }
#ifdef _WIN32
    if (file_handle_) {
        ::CloseHandle(static_cast<HANDLE>(file_handle_));
        file_handle_ = nullptr;
    }
#else
    if (fd_ >= 0) {
        close(fd_);
        fd_ = -1;
    }
#endif
}

void Pack::ensure_mapped() const {
    if (mapped_) return;
#ifdef _WIN32
    if (!file_handle_) throw std::logic_error("Ling pack payload has already been released");
    HANDLE mapping = ::CreateFileMappingW(static_cast<HANDLE>(file_handle_), nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                "CreateFileMapping Ling weights.bin");
    }
    void* address = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    const DWORD map_err = ::GetLastError();
    ::CloseHandle(mapping);
    if (!address) {
        throw std::system_error(static_cast<int>(map_err), std::system_category(),
                                "MapViewOfFile Ling weights.bin");
    }
    mapped_ = static_cast<const std::byte*>(address);
#else
    if (fd_ < 0) throw std::logic_error("Ling pack payload has already been released");
    const auto address = mmap(nullptr, size_, PROT_READ, MAP_PRIVATE, fd_, 0);
    if (address == MAP_FAILED) {
        throw std::system_error(errno, std::generic_category(), "mmap Ling weights.bin");
    }
    mapped_ = static_cast<const std::byte*>(address);
#endif
}

void Pack::read_into(const Tensor& t, std::size_t sub_offset, void* dst, std::size_t len) const {
    if (sub_offset > t.bytes || len > t.bytes - sub_offset) {
        throw std::out_of_range("Ling pack read_into out of tensor bounds");
    }
    if (len == 0) return;
    if (mapped_) {
        std::memcpy(dst, mapped_ + t.offset + sub_offset, len);
        return;
    }
    const std::size_t file_off = t.offset + sub_offset;
    auto* out = static_cast<std::byte*>(dst);
    std::size_t done = 0;
#ifdef _WIN32
    if (!file_handle_) throw std::logic_error("Ling pack payload has already been released");
    while (done < len) {
        const std::size_t chunk = std::min<std::size_t>(len - done, 1u << 28);
        const std::uint64_t pos = static_cast<std::uint64_t>(file_off + done);
        OVERLAPPED ov{};
        ov.Offset = static_cast<DWORD>(pos & 0xFFFFFFFFull);
        ov.OffsetHigh = static_cast<DWORD>(pos >> 32);
        DWORD got = 0;
        if (!::ReadFile(static_cast<HANDLE>(file_handle_), out + done, static_cast<DWORD>(chunk), &got, &ov)) {
            throw std::system_error(static_cast<int>(::GetLastError()), std::system_category(),
                                    "ReadFile Ling weights.bin");
        }
        if (got == 0) throw std::runtime_error("unexpected EOF reading Ling weights.bin");
        done += static_cast<std::size_t>(got);
    }
#else
    if (fd_ < 0) throw std::logic_error("Ling pack payload has already been released");
    while (done < len) {
        const ssize_t n = pread(fd_, out + done, len - done, static_cast<off_t>(file_off + done));
        if (n < 0) {
            if (errno == EINTR) continue;
            throw std::system_error(errno, std::generic_category(), "pread Ling weights.bin");
        }
        if (n == 0) throw std::runtime_error("unexpected EOF reading Ling weights.bin");
        done += static_cast<std::size_t>(n);
    }
    if (sub_offset + len == t.bytes) {
        (void)posix_fadvise(fd_, static_cast<off_t>(t.offset), static_cast<off_t>(t.bytes), POSIX_FADV_DONTNEED);
    }
#endif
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
    ensure_mapped();
    return mapped_ + t.offset;
}

} // namespace maya::ling
