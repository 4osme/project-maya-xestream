#include "qwen4_sidecar.hpp"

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
#include <sstream>
#include <stdexcept>

namespace maya::qwen4 {
namespace {

std::string extract_string_field(const std::string& obj, const std::string& key) {
    const auto p = obj.find(key);
    if (p == std::string::npos) return {};
    const auto col = obj.find(':', p + key.size());
    const auto q1 = obj.find('"', col + 1);
    const auto q2 = obj.find('"', q1 + 1);
    if (col == std::string::npos || q1 == std::string::npos || q2 == std::string::npos) return {};
    return obj.substr(q1 + 1, q2 - q1 - 1);
}

std::size_t extract_uint_field(const std::string& obj, const std::string& key) {
    const auto p = obj.find(key);
    if (p == std::string::npos) return 0;
    const auto col = obj.find(':', p + key.size());
    if (col == std::string::npos) return 0;
    std::istringstream iss(obj.substr(col + 1));
    std::size_t v = 0;
    iss >> v;
    return v;
}

std::vector<std::size_t> extract_shape_field(const std::string& obj) {
    std::vector<std::size_t> out;
    const auto p = obj.find("\"shape\"");
    if (p == std::string::npos) return out;
    const auto lb = obj.find('[', p);
    const auto rb = obj.find(']', lb);
    if (lb == std::string::npos || rb == std::string::npos) return out;
    std::string body = obj.substr(lb + 1, rb - lb - 1);
    std::replace(body.begin(), body.end(), ',', ' ');
    std::istringstream iss(body);
    std::size_t v = 0;
    while (iss >> v) out.push_back(v);
    return out;
}

} // namespace

Bf16Sidecar::~Bf16Sidecar() { release(); }

void Bf16Sidecar::release() noexcept {
    if (mapped_) {
#ifdef _WIN32
        ::UnmapViewOfFile(mapped_);
#else
        ::munmap(const_cast<std::byte*>(mapped_), file_size_);
#endif
        mapped_ = nullptr;
        file_size_ = 0;
    }
}

bool Bf16Sidecar::open(const std::filesystem::path& dir, std::string_view stem) {
    const auto json_path = dir / (std::string(stem) + ".json");
    const auto bin_path = dir / (std::string(stem) + ".bin");
    if (!std::filesystem::is_regular_file(json_path) || !std::filesystem::is_regular_file(bin_path)) {
        return false;
    }

    std::ifstream ifs(json_path);
    std::stringstream ss;
    ss << ifs.rdbuf();
    const std::string text = ss.str();
    if (text.find("QWEN4_BF16_SIDECAR_V1") == std::string::npos) {
        throw std::runtime_error("unsupported BF16 sidecar format in " + json_path.string());
    }
    expert_bits_ = static_cast<int>(extract_uint_field(text, "\"expert_bits\""));

    const auto arr_pos = text.find("\"tensors\"");
    if (arr_pos == std::string::npos) {
        throw std::runtime_error("missing tensors array in " + json_path.string());
    }
    std::size_t pos = text.find('[', arr_pos);
    tensors_.clear();
    while (pos != std::string::npos) {
        const auto ob = text.find('{', pos);
        if (ob == std::string::npos) break;
        const auto cb = text.find('}', ob);
        if (cb == std::string::npos) break;
        const std::string obj = text.substr(ob, cb - ob + 1);
        SidecarTensor t;
        t.name = extract_string_field(obj, "\"name\"");
        t.shape = extract_shape_field(obj);
        t.offset = extract_uint_field(obj, "\"offset\"");
        t.nbytes = extract_uint_field(obj, "\"nbytes\"");
        if (!t.name.empty()) {
            tensors_.emplace(t.name, std::move(t));
        }
        pos = cb + 1;
    }

#ifdef _WIN32
    HANDLE file_handle = ::CreateFileW(bin_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                                       OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (file_handle == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("failed to open " + bin_path.string() +
                                 " (Win32 error " + std::to_string(::GetLastError()) + ")");
    }
    LARGE_INTEGER li{};
    if (!::GetFileSizeEx(file_handle, &li) || li.QuadPart <= 0) {
        ::CloseHandle(file_handle);
        throw std::runtime_error("invalid sidecar binary size: " + bin_path.string());
    }
    file_size_ = static_cast<std::size_t>(li.QuadPart);
    HANDLE mapping = ::CreateFileMappingW(file_handle, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mapping) {
        const DWORD err = ::GetLastError();
        ::CloseHandle(file_handle);
        file_size_ = 0;
        throw std::runtime_error("CreateFileMapping failed for " + bin_path.string() +
                                 " (Win32 error " + std::to_string(err) + ")");
    }
    void* addr = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
    const DWORD map_err = ::GetLastError();
    ::CloseHandle(mapping);
    ::CloseHandle(file_handle);
    if (!addr) {
        file_size_ = 0;
        throw std::runtime_error("MapViewOfFile failed for " + bin_path.string() +
                                 " (Win32 error " + std::to_string(map_err) + ")");
    }
    mapped_ = static_cast<const std::byte*>(addr);
#else
    const int fd = ::open(bin_path.c_str(), O_RDONLY | O_CLOEXEC);
    if (fd < 0) {
        throw std::runtime_error("failed to open " + bin_path.string() + ": " + std::strerror(errno));
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size <= 0) {
        ::close(fd);
        throw std::runtime_error("invalid sidecar binary size: " + bin_path.string());
    }
    file_size_ = static_cast<std::size_t>(st.st_size);
    void* addr = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    const int err = errno;
    ::close(fd);
    if (addr == MAP_FAILED) {
        file_size_ = 0;
        throw std::runtime_error("mmap failed for " + bin_path.string() + ": " + std::strerror(err));
    }
    mapped_ = static_cast<const std::byte*>(addr);
#endif
    return true;
}

bool Bf16Sidecar::has(std::string_view name) const {
    return tensors_.find(std::string(name)) != tensors_.end();
}

const SidecarTensor& Bf16Sidecar::tensor(std::string_view name) const {
    auto it = tensors_.find(std::string(name));
    if (it == tensors_.end()) {
        throw std::runtime_error("missing BF16 sidecar tensor: " + std::string(name));
    }
    return it->second;
}

const std::uint16_t* Bf16Sidecar::raw_bf16(const SidecarTensor& t) const {
    return reinterpret_cast<const std::uint16_t*>(raw_bytes(t));
}

const std::byte* Bf16Sidecar::raw_bytes(const SidecarTensor& t) const {
    if (!mapped_ || t.offset > file_size_ || t.nbytes > file_size_ - t.offset) {
        throw std::runtime_error("BF16 sidecar tensor out of bounds: " + t.name);
    }
    return mapped_ + t.offset;
}

std::vector<float> Bf16Sidecar::decode_f32(std::string_view name, std::size_t expected_elems) const {
    const auto& t = tensor(name);
    const std::size_t count = t.nbytes / sizeof(std::uint16_t);
    if (expected_elems && count != expected_elems) {
        throw std::runtime_error("unexpected BF16 sidecar element count for " + std::string(name));
    }
    const auto* src = raw_bf16(t);
    std::vector<float> out(count);
    for (std::size_t i = 0; i < count; ++i) {
        out[i] = std::bit_cast<float>(static_cast<std::uint32_t>(src[i]) << 16);
    }
    return out;
}

std::vector<std::uint32_t> Bf16Sidecar::pack_bf16_matrix_to_vnni(const std::uint16_t* src,
                                                                 std::size_t outputs, std::size_t inputs) {
    const std::size_t groups = (inputs + xmx::group_k - 1) / xmx::group_k;
    std::vector<std::uint32_t> words(xmx::bf16_word_count(outputs, inputs), 0u);
    for (std::size_t n = 0; n < outputs; ++n) {
        const std::size_t nt = n / xmx::tile_n;
        const std::size_t nl = n % xmx::tile_n;
        const std::uint16_t* row = src + n * inputs;
        for (std::size_t k = 0; k < inputs; ++k) {
            const std::size_t g = k / xmx::group_k;
            const std::size_t lk = k % xmx::group_k;
            const std::size_t block = nt * groups + g;
            const std::size_t idx = (block * (xmx::group_k / 2) + (lk / 2)) * xmx::tile_n + nl;
            words[idx] |= static_cast<std::uint32_t>(row[k]) << (16u * (lk & 1u));
        }
    }
    return words;
}

std::vector<std::uint32_t> Bf16Sidecar::pack_vnni_2d(std::string_view name,
                                                     std::size_t outputs, std::size_t inputs) const {
    const auto& t = tensor(name);
    if (t.nbytes != outputs * inputs * sizeof(std::uint16_t)) {
        throw std::runtime_error("unexpected BF16 2D matrix bytes for " + std::string(name));
    }
    return pack_bf16_matrix_to_vnni(raw_bf16(t), outputs, inputs);
}

std::vector<std::uint32_t> Bf16Sidecar::pack_vnni_3d_slice(std::string_view name,
                                                           std::size_t slice_idx, std::size_t slice_row_offset,
                                                           std::size_t total_slice_rows,
                                                           std::size_t outputs, std::size_t inputs) const {
    const auto& t = tensor(name);
    const std::size_t slice_elems = total_slice_rows * inputs;
    const std::size_t elem_offset = slice_idx * slice_elems + slice_row_offset * inputs;
    if ((elem_offset + outputs * inputs) * sizeof(std::uint16_t) > t.nbytes) {
        throw std::runtime_error("BF16 3D slice out of bounds for " + std::string(name));
    }
    return pack_bf16_matrix_to_vnni(raw_bf16(t) + elem_offset, outputs, inputs);
}

} // namespace maya::qwen4
