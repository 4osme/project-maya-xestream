#include "qwen4_engine.hpp"
#include "qwen4_engram.hpp"
#include "cpu_cold_moe.hpp"
#include "qwen4_mtp.hpp"
#include "qwen4_vision.hpp"
#include "ling_pack.hpp"
#include "ling_route_map.hpp"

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
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <iomanip>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <future>
#include <iostream>
#include <limits>
#include <map>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <unordered_map>

namespace maya::qwen4 {
namespace {
constexpr std::size_t mib = 1 << 20;
constexpr std::size_t width_align = 64;
constexpr unsigned f32 = 0, int8 = 8, quantized = 100;

using Pack = maya::ling::Pack;
using Tensor = maya::ling::Tensor;
using Ref = const Tensor*;
using Refs = std::array<Ref, 3>;
using RoutedTask = maya::ling::PackedRouteMap<max_prefill_batch>;
constexpr std::size_t expert_row_tile(std::size_t rows) {
    return rows == 1 ? 0 : rows <= 4 ? 1 : 2;
}
struct DeviceRoute {
    std::uint16_t count{};
    std::uint32_t pool_row_offset{};
    std::array<std::uint16_t, max_prefill_batch> entries{};
};
static_assert(routes == 8 && max_prefill_batch * routes <= 65536);

std::size_t total_bytes(std::span<const Ref> refs) {
    std::size_t out = 0;
    for (auto t : refs) out += t->bytes;
    return out;
}

std::array<void*, 3> expert_views(void* base, const Refs& refs) {
    auto* p = static_cast<std::byte*>(base);
    return {p, p + refs[0]->bytes, p + refs[0]->bytes + refs[1]->bytes};
}

using Heat = std::array<std::array<std::uint64_t, expert_count>, layers>;
Heat load_hot_profile(const std::filesystem::path& explicit_file, const std::filesystem::path& pack_root) {
    Heat heat{};
    std::filesystem::path file = explicit_file;
    if (file.empty()) {
        const auto auto_json = pack_root / "hot_experts.json";
        const auto parent_json = pack_root.parent_path() / "hot_experts.json";
        if (std::filesystem::is_regular_file(auto_json)) {
            file = auto_json;
        } else if (std::filesystem::is_regular_file(parent_json)) {
            file = parent_json;
        } else {
            return heat;
        }
    }
    std::ifstream in(file);
    if (!in.is_open()) {
        throw std::runtime_error("failed to open Qwen4 hot profile file: " + file.string());
    }
    std::stringstream ss;
    ss << in.rdbuf();
    const std::string text = ss.str();
    const auto first_non_ws = text.find_first_not_of(" \t\r\n");
    if (first_non_ws == std::string::npos) return heat;

    if (text[first_non_ws] == '{') {
        // Parse hot_experts.json: {"layers": {"0": [2, 3, ...], ...}}
        const auto layers_pos = text.find("\"layers\"");
        if (layers_pos == std::string::npos) return heat;
        std::size_t pos = text.find('{', layers_pos);
        if (pos == std::string::npos) return heat;
        ++pos;
        std::size_t loaded_entries = 0;
        while (pos < text.size()) {
            const auto q1 = text.find('"', pos);
            if (q1 == std::string::npos) break;
            const auto q2 = text.find('"', q1 + 1);
            if (q2 == std::string::npos) break;
            const std::string key = text.substr(q1 + 1, q2 - q1 - 1);
            const auto lb = text.find('[', q2 + 1);
            const auto rb = (lb != std::string::npos) ? text.find(']', lb + 1) : std::string::npos;
            if (lb == std::string::npos || rb == std::string::npos) break;
            std::size_t l = layers;
            try { l = static_cast<std::size_t>(std::stoul(key)); } catch (...) { l = layers; }
            if (l < layers) {
                std::string body = text.substr(lb + 1, rb - lb - 1);
                std::replace(body.begin(), body.end(), ',', ' ');
                std::istringstream iss(body);
                std::size_t e = 0;
                std::uint64_t rank = 0;
                while (iss >> e) {
                    if (e < expert_count) {
                        heat[l][e] = (10000ull > rank) ? (10000ull - rank) : 1ull;
                        ++rank;
                        ++loaded_entries;
                    }
                }
            }
            pos = rb + 1;
            const auto next_brace = text.find('}', pos);
            const auto next_quote = text.find('"', pos);
            if (next_quote == std::string::npos || (next_brace != std::string::npos && next_brace < next_quote)) {
                break;
            }
        }
        if (loaded_entries > 0) {
            std::cerr << "Qwen4 hot_experts profile auto-loaded from " << file
                      << " (" << loaded_entries << " layer-expert entries)\n";
        }
        return heat;
    }

    std::istringstream lines(text);
    std::string line;
    while (std::getline(lines, line)) {
        if (line.empty()) continue;
        std::size_t l = 0, e = 0;
        std::uint64_t count = 0;
        std::istringstream row(line);
        if (!(row >> l >> e >> count) || l >= layers || e >= expert_count ||
            (row >> std::ws).peek() != std::char_traits<char>::eof()) {
            throw std::runtime_error("invalid Qwen4 hot profile row");
        }
        heat[l][e] = count;
    }
    return heat;
}

struct HcSchema {
    Ref norm{}, down{}, up{}, inject{};
};

struct Schema {
    std::vector<Ref> fixed;
    std::vector<Refs> experts;
    HcSchema hc_attn{}, hc_mlp{};
    // GDN
    Ref qkv{}, z{}, a{}, b{}, conv{}, gdn_norm{}, a_log{}, dt_bias{};
    // QSA
    Ref q_gate{}, k{}, v{}, q_norm{}, k_norm{}, idx_qk{}, idx_q_norm{}, idx_k_norm{};
    // Common attention out
    Ref o{};
    // PLE (Layer 1 only)
    Ref ple_conv{}, ple_key{}, ple_value{}, ple_norm_conv{}, ple_norm_key{}, ple_norm_query{};
    // MoE
    Ref router{}, shared_gate{};
    Refs shared{};
};

Ref need(const Pack& pack, std::string_view name, std::size_t rows, std::size_t cols,
         unsigned bits, std::size_t batches = 1) {
    const auto& t = pack.tensor(name, rows, cols, batches);
    if (bits == quantized ? (t.bits != 2 && t.bits != 4 && t.bits != 8) : t.bits != bits) {
        throw std::runtime_error("wrong precision in Qwen4 pack: " + std::string(name));
    }
    return &t;
}

Ref optional_tensor(const Pack& pack, std::string_view name, std::size_t rows, std::size_t cols,
                    unsigned bits) {
    try {
        return need(pack, name, rows, cols, bits, 1);
    } catch (const std::runtime_error&) {
        return nullptr;
    }
}

Schema describe(const Pack& pack, std::size_t layer, bool mixed) {
    Schema l;
    const std::string prefix = "l." + std::to_string(layer) + ".";
    auto add = [&](std::string_view name, std::size_t rows, std::size_t cols, unsigned bits) {
        auto result = need(pack, prefix + std::string(name), rows, cols, bits, 1);
        l.fixed.push_back(result);
        return result;
    };
    const auto pbits = mixed ? quantized : int8;

    auto add_hc = [&](std::string_view tag, HcSchema& hc) {
        hc.norm = add(std::string(tag) + ".norm", 1, hc_width, f32);
        hc.down = add(std::string(tag) + ".down", hc_lowrank, hc_width, pbits);
        hc.up = add(std::string(tag) + ".up", hc_width, hc_lowrank, pbits);
        hc.inject = add(std::string(tag) + ".inject", hc_streams, hc_width, f32);
    };
    add_hc("hc_attn", l.hc_attn);
    add_hc("hc_mlp", l.hc_mlp);

    if (qsa_layer(layer)) {
        l.q_gate = add("attn.q_gate", qsa_q_gate_width, hidden, pbits);
        l.k = add("attn.k", qsa_kv_width, hidden, pbits);
        l.v = add("attn.v", qsa_kv_width, hidden, pbits);
        l.o = add("attn.o", hidden, qsa_q_width, pbits);
        l.q_norm = add("attn.q_norm", 1, qsa_head_dim, f32);
        l.k_norm = add("attn.k_norm", 1, qsa_head_dim, f32);
        l.idx_qk = add("attn.idx_qk", qsa_idx_qk_width, hidden, pbits);
        l.idx_q_norm = add("attn.idx_q_norm", 1, qsa_idx_dim, f32);
        l.idx_k_norm = add("attn.idx_k_norm", 1, qsa_idx_dim, f32);
    } else {
        l.qkv = add("attn.qkv", gdn_qkv_width, hidden, pbits);
        l.z = add("attn.z", gdn_v_width, hidden, pbits);
        l.a = add("attn.a", gdn_v_heads, hidden, pbits);
        l.b = add("attn.b", gdn_v_heads, hidden, pbits);
        l.conv = add("attn.conv", gdn_qkv_width, gdn_conv_taps, f32);
        l.gdn_norm = add("attn.norm", 1, gdn_head_dim, f32);
        l.o = add("attn.o", hidden, gdn_v_width, pbits);
        l.a_log = add("attn.a_log", 1, gdn_v_heads, f32);
        l.dt_bias = add("attn.dt_bias", 1, gdn_v_heads, f32);
    }

    if (layer == ple_layer) {
        l.ple_conv = add("ple.conv", ple_width, ple_conv_taps, f32);
        l.ple_key = add("ple.key", ple_width, hidden, pbits);
        l.ple_value = add("ple.value", hidden, hidden, pbits);
        l.ple_norm_conv = add("ple.norm_conv", 1, ple_width, f32);
        l.ple_norm_key = add("ple.norm_key", 1, ple_width, f32);
        l.ple_norm_query = add("ple.norm_query", 1, ple_width, f32);
    }

    l.router = add("router", expert_count, hidden, f32);
    l.shared = {add("ff.g", shared_intermediate, hidden, pbits),
                add("ff.u", shared_intermediate, hidden, pbits),
                add("ff.d", hidden, shared_intermediate, pbits)};
    l.shared_gate = add("ff.gate", 1, hidden, f32);

    for (std::size_t e = 0; e < expert_count; ++e) {
        const std::string base = prefix + "e." + std::to_string(e) + ".";
        l.experts.push_back({
            need(pack, base + "g", expert_intermediate, hidden, quantized),
            need(pack, base + "u", expert_intermediate, hidden, quantized),
            need(pack, base + "d", hidden, expert_intermediate, quantized),
        });
    }
    return l;
}

// On-demand SSD streaming or DRAM-resident mmap reader for ple_ngram.bin + ple_ngram.json
class PleSsdReader {
public:
    PleSsdReader() = default;
    ~PleSsdReader() {
#ifdef _WIN32
        if (mapped_) {
            ::UnmapViewOfFile(mapped_);
            mapped_ = nullptr;
            file_size_ = 0;
        }
        if (iocp_ != nullptr) {
            ::CloseHandle(iocp_);
            iocp_ = nullptr;
        }
        if (file_ != INVALID_HANDLE_VALUE) {
            ::CloseHandle(file_);
            file_ = INVALID_HANDLE_VALUE;
        }
#else
        if (mapped_) {
            ::munmap(const_cast<std::byte*>(mapped_), file_size_);
            mapped_ = nullptr;
            file_size_ = 0;
        }
        if (fd_ >= 0) ::close(fd_);
#endif
    }
    PleSsdReader(const PleSsdReader&) = delete;
    PleSsdReader& operator=(const PleSsdReader&) = delete;

    bool open_dir(const std::filesystem::path& dir, bool ram_mode = false, bool direct_io = false) {
        const auto json_path = dir / "ple_ngram.json";
        const auto bin_path = dir / "ple_ngram.bin";
        if (!std::filesystem::is_regular_file(json_path) || !std::filesystem::is_regular_file(bin_path)) {
            return false;
        }
        std::ifstream ifs(json_path);
        std::stringstream ss;
        ss << ifs.rdbuf();
        const std::string text = ss.str();

        multipliers_ = parse_int_array(text, "\"layer_multipliers\"");
        head_offsets_ = parse_int_array(text, "\"ngram_heads_offsets\"");
        head_vocab_ = parse_int_array(text, "\"ngram_heads_vocab_sizes\"");
        shard_offsets_ = parse_shard_field(text, "\"offset\"");
        shard_rows_ = parse_shard_rows(text);
        if (multipliers_.size() < ple_ngram || head_offsets_.size() < ple_heads ||
            head_vocab_.size() < ple_heads || shard_offsets_.empty() ||
            shard_offsets_.size() != shard_rows_.size()) {
            throw std::runtime_error("invalid ple_ngram.json metadata");
        }
        shard_row_prefix_.clear();
        shard_row_prefix_.reserve(shard_rows_.size() + 1);
        std::uint64_t total_rows = 0;
        shard_row_prefix_.push_back(0);
        for (const auto sr : shard_rows_) {
            total_rows += sr;
            shard_row_prefix_.push_back(total_rows);
        }
        if (total_rows == 0) {
            throw std::runtime_error("invalid ple_ngram.json: zero total shard rows");
        }
#ifdef _WIN32
        file_ = ::CreateFileW(bin_path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr,
                              OPEN_EXISTING,
                              FILE_ATTRIBUTE_NORMAL | FILE_FLAG_RANDOM_ACCESS | FILE_FLAG_OVERLAPPED,
                              nullptr);
        if (file_ == INVALID_HANDLE_VALUE) {
            throw std::runtime_error("failed to open ple_ngram.bin (Win32 error " +
                                     std::to_string(::GetLastError()) + ")");
        }
        if (ram_mode) {
            LARGE_INTEGER li{};
            if (::GetFileSizeEx(file_, &li) && li.QuadPart > 0) {
                HANDLE mapping = ::CreateFileMappingW(file_, nullptr, PAGE_READONLY, 0, 0, nullptr);
                if (mapping) {
                    void* addr = ::MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, 0);
                    ::CloseHandle(mapping);
                    if (addr) {
                        mapped_ = static_cast<const std::byte*>(addr);
                        file_size_ = static_cast<std::size_t>(li.QuadPart);
                        WIN32_MEMORY_RANGE_ENTRY range{addr, file_size_};
                        ::PrefetchVirtualMemory(::GetCurrentProcess(), 1, &range, 0);
                    }
                }
            }
        }
        if (!mapped_) {
            iocp_ = ::CreateIoCompletionPort(file_, nullptr, 0, 1);
            if (!iocp_) {
                throw std::runtime_error("failed to create IOCP for ple_ngram.bin (Win32 error " +
                                         std::to_string(::GetLastError()) + ")");
            }
            skip_iocp_on_success_ = (::SetFileCompletionNotificationModes(
                file_, FILE_SKIP_COMPLETION_PORT_ON_SUCCESS | FILE_SKIP_SET_EVENT_ON_HANDLE) != 0);
            cache_.assign(kCacheSlots, CacheEntry{});
        }
#else
        direct_io_ = false;
        fd_ = -1;
#if defined(__linux__) && defined(O_DIRECT)
        if (!ram_mode && direct_io) {
            fd_ = ::open(bin_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (fd_ >= 0) {
                direct_io_ = true;
            } else {
                std::cerr << "Qwen4 PLE O_DIRECT open failed (" << std::strerror(errno)
                          << "); falling back to buffered pread\n";
            }
        }
#endif
        if (fd_ < 0) {
            fd_ = ::open(bin_path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (fd_ < 0) {
            throw std::runtime_error("failed to open ple_ngram.bin: " + std::string(std::strerror(errno)));
        }
        if (ram_mode) {
            struct stat st{};
            if (::fstat(fd_, &st) == 0 && st.st_size > 0) {
                void* addr = ::mmap(nullptr, static_cast<std::size_t>(st.st_size), PROT_READ, MAP_PRIVATE, fd_, 0);
                if (addr != MAP_FAILED) {
                    mapped_ = static_cast<const std::byte*>(addr);
                    file_size_ = static_cast<std::size_t>(st.st_size);
                    ::madvise(addr, file_size_, MADV_WILLNEED);
                }
            }
        } else if (direct_io_) {
            linux_cache_.assign(kLinuxCacheSlots, LinuxCacheEntry{});
        }
#endif
        return true;
    }

#ifdef _WIN32
    bool active() const { return file_ != INVALID_HANDLE_VALUE; }
#else
    bool active() const { return fd_ >= 0; }
#endif
    bool ram_resident() const { return mapped_ != nullptr; }
    bool direct_io() const {
#ifdef _WIN32
        return false;
#else
        return direct_io_;
#endif
    }

    // One 256-byte pread per (token, head) - a cold chunk would otherwise wait 16 x rows times the
    // device latency on the calling thread. The token chain is sequential, the reads are not, so the
    // offsets are computed serially and the reads are spread over a few threads.
    std::size_t lookup_batch(std::span<const std::uint32_t> tokens, std::array<std::uint32_t, 2>& prev_tokens,
                             float* dst_fp32, std::size_t& read_ops) const {
        static_assert(ple_heads * ple_head_dim == hidden);
        const std::size_t rows = tokens.size();
        const std::size_t items = rows * ple_heads;
        if (!items) return 0;

        std::vector<std::uint64_t> offsets(items);
        const std::size_t num_shards = shard_offsets_.size();
        const std::uint64_t total_rows = shard_row_prefix_.back();
        const std::size_t heads_per_ngram = ple_heads / (ple_ngram - 1); // 16 / 2 = 8
        for (std::size_t r = 0; r < rows; ++r) {
            // Qwen4ExpTextNGramEmbedding: shifted_tokens[0]=curr, [1]=prev1, [2]=prev2
            const std::int64_t t_prev2 = static_cast<std::int64_t>(prev_tokens[0]);
            const std::int64_t t_prev1 = static_cast<std::int64_t>(prev_tokens[1]);
            const std::int64_t t_curr = static_cast<std::int64_t>(tokens[r]);
            prev_tokens[0] = prev_tokens[1];
            prev_tokens[1] = tokens[r];

            const std::int64_t mixed_2 = (t_curr * multipliers_[0]) ^ (t_prev1 * multipliers_[1]);
            const std::int64_t mixed_3 = mixed_2 ^ (t_prev2 * multipliers_[2]);

            for (std::size_t head = 0; head < ple_heads; ++head) {
                const std::int64_t v_size = std::max<std::int64_t>(1, head_vocab_[head]);
                const std::int64_t mixed = (head < heads_per_ngram) ? mixed_2 : mixed_3;
                const std::int64_t rem = ((mixed % v_size) + v_size) % v_size; // torch.remainder
                const std::uint64_t global_id =
                    static_cast<std::uint64_t>(head_offsets_[head] + rem) % total_rows;
                // Contiguous Shard(0) row sharding across 128 shards
                const auto it = std::upper_bound(shard_row_prefix_.begin(), shard_row_prefix_.end(), global_id);
                const std::size_t shard = std::min<std::size_t>(
                    num_shards - 1, static_cast<std::size_t>(it - shard_row_prefix_.begin() - 1));
                const std::uint64_t local_row = global_id - shard_row_prefix_[shard];
                offsets[r * ple_heads + head] =
                    shard_offsets_[shard] + local_row * ple_head_dim * sizeof(std::uint16_t);
            }
        }

#ifdef _WIN32
        if (!mapped_) {
            constexpr std::size_t kQueueDepth = 64;
            constexpr DWORD want = static_cast<DWORD>(ple_head_dim * sizeof(std::uint16_t));
            struct IoSlot {
                OVERLAPPED ov{};
                std::size_t item_idx = 0;
                std::uint64_t off = 0;
                std::array<std::uint16_t, ple_head_dim> bf{};
            };
            std::array<IoSlot, kQueueDepth> slots{};
            std::array<std::size_t, kQueueDepth> free_stack{};
            std::size_t free_top = kQueueDepth;
            for (std::size_t s = 0; s < kQueueDepth; ++s) free_stack[s] = s;

            auto unpack_row = [&](std::size_t item_idx, const std::uint16_t* bf_row) {
                float* out_row = dst_fp32 + item_idx * ple_head_dim;
                for (std::size_t d = 0; d < ple_head_dim; ++d) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(bf_row[d]) << 16;
                    out_row[d] = std::bit_cast<float>(bits);
                }
            };
            auto cache_slot = [](std::uint64_t off) -> std::size_t {
                return static_cast<std::size_t>(((off >> 8) * 11400714819323198485ull) >> (64 - kCacheBits));
            };

            std::size_t in_flight = 0;
            std::size_t next_item = 0;
            std::size_t ssd_reads = 0;
            std::array<OVERLAPPED_ENTRY, kQueueDepth> completions{};

            while (next_item < items || in_flight > 0) {
                while (next_item < items && free_top > 0) {
                    const std::uint64_t off = offsets[next_item];
                    if (!cache_.empty()) {
                        const auto& ce = cache_[cache_slot(off)];
                        if (ce.off == off) {
                            unpack_row(next_item, ce.bf.data());
                            ++next_item;
                            continue;
                        }
                    }
                    const std::size_t s = free_stack[--free_top];
                    auto& slot = slots[s];
                    slot.ov = OVERLAPPED{};
                    slot.ov.Offset = static_cast<DWORD>(off & 0xFFFFFFFFull);
                    slot.ov.OffsetHigh = static_cast<DWORD>(off >> 32);
                    slot.item_idx = next_item++;
                    slot.off = off;
                    DWORD got = 0;
                    const BOOL ok = ::ReadFile(file_, slot.bf.data(), want, &got, &slot.ov);
                    if (ok) {
                        if (skip_iocp_on_success_) {
                            if (got != want) throw std::runtime_error("ReadFile short read on ple_ngram.bin");
                            unpack_row(slot.item_idx, slot.bf.data());
                            if (!cache_.empty()) {
                                auto& ce = cache_[cache_slot(slot.off)];
                                ce.off = slot.off;
                                ce.bf = slot.bf;
                            }
                            ++ssd_reads;
                            free_stack[free_top++] = s;
                        } else {
                            ++in_flight;
                        }
                    } else {
                        const DWORD err = ::GetLastError();
                        if (err != ERROR_IO_PENDING) {
                            throw std::runtime_error("ReadFile failed on ple_ngram.bin (Win32 error " +
                                                     std::to_string(err) + ")");
                        }
                        ++in_flight;
                    }
                }
                if (in_flight > 0) {
                    ULONG removed = 0;
                    if (!::GetQueuedCompletionStatusEx(iocp_, completions.data(),
                                                       static_cast<ULONG>(kQueueDepth),
                                                       &removed, INFINITE, FALSE) || removed == 0) {
                        throw std::runtime_error("GetQueuedCompletionStatusEx failed on ple_ngram.bin (Win32 error " +
                                                 std::to_string(::GetLastError()) + ")");
                    }
                    for (ULONG c = 0; c < removed; ++c) {
                        if (completions[c].dwNumberOfBytesTransferred != want) {
                            throw std::runtime_error("overlapped ReadFile short read on ple_ngram.bin");
                        }
                        const auto* ov_ptr = completions[c].lpOverlapped;
                        const auto* slot_ptr = reinterpret_cast<const IoSlot*>(ov_ptr);
                        const std::size_t s = static_cast<std::size_t>(slot_ptr - slots.data());
                        unpack_row(slots[s].item_idx, slots[s].bf.data());
                        if (!cache_.empty()) {
                            auto& ce = cache_[cache_slot(slots[s].off)];
                            ce.off = slots[s].off;
                            ce.bf = slots[s].bf;
                        }
                        ++ssd_reads;
                        --in_flight;
                        free_stack[free_top++] = s;
                    }
                }
            }
            read_ops += ssd_reads;
            return ssd_reads * ple_head_dim * sizeof(std::uint16_t);
        }
#else
        if (!mapped_ && direct_io_) {
            auto cache_slot = [](std::uint64_t off) -> std::size_t {
                return static_cast<std::size_t>(((off >> 8) * 11400714819323198485ull) >> (64 - kLinuxCacheBits));
            };
            auto unpack_row = [&](std::size_t item_idx, const std::uint16_t* bf_row) {
                float* out_row = dst_fp32 + item_idx * ple_head_dim;
                for (std::size_t d = 0; d < ple_head_dim; ++d) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(bf_row[d]) << 16;
                    out_row[d] = std::bit_cast<float>(bits);
                }
            };
            struct PleMiss { std::size_t item_idx; std::uint64_t off; std::array<std::uint16_t, ple_head_dim> bf; };
            std::vector<PleMiss> misses;
            misses.reserve(items);
            for (std::size_t i = 0; i < items; ++i) {
                const std::uint64_t off = offsets[i];
                const auto& ce = linux_cache_[cache_slot(off)];
                if (ce.off == off) {
                    unpack_row(i, ce.bf.data());
                } else {
                    misses.push_back(PleMiss{i, off, {}});
                }
            }
            if (!misses.empty()) {
                std::atomic<bool> direct_failed{false};
                const std::size_t n_miss = misses.size();
                const std::size_t n_th = n_miss >= 4 ? std::min<std::size_t>(8, n_miss) : 1;
                auto dworker = [&](std::size_t first, std::size_t last) {
                    alignas(4096) std::uint8_t aligned_buf[8192];
                    constexpr std::size_t row_bytes = ple_head_dim * sizeof(std::uint16_t);
                    for (std::size_t m = first; m < last; ++m) {
                        const std::uint64_t off = misses[m].off;
                        const std::uint64_t a0 = off & ~4095ull;
                        const std::size_t skip = static_cast<std::size_t>(off - a0);
                        const std::size_t want = ((skip + row_bytes + 4095ull) & ~4095ull);
                        const ssize_t got = ::pread(fd_, aligned_buf, want, static_cast<off_t>(a0));
                        if (got < static_cast<ssize_t>(skip + row_bytes)) {
                            direct_failed.store(true, std::memory_order_relaxed);
                            return;
                        }
                        std::memcpy(misses[m].bf.data(), aligned_buf + skip, row_bytes);
                        unpack_row(misses[m].item_idx, misses[m].bf.data());
                    }
                };
                if (n_th <= 1) {
                    dworker(0, n_miss);
                } else {
                    std::vector<std::thread> pool;
                    pool.reserve(n_th - 1);
                    for (std::size_t t = 1; t < n_th; ++t) {
                        const std::size_t i0 = (n_miss * t) / n_th;
                        const std::size_t i1 = (n_miss * (t + 1)) / n_th;
                        if (i0 < i1) pool.emplace_back(dworker, i0, i1);
                    }
                    dworker(0, n_miss / n_th);
                    for (auto& th : pool) th.join();
                }
                if (direct_failed.load(std::memory_order_relaxed)) {
                    throw std::runtime_error("O_DIRECT pread failed on ple_ngram.bin");
                }
                for (const auto& m : misses) {
                    auto& ce = linux_cache_[cache_slot(m.off)];
                    ce.off = m.off;
                    ce.bf = m.bf;
                }
                read_ops += n_miss;
                return n_miss * ple_head_dim * sizeof(std::uint16_t);
            }
            return 0;
        }
#endif
        const std::size_t threads = mapped_
            ? (items < 256 ? 1 : std::min<std::size_t>(std::max(1u, std::thread::hardware_concurrency()), 8))
            : read_threads(items);
        std::atomic<bool> failed{false};
        auto worker = [&](std::size_t first, std::size_t last) {
            if (mapped_) {
                for (std::size_t i = first; i < last; ++i) {
                    const auto off = static_cast<std::size_t>(offsets[i]);
                    if (off + ple_head_dim * sizeof(std::uint16_t) > file_size_) {
                        failed.store(true, std::memory_order_relaxed);
                        return;
                    }
                    const auto* bf_row = reinterpret_cast<const std::uint16_t*>(mapped_ + off);
                    float* out_row = dst_fp32 + i * ple_head_dim;
                    for (std::size_t d = 0; d < ple_head_dim; ++d) {
                        const std::uint32_t bits = static_cast<std::uint32_t>(bf_row[d]) << 16;
                        out_row[d] = std::bit_cast<float>(bits);
                    }
                }
                return;
            }
            std::array<std::uint16_t, ple_head_dim> bf_row{};
            for (std::size_t i = first; i < last; ++i) {
#ifdef _WIN32
                OVERLAPPED ov{};
                ov.Offset = static_cast<DWORD>(offsets[i] & 0xFFFFFFFFull);
                ov.OffsetHigh = static_cast<DWORD>(offsets[i] >> 32);
                DWORD got = 0;
                const DWORD want = static_cast<DWORD>(bf_row.size() * sizeof(std::uint16_t));
                if (!::ReadFile(file_, bf_row.data(), want, &got, &ov) || got != want) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
#else
                const ssize_t got = ::pread(fd_, bf_row.data(), bf_row.size() * sizeof(std::uint16_t),
                                            static_cast<off_t>(offsets[i]));
                if (got != static_cast<ssize_t>(bf_row.size() * sizeof(std::uint16_t))) {
                    failed.store(true, std::memory_order_relaxed);
                    return;
                }
#endif
                float* out_row = dst_fp32 + i * ple_head_dim;
                for (std::size_t d = 0; d < ple_head_dim; ++d) {
                    const std::uint32_t bits = static_cast<std::uint32_t>(bf_row[d]) << 16;
                    out_row[d] = std::bit_cast<float>(bits);
                }
            }
        };
        if (threads <= 1) {
            worker(0, items);
        } else {
            const std::size_t span = (items + threads - 1) / threads;
            std::vector<std::thread> pool;
            pool.reserve(threads - 1);
            for (std::size_t t = 1; t < threads; ++t) {
                const std::size_t first = std::min(items, t * span);
                const std::size_t last = std::min(items, first + span);
                if (first >= last) break;
                pool.emplace_back(worker, first, last);
            }
            worker(0, std::min(items, span));
            for (auto& thread : pool) thread.join();
        }
        if (failed.load(std::memory_order_relaxed)) throw std::runtime_error("pread failed on ple_ngram.bin");

        read_ops += items;
        return items * ple_head_dim * sizeof(std::uint16_t);
    }

private:
    // MAYA_PLE_THREADS overrides the reader width (0 = one thread per hardware thread, capped at 32).
    // The reads are 256-byte blocking preads, so the useful width is the device's queue depth, not
    // the core count: 4x the cores (8..32) measured best both cold and warm on the B70 host.
    static std::size_t read_threads(std::size_t items) {
        static const std::size_t wanted = [] {
            const char* env = std::getenv("MAYA_PLE_THREADS");
            std::size_t n = env ? static_cast<std::size_t>(std::max(0, std::atoi(env))) : 0;
            if (!n) {
                const auto hw = std::max(1u, std::thread::hardware_concurrency());
                n = std::clamp<std::size_t>(4 * static_cast<std::size_t>(hw), 8, 32);
            }
            return std::clamp<std::size_t>(n, 1, 32);
        }();
        return items >= 256 ? wanted : 1;
    }

    static std::vector<std::int64_t> parse_int_array(const std::string& text, const std::string& key) {
        std::vector<std::int64_t> out;
        const auto pos = text.find(key);
        if (pos == std::string::npos) return out;
        const auto lb = text.find('[', pos);
        const auto rb = text.find(']', lb);
        if (lb == std::string::npos || rb == std::string::npos) return out;
        std::string body = text.substr(lb + 1, rb - lb - 1);
        std::replace(body.begin(), body.end(), ',', ' ');
        std::istringstream iss(body);
        std::int64_t v = 0;
        while (iss >> v) out.push_back(v);
        return out;
    }

    static std::vector<std::uint64_t> parse_shard_field(const std::string& text, const std::string& key) {
        std::vector<std::uint64_t> out;
        const auto s_pos = text.find("\"shards\"");
        if (s_pos == std::string::npos) return out;
        std::size_t pos = s_pos;
        while ((pos = text.find(key, pos)) != std::string::npos) {
            const auto colon = text.find(':', pos);
            if (colon == std::string::npos) break;
            std::istringstream iss(text.substr(colon + 1));
            std::uint64_t v = 0;
            if (iss >> v) out.push_back(v);
            pos = colon + 1;
        }
        return out;
    }

    static std::vector<std::uint64_t> parse_shard_rows(const std::string& text) {
        std::vector<std::uint64_t> out;
        const auto s_pos = text.find("\"shards\"");
        if (s_pos == std::string::npos) return out;
        std::size_t pos = s_pos;
        while ((pos = text.find("\"shape\"", pos)) != std::string::npos) {
            const auto lb = text.find('[', pos);
            if (lb == std::string::npos) break;
            std::istringstream iss(text.substr(lb + 1));
            std::uint64_t rows = 0;
            if (iss >> rows) out.push_back(rows);
            pos = lb + 1;
        }
        return out;
    }

#ifdef _WIN32
    static constexpr unsigned kCacheBits = 19; // 524,288 x 264 B ~= 138 MiB direct-mapped RAM cache
    static constexpr std::size_t kCacheSlots = std::size_t{1} << kCacheBits;
    struct CacheEntry {
        std::uint64_t off = std::numeric_limits<std::uint64_t>::max();
        std::array<std::uint16_t, ple_head_dim> bf{};
    };
    HANDLE file_ = INVALID_HANDLE_VALUE;
    HANDLE iocp_ = nullptr;
    bool skip_iocp_on_success_ = false;
    mutable std::vector<CacheEntry> cache_;
#else
    static constexpr unsigned kLinuxCacheBits = 18; // 262,144 x 264 B ~= 69 MiB direct-mapped RAM cache
    static constexpr std::size_t kLinuxCacheSlots = std::size_t{1} << kLinuxCacheBits;
    struct LinuxCacheEntry {
        std::uint64_t off = std::numeric_limits<std::uint64_t>::max();
        std::array<std::uint16_t, ple_head_dim> bf{};
    };
    int fd_ = -1;
    bool direct_io_ = false;
    mutable std::vector<LinuxCacheEntry> linux_cache_;
#endif
    const std::byte* mapped_ = nullptr;
    std::size_t file_size_ = 0;
    std::vector<std::int64_t> multipliers_, head_offsets_, head_vocab_;
    std::vector<std::uint64_t> shard_offsets_, shard_rows_, shard_row_prefix_;
};

class Arena {
public:
    Arena(sycl::queue& queue, bool host, std::size_t budget = std::numeric_limits<std::size_t>::max())
        : q_(queue), host_(host), budget_(budget) {}
    ~Arena() {
        q_.wait();
        for (auto* p : owning_) sycl::free(p, q_);
    }
    void* allocate(std::size_t count) {
        if (count > budget_ - used_) {
            throw std::runtime_error("Qwen4 USM pool exceeds VRAM budget (" +
                                     std::to_string((used_ + count) / mib) + " MiB > " +
                                     std::to_string(budget_ / mib) + " MiB)");
        }
        void* ptr = host_ ? sycl::aligned_alloc_host(width_align, count, q_)
                          : sycl::aligned_alloc_device(width_align, count, q_);
        if (!ptr) throw std::bad_alloc();
        owning_.push_back(ptr);
        used_ += count;
        return ptr;
    }
    template <typename T>
    T* alloc(std::size_t count) { return static_cast<T*>(allocate(count * sizeof(T))); }
    void stage_upload(void* ptr, std::size_t bytes) {
        upload_ = static_cast<std::byte*>(ptr);
        upload_size_ = bytes;
    }
    std::size_t allocated() const { return used_; }
    void* weight(const Pack& pack, Ref t) {
        auto& res = resident_[&pack];
        const auto key = std::pair{t->offset, t->bytes};
        if (auto it = res.find(key); it != res.end()) return it->second;
        auto* p = suballocate(t->bytes);
        if (host_) {
            pack.read_into(*t, 0, p, t->bytes);
        } else {
            for (std::size_t i = 0; i < t->bytes; i += upload_size_) {
                const auto size = std::min(upload_size_, t->bytes - i);
                pack.read_into(*t, i, upload_, size);
                q_.memcpy(p + i, upload_, size).wait_and_throw();
            }
        }
        res.emplace(key, p);
        return p;
    }
    std::array<void*, 3> cold_expert(const Pack& pack, const Refs& refs) {
        if (!host_) throw std::logic_error("coalesced cold tensors must be host-resident");
        ExpertKey key{};
        for (std::size_t i = 0; i < refs.size(); ++i) {
            if (refs[i]->bytes % width_align) throw std::logic_error("unaligned Qwen4 cold tensor size");
            key[i] = {refs[i]->offset, refs[i]->bytes};
        }
        auto& blobs = cold_blobs_[&pack];
        if (const auto found = blobs.find(key); found != blobs.end()) return expert_views(found->second, refs);
        auto* blob = suballocate(total_bytes(refs));
        auto views = expert_views(blob, refs);
        for (std::size_t i = 0; i < refs.size(); ++i) pack.read_into(*refs[i], 0, views[i], refs[i]->bytes);
        blobs.emplace(key, blob);
        return views;
    }
private:
    std::byte* suballocate(std::size_t bytes) {
        const auto req = (bytes + width_align - 1) & ~(width_align - 1);
        if (remaining_ < req) {
            const auto chunk = std::min(std::max<std::size_t>(req, 64 * mib), budget_ - used_);
            if (chunk < req) {
                throw std::runtime_error("Qwen4 VRAM weight pool exhausted (RAM offload disabled)");
            }
            next_ = static_cast<std::byte*>(allocate(chunk));
            remaining_ = chunk;
        }
        auto* p = next_;
        next_ += req;
        remaining_ -= req;
        return p;
    }
    sycl::queue& q_;
    bool host_;
    std::size_t budget_, used_ = 0;
    std::vector<void*> owning_;
    using ExpertKey = std::array<std::pair<std::size_t, std::size_t>, 3>;
    std::map<const Pack*, std::map<std::pair<std::size_t, std::size_t>, void*>> resident_;
    std::map<const Pack*, std::map<ExpertKey, void*>> cold_blobs_;
    std::byte* next_ = nullptr;
    std::size_t remaining_ = 0;
    std::byte* upload_ = nullptr;
    std::size_t upload_size_ = 0;
};

struct GpuExpertEntry {
    const std::uint32_t* gate;
    const std::uint32_t* up;
    const std::uint32_t* down;
    std::uint8_t bits;
    std::uint8_t down_bits;
};

struct Layer {
    std::unordered_map<Ref, void*> fixed;
    std::vector<std::array<void*, 3>> experts;
    std::vector<bool> hot;
    bool all_hot = false;
    std::uint8_t expert_bits_mask = 0; // bit 0: i2, bit 1: i4, bit 2: i8 (gate/up)
    std::uint8_t down_bits_mask = 0;   // bit 0: i2, bit 1: i4, bit 2: i8 (down)
    GpuExpertEntry* gpu_experts_dev = nullptr;
    struct Sequence {
        float *history{}, *state{};
        float* ple_history{};
        QsaCache qsa{};
    };
    std::array<Sequence, max_sequences> sequence{};
    float *ckpt_history{}, *ckpt_state{}; // GDN rollback checkpoint for MTP 1-step speculation
    float* ckpt_ple_history{};            // PLE conv rollback checkpoint for MTP 1-step speculation
};

struct Lane {
    static sycl::property_list compute_queue_props(bool enable_profiling) {
        const bool use_ooo = (std::getenv("MAYA_OOO_QUEUE") != nullptr);
        if (use_ooo) {
            return enable_profiling ? sycl::property_list{sycl::property::queue::enable_profiling{}}
                                    : sycl::property_list{};
        }
        return enable_profiling
            ? sycl::property_list{sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}}
            : sycl::property_list{sycl::property::queue::in_order{}};
    }

    Lane(const sycl::context& cards, const sycl::device& device, std::size_t context,
         bool has_qsa, bool has_ple, bool allow_offload, std::size_t budget, std::size_t host_budget,
         std::size_t rows, xmx::Dot math, bool enable_profiling = false, bool expert_hadamard = false,
         bool non_routed_hadamard = false)
        : compute(cards, device, compute_queue_props(enable_profiling)),
          copy((!allow_offload && std::getenv("MAYA_SPLIT_COPY_QUEUE") == nullptr &&
                std::getenv("MAYA_OOO_QUEUE") == nullptr)
                   ? compute
                   : sycl::queue(cards, device,
                                 enable_profiling
                                     ? sycl::property_list{sycl::property::queue::in_order{},
                                                           sycl::property::queue::enable_profiling{}}
                                     : sycl::property_list{sycl::property::queue::in_order{}})),
          vram(compute, false, budget), pinned(compute, true, host_budget), dot(math) {
        if (dot != xmx::Dot::bf16) {
            constexpr auto pitch = (hc_width + xmx::group_k - 1) / xmx::group_k; // 64 groups
            const auto padded = (rows + 7) / 8 * 8;
            const auto groups = (expert_hadamard ? std::size_t{1} : xmx::max_jobs) * padded * pitch;
            integer.values = vram.alloc<std::int8_t>(groups * xmx::group_k);
            integer.scales = vram.alloc<float>(groups);
            integer.groups = groups;
            integer.split_k_floats = std::max<std::size_t>(
                8 * std::min<std::size_t>(4, rows) * hc_width,
                8 * rows * hc_lowrank);
            integer.split_k = vram.alloc<float>(integer.split_k_floats);

            if (!(expert_hadamard && non_routed_hadamard)) {
                const auto down_cap = (rows > 2 && dot == xmx::Dot::subbyte) ? prefill_wave_cap : xmx::max_jobs;
                const auto down_groups = expert_hadamard
                                             ? (padded * (shared_intermediate / xmx::group_k))
                                             : (std::max<std::size_t>(down_cap * 4, pitch) * padded);
                down_integer.values = vram.alloc<std::int8_t>(down_groups * xmx::group_k);
                down_integer.scales = vram.alloc<float>(down_groups);
                down_integer.groups = down_groups;
            }
            const auto hc_mid_groups = xmx::row_pad(rows) * (hc_lowrank / xmx::group_k);
            hc_mid_int.values = vram.alloc<std::int8_t>(hc_mid_groups * xmx::group_k);
            hc_mid_int.scales = vram.alloc<float>(hc_mid_groups);
            hc_mid_int.groups = hc_mid_groups;

            if (rows > 2 && !(expert_hadamard && non_routed_hadamard)) {
                prefill_q_values = vram.alloc<std::int8_t>(padded * hidden);
                prefill_q_scales = vram.alloc<float>(padded * (hidden / xmx::group_k));
            }
            if (dot == xmx::Dot::subbyte) {
                fused_jobs_dev = vram.alloc<xmx::FusedSwigluJob>(job_slots * prefill_wave_cap);
                fused_jobs_host = pinned.alloc<xmx::FusedSwigluJob>(job_slots * prefill_wave_cap);
                down_jobs_dev = vram.alloc<xmx::PreparedJob>(job_slots * prefill_wave_cap);
                down_jobs_host = pinned.alloc<xmx::PreparedJob>(job_slots * prefill_wave_cap);
            }
        }
        vram.stage_upload(pinned.allocate(16 * mib), 16 * mib);
        streams = vram.alloc<float>(rows * hc_width);
        hc_fp = vram.alloc<float>(rows * hc_width);
        hc_bf = vram.alloc<xmx::Activation>(rows * hc_width);
        hc_mid = vram.alloc<float>(rows * hc_lowrank);
        hc_mid_bf = vram.alloc<xmx::Activation>(rows * hc_lowrank);
        hc_delta = vram.alloc<float>(rows * hc_width);
        branch_scale = vram.alloc<float>(rows * hc_streams);
        hc_branch_partial = vram.alloc<float>(rows * hc_streams * hc_streams);

        x = vram.alloc<float>(rows * hidden);
        fp_norm = vram.alloc<float>(rows * hidden);
        norm = vram.alloc<xmx::Activation>(rows * hidden);
        branch_out = vram.alloc<float>(rows * hidden);

        qkv = vram.alloc<float>(rows * gdn_qkv_width);
        z = vram.alloc<float>(rows * gdn_v_width);
        a = vram.alloc<float>(rows * gdn_v_heads);
        b = vram.alloc<float>(rows * gdn_v_heads);
        k_qsa = vram.alloc<float>(rows * qsa_kv_width);
        v_qsa = vram.alloc<float>(rows * qsa_kv_width);
        idx_qk = vram.alloc<float>(rows * qsa_idx_qk_width);
        att_out = vram.alloc<float>(rows * gdn_v_width);
        att_bf = vram.alloc<xmx::Activation>(rows * gdn_v_width);

        if (rows >= gdn_wy_chunk) {
            const std::size_t wy_chunks = GdnChunkScratch::chunks_for(rows);
            gdn_wy_scratch = GdnChunkScratch::from_buffers(
                vram.alloc<xmx::Activation>(wy_chunks * GdnChunkScratch::bf_elems_per_chunk()),
                vram.alloc<float>(wy_chunks * gdn_v_heads),
                wy_chunks);
        }
        if (has_qsa) {
            block_scores = vram.alloc<float>(6 * (context / qsa_block_tokens + 1));
            selected_blocks = vram.alloc<std::uint32_t>(6 * qsa_max_blocks);
            qsa_topk_scratch = QsaTopkScratch::from_buffer(vram.alloc<std::uint32_t>(QsaTopkScratch::total_u32()));
            qsa_split_out = vram.alloc<float>(6 * qsa_q_heads * qsa_decode_splits * qsa_head_dim);
            qsa_split_ms = vram.alloc<float>(6 * qsa_q_heads * qsa_decode_splits * 2);
        }
        if (has_ple) {
            ple_host = pinned.alloc<float>(rows * hidden);
            ple_in = vram.alloc<float>(rows * hidden);
            ple_in_bf = vram.alloc<xmx::Activation>(rows * hidden);
            ple_key_out = vram.alloc<float>(rows * ple_width);
            ple_val_out = vram.alloc<float>(rows * hidden);
        }

        // Reserve at least 6*vocab for MTP up to 5-step speculative verification
        const std::size_t logit_rows = std::max<std::size_t>(6, max_sequences);
        logits = vram.alloc<float>(std::max<std::size_t>(logit_rows * vocab, rows * expert_count));
        argmax_ids = vram.alloc<std::uint32_t>(logit_rows);
        argmax_host = pinned.alloc<std::uint32_t>(logit_rows);
        argmax_prob = vram.alloc<float>(logit_rows);
        argmax_prob_host = pinned.alloc<float>(logit_rows);
        cand_host = pinned.alloc<Engine::FilteredCandidate>(logit_rows * filter_cap);
        cand_cnt_host = pinned.alloc<std::uint32_t>(logit_rows);
        token_ids_dev = vram.alloc<std::uint32_t>(rows);
        token_ids_host = pinned.alloc<std::uint32_t>(rows);
        selection = vram.alloc<Selection>(rows);
        host_pick = pinned.alloc<Selection>(rows);
        expert_out = vram.alloc<float>(rows * (routes + 1) * hidden);
        shared_gate = vram.alloc<float>(rows);

        if (rows > 1) {
            const auto map_stride = (rows > 2 && dot == xmx::Dot::subbyte) ? prefill_wave_cap : wave_cap;
            route_maps = vram.alloc<DeviceRoute>(route_slots * map_stride);
            route_staging = pinned.alloc<DeviceRoute>(route_slots * map_stride);
            if (rows > 2 && dot == xmx::Dot::subbyte) {
                const auto pool_rows = std::max<std::size_t>(rows * routes, wave_cap * 2);
                expert_partial_pool = vram.alloc<float>(pool_rows * hidden);
                scatter_dst_stride = rows * routes;
                scatter_dst_dev = vram.alloc<std::uint16_t>(route_slots * scatter_dst_stride);
                scatter_dst_host = pinned.alloc<std::uint16_t>(route_slots * scatter_dst_stride);
            }
        }
        constexpr std::size_t max_expert_words =
            (expert_intermediate * hidden + expert_intermediate * hidden / xmx::group_k * 4) / 4;
        for (std::size_t i = 0; i <= wave_cap; ++i) {
            if (i == wave_cap || dot != xmx::Dot::subbyte) {
                scratch[i] = {vram.alloc<float>(rows * expert_intermediate),
                              vram.alloc<float>(rows * expert_intermediate),
                              vram.alloc<xmx::Activation>(rows * expert_intermediate)};
            }
            if (i < wave_cap) {
                if (rows > 1) {
                    if (!expert_hadamard) {
                        expert_in[i] = vram.alloc<xmx::Activation>(rows * hidden);
                    }
                    if (expert_partial_pool) {
                        // Reuse pool for MTP rows==2 live==2 temporary outputs (at most 2 rows/expert).
                        expert_partial[i] = expert_partial_pool + i * 2 * hidden;
                    } else {
                        expert_partial[i] = vram.alloc<float>(rows * hidden);
                    }
                }
                if (allow_offload) {
                    auto* blob = vram.alloc<std::uint32_t>(3 * max_expert_words);
                    for (std::size_t j = 0; j < 3; ++j) staging[i][j] = blob + j * max_expert_words;
                }
            }
        }
        if (allow_offload) {
            cpu_cold_in = pinned.alloc<float>(8 * hidden);
            cpu_cold_out = pinned.alloc<float>(2 * 8 * routes * hidden);
            if (expert_hadamard && rows > 8) {
                cpu_prefill_q = pinned.alloc<std::int8_t>(rows * hidden);
                cpu_prefill_sc = pinned.alloc<float>(rows);
                cpu_prefill_out_cap = std::min<std::size_t>(rows * routes, 4096u);
                cpu_prefill_out = pinned.alloc<float>(2 * cpu_prefill_out_cap * hidden);
                cpu_prefill_dst_host = pinned.alloc<std::uint16_t>(2 * cpu_prefill_out_cap);
                cpu_prefill_dst_dev = vram.alloc<std::uint16_t>(2 * cpu_prefill_out_cap);
            }
        }
        if (expert_hadamard || non_routed_hadamard) {
            norm_rot = vram.alloc<xmx::Activation>(rows * hidden);
            pc_in_q = vram.alloc<std::int8_t>(rows * hidden);
            pc_in_sc = vram.alloc<float>(rows);
        }
        if (non_routed_hadamard) {
            pc_o_q = vram.alloc<std::int8_t>(rows * gdn_v_width);
            pc_sh_sc = vram.alloc<float>(rows);
        }
        if (expert_hadamard) {
            const std::size_t pool_rows = std::max<std::size_t>(rows * routes, wave_cap * 2);
            pc_gather_q = vram.alloc<std::int8_t>(pool_rows * hidden);
            pc_gather_sc = vram.alloc<float>(pool_rows);
            pc_gate = vram.alloc<float>(pool_rows * expert_intermediate);
            pc_up = vram.alloc<float>(pool_rows * expert_intermediate);
            pc_mid_q = vram.alloc<std::int8_t>(pool_rows * expert_intermediate);
            pc_mid_sc = vram.alloc<float>(pool_rows);
            pc_job_cap = expert_count + (pool_rows + 31) / 32;
            pc_jobs_dev = vram.alloc<xmx::PcDpasJob>(job_slots * 3 * pc_job_cap);
            pc_jobs_host = pinned.alloc<xmx::PcDpasJob>(job_slots * 3 * pc_job_cap);
            pc_tok_dev = vram.alloc<std::uint16_t>(route_slots * pool_rows);
            pc_tok_host = pinned.alloc<std::uint16_t>(route_slots * pool_rows);
            pc_dst_dev = vram.alloc<std::uint16_t>(route_slots * pool_rows);
            pc_dst_host = pinned.alloc<std::uint16_t>(route_slots * pool_rows);
            gpu_exp_cursor = vram.alloc<std::uint32_t>(expert_count);
            pc_pool_stride = pool_rows;
            if (!expert_partial_pool) {
                expert_partial_pool = vram.alloc<float>(pool_rows * hidden);
            }
        }
    }
    ~Lane() { copy.wait(); compute.wait(); }

    sycl::queue compute, copy;
    Arena vram, pinned;
    xmx::Dot dot;
    xmx::IntegerScratch integer, down_integer, hc_mid_int;
    std::int8_t* prefill_q_values{};
    float* prefill_q_scales{};
    static constexpr std::size_t wave_cap = 16;
    static constexpr std::size_t prefill_wave_cap = 64;
    static constexpr std::size_t pc_wave_cap = expert_count;
    static constexpr std::size_t route_slots = 48;
    static constexpr std::size_t job_slots = 128;
    DeviceRoute* route_maps{};
    DeviceRoute* route_staging{};
    std::array<sycl::event, route_slots> route_ready{};
    std::size_t route_next{};
    xmx::FusedSwigluJob *fused_jobs_dev{}, *fused_jobs_host{};
    xmx::PreparedJob *down_jobs_dev{}, *down_jobs_host{};
    std::array<sycl::event, job_slots> job_ready{};
    std::size_t job_next{};
    float* expert_partial_pool{};
    std::uint16_t *scatter_dst_dev{}, *scatter_dst_host{};
    std::size_t scatter_dst_stride{};
    std::array<sycl::event, route_slots> combine_map_ready{};
    std::size_t combine_map_next{};
    std::array<RoutedTask, expert_count> route_groups{};
    std::vector<std::uint32_t> active_experts;
    std::vector<const RoutedTask*> route_ring;

    float *streams{}, *hc_fp{}, *hc_mid{}, *hc_delta{}, *branch_scale{}, *hc_branch_partial{};
    xmx::Activation *hc_bf{}, *hc_mid_bf{};
    float *x{}, *fp_norm{}, *branch_out{};
    xmx::Activation* norm{};
    float *qkv{}, *z{}, *a{}, *b{}, *k_qsa{}, *v_qsa{}, *idx_qk{}, *att_out{};
    xmx::Activation* att_bf{};
    float *block_scores{}, *qsa_split_out{}, *qsa_split_ms{};
    static constexpr std::size_t filter_cap = 2048;
    std::uint32_t *selected_blocks{}, *argmax_ids{}, *argmax_host{}, *token_ids_dev{}, *token_ids_host{};
    float *argmax_prob{}, *argmax_prob_host{};
    Engine::FilteredCandidate* cand_host{};
    std::uint32_t* cand_cnt_host{};
    QsaTopkScratch qsa_topk_scratch{};
    GdnChunkScratch gdn_wy_scratch{};
    float *ple_host{}, *ple_in{}, *ple_key_out{}, *ple_val_out{};
    xmx::Activation* ple_in_bf{};
    float *logits{}, *expert_out{}, *shared_gate{};
    Selection *selection{}, *host_pick{};
    std::array<ExpertScratch, wave_cap + 1> scratch{};
    std::array<xmx::Activation*, wave_cap> expert_in{};
    std::array<float*, wave_cap> expert_partial{};
    std::array<std::array<void*, 3>, wave_cap> staging{};
    float *cpu_cold_in{}, *cpu_cold_out{};
    std::array<Events, 2> cpu_cold_out_ready{};
    std::size_t cpu_cold_slot = 0;
    std::int8_t* cpu_prefill_q{};
    float *cpu_prefill_sc{}, *cpu_prefill_out{};
    std::uint16_t *cpu_prefill_dst_host{}, *cpu_prefill_dst_dev{};
    std::size_t cpu_prefill_out_cap = 0, cpu_prefill_slot = 0;
    std::array<sycl::event, 2> cpu_prefill_out_ready{};
    // XMX-Hadamard per-channel MoE & non-routed scratch
    xmx::Activation* norm_rot{};
    std::int8_t *pc_in_q{}, *pc_o_q{}, *pc_gather_q{}, *pc_mid_q{};
    float *pc_in_sc{}, *pc_sh_sc{}, *pc_gather_sc{}, *pc_gate{}, *pc_up{}, *pc_mid_sc{};
    xmx::PcDpasJob *pc_jobs_dev{}, *pc_jobs_host{};
    std::uint16_t *pc_tok_dev{}, *pc_tok_host{}, *pc_dst_dev{}, *pc_dst_host{};
    std::uint32_t* gpu_exp_cursor{};
    std::size_t pc_pool_stride = 0, pc_job_cap = 0;
};

const float* fp(const Layer& l, Ref t) { return static_cast<const float*>(l.fixed.at(t)); }
Projection proj(Ref t, const void* data) {
    return {static_cast<xmx::Bits>(t->bits), static_cast<const std::uint32_t*>(data)};
}
Expert make_expert(const Refs& refs, const std::array<void*, 3>& ptr) {
    return {proj(refs[0], ptr[0]), proj(refs[1], ptr[1]), proj(refs[2], ptr[2])};
}

std::vector<std::pair<std::size_t, std::size_t>> compute_layer_ranges(
    const std::vector<sycl::device>& devices, const std::vector<std::size_t>& explicit_counts,
    const std::vector<std::size_t>& budgets, const Settings& s) {
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    if (!explicit_counts.empty()) {
        if (explicit_counts.size() != devices.size()) {
            throw std::invalid_argument("--layers-per-gpu count must match GPU count");
        }
        std::size_t start = 0;
        for (const auto c : explicit_counts) {
            if (!c || c > layers - start) throw std::invalid_argument("invalid --layers-per-gpu split");
            ranges.emplace_back(start, start + c);
            start += c;
        }
        if (start != layers) throw std::invalid_argument("--layers-per-gpu must sum to 40");
        return ranges;
    }
    if (devices.size() == 1) {
        ranges.emplace_back(0, layers);
        return ranges;
    }
    // Context- and fixed-overhead-aware multi-GPU split (e.g. Arc Pro B70 32GB + B580 12GB at up to 1M ctx):
    // Account for GPU 0 (embedding + optional vision), last GPU (lm_head + optional MTP weights & KV),
    // and per-QSA-layer KV cache cost. Use exact DP over all contiguous splits to maximize the minimum
    // remaining VRAM headroom ratio across GPUs so no GPU becomes a tight bottleneck at 1M context.
    const std::size_t kv_stride = (s.kv_bits == 4) ? (qsa_kv_width / 2) : qsa_kv_width;
    const double kv_per_qsa = static_cast<double>(s.sequences) * (
        2.0 * static_cast<double>(s.context) * static_cast<double>(kv_stride + qsa_kv_heads * sizeof(sycl::half)) +
        static_cast<double>(s.context / qsa_block_tokens + 1) * static_cast<double>(qsa_idx_dim + sizeof(float)));
    constexpr double layer_w_est = 440.0 * static_cast<double>(mib);

    const std::size_t n_gpus = devices.size();
    std::vector<double> overheads(n_gpus, 0.0);
    for (std::size_t d = 0; d < n_gpus; ++d) {
        double overhead = 170.0 * static_cast<double>(mib); // scratch + GDN states
        if (d == 0) {
            if (!s.emb_host) overhead += 500.0 * static_cast<double>(mib);
            if (s.enable_vision) overhead += 900.0 * static_cast<double>(mib);
        }
        if (d + 1 == n_gpus) {
            overhead += 500.0 * static_cast<double>(mib); // lm_head + hc.final
            if (s.enable_mtp) {
                const double mtp_w = (s.mtp_quant == "w4") ? 650.0 : (s.mtp_quant == "w8" ? 1100.0 : 1800.0);
                overhead += mtp_w * static_cast<double>(mib) + kv_per_qsa;
            }
        }
        overheads[d] = overhead;
    }

    std::array<double, layers + 1> pref{};
    for (std::size_t l = 0; l < layers; ++l) {
        pref[l + 1] = pref[l] + layer_w_est + (qsa_layer(l) ? kv_per_qsa : 0.0);
    }

    // DP: dp[d][e] = maximum achievable minimum remaining VRAM ratio for GPUs 0..d covering layers [0, e).
    constexpr double neg_inf = -1e18;
    std::vector<std::vector<double>> dp(n_gpus, std::vector<double>(layers + 1, neg_inf));
    std::vector<std::vector<std::size_t>> prev_cut(n_gpus, std::vector<std::size_t>(layers + 1, 0));

    auto headroom_ratio = [&](std::size_t d, std::size_t start, std::size_t end) -> double {
        const double b = std::max(1.0, static_cast<double>(budgets[d]));
        const double used = overheads[d] + (pref[end] - pref[start]);
        return (b - used) / b;
    };

    for (std::size_t e = 1; e <= layers - (n_gpus - 1); ++e) {
        dp[0][e] = headroom_ratio(0, 0, e);
        prev_cut[0][e] = 0;
    }
    for (std::size_t d = 1; d < n_gpus; ++d) {
        const std::size_t min_e = d + 1;
        const std::size_t max_e = (d + 1 == n_gpus) ? layers : (layers - (n_gpus - 1 - d));
        const std::size_t e_begin = (d + 1 == n_gpus) ? layers : min_e;
        for (std::size_t e = e_begin; e <= max_e; ++e) {
            double best = neg_inf;
            std::size_t best_k = d;
            for (std::size_t k = d; k < e; ++k) {
                if (dp[d - 1][k] <= neg_inf * 0.5) continue;
                const double r = headroom_ratio(d, k, e);
                const double score = std::min(dp[d - 1][k], r);
                if (score > best + 1e-9) {
                    best = score;
                    best_k = k;
                }
            }
            dp[d][e] = best;
            prev_cut[d][e] = best_k;
        }
    }

    ranges.resize(n_gpus);
    std::size_t cur_end = layers;
    for (std::size_t d = n_gpus; d-- > 0;) {
        const std::size_t start = (d == 0) ? 0 : prev_cut[d][cur_end];
        ranges[d] = {start, cur_end};
        cur_end = start;
    }
    return ranges;
}
} // namespace

struct Engine::SequenceSnapshot {
    std::size_t position = 0;
    std::size_t mtp_position = 0;
    bool mtp_has_prev = false;
    std::array<std::uint32_t, 2> ple_prev_tokens{0, 0};
    struct QsaLayerSnap {
        std::size_t layer_idx = 0;
        std::vector<std::int8_t> k_i8;
        std::vector<sycl::half> k_scale;
        std::vector<std::int8_t> v_i8;
        std::vector<sycl::half> v_scale;
        std::vector<std::int8_t> idx_k_i8;
        std::vector<float> idx_k_scale;
        std::vector<float> idx_k_accum;
    };
    struct GdnLayerSnap {
        std::size_t layer_idx = 0;
        std::vector<float> history;
        std::vector<float> state;
    };
    std::vector<QsaLayerSnap> qsa_layers;
    std::vector<GdnLayerSnap> gdn_layers;
    std::vector<float> ple_history;
    MtpModule::CacheSnapshot mtp_cache;
    std::vector<float> mtp_last_streams;
    std::vector<std::uint32_t> engram_state;
    std::size_t total_bytes = 0;
};

struct Engine::Impl {
    Impl(const std::filesystem::path& root, std::vector<sycl::device> devices, const Settings& s)
        : pack(root), settings(s) {
        if (devices.empty() || devices.size() > layers || !s.context || s.context > context_limit ||
            !s.prefill_batch || s.prefill_batch > max_prefill_batch || !s.sequences || s.sequences > max_sequences) {
            throw std::invalid_argument("invalid Qwen4 device, context or batch settings");
        }
        if (!s.vram_bytes.empty() && s.vram_bytes.size() != devices.size()) {
            throw std::invalid_argument("--vram-mib count must match GPU count");
        }

        embed = need(pack, "emb", vocab, hidden, int8);
        head = need(pack, "head", vocab, hidden, int8);
        final_norm = optional_tensor(pack, "norm", 1, hidden, f32);
        expert_hadamard = pack.expert_per_channel();
        non_routed_hadamard = pack.non_routed_per_channel();
        i2_mode = pack.i2_mode();
        if (expert_hadamard || non_routed_hadamard) {
            std::cerr << "Qwen4 XMX-Hadamard mode enabled (format=" << pack.format_name()
                      << ", expert_quant=" << (expert_hadamard ? "per_channel" : "group128")
                      << ", non_routed_quant=" << (non_routed_hadamard ? "per_channel" : "group128")
                      << ", H_gu=" << pack.hadamard_gate_up()
                      << ", H_down=" << pack.hadamard_down();
            if (non_routed_hadamard) {
                std::cerr << ", H_nr=" << pack.hadamard_non_routed()
                          << ", H_o=" << pack.hadamard_o_proj()
                          << ", H_sh=" << pack.hadamard_shared_down();
            }
            if (i2_mode == 1) std::cerr << ", i2_grid=odd";
            else if (i2_mode == 2) std::cerr << ", i2_grid=vq4d";
            std::cerr << ")\n";
        }
        hc_final_norm = need(pack, "hc.final.norm", 1, hc_width, f32);
        hc_final_down = need(pack, "hc.final.down", hc_lowrank, hc_width, int8);
        hc_final_up = need(pack, "hc.final.up", hc_width, hc_lowrank, int8);

        for (std::size_t l = 0; l < layers; ++l) {
            meta[l] = describe(pack, l, s.mixed_projections || non_routed_hadamard);
        }

        auto ple_dir = s.ple_path.empty() ? root : s.ple_path;
        if (s.ple_path.empty() && !std::filesystem::is_regular_file(ple_dir / "ple_ngram.json") &&
            std::filesystem::is_regular_file(root.parent_path() / "ple_ngram.json")) {
            ple_dir = root.parent_path();
        }
        if (ple_reader.open_dir(ple_dir, s.ple_ram, s.ssd_direct)) {
            std::cerr << "Qwen4 PLE "
                      << (ple_reader.ram_resident() ? "DRAM mmap"
                          : (ple_reader.direct_io() ? "SSD O_DIRECT + 69 MiB cache" : "SSD streaming"))
                      << " enabled from " << ple_dir << '\n';
        } else {
            std::cerr << "Qwen4 ple_ngram.json not found in " << ple_dir << "; skipping PLE N-gram SSD lookup\n";
        }

        std::vector<std::size_t> budgets;
        for (std::size_t d = 0; d < devices.size(); ++d) {
            const auto global = devices[d].get_info<sycl::info::device::global_mem_size>();
            const auto budget = s.vram_bytes.empty()
                ? global - std::min<std::size_t>(global, 512 * mib)
                : s.vram_bytes[d];
            if (budget > global) throw std::invalid_argument("VRAM budget exceeds device capacity");
            budgets.push_back(budget);
        }
        ranges = compute_layer_ranges(devices, s.layers_per_gpu, budgets, s);

        std::optional<sycl::context> shared_ctx;
        bool use_peer = s.peer_access && devices.size() > 1;
        for (std::size_t d = 0; use_peer && d + 1 < devices.size(); ++d) {
            try {
                use_peer = devices[d + 1].ext_oneapi_can_access_peer(devices[d]);
            } catch (const sycl::exception&) {
                use_peer = false;
            }
        }
        if (use_peer) {
            try {
                shared_ctx.emplace(devices);
                for (std::size_t d = 0; d + 1 < devices.size(); ++d) {
                    devices[d + 1].ext_oneapi_enable_peer_access(devices[d]);
                }
            } catch (const sycl::exception&) {
                shared_ctx.reset();
                use_peer = false;
            }
        }

        struct GpuLedger {
            std::string name;
            std::size_t begin = 0, end = 0, qsa_layers = 0;
            std::size_t dev_total = 0, budget = 0;
            std::size_t target_weights = 0, target_kv = 0, target_gdn = 0, target_scratch = 0;
            std::size_t vision_weights = 0, mtp_weights = 0, mtp_kv = 0, mtp_scratch = 0;
        };
        std::vector<GpuLedger> ledger(devices.size());

        for (std::size_t d = 0; d < devices.size(); ++d) {
            const auto [begin, end] = ranges[d];
            ledger[d].name = devices[d].get_info<sycl::info::device::name>();
            ledger[d].begin = begin;
            ledger[d].end = end;
            ledger[d].dev_total = devices[d].get_info<sycl::info::device::global_mem_size>();
            ledger[d].budget = budgets[d];
            bool has_qsa = false, has_ple = false;
            for (std::size_t l = begin; l < end; ++l) {
                if (qsa_layer(l)) ++ledger[d].qsa_layers;
            }
            for (std::size_t l = begin; l < end; ++l) {
                has_qsa = has_qsa || qsa_layer(l);
                has_ple = has_ple || (l == ple_layer);
            }
            auto ctx = shared_ctx ? *shared_ctx : sycl::context(devices[d]);
            lanes.push_back(std::make_unique<Lane>(ctx, devices[d], s.context, has_qsa, has_ple,
                                                   s.allow_ram_offload, budgets[d], s.host_bytes,
                                                   s.prefill_batch, s.dot, s.profile, expert_hadamard,
                                                   non_routed_hadamard));
            auto& lane = *lanes.back();
            ledger[d].target_scratch += lane.vram.allocated();
            for (std::size_t l = begin; l < end; ++l) {
                const auto w0 = lane.vram.allocated();
                for (const auto t : meta[l].fixed) {
                    layer[l].fixed.emplace(t, lane.vram.weight(pack, t));
                }
                ledger[d].target_weights += lane.vram.allocated() - w0;
                for (std::size_t i = 0; i < s.sequences; ++i) {
                    auto& seq = layer[l].sequence[i];
                    if (qsa_layer(l)) {
                        const auto k0 = lane.vram.allocated();
                        const std::size_t blocks = s.context / qsa_block_tokens + 1;
                        const std::size_t kv_stride = (s.kv_bits == 4) ? (qsa_kv_width / 2) : qsa_kv_width;
                        seq.qsa.kv_bits = s.kv_bits;
                        seq.qsa.k_i8 = lane.vram.alloc<std::int8_t>(s.context * kv_stride);
                        seq.qsa.k_scale = lane.vram.alloc<sycl::half>(s.context * qsa_kv_heads);
                        seq.qsa.v_i8 = lane.vram.alloc<std::int8_t>(s.context * kv_stride);
                        seq.qsa.v_scale = lane.vram.alloc<sycl::half>(s.context * qsa_kv_heads);
                        seq.qsa.idx_k_i8 = lane.vram.alloc<std::int8_t>(blocks * qsa_idx_dim);
                        seq.qsa.idx_k_scale = lane.vram.alloc<float>(blocks);
                        seq.qsa.idx_k_accum = lane.vram.alloc<float>(qsa_block_tokens * qsa_idx_dim);
                        ledger[d].target_kv += lane.vram.allocated() - k0;
                    } else {
                        const auto g0 = lane.vram.allocated();
                        const std::size_t h_sz = gdn_qkv_width * (gdn_conv_taps - 1);
                        const std::size_t s_sz = gdn_v_heads * gdn_head_dim * gdn_head_dim;
                        seq.history = lane.vram.alloc<float>(h_sz);
                        seq.state = lane.vram.alloc<float>(s_sz);
                        lane.compute.fill(seq.history, 0.0f, h_sz);
                        lane.compute.fill(seq.state, 0.0f, s_sz);
                        ledger[d].target_gdn += lane.vram.allocated() - g0;
                    }
                    if (l == ple_layer) {
                        const auto g0 = lane.vram.allocated();
                        const std::size_t ph = ple_width * ple_conv_state_len;
                        seq.ple_history = lane.vram.alloc<float>(ph);
                        lane.compute.fill(seq.ple_history, 0.0f, ph);
                        ledger[d].target_gdn += lane.vram.allocated() - g0;
                    }
                }
                const std::size_t mtp_ckpt_slots = std::clamp<std::size_t>(s.mtp_steps, 1, 5);
                if (s.enable_mtp && !qsa_layer(l)) {
                    const auto g0 = lane.vram.allocated();
                    layer[l].ckpt_history = lane.vram.alloc<float>(mtp_ckpt_slots * gdn_qkv_width * (gdn_conv_taps - 1));
                    layer[l].ckpt_state = lane.vram.alloc<float>(mtp_ckpt_slots * gdn_v_heads * gdn_head_dim * gdn_head_dim);
                    ledger[d].target_gdn += lane.vram.allocated() - g0;
                }
                if (s.enable_mtp && l == ple_layer) {
                    const auto g0 = lane.vram.allocated();
                    layer[l].ckpt_ple_history = lane.vram.alloc<float>(mtp_ckpt_slots * ple_width * ple_conv_state_len);
                    ledger[d].target_gdn += lane.vram.allocated() - g0;
                }
                layer[l].hot.resize(expert_count, !s.allow_ram_offload);
            }
            if (s.allow_ram_offload) {
                const auto heat = load_hot_profile(s.hot_profile, root);
                // Reserve space for embedding/head, Vision/MTP sidecars, and Level Zero runtime headroom
                // so RAM-offload never oversubscribes VRAM even without an explicit --vram-mib cap.
                std::size_t sidecar_reserve = 0;
                if (d == 0 && s.enable_vision) {
                    auto vis_bin = root / "vision_bf16.bin";
                    if (!std::filesystem::is_regular_file(vis_bin)) vis_bin = root.parent_path() / "vision_bf16.bin";
                    if (std::filesystem::is_regular_file(vis_bin)) {
                        sidecar_reserve += std::filesystem::file_size(vis_bin) + 64 * mib;
                    }
                }
                if (d + 1 == devices.size() && s.enable_mtp) {
                    auto mtp_file_bytes = [&](const std::string& stem) -> std::size_t {
                        auto p = root / (stem + ".bin");
                        if (!std::filesystem::is_regular_file(p)) p = root.parent_path() / (stem + ".bin");
                        return std::filesystem::is_regular_file(p) ? std::filesystem::file_size(p) : 0;
                    };
                    std::size_t mtp_w_est = 0;
                    if (s.mtp_quant == "w4") mtp_w_est = mtp_file_bytes("mtp_w4");
                    else if (s.mtp_quant == "w8") mtp_w_est = mtp_file_bytes("mtp_w8");
                    else if (s.mtp_quant == "auto") {
                        mtp_w_est = mtp_file_bytes("mtp_w4");
                        if (!mtp_w_est) mtp_w_est = mtp_file_bytes("mtp_w8");
                        if (!mtp_w_est) mtp_w_est = mtp_file_bytes("mtp_bf16");
                    } else {
                        mtp_w_est = mtp_file_bytes("mtp_bf16");
                    }
                    if (mtp_w_est > 0) {
                        const std::size_t kv_elem_bytes = (s.kv_bits == 4) ? qsa_kv_width : (qsa_kv_width * 2);
                        const std::size_t mtp_kv_est = s.context * (kv_elem_bytes + qsa_kv_heads * 8) + 64 * mib;
                        const std::size_t mtp_scr_est = s.prefill_batch * 320 * 1024 + 96 * mib;
                        sidecar_reserve += mtp_w_est + mtp_kv_est + mtp_scr_est;
                    }
                }
                const std::size_t runtime_headroom = s.vram_bytes.empty() ? (1024 * mib) : (256 * mib);
                const std::size_t reserve = (d == 0 && !s.emb_host ? embed->bytes : 0) +
                    (d + 1 == devices.size() ? head->bytes + 128 * mib : 0) +
                    sidecar_reserve + runtime_headroom;
                std::size_t left = budgets[d] > lane.vram.allocated() + reserve
                    ? budgets[d] - lane.vram.allocated() - reserve : 0;
                std::vector<std::tuple<std::uint64_t, std::size_t, std::size_t>> ranked;
                for (std::size_t l = begin; l < end; ++l) {
                    for (std::size_t e = 0; e < expert_count; ++e) {
                        ranked.emplace_back(heat[l][e], l, e);
                    }
                }
                std::stable_sort(ranked.begin(), ranked.end(),
                    [](const auto& a, const auto& b) { return std::get<0>(a) > std::get<0>(b); });
                std::array<std::size_t, layers> admitted{};
                for (const auto& [hits, l, e] : ranked) {
                    const auto cost = total_bytes(meta[l].experts[e]);
                    if (admitted[l] < s.hot_per_layer && cost <= left) {
                        layer[l].hot[e] = true;
                        left -= cost;
                        ++admitted[l];
                    }
                }
            }
            const auto exp_w0 = lane.vram.allocated();
            for (std::size_t l = begin; l < end; ++l) {
                layer[l].experts.reserve(expert_count);
                bool all_hot = true;
                bool uniform_per_expert = true;
                std::uint8_t bits_mask = 0;
                std::uint8_t down_bits_mask = 0;
                for (std::size_t e = 0; e < expert_count; ++e) {
                    if (!layer[l].hot[e]) all_hot = false;
                    if (!layer[l].hot[e] && s.coalesce_cold_dma) {
                        layer[l].experts.push_back(lane.pinned.cold_expert(pack, meta[l].experts[e]));
                        continue;
                    }
                    auto& store = layer[l].hot[e] ? lane.vram : lane.pinned;
                    std::array<void*, 3> res{};
                    for (std::size_t j = 0; j < 3; ++j) {
                        res[j] = store.weight(pack, meta[l].experts[e][j]);
                    }
                    layer[l].experts.push_back(res);
                    const auto b0 = meta[l].experts[e][0]->bits;
                    const auto bd = meta[l].experts[e][2]->bits;
                    if (meta[l].experts[e][1]->bits != b0 ||
                        (b0 != 2 && b0 != 4 && b0 != 8) ||
                        (bd != 2 && bd != 4 && bd != 8)) {
                        uniform_per_expert = false;
                    } else {
                        bits_mask |= static_cast<std::uint8_t>(b0 == 2 ? 1 : (b0 == 4 ? 2 : 4));
                        down_bits_mask |= static_cast<std::uint8_t>(bd == 2 ? 1 : (bd == 4 ? 2 : 4));
                    }
                }
                layer[l].all_hot = all_hot;
                if (all_hot && uniform_per_expert && bits_mask && down_bits_mask) {
                    layer[l].expert_bits_mask = bits_mask;
                    layer[l].down_bits_mask = down_bits_mask;
                    layer[l].gpu_experts_dev = lane.vram.alloc<GpuExpertEntry>(expert_count);
                    std::array<GpuExpertEntry, expert_count> host_tbl{};
                    for (std::size_t e = 0; e < expert_count; ++e) {
                        host_tbl[e] = {
                            static_cast<const std::uint32_t*>(layer[l].experts[e][0]),
                            static_cast<const std::uint32_t*>(layer[l].experts[e][1]),
                            static_cast<const std::uint32_t*>(layer[l].experts[e][2]),
                            static_cast<std::uint8_t>(meta[l].experts[e][0]->bits),
                            static_cast<std::uint8_t>(meta[l].experts[e][2]->bits),
                        };
                    }
                    lane.copy.memcpy(layer[l].gpu_experts_dev, host_tbl.data(),
                                     host_tbl.size() * sizeof(GpuExpertEntry)).wait_and_throw();
                }
            }
            ledger[d].target_weights += lane.vram.allocated() - exp_w0;
            lane.compute.wait_and_throw();
        }

        if (s.emb_host) {
            emb_host_words.resize(embed->bytes / sizeof(std::uint32_t));
            pack.read_into(*embed, 0, emb_host_words.data(), embed->bytes);
            emb_stage_host = lanes.front()->pinned.alloc<float>(s.prefill_batch * hidden);
            std::cerr << "Qwen4 INT8 embedding kept in host RAM (" << (embed->bytes / (1024.0 * 1024.0)) << " MiB VRAM saved)\n";
        } else {
            const auto e0 = lanes.front()->vram.allocated();
            embedding = proj(embed, lanes.front()->vram.weight(pack, embed));
            ledger.front().target_weights += lanes.front()->vram.allocated() - e0;
        }
        {
            const auto h0 = lanes.back()->vram.allocated();
            lm_head = proj(head, lanes.back()->vram.weight(pack, head));
            rms = final_norm ? static_cast<const float*>(lanes.back()->vram.weight(pack, final_norm)) : nullptr;
            hc_final_norm_w = static_cast<const float*>(lanes.back()->vram.weight(pack, hc_final_norm));
            hc_final_down_p = proj(hc_final_down, lanes.back()->vram.weight(pack, hc_final_down));
            hc_final_up_p = proj(hc_final_up, lanes.back()->vram.weight(pack, hc_final_up));
            ledger.back().target_weights += lanes.back()->vram.allocated() - h0;
        }
        pack.release_payload();

        for (std::size_t i = 0; i + 1 < lanes.size(); ++i) {
            if (use_peer) {
                boundary.emplace_back(nullptr, nullptr);
            } else {
                boundary.emplace_back(lanes[i]->pinned.alloc<float>(s.prefill_batch * hc_width),
                                      lanes[i + 1]->pinned.alloc<float>(s.prefill_batch * hc_width));
            }
        }

        // Load optional BF16 sidecars: Vision Encoder on GPU 0 (B70), MTP on final GPU (with lm_head)
        if (s.enable_vision) {
            vision = std::make_unique<VisionEncoder>(lanes.front()->compute, lanes.front()->copy, root);
            if (vision->active()) ledger.front().vision_weights = vision->vram_bytes();
        }
        if (!s.engram_graft.empty() && !s.engram_table.empty()) {
            EngramConfig ec;
            ec.graft_path = s.engram_graft;
            ec.table_path = s.engram_table;
            ec.alpha0 = s.engram_alpha;
            ec.tau = s.engram_tau;
            ec.cache_mib = s.engram_cache_mib;
            ec.shuffled = s.engram_shuffled;
            ec.direct_io = s.ssd_direct;
            std::size_t engram_lane = 0;
            for (std::size_t d = 0; d < lanes.size(); ++d) {
                if (ple_layer >= ranges[d].first && ple_layer < ranges[d].second) {
                    engram_lane = d;
                    break;
                }
            }
            engram = std::make_unique<EngramGraft>(lanes[engram_lane]->compute, ec);
        }
        if (s.enable_mtp) {
            auto& last = *lanes.back();
            mtp_batch = std::min<std::size_t>(s.prefill_batch, 64u);
            mtp = std::make_unique<MtpModule>(last.compute, last.copy, root, s.context, s.sequences,
                                              mtp_batch, s.mtp_quant, s.kv_bits);
            if (mtp->active()) {
                const auto ms0 = last.vram.allocated();
                mtp_emb_dev = last.vram.alloc<float>(mtp_batch * hidden);
                mtp_emb_host = lanes.front()->pinned.alloc<float>(mtp_batch * hidden);
                mtp_prefill_streams = last.vram.alloc<float>(s.prefill_batch * hc_width);
                mtp_prime_streams = last.vram.alloc<float>(mtp_batch * hc_width);
                mtp_last_streams = last.vram.alloc<float>(s.sequences * hc_width);
                mtp_out_hidden = last.vram.alloc<float>(hidden);
                const auto ms = mtp->memory_stats();
                ledger.back().mtp_weights = ms.weights;
                ledger.back().mtp_kv = ms.kv;
                ledger.back().mtp_scratch = ms.scratch + (last.vram.allocated() - ms0);

                // Build an on-GPU INT4 copy of lm_head for MTP draft proposals only
                // (covers all Qwen4 BPE + special tokens <= 152064, 1.63x faster draft head,
                // zero impact on Target verification accuracy which always uses full vocab INT8).
                if (lm_head.bits == xmx::Bits::i8) {
                    const auto& g = ledger.back();
                    const std::size_t used = g.target_weights + g.target_kv + g.target_gdn + g.target_scratch +
                                             g.vision_weights + g.mtp_weights + g.mtp_kv + g.mtp_scratch;
                    const std::size_t draft_v = std::min<std::size_t>(vocab, 152064u);
                    const std::size_t i4_words = xmx::packed_word_count(draft_v, hidden, xmx::Bits::i4);
                    const std::size_t i4_bytes = i4_words * sizeof(std::uint32_t);
                    if (g.dev_total > used + i4_bytes + 512 * mib) {
                        auto* dst_i4 = last.vram.alloc<std::uint32_t>(i4_words);
                        xmx::requantize_i8_to_i4(last.compute, draft_v, hidden, lm_head.packed, dst_i4).wait_and_throw();
                        mtp_lm_head = {xmx::Bits::i4, dst_i4};
                        ledger.back().mtp_weights += i4_bytes;
                    }
                }
            }
        }
        for (std::size_t d = 0; d < ledger.size(); ++d) {
            const auto& g = ledger[d];
            const std::size_t accounted = g.target_weights + g.target_kv + g.target_gdn + g.target_scratch +
                                          g.vision_weights + g.mtp_weights + g.mtp_kv + g.mtp_scratch;
            const double to_mib = 1.0 / static_cast<double>(mib);
            std::cerr << std::fixed << std::setprecision(1)
                      << "[vram gpu" << d << "] " << g.name
                      << " layers=[" << g.begin << "," << g.end << ") qsa=" << g.qsa_layers
                      << " ctx=" << s.context
                      << " | target_w=" << g.target_weights * to_mib
                      << " target_kv=" << g.target_kv * to_mib
                      << " gdn_ple=" << g.target_gdn * to_mib
                      << " scratch=" << g.target_scratch * to_mib
                      << " vision=" << g.vision_weights * to_mib
                      << " mtp_w=" << g.mtp_weights * to_mib
                      << " mtp_kv=" << g.mtp_kv * to_mib
                      << " mtp_scr=" << g.mtp_scratch * to_mib
                      << " | accounted=" << accounted * to_mib << " MiB / device="
                      << g.dev_total * to_mib << " MiB (remaining_incl_runtime="
                      << (g.dev_total > accounted ? (g.dev_total - accounted) * to_mib : 0.0) << " MiB)\n";
        }

        // Auto-calibrate PCIe cold-expert DMA vs CPU AVX-VNNI execution when RAM offload is active.
        if (s.allow_ram_offload && s.cpu_cold_experts != "off") {
            std::size_t sample_l = layers, sample_e = expert_count;
            for (std::size_t l = 0; l < layers && sample_l == layers; ++l) {
                for (std::size_t e = 0; e < expert_count; ++e) {
                    if (!layer[l].hot[e]) {
                        const auto b0 = meta[l].experts[e][0]->bits;
                        if (b0 == 2 || b0 == 4 || b0 == 8) { sample_l = l; sample_e = e; break; }
                    }
                }
            }
            if (sample_l < layers) {
                cpu_cold = std::make_unique<CpuColdMoeExecutor>();
                if (s.cpu_cold_experts == "on") {
                    cpu_cold_max_rows = 8;
                    std::cerr << "Qwen4 cold-expert CPU mode forced ON (avx_vnni="
                              << (cpu_cold->has_avx_vnni() ? "yes" : "no")
                              << ", threads=" << cpu_cold->thread_count()
                              << ", max_rows=" << cpu_cold_max_rows << ")\n";
                } else if (s.cpu_cold_experts == "auto") {
                    std::size_t owner = 0;
                    for (std::size_t d = 0; d < ranges.size(); ++d) {
                        if (sample_l >= ranges[d].first && sample_l < ranges[d].second) { owner = d; break; }
                    }
                    auto& lane = *lanes[owner];
                    const auto& refs = meta[sample_l].experts[sample_e];
                    const std::size_t exp_bytes = total_bytes(refs);
                    const auto& ptrs = layer[sample_l].experts[sample_e];

                    // 1) Measure PCIe H2D bandwidth using 6 cold-expert transfers (1 typical decode layer)
                    constexpr std::size_t kProbeExps = 6;
                    double pcie_ms_total = 0.0;
                    for (int rep = 0; rep < 3; ++rep) {
                        const auto t0 = Clock::now();
                        Events evs;
                        for (std::size_t k = 0; k < kProbeExps; ++k) {
                            evs.push_back(lane.copy.memcpy(lane.staging[k][0], ptrs[0], exp_bytes));
                        }
                        for (auto& ev : evs) ev.wait_and_throw();
                        const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                        if (rep == 2) pcie_ms_total = ms;
                    }
                    const double pcie_gbps = (static_cast<double>(kProbeExps * exp_bytes) / 1e9) / (pcie_ms_total * 1e-3);

                    // 2) Measure CPU AVX-VNNI throughput on 6 cold experts in parallel
                    std::fill_n(lane.cpu_cold_in, hidden, 0.01f);
                    std::array<CpuColdJob, kProbeExps> probe_jobs{};
                    for (std::size_t k = 0; k < kProbeExps; ++k) {
                        probe_jobs[k] = {
                            static_cast<const std::uint32_t*>(ptrs[0]),
                            static_cast<const std::uint32_t*>(ptrs[1]),
                            static_cast<const std::uint32_t*>(ptrs[2]),
                            static_cast<std::uint8_t>(refs[0]->bits),
                            static_cast<std::uint8_t>(refs[1]->bits),
                            static_cast<std::uint8_t>(refs[2]->bits),
                            lane.cpu_cold_in,
                            lane.cpu_cold_out + k * hidden,
                            expert_hadamard,
                        };
                    }
                    cpu_cold->run_batch(probe_jobs, hidden, expert_intermediate); // warm
                    const auto tc0 = Clock::now();
                    cpu_cold->run_batch(probe_jobs, hidden, expert_intermediate);
                    const double cpu_ms_total = std::chrono::duration<double, std::milli>(Clock::now() - tc0).count();
                    const double cpu_gbps = (static_cast<double>(kProbeExps * exp_bytes) / 1e9) / (cpu_ms_total * 1e-3);

                    if (cpu_ms_total < pcie_ms_total * 0.90) {
                        const auto ratio = static_cast<std::size_t>(std::floor(pcie_ms_total / (cpu_ms_total * 0.90)));
                        cpu_cold_max_rows = std::clamp<std::size_t>(ratio, 1, 8);
                    } else {
                        cpu_cold_max_rows = 0;
                    }
                    std::cerr << std::fixed << std::setprecision(2)
                              << "Qwen4 cold-expert auto: pcie=" << pcie_gbps << " GB/s (" << pcie_ms_total
                              << " ms/6exp) vs cpu_" << (cpu_cold->has_avx_vnni() ? "avx_vnni" : "avx2")
                              << "=" << cpu_gbps << " GB/s (" << cpu_ms_total << " ms/6exp, "
                              << cpu_cold->thread_count() << " threads) -> cpu_cold_max_rows="
                              << cpu_cold_max_rows << "\n";
                } else {
                    throw std::invalid_argument("unknown --cpu-cold-experts mode: " + s.cpu_cold_experts);
                }
            }
        }
    }

    ~Impl() {
        // Destroy sidecar modules before lanes so their SYCL queue references remain valid during teardown.
        mtp.reset();
        vision.reset();
    }

    sycl::event run_hc_lowrank(Lane& lane, std::size_t rows, const float* norm_w,
                               Projection down_p, Projection up_p, const Events& deps,
                               bool fuse_post = false) {
        const bool use_quant = lane.dot != xmx::Dot::bf16;
        auto n = rmsnorm_and_quantize(lane.compute, hc_width, lane.streams, norm_w,
                                      lane.hc_fp, lane.hc_bf, use_quant ? &lane.integer : nullptr,
                                      rows, deps, true, hidden,
                                      fuse_post ? lane.streams : nullptr,
                                      fuse_post ? lane.branch_out : nullptr,
                                      fuse_post ? lane.branch_scale : nullptr);
        auto down = use_quant
            ? xmx::multiply_prepared(lane.compute, down_p.bits, 1, rows, hc_lowrank, hc_width,
                                     down_p.packed, lane.hc_mid, rows * hc_lowrank, {n},
                                     lane.dot, lane.integer)
            : xmx::multiply(lane.compute, down_p.bits, rows, hc_lowrank, hc_width,
                            lane.hc_bf, down_p.packed, lane.hc_mid, {n}, xmx::Dot::bf16, nullptr);
        if (use_quant) lane.integer.busy = down;
        auto act = hc_silu_div_bf16(lane.compute, lane.hc_mid, lane.hc_mid_bf, rows * hc_lowrank, {down});
        return xmx::multiply(lane.compute, up_p.bits, rows, hc_width, hc_lowrank,
                             lane.hc_mid_bf, up_p.packed, lane.hc_delta, {act},
                             lane.dot, use_quant ? &lane.integer : nullptr);
    }

    struct HcProfileEvents {
        sycl::event rmsnorm, down, act, up;
    };

    // Fused HC path for quantized modes: 4 kernels instead of 6, zero hc_delta traffic,
    // zero second read of hc_fp for branch_scale, and skip dead BF16/FP32 output writes.
    sycl::event run_hc_fused(Lane& lane, std::size_t rows, const float* norm_w,
                             Projection down_p, Projection up_p, const float* inject_w,
                             const Events& deps, bool fuse_post = false,
                             bool need_layer_in = true, bool need_bf_out = false,
                             xmx::IntegerScratch* out_override = nullptr,
                             HcProfileEvents* hc_prof = nullptr,
                             bool skip_quant = false,
                             xmx::Activation* streams_bf = nullptr) {
        const bool use_hc_bf = (rows >= 64);
        xmx::Activation* hc_bf = use_hc_bf ? reinterpret_cast<xmx::Activation*>(lane.hc_fp) : nullptr;
        auto n = rmsnorm_and_quantize(lane.compute, hc_width, lane.streams, norm_w,
                                      use_hc_bf ? nullptr : lane.hc_fp, hc_bf, &lane.integer,
                                      rows, deps, true, hidden,
                                      fuse_post ? lane.streams : nullptr,
                                      fuse_post ? lane.branch_out : nullptr,
                                      fuse_post ? lane.branch_scale : nullptr,
                                      inject_w, lane.hc_branch_partial, streams_bf);
        auto down = (rows <= 6 && down_p.bits == xmx::Bits::i8)
            ? xmx::multiply_g128_dp4a_gemv(lane.compute, rows, hc_lowrank, hc_width,
                                           down_p.packed, lane.hc_mid, lane.integer, {n})
            : xmx::multiply_prepared(lane.compute, down_p.bits, 1, rows, hc_lowrank, hc_width,
                                     down_p.packed, lane.hc_mid, rows * hc_lowrank, {n},
                                     lane.dot, lane.integer);
        lane.integer.busy = down;
        auto act = hc_silu_div_quant(lane.compute, rows, lane.hc_mid, nullptr, lane.hc_mid_int,
                                     {down}, lane.hc_branch_partial, lane.branch_scale);
        auto& out_q = out_override ? *out_override : lane.integer;
        auto mix = use_hc_bf
            ? xmx::hc_up_pre_mix_quant(lane.compute, up_p.bits, rows, hidden, hc_streams, hc_lowrank,
                                       up_p.packed, static_cast<const xmx::Activation*>(hc_bf),
                                       need_layer_in ? lane.x : nullptr,
                                       need_bf_out ? lane.norm : nullptr,
                                       lane.hc_mid_int, out_q, {act}, skip_quant)
            : xmx::hc_up_pre_mix_quant(lane.compute, up_p.bits, rows, hidden, hc_streams, hc_lowrank,
                                       up_p.packed, lane.hc_fp,
                                       need_layer_in ? lane.x : nullptr,
                                       need_bf_out ? lane.norm : nullptr,
                                       lane.hc_mid_int, out_q, {act}, skip_quant);
        lane.hc_mid_int.busy = mix;
        if (hc_prof) {
            hc_prof->rmsnorm = n;
            hc_prof->down = down;
            hc_prof->act = act;
            hc_prof->up = mix;
        }
        return mix;
    }

    struct MoeWaveCapture {
        Events map;
        Events gather;
        MoeProfileEvents ffn;
        Events scatter;
        Events combine;
        std::size_t waves = 0;
        std::size_t buckets = 0;
    };

    void capture_pc(sycl::queue& q, const std::string& name, const std::int8_t* q_dev, const float* sc_dev,
                    std::size_t n_rows, std::size_t cols, const sycl::event& dep) {
        if (settings.capture_calibration.empty() || n_rows == 0) return;
        std::filesystem::create_directories(settings.capture_calibration);
        std::vector<std::int8_t> hq(n_rows * cols);
        std::vector<float> hsc(n_rows);
        auto e1 = q.memcpy(hq.data(), q_dev, hq.size() * sizeof(std::int8_t), dep);
        auto e2 = q.memcpy(hsc.data(), sc_dev, hsc.size() * sizeof(float), dep);
        e1.wait_and_throw();
        e2.wait_and_throw();
        std::ofstream fq(settings.capture_calibration / (name + ".q.i8"), std::ios::binary | std::ios::app);
        std::ofstream fs(settings.capture_calibration / (name + ".s.f32"), std::ios::binary | std::ios::app);
        if (!fq || !fs) throw std::runtime_error("failed to open calibration capture file for " + name);
        fq.write(reinterpret_cast<const char*>(hq.data()), static_cast<std::streamsize>(hq.size()));
        fs.write(reinterpret_cast<const char*>(hsc.data()), static_cast<std::streamsize>(hsc.size() * sizeof(float)));
    }

    sycl::event route_wave_hadamard(std::span<const RoutedTask* const> wave, bool hot, std::size_t l, Lane& lane,
                                    std::size_t rows, const sycl::event& input_ready, const Events& reused,
                                    const Events& q_saved, MoeWaveCapture* cap,
                                    std::uint32_t* layer_pool_cursor,
                                    std::uint16_t* route_to_pool_host) {
        const auto& schema = meta[l];
        const auto& weights = layer[l];
        const auto count = wave.size();
        const bool zero_scatter = (rows > 2) && layer_pool_cursor && route_to_pool_host;
        const std::size_t rslot = lane.route_next++ % Lane::route_slots;
        if (lane.route_next > Lane::route_slots) lane.route_ready[rslot].wait_and_throw();

        std::uint16_t* tok_host = lane.pc_tok_host + rslot * lane.pc_pool_stride;
        std::uint16_t* tok_dev = lane.pc_tok_dev + rslot * lane.pc_pool_stride;
        std::uint16_t* dst_host = lane.pc_dst_host + rslot * lane.pc_pool_stride;
        std::uint16_t* dst_dev = lane.pc_dst_dev + rslot * lane.pc_pool_stride;

        std::array<std::uint32_t, Lane::pc_wave_cap> pool_offsets{};
        std::uint32_t local_cursor = 0;
        std::uint32_t global_cursor = zero_scatter ? *layer_pool_cursor : 0u;
        std::size_t max_wave_rows = 0;
        for (std::size_t i = 0; i < count; ++i) {
            pool_offsets[i] = local_cursor;
            max_wave_rows = std::max<std::size_t>(max_wave_rows, wave[i]->count);
            wave[i]->visit(rows, [&](std::size_t at, std::size_t token, std::size_t route_slot) {
                const auto dst_entry = static_cast<std::uint16_t>(token * routes + route_slot);
                tok_host[local_cursor + at] = static_cast<std::uint16_t>(token);
                if (zero_scatter) {
                    route_to_pool_host[dst_entry] = static_cast<std::uint16_t>(global_cursor + at);
                } else {
                    dst_host[local_cursor + at] = dst_entry;
                }
            });
            local_cursor += wave[i]->count;
            global_cursor += wave[i]->count;
        }
        if (zero_scatter) *layer_pool_cursor = global_cursor;
        const std::size_t total_pool_rows = local_cursor;
        if (total_pool_rows == 0) {
            return reused.empty() ? input_ready : reused.front();
        }

        auto staged = lane.staging;
        Events dma;
        if (!hot) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto e = wave[i]->expert;
                const auto& refs = schema.experts[e];
                for (std::size_t j = 0; j < 3; ++j) {
                    dma.push_back(lane.copy.memcpy(staged[i][j], weights.experts[e][j], refs[j]->bytes, reused));
                    stats.cold_bytes += refs[j]->bytes;
                }
            }
        }

        auto tok_ev = lane.compute.memcpy(tok_dev, tok_host, total_pool_rows * sizeof(std::uint16_t));
        Events g_deps = reused;
        g_deps.push_back(tok_ev);
        if (!q_saved.empty()) g_deps.insert(g_deps.end(), q_saved.begin(), q_saved.end());
        else g_deps.push_back(input_ready);

        const std::int8_t* src_q = lane.pc_in_q;
        const float* src_sc = lane.pc_in_sc;
        std::int8_t* dst_q = lane.pc_gather_q;
        float* dst_sc = lane.pc_gather_sc;
        constexpr std::size_t vec_q = 16;
        auto gather_ev = lane.compute.submit([&](sycl::handler& h) {
            h.depends_on(g_deps);
            h.parallel_for(
                sycl::nd_range<2>({total_pool_rows, hidden / vec_q}, {1, 64}),
                [=](sycl::nd_item<2> idx) {
                    const std::size_t p = idx.get_global_id(0);
                    const std::size_t v = idx.get_global_id(1);
                    const std::size_t tok = tok_dev[p];
                    *reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(dst_q + p * hidden + v * vec_q) =
                        *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(src_q + tok * hidden + v * vec_q);
                    if (v == 0) dst_sc[p] = src_sc[tok];
                });
        });
        if (cap) cap->gather.push_back(gather_ev);

        const std::size_t jslot = lane.job_next++ % Lane::job_slots;
        if (lane.job_next > Lane::job_slots) lane.job_ready[jslot].wait_and_throw();
        const std::size_t jcap = lane.pc_job_cap;
        auto* base_jh = lane.pc_jobs_host + jslot * 3 * jcap;
        auto* base_jd = lane.pc_jobs_dev + jslot * 3 * jcap;
        auto* sjh = reinterpret_cast<xmx::PcSwigluDpasJob*>(base_jh);
        auto* sjd = reinterpret_cast<xmx::PcSwigluDpasJob*>(base_jd);
        // Place down jobs in the third third of the slot (offset 2 * jcap PcDpasJobs;
        // sizeof(PcSwigluDpasJob)=40 <= 2 * sizeof(PcDpasJob)=64 so [0..2*jcap) holds jcap SwiGLU jobs).
        xmx::PcDpasJob* djh = base_jh + 2 * jcap;
        xmx::PcDpasJob* djd = base_jd + 2 * jcap;

        const std::size_t base_pool_off = zero_scatter ? (global_cursor - total_pool_rows) : 0u;
        const bool bf16_gate = true;
        const bool bf16_pool = zero_scatter;
        auto* gate_bf_base = reinterpret_cast<xmx::Activation*>(lane.pc_gate);
        auto* pool_bf_base = reinterpret_cast<xmx::Activation*>(lane.expert_partial_pool) + base_pool_off * hidden;
        float* pool_base = lane.expert_partial_pool + base_pool_off * hidden;

        // Flat M-tile slicing: split each expert into exact wg_rows chunks (64 for INT2/INT4, 32 for INT8)
        // using at most 2 buckets for INT2/INT4 (<=32, >32) and 1 bucket for INT8 (<=32) when rows > 32.
        const bool small_batch = (rows <= 32);
        std::array<std::size_t, 9> b_start{}, b_count{}, b_max_rows{};
        const std::array<unsigned, 3> bit_vals{2u, 4u, 8u};
        const std::array<xmx::Bits, 3> bit_enums{xmx::Bits::i2, xmx::Bits::i4, xmx::Bits::i8};
        std::size_t cur = 0;
        for (std::size_t bi = 0; bi < 3; ++bi) {
            const std::size_t max_tile = (bi <= 1) ? 64u : 32u;
            for (std::size_t ti = 0; ti < 3; ++ti) {
                if (bi == 2 && ti == 2) continue;
                if (!small_batch && ti == 0) continue; // merge <=8 remainders into <=32 SLM bucket
                const std::size_t bk = bi * 3 + ti;
                b_start[bk] = cur;
                for (std::size_t i = 0; i < count; ++i) {
                    const auto e = wave[i]->expert;
                    const auto& refs = schema.experts[e];
                    const std::size_t live = wave[i]->count;
                    if (refs[0]->bits != bit_vals[bi]) continue;
                    const auto& ptrs = hot ? weights.experts[e] : staged[i];
                    const std::size_t r_off = pool_offsets[i];
                    std::size_t pos = 0;
                    while (pos < live) {
                        const std::size_t rem = live - pos;
                        std::size_t slice = 0;
                        std::size_t slice_ti = 0;
                        if (bi <= 1 && rem > 32) {
                            slice = std::min<std::size_t>(rem, max_tile);
                            slice_ti = 2;
                        } else if (!small_batch || rem > 8) {
                            slice = std::min<std::size_t>(rem, 32u);
                            slice_ti = 1;
                        } else {
                            slice = rem;
                            slice_ti = 0;
                        }
                        if (slice_ti == ti) {
                            float* gate_out = bf16_gate
                                ? reinterpret_cast<float*>(gate_bf_base + (r_off + pos) * expert_intermediate)
                                : (lane.pc_gate + (r_off + pos) * expert_intermediate);
                            sjh[cur] = {static_cast<const std::uint32_t*>(ptrs[0]),
                                        static_cast<const std::uint32_t*>(ptrs[1]),
                                        gate_out, r_off + pos, slice};
                            b_max_rows[bk] = std::max(b_max_rows[bk], slice);
                            ++cur;
                            ++b_count[bk];
                        }
                        pos += slice;
                    }
                }
            }
        }
        std::array<std::size_t, 9> db_start{}, db_count{}, db_max_rows{};
        std::size_t dcur = 0;
        for (std::size_t bi = 0; bi < 3; ++bi) {
            const std::size_t max_tile = (bi <= 1) ? 64u : 32u;
            for (std::size_t ti = 0; ti < 3; ++ti) {
                if (bi == 2 && ti == 2) continue;
                if (!small_batch && ti == 0) continue;
                const std::size_t bk = bi * 3 + ti;
                db_start[bk] = dcur;
                for (std::size_t i = 0; i < count; ++i) {
                    const auto e = wave[i]->expert;
                    const auto& refs = schema.experts[e];
                    const std::size_t live = wave[i]->count;
                    if (refs[2]->bits != bit_vals[bi]) continue;
                    const auto& ptrs = hot ? weights.experts[e] : staged[i];
                    const std::size_t r_off = pool_offsets[i];
                    std::size_t pos = 0;
                    while (pos < live) {
                        const std::size_t rem = live - pos;
                        std::size_t slice = 0;
                        std::size_t slice_ti = 0;
                        if (bi <= 1 && rem > 32) {
                            slice = std::min<std::size_t>(rem, max_tile);
                            slice_ti = 2;
                        } else if (!small_batch || rem > 8) {
                            slice = std::min<std::size_t>(rem, 32u);
                            slice_ti = 1;
                        } else {
                            slice = rem;
                            slice_ti = 0;
                        }
                        if (slice_ti == ti) {
                            float* down_out = bf16_pool
                                ? reinterpret_cast<float*>(pool_bf_base + (r_off + pos) * hidden)
                                : (pool_base + (r_off + pos) * hidden);
                            djh[dcur] = {static_cast<const std::uint32_t*>(ptrs[2]),
                                         down_out, r_off + pos, slice};
                            db_max_rows[bk] = std::max(db_max_rows[bk], slice);
                            ++dcur;
                            ++db_count[bk];
                        }
                        pos += slice;
                    }
                }
            }
        }
        Events gu_deps = {gather_ev};
        gu_deps.insert(gu_deps.end(), dma.begin(), dma.end());
        auto sjcp = lane.compute.memcpy(sjd, sjh, cur * sizeof(xmx::PcSwigluDpasJob));
        auto djcp = lane.compute.memcpy(djd, djh, dcur * sizeof(xmx::PcDpasJob));
        gu_deps.push_back(sjcp);

        if (cap) ++cap->waves;
        Events gu_done;
        for (std::size_t bk = 0; bk < 9; ++bk) {
            if (!b_count[bk]) continue;
            auto ge = xmx::fused_swiglu_indirect_pc_dpas_dev(
                lane.compute, bit_enums[bk / 3], b_max_rows[bk], expert_intermediate, hidden,
                sjd + b_start[bk], b_count[bk], lane.pc_gather_q, lane.pc_gather_sc, gu_deps, bf16_gate, i2_mode);
            gu_done.push_back(ge);
            if (cap) {
                ++cap->buckets;
                cap->ffn.swiglu.push_back(ge);
            }
        }
        auto sw_ev = bf16_gate
            ? xmx::fwht_quantize_per_token(
                lane.compute, total_pool_rows, expert_intermediate,
                gate_bf_base, lane.pc_mid_q, lane.pc_mid_sc, gu_done)
            : xmx::fwht_quantize_per_token_f32(
                lane.compute, total_pool_rows, expert_intermediate,
                lane.pc_gate, lane.pc_mid_q, lane.pc_mid_sc, gu_done);
        if (cap) cap->ffn.prep.push_back(sw_ev);
        if (!settings.capture_calibration.empty() && rows > 4) {
            const std::size_t cap_rows = std::min<std::size_t>(total_pool_rows, 256u);
            capture_pc(lane.compute, "l." + std::to_string(l) + ".d",
                       lane.pc_mid_q, lane.pc_mid_sc, cap_rows, expert_intermediate, sw_ev);
        }
        Events dn_done;
        for (std::size_t bk = 0; bk < 9; ++bk) {
            if (!db_count[bk]) continue;
            auto de = xmx::multiply_indirect_per_channel_dpas_dev(
                lane.compute, bit_enums[bk / 3], db_max_rows[bk], hidden, expert_intermediate,
                djd + db_start[bk], db_count[bk], lane.pc_mid_q, lane.pc_mid_sc, {sw_ev, djcp}, bf16_pool, i2_mode);
            dn_done.push_back(de);
            if (cap) cap->ffn.down.push_back(de);
        }
        auto fin = dn_done.size() == 1 ? dn_done.front() : lane.compute.ext_oneapi_submit_barrier(dn_done);
        lane.job_ready[jslot] = fin;
        if (zero_scatter) {
            lane.route_ready[rslot] = fin;
            return fin;
        }
        auto dst_ev = lane.compute.memcpy(dst_dev, dst_host, total_pool_rows * sizeof(std::uint16_t));
        float* routed = lane.expert_out;
        constexpr std::size_t vec_f = 4;
        auto scattered = lane.compute.submit([&](sycl::handler& h) {
            h.depends_on({fin, dst_ev});
            h.parallel_for(
                sycl::nd_range<2>({total_pool_rows, hidden / vec_f}, {1, 64}),
                [=](sycl::nd_item<2> idx) {
                    const std::size_t p = idx.get_global_id(0);
                    const std::size_t ch = idx.get_global_id(1) * vec_f;
                    const std::size_t dst_entry = dst_dev[p];
                    *reinterpret_cast<sycl::float4*>(routed + dst_entry * hidden + ch) =
                        *reinterpret_cast<const sycl::float4*>(pool_base + p * hidden + ch);
                });
        });
        if (cap) cap->scatter.push_back(scattered);
        lane.route_ready[rslot] = scattered;
        return scattered;
    }

    sycl::event route_wave(std::span<const RoutedTask* const> wave, bool hot, std::size_t l, Lane& lane,
                           std::size_t rows, const sycl::event& input_ready, const Events& reused,
                           const Events& q_saved = {}, MoeWaveCapture* cap = nullptr,
                           std::uint32_t* layer_pool_cursor = nullptr,
                           std::uint16_t* route_to_pool_host = nullptr) {
        if (expert_hadamard) {
            return route_wave_hadamard(wave, hot, l, lane, rows, input_ready, reused, q_saved, cap,
                                       layer_pool_cursor, route_to_pool_host);
        }
        if (cap) ++cap->waves;
        const auto& schema = meta[l];
        const auto& weights = layer[l];
        const auto count = wave.size();
        const bool use_quant = lane.dot != xmx::Dot::bf16;
        constexpr std::size_t route_slots = Lane::route_slots;
        std::size_t slot = 0;
        DeviceRoute* maps = nullptr;
        Events map_ready;
        std::size_t max_wave_rows = 0;
        const bool mtp_fast = (rows == 2);
        bool has_live2 = false;
        if (mtp_fast) {
            for (std::size_t i = 0; i < count; ++i) {
                if (wave[i]->count == 2) {
                    has_live2 = true;
                    break;
                }
            }
        }
        const bool usm_prefill = (rows > 2) && (lane.dot == xmx::Dot::subbyte) &&
            lane.prefill_q_values && lane.prefill_q_scales && !q_saved.empty() &&
            lane.fused_jobs_dev && lane.expert_partial_pool;
        const bool zero_scatter = usm_prefill && layer_pool_cursor && route_to_pool_host;
        const std::size_t map_stride = (rows > 2 && lane.dot == xmx::Dot::subbyte) ? Lane::prefill_wave_cap : Lane::wave_cap;
        const bool need_maps = (rows > 2) || (mtp_fast && has_live2);
        std::array<std::uint32_t, Lane::pc_wave_cap> pool_offsets{};
        std::uint32_t total_pool_rows = 0;
        std::uint16_t* flat_dst_dev = nullptr;
        if (need_maps) {
            slot = lane.route_next++ % route_slots;
            maps = lane.route_maps + slot * map_stride;
            if (lane.route_next > route_slots) lane.route_ready[slot].wait_and_throw();
            std::uint16_t* flat_host = (usm_prefill && !zero_scatter && lane.scatter_dst_host)
                ? (lane.scatter_dst_host + slot * lane.scatter_dst_stride) : nullptr;
            if (flat_host) flat_dst_dev = lane.scatter_dst_dev + slot * lane.scatter_dst_stride;
            std::uint32_t pool_cursor = zero_scatter ? *layer_pool_cursor : 0u;
            for (std::size_t i = 0; i < count; ++i) {
                auto& task = lane.route_staging[slot * map_stride + i];
                if (mtp_fast && wave[i]->count != 2) {
                    // live==1 experts write directly to routed; skip them in scatter.
                    task.count = 0;
                    task.pool_row_offset = 0;
                    continue;
                }
                task.count = wave[i]->count;
                task.pool_row_offset = pool_cursor;
                pool_offsets[i] = pool_cursor;
                max_wave_rows = std::max<std::size_t>(max_wave_rows, task.count);
                wave[i]->visit(rows, [&](std::size_t at, std::size_t token, std::size_t route_slot) {
                    const auto dst_entry = static_cast<std::uint16_t>(token * routes + route_slot);
                    task.entries[at] = dst_entry;
                    if (zero_scatter) {
                        route_to_pool_host[dst_entry] = static_cast<std::uint16_t>(pool_cursor + at);
                    } else if (flat_host) {
                        flat_host[pool_cursor + at] = dst_entry;
                    }
                });
                pool_cursor += task.count;
            }
            if (zero_scatter) *layer_pool_cursor = pool_cursor;
            total_pool_rows = pool_cursor;
            auto mev = lane.compute.memcpy(maps, lane.route_staging + slot * map_stride, count * sizeof(DeviceRoute));
            map_ready.push_back(mev);
            if (cap) cap->map.push_back(mev);
            if (flat_dst_dev && total_pool_rows > 0) {
                auto fev = lane.compute.memcpy(flat_dst_dev, flat_host, total_pool_rows * sizeof(std::uint16_t));
                map_ready.push_back(fev);
                if (cap) cap->map.push_back(fev);
            }
        }

        const auto input = lane.norm;
        const auto in_pack = lane.expert_in;
        const auto temporary = lane.expert_partial;
        const auto routed = lane.expert_out;
        auto staged = lane.staging;
        Events dma;
        if (!hot) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto e = wave[i]->expert;
                const auto& refs = schema.experts[e];
                if (settings.coalesce_cold_dma) {
                    staged[i] = expert_views(staged[i][0], refs);
                    const auto sz = total_bytes(refs);
                    dma.push_back(lane.copy.memcpy(staged[i][0], weights.experts[e][0], sz, reused));
                    stats.cold_bytes += sz;
                } else {
                    for (std::size_t j = 0; j < 3; ++j) {
                        dma.push_back(lane.copy.memcpy(staged[i][j], weights.experts[e][j], refs[j]->bytes, reused));
                        stats.cold_bytes += refs[j]->bytes;
                    }
                }
            }
        }

        // For prefill subbyte mode, gather pre-quantized int8+scale rows directly into lane.integer per bucket,
        // eliminating BF16 gather + redundant prepare_integer_slots re-quantization across all MoE waves.
        const bool fast_int8_gather = (rows > 2) && (lane.dot == xmx::Dot::subbyte) &&
            lane.prefill_q_values && lane.prefill_q_scales && !q_saved.empty();

        auto sources = reused;
        sources.push_back(input_ready);
        sources.insert(sources.end(), map_ready.begin(), map_ready.end());
        if (fast_int8_gather) {
            sources.insert(sources.end(), q_saved.begin(), q_saved.end());
        } else if (rows > 2) {
            constexpr std::size_t vec_h = 8; // 8 BF16 = 16 bytes
            auto gathered = lane.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(sources);
                handler.parallel_for(
                    sycl::nd_range<3>({count, max_wave_rows, hidden / vec_h}, {1, 1, 64}),
                    [=](sycl::nd_item<3> idx) {
                        const auto j = idx.get_global_id(0);
                        const auto i = idx.get_global_id(1);
                        const auto vec = idx.get_global_id(2);
                        const auto& task = maps[j];
                        if (i >= task.count) return;
                        const auto ch = vec * vec_h;
                        const auto tok = task.entries[i] / routes;
                        *reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(in_pack[j] + i * hidden + ch) =
                            *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(input + tok * hidden + ch);
                    });
            });
            if (cap) cap->gather.push_back(gathered);
            sources = {gathered};
        }
        sources.insert(sources.end(), dma.begin(), dma.end());

        struct Bucket {
            std::size_t key{}, rows{};
            std::vector<ExpertJob> jobs;
            std::array<std::uint8_t, Lane::prefill_wave_cap> wave_slots{};
        };
        std::array<Bucket, Lane::prefill_wave_cap> batches;
        std::size_t num_batches = 0;
        const bool ragged = settings.ragged_experts && rows > 1;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& t = *wave[i];
            auto ex = make_expert(schema.experts[t.expert], hot ? weights.experts[t.expert] : staged[i]);
            const std::size_t live = t.count;
            const auto group = ragged ? expert_row_tile(live) : live - 1;
            const auto end = batches.begin() + num_batches;
            auto bucket = std::find_if(batches.begin(), end, [&](const Bucket& b) { return b.key == group; });
            if (bucket == end) {
                bucket->key = group;
                ++num_batches;
            }
            bucket->rows = std::max(bucket->rows, live);
            bucket->wave_slots[bucket->jobs.size()] = static_cast<std::uint8_t>(i);
            if (rows == 1) {
                bucket->jobs.push_back({ex, input, lane.scratch[i], routed + t.slot_at(0) * hidden, live});
            } else if (mtp_fast) {
                if (live == 2) {
                    bucket->jobs.push_back({ex, input, lane.scratch[i], temporary[i], 2});
                } else {
                    const std::size_t tok = (t.present[0] & 1u) ? 0 : 1;
                    const std::size_t rslot = t.slot_at(tok);
                    bucket->jobs.push_back({ex, input + tok * hidden, lane.scratch[i],
                                            routed + (tok * routes + rslot) * hidden, 1});
                }
            } else if (usm_prefill) {
                bucket->jobs.push_back({ex, nullptr, {}, lane.expert_partial_pool + static_cast<std::size_t>(pool_offsets[i]) * hidden, live});
            } else {
                bucket->jobs.push_back({ex, in_pack[i], lane.scratch[i], temporary[i], live});
            }
        }
        Events done;
        auto submitted = std::span(batches).first(num_batches);
        // For rows==2 (MTP), run live==2 first so it reuses lane.integer slot 0 (already quantized by hc_pre_mix)
        // before live==1 overwrites lane.integer with at most 2 deduplicated single-row slots.
        if (mtp_fast) {
            std::sort(submitted.begin(), submitted.end(), [](const Bucket& a, const Bucket& b) { return a.rows > b.rows; });
        } else {
            std::sort(submitted.begin(), submitted.end(), [](const Bucket& a, const Bucket& b) { return a.key < b.key; });
        }
        auto xmx_row_pad = [](std::size_t r) -> std::size_t {
            return r == 1 ? 1 : r <= 4 ? 4 : ((r + 7) / 8) * 8;
        };
        for (const auto& bucket : submitted) {
            if (fast_int8_gather) {
                const std::size_t b_count = bucket.jobs.size();
                const std::size_t b_padded = xmx_row_pad(bucket.rows);
                constexpr std::size_t q_groups = hidden / xmx::group_k; // 16
                constexpr std::size_t vec_q = 16;                       // 16 int8 = 16 bytes
                Events g_deps = sources;
                if (lane.integer.busy) g_deps.push_back(*lane.integer.busy);
                const auto* src_q = lane.prefill_q_values;
                const auto* src_s = lane.prefill_q_scales;
                auto* dst_q = lane.integer.values;
                auto* dst_s = lane.integer.scales;
                const auto wslots = bucket.wave_slots;
                auto gather_q = lane.compute.submit([&](sycl::handler& handler) {
                    handler.depends_on(g_deps);
                    handler.parallel_for(
                        sycl::nd_range<3>({b_count, b_padded, hidden / vec_q}, {1, 1, 64}),
                        [=](sycl::nd_item<3> idx) {
                            const auto j = idx.get_global_id(0);
                            const auto r = idx.get_global_id(1);
                            const auto vec = idx.get_global_id(2);
                            const auto& task = maps[wslots[j]];
                            const auto dst_row = j * b_padded + r;
                            auto* dq = reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(dst_q + dst_row * hidden + vec * vec_q);
                            if (r < task.count) {
                                const auto tok = task.entries[r] / routes;
                                *dq = *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(
                                    src_q + tok * hidden + vec * vec_q);
                                if ((vec & 7u) == 0) {
                                    const auto g = vec >> 3;
                                    dst_s[dst_row * q_groups + g] = src_s[tok * q_groups + g];
                                }
                            } else if (r < ((task.count + 15u) & ~15u)) {
                                *dq = sycl::vec<std::uint32_t, 4>(0u);
                                if ((vec & 7u) == 0) {
                                    dst_s[dst_row * q_groups + (vec >> 3)] = 0.0f;
                                }
                            }
                        });
                });
                lane.integer.prepared = gather_q;
                lane.integer.busy = gather_q;
                if (cap) {
                    ++cap->buckets;
                    cap->gather.push_back(gather_q);
                }
                if (usm_prefill) {
                    const std::size_t jslot = lane.job_next++ % Lane::job_slots;
                    if (lane.job_next > Lane::job_slots) lane.job_ready[jslot].wait_and_throw();
                    const MoeUsmJobs uj{
                        lane.fused_jobs_dev + jslot * Lane::prefill_wave_cap,
                        lane.fused_jobs_host + jslot * Lane::prefill_wave_cap,
                        lane.down_jobs_dev + jslot * Lane::prefill_wave_cap,
                        lane.down_jobs_host + jslot * Lane::prefill_wave_cap,
                        Lane::prefill_wave_cap,
                    };
                    auto ffn_ev = expert_ffn_batch(lane.compute, bucket.jobs, bucket.rows, hidden, expert_intermediate,
                        {gather_q}, lane.dot, &lane.integer, &stats.routed_ffn_kernels,
                        &lane.down_integer, false, true, cap ? &cap->ffn : nullptr, &uj);
                    lane.job_ready[jslot] = ffn_ev;
                    done.push_back(ffn_ev);
                } else {
                    done.push_back(expert_ffn_batch(lane.compute, bucket.jobs, bucket.rows, hidden, expert_intermediate,
                        {gather_q}, lane.dot, &lane.integer, &stats.routed_ffn_kernels,
                        &lane.down_integer, false, true, cap ? &cap->ffn : nullptr));
                }
            } else {
                if (cap) ++cap->buckets;
                const bool fast_prepare = use_quant && ((rows == 1) || (mtp_fast && bucket.rows == 2 && reused.empty()));
                done.push_back(expert_ffn_batch(lane.compute, bucket.jobs, bucket.rows, hidden, expert_intermediate,
                    sources, lane.dot, use_quant ? &lane.integer : nullptr, &stats.routed_ffn_kernels,
                    use_quant ? &lane.down_integer : nullptr, fast_prepare, false, cap ? &cap->ffn : nullptr));
            }
        }
        if (rows == 1) return done.front();
        if (mtp_fast && !has_live2) {
            return done.size() == 1 ? done.front() : lane.compute.ext_oneapi_submit_barrier(done);
        }
        if (zero_scatter) {
            auto fin = done.size() == 1 ? done.front() : lane.compute.ext_oneapi_submit_barrier(done);
            lane.route_ready[slot] = fin;
            return fin;
        }
        constexpr std::size_t vec_f = 4; // 4 fp32 = 16 bytes
        sycl::event scattered;
        if (usm_prefill && flat_dst_dev && total_pool_rows > 0) {
            const float* pool_ptr = lane.expert_partial_pool;
            Events s_deps = done;
            s_deps.insert(s_deps.end(), map_ready.begin(), map_ready.end());
            scattered = lane.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(s_deps);
                handler.parallel_for(
                    sycl::nd_range<2>({total_pool_rows, hidden / vec_f}, {1, 64}),
                    [=](sycl::nd_item<2> idx) {
                        const auto r = idx.get_global_id(0);
                        const auto ch = idx.get_global_id(1) * vec_f;
                        const auto dst_entry = flat_dst_dev[r];
                        *reinterpret_cast<sycl::float4*>(routed + static_cast<std::size_t>(dst_entry) * hidden + ch) =
                            *reinterpret_cast<const sycl::float4*>(pool_ptr + r * hidden + ch);
                    });
            });
        } else {
            scattered = lane.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(done);
                handler.parallel_for(
                    sycl::nd_range<3>({count, max_wave_rows, hidden / vec_f}, {1, 1, 64}),
                    [=](sycl::nd_item<3> idx) {
                        const auto j = idx.get_global_id(0);
                        const auto i = idx.get_global_id(1);
                        const auto vec = idx.get_global_id(2);
                        const auto& task = maps[j];
                        if (i >= task.count) return;
                        const auto ch = vec * vec_f;
                        *reinterpret_cast<sycl::float4*>(routed + task.entries[i] * hidden + ch) =
                            *reinterpret_cast<const sycl::float4*>(temporary[j] + i * hidden + ch);
                    });
            });
        }
        if (cap) cap->scatter.push_back(scattered);
        lane.route_ready[slot] = scattered;
        return scattered;
    }

    void restore_gdn_checkpoint(std::size_t sequence, std::size_t slot) {
        // Restore GDN history/state and Layer-1 PLE conv history to snapshot `slot` (0..k_steps-1).
        constexpr std::size_t h_stride = gdn_qkv_width * (gdn_conv_taps - 1);
        constexpr std::size_t s_stride = gdn_v_heads * gdn_head_dim * gdn_head_dim;
        constexpr std::size_t p_stride = ple_width * ple_conv_state_len;
        Events copies;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            for (std::size_t l = begin; l < end; ++l) {
                auto& seq = layer[l].sequence[sequence];
                if (!qsa_layer(l) && layer[l].ckpt_history && layer[l].ckpt_state) {
                    copies.push_back(lanes[d]->copy.memcpy(
                        seq.history, layer[l].ckpt_history + slot * h_stride,
                        h_stride * sizeof(float)));
                    copies.push_back(lanes[d]->copy.memcpy(
                        seq.state, layer[l].ckpt_state + slot * s_stride,
                        s_stride * sizeof(float)));
                }
                if (l == ple_layer && layer[l].ckpt_ple_history && seq.ple_history) {
                    copies.push_back(lanes[d]->copy.memcpy(
                        seq.ple_history, layer[l].ckpt_ple_history + slot * p_stride,
                        p_stride * sizeof(float)));
                }
            }
        }
        ple_prev_tokens[sequence] = ckpt_ple_prev_tokens[slot];
        if (engram) engram->restore_checkpoint(sequence, slot);
        sycl::event::wait_and_throw(copies);
    }

    struct MoeBreakdown {
        double cpu_route_ms = 0, cpu_submit_ms = 0;
        double gpu_map_ms = 0, gpu_gather_ms = 0, gpu_prep_ms = 0;
        double gpu_swiglu_ms = 0, gpu_down_ms = 0, gpu_scatter_ms = 0, gpu_combine_ms = 0;
        double gpu_span_ms = 0;
        std::size_t waves = 0, buckets = 0, swiglu_k = 0, down_k = 0;
    };

    struct PhaseBuckets {
        std::size_t calls = 0, tokens = 0;
        double embed_ms = 0, ple_ms = 0, hc_attn_ms = 0, att_proj_ms = 0, gdn_ms = 0, qsa_ms = 0;
        double o_proj_ms = 0, hc_mlp_ms = 0, router_ms = 0, moe_ms = 0, boundary_ms = 0, lm_head_ms = 0;
        double mtp_prime_ms = 0, mtp_draft_ms = 0;
        double qsa_score_ms = 0, qsa_topk_ms = 0, qsa_attn_ms = 0;
        double gdn_conv_ms = 0, gdn_prep_ms = 0, gdn_wy_prep_ms = 0, gdn_rec_ms = 0, gdn_norm_ms = 0;
        double hc_rms_ms = 0, hc_down_ms = 0, hc_act_ms = 0, hc_up_ms = 0;
        MoeBreakdown moe{};
    };

    using Clock = std::chrono::steady_clock;
    double elapsed_ms(Clock::time_point t0) const {
        return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    }

    std::vector<float> forward_impl(std::size_t sequence, std::span<const std::uint32_t> tokens,
                                    std::span<const float> vision_embeds, std::size_t logits_rows,
                                    bool save_gdn_after_row0 = false,
                                    std::vector<std::uint32_t>* out_argmax = nullptr,
                                    float filter_margin = -1.0f) {
        const auto rows = tokens.size();
        if (sequence >= settings.sequences || !rows || rows > settings.prefill_batch ||
            positions[sequence] + rows > settings.context || logits_rows > rows) {
            throw std::invalid_argument("invalid Qwen4 sequence, batch size, or context overflow");
        }
        const bool prof = settings.profile;
        PhaseBuckets& pb = (rows > 4) ? prof_prefill : prof_decode;
        if (prof) {
            ++pb.calls;
            pb.tokens += rows;
        }
        auto mark = [&](const Events& evs, double& dst, Clock::time_point& t0) {
            if (!prof) return;
            sycl::event::wait_and_throw(evs);
            const auto now = Clock::now();
            dst += std::chrono::duration<double, std::milli>(now - t0).count();
            t0 = now;
        };
        auto t0 = prof ? Clock::now() : Clock::time_point{};
        auto& first = *lanes.front();
        Events deps;
        std::size_t vis_cursor = 0;
        bool has_text = false;
        for (std::size_t i = 0; i < rows; ++i) {
            if (tokens[i] == image_token_id && !vision_embeds.empty()) {
                if ((vis_cursor + 1) * hidden > vision_embeds.size()) {
                    throw std::invalid_argument("not enough vision embeddings for image_token_id slots");
                }
                first.token_ids_host[i] = 0xFFFFFFFFu;
                deps.push_back(first.copy.memcpy(first.x + i * hidden,
                                                 vision_embeds.data() + vis_cursor * hidden,
                                                 hidden * sizeof(float)));
                ++vis_cursor;
            } else {
                if (tokens[i] >= vocab) throw std::invalid_argument("invalid XMX embedding row");
                first.token_ids_host[i] = tokens[i];
                has_text = true;
            }
        }
        if (has_text) {
            if (settings.emb_host) {
                gather_emb_host_rows(first.token_ids_host, rows, emb_stage_host);
                if (vis_cursor > 0) {
                    std::size_t vc = 0;
                    for (std::size_t i = 0; i < rows; ++i) {
                        if (first.token_ids_host[i] == 0xFFFFFFFFu) {
                            std::memcpy(emb_stage_host + i * hidden,
                                        vision_embeds.data() + vc * hidden,
                                        hidden * sizeof(float));
                            ++vc;
                        }
                    }
                    deps.clear();
                }
                deps.push_back(first.copy.memcpy(first.x, emb_stage_host, rows * hidden * sizeof(float)));
            } else if (rows == 1) {
                deps.push_back(xmx::gather_int8(first.compute, vocab, hidden, tokens[0],
                                                embedding.packed, first.x));
            } else {
                auto ids_up = first.copy.memcpy(first.token_ids_dev, first.token_ids_host,
                                                rows * sizeof(std::uint32_t));
                deps.push_back(xmx::gather_int8_batch(first.compute, vocab, hidden, rows,
                                                      first.token_ids_dev, embedding.packed,
                                                      first.x, {ids_up}));
            }
        }
        // Broadcast token embeddings [rows, 2048] into 4 Hyper-Connection streams [rows, 8192]
        deps = {first.compute.submit([&](sycl::handler& h) {
            h.depends_on(deps);
            const float* src = first.x;
            float* dst = first.streams;
            h.parallel_for(sycl::range<1>(rows * hc_width), [=](sycl::id<1> idx) {
                const auto i = idx[0];
                const auto row = i / hc_width;
                const auto col = i % hidden;
                dst[i] = src[row * hidden + col];
            });
        })};
        mark(deps, pb.embed_ms, t0);

        // Overlap PLE SSD reads with embedding + Layer 0 during prefill and MTP verify (rows >= 2).
        std::future<std::pair<std::size_t, std::size_t>> ple_future;
        if (ple_reader.active() && rows >= 2) {
            if (save_gdn_after_row0 && rows <= 6) {
                auto tmp_prev = ple_prev_tokens[sequence];
                for (std::size_t r = 0; r + 1 < rows; ++r) {
                    tmp_prev[0] = tmp_prev[1];
                    tmp_prev[1] = tokens[r];
                    ckpt_ple_prev_tokens[r] = tmp_prev;
                }
            }
            for (std::size_t d = 0; d < lanes.size(); ++d) {
                if (ple_layer >= ranges[d].first && ple_layer < ranges[d].second) {
                    auto* prev_ref = &ple_prev_tokens[sequence];
                    float* host_dst = lanes[d]->ple_host;
                    ple_future = std::async(std::launch::async, [this, tokens, prev_ref, host_dst]() {
                        std::size_t reads = 0;
                        std::size_t bytes = ple_reader.lookup_batch(tokens, *prev_ref, host_dst, reads);
                        return std::make_pair(bytes, reads);
                    });
                    break;
                }
            }
        }

        // Overlap Layer-1 DeepSeek-V4.1 Engram NVMe pread with Embedding + Layer 0.
        std::future<void> engram_future;
        if (engram && rows >= 1) {
            const bool save_ckpts = save_gdn_after_row0 && rows >= 2 && rows <= 6;
            engram_future = std::async(std::launch::async, [this, sequence, tokens, save_ckpts]() {
                engram->fetch_host(sequence, tokens, engram_host, save_ckpts);
            });
        }

        for (std::size_t d = 0; d < lanes.size(); ++d) {
            auto& lane = *lanes[d];
            const auto [begin, end] = ranges[d];
            bool pending_post = false;
            bool streams_in_bf16 = false;
            const bool allow_bf16_streams = (std::getenv("MAYA_NO_BF16_STREAMS") == nullptr);
            const bool use_bf16_streams = allow_bf16_streams && (rows >= 64) && settings.fused_hc &&
                                          non_routed_hadamard && (lane.dot != xmx::Dot::bf16) &&
                                          (lane.hc_bf != nullptr);
            const bool can_graph_decode = settings.graph_replay && (lanes.size() == 1) && (rows <= 6) &&
                !prof && !settings.trace_mtp && settings.dump_l1_dir.empty() &&
                settings.capture_calibration.empty() && (begin == 0) && (end == layers) &&
                lane.compute.get_device().has(sycl::aspect::ext_oneapi_limited_graph) &&
                layer[0].all_hot && layer[0].gpu_experts_dev && (layer[0].expert_bits_mask != 0) &&
                (lane.dot == xmx::Dot::subbyte) && lane.fused_jobs_dev && lane.down_jobs_dev &&
                (rows * routes <= Lane::prefill_wave_cap) &&
                (rows * routes * (expert_intermediate / xmx::group_k) <= lane.down_integer.groups);
            DecodeGraphSet* gset = can_graph_decode
                ? &decode_graphs[DecodeGraphKey{sequence, rows, save_gdn_after_row0}]
                : nullptr;
            std::unique_ptr<SyclRecGraph> rec_graph;
            int rec_seg = -1;
            std::size_t rec_routed_base = 0;
            std::size_t rec_hot_base = 0;
            bool skip_to_qsa = false;
            Events graph_qsa_deps;
            auto start_rec = [&](int seg_id) {
                deps.clear();
                lane.integer.busy = {};
                lane.down_integer.busy = {};
                rec_graph = std::make_unique<SyclRecGraph>(lane.compute.get_context(), lane.compute.get_device());
                rec_graph->begin_recording(lane.compute);
                rec_seg = seg_id;
                rec_routed_base = stats.routed_experts;
                rec_hot_base = stats.hot_hits;
            };
            auto finish_rec = [&]() -> sycl::event {
                rec_graph->end_recording(lane.compute);
                auto& seg = gset->segs[static_cast<std::size_t>(rec_seg)];
                seg.exec = std::make_unique<SyclExecGraph>(rec_graph->finalize());
                seg.end_pending_post = pending_post;
                seg.routed_experts = stats.routed_experts - rec_routed_base;
                seg.hot_hits = stats.hot_hits - rec_hot_base;
                rec_graph.reset();
                rec_seg = -1;
                return lane.compute.ext_oneapi_graph(*seg.exec);
            };
            for (std::size_t l = begin; l < end; ++l) {
                const auto& m = meta[l];
                auto& w = layer[l];

                if (gset && l == 0) {
                    if (gset->segs[0].exec) {
                        deps = {lane.compute.ext_oneapi_graph(*gset->segs[0].exec)};
                        pending_post = gset->segs[0].end_pending_post;
                        stats.routed_experts += gset->segs[0].routed_experts;
                        stats.hot_hits += gset->segs[0].hot_hits;
                        continue;
                    }
                    start_rec(0);
                }

                if (l == ple_layer && ple_reader.active()) {
                    if (ple_future.valid()) {
                        const auto [bytes, reads] = ple_future.get();
                        stats.ple_bytes += bytes;
                        stats.ple_reads += reads;
                    } else if (save_gdn_after_row0 && rows >= 2 && rows <= 6) {
                        for (std::size_t r = 0; r < rows; ++r) {
                            stats.ple_bytes += ple_reader.lookup_batch(tokens.subspan(r, 1), ple_prev_tokens[sequence],
                                                                       lane.ple_host + r * hidden, stats.ple_reads);
                            if (r + 1 < rows) ckpt_ple_prev_tokens[r] = ple_prev_tokens[sequence];
                        }
                    } else {
                        stats.ple_bytes += ple_reader.lookup_batch(tokens, ple_prev_tokens[sequence],
                                                                   lane.ple_host, stats.ple_reads);
                    }
                    auto up = lane.compute.memcpy(lane.ple_in, lane.ple_host, rows * hidden * sizeof(float));
                    auto bf = cast_fp32_to_bf16(lane.compute, lane.ple_in, lane.ple_in_bf, rows * hidden, {up});
                    const auto pk = proj(m.ple_key, w.fixed.at(m.ple_key));
                    const auto pv = proj(m.ple_value, w.fixed.at(m.ple_value));
                    const bool use_quant = lane.dot != xmx::Dot::bf16;
                    sycl::event kp, vp;
                    if (use_quant) {
                        auto pq = xmx::prepare_integer(lane.compute, rows, hidden, lane.ple_in_bf, lane.integer, {bf});
                        kp = xmx::multiply_prepared(lane.compute, pk.bits, 1, rows, ple_width, hidden,
                                                    pk.packed, lane.ple_key_out, rows * ple_width, {pq},
                                                    lane.dot, lane.integer);
                        vp = xmx::multiply_prepared(lane.compute, pv.bits, 1, rows, hidden, hidden,
                                                    pv.packed, lane.ple_val_out, rows * hidden, {pq},
                                                    lane.dot, lane.integer);
                        lane.integer.busy = vp;
                    } else {
                        kp = xmx::multiply(lane.compute, pk.bits, rows, ple_width, hidden,
                                           lane.ple_in_bf, pk.packed, lane.ple_key_out, {bf},
                                           xmx::Dot::bf16, nullptr);
                        vp = xmx::multiply(lane.compute, pv.bits, rows, hidden, hidden,
                                           lane.ple_in_bf, pv.packed, lane.ple_val_out, {bf},
                                           xmx::Dot::bf16, nullptr);
                    }
                    Events ple_deps = deps;
                    ple_deps.push_back(kp);
                    ple_deps.push_back(vp);
                    if (save_gdn_after_row0 && rows >= 2 && rows <= 6 && w.ckpt_ple_history) {
                        constexpr std::size_t p_stride = ple_width * ple_conv_state_len;
                        Events cur_deps = ple_deps;
                        for (std::size_t r = 0; r < rows; ++r) {
                            auto pr = ple_fuse(lane.compute, 1, lane.streams + r * ple_width,
                                               lane.ple_key_out + r * ple_width, lane.ple_val_out + r * hidden,
                                               fp(w, m.ple_conv), fp(w, m.ple_norm_conv),
                                               fp(w, m.ple_norm_key), fp(w, m.ple_norm_query),
                                               w.sequence[sequence].ple_history, lane.hc_fp + r * ple_width, cur_deps);
                            if (r + 1 < rows) {
                                auto cp = lane.compute.memcpy(w.ckpt_ple_history + r * p_stride,
                                                              w.sequence[sequence].ple_history,
                                                              p_stride * sizeof(float), pr);
                                cur_deps = {cp};
                            } else {
                                deps = {pr};
                            }
                        }
                    } else {
                        deps = {ple_fuse(lane.compute, rows, lane.streams, lane.ple_key_out, lane.ple_val_out,
                                         fp(w, m.ple_conv), fp(w, m.ple_norm_conv),
                                         fp(w, m.ple_norm_key), fp(w, m.ple_norm_query),
                                         w.sequence[sequence].ple_history, lane.hc_fp, ple_deps)};
                    }
                    mark(deps, pb.ple_ms, t0);
                }

                if (l == ple_layer && !settings.dump_l1_dir.empty()) {
                    sycl::event::wait_and_throw(deps);
                    std::vector<float> h_streams(rows * hc_width);
                    lane.compute.memcpy(h_streams.data(), lane.streams, h_streams.size() * sizeof(float)).wait();
                    std::vector<float> h_mean(rows * hidden);
                    for (std::size_t r = 0; r < rows; ++r) {
                        const float* s0 = h_streams.data() + r * hc_width;
                        const float* s1 = s0 + hidden;
                        const float* s2 = s1 + hidden;
                        const float* s3 = s2 + hidden;
                        float* dst = h_mean.data() + r * hidden;
                        for (std::size_t c = 0; c < hidden; ++c) {
                            dst[c] = 0.25f * (s0[c] + s1[c] + s2[c] + s3[c]);
                        }
                    }
                    std::filesystem::create_directories(settings.dump_l1_dir);
                    {
                        std::ofstream ft(settings.dump_l1_dir / "l1_tokens.u32", std::ios::binary | std::ios::app);
                        ft.write(reinterpret_cast<const char*>(tokens.data()),
                                 static_cast<std::streamsize>(rows * sizeof(std::uint32_t)));
                    }
                    {
                        std::ofstream fh(settings.dump_l1_dir / "l1_hidden.f32", std::ios::binary | std::ios::app);
                        fh.write(reinterpret_cast<const char*>(h_mean.data()),
                                 static_cast<std::streamsize>(h_mean.size() * sizeof(float)));
                    }
                }

                if (l == ple_layer && engram) {
                    if (engram_future.valid()) engram_future.get();
                    deps = {engram->apply_streams(lane.compute, engram_host, rows, lane.streams, deps)};
                }

                if (gset && l == ple_layer) {
                    if (gset->segs[1].exec) {
                        graph_qsa_deps = {lane.compute.ext_oneapi_graph(*gset->segs[1].exec)};
                        pending_post = gset->segs[1].end_pending_post;
                        stats.routed_experts += gset->segs[1].routed_experts;
                        stats.hot_hits += gset->segs[1].hot_hits;
                        l = 2; // loop increment lands on l = 3 (first QSA layer)
                        skip_to_qsa = true;
                        continue;
                    }
                    start_rec(1);
                }

                const bool use_quant = lane.dot != xmx::Dot::bf16;
                const bool nr_xve = non_routed_hadamard && (rows <= 6);
                const auto is_dp4a_bits = [](unsigned b) { return b == 4u || b == 8u; };
                const bool att_dp4a = nr_xve && (qsa_layer(l)
                    ? (is_dp4a_bits(m.q_gate->bits) && is_dp4a_bits(m.k->bits) &&
                       is_dp4a_bits(m.v->bits) && is_dp4a_bits(m.idx_qk->bits))
                    : (is_dp4a_bits(m.qkv->bits) && is_dp4a_bits(m.z->bits) &&
                       is_dp4a_bits(m.a->bits) && is_dp4a_bits(m.b->bits)));
                sycl::event att_in_ev;
                if (!skip_to_qsa) {
                    if (use_bf16_streams && !streams_in_bf16) {
                        deps = {cast_fp32_to_bf16(lane.compute, lane.streams, lane.hc_bf, rows * hc_width, deps)};
                        streams_in_bf16 = true;
                    }
                    sycl::event prep_a;
                    HcProfileEvents hc_a_prof{};
                    if (use_quant && settings.fused_hc) {
                        prep_a = run_hc_fused(lane, rows, fp(w, m.hc_attn.norm),
                                              proj(m.hc_attn.down, w.fixed.at(m.hc_attn.down)),
                                              proj(m.hc_attn.up, w.fixed.at(m.hc_attn.up)),
                                              fp(w, m.hc_attn.inject), deps, pending_post,
                                              /*need_layer_in=*/false, /*need_bf_out=*/non_routed_hadamard,
                                              nullptr, prof ? &hc_a_prof : nullptr,
                                              /*skip_quant=*/non_routed_hadamard,
                                              streams_in_bf16 ? lane.hc_bf : nullptr);
                    } else {
                        auto hc_a_delta = run_hc_lowrank(lane, rows, fp(w, m.hc_attn.norm),
                                                         proj(m.hc_attn.down, w.fixed.at(m.hc_attn.down)),
                                                         proj(m.hc_attn.up, w.fixed.at(m.hc_attn.up)), deps, pending_post);
                        prep_a = hc_pre_mix(lane.compute, rows, lane.hc_fp, lane.hc_delta,
                                            fp(w, m.hc_attn.inject), lane.x, lane.branch_scale, {hc_a_delta},
                                            lane.norm, use_quant ? &lane.integer : nullptr);
                    }
                    pending_post = false;
                    mark({prep_a}, pb.hc_attn_ms, t0);
                    if (prof && use_quant && settings.fused_hc) {
                        auto ev_ms = [](const sycl::event& e) {
                            const auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
                            const auto t = e.get_profiling_info<sycl::info::event_profiling::command_end>();
                            return t >= s ? static_cast<double>(t - s) * 1e-6 : 0.0;
                        };
                        pb.hc_rms_ms += ev_ms(hc_a_prof.rmsnorm);
                        pb.hc_down_ms += ev_ms(hc_a_prof.down);
                        pb.hc_act_ms += ev_ms(hc_a_prof.act);
                        pb.hc_up_ms += ev_ms(hc_a_prof.up);
                    }
                    att_in_ev = prep_a;
                    if (non_routed_hadamard) {
                        att_in_ev = (nr_xve && !att_dp4a)
                            ? xmx::fwht_bf16(lane.compute, rows, hidden, lane.norm, lane.norm_rot, {prep_a})
                            : xmx::fwht_quantize_per_token(lane.compute, rows, hidden, lane.norm, lane.pc_in_q, lane.pc_in_sc, {prep_a});
                        if (!settings.capture_calibration.empty() && rows > 4 && !qsa_layer(l)) {
                            capture_pc(lane.compute, "l." + std::to_string(l) + ".attn.qkv",
                                       lane.pc_in_q, lane.pc_in_sc, rows, hidden, att_in_ev);
                        }
                    }
                }

                auto proj_att = [&](Ref t, float* out, std::optional<sycl::event> extra_dep = std::nullopt) {
                    const auto p = proj(t, w.fixed.at(t));
                    Events pdeps{att_in_ev};
                    if (extra_dep) pdeps.push_back(*extra_dep);
                    if (non_routed_hadamard) {
                        if (nr_xve) {
                            return xmx::multiply_per_channel_xve_gemv(
                                lane.compute, p.bits, rows, t->outputs, t->inputs,
                                lane.norm_rot, p.packed, out, pdeps);
                        }
                        return xmx::multiply_per_channel_dpas(
                            lane.compute, p.bits, rows, t->outputs, t->inputs,
                            lane.pc_in_q, lane.pc_in_sc, p.packed, out, pdeps);
                    }
                    if (use_quant) {
                        return xmx::multiply_prepared(lane.compute, p.bits, 1, rows, t->outputs, t->inputs,
                                                      p.packed, out, rows * t->outputs, pdeps, lane.dot, lane.integer);
                    }
                    return xmx::multiply(lane.compute, p.bits, rows, t->outputs, t->inputs,
                                         lane.norm, p.packed, out, pdeps, xmx::Dot::bf16, nullptr);
                };

                Events att_done;
                if (qsa_layer(l)) {
                    Events att_proj_evs;
                    if (skip_to_qsa) {
                        att_proj_evs = std::move(graph_qsa_deps);
                        skip_to_qsa = false;
                    } else {
                        if (nr_xve) {
                            const auto p0 = proj(m.q_gate, w.fixed.at(m.q_gate));
                            const auto p1 = proj(m.k, w.fixed.at(m.k));
                            const auto p2 = proj(m.v, w.fixed.at(m.v));
                            const auto p3 = proj(m.idx_qk, w.fixed.at(m.idx_qk));
                            if (att_dp4a) {
                                att_proj_evs.push_back(xmx::multiply_per_channel_dp4a_gemv_multi4(
                                    lane.compute, rows, m.q_gate->inputs, lane.pc_in_q, lane.pc_in_sc,
                                    {p0.packed, lane.qkv, m.q_gate->outputs, p0.bits},
                                    {p1.packed, lane.k_qsa, m.k->outputs, p1.bits},
                                    {p2.packed, lane.v_qsa, m.v->outputs, p2.bits},
                                    {p3.packed, lane.idx_qk, m.idx_qk->outputs, p3.bits}, {att_in_ev}));
                            } else if (p0.bits == p1.bits && p0.bits == p2.bits && p0.bits == p3.bits) {
                                att_proj_evs.push_back(xmx::multiply_per_channel_xve_gemv_multi4(
                                    lane.compute, p0.bits, rows, m.q_gate->inputs, lane.norm_rot,
                                    {p0.packed, lane.qkv, m.q_gate->outputs},
                                    {p1.packed, lane.k_qsa, m.k->outputs},
                                    {p2.packed, lane.v_qsa, m.v->outputs},
                                    {p3.packed, lane.idx_qk, m.idx_qk->outputs}, {att_in_ev}));
                            } else {
                                att_proj_evs = {proj_att(m.q_gate, lane.qkv), proj_att(m.k, lane.k_qsa),
                                                proj_att(m.v, lane.v_qsa), proj_att(m.idx_qk, lane.idx_qk)};
                            }
                        } else {
                            auto qg = proj_att(m.q_gate, lane.qkv);
                            auto k = proj_att(m.k, lane.k_qsa);
                            auto v = proj_att(m.v, lane.v_qsa);
                            auto idx = proj_att(m.idx_qk, lane.idx_qk);
                            att_proj_evs = {qg, k, v, idx};
                            if (use_quant && !non_routed_hadamard) lane.integer.busy = lane.compute.ext_oneapi_submit_barrier(att_proj_evs);
                        }
                        mark(att_proj_evs, pb.att_proj_ms, t0);
                        if (rec_seg >= 0) {
                            att_proj_evs = {finish_rec()};
                        }
                    }
                    auto& seq = w.sequence[sequence];
                    auto app = qsa_append_q8(lane.compute, positions[sequence], rows,
                                             lane.qkv, lane.k_qsa, lane.v_qsa, lane.idx_qk,
                                             fp(w, m.q_norm), fp(w, m.k_norm),
                                             fp(w, m.idx_q_norm), fp(w, m.idx_k_norm),
                                             seq.qsa, att_proj_evs);
                    std::size_t sel_cnt = 0;
                    QsaSelectProfile qprof;
                    auto sel = qsa_select_blocks_q8(lane.compute, positions[sequence] + rows, rows,
                                                    lane.idx_qk, seq.qsa, lane.block_scores,
                                                    lane.selected_blocks, &sel_cnt, {app},
                                                    lane.qsa_topk_scratch, prof ? &qprof : nullptr);
                    const std::size_t sel_stride = (rows <= 6) ? qsa_max_blocks : 0;
                    auto ctx = qsa_context_q8(lane.compute, positions[sequence] + rows, rows,
                                              lane.qkv, seq.qsa, lane.selected_blocks, sel_cnt,
                                              nullptr, lane.att_bf, {sel},
                                              lane.qsa_split_out, lane.qsa_split_ms, settings.qsa_xmx_prefill,
                                              sel_stride);
                    att_done = {ctx};
                    mark(att_done, pb.qsa_ms, t0);
                    if (gset) {
                        const int post_seg = 2 + static_cast<int>(l / 4);
                        if (gset->segs[static_cast<std::size_t>(post_seg)].exec) {
                            auto& seg = gset->segs[static_cast<std::size_t>(post_seg)];
                            auto gev = lane.compute.ext_oneapi_graph(*seg.exec);
                            pending_post = seg.end_pending_post;
                            stats.routed_experts += seg.routed_experts;
                            stats.hot_hits += seg.hot_hits;
                            if (l + 1 == end) {
                                deps = {gev};
                                break;
                            }
                            graph_qsa_deps = {gev};
                            l += 3; // loop increment lands on l + 4 (next QSA layer)
                            skip_to_qsa = true;
                            continue;
                        }
                        att_done.clear();
                        start_rec(post_seg);
                    }
                    if (prof) {
                        auto ev_ms = [](const Events& evs) -> double {
                            double ms = 0.0;
                            for (const auto& ev : evs) {
                                const auto s = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                                const auto e = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                                if (e >= s) ms += static_cast<double>(e - s) * 1e-6;
                            }
                            return ms;
                        };
                        pb.qsa_score_ms += ev_ms(qprof.score);
                        pb.qsa_topk_ms += ev_ms(qprof.topk);
                        pb.qsa_attn_ms += ev_ms({ctx});
                        t0 = Clock::now();
                    }
                } else {
                    Events gdn_proj_evs;
                    if (nr_xve) {
                        const auto p0 = proj(m.qkv, w.fixed.at(m.qkv));
                        const auto p1 = proj(m.z, w.fixed.at(m.z));
                        const auto p2 = proj(m.a, w.fixed.at(m.a));
                        const auto p3 = proj(m.b, w.fixed.at(m.b));
                        if (att_dp4a) {
                            gdn_proj_evs.push_back(xmx::multiply_per_channel_dp4a_gemv_multi4(
                                lane.compute, rows, m.qkv->inputs, lane.pc_in_q, lane.pc_in_sc,
                                {p0.packed, lane.qkv, m.qkv->outputs, p0.bits},
                                {p1.packed, lane.z, m.z->outputs, p1.bits},
                                {p2.packed, lane.a, m.a->outputs, p2.bits},
                                {p3.packed, lane.b, m.b->outputs, p3.bits}, {att_in_ev}));
                        } else if (p0.bits == p1.bits && p0.bits == p2.bits && p0.bits == p3.bits) {
                            gdn_proj_evs.push_back(xmx::multiply_per_channel_xve_gemv_multi4(
                                lane.compute, p0.bits, rows, m.qkv->inputs, lane.norm_rot,
                                {p0.packed, lane.qkv, m.qkv->outputs},
                                {p1.packed, lane.z, m.z->outputs},
                                {p2.packed, lane.a, m.a->outputs},
                                {p3.packed, lane.b, m.b->outputs}, {att_in_ev}));
                        } else {
                            gdn_proj_evs = {proj_att(m.qkv, lane.qkv), proj_att(m.z, lane.z),
                                            proj_att(m.a, lane.a), proj_att(m.b, lane.b)};
                        }
                    } else {
                        auto qkv = proj_att(m.qkv, lane.qkv);
                        auto z = proj_att(m.z, lane.z);
                        // Both GDN a and b (outputs=32, n_tiles=2 < 32) use lane.integer.split_k when rows <= 4;
                        // serialize b after a in quantized modes to avoid concurrent writes to split_k scratch.
                        auto a = proj_att(m.a, lane.a);
                        auto b = proj_att(m.b, lane.b, (use_quant && !non_routed_hadamard && rows < 64) ? std::optional<sycl::event>{a} : std::nullopt);
                        gdn_proj_evs = {qkv, z, a, b};
                        if (use_quant && !non_routed_hadamard) lane.integer.busy = lane.compute.ext_oneapi_submit_barrier(gdn_proj_evs);
                    }
                    mark(gdn_proj_evs, pb.att_proj_ms, t0);
                    auto& seq = w.sequence[sequence];
                    GdnProfile gprof;
                    const bool collect_gdn = prof && (rows > 1);
                    const bool gdn_quant_out = use_quant && !non_routed_hadamard;
                    if (save_gdn_after_row0 && rows >= 2 && rows <= 6 && w.ckpt_history) {
                        GdnArgs gargs{lane.qkv, lane.z, lane.a, lane.b,
                                      fp(w, m.a_log), fp(w, m.dt_bias), fp(w, m.conv), fp(w, m.gdn_norm),
                                      seq.history, seq.state, lane.att_out,
                                      gdn_quant_out ? nullptr : lane.att_bf,
                                      gdn_quant_out ? &lane.integer : nullptr};
                        att_done = {gdn_chunk(lane.compute, gargs, rows, gdn_proj_evs,
                                              w.ckpt_history, w.ckpt_state, {}, true,
                                              collect_gdn ? &gprof : nullptr)};
                    } else {
                        GdnArgs gargs{lane.qkv, lane.z, lane.a, lane.b,
                                      fp(w, m.a_log), fp(w, m.dt_bias), fp(w, m.conv), fp(w, m.gdn_norm),
                                      seq.history, seq.state, lane.att_out,
                                      gdn_quant_out ? nullptr : lane.att_bf,
                                      gdn_quant_out ? &lane.integer : nullptr};
                        att_done = {rows > 1 ? gdn_chunk(lane.compute, gargs, rows, gdn_proj_evs,
                                                         nullptr, nullptr, lane.gdn_wy_scratch,
                                                         settings.gdn_xmx_prefill,
                                                         collect_gdn ? &gprof : nullptr)
                                             : gdn_step(lane.compute, gargs, gdn_proj_evs)};
                    }
                    mark(att_done, pb.gdn_ms, t0);
                    if (collect_gdn) {
                        auto ev_ms = [](const Events& evs) -> double {
                            double ms = 0.0;
                            for (const auto& ev : evs) {
                                const auto st = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                                const auto en = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                                if (en >= st) ms += static_cast<double>(en - st) * 1e-6;
                            }
                            return ms;
                        };
                        pb.gdn_conv_ms += ev_ms(gprof.conv);
                        pb.gdn_prep_ms += ev_ms(gprof.prep);
                        pb.gdn_wy_prep_ms += ev_ms(gprof.wy_prep);
                        pb.gdn_rec_ms += ev_ms(gprof.rec);
                        pb.gdn_norm_ms += ev_ms(gprof.norm);
                        t0 = Clock::now();
                    }
                }

                const auto po = proj(m.o, w.fixed.at(m.o));
                sycl::event o_done;
                if (non_routed_hadamard) {
                    if (nr_xve && (po.bits == xmx::Bits::i8 || po.bits == xmx::Bits::i4)) {
                        auto o_fq = xmx::fwht_quantize_per_token(
                            lane.compute, rows, m.o->inputs, lane.att_bf, lane.pc_o_q, lane.pc_in_sc, att_done);
                        o_done = xmx::multiply_per_channel_dp4a_gemv(
                            lane.compute, rows, hidden, m.o->inputs,
                            lane.pc_o_q, lane.pc_in_sc, po.packed, lane.branch_out, {o_fq}, po.bits);
                    } else if (nr_xve) {
                        auto o_fw = xmx::fwht_bf16(lane.compute, rows, m.o->inputs, lane.att_bf, lane.att_bf, att_done);
                        o_done = xmx::multiply_per_channel_xve_gemv(
                            lane.compute, po.bits, rows, hidden, m.o->inputs,
                            lane.att_bf, po.packed, lane.branch_out, {o_fw});
                    } else {
                        auto o_fq = xmx::fwht_quantize_per_token(
                            lane.compute, rows, m.o->inputs, lane.att_bf, lane.pc_o_q, lane.pc_in_sc, att_done);
                        if (!settings.capture_calibration.empty() && rows > 4 && !qsa_layer(l)) {
                            capture_pc(lane.compute, "l." + std::to_string(l) + ".attn.o",
                                       lane.pc_o_q, lane.pc_in_sc, rows, m.o->inputs, o_fq);
                        }
                        o_done = xmx::multiply_per_channel_dpas(
                            lane.compute, po.bits, rows, hidden, m.o->inputs,
                            lane.pc_o_q, lane.pc_in_sc, po.packed, lane.branch_out, {o_fq});
                    }
                } else if (!qsa_layer(l) && use_quant) {
                    o_done = xmx::multiply_prepared(lane.compute, po.bits, 1, rows, hidden, m.o->inputs,
                                                    po.packed, lane.branch_out, rows * hidden, att_done,
                                                    lane.dot, lane.integer);
                    lane.integer.busy = o_done;
                } else {
                    o_done = xmx::multiply(lane.compute, po.bits, rows, hidden, m.o->inputs,
                                           lane.att_bf, po.packed, lane.branch_out, att_done,
                                           lane.dot, use_quant ? &lane.integer : nullptr);
                }
                mark({o_done}, pb.o_proj_ms, t0);

                const bool gpu_decode_moe = (rows <= 8) && w.all_hot && w.gpu_experts_dev &&
                    w.expert_bits_mask != 0 && (lane.dot == xmx::Dot::subbyte) &&
                    lane.fused_jobs_dev && lane.down_jobs_dev &&
                    (rows * routes <= Lane::prefill_wave_cap) &&
                    (rows * routes * (expert_intermediate / xmx::group_k) <= lane.down_integer.groups) &&
                    !(settings.trace_mtp && rows <= 2 && !trace_dumped_first_decode);

                const bool direct_prefill_q = !gpu_decode_moe && (rows > 2) && use_quant && settings.fused_hc &&
                    (lane.dot == xmx::Dot::subbyte) && lane.prefill_q_values && lane.prefill_q_scales;
                xmx::IntegerScratch prefill_q_scratch{};
                if (direct_prefill_q) {
                    prefill_q_scratch.values = lane.prefill_q_values;
                    prefill_q_scratch.scales = lane.prefill_q_scales;
                    prefill_q_scratch.groups = xmx::row_pad(rows) * (hidden / xmx::group_k);
                }

                sycl::event prep_m;
                HcProfileEvents hc_m_prof{};
                if (use_quant && settings.fused_hc) {
                    const bool need_norm_bf = expert_hadamard || non_routed_hadamard ||
                                              !(gpu_decode_moe || rows == 1 || direct_prefill_q) ||
                                              (gpu_decode_moe && settings.xve_decode && rows == 1);
                    prep_m = run_hc_fused(lane, rows, fp(w, m.hc_mlp.norm),
                                          proj(m.hc_mlp.down, w.fixed.at(m.hc_mlp.down)),
                                          proj(m.hc_mlp.up, w.fixed.at(m.hc_mlp.up)),
                                          fp(w, m.hc_mlp.inject), {o_done}, true,
                                          /*need_layer_in=*/true, /*need_bf_out=*/need_norm_bf,
                                          direct_prefill_q ? &prefill_q_scratch : nullptr,
                                          prof ? &hc_m_prof : nullptr,
                                          /*skip_quant=*/non_routed_hadamard && expert_hadamard,
                                          streams_in_bf16 ? lane.hc_bf : nullptr);
                } else {
                    auto hc_m_delta = run_hc_lowrank(lane, rows, fp(w, m.hc_mlp.norm),
                                                     proj(m.hc_mlp.down, w.fixed.at(m.hc_mlp.down)),
                                                     proj(m.hc_mlp.up, w.fixed.at(m.hc_mlp.up)), {o_done}, true);
                    prep_m = hc_pre_mix(lane.compute, rows, lane.hc_fp, lane.hc_delta,
                                        fp(w, m.hc_mlp.inject), lane.x, lane.branch_scale, {hc_m_delta},
                                        lane.norm, use_quant ? &lane.integer : nullptr);
                }
                mark({prep_m}, pb.hc_mlp_ms, t0);
                if (prof && use_quant && settings.fused_hc) {
                    auto ev_ms = [](const sycl::event& e) {
                        const auto s = e.get_profiling_info<sycl::info::event_profiling::command_start>();
                        const auto t = e.get_profiling_info<sycl::info::event_profiling::command_end>();
                        return t >= s ? static_cast<double>(t - s) * 1e-6 : 0.0;
                    };
                    pb.hc_rms_ms += ev_ms(hc_m_prof.rmsnorm);
                    pb.hc_down_ms += ev_ms(hc_m_prof.down);
                    pb.hc_act_ms += ev_ms(hc_m_prof.act);
                    pb.hc_up_ms += ev_ms(hc_m_prof.up);
                }

                const bool decode_moe_dp4a = gpu_decode_moe && expert_hadamard && (rows <= 6) &&
                                             lane.pc_in_q && lane.pc_in_sc && lane.pc_mid_q && lane.pc_mid_sc;
                const bool fuse_sel_build = decode_moe_dp4a && !prof;
                const bool fuse_sg_router = (rows >= 1 && rows <= 6 && hidden % 64 == 0);
                auto gate = router_logits(lane.compute, rows, hidden, lane.x, fp(w, m.router), lane.logits, {prep_m},
                                          fuse_sg_router ? fp(w, m.shared_gate) : nullptr,
                                          fuse_sg_router ? lane.shared_gate : nullptr);
                sycl::event sel;
                if (!fuse_sel_build) {
                    sel = select_experts(lane.compute, rows, lane.logits, lane.selection, {gate});
                }
                auto sg_dot = fuse_sg_router
                    ? gate
                    : shared_gate_dot(lane.compute, rows, hidden, lane.x, fp(w, m.shared_gate),
                                      lane.shared_gate, {prep_m});

                const bool gpu_prefill_moe = !gpu_decode_moe && (rows > 32) && expert_hadamard &&
                    w.all_hot && w.gpu_experts_dev && (w.expert_bits_mask == 2) && (w.down_bits_mask == 2) &&
                    (lane.dot == xmx::Dot::subbyte) && lane.pc_jobs_dev && lane.pc_tok_dev &&
                    lane.scatter_dst_dev && lane.expert_partial_pool && lane.gpu_exp_cursor &&
                    (rows * routes <= lane.pc_pool_stride);

                std::optional<sycl::event> pick_ev;
                Events q_saved;
                std::optional<sycl::event> decode_f0;
                if (!gpu_decode_moe) {
                    if (!gpu_prefill_moe) {
                        pick_ev = (rows == 1 ? lane.compute : lane.copy)
                            .memcpy(lane.host_pick, lane.selection, rows * sizeof(Selection), sel);
                    }
                    if (expert_hadamard || non_routed_hadamard) {
                        auto mlp_fq = xmx::fwht_quantize_per_token(
                            lane.compute, rows, hidden, lane.norm, lane.pc_in_q, lane.pc_in_sc, {prep_m});
                        q_saved.push_back(mlp_fq);
                        if (!settings.capture_calibration.empty() && rows > 4) {
                            capture_pc(lane.compute, "l." + std::to_string(l) + ".ff.g",
                                       lane.pc_in_q, lane.pc_in_sc, rows, hidden, mlp_fq);
                        }
                    } else if (direct_prefill_q) {
                        q_saved.push_back(prep_m);
                    } else if (rows > 2 && lane.dot == xmx::Dot::subbyte && lane.prefill_q_values && lane.prefill_q_scales) {
                        q_saved.push_back(lane.copy.memcpy(lane.prefill_q_values, lane.integer.values,
                                                           rows * hidden * sizeof(std::int8_t), {prep_m}));
                        q_saved.push_back(lane.copy.memcpy(lane.prefill_q_scales, lane.integer.scales,
                                                           rows * (hidden / xmx::group_k) * sizeof(float), {prep_m}));
                    }
                } else if (decode_moe_dp4a) {
                    decode_f0 = xmx::fwht_quantize_per_token(
                        lane.compute, rows, hidden, lane.norm, lane.pc_in_q, lane.pc_in_sc, {prep_m});
                } else if (expert_hadamard || non_routed_hadamard) {
                    decode_f0 = xmx::fwht_bf16(lane.compute, rows, hidden, lane.norm, lane.norm_rot, {prep_m});
                }

                auto* shared_out = lane.expert_out + rows * routes * hidden;
                const auto sh = make_expert(m.shared, {w.fixed.at(m.shared[0]), w.fixed.at(m.shared[1]), w.fixed.at(m.shared[2])});
                Events ffn_done;
                const auto is_sh_dp4a = [](xmx::Bits b) { return b == xmx::Bits::i8 || b == xmx::Bits::i4; };
                const bool fuse_sh_mid_fwht = non_routed_hadamard && decode_moe_dp4a &&
                    is_sh_dp4a(sh.gate.bits) && sh.gate.bits == sh.up.bits && is_sh_dp4a(sh.down.bits) &&
                    (shared_intermediate == expert_intermediate) &&
                    (rows * routes + rows <= lane.pc_pool_stride);
                sycl::event sh_gu_fused_ev;
                if (non_routed_hadamard) {
                    if (fuse_sh_mid_fwht) {
                        auto* sh_mid_bf = reinterpret_cast<xmx::Activation*>(lane.pc_gate) +
                                          (rows * routes) * expert_intermediate;
                        sh_gu_fused_ev = xmx::fused_swiglu_pc_dp4a_gemv(
                            lane.compute, sh.gate.bits, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.gate.packed, sh.up.packed, sh_mid_bf, {*decode_f0});
                    } else if (decode_moe_dp4a && is_sh_dp4a(sh.gate.bits) && sh.gate.bits == sh.up.bits && is_sh_dp4a(sh.down.bits)) {
                        auto* sh_mid_bf = reinterpret_cast<xmx::Activation*>(lane.scratch[Lane::wave_cap].gate);
                        auto sh_gu = xmx::fused_swiglu_pc_dp4a_gemv(
                            lane.compute, sh.gate.bits, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.gate.packed, sh.up.packed, sh_mid_bf, {*decode_f0});
                        auto sh_mid = xmx::fwht_quantize_per_token(
                            lane.compute, rows, shared_intermediate, sh_mid_bf,
                            lane.pc_o_q, lane.pc_sh_sc, {sh_gu});
                        ffn_done.push_back(xmx::multiply_per_channel_dp4a_gemv(
                            lane.compute, rows, hidden, shared_intermediate,
                            lane.pc_o_q, lane.pc_sh_sc, sh.down.packed, shared_out, {sh_mid}, sh.down.bits));
                    } else if (decode_moe_dp4a && is_sh_dp4a(sh.gate.bits) && is_sh_dp4a(sh.up.bits) && is_sh_dp4a(sh.down.bits)) {
                        auto sh_g = xmx::multiply_per_channel_dp4a_gemv(
                            lane.compute, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.gate.packed, lane.scratch[Lane::wave_cap].gate, {*decode_f0}, sh.gate.bits);
                        auto sh_u = xmx::multiply_per_channel_dp4a_gemv(
                            lane.compute, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.up.packed, lane.scratch[Lane::wave_cap].up, {*decode_f0}, sh.up.bits);
                        auto sh_mid = xmx::swiglu_fwht_quantize_per_token(
                            lane.compute, rows, shared_intermediate,
                            lane.scratch[Lane::wave_cap].gate, lane.scratch[Lane::wave_cap].up,
                            lane.pc_o_q, lane.pc_sh_sc, {sh_g, sh_u});
                        ffn_done.push_back(xmx::multiply_per_channel_dp4a_gemv(
                            lane.compute, rows, hidden, shared_intermediate,
                            lane.pc_o_q, lane.pc_sh_sc, sh.down.packed, shared_out, {sh_mid}, sh.down.bits));
                    } else if (gpu_decode_moe && !decode_moe_dp4a && rows <= 4 && sh.gate.bits == sh.up.bits) {
                        auto* sh_mid_bf = reinterpret_cast<xmx::Activation*>(lane.scratch[Lane::wave_cap].gate);
                        auto sh_gu = xmx::fused_swiglu_pc_xve_gemv(
                            lane.compute, sh.gate.bits, rows, shared_intermediate, hidden,
                            lane.norm_rot, sh.gate.packed, sh.up.packed, sh_mid_bf, {*decode_f0});
                        auto sh_fw = xmx::fwht_bf16(lane.compute, rows, shared_intermediate, sh_mid_bf, sh_mid_bf, {sh_gu});
                        ffn_done.push_back(xmx::multiply_per_channel_xve_gemv(
                            lane.compute, sh.down.bits, rows, hidden, shared_intermediate,
                            sh_mid_bf, sh.down.packed, shared_out, {sh_fw}));
                    } else {
                        Events sh_in_deps = q_saved;
                        if (sh_in_deps.empty()) {
                            sh_in_deps.push_back(xmx::fwht_quantize_per_token(
                                lane.compute, rows, hidden, lane.norm, lane.pc_in_q, lane.pc_in_sc, {prep_m}));
                        }
                        auto sh_g = xmx::multiply_per_channel_dpas(
                            lane.compute, sh.gate.bits, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.gate.packed,
                            lane.scratch[Lane::wave_cap].gate, sh_in_deps);
                        auto sh_u = xmx::multiply_per_channel_dpas(
                            lane.compute, sh.up.bits, rows, shared_intermediate, hidden,
                            lane.pc_in_q, lane.pc_in_sc, sh.up.packed,
                            lane.scratch[Lane::wave_cap].up, sh_in_deps);
                        auto sh_mid = xmx::swiglu_fwht_quantize_per_token(
                            lane.compute, rows, shared_intermediate,
                            lane.scratch[Lane::wave_cap].gate, lane.scratch[Lane::wave_cap].up,
                            lane.pc_o_q, lane.pc_sh_sc, {sh_g, sh_u});
                        if (!settings.capture_calibration.empty() && rows > 4) {
                            capture_pc(lane.compute, "l." + std::to_string(l) + ".ff.d",
                                       lane.pc_o_q, lane.pc_sh_sc, rows, shared_intermediate, sh_mid);
                        }
                        ffn_done.push_back(xmx::multiply_per_channel_dpas(
                            lane.compute, sh.down.bits, rows, hidden, shared_intermediate,
                            lane.pc_o_q, lane.pc_sh_sc, sh.down.packed, shared_out, {sh_mid}));
                    }
                } else {
                    ffn_done.push_back(expert_ffn(lane.compute, sh, rows, hidden, shared_intermediate, lane.norm,
                                                  lane.scratch[Lane::wave_cap], shared_out, {prep_m},
                                                  lane.dot, use_quant ? (direct_prefill_q ? &prefill_q_scratch : &lane.integer) : nullptr,
                                                  use_quant ? &lane.down_integer : nullptr, use_quant));
                }

                MoeWaveCapture moe_cap;
                MoeWaveCapture* cap_ptr = prof ? &moe_cap : nullptr;
                bool zero_scatter = false;
                bool fused_down_comb = false;
                sycl::event fused_comb_ev;
                std::size_t cmap_slot = 0;
                std::uint16_t* r2p_dev = nullptr;

                if (gpu_decode_moe) {
                    if (prof) {
                        sel.wait_and_throw();
                        const auto now = Clock::now();
                        pb.router_ms += std::chrono::duration<double, std::milli>(now - t0).count();
                        t0 = now;
                    }
                    const auto t_sub0 = prof ? Clock::now() : Clock::time_point{};
                    const std::size_t total_jobs = rows * routes;
                    stats.routed_experts += total_jobs;
                    stats.hot_hits += total_jobs;

                    std::array<xmx::Bits, 3> bit_list{};
                    std::array<std::uint8_t, 3> bit_codes{};
                    std::array<std::uint8_t, 3> bit_flags{};
                    std::size_t n_bits = 0;
                    const std::uint8_t union_bits_mask = w.expert_bits_mask | w.down_bits_mask;
                    if (union_bits_mask & 1) { bit_list[n_bits] = xmx::Bits::i2; bit_codes[n_bits] = 2; bit_flags[n_bits++] = 1; }
                    if (union_bits_mask & 2) { bit_list[n_bits] = xmx::Bits::i4; bit_codes[n_bits] = 4; bit_flags[n_bits++] = 2; }
                    if (union_bits_mask & 4) { bit_list[n_bits] = xmx::Bits::i8; bit_codes[n_bits] = 8; bit_flags[n_bits++] = 4; }

                    std::array<xmx::FusedSwigluJob*, 3> fjobs{};
                    std::array<xmx::PreparedJob*, 3> djobs{};
                    for (std::size_t bi = 0; bi < n_bits; ++bi) {
                        const std::size_t jslot = (l * 3 + bi) % Lane::job_slots;
                        fjobs[bi] = lane.fused_jobs_dev + jslot * Lane::prefill_wave_cap;
                        djobs[bi] = lane.down_jobs_dev + jslot * Lane::prefill_wave_cap;
                    }

                    const Selection* sel_ptr = lane.selection;
                    const GpuExpertEntry* tbl = w.gpu_experts_dev;
                    float* exp_out = lane.expert_out;
                    if (expert_hadamard) {
                        auto f0 = *decode_f0;
                        auto* mid_bf = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(lane.pc_gate);
                        if (decode_moe_dp4a) {
                            std::array<xmx::XveMultiSwigluJob*, 3> mjobs{};
                            std::array<xmx::XveMultiDownJob*, 3> mdjobs{};
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                mjobs[bi] = reinterpret_cast<xmx::XveMultiSwigluJob*>(fjobs[bi]);
                                mdjobs[bi] = reinterpret_cast<xmx::XveMultiDownJob*>(djobs[bi]);
                            }
                            sycl::event build_multi;
                            if (fuse_sel_build) {
                                const float* logits_ptr = lane.logits;
                                Selection* sel_mut = lane.selection;
                                constexpr std::size_t sg_w = 16;
                                constexpr std::size_t elems_per_lane = expert_count / sg_w;
                                constexpr float neg_inf_v = -std::numeric_limits<float>::infinity();
                                build_multi = lane.compute.submit([&](sycl::handler& h) {
                                    h.depends_on(gate);
                                    h.parallel_for(
                                        sycl::nd_range<1>(rows * sg_w, rows * sg_w),
                                        [=](sycl::nd_item<1> item) [[sycl::reqd_sub_group_size(16)]] {
                                            const auto lid = item.get_local_linear_id();
                                            const auto t = lid / sg_w;
                                            const auto sg = item.get_sub_group();
                                            const auto lane_id = sg.get_local_linear_id();
                                            const float* in = logits_ptr + t * expert_count;

                                            float v[elems_per_lane];
                                            float lane_max = neg_inf_v;
                                            #pragma unroll
                                            for (std::size_t i = 0; i < elems_per_lane; ++i) {
                                                const float x = in[i * sg_w + lane_id];
                                                v[i] = x;
                                                lane_max = sycl::fmax(lane_max, x);
                                            }
                                            const float max_v = sycl::reduce_over_group(sg, lane_max, sycl::maximum<float>());

                                            float lane_sum = 0.0f;
                                            #pragma unroll
                                            for (std::size_t i = 0; i < elems_per_lane; ++i) {
                                                const float p = sycl::exp(v[i] - max_v);
                                                v[i] = p;
                                                lane_sum += p;
                                            }
                                            const float sum = sycl::reduce_over_group(sg, lane_sum, sycl::plus<float>());
                                            const float inv_sum = 1.0f / sum;
                                            #pragma unroll
                                            for (std::size_t i = 0; i < elems_per_lane; ++i) {
                                                v[i] *= inv_sum;
                                            }

                                            Selection out{};
                                            float norm = 0.0f;
                                            for (std::size_t r = 0; r < routes; ++r) {
                                                float best_v = neg_inf_v;
                                                std::uint32_t best_e = static_cast<std::uint32_t>(expert_count);
                                                #pragma unroll
                                                for (std::size_t i = 0; i < elems_per_lane; ++i) {
                                                    const std::uint32_t e = static_cast<std::uint32_t>(i * sg_w + lane_id);
                                                    if (v[i] > best_v) {
                                                        best_v = v[i];
                                                        best_e = e;
                                                    }
                                                }
                                                const float sg_max = sycl::reduce_over_group(sg, best_v, sycl::maximum<float>());
                                                const std::uint32_t cand = (best_v == sg_max) ? best_e : static_cast<std::uint32_t>(expert_count);
                                                const std::uint32_t pick = sycl::reduce_over_group(sg, cand, sycl::minimum<std::uint32_t>());
                                                if ((pick % sg_w) == lane_id) {
                                                    v[pick / sg_w] = neg_inf_v;
                                                }
                                                if (lane_id == 0) {
                                                    out.id[r] = pick;
                                                    out.weight[r] = sg_max;
                                                    norm += sg_max;
                                                }
                                            }
                                            if (lane_id == 0) {
                                                const float inv_norm = 1.0f / (norm + 1e-20f);
                                                for (auto& wv : out.weight) wv *= inv_norm;
                                                sel_mut[t] = out;
                                            }
                                            sycl::group_barrier(item.get_group());

                                            if (rows == 1) {
                                                if (lid < routes) {
                                                    const std::size_t s = lid;
                                                    const std::uint32_t e = sel_mut[0].id[s];
                                                    const auto& ent = tbl[e];
                                                    for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                        if (ent.bits == bit_codes[bi]) {
                                                            xmx::XveMultiSwigluJob sj{};
                                                            sj.gate_weights = ent.gate;
                                                            sj.up_weights = ent.up;
                                                            sj.count = 1;
                                                            sj.in_slot[0] = 0;
                                                            sj.out_slot[0] = static_cast<std::uint8_t>(s);
                                                            mjobs[bi][s] = sj;
                                                        } else {
                                                            mjobs[bi][s] = {};
                                                        }
                                                        if (ent.down_bits == bit_codes[bi]) {
                                                            xmx::XveMultiDownJob dj{};
                                                            dj.down_weights = ent.down;
                                                            dj.count = 1;
                                                            dj.in_slot[0] = static_cast<std::uint8_t>(s);
                                                            dj.out_slot[0] = static_cast<std::uint8_t>(s);
                                                            mdjobs[bi][s] = dj;
                                                        } else {
                                                            mdjobs[bi][s] = {};
                                                        }
                                                    }
                                                }
                                            } else if (lid == 0) {
                                                std::uint32_t uniq_e[48];
                                                std::uint8_t uniq_cnt[48];
                                                std::uint8_t uniq_in[48][4];
                                                std::uint8_t uniq_out[48][4];
                                                std::size_t n_uniq = 0;
                                                for (std::size_t r = 0; r < rows; ++r) {
                                                    for (std::size_t s = 0; s < routes; ++s) {
                                                        const std::uint32_t e = sel_mut[r].id[s];
                                                        const std::uint8_t slot = static_cast<std::uint8_t>(r * routes + s);
                                                        std::size_t found = n_uniq;
                                                        for (std::size_t u = 0; u < n_uniq; ++u) {
                                                            if (uniq_e[u] == e && uniq_cnt[u] < 4) { found = u; break; }
                                                        }
                                                        if (found == n_uniq) {
                                                            uniq_e[n_uniq] = e;
                                                            uniq_cnt[n_uniq] = 1;
                                                            uniq_in[n_uniq][0] = static_cast<std::uint8_t>(r);
                                                            uniq_out[n_uniq][0] = slot;
                                                            ++n_uniq;
                                                        } else {
                                                            const auto c = uniq_cnt[found]++;
                                                            uniq_in[found][c] = static_cast<std::uint8_t>(r);
                                                            uniq_out[found][c] = slot;
                                                        }
                                                    }
                                                }
                                                for (std::size_t u = 0; u < total_jobs; ++u) {
                                                    if (u < n_uniq) {
                                                        const auto& ent = tbl[uniq_e[u]];
                                                        for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                            if (ent.bits == bit_codes[bi]) {
                                                                xmx::XveMultiSwigluJob sj{};
                                                                sj.gate_weights = ent.gate;
                                                                sj.up_weights = ent.up;
                                                                sj.count = uniq_cnt[u];
                                                                for (std::uint8_t c = 0; c < uniq_cnt[u]; ++c) {
                                                                    sj.in_slot[c] = uniq_in[u][c];
                                                                    sj.out_slot[c] = uniq_out[u][c];
                                                                }
                                                                mjobs[bi][u] = sj;
                                                            } else {
                                                                mjobs[bi][u] = {};
                                                            }
                                                            if (ent.down_bits == bit_codes[bi]) {
                                                                xmx::XveMultiDownJob dj{};
                                                                dj.down_weights = ent.down;
                                                                dj.count = uniq_cnt[u];
                                                                for (std::uint8_t c = 0; c < uniq_cnt[u]; ++c) {
                                                                    dj.in_slot[c] = uniq_out[u][c];
                                                                    dj.out_slot[c] = uniq_out[u][c];
                                                                }
                                                                mdjobs[bi][u] = dj;
                                                            } else {
                                                                mdjobs[bi][u] = {};
                                                            }
                                                        }
                                                    } else {
                                                        for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                            mjobs[bi][u] = {};
                                                            mdjobs[bi][u] = {};
                                                        }
                                                    }
                                                }
                                            }
                                        });
                                });
                                sel = build_multi;
                            } else if (rows == 1) {
                                build_multi = lane.compute.submit([&](sycl::handler& h) {
                                    h.depends_on(sel);
                                    h.parallel_for(sycl::range<1>(routes), [=](sycl::id<1> idx_id) {
                                        const std::size_t s = idx_id[0];
                                        const std::uint32_t e = sel_ptr[0].id[s];
                                        const auto& ent = tbl[e];
                                        for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                            if (ent.bits == bit_codes[bi]) {
                                                xmx::XveMultiSwigluJob sj{};
                                                sj.gate_weights = ent.gate;
                                                sj.up_weights = ent.up;
                                                sj.count = 1;
                                                sj.in_slot[0] = 0;
                                                sj.out_slot[0] = static_cast<std::uint8_t>(s);
                                                mjobs[bi][s] = sj;
                                            } else {
                                                mjobs[bi][s] = {};
                                            }
                                            if (ent.down_bits == bit_codes[bi]) {
                                                xmx::XveMultiDownJob dj{};
                                                dj.down_weights = ent.down;
                                                dj.count = 1;
                                                dj.in_slot[0] = static_cast<std::uint8_t>(s);
                                                dj.out_slot[0] = static_cast<std::uint8_t>(s);
                                                mdjobs[bi][s] = dj;
                                            } else {
                                                mdjobs[bi][s] = {};
                                            }
                                        }
                                    });
                                });
                            } else {
                                build_multi = lane.compute.submit([&](sycl::handler& h) {
                                    h.depends_on(sel);
                                    h.single_task([=]() {
                                        std::uint32_t uniq_e[48];
                                        std::uint8_t uniq_cnt[48];
                                        std::uint8_t uniq_in[48][4];
                                        std::uint8_t uniq_out[48][4];
                                        std::size_t n_uniq = 0;
                                        for (std::size_t r = 0; r < rows; ++r) {
                                            for (std::size_t s = 0; s < routes; ++s) {
                                                const std::uint32_t e = sel_ptr[r].id[s];
                                                const std::uint8_t slot = static_cast<std::uint8_t>(r * routes + s);
                                                std::size_t found = n_uniq;
                                                for (std::size_t u = 0; u < n_uniq; ++u) {
                                                    if (uniq_e[u] == e && uniq_cnt[u] < 4) { found = u; break; }
                                                }
                                                if (found == n_uniq) {
                                                    uniq_e[n_uniq] = e;
                                                    uniq_cnt[n_uniq] = 1;
                                                    uniq_in[n_uniq][0] = static_cast<std::uint8_t>(r);
                                                    uniq_out[n_uniq][0] = slot;
                                                    ++n_uniq;
                                                } else {
                                                    const auto c = uniq_cnt[found]++;
                                                    uniq_in[found][c] = static_cast<std::uint8_t>(r);
                                                    uniq_out[found][c] = slot;
                                                }
                                            }
                                        }
                                        for (std::size_t u = 0; u < total_jobs; ++u) {
                                            if (u < n_uniq) {
                                                const auto& ent = tbl[uniq_e[u]];
                                                for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                    if (ent.bits == bit_codes[bi]) {
                                                        xmx::XveMultiSwigluJob sj{};
                                                        sj.gate_weights = ent.gate;
                                                        sj.up_weights = ent.up;
                                                        sj.count = uniq_cnt[u];
                                                        for (std::uint8_t c = 0; c < uniq_cnt[u]; ++c) {
                                                            sj.in_slot[c] = uniq_in[u][c];
                                                            sj.out_slot[c] = uniq_out[u][c];
                                                        }
                                                        mjobs[bi][u] = sj;
                                                    } else {
                                                        mjobs[bi][u] = {};
                                                    }
                                                    if (ent.down_bits == bit_codes[bi]) {
                                                        xmx::XveMultiDownJob dj{};
                                                        dj.down_weights = ent.down;
                                                        dj.count = uniq_cnt[u];
                                                        for (std::uint8_t c = 0; c < uniq_cnt[u]; ++c) {
                                                            dj.in_slot[c] = uniq_out[u][c];
                                                            dj.out_slot[c] = uniq_out[u][c];
                                                        }
                                                        mdjobs[bi][u] = dj;
                                                    } else {
                                                        mdjobs[bi][u] = {};
                                                    }
                                                }
                                            } else {
                                                for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                    mjobs[bi][u] = {};
                                                    mdjobs[bi][u] = {};
                                                }
                                            }
                                        }
                                    });
                                });
                            }
                            Events fe_list;
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                if (!(w.expert_bits_mask & bit_flags[bi])) continue;
                                auto fe = xmx::fused_swiglu_pc_dp4a_multi_dev(
                                    lane.compute, bit_list[bi], expert_intermediate, hidden,
                                    mjobs[bi], total_jobs, lane.pc_in_q, lane.pc_in_sc, mid_bf, {build_multi, f0}, i2_mode);
                                fe_list.push_back(fe);
                                if (cap_ptr) cap_ptr->ffn.swiglu.push_back(fe);
                            }
                            if (fuse_sh_mid_fwht) {
                                fe_list.push_back(sh_gu_fused_ev);
                            }
                            const std::size_t fwht_rows = total_jobs + (fuse_sh_mid_fwht ? rows : 0);
                            auto f1 = xmx::fwht_quantize_per_token(
                                lane.compute, fwht_rows, expert_intermediate, mid_bf,
                                lane.pc_mid_q, lane.pc_mid_sc, fe_list);
                            if (fuse_sh_mid_fwht) {
                                ffn_done.push_back(xmx::multiply_per_channel_dp4a_gemv(
                                    lane.compute, rows, hidden, shared_intermediate,
                                    lane.pc_mid_q + total_jobs * expert_intermediate,
                                    lane.pc_mid_sc + total_jobs,
                                    sh.down.packed, shared_out, {f1}, sh.down.bits));
                            }
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                if (!(w.down_bits_mask & bit_flags[bi])) continue;
                                auto de = xmx::multiply_indirect_pc_dp4a_multi_dev(
                                    lane.compute, bit_list[bi], hidden, expert_intermediate,
                                    mdjobs[bi], total_jobs, lane.pc_mid_q, lane.pc_mid_sc, exp_out, {f1}, i2_mode);
                                ffn_done.push_back(de);
                                if (cap_ptr) cap_ptr->ffn.down.push_back(de);
                            }
                            if (cap_ptr) cap_ptr->map.push_back(build_multi);
                        } else if (rows >= 2 && rows <= 4) {
                            // Deduplicate shared experts across MTP verify rows (2..4) on GPU so each unique
                            // expert weight is read from VRAM ONCE instead of up to `rows` times.
                            std::array<xmx::XveMultiSwigluJob*, 3> mjobs{};
                            std::array<xmx::XveMultiDownJob*, 3> mdjobs{};
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                mjobs[bi] = reinterpret_cast<xmx::XveMultiSwigluJob*>(fjobs[bi]);
                                mdjobs[bi] = reinterpret_cast<xmx::XveMultiDownJob*>(djobs[bi]);
                            }
                            auto build_multi = lane.compute.submit([&](sycl::handler& h) {
                                h.depends_on(sel);
                                h.single_task([=]() {
                                    std::uint32_t uniq_e[32];
                                    std::uint8_t uniq_cnt[32];
                                    std::uint8_t uniq_in[32][4];
                                    std::uint8_t uniq_out[32][4];
                                    std::size_t n_uniq = 0;
                                    for (std::size_t r = 0; r < rows; ++r) {
                                        for (std::size_t s = 0; s < routes; ++s) {
                                            const std::uint32_t e = sel_ptr[r].id[s];
                                            const std::uint8_t slot = static_cast<std::uint8_t>(r * routes + s);
                                            std::size_t found = n_uniq;
                                            for (std::size_t u = 0; u < n_uniq; ++u) {
                                                if (uniq_e[u] == e) { found = u; break; }
                                            }
                                            if (found == n_uniq) {
                                                uniq_e[n_uniq] = e;
                                                uniq_cnt[n_uniq] = 1;
                                                uniq_in[n_uniq][0] = static_cast<std::uint8_t>(r);
                                                uniq_out[n_uniq][0] = slot;
                                                ++n_uniq;
                                            } else if (uniq_cnt[found] < 4) {
                                                const auto c = uniq_cnt[found]++;
                                                uniq_in[found][c] = static_cast<std::uint8_t>(r);
                                                uniq_out[found][c] = slot;
                                            }
                                        }
                                    }
                                    for (std::size_t u = 0; u < total_jobs; ++u) {
                                        if (u < n_uniq) {
                                            const auto& ent = tbl[uniq_e[u]];
                                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                if (ent.bits == bit_codes[bi]) {
                                                    xmx::XveMultiSwigluJob sj{};
                                                    sj.gate_weights = ent.gate;
                                                    sj.up_weights = ent.up;
                                                    sj.count = uniq_cnt[u];
                                                    xmx::XveMultiDownJob dj{};
                                                    dj.down_weights = ent.down;
                                                    dj.count = uniq_cnt[u];
                                                    for (std::uint8_t c = 0; c < uniq_cnt[u]; ++c) {
                                                        sj.in_slot[c] = uniq_in[u][c];
                                                        sj.out_slot[c] = uniq_out[u][c];
                                                        dj.in_slot[c] = uniq_out[u][c];
                                                        dj.out_slot[c] = uniq_out[u][c];
                                                    }
                                                    mjobs[bi][u] = sj;
                                                    mdjobs[bi][u] = dj;
                                                } else {
                                                    mjobs[bi][u] = {};
                                                    mdjobs[bi][u] = {};
                                                }
                                            }
                                        } else {
                                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                                mjobs[bi][u] = {};
                                                mdjobs[bi][u] = {};
                                            }
                                        }
                                    }
                                });
                            });
                            Events fe_list;
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                auto fe = xmx::fused_swiglu_pc_xve_multi_dev(
                                    lane.compute, bit_list[bi], expert_intermediate, hidden,
                                    mjobs[bi], total_jobs, lane.norm_rot, mid_bf, {build_multi, f0});
                                fe_list.push_back(fe);
                                if (cap_ptr) cap_ptr->ffn.swiglu.push_back(fe);
                            }
                            auto f1 = xmx::fwht_bf16(lane.compute, total_jobs, expert_intermediate, mid_bf, mid_bf, fe_list);
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                auto de = xmx::multiply_indirect_pc_xve_multi_dev(
                                    lane.compute, bit_list[bi], hidden, expert_intermediate,
                                    mdjobs[bi], total_jobs, mid_bf, exp_out, {f1});
                                ffn_done.push_back(de);
                                if (cap_ptr) cap_ptr->ffn.down.push_back(de);
                            }
                            if (cap_ptr) cap_ptr->map.push_back(build_multi);
                        } else {
                            std::array<xmx::XveSwigluJob*, 3> xjobs{};
                            std::array<xmx::XveDownJob*, 3> xdjobs{};
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                xjobs[bi] = reinterpret_cast<xmx::XveSwigluJob*>(fjobs[bi]);
                                xdjobs[bi] = reinterpret_cast<xmx::XveDownJob*>(djobs[bi]);
                            }
                            auto build_xve = lane.compute.submit([&](sycl::handler& h) {
                                h.depends_on(sel);
                                h.parallel_for(sycl::range<1>(total_jobs), [=](sycl::id<1> idx_id) {
                                    const std::size_t idx = idx_id[0];
                                    const std::size_t r = idx / routes;
                                    const std::size_t s = idx % routes;
                                    const std::uint32_t e = sel_ptr[r].id[s];
                                    const auto& ent = tbl[e];
                                    for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                        if (ent.bits == bit_codes[bi]) {
                                            xjobs[bi][idx] = {ent.gate, ent.up, r, idx};
                                            xdjobs[bi][idx] = {ent.down, exp_out + idx * hidden, idx};
                                        } else {
                                            xjobs[bi][idx] = {nullptr, nullptr, 0, 0};
                                            xdjobs[bi][idx] = {nullptr, nullptr, 0};
                                        }
                                    }
                                });
                            });
                            Events fe_list;
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                auto fe = xmx::fused_swiglu_pc_xve_gemv_dev(
                                    lane.compute, bit_list[bi], rows, expert_intermediate, hidden,
                                    xjobs[bi], total_jobs, lane.norm_rot, mid_bf, {build_xve, f0});
                                fe_list.push_back(fe);
                                if (cap_ptr) cap_ptr->ffn.swiglu.push_back(fe);
                            }
                            auto f1 = xmx::fwht_bf16(lane.compute, total_jobs, expert_intermediate, mid_bf, mid_bf, fe_list);
                            for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                auto de = xmx::multiply_indirect_pc_xve_gemv_dev(
                                    lane.compute, bit_list[bi], rows, hidden, expert_intermediate,
                                    xdjobs[bi], total_jobs, mid_bf, {f1});
                                ffn_done.push_back(de);
                                if (cap_ptr) cap_ptr->ffn.down.push_back(de);
                            }
                            if (cap_ptr) cap_ptr->map.push_back(build_xve);
                        }
                    } else if (settings.xve_decode && rows == 1 && n_bits == 1 &&
                        w.expert_bits_mask == w.down_bits_mask &&
                        (bit_list[0] == xmx::Bits::i4 || bit_list[0] == xmx::Bits::i8)) {
                        auto* xjobs = reinterpret_cast<xmx::XveSwigluJob*>(fjobs[0]);
                        auto* xdjobs = reinterpret_cast<xmx::XveDownJob*>(djobs[0]);
                        auto build_xve = lane.compute.submit([&](sycl::handler& h) {
                            h.depends_on(sel);
                            h.parallel_for(sycl::range<1>(total_jobs), [=](sycl::id<1> idx_id) {
                                const std::size_t idx = idx_id[0];
                                const std::uint32_t e = sel_ptr[0].id[idx];
                                const auto& ent = tbl[e];
                                xjobs[idx] = {ent.gate, ent.up, 0, idx};
                                xdjobs[idx] = {ent.down, exp_out + idx * hidden, idx};
                            });
                        });
                        auto* mid_bf = reinterpret_cast<sycl::ext::oneapi::bfloat16*>(
                            lane.scratch[Lane::wave_cap].gate);
                        auto fe = xmx::fused_swiglu_xve_gemv_dev(
                            lane.compute, bit_list[0], 1, expert_intermediate, hidden,
                            xjobs, total_jobs, lane.norm, mid_bf, {build_xve, prep_m});
                        auto de = xmx::multiply_indirect_xve_gemv_dev(
                            lane.compute, bit_list[0], 1, hidden, expert_intermediate,
                            xdjobs, total_jobs, mid_bf, {fe});
                        ffn_done.push_back(de);
                        if (cap_ptr) {
                            cap_ptr->map.push_back(build_xve);
                            cap_ptr->ffn.swiglu.push_back(fe);
                            cap_ptr->ffn.down.push_back(de);
                        }
                    } else {
                        auto build_ev = lane.compute.submit([&](sycl::handler& h) {
                            h.depends_on(sel);
                            h.parallel_for(sycl::range<1>(total_jobs), [=](sycl::id<1> idx_id) {
                                const std::size_t idx = idx_id[0];
                                const std::size_t r = idx / routes;
                                const std::size_t s = idx % routes;
                                const std::uint32_t e = sel_ptr[r].id[s];
                                const auto& ent = tbl[e];
                                for (std::size_t bi = 0; bi < n_bits; ++bi) {
                                    if (ent.bits == bit_codes[bi]) {
                                        fjobs[bi][idx] = {ent.gate, ent.up, r, idx, 0.0f, 1};
                                        djobs[bi][idx] = {ent.down, exp_out + idx * hidden, idx, 1};
                                    } else {
                                        fjobs[bi][idx] = {nullptr, nullptr, 0, 0, 0.0f, 0};
                                        djobs[bi][idx] = {nullptr, nullptr, 0, 0};
                                    }
                                }
                            });
                        });
                        if (cap_ptr) {
                            ++cap_ptr->waves;
                            cap_ptr->buckets += n_bits;
                            cap_ptr->map.push_back(build_ev);
                        }
                        const auto shared_down_busy = lane.down_integer.busy;
                        for (std::size_t bi = 0; bi < n_bits; ++bi) {
                            lane.down_integer.busy = shared_down_busy;
                            auto fe = xmx::fused_swiglu_quant_indirect_dev(
                                lane.compute, bit_list[bi], 1, expert_intermediate, hidden,
                                fjobs[bi], total_jobs, lane.integer, lane.down_integer, true, {build_ev});
                            auto de = xmx::multiply_indirect_prepared_dev(
                                lane.compute, bit_list[bi], 1, hidden, expert_intermediate,
                                djobs[bi], total_jobs, lane.down_integer, {fe}, lane.dot);
                            ffn_done.push_back(de);
                            if (cap_ptr) {
                                cap_ptr->ffn.swiglu.push_back(fe);
                                cap_ptr->ffn.down.push_back(de);
                            }
                        }
                    }
                    if (prof) pb.moe.cpu_submit_ms += elapsed_ms(t_sub0);
                } else if (gpu_prefill_moe) {
                    if (prof) {
                        sel.wait_and_throw();
                        const auto now = Clock::now();
                        pb.router_ms += std::chrono::duration<double, std::milli>(now - t0).count();
                        t0 = now;
                    }
                    const auto t_sub0 = prof ? Clock::now() : Clock::time_point{};
                    const std::size_t total_routes = rows * routes;
                    stats.routed_experts += total_routes;
                    stats.hot_hits += total_routes;
                    const std::size_t max_tiles = expert_count + (total_routes + 63u) / 64u;
                    const std::size_t jslot = lane.job_next++ % Lane::job_slots;
                    const std::size_t rslot = lane.route_next++ % Lane::route_slots;
                    cmap_slot = lane.combine_map_next++ % Lane::route_slots;
                    zero_scatter = true;

                    auto* base_jd = lane.pc_jobs_dev + jslot * 3 * lane.pc_job_cap;
                    auto* sjd = reinterpret_cast<xmx::PcSwigluDpasJob*>(base_jd);
                    xmx::PcDpasJob* djd = base_jd + 2 * lane.pc_job_cap;
                    std::uint16_t* tok_dev = lane.pc_tok_dev + rslot * lane.pc_pool_stride;
                    r2p_dev = lane.scatter_dst_dev + cmap_slot * lane.scatter_dst_stride;

                    auto* gate_bf_base = reinterpret_cast<xmx::Activation*>(lane.pc_gate);
                    auto* pool_bf_base = reinterpret_cast<xmx::Activation*>(lane.expert_partial_pool);
                    const Selection* sel_ptr = lane.selection;
                    const GpuExpertEntry* tbl = w.gpu_experts_dev;
                    std::uint32_t* cursor_dev = lane.gpu_exp_cursor;

                    Events plan_deps{sel};
                    if (lane.job_next > Lane::job_slots) plan_deps.push_back(lane.job_ready[jslot]);
                    if (lane.route_next > Lane::route_slots) plan_deps.push_back(lane.route_ready[rslot]);
                    if (lane.combine_map_next > Lane::route_slots) plan_deps.push_back(lane.combine_map_ready[cmap_slot]);

                    auto plan_ev = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on(plan_deps);
                        sycl::local_accessor<std::uint32_t, 1> cnt(expert_count, h);
                        sycl::local_accessor<std::uint32_t, 1> off(expert_count, h);
                        sycl::local_accessor<std::uint32_t, 1> toff(expert_count + 1, h);
                        h.parallel_for(
                            sycl::nd_range<1>(expert_count, expert_count),
                            [=](sycl::nd_item<1> item) {
                                const std::size_t e = item.get_local_id(0);
                                cnt[e] = 0u;
                                sycl::group_barrier(item.get_group());
                                for (std::size_t i = e; i < total_routes; i += expert_count) {
                                    const std::uint32_t exp = sel_ptr[i / routes].id[i % routes];
                                    if (exp < expert_count) {
                                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                            sycl::memory_scope::work_group,
                                            sycl::access::address_space::local_space>(cnt[exp]).fetch_add(1u);
                                    }
                                }
                                sycl::group_barrier(item.get_group());
                                if (e == 0u) {
                                    std::uint32_t cur_off = 0u, cur_t = 0u;
                                    for (std::size_t k = 0; k < expert_count; ++k) {
                                        off[k] = cur_off;
                                        toff[k] = cur_t;
                                        cur_off += cnt[k];
                                        cur_t += (cnt[k] + 63u) / 64u;
                                    }
                                    toff[expert_count] = cur_t;
                                }
                                sycl::group_barrier(item.get_group());
                                cursor_dev[e] = off[e];
                                const std::uint32_t c_e = cnt[e];
                                const std::uint32_t o_e = off[e];
                                const std::uint32_t t0 = toff[e];
                                const std::uint32_t nt = toff[e + 1] - t0;
                                const auto& ent = tbl[e];
                                for (std::uint32_t t = 0; t < nt; ++t) {
                                    const std::size_t r_off = static_cast<std::size_t>(o_e + t * 64u);
                                    const std::size_t live = (c_e - t * 64u < 64u) ? static_cast<std::size_t>(c_e - t * 64u) : 64u;
                                    sjd[t0 + t] = {ent.gate, ent.up,
                                                   reinterpret_cast<float*>(gate_bf_base + r_off * expert_intermediate),
                                                   r_off, live};
                                    djd[t0 + t] = {ent.down,
                                                   reinterpret_cast<float*>(pool_bf_base + r_off * hidden),
                                                   r_off, live};
                                }
                                const std::size_t total_t = toff[expert_count];
                                for (std::size_t tid = total_t + e; tid < max_tiles; tid += expert_count) {
                                    sjd[tid] = {nullptr, nullptr, nullptr, 0, 0};
                                    djd[tid] = {nullptr, nullptr, 0, 0};
                                }
                            });
                    });

                    const std::size_t sc_wgs = (total_routes + expert_count - 1u) / expert_count;
                    auto scatter_idx_ev = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on(plan_ev);
                        sycl::local_accessor<std::uint32_t, 1> wg_cnt(expert_count, h);
                        sycl::local_accessor<std::uint32_t, 1> wg_base(expert_count, h);
                        h.parallel_for(
                            sycl::nd_range<1>(sc_wgs * expert_count, expert_count),
                            [=](sycl::nd_item<1> item) {
                                const std::size_t lid = item.get_local_id(0);
                                const std::size_t i = item.get_global_id(0);
                                wg_cnt[lid] = 0u;
                                sycl::group_barrier(item.get_group());
                                std::uint32_t exp = expert_count;
                                std::uint32_t loc_off = 0u;
                                std::size_t tok = 0u;
                                if (i < total_routes) {
                                    tok = i / routes;
                                    exp = sel_ptr[tok].id[i % routes];
                                    if (exp < expert_count) {
                                        loc_off = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                            sycl::memory_scope::work_group,
                                            sycl::access::address_space::local_space>(wg_cnt[exp]).fetch_add(1u);
                                    }
                                }
                                sycl::group_barrier(item.get_group());
                                const std::uint32_t c_w = wg_cnt[lid];
                                if (c_w > 0u) {
                                    wg_base[lid] = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                        sycl::memory_scope::device,
                                        sycl::access::address_space::global_space>(cursor_dev[lid]).fetch_add(c_w);
                                }
                                sycl::group_barrier(item.get_group());
                                if (i < total_routes && exp < expert_count) {
                                    const std::uint32_t pos = wg_base[exp] + loc_off;
                                    tok_dev[pos] = static_cast<std::uint16_t>(tok);
                                    r2p_dev[i] = static_cast<std::uint16_t>(pos);
                                }
                            });
                    });

                    Events g_deps = q_saved;
                    g_deps.push_back(scatter_idx_ev);
                    const std::int8_t* src_q = lane.pc_in_q;
                    const float* src_sc = lane.pc_in_sc;
                    std::int8_t* dst_q = lane.pc_gather_q;
                    float* dst_sc = lane.pc_gather_sc;
                    constexpr std::size_t vec_q = 16;
                    auto gather_ev = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on(g_deps);
                        h.parallel_for(
                            sycl::nd_range<2>({total_routes, hidden / vec_q}, {1, 64}),
                            [=](sycl::nd_item<2> idx) {
                                const std::size_t p = idx.get_global_id(0);
                                const std::size_t v = idx.get_global_id(1);
                                const std::size_t tok = tok_dev[p];
                                *reinterpret_cast<sycl::vec<std::uint32_t, 4>*>(dst_q + p * hidden + v * vec_q) =
                                    *reinterpret_cast<const sycl::vec<std::uint32_t, 4>*>(src_q + tok * hidden + v * vec_q);
                                if (v == 0) dst_sc[p] = src_sc[tok];
                            });
                    });

                    auto ge = xmx::fused_swiglu_indirect_pc_dpas_dev(
                        lane.compute, xmx::Bits::i4, 64u, expert_intermediate, hidden,
                        sjd, max_tiles, lane.pc_gather_q, lane.pc_gather_sc, {gather_ev}, true);
                    auto sw_ev = xmx::fwht_quantize_per_token(
                        lane.compute, total_routes, expert_intermediate,
                        gate_bf_base, lane.pc_mid_q, lane.pc_mid_sc, {ge});
                    if (!settings.capture_calibration.empty() && rows > 4) {
                        const std::size_t cap_rows = std::min<std::size_t>(total_routes, 512u);
                        capture_pc(lane.compute, "l." + std::to_string(l) + ".d",
                                   lane.pc_mid_q, lane.pc_mid_sc, cap_rows, expert_intermediate, sw_ev);
                    }
                    auto de = xmx::multiply_indirect_per_channel_dpas_dev(
                        lane.compute, xmx::Bits::i4, 64u, hidden, expert_intermediate,
                        djd, max_tiles, lane.pc_mid_q, lane.pc_mid_sc, {sw_ev}, true);

                    lane.job_ready[jslot] = de;
                    lane.route_ready[rslot] = de;
                    ffn_done.push_back(de);
                    if (cap_ptr) {
                        ++cap_ptr->waves;
                        ++cap_ptr->buckets;
                        cap_ptr->map.push_back(plan_ev);
                        cap_ptr->map.push_back(scatter_idx_ev);
                        cap_ptr->gather.push_back(gather_ev);
                        cap_ptr->ffn.swiglu.push_back(ge);
                        cap_ptr->ffn.prep.push_back(sw_ev);
                        cap_ptr->ffn.down.push_back(de);
                    }
                    if (prof) pb.moe.cpu_submit_ms += elapsed_ms(t_sub0);
                } else {
                pick_ev->wait_and_throw();
                if (prof) {
                    const auto now = Clock::now();
                    pb.router_ms += std::chrono::duration<double, std::milli>(now - t0).count();
                    t0 = now;
                }

                const auto t_route0 = prof ? Clock::now() : Clock::time_point{};
                auto& groups = lane.route_groups;
                auto& active = lane.active_experts;
                active.clear();
                for (std::size_t t = 0; t < rows; ++t) {
                    for (std::size_t slot = 0; slot < routes; ++slot) {
                        const auto e = lane.host_pick[t].id[slot];
                        if (e >= expert_count || !std::isfinite(lane.host_pick[t].weight[slot])) {
                            std::cerr << "[NaN-diag] layer=" << l << " qsa=" << qsa_layer(l)
                                      << " rows=" << rows << " tok=" << t << " slot=" << slot
                                      << " e=" << e << " w=" << lane.host_pick[t].weight[slot] << '\n';
                            throw std::runtime_error("Qwen4 router produced invalid expert selection");
                        }
                        auto& task = groups[e];
                        if (!task.count) active.push_back(e);
                        if (!task.add(t, slot)) throw std::runtime_error("duplicate Qwen4 expert route");
                        task.expert = e;
                        ++stats.routed_experts;
                        if (w.hot[e]) ++stats.hot_hits;
                    }
                }
                if (prof) pb.moe.cpu_route_ms += elapsed_ms(t_route0);

                // Group active experts across the prefill batch (hot first, then cold) into XMX DPAS waves.
                const auto t_sub0 = prof ? Clock::now() : Clock::time_point{};
                const bool all_hot = std::all_of(active.begin(), active.end(), [&](auto e) { return w.hot[e]; });
                zero_scatter = (rows > 2) && all_hot && (lane.dot == xmx::Dot::subbyte) &&
                    lane.fused_jobs_dev && lane.expert_partial_pool && lane.scatter_dst_dev && lane.scatter_dst_host;
                std::uint16_t* r2p_host = nullptr;
                std::uint32_t layer_pool_cursor = 0;
                if (zero_scatter) {
                    cmap_slot = lane.combine_map_next++ % Lane::route_slots;
                    if (lane.combine_map_next > Lane::route_slots) {
                        lane.combine_map_ready[cmap_slot].wait_and_throw();
                    }
                    r2p_host = lane.scatter_dst_host + cmap_slot * lane.scatter_dst_stride;
                    r2p_dev = lane.scatter_dst_dev + cmap_slot * lane.scatter_dst_stride;
                }
                Events reused;
                auto& ring = lane.route_ring;
                const bool use_cpu_cold = cpu_cold && (rows <= cpu_cold_max_rows) && !all_hot &&
                    lane.cpu_cold_in && lane.cpu_cold_out;
                const bool use_cpu_prefill = !use_cpu_cold && expert_hadamard && cpu_cold &&
                    (rows > cpu_cold_max_rows) && (cpu_cold_max_rows >= 2) && !all_hot &&
                    lane.cpu_prefill_q && lane.cpu_prefill_out && (lane.cpu_prefill_out_cap > 0) &&
                    lane.expert_partial_pool && !q_saved.empty();
                std::array<bool, expert_count> cpu_prefill_exp{};
                std::vector<std::uint32_t> cpu_prefill_list;
                sycl::event cpu_in_ev;
                Events cpu_pf_in_evs;
                if (use_cpu_cold) {
                    // Start tiny D2H copy of lane.x [rows, hidden] (8-24 KB) while GPU runs Hot + Shared experts.
                    cpu_in_ev = lane.copy.memcpy(lane.cpu_cold_in, lane.x, rows * hidden * sizeof(float), {prep_m});
                } else if (use_cpu_prefill) {
                    std::vector<std::uint32_t> cold_exps;
                    cold_exps.reserve(active.size());
                    for (auto e : active) {
                        if (!w.hot[e]) cold_exps.push_back(e);
                    }
                    std::sort(cold_exps.begin(), cold_exps.end(), [&](std::uint32_t a, std::uint32_t b) {
                        return groups[a].count < groups[b].count;
                    });
                    const std::size_t max_cpu_exps = (cold_exps.size() * 40u) / 100u;
                    std::size_t cpu_tok_sum = 0;
                    for (auto e : cold_exps) {
                        const std::size_t cnt = groups[e].count;
                        if (cnt == 0 || cnt > 48u) break;
                        if (cpu_prefill_list.size() >= max_cpu_exps) break;
                        if (cpu_tok_sum + cnt > lane.cpu_prefill_out_cap) break;
                        cpu_prefill_exp[e] = true;
                        cpu_prefill_list.push_back(e);
                        cpu_tok_sum += cnt;
                    }
                    if (!cpu_prefill_list.empty()) {
                        cpu_pf_in_evs.push_back(lane.copy.memcpy(
                            lane.cpu_prefill_q, lane.pc_in_q, rows * hidden * sizeof(std::int8_t), q_saved));
                        cpu_pf_in_evs.push_back(lane.copy.memcpy(
                            lane.cpu_prefill_sc, lane.pc_in_sc, rows * sizeof(float), q_saved));
                    }
                }
                for (const bool hot : {true, false}) {
                    if (!hot && use_cpu_cold) continue;
                    ring.clear();
                    for (auto e : active) {
                        if (w.hot[e] == hot) {
                            if (!hot && cpu_prefill_exp[e]) continue;
                            ring.push_back(&groups[e]);
                        }
                    }
                    if (settings.ragged_experts && rows > 1) {
                        std::stable_sort(ring.begin(), ring.end(), [&](const auto* a_t, const auto* b_t) {
                            const auto ba = m.experts[a_t->expert][0]->bits;
                            const auto bb = m.experts[b_t->expert][0]->bits;
                            if (ba != bb) return ba < bb;
                            const auto da = m.experts[a_t->expert][2]->bits;
                            const auto db = m.experts[b_t->expert][2]->bits;
                            if (da != db) return da < db;
                            return expert_row_tile(a_t->count) < expert_row_tile(b_t->count);
                        });
                    }
                    const std::size_t wcap = (expert_hadamard && hot) ? Lane::pc_wave_cap
                        : (rows > 2 && hot && lane.dot == xmx::Dot::subbyte &&
                           lane.fused_jobs_dev && lane.expert_partial_pool)
                        ? Lane::prefill_wave_cap : Lane::wave_cap;
                    for (std::size_t i = 0; i < ring.size(); i += wcap) {
                        auto wave = std::span(ring).subspan(i, std::min(wcap, ring.size() - i));
                        reused = {route_wave(wave, hot, l, lane, rows, prep_m, reused, q_saved, cap_ptr,
                                             zero_scatter ? &layer_pool_cursor : nullptr, r2p_host)};
                    }
                }
                if (use_cpu_cold) {
                    const std::size_t cslot = lane.cpu_cold_slot++ & 1u;
                    for (auto& ev : lane.cpu_cold_out_ready[cslot]) ev.wait_and_throw();
                    lane.cpu_cold_out_ready[cslot].clear();
                    float* out_base = lane.cpu_cold_out + cslot * (8 * routes * hidden);
                    cpu_in_ev.wait_and_throw();
                    std::vector<CpuColdJob> cjobs;
                    std::vector<std::size_t> cdst_entries;
                    cjobs.reserve(rows * routes);
                    cdst_entries.reserve(rows * routes);
                    for (auto e : active) {
                        if (w.hot[e]) continue;
                        const auto& refs = m.experts[e];
                        const auto& ptrs = w.experts[e];
                        groups[e].visit(rows, [&](std::size_t, std::size_t tok, std::size_t rslot) {
                            const std::size_t idx = cjobs.size();
                            cjobs.push_back({
                                static_cast<const std::uint32_t*>(ptrs[0]),
                                static_cast<const std::uint32_t*>(ptrs[1]),
                                static_cast<const std::uint32_t*>(ptrs[2]),
                                static_cast<std::uint8_t>(refs[0]->bits),
                                static_cast<std::uint8_t>(refs[1]->bits),
                                static_cast<std::uint8_t>(refs[2]->bits),
                                lane.cpu_cold_in + tok * hidden,
                                out_base + idx * hidden,
                                expert_hadamard,
                            });
                            cdst_entries.push_back(tok * routes + rslot);
                        });
                    }
                    cpu_cold->run_batch(cjobs, hidden, expert_intermediate);
                    for (std::size_t i = 0; i < cjobs.size(); ++i) {
                        auto cp_ev = lane.copy.memcpy(
                            lane.expert_out + cdst_entries[i] * hidden,
                            out_base + i * hidden,
                            hidden * sizeof(float));
                        lane.cpu_cold_out_ready[cslot].push_back(cp_ev);
                        ffn_done.push_back(cp_ev);
                    }
                } else if (!cpu_prefill_list.empty()) {
                    const std::size_t pslot = lane.cpu_prefill_slot++ & 1u;
                    if (lane.cpu_prefill_slot > 2) lane.cpu_prefill_out_ready[pslot].wait_and_throw();
                    float* out_base = lane.cpu_prefill_out + pslot * lane.cpu_prefill_out_cap * hidden;
                    std::uint16_t* dst_host = lane.cpu_prefill_dst_host + pslot * lane.cpu_prefill_out_cap;
                    std::uint16_t* dst_dev = lane.cpu_prefill_dst_dev + pslot * lane.cpu_prefill_out_cap;
                    for (auto& ev : cpu_pf_in_evs) ev.wait_and_throw();

                    std::vector<std::uint16_t> tok_buf;
                    tok_buf.reserve(lane.cpu_prefill_out_cap);
                    std::vector<CpuColdPrefillJob> pjobs;
                    pjobs.reserve(cpu_prefill_list.size());
                    std::size_t out_cursor = 0;
                    for (auto e : cpu_prefill_list) {
                        const auto& refs = m.experts[e];
                        const auto& ptrs = w.experts[e];
                        const std::size_t start = tok_buf.size();
                        groups[e].visit(rows, [&](std::size_t, std::size_t tok, std::size_t rslot) {
                            tok_buf.push_back(static_cast<std::uint16_t>(tok));
                            dst_host[out_cursor++] = static_cast<std::uint16_t>(tok * routes + rslot);
                        });
                        const std::size_t cnt = tok_buf.size() - start;
                        pjobs.push_back({
                            static_cast<const std::uint32_t*>(ptrs[0]),
                            static_cast<const std::uint32_t*>(ptrs[1]),
                            static_cast<const std::uint32_t*>(ptrs[2]),
                            static_cast<std::uint8_t>(refs[0]->bits),
                            static_cast<std::uint8_t>(refs[1]->bits),
                            static_cast<std::uint8_t>(refs[2]->bits),
                            tok_buf.data() + start,
                            cnt,
                            out_base + start * hidden,
                        });
                    }
                    // Runs in parallel on CPU 8 threads while GPU processes Hot + Heavy Cold experts!
                    cpu_cold->run_prefill_batch(pjobs, lane.cpu_prefill_q, lane.cpu_prefill_sc,
                                                rows, hidden, expert_intermediate);
                    // Wait for GPU waves to finish using expert_partial_pool, then bulk H2D + 1-kernel scatter.
                    auto h2d_out = lane.copy.memcpy(lane.expert_partial_pool, out_base,
                                                    out_cursor * hidden * sizeof(float), reused);
                    auto h2d_dst = lane.copy.memcpy(dst_dev, dst_host,
                                                    out_cursor * sizeof(std::uint16_t), reused);
                    const float* src_pool = lane.expert_partial_pool;
                    float* exp_dst = lane.expert_out;
                    const std::uint16_t* map_dev = dst_dev;
                    const std::size_t n_entries = out_cursor;
                    auto sc_ev = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on({h2d_out, h2d_dst});
                        h.parallel_for(sycl::range<2>(n_entries, hidden / 4), [=](sycl::id<2> idx_id) {
                            const std::size_t i = idx_id[0];
                            const std::size_t c4 = idx_id[1];
                            const std::size_t dst_slot = map_dev[i];
                            const auto* s4 = reinterpret_cast<const sycl::float4*>(src_pool + i * hidden);
                            auto* d4 = reinterpret_cast<sycl::float4*>(exp_dst + dst_slot * hidden);
                            d4[c4] = s4[c4];
                        });
                    });
                    lane.cpu_prefill_out_ready[pslot] = sc_ev;
                    ffn_done.push_back(sc_ev);
                }
                for (auto e : active) {
                    groups[e].count = 0;
                    groups[e].present.fill(0);
                    groups[e].slots.fill(0);
                }
                ffn_done.insert(ffn_done.end(), reused.begin(), reused.end());
                if (zero_scatter) {
                    auto r2p_ev = lane.compute.memcpy(r2p_dev, r2p_host, rows * routes * sizeof(std::uint16_t));
                    if (cap_ptr) cap_ptr->map.push_back(r2p_ev);
                    ffn_done.push_back(r2p_ev);
                }
                if (prof) pb.moe.cpu_submit_ms += elapsed_ms(t_sub0);
                }

                sycl::event comb;
                if (fused_down_comb) {
                    comb = fused_comb_ev;
                } else {
                    ffn_done.push_back(sg_dot);
                    comb = (zero_scatter && expert_hadamard)
                        ? combine_experts(lane.compute, rows, hidden, lane.selection,
                                          reinterpret_cast<const xmx::Activation*>(lane.expert_partial_pool),
                                          shared_out, lane.shared_gate, lane.branch_out, ffn_done, r2p_dev)
                        : combine_experts(lane.compute, rows, hidden, lane.selection,
                                          zero_scatter ? lane.expert_partial_pool : lane.expert_out,
                                          shared_out, lane.shared_gate, lane.branch_out, ffn_done, r2p_dev);
                    if (cap_ptr) cap_ptr->combine.push_back(comb);
                }
                if (gpu_decode_moe) lane.down_integer.busy = comb;
                if (zero_scatter) lane.combine_map_ready[cmap_slot] = comb;
                const bool defer_post = (l + 1 < end) && (l + 1 != ple_layer) &&
                                        !(settings.trace_mtp && rows <= 2 && !trace_dumped_first_decode);
                if (defer_post) {
                    deps = {comb};
                    pending_post = true;
                } else if (streams_in_bf16) {
                    const auto total_el = rows * hc_width;
                    const xmx::Activation* s_bf = lane.hc_bf;
                    float* s_fp = lane.streams;
                    const float* b_out = lane.branch_out;
                    const float* b_sc = lane.branch_scale;
                    auto pm = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on(comb);
                        h.parallel_for(sycl::range<1>(total_el), [=](sycl::id<1> idx_id) {
                            const std::size_t i = idx_id[0];
                            const std::size_t row = i / hc_width;
                            const std::size_t rem = i % hc_width;
                            const std::size_t s = rem / hidden;
                            const std::size_t col = rem % hidden;
                            s_fp[i] = sycl::fma(b_sc[row * hc_streams + s], b_out[row * hidden + col],
                                                static_cast<float>(s_bf[i]));
                        });
                    });
                    if (cap_ptr) cap_ptr->combine.push_back(pm);
                    deps = {pm};
                    pending_post = false;
                    streams_in_bf16 = false;
                } else {
                    auto pm = hc_post_mix(lane.compute, rows, lane.streams, lane.branch_out,
                                          lane.branch_scale, {comb});
                    if (cap_ptr) cap_ptr->combine.push_back(pm);
                    deps = {pm};
                    pending_post = false;
                }
                mark(deps, pb.moe_ms, t0);
                if (prof) {
                    std::uint64_t min_start = std::numeric_limits<std::uint64_t>::max();
                    std::uint64_t max_end = 0;
                    auto sum_ev = [&](const Events& evs) -> double {
                        double ms = 0.0;
                        for (const auto& ev : evs) {
                            const auto s = ev.get_profiling_info<sycl::info::event_profiling::command_start>();
                            const auto e = ev.get_profiling_info<sycl::info::event_profiling::command_end>();
                            if (s < min_start) min_start = s;
                            if (e > max_end) max_end = e;
                            if (e >= s) ms += static_cast<double>(e - s) * 1e-6;
                        }
                        return ms;
                    };
                    pb.moe.gpu_map_ms += sum_ev(moe_cap.map);
                    pb.moe.gpu_gather_ms += sum_ev(moe_cap.gather);
                    pb.moe.gpu_prep_ms += sum_ev(moe_cap.ffn.prep);
                    pb.moe.gpu_swiglu_ms += sum_ev(moe_cap.ffn.swiglu);
                    pb.moe.gpu_down_ms += sum_ev(moe_cap.ffn.down);
                    pb.moe.gpu_scatter_ms += sum_ev(moe_cap.scatter);
                    pb.moe.gpu_combine_ms += sum_ev(moe_cap.combine);
                    if (max_end >= min_start) {
                        pb.moe.gpu_span_ms += static_cast<double>(max_end - min_start) * 1e-6;
                    }
                    pb.moe.waves += moe_cap.waves;
                    pb.moe.buckets += moe_cap.buckets;
                    pb.moe.swiglu_k += moe_cap.ffn.swiglu.size();
                    pb.moe.down_k += moe_cap.ffn.down.size();
                    t0 = Clock::now();
                }
                if (settings.trace_mtp && rows <= 2 && !trace_dumped_first_decode) {
                    std::vector<float> row0(hc_width);
                    lane.copy.memcpy(row0.data(), lane.streams, hc_width * sizeof(float), deps).wait_and_throw();
                    double l2 = 0.0, s = 0.0;
                    for (float v : row0) { l2 += double(v) * double(v); s += double(v); }
                    std::cerr << "[layer] rows=" << rows << " l=" << l
                              << " l2=" << std::sqrt(l2) << " sum=" << s << " v0=" << row0[0]
                              << " exp0=";
                    for (std::size_t r = 0; r < routes; ++r) {
                        std::cerr << (r ? "," : "") << lane.host_pick[0].id[r];
                    }
                    std::cerr << "\n";
                }
                if (rec_seg == 0 || (rec_seg >= 0 && l + 1 == end)) {
                    deps = {finish_rec()};
                }
            }

            if (d + 1 < lanes.size()) {
                auto& next = *lanes[d + 1];
                const auto [out_h, in_h] = boundary[d];
                if (settings.boundary_bf16 && rows >= 16) {
                    const std::size_t count = rows * hc_width;
                    const std::size_t bf_bytes = count * sizeof(xmx::Activation);
                    const float* src_fp = lane.streams;
                    xmx::Activation* src_bf = lane.hc_bf;
                    auto pack_ev = lane.compute.submit([&](sycl::handler& h) {
                        h.depends_on(deps);
                        h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
                            src_bf[i] = xmx::Activation(src_fp[i]);
                        });
                    });
                    sycl::event xfer_ev;
                    if (!out_h) {
                        pack_ev.wait_and_throw();
                        xfer_ev = next.copy.memcpy(next.hc_bf, lane.hc_bf, bf_bytes);
                        stats.boundary_bytes += bf_bytes;
                    } else {
                        lane.copy.memcpy(out_h, lane.hc_bf, bf_bytes, pack_ev).wait_and_throw();
                        std::memcpy(in_h, out_h, bf_bytes);
                        xfer_ev = next.copy.memcpy(next.hc_bf, in_h, bf_bytes);
                        stats.boundary_bytes += 2 * bf_bytes;
                    }
                    const xmx::Activation* dst_bf = next.hc_bf;
                    float* dst_fp = next.streams;
                    auto unpack_ev = next.compute.submit([&](sycl::handler& h) {
                        h.depends_on(xfer_ev);
                        h.parallel_for(sycl::range<1>(count), [=](sycl::id<1> i) {
                            dst_fp[i] = static_cast<float>(dst_bf[i]);
                        });
                    });
                    deps = {unpack_ev};
                } else {
                    const auto act_bytes = rows * hc_width * sizeof(float);
                    if (!out_h) {
                        deps.front().wait_and_throw();
                        deps = {next.copy.memcpy(next.streams, lane.streams, act_bytes)};
                        stats.boundary_bytes += act_bytes;
                    } else {
                        lane.copy.memcpy(out_h, lane.streams, act_bytes, deps).wait_and_throw();
                        std::memcpy(in_h, out_h, act_bytes);
                        deps = {next.copy.memcpy(next.streams, in_h, act_bytes)};
                        stats.boundary_bytes += 2 * act_bytes;
                    }
                }
                mark(deps, pb.boundary_ms, t0);
            }
        }

        // Preserve final target streams for MTP draft prediction / prefill priming
        auto& last = *lanes.back();
        if (mtp && mtp->active()) {
            Events cp_deps = deps;
            if (mtp_step_ready) cp_deps.push_back(*mtp_step_ready);
            auto cp = last.copy.memcpy(mtp_prefill_streams, last.streams,
                                       rows * hc_width * sizeof(float), cp_deps);
            deps = {cp};
        }

        if (settings.trace_mtp && rows <= 2 && !trace_dumped_first_decode) {
            trace_dumped_first_decode = true;
        }
        positions[sequence] += rows;
        if (!logits_rows) {
            deps.front().wait_and_throw();
            return {};
        }

        auto hc_f_delta = run_hc_lowrank(last, rows, hc_final_norm_w, hc_final_down_p, hc_final_up_p, deps);
        auto collapsed = hc_final_collapse(last.compute, rows, last.hc_fp, last.hc_delta, last.x, {hc_f_delta});
        const float* tail_x = last.x + (rows - logits_rows) * hidden;
        const bool head_quant = last.dot != xmx::Dot::bf16;
        const bool head_xve = head_quant && (logits_rows <= 6) &&
                              (lm_head.bits == xmx::Bits::i4 || lm_head.bits == xmx::Bits::i8);
        sycl::event head_in_ready;
        if (rms) {
            head_in_ready = rmsnorm_and_quantize(last.compute, hidden, tail_x, rms, last.fp_norm, last.norm,
                                                 (head_quant && !head_xve) ? &last.integer : nullptr, logits_rows, {collapsed});
        } else {
            auto bf = cast_fp32_to_bf16(last.compute, tail_x, last.norm, logits_rows * hidden, {collapsed});
            head_in_ready = (head_quant && !head_xve)
                ? xmx::prepare_integer(last.compute, logits_rows, hidden, last.norm, last.integer, {bf})
                : bf;
        }
        if (out_argmax && head_xve) {
            float* scratch_vals = last.logits;
            auto* scratch_ids = reinterpret_cast<std::uint32_t*>(last.logits + 6 * 4096);
            auto am = xmx::multiply_xve_gemv_argmax(last.compute, lm_head.bits, logits_rows, vocab, hidden,
                                                    last.norm, lm_head.packed, last.argmax_ids,
                                                    scratch_vals, scratch_ids, {head_in_ready});
            last.copy.memcpy(last.argmax_host, last.argmax_ids, logits_rows * sizeof(std::uint32_t), am).wait_and_throw();
            out_argmax->assign(last.argmax_host, last.argmax_host + logits_rows);
            if (prof) pb.lm_head_ms += elapsed_ms(t0);
            return {};
        }
        auto h = head_xve
            ? xmx::multiply_xve_gemv(last.compute, lm_head.bits, logits_rows, vocab, hidden,
                                     last.norm, lm_head.packed, last.logits, {head_in_ready})
            : (head_quant
                ? xmx::multiply_prepared(last.compute, lm_head.bits, 1, logits_rows, vocab, hidden,
                                         lm_head.packed, last.logits, logits_rows * vocab, {head_in_ready},
                                         last.dot, last.integer)
                : xmx::multiply(last.compute, lm_head.bits, logits_rows, vocab, hidden,
                                last.norm, lm_head.packed, last.logits, {head_in_ready}, xmx::Dot::bf16, nullptr));
        if (head_quant && !head_xve) last.integer.busy = h;
        if (out_argmax) {
            auto am = argmax_rows(last.compute, logits_rows, vocab, last.logits, last.argmax_ids, {h});
            last.copy.memcpy(last.argmax_host, last.argmax_ids, logits_rows * sizeof(std::uint32_t), am).wait_and_throw();
            out_argmax->assign(last.argmax_host, last.argmax_host + logits_rows);
            if (prof) pb.lm_head_ms += elapsed_ms(t0);
            return {};
        }
        if (filter_margin >= 0.0f) {
            // 2-stage multi-WG GPU threshold filter (16 WGs/row = 64-96 WGs) using unused last.expert_out as scratch
            constexpr std::size_t wg_sz = 256;
            constexpr std::size_t parts = 16;
            const float* lg_dev = last.logits;
            auto* cand_out = last.cand_host;
            auto* cnt_out = last.cand_cnt_host;
            auto* best_out = last.argmax_host;
            float* part_max = last.expert_out;
            auto* part_id = reinterpret_cast<std::uint32_t*>(last.expert_out + 256);
            auto* dev_cnt = reinterpret_cast<std::uint32_t*>(last.expert_out + 512);
            const std::size_t v_size = vocab;
            const std::size_t slice = (v_size + parts - 1) / parts;
            const std::size_t cap = Lane::filter_cap;
            const float margin = filter_margin;

            auto s1 = last.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(h);
                sycl::local_accessor<float, 1> smax(wg_sz, handler);
                sycl::local_accessor<std::uint32_t, 1> sidx(wg_sz, handler);
                handler.parallel_for(
                    sycl::nd_range<1>(logits_rows * parts * wg_sz, wg_sz),
                    [=](sycl::nd_item<1> item) {
                        const std::size_t g = item.get_group(0);
                        const std::size_t r = g / parts;
                        const std::size_t p = g % parts;
                        const std::size_t lid = item.get_local_id(0);
                        if (p == 0 && lid == 0) dev_cnt[r] = 0;
                        const std::size_t begin_i = p * slice;
                        const std::size_t end_i = sycl::min(begin_i + slice, v_size);
                        const float* row_ptr = lg_dev + r * v_size;
                        float loc_max = -std::numeric_limits<float>::infinity();
                        std::uint32_t loc_id = 0;
                        for (std::size_t i = begin_i + lid; i < end_i; i += wg_sz) {
                            const float v = row_ptr[i];
                            if (sycl::isfinite(v) && v > loc_max) {
                                loc_max = v;
                                loc_id = static_cast<std::uint32_t>(i);
                            }
                        }
                        smax[lid] = loc_max;
                        sidx[lid] = loc_id;
                        sycl::group_barrier(item.get_group());
                        for (std::size_t step = wg_sz / 2; step > 0; step >>= 1) {
                            if (lid < step) {
                                const float ov = smax[lid + step];
                                const std::uint32_t oi = sidx[lid + step];
                                if (ov > smax[lid] || (ov == smax[lid] && oi < sidx[lid])) {
                                    smax[lid] = ov;
                                    sidx[lid] = oi;
                                }
                            }
                            sycl::group_barrier(item.get_group());
                        }
                        if (lid == 0) {
                            part_max[r * parts + p] = smax[0];
                            part_id[r * parts + p] = sidx[0];
                        }
                    });
            });
            auto s2 = last.compute.submit([&](sycl::handler& handler) {
                handler.depends_on(s1);
                handler.parallel_for(
                    sycl::nd_range<1>(logits_rows * parts * wg_sz, wg_sz),
                    [=](sycl::nd_item<1> item) {
                        const std::size_t g = item.get_group(0);
                        const std::size_t r = g / parts;
                        const std::size_t p = g % parts;
                        const std::size_t lid = item.get_local_id(0);
                        float row_max = -std::numeric_limits<float>::infinity();
                        std::uint32_t row_best = 0;
                        for (std::size_t k = 0; k < parts; ++k) {
                            const float mv = part_max[r * parts + k];
                            const std::uint32_t mi = part_id[r * parts + k];
                            if (mv > row_max || (mv == row_max && mi < row_best)) {
                                row_max = mv;
                                row_best = mi;
                            }
                        }
                        if (p == 0 && lid == 0) {
                            best_out[r] = row_best;
                            if (!sycl::isfinite(row_max)) dev_cnt[r] = static_cast<std::uint32_t>(cap + 1);
                        }
                        if (!sycl::isfinite(row_max)) return;
                        const float thresh = row_max - margin;
                        const std::size_t begin_i = p * slice;
                        const std::size_t end_i = sycl::min(begin_i + slice, v_size);
                        const float* row_ptr = lg_dev + r * v_size;
                        auto* dst = cand_out + r * cap;
                        auto gcnt = sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                            sycl::memory_scope::device,
                            sycl::access::address_space::global_space>(dev_cnt[r]);
                        for (std::size_t i = begin_i + lid; i < end_i; i += wg_sz) {
                            const float v = row_ptr[i];
                            if (sycl::isfinite(v) && v >= thresh) {
                                const std::uint32_t pos = gcnt.fetch_add(1u);
                                if (pos < cap) {
                                    dst[pos] = Engine::FilteredCandidate{v, static_cast<std::uint32_t>(i)};
                                }
                            }
                        }
                    });
            });
            last.copy.memcpy(cnt_out, dev_cnt, logits_rows * sizeof(std::uint32_t), s2).wait_and_throw();
            if (prof) pb.lm_head_ms += elapsed_ms(t0);
            return {};
        }
        std::vector<float> result(logits_rows * vocab);
        last.copy.memcpy(result.data(), last.logits, result.size() * sizeof(float), h).wait_and_throw();
        if (prof) pb.lm_head_ms += elapsed_ms(t0);
        return result;
    }

    void prime_mtp_from_chunk(std::size_t sequence, std::span<const std::uint32_t> tokens) {
        if (!mtp || !mtp->active() || tokens.empty()) return;
        const auto t0 = settings.profile ? Clock::now() : Clock::time_point{};
        auto& first = *lanes.front();
        auto& last = *lanes.back();

        const bool had_prev = mtp_has_prev[sequence];
        mtp_has_prev[sequence] = true;
        const std::size_t start_idx = had_prev ? 0 : 1;
        const std::size_t count = tokens.size() > start_idx ? (tokens.size() - start_idx) : 0;

        if (count > 0) {
            const std::size_t mpos_base = mtp_positions[sequence];
            mtp_positions[sequence] += count;
            for (std::size_t off = 0; off < count; off += mtp_batch) {
                const std::size_t chunk = std::min<std::size_t>(mtp_batch, count - off);
                Events prime_deps;
                for (std::size_t i = 0; i < chunk; ++i) {
                    const auto tok = tokens[start_idx + off + i];
                    if (tok >= vocab) throw std::invalid_argument("invalid XMX embedding row");
                    first.token_ids_host[i] = tok;
                }
                if (settings.emb_host) {
                    gather_emb_host_rows(first.token_ids_host, chunk, mtp_emb_host);
                    prime_deps.push_back(last.copy.memcpy(mtp_emb_dev, mtp_emb_host, chunk * hidden * sizeof(float)));
                } else if (&first == &last) {
                    if (chunk == 1) {
                        prime_deps.push_back(xmx::gather_int8(last.compute, vocab, hidden,
                                                              tokens[start_idx + off], embedding.packed, mtp_emb_dev));
                    } else {
                        auto ids_up = last.copy.memcpy(last.token_ids_dev, first.token_ids_host,
                                                       chunk * sizeof(std::uint32_t));
                        prime_deps.push_back(xmx::gather_int8_batch(last.compute, vocab, hidden, chunk,
                                                                    last.token_ids_dev, embedding.packed,
                                                                    mtp_emb_dev, {ids_up}));
                    }
                } else {
                    auto ids_up = first.copy.memcpy(first.token_ids_dev, first.token_ids_host,
                                                    chunk * sizeof(std::uint32_t));
                    auto g_ev = xmx::gather_int8_batch(first.compute, vocab, hidden, chunk,
                                                       first.token_ids_dev, embedding.packed,
                                                       first.x, {ids_up});
                    first.copy.memcpy(mtp_emb_host, first.x, chunk * hidden * sizeof(float), g_ev).wait_and_throw();
                    prime_deps.push_back(last.copy.memcpy(mtp_emb_dev, mtp_emb_host, chunk * hidden * sizeof(float)));
                }

                const float* streams_in = mtp_prefill_streams + off * hc_width;
                if (had_prev) {
                    if (off == 0) {
                        Events prev_deps;
                        if (mtp_streams_ready) prev_deps.push_back(*mtp_streams_ready);
                        prime_deps.push_back(last.copy.memcpy(mtp_prime_streams,
                                                              mtp_last_streams + sequence * hc_width,
                                                              hc_width * sizeof(float), prev_deps));
                        if (chunk > 1) {
                            prime_deps.push_back(last.copy.memcpy(mtp_prime_streams + hc_width, mtp_prefill_streams,
                                                                  (chunk - 1) * hc_width * sizeof(float)));
                        }
                        streams_in = mtp_prime_streams;
                    } else {
                        streams_in = mtp_prefill_streams + (off - 1) * hc_width;
                    }
                }

                mtp->prime_chunk(sequence, mpos_base + off, chunk, mtp_emb_dev, streams_in, prime_deps).wait_and_throw();
            }
        }
        mtp_streams_ready = last.copy.memcpy(mtp_last_streams + sequence * hc_width,
                                             mtp_prefill_streams + (tokens.size() - 1) * hc_width,
                                             hc_width * sizeof(float));
        if (settings.profile) {
            mtp_streams_ready->wait_and_throw();
            prof_prefill.mtp_prime_ms += elapsed_ms(t0);
        }
    }

    std::uint32_t predict_mtp_draft(std::size_t sequence, std::uint32_t committed_token, bool want_token,
                                    const float* streams_override = nullptr, float* out_prob = nullptr) {
        auto& first = *lanes.front();
        auto& last = *lanes.back();
        Events emb_deps;
        if (mtp_step_ready) emb_deps.push_back(*mtp_step_ready);
        sycl::event emb_ready;
        if (settings.emb_host) {
            gather_emb_host_rows(&committed_token, 1, mtp_emb_host);
            emb_ready = last.copy.memcpy(mtp_emb_dev, mtp_emb_host, hidden * sizeof(float), emb_deps);
        } else if (&first == &last) {
            emb_ready = xmx::gather_int8(last.compute, vocab, hidden, committed_token, embedding.packed,
                                         mtp_emb_dev, emb_deps);
        } else {
            auto g = xmx::gather_int8(first.compute, vocab, hidden, committed_token, embedding.packed, first.x);
            first.copy.memcpy(mtp_emb_host, first.x, hidden * sizeof(float), g).wait_and_throw();
            emb_ready = last.copy.memcpy(mtp_emb_dev, mtp_emb_host, hidden * sizeof(float), emb_deps);
        }
        const std::size_t mpos = mtp_positions[sequence]++;
        Events step_deps{emb_ready};
        if (!streams_override && mtp_streams_ready) step_deps.push_back(*mtp_streams_ready);
        if (mtp_step_ready) step_deps.push_back(*mtp_step_ready);
        auto step_ev = mtp->step(sequence, mpos, mtp_emb_dev,
                                 streams_override ? streams_override : (mtp_last_streams + sequence * hc_width),
                                 want_token ? mtp_out_hidden : nullptr, step_deps);
        if (!want_token) {
            mtp_step_ready = step_ev;
            if (settings.profile) step_ev.wait_and_throw();
            return 0;
        }
        mtp_step_ready.reset();
        const auto& draft_head = mtp_lm_head.packed ? mtp_lm_head : lm_head;
        const bool head_quant = last.dot != xmx::Dot::bf16;
        const bool head_xve = head_quant && (draft_head.bits == xmx::Bits::i4 || draft_head.bits == xmx::Bits::i8);
        sycl::event head_in_ready;
        if (rms) {
            head_in_ready = rmsnorm_and_quantize(last.compute, hidden, mtp_out_hidden, rms, last.fp_norm,
                                                 (head_quant && !head_xve) ? nullptr : last.norm,
                                                 (head_quant && !head_xve) ? &last.integer : nullptr, 1, {step_ev});
        } else {
            auto bf = cast_fp32_to_bf16(last.compute, mtp_out_hidden, last.norm, hidden, {step_ev});
            head_in_ready = (head_quant && !head_xve)
                ? xmx::prepare_integer(last.compute, 1, hidden, last.norm, last.integer, {bf})
                : bf;
        }
        if (head_xve) {
            float* scratch_vals = last.logits;
            auto* scratch_ids = reinterpret_cast<std::uint32_t*>(last.logits + 4 * 4096);
            float* scratch_sums = out_prob ? (last.logits + 8 * 4096) : nullptr;
            const std::size_t draft_v = mtp_lm_head.packed ? std::min<std::size_t>(vocab, 152064u) : vocab;
            auto am = xmx::multiply_xve_gemv_argmax(last.compute, draft_head.bits, 1, draft_v, hidden,
                                                    last.norm, draft_head.packed, last.argmax_ids,
                                                    scratch_vals, scratch_ids, {head_in_ready},
                                                    out_prob ? last.argmax_prob : nullptr, scratch_sums);
            auto ev_id = last.copy.memcpy(last.argmax_host, last.argmax_ids, sizeof(std::uint32_t), am);
            if (out_prob) {
                last.copy.memcpy(last.argmax_prob_host, last.argmax_prob, sizeof(float), am).wait_and_throw();
                ev_id.wait_and_throw();
                *out_prob = last.argmax_prob_host[0];
            } else {
                ev_id.wait_and_throw();
            }
            return last.argmax_host[0];
        }
        auto h = head_quant
            ? xmx::multiply_prepared(last.compute, lm_head.bits, 1, 1, vocab, hidden,
                                     lm_head.packed, last.logits, vocab, {head_in_ready},
                                     last.dot, last.integer)
            : xmx::multiply(last.compute, lm_head.bits, 1, vocab, hidden,
                            last.norm, lm_head.packed, last.logits, {head_in_ready}, xmx::Dot::bf16, nullptr);
        if (head_quant) last.integer.busy = h;
        auto am = argmax_rows(last.compute, 1, vocab, last.logits, last.argmax_ids, {h},
                              out_prob ? last.argmax_prob : nullptr);
        auto ev_id = last.copy.memcpy(last.argmax_host, last.argmax_ids, sizeof(std::uint32_t), am);
        if (out_prob) {
            last.copy.memcpy(last.argmax_prob_host, last.argmax_prob, sizeof(float), am).wait_and_throw();
            ev_id.wait_and_throw();
            *out_prob = last.argmax_prob_host[0];
        } else {
            ev_id.wait_and_throw();
        }
        return last.argmax_host[0];
    }

    void prime_mtp_accepted(std::size_t sequence, std::size_t mpos,
                            std::span<const std::uint32_t> accepted_drafts) {
        const std::size_t count = accepted_drafts.size();
        if (!count) return;
        auto& first = *lanes.front();
        auto& last = *lanes.back();
        Events emb_deps;
        if (mtp_step_ready) emb_deps.push_back(*mtp_step_ready);
        sycl::event emb_ready;
        if (settings.emb_host) {
            gather_emb_host_rows(accepted_drafts.data(), count, mtp_emb_host);
            emb_ready = last.copy.memcpy(mtp_emb_dev, mtp_emb_host, count * hidden * sizeof(float), emb_deps);
        } else if (count == 1) {
            if (&first == &last) {
                emb_ready = xmx::gather_int8(last.compute, vocab, hidden, accepted_drafts[0],
                                             embedding.packed, mtp_emb_dev, emb_deps);
            } else {
                auto g = xmx::gather_int8(first.compute, vocab, hidden, accepted_drafts[0],
                                          embedding.packed, first.x);
                first.copy.memcpy(mtp_emb_host, first.x, hidden * sizeof(float), g).wait_and_throw();
                emb_ready = last.copy.memcpy(mtp_emb_dev, mtp_emb_host, hidden * sizeof(float), emb_deps);
            }
        } else {
            for (std::size_t i = 0; i < count; ++i) first.token_ids_host[i] = accepted_drafts[i];
            auto ids_up = first.copy.memcpy(first.token_ids_dev, first.token_ids_host, count * sizeof(std::uint32_t));
            if (&first == &last) {
                emb_deps.push_back(ids_up);
                emb_ready = xmx::gather_int8_batch(last.compute, vocab, hidden, count,
                                                   first.token_ids_dev, embedding.packed, mtp_emb_dev, emb_deps);
            } else {
                auto g = xmx::gather_int8_batch(first.compute, vocab, hidden, count,
                                                first.token_ids_dev, embedding.packed, first.x, {ids_up});
                first.copy.memcpy(mtp_emb_host, first.x, count * hidden * sizeof(float), g).wait_and_throw();
                emb_ready = last.copy.memcpy(mtp_emb_dev, mtp_emb_host, count * hidden * sizeof(float), emb_deps);
            }
        }
        Events prime_deps{emb_ready};
        if (mtp_step_ready) prime_deps.push_back(*mtp_step_ready);
        auto ev = mtp->prime_chunk(sequence, mpos, count, mtp_emb_dev, mtp_prefill_streams, prime_deps);
        mtp_step_ready = ev;
        if (settings.profile) ev.wait_and_throw();
    }

    SpeculativeStep decode_speculative(std::size_t sequence, std::uint32_t expected_token) {
        if (!mtp || !mtp->active() || positions[sequence] + 2 > settings.context) {
            auto logits = forward_impl(sequence, {&expected_token, 1}, {}, 1, false);
            return {{expected_token}, std::move(logits)};
        }
        const std::size_t k_steps = std::min<std::size_t>(
            std::clamp<std::size_t>(settings.mtp_steps, 1, 5),
            settings.context - positions[sequence] - 1);
        const std::size_t start_pos = positions[sequence];
        const std::size_t mpos0 = mtp_positions[sequence];
        const auto td0 = settings.profile ? Clock::now() : Clock::time_point{};
        std::array<std::uint32_t, 6> batch{};
        batch[0] = expected_token;
        std::size_t drafted = 0;
        for (std::size_t s = 0; s < k_steps; ++s) {
            float draft_prob = 1.0f;
            const bool gate = (settings.mtp_min_p > 0.0f && s + 1 < k_steps);
            batch[s + 1] = predict_mtp_draft(sequence, batch[s], true,
                                             s == 0 ? nullptr : mtp->streams_dev(),
                                             gate ? &draft_prob : nullptr);
            ++drafted;
            if (gate && draft_prob < settings.mtp_min_p) break;
        }
        if (settings.profile) prof_decode.mtp_draft_ms += elapsed_ms(td0);
        stats.mtp_drafts += drafted;

        auto verify_logits = forward_impl(sequence, std::span<const std::uint32_t>(batch.data(), drafted + 1),
                                          {}, drafted + 1, true);
        auto& last = *lanes.back();
        std::size_t accepted = 0;
        for (std::size_t s = 0; s < drafted; ++s) {
            const auto row_s = std::span<const float>(verify_logits).subspan(s * vocab, vocab);
            const auto tok_s = greedy_token(row_s);
            if (tok_s == batch[s + 1]) {
                ++accepted;
            } else {
                break;
            }
        }
        stats.mtp_accepted += accepted;
        if (accepted < drafted) {
            restore_gdn_checkpoint(sequence, accepted);
            positions[sequence] = start_pos + accepted + 1;
        }
        const auto td1 = settings.profile ? Clock::now() : Clock::time_point{};
        mtp_positions[sequence] = mpos0 + 1;
        if (accepted > 0) {
            prime_mtp_accepted(sequence, mpos0 + 1, std::span<const std::uint32_t>(batch.data() + 1, accepted));
            mtp_positions[sequence] = mpos0 + 1 + accepted;
        }
        mtp_streams_ready = last.copy.memcpy(mtp_last_streams + sequence * hc_width,
                                             mtp_prefill_streams + accepted * hc_width,
                                             hc_width * sizeof(float));
        if (settings.profile) {
            mtp_streams_ready->wait_and_throw();
            prof_decode.mtp_draft_ms += elapsed_ms(td1);
        }
        std::vector<std::uint32_t> committed(batch.begin(), batch.begin() + accepted + 1);
        std::vector<float> next_logits(verify_logits.begin() + accepted * vocab,
                                       verify_logits.begin() + (accepted + 1) * vocab);
        return {std::move(committed), std::move(next_logits)};
    }

    std::uint32_t decode_greedy(std::size_t sequence, std::uint32_t token) {
        std::vector<std::uint32_t> ids;
        forward_impl(sequence, {&token, 1}, {}, 1, false, &ids);
        return ids[0];
    }

    SpeculativeGreedyStep decode_speculative_greedy(std::size_t sequence, std::uint32_t expected_token) {
        if (!mtp || !mtp->active() || positions[sequence] + 2 > settings.context) {
            return {{expected_token}, decode_greedy(sequence, expected_token)};
        }
        const std::size_t k_steps = std::min<std::size_t>(
            std::clamp<std::size_t>(settings.mtp_steps, 1, 5),
            settings.context - positions[sequence] - 1);
        const std::size_t start_pos = positions[sequence];
        const std::size_t mpos0 = mtp_positions[sequence];
        const auto td0 = settings.profile ? Clock::now() : Clock::time_point{};
        std::array<std::uint32_t, 6> batch{};
        batch[0] = expected_token;
        std::size_t drafted = 0;
        for (std::size_t s = 0; s < k_steps; ++s) {
            float draft_prob = 1.0f;
            const bool gate = (settings.mtp_min_p > 0.0f && s + 1 < k_steps);
            batch[s + 1] = predict_mtp_draft(sequence, batch[s], true,
                                             s == 0 ? nullptr : mtp->streams_dev(),
                                             gate ? &draft_prob : nullptr);
            ++drafted;
            if (gate && draft_prob < settings.mtp_min_p) break;
        }
        if (settings.profile) prof_decode.mtp_draft_ms += elapsed_ms(td0);
        stats.mtp_drafts += drafted;

        std::vector<std::uint32_t> ids;
        forward_impl(sequence, std::span<const std::uint32_t>(batch.data(), drafted + 1),
                     {}, drafted + 1, true, &ids);
        auto& last = *lanes.back();
        std::size_t accepted = 0;
        while (accepted < drafted && ids[accepted] == batch[accepted + 1]) {
            ++accepted;
        }
        stats.mtp_accepted += accepted;
        if (accepted < drafted) {
            restore_gdn_checkpoint(sequence, accepted);
            positions[sequence] = start_pos + accepted + 1;
        }
        const auto td1 = settings.profile ? Clock::now() : Clock::time_point{};
        mtp_positions[sequence] = mpos0 + 1;
        if (accepted > 0) {
            prime_mtp_accepted(sequence, mpos0 + 1, std::span<const std::uint32_t>(batch.data() + 1, accepted));
            mtp_positions[sequence] = mpos0 + 1 + accepted;
        }
        mtp_streams_ready = last.copy.memcpy(mtp_last_streams + sequence * hc_width,
                                             mtp_prefill_streams + accepted * hc_width,
                                             hc_width * sizeof(float));
        if (settings.profile) {
            mtp_streams_ready->wait_and_throw();
            prof_decode.mtp_draft_ms += elapsed_ms(td1);
        }
        std::vector<std::uint32_t> committed(batch.begin(), batch.begin() + accepted + 1);
        return {std::move(committed), ids[accepted]};
    }

    SpeculativeGreedyStep decode_speculative_sampled(std::size_t sequence, std::uint32_t expected_token,
                                                     const Engine::SpeculativeVerifyFn& verify_fn) {
        if (!mtp || !mtp->active() || positions[sequence] + 2 > settings.context) {
            auto logits = forward_impl(sequence, {&expected_token, 1}, {}, 1, false);
            auto [_, next_tok] = verify_fn(0, 0xFFFFFFFFu, logits);
            return {{expected_token}, next_tok};
        }
        const std::size_t k_steps = std::min<std::size_t>(
            std::clamp<std::size_t>(settings.mtp_steps, 1, 5),
            settings.context - positions[sequence] - 1);
        const std::size_t start_pos = positions[sequence];
        const std::size_t mpos0 = mtp_positions[sequence];
        const auto td0 = settings.profile ? Clock::now() : Clock::time_point{};
        std::array<std::uint32_t, 6> batch{};
        batch[0] = expected_token;
        std::size_t drafted = 0;
        for (std::size_t s = 0; s < k_steps; ++s) {
            float draft_prob = 1.0f;
            const bool gate = (settings.mtp_min_p > 0.0f && s + 1 < k_steps);
            batch[s + 1] = predict_mtp_draft(sequence, batch[s], true,
                                             s == 0 ? nullptr : mtp->streams_dev(),
                                             gate ? &draft_prob : nullptr);
            ++drafted;
            if (gate && draft_prob < settings.mtp_min_p) break;
        }
        if (settings.profile) prof_decode.mtp_draft_ms += elapsed_ms(td0);
        stats.mtp_drafts += drafted;

        auto verify_logits = forward_impl(sequence, std::span<const std::uint32_t>(batch.data(), drafted + 1),
                                          {}, drafted + 1, true);
        auto& last = *lanes.back();
        std::size_t accepted = 0;
        std::uint32_t next_tok = 0;
        bool rejected = false;
        for (std::size_t s = 0; s < drafted; ++s) {
            const auto row_s = std::span<const float>(verify_logits).subspan(s * vocab, vocab);
            auto [ok, replacement] = verify_fn(s, batch[s + 1], row_s);
            if (ok) {
                ++accepted;
            } else {
                next_tok = replacement;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            const auto row_bonus = std::span<const float>(verify_logits).subspan(drafted * vocab, vocab);
            auto [_, bonus] = verify_fn(drafted, 0xFFFFFFFFu, row_bonus);
            next_tok = bonus;
        }
        stats.mtp_accepted += accepted;
        if (accepted < drafted) {
            restore_gdn_checkpoint(sequence, accepted);
            positions[sequence] = start_pos + accepted + 1;
        }
        const auto td1 = settings.profile ? Clock::now() : Clock::time_point{};
        mtp_positions[sequence] = mpos0 + 1;
        if (accepted > 0) {
            prime_mtp_accepted(sequence, mpos0 + 1, std::span<const std::uint32_t>(batch.data() + 1, accepted));
            mtp_positions[sequence] = mpos0 + 1 + accepted;
        }
        mtp_streams_ready = last.copy.memcpy(mtp_last_streams + sequence * hc_width,
                                             mtp_prefill_streams + accepted * hc_width,
                                             hc_width * sizeof(float));
        if (settings.profile) {
            mtp_streams_ready->wait_and_throw();
            prof_decode.mtp_draft_ms += elapsed_ms(td1);
        }
        std::vector<std::uint32_t> committed(batch.begin(), batch.begin() + accepted + 1);
        return {std::move(committed), next_tok};
    }

    SpeculativeGreedyStep decode_speculative_sampled_fast(
        std::size_t sequence, std::uint32_t expected_token,
        float filter_margin, std::size_t min_k,
        const Engine::SpeculativeFilteredVerifyFn& fast_verify_fn,
        const Engine::SpeculativeVerifyFn& fallback_verify_fn) {
        if (!mtp || !mtp->active() || positions[sequence] + 2 > settings.context) {
            auto logits = forward_impl(sequence, {&expected_token, 1}, {}, 1, false);
            auto [_, next_tok] = fallback_verify_fn(0, 0xFFFFFFFFu, logits);
            return {{expected_token}, next_tok};
        }
        const std::size_t k_steps = std::min<std::size_t>(
            std::clamp<std::size_t>(settings.mtp_steps, 1, 5),
            settings.context - positions[sequence] - 1);
        const std::size_t start_pos = positions[sequence];
        const std::size_t mpos0 = mtp_positions[sequence];
        const auto td0 = settings.profile ? Clock::now() : Clock::time_point{};
        std::array<std::uint32_t, 6> batch{};
        batch[0] = expected_token;
        std::size_t drafted = 0;
        for (std::size_t s = 0; s < k_steps; ++s) {
            float draft_prob = 1.0f;
            const bool gate = (settings.mtp_min_p > 0.0f && s + 1 < k_steps);
            batch[s + 1] = predict_mtp_draft(sequence, batch[s], true,
                                             s == 0 ? nullptr : mtp->streams_dev(),
                                             gate ? &draft_prob : nullptr);
            ++drafted;
            if (gate && draft_prob < settings.mtp_min_p) break;
        }
        if (settings.profile) prof_decode.mtp_draft_ms += elapsed_ms(td0);
        stats.mtp_drafts += drafted;

        forward_impl(sequence, std::span<const std::uint32_t>(batch.data(), drafted + 1),
                     {}, drafted + 1, true, nullptr, filter_margin);
        auto& last = *lanes.back();
        std::vector<float> fallback_row;
        auto verify_row = [&](std::size_t r, std::uint32_t draft_tok) -> std::pair<bool, std::uint32_t> {
            const std::uint32_t cnt = last.cand_cnt_host[r];
            if (cnt > 0 && cnt <= Lane::filter_cap && (min_k == 0 || cnt >= min_k)) {
                auto span = std::span<const Engine::FilteredCandidate>(
                    last.cand_host + r * Lane::filter_cap, cnt);
                return fast_verify_fn(r, draft_tok, span, last.argmax_host[r]);
            }
            fallback_row.resize(vocab);
            last.copy.memcpy(fallback_row.data(), last.logits + r * vocab,
                             vocab * sizeof(float)).wait_and_throw();
            return fallback_verify_fn(r, draft_tok, fallback_row);
        };

        std::size_t accepted = 0;
        std::uint32_t next_tok = 0;
        bool rejected = false;
        for (std::size_t s = 0; s < drafted; ++s) {
            auto [ok, replacement] = verify_row(s, batch[s + 1]);
            if (ok) {
                ++accepted;
            } else {
                next_tok = replacement;
                rejected = true;
                break;
            }
        }
        if (!rejected) {
            auto [_, bonus] = verify_row(drafted, 0xFFFFFFFFu);
            next_tok = bonus;
        }
        stats.mtp_accepted += accepted;
        if (accepted < drafted) {
            restore_gdn_checkpoint(sequence, accepted);
            positions[sequence] = start_pos + accepted + 1;
        }
        const auto td1 = settings.profile ? Clock::now() : Clock::time_point{};
        mtp_positions[sequence] = mpos0 + 1;
        if (accepted > 0) {
            prime_mtp_accepted(sequence, mpos0 + 1, std::span<const std::uint32_t>(batch.data() + 1, accepted));
            mtp_positions[sequence] = mpos0 + 1 + accepted;
        }
        mtp_streams_ready = last.copy.memcpy(mtp_last_streams + sequence * hc_width,
                                             mtp_prefill_streams + accepted * hc_width,
                                             hc_width * sizeof(float));
        if (settings.profile) {
            mtp_streams_ready->wait_and_throw();
            prof_decode.mtp_draft_ms += elapsed_ms(td1);
        }
        std::vector<std::uint32_t> committed(batch.begin(), batch.begin() + accepted + 1);
        return {std::move(committed), next_tok};
    }

    void reset_sequence(std::size_t sequence) {
        if (sequence >= settings.sequences) throw std::invalid_argument("invalid Qwen4 sequence");
        Events resets;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            const auto [begin, end] = ranges[d];
            for (std::size_t l = begin; l < end; ++l) {
                auto& seq = layer[l].sequence[sequence];
                if (!qsa_layer(l)) {
                    resets.push_back(lanes[d]->compute.fill(seq.history, 0.0f, gdn_qkv_width * (gdn_conv_taps - 1)));
                    resets.push_back(lanes[d]->compute.fill(seq.state, 0.0f, gdn_v_heads * gdn_head_dim * gdn_head_dim));
                }
                if (l == ple_layer && seq.ple_history) {
                    resets.push_back(lanes[d]->compute.fill(seq.ple_history, 0.0f, ple_width * ple_conv_state_len));
                }
            }
        }
        sycl::event::wait_and_throw(resets);
        positions[sequence] = 0;
        mtp_positions[sequence] = 0;
        mtp_has_prev[sequence] = false;
        ple_prev_tokens[sequence] = {0, 0};
        if (engram) engram->reset(sequence);
        if (mtp_step_ready) {
            mtp_step_ready->wait_and_throw();
            mtp_step_ready.reset();
        }
        if (mtp) mtp->reset_sequence(sequence);
    }

    std::shared_ptr<Engine::SequenceSnapshot> save_snapshot(std::size_t sequence) const {
        if (sequence >= settings.sequences) throw std::invalid_argument("invalid Qwen4 sequence");
        if (mtp_step_ready) const_cast<sycl::event&>(*mtp_step_ready).wait_and_throw();
        if (mtp_streams_ready) const_cast<sycl::event&>(*mtp_streams_ready).wait_and_throw();

        auto snap = std::make_shared<Engine::SequenceSnapshot>();
        const std::size_t pos = positions[sequence];
        snap->position = pos;
        snap->mtp_position = mtp_positions[sequence];
        snap->mtp_has_prev = mtp_has_prev[sequence];
        snap->ple_prev_tokens = ple_prev_tokens[sequence];
        if (pos == 0) return snap;

        const std::size_t kv_stride = (settings.kv_bits == 4) ? (qsa_kv_width / 2) : qsa_kv_width;
        const std::size_t blocks = pos / qsa_block_tokens + 1;
        const std::size_t h_sz = gdn_qkv_width * (gdn_conv_taps - 1);
        const std::size_t s_sz = gdn_v_heads * gdn_head_dim * gdn_head_dim;
        std::size_t bytes = 0;

        Events copies;
        for (std::size_t d = 0; d < lanes.size(); ++d) {
            auto& q = lanes[d]->copy;
            const auto [begin, end] = ranges[d];
            for (std::size_t l = begin; l < end; ++l) {
                const auto& seq = layer[l].sequence[sequence];
                if (qsa_layer(l)) {
                    Engine::SequenceSnapshot::QsaLayerSnap ql;
                    ql.layer_idx = l;
                    ql.k_i8.resize(pos * kv_stride);
                    ql.k_scale.resize(pos * qsa_kv_heads);
                    ql.v_i8.resize(pos * kv_stride);
                    ql.v_scale.resize(pos * qsa_kv_heads);
                    ql.idx_k_i8.resize(blocks * qsa_idx_dim);
                    ql.idx_k_scale.resize(blocks);
                    ql.idx_k_accum.resize(qsa_block_tokens * qsa_idx_dim);
                    bytes += ql.k_i8.size() + ql.k_scale.size() * sizeof(sycl::half) +
                             ql.v_i8.size() + ql.v_scale.size() * sizeof(sycl::half) +
                             ql.idx_k_i8.size() + ql.idx_k_scale.size() * sizeof(float) +
                             ql.idx_k_accum.size() * sizeof(float);
                    snap->qsa_layers.push_back(std::move(ql));
                    auto& dst = snap->qsa_layers.back();
                    copies.push_back(q.memcpy(dst.k_i8.data(), seq.qsa.k_i8, dst.k_i8.size()));
                    copies.push_back(q.memcpy(dst.k_scale.data(), seq.qsa.k_scale, dst.k_scale.size() * sizeof(sycl::half)));
                    copies.push_back(q.memcpy(dst.v_i8.data(), seq.qsa.v_i8, dst.v_i8.size()));
                    copies.push_back(q.memcpy(dst.v_scale.data(), seq.qsa.v_scale, dst.v_scale.size() * sizeof(sycl::half)));
                    copies.push_back(q.memcpy(dst.idx_k_i8.data(), seq.qsa.idx_k_i8, dst.idx_k_i8.size()));
                    copies.push_back(q.memcpy(dst.idx_k_scale.data(), seq.qsa.idx_k_scale, dst.idx_k_scale.size() * sizeof(float)));
                    copies.push_back(q.memcpy(dst.idx_k_accum.data(), seq.qsa.idx_k_accum, dst.idx_k_accum.size() * sizeof(float)));
                } else {
                    Engine::SequenceSnapshot::GdnLayerSnap gl;
                    gl.layer_idx = l;
                    gl.history.resize(h_sz);
                    gl.state.resize(s_sz);
                    bytes += (h_sz + s_sz) * sizeof(float);
                    snap->gdn_layers.push_back(std::move(gl));
                    auto& dst = snap->gdn_layers.back();
                    copies.push_back(q.memcpy(dst.history.data(), seq.history, h_sz * sizeof(float)));
                    copies.push_back(q.memcpy(dst.state.data(), seq.state, s_sz * sizeof(float)));
                }
                if (l == ple_layer && seq.ple_history) {
                    const std::size_t ph = ple_width * ple_conv_state_len;
                    snap->ple_history.resize(ph);
                    bytes += ph * sizeof(float);
                    copies.push_back(q.memcpy(snap->ple_history.data(), seq.ple_history, ph * sizeof(float)));
                }
            }
        }
        if (mtp && mtp->active()) {
            snap->mtp_last_streams.resize(hc_width);
            bytes += hc_width * sizeof(float);
            copies.push_back(lanes.back()->copy.memcpy(snap->mtp_last_streams.data(),
                                                       mtp_last_streams + sequence * hc_width,
                                                       hc_width * sizeof(float)));
        }
        sycl::event::wait_and_throw(copies);
        if (mtp && mtp->active() && snap->mtp_position > 0) {
            mtp->save_sequence_cache(sequence, snap->mtp_position, snap->mtp_cache);
            bytes += snap->mtp_cache.bytes();
        }
        if (engram) {
            snap->engram_state = engram->save_state(sequence);
            bytes += snap->engram_state.size() * sizeof(std::uint32_t);
        }
        snap->total_bytes = bytes;
        return snap;
    }

    void restore_snapshot(std::size_t sequence, const std::shared_ptr<Engine::SequenceSnapshot>& snap) {
        if (sequence >= settings.sequences) throw std::invalid_argument("invalid Qwen4 sequence");
        if (!snap || snap->position == 0) {
            reset_sequence(sequence);
            return;
        }
        if (mtp_step_ready) {
            mtp_step_ready->wait_and_throw();
            mtp_step_ready.reset();
        }
        if (mtp_streams_ready) {
            mtp_streams_ready->wait_and_throw();
            mtp_streams_ready.reset();
        }
        auto lane_for_layer = [&](std::size_t l) -> Lane& {
            for (std::size_t d = 0; d < lanes.size(); ++d) {
                if (l >= ranges[d].first && l < ranges[d].second) return *lanes[d];
            }
            return *lanes.front();
        };

        Events copies;
        for (const auto& ql : snap->qsa_layers) {
            auto& q = lane_for_layer(ql.layer_idx).copy;
            const auto& seq = layer[ql.layer_idx].sequence[sequence];
            copies.push_back(q.memcpy(seq.qsa.k_i8, ql.k_i8.data(), ql.k_i8.size()));
            copies.push_back(q.memcpy(seq.qsa.k_scale, ql.k_scale.data(), ql.k_scale.size() * sizeof(sycl::half)));
            copies.push_back(q.memcpy(seq.qsa.v_i8, ql.v_i8.data(), ql.v_i8.size()));
            copies.push_back(q.memcpy(seq.qsa.v_scale, ql.v_scale.data(), ql.v_scale.size() * sizeof(sycl::half)));
            copies.push_back(q.memcpy(seq.qsa.idx_k_i8, ql.idx_k_i8.data(), ql.idx_k_i8.size()));
            copies.push_back(q.memcpy(seq.qsa.idx_k_scale, ql.idx_k_scale.data(), ql.idx_k_scale.size() * sizeof(float)));
            copies.push_back(q.memcpy(seq.qsa.idx_k_accum, ql.idx_k_accum.data(), ql.idx_k_accum.size() * sizeof(float)));
        }
        for (const auto& gl : snap->gdn_layers) {
            auto& q = lane_for_layer(gl.layer_idx).copy;
            const auto& seq = layer[gl.layer_idx].sequence[sequence];
            copies.push_back(q.memcpy(seq.history, gl.history.data(), gl.history.size() * sizeof(float)));
            copies.push_back(q.memcpy(seq.state, gl.state.data(), gl.state.size() * sizeof(float)));
        }
        if (!snap->ple_history.empty() && layer[ple_layer].sequence[sequence].ple_history) {
            auto& q = lane_for_layer(ple_layer).copy;
            copies.push_back(q.memcpy(layer[ple_layer].sequence[sequence].ple_history,
                                      snap->ple_history.data(), snap->ple_history.size() * sizeof(float)));
        }
        if (mtp && mtp->active() && !snap->mtp_last_streams.empty()) {
            copies.push_back(lanes.back()->copy.memcpy(mtp_last_streams + sequence * hc_width,
                                                       snap->mtp_last_streams.data(),
                                                       hc_width * sizeof(float)));
        }
        sycl::event::wait_and_throw(copies);
        if (mtp && mtp->active() && snap->mtp_cache.pos > 0) {
            mtp->restore_sequence_cache(sequence, snap->mtp_cache);
        }
        positions[sequence] = snap->position;
        mtp_positions[sequence] = snap->mtp_position;
        mtp_has_prev[sequence] = snap->mtp_has_prev;
        ple_prev_tokens[sequence] = snap->ple_prev_tokens;
        if (engram) engram->restore_state(sequence, snap->engram_state);
    }

    Pack pack;
    Settings settings;
    bool expert_hadamard = false;
    bool non_routed_hadamard = false;
    int i2_mode = 0;
    PleSsdReader ple_reader;
    std::unique_ptr<EngramGraft> engram;
    std::vector<float> engram_host;
    std::unique_ptr<VisionEncoder> vision;
    std::unique_ptr<MtpModule> mtp;
    std::unique_ptr<CpuColdMoeExecutor> cpu_cold;
    std::size_t cpu_cold_max_rows = 0;
    std::array<Schema, layers> meta;
    std::array<Layer, layers> layer;
    std::vector<std::unique_ptr<Lane>> lanes;
    using SyclRecGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::modifiable>;
    using SyclExecGraph = sycl::ext::oneapi::experimental::command_graph<
        sycl::ext::oneapi::experimental::graph_state::executable>;
    struct DecodeGraphSeg {
        std::unique_ptr<SyclExecGraph> exec;
        bool end_pending_post = false;
        std::size_t routed_experts = 0;
        std::size_t hot_hits = 0;
    };
    struct DecodeGraphKey {
        std::size_t sequence = 0;
        std::size_t rows = 0;
        bool save_ckpt = false;
        bool operator==(const DecodeGraphKey&) const = default;
    };
    struct DecodeGraphKeyHash {
        std::size_t operator()(const DecodeGraphKey& k) const noexcept {
            return (k.sequence << 8) ^ (k.rows << 1) ^ static_cast<std::size_t>(k.save_ckpt);
        }
    };
    struct DecodeGraphSet {
        std::array<DecodeGraphSeg, 12> segs;
    };
    std::unordered_map<DecodeGraphKey, DecodeGraphSet, DecodeGraphKeyHash> decode_graphs;
    std::vector<std::pair<std::size_t, std::size_t>> ranges;
    std::vector<std::pair<float*, float*>> boundary;
    Ref embed{}, head{}, final_norm{}, hc_final_norm{}, hc_final_down{}, hc_final_up{};
    Projection embedding{}, lm_head{}, mtp_lm_head{}, hc_final_down_p{}, hc_final_up_p{};
    std::vector<std::uint32_t> emb_host_words;
    float* emb_stage_host{};

    void gather_emb_host_rows(const std::uint32_t* ids, std::size_t count, float* dst) const {
        constexpr std::size_t block_words = xmx::tile_n * (1 + xmx::group_k / 4);
        const std::size_t k_blocks = (hidden + xmx::group_k - 1) / xmx::group_k;
        const std::uint32_t* w = emb_host_words.data();
        for (std::size_t r = 0; r < count; ++r) {
            const std::uint32_t row = ids[r];
            if (row >= vocab) continue;
            const std::size_t tile_base = (row / xmx::tile_n) * k_blocks * block_words;
            const std::size_t col = row % xmx::tile_n;
            float* out = dst + r * hidden;
            for (std::size_t g = 0; g < k_blocks; ++g) {
                const std::uint32_t* grp = w + tile_base + g * block_words;
                float scale;
                std::memcpy(&scale, &grp[col], sizeof(float));
                for (std::size_t wk = 0; wk < xmx::group_k / 4; ++wk) {
                    const std::uint32_t packed = grp[xmx::tile_n + wk * xmx::tile_n + col];
                    const std::size_t base_k = g * xmx::group_k + wk * 4;
                    out[base_k + 0] = scale * static_cast<float>(static_cast<std::int8_t>(packed & 0xFFu));
                    out[base_k + 1] = scale * static_cast<float>(static_cast<std::int8_t>((packed >> 8) & 0xFFu));
                    out[base_k + 2] = scale * static_cast<float>(static_cast<std::int8_t>((packed >> 16) & 0xFFu));
                    out[base_k + 3] = scale * static_cast<float>(static_cast<std::int8_t>((packed >> 24) & 0xFFu));
                }
            }
        }
    }
    const float *rms{}, *hc_final_norm_w{};
    std::size_t mtp_batch = 64;
    float *mtp_emb_dev{}, *mtp_emb_host{}, *mtp_prefill_streams{}, *mtp_prime_streams{}, *mtp_last_streams{}, *mtp_out_hidden{};
    std::optional<sycl::event> mtp_streams_ready, mtp_step_ready;
    std::array<bool, max_sequences> mtp_has_prev{};
    std::array<std::size_t, max_sequences> positions{};
    std::array<std::size_t, max_sequences> mtp_positions{};
    std::array<std::array<std::uint32_t, 2>, max_sequences> ple_prev_tokens{};
    std::array<std::array<std::uint32_t, 2>, 5> ckpt_ple_prev_tokens{};
    void print_profile() const {
        auto dump = [](const char* label, const PhaseBuckets& b) {
            if (!b.calls) return;
            const double tot = b.embed_ms + b.ple_ms + b.hc_attn_ms + b.att_proj_ms + b.gdn_ms + b.qsa_ms +
                               b.o_proj_ms + b.hc_mlp_ms + b.router_ms + b.moe_ms + b.boundary_ms +
                               b.lm_head_ms + b.mtp_prime_ms + b.mtp_draft_ms;
            const double inv = 1.0 / static_cast<double>(b.calls);
            std::cerr << std::fixed << std::setprecision(2)
                      << "[profile " << label << "] calls=" << b.calls << " rows=" << b.tokens
                      << " total=" << tot << " ms (" << tot * inv << " ms/call):"
                      << " embed=" << b.embed_ms * inv
                      << " ple=" << b.ple_ms * inv
                      << " hc_a=" << b.hc_attn_ms * inv
                      << " att_proj=" << b.att_proj_ms * inv
                      << " gdn=" << b.gdn_ms * inv
                      << " qsa=" << b.qsa_ms * inv
                      << " o_proj=" << b.o_proj_ms * inv
                      << " hc_m=" << b.hc_mlp_ms * inv
                      << " router=" << b.router_ms * inv
                      << " moe=" << b.moe_ms * inv
                      << " bnd=" << b.boundary_ms * inv
                      << " head=" << b.lm_head_ms * inv
                      << " mtp_prime=" << b.mtp_prime_ms * inv
                      << " mtp_draft=" << b.mtp_draft_ms * inv
                      << " ms/call\n";
            if (b.hc_rms_ms > 0.0) {
                std::cerr << "  [profile " << label << " hc] wall=" << (b.hc_attn_ms + b.hc_mlp_ms) * inv
                          << " rms=" << b.hc_rms_ms * inv
                          << " down=" << b.hc_down_ms * inv
                          << " act=" << b.hc_act_ms * inv
                          << " up=" << b.hc_up_ms * inv
                          << " gpu_sum=" << (b.hc_rms_ms + b.hc_down_ms + b.hc_act_ms + b.hc_up_ms) * inv
                          << " ms/call\n";
            }
            if (b.qsa_ms > 0.0) {
                std::cerr << "  [profile " << label << " qsa] wall=" << b.qsa_ms * inv
                          << " score=" << b.qsa_score_ms * inv
                          << " topk=" << b.qsa_topk_ms * inv
                          << " attn=" << b.qsa_attn_ms * inv << " ms/call\n";
            }
            if (b.gdn_rec_ms > 0.0) {
                std::cerr << "  [profile " << label << " gdn] wall=" << b.gdn_ms * inv
                          << " conv=" << b.gdn_conv_ms * inv
                          << " prep=" << b.gdn_prep_ms * inv
                          << " wy_prep=" << b.gdn_wy_prep_ms * inv
                          << " rec=" << b.gdn_rec_ms * inv
                          << " norm=" << b.gdn_norm_ms * inv << " ms/call\n";
            }
            if (b.moe.waves) {
                const double m_wall = b.moe_ms * inv;
                const double m_span = b.moe.gpu_span_ms * inv;
                const double m_k_sum = (b.moe.gpu_map_ms + b.moe.gpu_gather_ms + b.moe.gpu_prep_ms +
                                        b.moe.gpu_swiglu_ms + b.moe.gpu_down_ms + b.moe.gpu_scatter_ms +
                                        b.moe.gpu_combine_ms) * inv;
                std::cerr << "  [profile " << label << " moe] wall=" << m_wall
                          << " gpu_span=" << m_span
                          << " gpu_k_sum=" << m_k_sum
                          << " gap=" << (m_wall - m_span)
                          << " cpu_route=" << b.moe.cpu_route_ms * inv
                          << " cpu_submit=" << b.moe.cpu_submit_ms * inv
                          << " | map=" << b.moe.gpu_map_ms * inv
                          << " gather=" << b.moe.gpu_gather_ms * inv
                          << " prep=" << b.moe.gpu_prep_ms * inv
                          << " swiglu=" << b.moe.gpu_swiglu_ms * inv
                          << " down=" << b.moe.gpu_down_ms * inv
                          << " scatter=" << b.moe.gpu_scatter_ms * inv
                          << " comb=" << b.moe.gpu_combine_ms * inv
                          << " ms/call (waves=" << static_cast<double>(b.moe.waves) * inv
                          << " buckets=" << static_cast<double>(b.moe.buckets) * inv
                          << " swiglu_k=" << static_cast<double>(b.moe.swiglu_k) * inv
                          << " down_k=" << static_cast<double>(b.moe.down_k) * inv << ")\n";
            }
        };
        dump("prefill", prof_prefill);
        dump("decode", prof_decode);
    }

    bool trace_dumped_first_decode = false;
    PhaseBuckets prof_prefill{}, prof_decode{};
    Counters stats;
};

namespace {
std::filesystem::path resolve_pack_root(const std::filesystem::path& raw_pack) {
    std::filesystem::path p = raw_pack.lexically_normal();
    while (!p.empty() && p.filename().empty() && p.has_parent_path() && p.parent_path() != p) {
        p = p.parent_path();
    }
    std::error_code ec;
    auto canon = std::filesystem::weakly_canonical(p, ec);
    if (!ec && !canon.empty()) {
        p = canon;
        while (!p.empty() && p.filename().empty() && p.has_parent_path() && p.parent_path() != p) {
            p = p.parent_path();
        }
    }
    if (std::filesystem::is_regular_file(p / "index.txt", ec) &&
        std::filesystem::is_regular_file(p / "weights.bin", ec)) {
        return p;
    }
    if (std::filesystem::is_directory(p, ec)) {
        std::vector<std::filesystem::path> variants;
        for (const auto& entry : std::filesystem::directory_iterator(p, ec)) {
            if (!entry.is_directory(ec)) continue;
            const auto sub = entry.path();
            if (std::filesystem::is_regular_file(sub / "index.txt", ec) &&
                std::filesystem::is_regular_file(sub / "weights.bin", ec)) {
                variants.push_back(sub);
            }
        }
        std::sort(variants.begin(), variants.end());
        if (variants.size() == 1) {
            std::cerr << "Qwen4 auto-selected pack variant " << variants[0] << " inside " << p << '\n';
            return variants[0];
        }
        if (variants.size() > 1) {
            std::string names;
            for (std::size_t i = 0; i < variants.size(); ++i) {
                if (i) names += ", ";
                names += variants[i].filename().string();
            }
            throw std::invalid_argument(
                "multiple XeStream pack variants found in " + p.string() + " (" + names +
                "); pass --pack with a specific variant directory, e.g. --pack " + variants[0].string());
        }
    }
    return p;
}
} // namespace

Engine::Engine(const std::filesystem::path& pack, std::vector<sycl::device> devices, const Settings& settings)
    : impl_(std::make_unique<Impl>(resolve_pack_root(pack), std::move(devices), settings)) {}
Engine::~Engine() = default;

std::vector<float> Engine::prefill(std::size_t sequence, std::span<const std::uint32_t> tokens, bool logits) {
    auto out = impl_->forward_impl(sequence, tokens, {}, logits ? 1 : 0, false);
    impl_->prime_mtp_from_chunk(sequence, tokens);
    return out;
}

std::vector<float> Engine::prefill_multimodal(std::size_t sequence, std::span<const std::uint32_t> tokens,
                                              std::span<const float> vision_embeds, bool logits) {
    auto out = impl_->forward_impl(sequence, tokens, vision_embeds, logits ? 1 : 0, false);
    impl_->prime_mtp_from_chunk(sequence, tokens);
    return out;
}

std::vector<float> Engine::decode(std::span<const DecodeItem> items) {
    if (items.size() != 1) throw std::invalid_argument("Qwen4 decode currently supports 1 sequence per step");
    return impl_->forward_impl(items[0].sequence, {&items[0].token, 1}, {}, 1, false);
}

std::uint32_t Engine::decode_greedy(std::size_t sequence, std::uint32_t token) {
    return impl_->decode_greedy(sequence, token);
}

SpeculativeStep Engine::decode_speculative(std::size_t sequence, std::uint32_t expected_token) {
    return impl_->decode_speculative(sequence, expected_token);
}

SpeculativeGreedyStep Engine::decode_speculative_greedy(std::size_t sequence, std::uint32_t expected_token) {
    return impl_->decode_speculative_greedy(sequence, expected_token);
}

SpeculativeGreedyStep Engine::decode_speculative_sampled(std::size_t sequence, std::uint32_t expected_token,
                                                         const SpeculativeVerifyFn& verify_fn) {
    return impl_->decode_speculative_sampled(sequence, expected_token, verify_fn);
}

SpeculativeGreedyStep Engine::decode_speculative_sampled_fast(
    std::size_t sequence, std::uint32_t expected_token,
    float filter_margin, std::size_t min_k,
    const SpeculativeFilteredVerifyFn& fast_verify_fn,
    const SpeculativeVerifyFn& fallback_verify_fn) {
    return impl_->decode_speculative_sampled_fast(
        sequence, expected_token, filter_margin, min_k, fast_verify_fn, fallback_verify_fn);
}

std::vector<float> Engine::encode_vision(std::span<const float> patches,
                                         std::size_t grid_t, std::size_t grid_h, std::size_t grid_w) {
    if (!impl_->vision || !impl_->vision->active()) {
        throw std::runtime_error("Vision Encoder sidecar is not loaded");
    }
    return impl_->vision->encode(patches, grid_t, grid_h, grid_w);
}

bool Engine::mtp_enabled() const { return impl_->mtp && impl_->mtp->active(); }
bool Engine::vision_enabled() const { return impl_->vision && impl_->vision->active(); }
void Engine::reset_sequence(std::size_t sequence) { impl_->reset_sequence(sequence); }
std::shared_ptr<Engine::SequenceSnapshot> Engine::save_snapshot(std::size_t sequence) const {
    return impl_->save_snapshot(sequence);
}
void Engine::restore_snapshot(std::size_t sequence, const std::shared_ptr<SequenceSnapshot>& snapshot) {
    impl_->restore_snapshot(sequence, snapshot);
}
std::size_t Engine::snapshot_bytes(const std::shared_ptr<SequenceSnapshot>& snapshot) {
    return snapshot ? snapshot->total_bytes : 0;
}
std::size_t Engine::position(std::size_t sequence) const { return impl_->positions.at(sequence); }
Counters Engine::counters() const { return impl_->stats; }
void Engine::print_profile() const { impl_->print_profile(); }
void Engine::print_engram_stats() const { if (impl_->engram) impl_->engram->print_stats(); }

std::uint32_t greedy_token(std::span<const float> logits) {
    return static_cast<std::uint32_t>(std::max_element(logits.begin(), logits.end()) - logits.begin());
}

std::vector<sycl::device> arc_devices() {
    std::vector<sycl::device> result;
    for (const auto& p : sycl::platform::get_platforms()) {
        if (p.get_backend() != sycl::backend::ext_oneapi_level_zero) continue;
        for (const auto& gpu : p.get_devices(sycl::info::device_type::gpu)) {
            if (gpu.get_info<sycl::info::device::vendor_id>() == 0x8086 &&
                gpu.get_info<sycl::info::device::name>().find("Arc") != std::string::npos) {
                result.push_back(gpu);
            }
        }
    }
    return result;
}

} // namespace maya::qwen4
