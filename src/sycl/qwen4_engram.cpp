#include "qwen4_engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cerrno>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>

namespace maya::qwen4 {

namespace {

constexpr std::size_t kCols = 24;
constexpr std::size_t kHeadDim = 256;
constexpr std::size_t kEngramDim = kCols * kHeadDim; // 6144
constexpr std::size_t kHidden = 2048;
constexpr std::size_t kHcStreams = 4;
constexpr std::size_t kHcWidth = kHcStreams * kHidden; // 8192
constexpr std::size_t kQ4RowBytes = 144; // 8 blocks * 18 bytes
constexpr std::size_t kSuffixWindow = 8; // Causal UTF-8 Suffix Bridge window
constexpr std::size_t kMaxSequences = 4;
constexpr double kStatScale = 1000000.0;

inline float fp16_to_f32(std::uint16_t h) {
    const std::uint32_t sign = (h & 0x8000u) << 16;
    const std::uint32_t exp = (h >> 10) & 0x1Fu;
    const std::uint32_t mant = h & 0x03FFu;
    std::uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

inline void dequant_q4_0_row(const std::uint8_t* raw, float* dst) {
    for (int b = 0; b < 8; ++b) {
        const std::uint8_t* blk = raw + b * 18;
        std::uint16_t d16;
        std::memcpy(&d16, blk, 2);
        const float d = fp16_to_f32(d16);
        const std::uint8_t* qs = blk + 2;
        float* out = dst + b * 32;
        for (int i = 0; i < 16; ++i) {
            const int lo = static_cast<int>(qs[i] & 0x0Fu) - 8;
            const int hi = static_cast<int>(qs[i] >> 4) - 8;
            out[i] = static_cast<float>(lo) * d;
            out[i + 16] = static_cast<float>(hi) * d;
        }
    }
}

struct RowCache {
    std::vector<std::uint8_t> data;
    std::vector<std::uint64_t> keys;
    std::vector<std::uint8_t> ref;
    std::unordered_map<std::uint64_t, std::uint32_t> map;
    std::uint32_t hand = 0;

    void init(std::size_t cap) {
        if (cap < 1024) cap = 1024;
        data.resize(cap * kQ4RowBytes);
        keys.reserve(cap);
        ref.reserve(cap);
        map.reserve(cap);
    }

    const std::uint8_t* find(std::uint64_t key) {
        auto it = map.find(key);
        if (it == map.end()) return nullptr;
        ref[it->second] = 1;
        return data.data() + static_cast<std::size_t>(it->second) * kQ4RowBytes;
    }

    std::uint8_t* put(std::uint64_t key) {
        auto it = map.find(key);
        if (it != map.end()) {
            ref[it->second] = 1;
            return data.data() + static_cast<std::size_t>(it->second) * kQ4RowBytes;
        }
        std::uint32_t slot = 0;
        const std::size_t cap = data.size() / kQ4RowBytes;
        if (keys.size() < cap) {
            slot = static_cast<std::uint32_t>(keys.size());
            keys.push_back(key);
            ref.push_back(1);
        } else {
            while (ref[hand]) {
                ref[hand] = 0;
                hand = (hand + 1u) % static_cast<std::uint32_t>(cap);
            }
            slot = hand;
            hand = (hand + 1u) % static_cast<std::uint32_t>(cap);
            map.erase(keys[slot]);
            keys[slot] = key;
            ref[slot] = 1;
        }
        map.emplace(key, slot);
        return data.data() + static_cast<std::size_t>(slot) * kQ4RowBytes;
    }
};

} // namespace

struct EngramGraft::Impl {
    EngramConfig cfg;
    int table_fd = -1;
    std::uint64_t table_rows = 0;

    std::uint32_t ds4_vocab = 0;
    std::uint32_t target_vocab = 0;
    std::uint32_t pad_id = 2;
    float r2 = 0.0f;
    float v_rms_scale = 1.0f;

    std::array<std::uint64_t, kCols> primes{};
    std::array<std::uint64_t, kCols> offs{};
    std::array<std::uint64_t, 4> mults{};
    std::vector<std::uint32_t> token_map;

    // Causal UTF-8 Suffix Bridge tables
    std::vector<std::uint32_t> target_offs;
    std::string target_blob;
    std::string ds4_blob;
    std::unordered_map<std::string_view, std::uint32_t> ds4_str2id;
    std::size_t max_ds4_tok_len = 1;

    // Per-sequence rolling token history + MTP checkpoint lengths
    std::array<std::vector<std::uint32_t>, kMaxSequences> history;
    std::array<std::size_t, 5> ckpt_history_len{};

    // Small RAM clock cache for NVMe-resident engram_l1.q4_0
    RowCache cache;
    std::uint64_t cache_hits = 0;
    std::uint64_t cache_misses = 0;
    bool direct_io_active = false;

    // GPU buffers (W_K_graft, W_V_graft in row-wise INT8 + fp32 scales: ~25 MiB total)
    sycl::queue q_ref;
    float* wk_sc_dev = nullptr;       // [2048]
    std::int8_t* wk_q_dev = nullptr;  // [2048 * 6144]
    float* wv_sc_dev = nullptr;       // [2048]
    std::int8_t* wv_q_dev = nullptr;  // [2048 * 6144]
    std::int64_t* gpu_stats_dev = nullptr; // [4]: calls, active, sum_cos*1e6, sum_gate*1e6

    // Scratch GPU buffers
    std::size_t scratch_rows = 0;
    float* e_dev = nullptr;           // [rows, 6144]
    float* k_dev = nullptr;           // [rows, 2048]
    float* v_dev = nullptr;           // [rows, 2048]
    sycl::event last_apply_ev{};
    bool has_last_ev = false;

    Impl(sycl::queue& q, const EngramConfig& c) : cfg(c), q_ref(q) {
        std::ifstream f(cfg.graft_path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open engram graft file: " + cfg.graft_path.string());

        char magic[8]{};
        f.read(magic, 8);
        if (std::memcmp(magic, "QWEN4ENG", 8) != 0) {
            throw std::runtime_error("invalid engram_graft_qwen4.bin magic (expected QWEN4ENG)");
        }

        std::uint32_t hdr_u32[8]{};
        float hdr_f32[2]{};
        f.read(reinterpret_cast<char*>(hdr_u32), sizeof(hdr_u32));
        f.read(reinterpret_cast<char*>(hdr_f32), sizeof(hdr_f32));

        const std::uint32_t h_dim = hdr_u32[0];
        const std::uint32_t e_dim = hdr_u32[1];
        ds4_vocab = hdr_u32[2];
        target_vocab = hdr_u32[3];
        pad_id = hdr_u32[4];
        const std::uint32_t ds4_bridge_n = hdr_u32[5];
        const std::uint32_t target_blob_len = hdr_u32[6];
        const std::uint32_t ds4_blob_len = hdr_u32[7];
        r2 = hdr_f32[0];
        v_rms_scale = hdr_f32[1];

        if (h_dim != kHidden || e_dim != kEngramDim) {
            throw std::runtime_error("engram_graft_qwen4.bin dimension mismatch (expected 2048x6144)");
        }

        f.read(reinterpret_cast<char*>(primes.data()), sizeof(primes));
        f.read(reinterpret_cast<char*>(offs.data()), sizeof(offs));
        f.read(reinterpret_cast<char*>(mults.data()), sizeof(mults));

        token_map.resize(ds4_vocab);
        f.read(reinterpret_cast<char*>(token_map.data()), token_map.size() * sizeof(std::uint32_t));

        target_offs.resize(target_vocab + 1);
        f.read(reinterpret_cast<char*>(target_offs.data()), target_offs.size() * sizeof(std::uint32_t));
        target_blob.resize(target_blob_len);
        f.read(target_blob.data(), target_blob_len);

        std::vector<std::uint32_t> ds4_offs(ds4_bridge_n + 1);
        std::vector<std::uint32_t> ds4_ids(ds4_bridge_n);
        f.read(reinterpret_cast<char*>(ds4_offs.data()), ds4_offs.size() * sizeof(std::uint32_t));
        f.read(reinterpret_cast<char*>(ds4_ids.data()), ds4_ids.size() * sizeof(std::uint32_t));
        ds4_blob.resize(ds4_blob_len);
        f.read(ds4_blob.data(), ds4_blob_len);

        ds4_str2id.reserve(ds4_bridge_n * 2);
        for (std::uint32_t i = 0; i < ds4_bridge_n; ++i) {
            const std::size_t off = ds4_offs[i];
            const std::size_t len = ds4_offs[i + 1] - off;
            if (len > 0) {
                ds4_str2id.emplace(std::string_view(ds4_blob.data() + off, len), ds4_ids[i]);
                if (len > max_ds4_tok_len) max_ds4_tok_len = len;
            }
        }

        std::vector<float> wk_sc(kHidden), wv_sc(kHidden);
        std::vector<std::int8_t> wk_q(kHidden * kEngramDim), wv_q(kHidden * kEngramDim);
        f.read(reinterpret_cast<char*>(wk_sc.data()), wk_sc.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(wk_q.data()), wk_q.size());
        f.read(reinterpret_cast<char*>(wv_sc.data()), wv_sc.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(wv_q.data()), wv_q.size());
        if (!f) throw std::runtime_error("truncated engram_graft_qwen4.bin");

        table_fd = -1;
        direct_io_active = false;
#if defined(__linux__) && defined(O_DIRECT)
        if (cfg.direct_io) {
            table_fd = ::open(cfg.table_path.c_str(), O_RDONLY | O_DIRECT | O_CLOEXEC);
            if (table_fd >= 0) {
                direct_io_active = true;
            } else {
                std::cerr << "[qwen4-engram] O_DIRECT open failed (" << std::strerror(errno)
                          << "), falling back to buffered pread\n";
            }
        }
#endif
        if (table_fd < 0) {
            table_fd = ::open(cfg.table_path.c_str(), O_RDONLY | O_CLOEXEC);
        }
        if (table_fd < 0) {
            throw std::runtime_error("cannot open engram table: " + cfg.table_path.string());
        }
        const off_t sz = ::lseek(table_fd, 0, SEEK_END);
        table_rows = static_cast<std::uint64_t>(sz) / kQ4RowBytes;

        const std::size_t cache_rows = (cfg.cache_mib * 1024ull * 1024ull) / kQ4RowBytes;
        cache.init(cache_rows);

        wk_sc_dev = sycl::malloc_device<float>(kHidden, q);
        wk_q_dev = sycl::malloc_device<std::int8_t>(kHidden * kEngramDim, q);
        wv_sc_dev = sycl::malloc_device<float>(kHidden, q);
        wv_q_dev = sycl::malloc_device<std::int8_t>(kHidden * kEngramDim, q);
        gpu_stats_dev = sycl::malloc_device<std::int64_t>(4, q);
        q.memcpy(wk_sc_dev, wk_sc.data(), kHidden * sizeof(float));
        q.memcpy(wk_q_dev, wk_q.data(), kHidden * kEngramDim);
        q.memcpy(wv_sc_dev, wv_sc.data(), kHidden * sizeof(float));
        q.memcpy(wv_q_dev, wv_q.data(), kHidden * kEngramDim);
        q.fill(gpu_stats_dev, std::int64_t{0}, 4);
        q.wait();

        std::cerr << "[qwen4-engram] Loaded graft " << cfg.graft_path.filename().string()
                  << " (R^2=" << std::fixed << std::setprecision(4) << r2
                  << ", table_rows=" << table_rows
                  << ", nvme_cache=" << cfg.cache_mib << " MiB"
                  << (direct_io_active ? ", O_DIRECT" : "")
                  << ", alpha0=" << std::setprecision(2) << cfg.alpha0
                  << ", tau=" << cfg.tau
                  << (cfg.shuffled ? ", SHUFFLED-CONTROL" : "") << ")\n";
    }

    ~Impl() {
        if (table_fd >= 0) ::close(table_fd);
        if (has_last_ev) last_apply_ev.wait();
        if (wk_sc_dev) sycl::free(wk_sc_dev, q_ref);
        if (wk_q_dev) sycl::free(wk_q_dev, q_ref);
        if (wv_sc_dev) sycl::free(wv_sc_dev, q_ref);
        if (wv_q_dev) sycl::free(wv_q_dev, q_ref);
        if (gpu_stats_dev) sycl::free(gpu_stats_dev, q_ref);
        if (e_dev) sycl::free(e_dev, q_ref);
        if (k_dev) sycl::free(k_dev, q_ref);
        if (v_dev) sycl::free(v_dev, q_ref);
    }

    void ensure_scratch(sycl::queue& q, std::size_t rows) {
        if (rows <= scratch_rows) return;
        if (has_last_ev) {
            last_apply_ev.wait();
            has_last_ev = false;
        }
        if (e_dev) sycl::free(e_dev, q);
        if (k_dev) sycl::free(k_dev, q);
        if (v_dev) sycl::free(v_dev, q);
        scratch_rows = rows;
        e_dev = sycl::malloc_device<float>(rows * kEngramDim, q);
        k_dev = sycl::malloc_device<float>(rows * kHidden, q);
        v_dev = sycl::malloc_device<float>(rows * kHidden, q);
    }

    void suffix_bridge(const std::vector<std::uint32_t>& seq_hist, std::size_t end_idx,
                       std::vector<std::uint32_t>& out_ctoks) const {
        out_ctoks.clear();
        const std::size_t start = (end_idx > kSuffixWindow) ? (end_idx - kSuffixWindow) : 0;
        std::string utf8;
        utf8.reserve(96);
        for (std::size_t i = start; i < end_idx; ++i) {
            const std::uint32_t tid = seq_hist[i];
            if (tid < target_vocab) {
                const std::uint32_t o0 = target_offs[tid];
                const std::uint32_t o1 = target_offs[tid + 1];
                if (o1 > o0) utf8.append(target_blob.data() + o0, o1 - o0);
            }
        }
        std::size_t p = 0;
        while (p < utf8.size()) {
            const std::size_t max_l = std::min(max_ds4_tok_len, utf8.size() - p);
            std::uint32_t matched_id = pad_id;
            std::size_t matched_len = 0;
            for (std::size_t l = max_l; l >= 1; --l) {
                auto it = ds4_str2id.find(std::string_view(utf8.data() + p, l));
                if (it != ds4_str2id.end()) {
                    matched_id = it->second;
                    matched_len = l;
                    break;
                }
            }
            if (matched_len == 0) {
                ++p;
                continue;
            }
            const std::uint32_t cid = (matched_id < ds4_vocab) ? token_map[matched_id] : pad_id;
            out_ctoks.push_back(cid);
            p += matched_len;
        }
    }

    struct PendingRead {
        std::uint64_t row_id;
        std::uint8_t* cache_slot;
        float* dst_head;
    };

    void fetch_host(std::size_t sequence, std::span<const std::uint32_t> tokens,
                    std::vector<float>& e_host, bool save_checkpoints) {
        const std::size_t rows = tokens.size();
        e_host.resize(rows * kEngramDim);
        if (rows == 0) return;

        auto& seq_hist = history[sequence];
        std::vector<std::uint32_t> ctoks;
        ctoks.reserve(16);
        std::vector<PendingRead> misses;
        misses.reserve(rows * kCols);

        for (std::size_t r = 0; r < rows; ++r) {
            seq_hist.push_back(tokens[r]);
            if (save_checkpoints && r + 1 < rows && r < ckpt_history_len.size()) {
                ckpt_history_len[r] = seq_hist.size();
            }
            suffix_bridge(seq_hist, seq_hist.size(), ctoks);
            float* dst6144 = e_host.data() + r * kEngramDim;
            if (ctoks.size() < 2) {
                std::memset(dst6144, 0, kEngramDim * sizeof(float));
                continue;
            }
            const std::size_t last = ctoks.size() - 1;
            std::int64_t prod[4];
            for (int s = 0; s < 4; ++s) {
                const std::int64_t tk = (last >= static_cast<std::size_t>(s))
                                            ? static_cast<std::int64_t>(ctoks[last - s])
                                            : static_cast<std::int64_t>(pad_id);
                prod[s] = static_cast<std::int64_t>(static_cast<std::uint64_t>(tk) * mults[s]);
            }
            std::int64_t rolling = prod[0];
            if (cfg.shuffled) {
                rolling ^= static_cast<std::int64_t>(0x9e3779b97f4a7c15ULL);
            }
            for (int n = 1; n < 4; ++n) {
                rolling ^= prod[n];
                for (int h = 0; h < 8; ++h) {
                    const int c = (n - 1) * 8 + h;
                    std::int64_t rem = rolling % static_cast<std::int64_t>(primes[c]);
                    if (rem < 0) rem += static_cast<std::int64_t>(primes[c]);
                    const std::uint64_t row_id = static_cast<std::uint64_t>(rem) + offs[c];
                    if (row_id >= table_rows) {
                        std::memset(dst6144 + c * kHeadDim, 0, kHeadDim * sizeof(float));
                        continue;
                    }
                    const std::uint8_t* raw = cache.find(row_id);
                    if (raw) {
                        ++cache_hits;
                        dequant_q4_0_row(raw, dst6144 + c * kHeadDim);
                    } else {
                        ++cache_misses;
                        std::uint8_t* dst_raw = cache.put(row_id);
                        misses.push_back(PendingRead{row_id, dst_raw, dst6144 + c * kHeadDim});
                    }
                }
            }
        }

        // Parallel NVMe pread across up to 8 threads
        if (!misses.empty()) {
            const auto read_one = [&](const PendingRead& m, std::uint8_t* aligned_buf) {
                const std::uint64_t byte_off = m.row_id * kQ4RowBytes;
                if (direct_io_active) {
                    const std::uint64_t a0 = byte_off & ~4095ull;
                    const std::size_t skip = static_cast<std::size_t>(byte_off - a0);
                    const std::size_t want = ((skip + kQ4RowBytes + 4095ull) & ~4095ull);
                    const ssize_t got = ::pread(table_fd, aligned_buf, want, static_cast<off_t>(a0));
                    if (got >= static_cast<ssize_t>(skip + kQ4RowBytes)) {
                        std::memcpy(m.cache_slot, aligned_buf + skip, kQ4RowBytes);
                    } else {
                        std::memset(m.cache_slot, 0, kQ4RowBytes);
                    }
                } else {
                    const ssize_t got = ::pread(table_fd, m.cache_slot, kQ4RowBytes,
                                                static_cast<off_t>(byte_off));
                    if (got != static_cast<ssize_t>(kQ4RowBytes)) std::memset(m.cache_slot, 0, kQ4RowBytes);
                }
                dequant_q4_0_row(m.cache_slot, m.dst_head);
            };
            const std::size_t n_miss = misses.size();
            const std::size_t n_th = std::min<std::size_t>(8, n_miss);
            if (n_th <= 1) {
                alignas(4096) std::uint8_t aligned_buf[8192];
                for (const auto& m : misses) read_one(m, aligned_buf);
            } else {
                std::vector<std::thread> workers;
                workers.reserve(n_th);
                for (std::size_t t = 0; t < n_th; ++t) {
                    const std::size_t i0 = (n_miss * t) / n_th;
                    const std::size_t i1 = (n_miss * (t + 1)) / n_th;
                    workers.emplace_back([&, i0, i1]() {
                        alignas(4096) std::uint8_t aligned_buf[8192];
                        for (std::size_t i = i0; i < i1; ++i) read_one(misses[i], aligned_buf);
                    });
                }
                for (auto& w : workers) w.join();
            }
        }
    }

    sycl::event apply_streams(sycl::queue& q, const std::vector<float>& e_host, std::size_t rows,
                              float* streams_dev, const std::vector<sycl::event>& deps) {
        ensure_scratch(q, rows);
        std::vector<sycl::event> up_deps;
        if (has_last_ev) up_deps.push_back(last_apply_ev);
        auto up_ev = q.memcpy(e_dev, e_host.data(), rows * kEngramDim * sizeof(float), up_deps);

        // 1. Project e_dev [rows, 6144] -> k_dev [rows, 2048] and v_dev [rows, 2048]
        const float* e_ptr = e_dev;
        const float* wk_sc = wk_sc_dev;
        const std::int8_t* wk_q = wk_q_dev;
        const float* wv_sc = wv_sc_dev;
        const std::int8_t* wv_q = wv_q_dev;
        float* k_ptr = k_dev;
        float* v_ptr = v_dev;

        constexpr std::size_t kSg = 16;
        constexpr std::size_t kWg = 256; // 16 channels per workgroup
        const std::size_t num_wg_o = (kHidden + (kWg / kSg) - 1) / (kWg / kSg);
        auto proj_ev = q.submit([&](sycl::handler& h) {
            h.depends_on(up_ev);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(rows, num_wg_o * kWg), sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> it) [[sycl::reqd_sub_group_size(16)]] {
                    const std::size_t r = it.get_global_id(0);
                    const auto sg = it.get_sub_group();
                    const std::size_t o = it.get_global_id(1) / kSg;
                    if (o >= kHidden) return;
                    const std::size_t lane = sg.get_local_linear_id();

                    const float* er = e_ptr + r * kEngramDim;
                    const std::int8_t* wk_row = wk_q + o * kEngramDim;
                    const std::int8_t* wv_row = wv_q + o * kEngramDim;

                    float acc_k = 0.0f;
                    float acc_v = 0.0f;
                    for (std::size_t i = lane; i < kEngramDim; i += kSg) {
                        const float ev = er[i];
                        acc_k += ev * static_cast<float>(wk_row[i]);
                        acc_v += ev * static_cast<float>(wv_row[i]);
                    }
                    acc_k = sycl::reduce_over_group(sg, acc_k, sycl::plus<float>());
                    acc_v = sycl::reduce_over_group(sg, acc_v, sycl::plus<float>());
                    if (lane == 0) {
                        k_ptr[r * kHidden + o] = acc_k * wk_sc[o];
                        v_ptr[r * kHidden + o] = acc_v * wv_sc[o];
                    }
                });
        });

        // 2. M4-Sparse sentinel gate on Qwen4 4-stream residual [rows, 4, 2048]
        const float tau = cfg.tau;
        const float alpha0 = cfg.alpha0;
        std::int64_t* st_dev = gpu_stats_dev;
        std::vector<sycl::event> gate_deps = deps;
        gate_deps.push_back(proj_ev);
        auto gate_ev = q.submit([&](sycl::handler& h) {
            h.depends_on(gate_deps);
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(rows, 256), sycl::range<2>(1, 256)),
                [=](sycl::nd_item<2> it) {
                    const std::size_t r = it.get_global_id(0);
                    const std::size_t tid = it.get_local_id(1);
                    const auto g = it.get_group();
                    float* s0 = streams_dev + r * kHcWidth;
                    float* s1 = s0 + kHidden;
                    float* s2 = s1 + kHidden;
                    float* s3 = s2 + kHidden;
                    const float* kr = k_ptr + r * kHidden;
                    const float* vr = v_ptr + r * kHidden;

                    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
                    for (std::size_t i = tid; i < kHidden; i += 256) {
                        const float hv = 0.25f * (s0[i] + s1[i] + s2[i] + s3[i]);
                        const float kv = kr[i];
                        sh += hv * hv;
                        sk += kv * kv;
                        sd += hv * kv;
                    }
                    sh = sycl::reduce_over_group(g, sh, sycl::plus<float>());
                    sk = sycl::reduce_over_group(g, sk, sycl::plus<float>());
                    sd = sycl::reduce_over_group(g, sd, sycl::plus<float>());

                    const float denom = sycl::sqrt(sh * sk) + 1e-8f;
                    const float cos_sim = (sk > 1e-10f) ? (sd / denom) : 0.0f;
                    const float gate = (cos_sim > tau) ? ((cos_sim - tau) * alpha0) : 0.0f;

                    if (tid == 0) {
                        auto atomic_add_i64 = [](std::int64_t* ptr, std::int64_t val) {
                            sycl::atomic_ref<std::int64_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>
                                ref(*ptr);
                            ref.fetch_add(val);
                        };
                        atomic_add_i64(&st_dev[0], 1);
                        if (gate > 0.0f) atomic_add_i64(&st_dev[1], 1);
                        atomic_add_i64(&st_dev[2], static_cast<std::int64_t>(cos_sim * 1000000.0f));
                        atomic_add_i64(&st_dev[3], static_cast<std::int64_t>(gate * 1000000.0f));
                    }
                    if (gate > 0.0f) {
                        for (std::size_t i = tid; i < kHidden; i += 256) {
                            const float dv = gate * vr[i];
                            s0[i] += dv;
                            s1[i] += dv;
                            s2[i] += dv;
                            s3[i] += dv;
                        }
                    }
                });
        });
        last_apply_ev = gate_ev;
        has_last_ev = true;
        return gate_ev;
    }

    EngramStats read_stats() const {
        EngramStats out;
        out.cache_hits = cache_hits;
        out.cache_misses = cache_misses;
        if (gpu_stats_dev) {
            std::int64_t raw[4]{0, 0, 0, 0};
            sycl::queue q_tmp = q_ref;
            q_tmp.memcpy(raw, gpu_stats_dev, sizeof(raw)).wait();
            out.calls = static_cast<std::uint64_t>(raw[0]);
            out.active = static_cast<std::uint64_t>(raw[1]);
            out.sum_cos = static_cast<double>(raw[2]) / kStatScale;
            out.sum_gate = static_cast<double>(raw[3]) / kStatScale;
        }
        return out;
    }
};

EngramGraft::EngramGraft(sycl::queue& q, const EngramConfig& cfg)
    : impl_(std::make_unique<Impl>(q, cfg)) {}

EngramGraft::~EngramGraft() = default;

void EngramGraft::reset(std::size_t sequence) {
    if (sequence < kMaxSequences) impl_->history[sequence].clear();
}

std::vector<std::uint32_t> EngramGraft::save_state(std::size_t sequence) const {
    if (sequence >= kMaxSequences) return {};
    return impl_->history[sequence];
}

void EngramGraft::restore_state(std::size_t sequence, const std::vector<std::uint32_t>& state) {
    if (sequence < kMaxSequences) impl_->history[sequence] = state;
}

void EngramGraft::restore_checkpoint(std::size_t sequence, std::size_t slot) {
    if (sequence < kMaxSequences && slot < impl_->ckpt_history_len.size()) {
        const std::size_t len = impl_->ckpt_history_len[slot];
        if (len < impl_->history[sequence].size()) {
            impl_->history[sequence].resize(len);
        }
    }
}

void EngramGraft::fetch_host(std::size_t sequence, std::span<const std::uint32_t> tokens,
                             std::vector<float>& e_host, bool save_checkpoints) {
    impl_->fetch_host(sequence, tokens, e_host, save_checkpoints);
}

sycl::event EngramGraft::apply_streams(sycl::queue& q, const std::vector<float>& e_host,
                                       std::size_t rows, float* streams_dev,
                                       const std::vector<sycl::event>& deps) {
    return impl_->apply_streams(q, e_host, rows, streams_dev, deps);
}

EngramStats EngramGraft::stats() const {
    return impl_->read_stats();
}

void EngramGraft::print_stats() const {
    const auto s = impl_->read_stats();
    if (s.calls == 0) return;
    const double active_pct = 100.0 * static_cast<double>(s.active) / static_cast<double>(s.calls);
    const double mean_cos = s.sum_cos / static_cast<double>(s.calls);
    const double mean_gate = s.sum_gate / static_cast<double>(s.calls);
    const double hit_pct = (s.cache_hits + s.cache_misses) > 0
                               ? 100.0 * static_cast<double>(s.cache_hits) /
                                     static_cast<double>(s.cache_hits + s.cache_misses)
                               : 0.0;
    std::cerr << std::fixed << std::setprecision(4)
              << "[qwen4-engram] calls=" << s.calls
              << " active=" << s.active << " (" << std::setprecision(1) << active_pct << "%)"
              << " mean_cos=" << std::setprecision(4) << mean_cos
              << " mean_gate=" << mean_gate
              << " cache_hit=" << std::setprecision(1) << hit_pct << "%\n";
}

} // namespace maya::qwen4
