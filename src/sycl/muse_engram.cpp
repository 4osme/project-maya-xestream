#include "muse_engram.hpp"

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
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

namespace maya::muse {

namespace {

constexpr std::size_t kCols = 24;
constexpr std::size_t kHeadDim = 256;
constexpr std::size_t kEngramDim = kCols * kHeadDim; // 6144
constexpr std::size_t kHidden = 6656;
constexpr std::size_t kQ4RowBytes = 144; // 8 blocks * 18 bytes
constexpr std::size_t kSuffixWindow = 8; // NemoSand Causal UTF-8 Suffix Bridge window
constexpr std::size_t kCacheCap = 65536; // ~9.4 MB RAM clock cache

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
    std::uint32_t muse_vocab = 0;
    std::uint32_t pad_id = 2;
    float r2 = 0.0f;
    float v_rms_scale = 1.0f;

    std::array<std::uint64_t, kCols> primes{};
    std::array<std::uint64_t, kCols> offs{};
    std::array<std::uint64_t, 4> mults{};
    std::vector<std::uint32_t> token_map;

    // Causal UTF-8 Suffix Bridge tables
    std::vector<std::uint32_t> muse_offs;
    std::string muse_blob;
    std::string ds4_blob;
    std::unordered_map<std::string_view, std::uint32_t> ds4_str2id;
    std::size_t max_ds4_tok_len = 1;

    // Rolling Muse token history
    std::vector<std::uint32_t> history;

    // CPU row cache for engram_l1.q4_0
    RowCache cache;

    // GPU buffers (W_K_graft, W_V_graft in row-wise INT8 + fp32 scales)
    sycl::queue* q_ptr = nullptr;
    float* wk_sc_dev = nullptr;       // [6656]
    std::int8_t* wk_q_dev = nullptr;  // [6656 * 6144]
    float* wv_sc_dev = nullptr;       // [6656]
    std::int8_t* wv_q_dev = nullptr;  // [6656 * 6144]

    // Scratch GPU buffers for up to 64 rows
    std::size_t scratch_rows = 0;
    float* e_dev = nullptr;           // [rows, 6144]
    float* k_dev = nullptr;           // [rows, 6656]
    float* v_dev = nullptr;           // [rows, 6656]
    float* cos_dev = nullptr;         // [rows]
    float* gate_dev = nullptr;        // [rows]

    EngramStats stats;

    Impl(sycl::queue& q, const EngramConfig& c) : cfg(c), q_ptr(&q) {
        std::ifstream f(cfg.graft_path, std::ios::binary);
        if (!f) throw std::runtime_error("cannot open engram graft file: " + cfg.graft_path.string());

        char magic[8]{};
        f.read(magic, 8);
        if (std::memcmp(magic, "MUSEENG1", 8) != 0) {
            throw std::runtime_error("invalid engram_graft.bin magic (expected MUSEENG1)");
        }

        std::uint32_t hdr_u32[8]{};
        float hdr_f32[2]{};
        f.read(reinterpret_cast<char*>(hdr_u32), sizeof(hdr_u32));
        f.read(reinterpret_cast<char*>(hdr_f32), sizeof(hdr_f32));

        const std::uint32_t h_dim = hdr_u32[0];
        const std::uint32_t e_dim = hdr_u32[1];
        ds4_vocab = hdr_u32[2];
        muse_vocab = hdr_u32[3];
        pad_id = hdr_u32[4];
        const std::uint32_t ds4_bridge_n = hdr_u32[5];
        const std::uint32_t muse_blob_len = hdr_u32[6];
        const std::uint32_t ds4_blob_len = hdr_u32[7];
        r2 = hdr_f32[0];
        v_rms_scale = hdr_f32[1];

        if (h_dim != kHidden || e_dim != kEngramDim) {
            throw std::runtime_error("engram_graft.bin dimension mismatch");
        }

        f.read(reinterpret_cast<char*>(primes.data()), sizeof(primes));
        f.read(reinterpret_cast<char*>(offs.data()), sizeof(offs));
        f.read(reinterpret_cast<char*>(mults.data()), sizeof(mults));

        token_map.resize(ds4_vocab);
        f.read(reinterpret_cast<char*>(token_map.data()), token_map.size() * sizeof(std::uint32_t));

        muse_offs.resize(muse_vocab + 1);
        f.read(reinterpret_cast<char*>(muse_offs.data()), muse_offs.size() * sizeof(std::uint32_t));
        muse_blob.resize(muse_blob_len);
        f.read(muse_blob.data(), muse_blob_len);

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
        if (!f) throw std::runtime_error("truncated engram_graft.bin");

        // Open engram_l1.q4_0
        table_fd = ::open(cfg.table_path.c_str(), O_RDONLY);
        if (table_fd < 0) {
            throw std::runtime_error("cannot open engram table: " + cfg.table_path.string());
        }
        const off_t sz = ::lseek(table_fd, 0, SEEK_END);
        table_rows = static_cast<std::uint64_t>(sz) / kQ4RowBytes;

        cache.init(kCacheCap);

        // Upload W_K_graft & W_V_graft (~78 MiB total) to GPU 0
        wk_sc_dev = sycl::malloc_device<float>(kHidden, q);
        wk_q_dev = sycl::malloc_device<std::int8_t>(kHidden * kEngramDim, q);
        wv_sc_dev = sycl::malloc_device<float>(kHidden, q);
        wv_q_dev = sycl::malloc_device<std::int8_t>(kHidden * kEngramDim, q);
        q.memcpy(wk_sc_dev, wk_sc.data(), kHidden * sizeof(float));
        q.memcpy(wk_q_dev, wk_q.data(), kHidden * kEngramDim);
        q.memcpy(wv_sc_dev, wv_sc.data(), kHidden * sizeof(float));
        q.memcpy(wv_q_dev, wv_q.data(), kHidden * kEngramDim);
        q.wait();

        std::cerr << "[muse-engram] Loaded graft " << cfg.graft_path.filename().string()
                  << " (R^2=" << std::fixed << std::setprecision(4) << r2
                  << ", table_rows=" << table_rows
                  << ", alpha0=" << std::setprecision(2) << cfg.alpha0
                  << ", tau=" << cfg.tau
                  << (cfg.shuffled ? ", SHUFFLED-CONTROL" : "") << ")\n";
    }

    ~Impl() {
        if (table_fd >= 0) ::close(table_fd);
        if (q_ptr) {
            if (wk_sc_dev) sycl::free(wk_sc_dev, *q_ptr);
            if (wk_q_dev) sycl::free(wk_q_dev, *q_ptr);
            if (wv_sc_dev) sycl::free(wv_sc_dev, *q_ptr);
            if (wv_q_dev) sycl::free(wv_q_dev, *q_ptr);
            if (e_dev) sycl::free(e_dev, *q_ptr);
            if (k_dev) sycl::free(k_dev, *q_ptr);
            if (v_dev) sycl::free(v_dev, *q_ptr);
            if (cos_dev) sycl::free(cos_dev, *q_ptr);
            if (gate_dev) sycl::free(gate_dev, *q_ptr);
        }
    }

    void ensure_scratch(sycl::queue& q, std::size_t rows) {
        if (rows <= scratch_rows) return;
        if (e_dev) sycl::free(e_dev, q);
        if (k_dev) sycl::free(k_dev, q);
        if (v_dev) sycl::free(v_dev, q);
        if (cos_dev) sycl::free(cos_dev, q);
        if (gate_dev) sycl::free(gate_dev, q);
        scratch_rows = rows;
        e_dev = sycl::malloc_device<float>(rows * kEngramDim, q);
        k_dev = sycl::malloc_device<float>(rows * kHidden, q);
        v_dev = sycl::malloc_device<float>(rows * kHidden, q);
        cos_dev = sycl::malloc_device<float>(rows, q);
        gate_dev = sycl::malloc_device<float>(rows, q);
    }

    // Causal UTF-8 Suffix Bridge: map last <=8 Muse tokens -> DS4 canonical token IDs
    void suffix_bridge(std::size_t end_idx, std::vector<std::uint32_t>& out_ctoks) const {
        out_ctoks.clear();
        const std::size_t start = (end_idx > kSuffixWindow) ? (end_idx - kSuffixWindow) : 0;
        std::string utf8;
        utf8.reserve(96);
        for (std::size_t i = start; i < end_idx; ++i) {
            const std::uint32_t tid = history[i];
            if (tid < muse_vocab) {
                const std::uint32_t o0 = muse_offs[tid];
                const std::uint32_t o1 = muse_offs[tid + 1];
                if (o1 > o0) utf8.append(muse_blob.data() + o0, o1 - o0);
            }
        }
        // Greedy longest-match tokenization into DS4 vocab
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

    void fetch_engram_batch(std::span<const std::uint32_t> tokens, float* e_host) {
        const std::size_t rows = tokens.size();
        std::vector<std::uint32_t> ctoks;
        ctoks.reserve(16);
        std::vector<PendingRead> misses;
        misses.reserve(rows * kCols);

        for (std::size_t r = 0; r < rows; ++r) {
            history.push_back(tokens[r]);
            suffix_bridge(history.size(), ctoks);
            float* dst6144 = e_host + r * kEngramDim;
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
                        ++stats.cache_hits;
                        dequant_q4_0_row(raw, dst6144 + c * kHeadDim);
                    } else {
                        ++stats.cache_misses;
                        std::uint8_t* dst_raw = cache.put(row_id);
                        misses.push_back(PendingRead{row_id, dst_raw, dst6144 + c * kHeadDim});
                    }
                }
            }
        }

        // Parallel pread across 8 threads to saturate NVMe queue depth!
        if (!misses.empty()) {
            const std::size_t n_miss = misses.size();
            const std::size_t n_th = std::min<std::size_t>(8, n_miss);
            if (n_th <= 1) {
                for (const auto& m : misses) {
                    const ssize_t got = ::pread(table_fd, m.cache_slot, kQ4RowBytes,
                                                static_cast<off_t>(m.row_id * kQ4RowBytes));
                    if (got != static_cast<ssize_t>(kQ4RowBytes)) std::memset(m.cache_slot, 0, kQ4RowBytes);
                    dequant_q4_0_row(m.cache_slot, m.dst_head);
                }
            } else {
                std::vector<std::thread> workers;
                workers.reserve(n_th);
                for (std::size_t t = 0; t < n_th; ++t) {
                    const std::size_t i0 = (n_miss * t) / n_th;
                    const std::size_t i1 = (n_miss * (t + 1)) / n_th;
                    workers.emplace_back([&, i0, i1]() {
                        for (std::size_t i = i0; i < i1; ++i) {
                            const auto& m = misses[i];
                            const ssize_t got = ::pread(table_fd, m.cache_slot, kQ4RowBytes,
                                                        static_cast<off_t>(m.row_id * kQ4RowBytes));
                            if (got != static_cast<ssize_t>(kQ4RowBytes)) std::memset(m.cache_slot, 0, kQ4RowBytes);
                            dequant_q4_0_row(m.cache_slot, m.dst_head);
                        }
                    });
                }
                for (auto& w : workers) w.join();
            }
        }
    }

    void apply(sycl::queue& q, std::span<const std::uint32_t> tokens, float* hidden_dev) {
        const std::size_t rows = tokens.size();
        if (rows == 0) return;

        ensure_scratch(q, rows);
        std::vector<float> e_host(rows * kEngramDim);
        fetch_engram_batch(tokens, e_host.data());

        q.memcpy(e_dev, e_host.data(), e_host.size() * sizeof(float));

        // 1. Project e_dev [rows, 6144] -> k_dev [rows, 6656] and v_dev [rows, 6656]
        const float* e_ptr = e_dev;
        const float* wk_sc = wk_sc_dev;
        const std::int8_t* wk_q = wk_q_dev;
        const float* wv_sc = wv_sc_dev;
        const std::int8_t* wv_q = wv_q_dev;
        float* k_ptr = k_dev;
        float* v_ptr = v_dev;

        // 1 subgroup (16 lanes) per output channel o in [0, 6656)
        constexpr std::size_t kSg = 16;
        constexpr std::size_t kWg = 256; // 16 channels per workgroup
        const std::size_t num_wg_o = (kHidden + (kWg / kSg) - 1) / (kWg / kSg);
        q.submit([&](sycl::handler& h) {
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

        // 2. NemoSand M4-Sparse sentinel gate: g = cos(h, k), gate = max(0, g - tau) * alpha0, h += gate * v
        const float tau = cfg.tau;
        const float alpha0 = cfg.alpha0;
        float* cos_out = cos_dev;
        float* gate_out = gate_dev;
        q.submit([&](sycl::handler& h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(rows, 256), sycl::range<2>(1, 256)),
                [=](sycl::nd_item<2> it) {
                    const std::size_t r = it.get_global_id(0);
                    const std::size_t tid = it.get_local_id(1);
                    const auto g = it.get_group();
                    float* hr = hidden_dev + r * kHidden;
                    const float* kr = k_ptr + r * kHidden;
                    const float* vr = v_ptr + r * kHidden;

                    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
                    for (std::size_t i = tid; i < kHidden; i += 256) {
                        const float hv = hr[i];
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
                        cos_out[r] = cos_sim;
                        gate_out[r] = gate;
                    }
                    if (gate > 0.0f) {
                        for (std::size_t i = tid; i < kHidden; i += 256) {
                            hr[i] += gate * vr[i];
                        }
                    }
                });
        });

        // Read back tiny scalar stats (rows floats)
        std::vector<float> h_cos(rows), h_gate(rows);
        q.memcpy(h_cos.data(), cos_dev, rows * sizeof(float));
        q.memcpy(h_gate.data(), gate_dev, rows * sizeof(float));
        q.wait();
        for (std::size_t r = 0; r < rows; ++r) {
            ++stats.calls;
            stats.sum_cos += h_cos[r];
            stats.sum_gate += h_gate[r];
            if (h_gate[r] > 0.0f) ++stats.active;
        }
    }
};

EngramGraft::EngramGraft(sycl::queue& q, const EngramConfig& cfg)
    : impl_(std::make_unique<Impl>(q, cfg)) {}

EngramGraft::~EngramGraft() = default;

void EngramGraft::reset() {
    impl_->history.clear();
}

void EngramGraft::rollback(std::size_t new_pos) {
    if (new_pos < impl_->history.size()) {
        impl_->history.resize(new_pos);
    }
}

void EngramGraft::apply_layer1(sycl::queue& q, std::span<const std::uint32_t> tokens, float* hidden_dev) {
    impl_->apply(q, tokens, hidden_dev);
}

EngramStats EngramGraft::stats() const noexcept {
    return impl_->stats;
}

void EngramGraft::print_stats() const {
    const auto& s = impl_->stats;
    if (s.calls == 0) return;
    const double active_pct = 100.0 * static_cast<double>(s.active) / static_cast<double>(s.calls);
    const double mean_cos = s.sum_cos / static_cast<double>(s.calls);
    const double mean_gate = s.sum_gate / static_cast<double>(s.calls);
    const double hit_pct = (s.cache_hits + s.cache_misses) > 0
                               ? 100.0 * static_cast<double>(s.cache_hits) /
                                     static_cast<double>(s.cache_hits + s.cache_misses)
                               : 0.0;
    std::cerr << std::fixed << std::setprecision(4)
              << "[muse-engram] calls=" << s.calls
              << " active=" << s.active << " (" << std::setprecision(1) << active_pct << "%)"
              << " mean_cos=" << std::setprecision(4) << mean_cos
              << " mean_gate=" << mean_gate
              << " cache_hit=" << std::setprecision(1) << hit_pct << "%\n";
}

} // namespace maya::muse
