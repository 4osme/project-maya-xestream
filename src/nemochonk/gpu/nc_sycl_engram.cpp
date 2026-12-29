#include "nc_sycl_engram.h"

#include <sycl/ext/intel/esimd.hpp>
#include <sycl/sycl.hpp>

#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <unordered_map>
#include <vector>

namespace nc_sycl_engram {
namespace {

namespace es = sycl::ext::intel::esimd;

constexpr size_t kCols = 24;
constexpr size_t kHeadDim = 256;
constexpr size_t kEngramDim = kCols * kHeadDim;  // 6144
constexpr size_t kQ6KRowBytes = 210;
constexpr size_t kSuffixWindow = 8;
constexpr size_t kCacheCap = 262144;  // ~55 MB RAM Clock RowCache
constexpr double kStatScale = 1000000.0;

inline float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    const uint32_t mant = h & 0x03FFu;
    uint32_t bits = 0;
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

inline void dequant_q6_k_row(const uint8_t * b, float * y) {
    const uint16_t d16 = static_cast<uint16_t>(b[208] | (b[209] << 8));
    const float d = fp16_to_f32(d16);
    const uint8_t * ql = b;
    const uint8_t * qh = b + 128;
    const int8_t * sc = reinterpret_cast<const int8_t *>(b + 192);
    for (int n = 0; n < 256; n += 128, ql += 64, qh += 32, sc += 8) {
        for (int l = 0; l < 32; ++l) {
            const int is = l / 16;
            const int q0 = static_cast<int>((ql[l] & 0x0Fu) | ((qh[l] & 3u) << 4)) - 32;
            const int q1 = static_cast<int>((ql[l + 32] & 0x0Fu) | (((qh[l] >> 2) & 3u) << 4)) - 32;
            const int q2 = static_cast<int>((ql[l] >> 4) | (((qh[l] >> 4) & 3u) << 4)) - 32;
            const int q3 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3u) << 4)) - 32;
            y[n + l] = d * static_cast<float>(sc[is]) * static_cast<float>(q0);
            y[n + l + 32] = d * static_cast<float>(sc[is + 2]) * static_cast<float>(q1);
            y[n + l + 64] = d * static_cast<float>(sc[is + 4]) * static_cast<float>(q2);
            y[n + l + 96] = d * static_cast<float>(sc[is + 6]) * static_cast<float>(q3);
        }
    }
}

inline uint64_t splitmix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

// Returns true iff s ends on a complete UTF-8 codepoint (not mid-multibyte character).
inline bool utf8_ends_complete(const std::string & s) {
    const size_t n = s.size();
    if (n == 0) return false;
    size_t i = n;
    while (i > 0 && (static_cast<uint8_t>(s[i - 1]) & 0xC0u) == 0x80u) {
        --i;
        if (n - i > 3) return false;
    }
    if (i == 0) return false;
    const uint8_t lead = static_cast<uint8_t>(s[i - 1]);
    const size_t have = n - (i - 1);
    size_t need = 1;
    if ((lead & 0x80u) == 0x00u) need = 1;
    else if ((lead & 0xE0u) == 0xC0u) need = 2;
    else if ((lead & 0xF0u) == 0xE0u) need = 3;
    else if ((lead & 0xF8u) == 0xF0u) need = 4;
    else return false;
    return have == need;
}

struct RowCache {
    std::vector<uint8_t> data;
    std::vector<uint64_t> keys;
    std::vector<uint8_t> ref;
    std::unordered_map<uint64_t, uint32_t> map;
    uint32_t hand = 0;
    size_t row_bytes = kQ6KRowBytes;

    void init(size_t cap, size_t rb) {
        row_bytes = rb;
        data.resize(cap * row_bytes);
        keys.reserve(cap);
        ref.reserve(cap);
        map.reserve(cap);
    }

    const uint8_t * find(uint64_t key) {
        auto it = map.find(key);
        if (it == map.end()) return nullptr;
        ref[it->second] = 1;
        return data.data() + static_cast<size_t>(it->second) * row_bytes;
    }

    uint8_t * put(uint64_t key) {
        auto it = map.find(key);
        if (it != map.end()) {
            ref[it->second] = 1;
            return data.data() + static_cast<size_t>(it->second) * row_bytes;
        }
        uint32_t slot = 0;
        const size_t cap = data.size() / row_bytes;
        if (keys.size() < cap) {
            slot = static_cast<uint32_t>(keys.size());
            keys.push_back(key);
            ref.push_back(1);
        } else {
            while (ref[hand]) {
                ref[hand] = 0;
                hand = (hand + 1u) % static_cast<uint32_t>(cap);
            }
            slot = hand;
            hand = (hand + 1u) % static_cast<uint32_t>(cap);
            map.erase(keys[slot]);
            keys[slot] = key;
            ref[slot] = 1;
        }
        map.emplace(key, slot);
        return data.data() + static_cast<size_t>(slot) * row_bytes;
    }
};

}  // namespace

struct EngramGraft::Impl {
    EngramConfig cfg;
    int table_fd = -1;
    bool use_direct = false;
    uint64_t table_rows = 0;
    uint64_t table_data_offset = 0;

    uint32_t h_dim = 0;
    uint32_t ds4_vocab = 0;
    uint32_t nc_vocab = 0;
    uint32_t pad_id = 2;
    float r2 = 0.0f;
    float v_rms_scale = 1.0f;
    bool m4_sparse = false;
    float smask[3] = {0.0f, 0.0f, 1.0f};
    bool logged_rms = false;

    std::array<uint64_t, kCols> primes{};
    std::array<uint64_t, kCols> offs{};
    std::array<uint64_t, 4> mults{};
    std::vector<uint32_t> token_map;

    std::vector<uint32_t> nc_offs;
    std::string nc_blob;
    std::string ds4_blob;
    std::unordered_map<std::string_view, uint32_t> ds4_str2id;
    size_t max_ds4_tok_len = 1;

    uint64_t cur_seq_key = 0;
    std::unordered_map<uint64_t, std::vector<uint32_t>> histories;
    std::vector<uint32_t> & active_history() { return histories[cur_seq_key]; }
    const std::vector<uint32_t> & active_history() const {
        static const std::vector<uint32_t> empty;
        auto it = histories.find(cur_seq_key);
        return (it != histories.end()) ? it->second : empty;
    }
    RowCache cache;
    uint64_t cache_hits = 0;
    uint64_t cache_misses = 0;

    struct PendingRead {
        uint64_t row_id;
        uint8_t * cache_slot;
        float * dst_head;
    };
    static constexpr size_t kIoThreads = 8;
    std::vector<std::thread> io_workers;
    std::mutex io_mtx;
    std::condition_variable io_cv;
    std::condition_variable io_done_cv;
    bool io_stop = false;
    uint64_t io_gen = 0;
    size_t io_pending_workers = 0;
    const std::vector<PendingRead> * io_misses = nullptr;

    std::thread pf_thread;
    std::mutex pf_mtx;
    std::condition_variable pf_cv;
    std::condition_variable pf_done_cv;
    bool pf_stop = false;
    bool pf_busy = false;
    std::vector<uint32_t> pf_tokens;

    sycl::queue * q_ptr = nullptr;
    float * wk_sc_dev = nullptr;
    int8_t * wk_q_dev = nullptr;
    float * wv_sc_dev = nullptr;
    int8_t * wv_q_dev = nullptr;
    float * wg_dev = nullptr;
    int64_t * gpu_stats_dev = nullptr;

    size_t scratch_rows = 0;
    float * e_host_pinned = nullptr;
    float * e_dev = nullptr;
    int32_t * eq_dev = nullptr;  // [rows, 6144/4] quantized int8 engram vec
    float * es_dev = nullptr;    // [rows] per-token scale
    float * k_dev = nullptr;
    float * v_dev = nullptr;

    Impl(sycl::queue & q, const EngramConfig & c) : cfg(c), q_ptr(&q) {
        std::ifstream f(cfg.graft_path, std::ios::binary);
        if (!f) throw std::runtime_error("nc_engram: cannot open graft file: " + cfg.graft_path);

        char magic[8]{};
        f.read(magic, 8);
        if (std::memcmp(magic, "NCENG001", 8) == 0) {
            m4_sparse = false;
            smask[0] = 1.0f; smask[1] = 1.0f; smask[2] = 1.0f;
        } else if (std::memcmp(magic, "NCENG002", 8) == 0) {
            m4_sparse = true;
            smask[0] = 0.0f; smask[1] = 0.0f; smask[2] = 1.0f;
        } else {
            throw std::runtime_error("nc_engram: invalid magic (expected NCENG001 or NCENG002)");
        }
        uint32_t hdr_u32[8]{};
        float hdr_f32[2]{};
        f.read(reinterpret_cast<char *>(hdr_u32), sizeof(hdr_u32));
        f.read(reinterpret_cast<char *>(hdr_f32), sizeof(hdr_f32));

        h_dim = hdr_u32[0];
        const uint32_t e_dim = hdr_u32[1];
        ds4_vocab = hdr_u32[2];
        nc_vocab = hdr_u32[3];
        pad_id = hdr_u32[4];
        const uint32_t ds4_bridge_n = hdr_u32[5];
        const uint32_t nc_blob_len = hdr_u32[6];
        const uint32_t ds4_blob_len = hdr_u32[7];
        r2 = hdr_f32[0];
        v_rms_scale = hdr_f32[1];
        if (e_dim != kEngramDim) {
            throw std::runtime_error("nc_engram: unexpected engram_dim");
        }

        f.read(reinterpret_cast<char *>(primes.data()), primes.size() * sizeof(uint64_t));
        f.read(reinterpret_cast<char *>(offs.data()), offs.size() * sizeof(uint64_t));
        f.read(reinterpret_cast<char *>(mults.data()), mults.size() * sizeof(uint64_t));
        token_map.resize(ds4_vocab);
        f.read(reinterpret_cast<char *>(token_map.data()), token_map.size() * sizeof(uint32_t));

        nc_offs.resize(nc_vocab + 1);
        f.read(reinterpret_cast<char *>(nc_offs.data()), nc_offs.size() * sizeof(uint32_t));
        nc_blob.resize(nc_blob_len);
        f.read(nc_blob.data(), nc_blob_len);

        std::vector<uint32_t> ds4_offs(ds4_bridge_n + 1);
        std::vector<uint32_t> ds4_ids(ds4_bridge_n);
        f.read(reinterpret_cast<char *>(ds4_offs.data()), ds4_offs.size() * sizeof(uint32_t));
        f.read(reinterpret_cast<char *>(ds4_ids.data()), ds4_ids.size() * sizeof(uint32_t));
        ds4_blob.resize(ds4_blob_len);
        f.read(ds4_blob.data(), ds4_blob_len);

        ds4_str2id.reserve(ds4_bridge_n * 2);
        for (uint32_t i = 0; i < ds4_bridge_n; ++i) {
            const uint32_t o0 = ds4_offs[i];
            const uint32_t o1 = ds4_offs[i + 1];
            const size_t len = o1 - o0;
            if (len > 0) {
                ds4_str2id.emplace(std::string_view(ds4_blob.data() + o0, len), ds4_ids[i]);
                if (len > max_ds4_tok_len) max_ds4_tok_len = len;
            }
        }

        const size_t n_w = static_cast<size_t>(h_dim) * kEngramDim;
        std::vector<float> wk_sc(h_dim), wv_sc(h_dim);
        std::vector<int8_t> wk_q(n_w), wv_q(n_w);
        f.read(reinterpret_cast<char *>(wk_sc.data()), h_dim * sizeof(float));
        f.read(reinterpret_cast<char *>(wk_q.data()), n_w);
        f.read(reinterpret_cast<char *>(wv_sc.data()), h_dim * sizeof(float));
        f.read(reinterpret_cast<char *>(wv_q.data()), n_w);
        std::vector<float> wg_host;
        if (m4_sparse) {
            wg_host.resize(h_dim);
            f.read(reinterpret_cast<char *>(wg_host.data()), h_dim * sizeof(float));
            f.read(reinterpret_cast<char *>(smask), 3 * sizeof(float));
        }
        if (!f) throw std::runtime_error("nc_engram: truncated graft file");
        if (cfg.stream_mask_set) {
            smask[0] = cfg.stream_mask[0];
            smask[1] = cfg.stream_mask[1];
            smask[2] = cfg.stream_mask[2];
        }

        wk_sc_dev = sycl::malloc_device<float>(h_dim, q);
        wk_q_dev = sycl::malloc_device<int8_t>(n_w, q);
        wv_sc_dev = sycl::malloc_device<float>(h_dim, q);
        wv_q_dev = sycl::malloc_device<int8_t>(n_w, q);
        if (m4_sparse) {
            wg_dev = sycl::malloc_device<float>(h_dim, q);
            q.memcpy(wg_dev, wg_host.data(), h_dim * sizeof(float));
        }
        gpu_stats_dev = sycl::malloc_device<int64_t>(4, q);
        q.memcpy(wk_sc_dev, wk_sc.data(), h_dim * sizeof(float));
        q.memcpy(wk_q_dev, wk_q.data(), n_w);
        q.memcpy(wv_sc_dev, wv_sc.data(), h_dim * sizeof(float));
        q.memcpy(wv_q_dev, wv_q.data(), n_w);
        q.memset(gpu_stats_dev, 0, 4 * sizeof(int64_t));
        q.wait();

        open_table(cfg.table_path);
        ensure_scratch(q, 16);

        // Persistent 8-thread NVMe reader pool
        io_workers.reserve(kIoThreads);
        for (size_t tid = 0; tid < kIoThreads; ++tid) {
            io_workers.emplace_back([this, tid]() {
                alignas(4096) uint8_t aligned_buf[8192];
                uint64_t seen_gen = 0;
                while (true) {
                    const std::vector<PendingRead> * batch = nullptr;
                    {
                        std::unique_lock<std::mutex> lk(io_mtx);
                        io_cv.wait(lk, [&]() { return io_stop || io_gen != seen_gen; });
                        if (io_stop) break;
                        seen_gen = io_gen;
                        batch = io_misses;
                    }
                    if (batch) {
                        const size_t n = batch->size();
                        for (size_t i = tid; i < n; i += kIoThreads) {
                            read_one((*batch)[i], aligned_buf);
                        }
                    }
                    {
                        std::lock_guard<std::mutex> lk(io_mtx);
                        if (--io_pending_workers == 0) io_done_cv.notify_one();
                    }
                }
            });
        }

        // Background prefetch thread overlapping Layer 0 GPU execution
        pf_thread = std::thread([this]() {
            while (true) {
                std::vector<uint32_t> toks;
                {
                    std::unique_lock<std::mutex> lk(pf_mtx);
                    pf_cv.wait(lk, [&]() { return pf_stop || pf_busy; });
                    if (pf_stop) break;
                    toks.swap(pf_tokens);
                }
                fetch_engram_batch(toks.data(), toks.size(), e_host_pinned);
                {
                    std::lock_guard<std::mutex> lk(pf_mtx);
                    pf_busy = false;
                }
                pf_done_cv.notify_one();
            }
        });

        std::fprintf(stderr,
                     "maya-nemochonk: [engram] loaded %s (%s, E=%u, alpha0=%.2f, tau=%.3f, smask=%.0f,%.0f,%.0f, "
                     "prefill_only=%d, table=%s rows=%llu O_DIRECT=%d%s)\n",
                     cfg.graft_path.c_str(), m4_sparse ? "NCENG002 M4-Sparse" : "NCENG001 Ridge",
                     h_dim, cfg.alpha0, cfg.tau, smask[0], smask[1], smask[2],
                     cfg.prefill_only ? 1 : 0,
                     cfg.table_path.c_str(), static_cast<unsigned long long>(table_rows),
                     use_direct ? 1 : 0, cfg.shuffled ? " SHUFFLED" : "");
    }

    void read_one(const PendingRead & m, uint8_t * aligned_buf) {
        const uint64_t byte_off = table_data_offset + m.row_id * kQ6KRowBytes;
        if (use_direct) {
            const uint64_t aligned_off = byte_off & ~uint64_t(4095);
            const size_t delta = static_cast<size_t>(byte_off - aligned_off);
            const size_t rd_len = ((delta + kQ6KRowBytes + 4095u) & ~size_t(4095u));
            const ssize_t got = ::pread(table_fd, aligned_buf, rd_len, static_cast<off_t>(aligned_off));
            if (got >= static_cast<ssize_t>(delta + kQ6KRowBytes)) {
                std::memcpy(m.cache_slot, aligned_buf + delta, kQ6KRowBytes);
                dequant_q6_k_row(m.cache_slot, m.dst_head);
            } else {
                std::memset(m.cache_slot, 0, kQ6KRowBytes);
                std::memset(m.dst_head, 0, kHeadDim * sizeof(float));
            }
        } else {
            const ssize_t got = ::pread(table_fd, m.cache_slot, kQ6KRowBytes, static_cast<off_t>(byte_off));
            if (got == static_cast<ssize_t>(kQ6KRowBytes)) {
                dequant_q6_k_row(m.cache_slot, m.dst_head);
            } else {
                std::memset(m.cache_slot, 0, kQ6KRowBytes);
                std::memset(m.dst_head, 0, kHeadDim * sizeof(float));
            }
        }
    }

    void open_table(const std::string & path) {
        table_fd = ::open(path.c_str(), O_RDONLY);
        if (table_fd < 0) throw std::runtime_error("nc_engram: cannot open table: " + path);
        uint64_t hdr_len = 0;
        if (::pread(table_fd, &hdr_len, sizeof(hdr_len), 0) != sizeof(hdr_len) || hdr_len == 0 || hdr_len > (16ULL << 20)) {
            throw std::runtime_error("nc_engram: invalid safetensors header: " + path);
        }
        std::string hdr(static_cast<size_t>(hdr_len), '\0');
        if (::pread(table_fd, hdr.data(), hdr.size(), sizeof(hdr_len)) != static_cast<ssize_t>(hdr.size())) {
            throw std::runtime_error("nc_engram: cannot read safetensors header: " + path);
        }
        const std::string key = "\"layers.1.engram.embed.weight\"";
        const auto kpos = hdr.find(key);
        if (kpos == std::string::npos) {
            throw std::runtime_error("nc_engram: missing layers.1.engram.embed.weight in " + path);
        }
        const auto obj_s = hdr.find('{', kpos + key.size());
        const auto obj_e = hdr.find('}', obj_s);
        const std::string obj = hdr.substr(obj_s, obj_e - obj_s + 1);
        auto parse_two = [&](const char * field, bool & ok) -> std::pair<uint64_t, uint64_t> {
            const auto p = obj.find(field);
            if (p == std::string::npos) { ok = false; return {0, 0}; }
            const auto lb = obj.find('[', p);
            const auto rb = obj.find(']', lb);
            if (lb == std::string::npos || rb == std::string::npos) { ok = false; return {0, 0}; }
            std::string body = obj.substr(lb + 1, rb - lb - 1);
            const auto comma = body.find(',');
            if (comma == std::string::npos) { ok = false; return {0, 0}; }
            ok = true;
            return {std::stoull(body.substr(0, comma)), std::stoull(body.substr(comma + 1))};
        };
        bool ok_s = false, ok_o = false;
        const auto shape = parse_two("\"shape\"", ok_s);
        const auto off = parse_two("\"data_offsets\"", ok_o);
        if (!ok_s || !ok_o || shape.second != kQ6KRowBytes) {
            throw std::runtime_error("nc_engram: unexpected embed.weight shape in " + path);
        }
        table_rows = shape.first;
        table_data_offset = sizeof(uint64_t) + hdr_len + off.first;
        cache.init(kCacheCap, kQ6KRowBytes);

        const char * direct_env = std::getenv("MAYA_NC_ENGRAM_DIRECT");
        if (!direct_env || std::string_view(direct_env) != "0") {
            const int dfd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (dfd >= 0) {
                ::close(table_fd);
                table_fd = dfd;
                use_direct = true;
            }
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_stop = true;
        }
        pf_cv.notify_all();
        if (pf_thread.joinable()) pf_thread.join();

        {
            std::lock_guard<std::mutex> lk(io_mtx);
            io_stop = true;
        }
        io_cv.notify_all();
        for (auto & w : io_workers) {
            if (w.joinable()) w.join();
        }
        if (table_fd >= 0) ::close(table_fd);
        if (q_ptr) {
            if (wk_sc_dev) sycl::free(wk_sc_dev, *q_ptr);
            if (wk_q_dev) sycl::free(wk_q_dev, *q_ptr);
            if (wv_sc_dev) sycl::free(wv_sc_dev, *q_ptr);
            if (wv_q_dev) sycl::free(wv_q_dev, *q_ptr);
            if (wg_dev) sycl::free(wg_dev, *q_ptr);
            if (gpu_stats_dev) sycl::free(gpu_stats_dev, *q_ptr);
            if (e_host_pinned) sycl::free(e_host_pinned, *q_ptr);
            if (e_dev) sycl::free(e_dev, *q_ptr);
            if (eq_dev) sycl::free(eq_dev, *q_ptr);
            if (es_dev) sycl::free(es_dev, *q_ptr);
            if (k_dev) sycl::free(k_dev, *q_ptr);
            if (v_dev) sycl::free(v_dev, *q_ptr);
        }
    }

    void ensure_scratch(sycl::queue & q, size_t rows) {
        if (rows <= scratch_rows) return;
        q.wait();
        if (e_host_pinned) sycl::free(e_host_pinned, q);
        if (e_dev) sycl::free(e_dev, q);
        if (eq_dev) sycl::free(eq_dev, q);
        if (es_dev) sycl::free(es_dev, q);
        if (k_dev) sycl::free(k_dev, q);
        if (v_dev) sycl::free(v_dev, q);
        scratch_rows = rows;
        e_host_pinned = sycl::malloc_host<float>(rows * kEngramDim, q);
        e_dev = sycl::malloc_device<float>(rows * kEngramDim, q);
        eq_dev = sycl::malloc_device<int32_t>(rows * (kEngramDim / 4u), q);
        es_dev = sycl::malloc_device<float>(rows, q);
        k_dev = sycl::malloc_device<float>(rows * h_dim, q);
        v_dev = sycl::malloc_device<float>(rows * h_dim, q);
    }

    void suffix_bridge(const std::vector<uint32_t> & hist, size_t end_idx, std::vector<uint32_t> & out_ctoks) const {
        out_ctoks.clear();
        size_t start = (end_idx > kSuffixWindow) ? (end_idx - kSuffixWindow) : 0;
        // Stop suffix window at control/special tokens (zero-length in nc_blob, e.g. [INST]/[/INST]/[THINK]/[/THINK])
        for (size_t i = end_idx; i > start; --i) {
            const uint32_t tid = hist[i - 1];
            if (tid >= nc_vocab || nc_offs[tid + 1] == nc_offs[tid]) {
                start = i;
                break;
            }
        }
        if (start >= end_idx) return;
        std::string utf8;
        utf8.reserve(96);
        for (size_t i = start; i < end_idx; ++i) {
            const uint32_t tid = hist[i];
            const uint32_t o0 = nc_offs[tid];
            const uint32_t o1 = nc_offs[tid + 1];
            if (o1 > o0) utf8.append(nc_blob.data() + o0, o1 - o0);
        }
        // Strip leading UTF-8 continuation bytes if window started mid-character
        size_t lead_skip = 0;
        while (lead_skip < utf8.size() && (static_cast<uint8_t>(utf8[lead_skip]) & 0xC0u) == 0x80u) {
            ++lead_skip;
        }
        if (lead_skip > 0) utf8.erase(0, lead_skip);
        // Skip incomplete UTF-8 multibyte character boundaries (NemoSand v0.2 fix)
        if (m4_sparse && !utf8_ends_complete(utf8)) {
            return;
        }
        size_t p = 0;
        while (p < utf8.size()) {
            const size_t max_l = std::min(max_ds4_tok_len, utf8.size() - p);
            uint32_t matched_id = pad_id;
            size_t matched_len = 0;
            for (size_t l = max_l; l >= 1; --l) {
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
            const uint32_t cid = (matched_id < ds4_vocab) ? token_map[matched_id] : pad_id;
            out_ctoks.push_back(cid);
            p += matched_len;
        }
    }

    void fetch_engram_batch(const uint32_t * tokens, size_t rows, float * e_host) {
        std::vector<uint32_t> ctoks;
        ctoks.reserve(16);
        std::vector<PendingRead> misses;
        misses.reserve(rows * kCols);
        auto & hist = active_history();

        for (size_t r = 0; r < rows; ++r) {
            hist.push_back(tokens[r]);
            if (cfg.alpha0 == 0.0f || (cfg.prefill_only && rows <= 16 && hist.size() > rows)) {
                continue;
            }
            suffix_bridge(hist, hist.size(), ctoks);
            float * dst6144 = e_host + r * kEngramDim;
            if (ctoks.empty()) {
                std::memset(dst6144, 0, kEngramDim * sizeof(float));
                continue;
            }
            const size_t last = ctoks.size() - 1;
            uint64_t prod[4];
            for (int s = 0; s < 4; ++s) {
                const uint64_t tk = (last >= static_cast<size_t>(s))
                                        ? static_cast<uint64_t>(ctoks[last - s])
                                        : static_cast<uint64_t>(pad_id);
                prod[s] = tk * mults[s];
            }
            uint64_t rolling = prod[0];
            for (int n = 1; n < 4; ++n) {
                rolling ^= prod[n];
                for (int h = 0; h < 8; ++h) {
                    const int c = (n - 1) * 8 + h;
                    uint64_t bucket_idx = rolling % primes[c];
                    if (cfg.shuffled) {
                        bucket_idx = splitmix64(bucket_idx + 0x9e3779b97f4a7c15ULL * (static_cast<uint64_t>(c) + 1ULL)) % primes[c];
                    }
                    const uint64_t row_id = bucket_idx + offs[c];
                    if (row_id >= table_rows) {
                        std::memset(dst6144 + c * kHeadDim, 0, kHeadDim * sizeof(float));
                        continue;
                    }
                    const uint8_t * raw = cache.find(row_id);
                    if (raw) {
                        ++cache_hits;
                        dequant_q6_k_row(raw, dst6144 + c * kHeadDim);
                    } else {
                        ++cache_misses;
                        uint8_t * dst_raw = cache.put(row_id);
                        misses.push_back(PendingRead{row_id, dst_raw, dst6144 + c * kHeadDim});
                    }
                }
            }
        }

        if (!misses.empty()) {
            if (misses.size() <= 2) {
                alignas(4096) uint8_t aligned_buf[8192];
                for (const auto & m : misses) read_one(m, aligned_buf);
            } else {
                {
                    std::lock_guard<std::mutex> lk(io_mtx);
                    io_misses = &misses;
                    io_pending_workers = kIoThreads;
                    ++io_gen;
                }
                io_cv.notify_all();
                {
                    std::unique_lock<std::mutex> lk(io_mtx);
                    io_done_cv.wait(lk, [&]() { return io_pending_workers == 0; });
                    io_misses = nullptr;
                }
            }
        }
    }

    void prefetch_async(const int32_t * tokens, size_t n_tokens) {
        if (n_tokens == 0 || tokens == nullptr) return;
        wait_prefetch();
        if (n_tokens > scratch_rows) {
            ensure_scratch(*q_ptr, n_tokens);
        }
        {
            std::lock_guard<std::mutex> lk(pf_mtx);
            pf_tokens.resize(n_tokens);
            for (size_t i = 0; i < n_tokens; ++i) {
                pf_tokens[i] = (tokens[i] >= 0) ? static_cast<uint32_t>(tokens[i]) : 0u;
            }
            pf_busy = true;
        }
        pf_cv.notify_one();
    }

    void wait_prefetch() {
        std::unique_lock<std::mutex> lk(pf_mtx);
        pf_done_cv.wait(lk, [&]() { return !pf_busy; });
    }

    void apply_prefetched(sycl::queue & q, size_t rows, float * streams_dev, int S, int E) {
        if (rows == 0 || static_cast<uint32_t>(E) != h_dim) return;
        wait_prefetch();
        if (cfg.alpha0 == 0.0f || (cfg.prefill_only && rows <= 16 && active_history().size() > rows)) {
            return;
        }
        if (!logged_rms && S == 3) {
            logged_rms = true;
            std::vector<float> tmp(static_cast<size_t>(S) * static_cast<size_t>(E));
            q.memcpy(tmp.data(), streams_dev, tmp.size() * sizeof(float)).wait();
            double rms[3] = {0.0, 0.0, 0.0};
            for (int s = 0; s < 3; ++s) {
                double acc = 0.0;
                for (int i = 0; i < E; ++i) {
                    const double v = tmp[static_cast<size_t>(s) * E + i];
                    acc += v * v;
                }
                rms[s] = std::sqrt(acc / static_cast<double>(E));
            }
            std::fprintf(stderr, "maya-nemochonk: [engram] L1 mHC stream RMS=[%.4f, %.4f, %.4f] (injecting smask=%.0f,%.0f,%.0f)\n",
                         rms[0], rms[1], rms[2], smask[0], smask[1], smask[2]);
        }

        q.memcpy(e_dev, e_host_pinned, rows * kEngramDim * sizeof(float));

        // 1. Fast ESIMD per-token INT8 quantization of e_dev [rows, 6144] -> eq_dev [rows, 1536] + es_dev [rows]
        const float * e_ptr = e_dev;
        int32_t * eq_ptr = eq_dev;
        float * es_ptr = es_dev;
        q.submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<1>(sycl::range<1>(rows), sycl::range<1>(1)),
                [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
                    const size_t r = it.get_global_id(0);
                    const float * er = e_ptr + r * kEngramDim;
                    float amax = 0.0f;
                    for (size_t i = 0; i < kEngramDim; i += 64) {
                        es::simd<float, 64> v = es::block_load<float, 64>(er + i);
                        float m = es::hmax<float>(es::abs(v));
                        if (m > amax) amax = m;
                    }
                    const float sc = amax * (1.0f / 127.0f);
                    es_ptr[r] = sc;
                    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    int32_t * dst = eq_ptr + r * (kEngramDim / 4u);
                    for (size_t i = 0; i < kEngramDim; i += 64) {
                        es::simd<float, 64> v = es::block_load<float, 64>(er + i);
                        es::simd<int32_t, 64> qi = es::rnde<int32_t>(v * inv);
                        qi = es::max<int32_t>(qi, -127);
                        qi = es::min<int32_t>(qi, 127);
                        es::simd<int8_t, 64> qb(qi);
                        es::simd<int32_t, 16> pk = qb.template bit_cast_view<int32_t>();
                        es::block_store<int32_t, 16>(dst + (i >> 2), pk);
                    }
                });
        });

        // 2. Native Xe2 ESIMD dp4a K & V projection (256B LSC block loads -> ~0.06 ms for T=1!)
        const int32_t * wk_i32 = reinterpret_cast<const int32_t *>(wk_q_dev);
        const int32_t * wv_i32 = reinterpret_cast<const int32_t *>(wv_q_dev);
        const float * wk_sc = wk_sc_dev;
        const float * wv_sc = wv_sc_dev;
        float * k_ptr = k_dev;
        float * v_ptr = v_dev;
        const int H = E;
        constexpr int kWg = 16;
        const size_t n_wg = static_cast<size_t>((H + kWg - 1) / kWg);
        constexpr int kI32 = static_cast<int>(kEngramDim / 4u);  // 1536
        constexpr int kChunks = kI32 / 64;                       // 24 x 256B bursts

        q.submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(rows, n_wg * kWg), sycl::range<2>(1, kWg)),
                [=](sycl::nd_item<2> it) SYCL_ESIMD_KERNEL {
                    const size_t r = it.get_group(0);
                    const int o = static_cast<int>(it.get_global_id(1));
                    if (o >= H) return;
                    const float se = es_ptr[r];
                    if (se == 0.0f) {
                        k_ptr[r * H + o] = 0.0f;
                        v_ptr[r * H + o] = 0.0f;
                        return;
                    }
                    const int32_t * x_row = eq_ptr + r * kI32;
                    const int32_t * rk = wk_i32 + static_cast<size_t>(o) * kI32;
                    const int32_t * rv = wv_i32 + static_cast<size_t>(o) * kI32;
                    es::simd<int32_t, 16> ak(0), av(0);
                    for (int ch = 0; ch < kChunks; ++ch) {
                        const size_t off = static_cast<size_t>(ch) * 64u;
                        es::simd<int32_t, 64> x64 = es::block_load<int32_t, 64>(x_row + off);
                        es::simd<int32_t, 64> k64 = es::block_load<int32_t, 64>(rk + off);
                        es::simd<int32_t, 64> v64 = es::block_load<int32_t, 64>(rv + off);
                        #pragma unroll
                        for (int g = 0; g < 4; ++g) {
                            es::simd<int32_t, 16> x16 = x64.template select<16, 1>(g * 16);
                            ak = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(ak, k64.template select<16, 1>(g * 16).read(), x16);
                            av = es::dp4a<int32_t, int32_t, int32_t, int32_t, 16>(av, v64.template select<16, 1>(g * 16).read(), x16);
                        }
                    }
                    es::simd<int32_t, 8> hk = ak.template select<8, 1>(0) + ak.template select<8, 1>(8);
                    es::simd<int32_t, 4> hk4 = hk.template select<4, 1>(0) + hk.template select<4, 1>(4);
                    const int32_t sum_k = (hk4[0] + hk4[1]) + (hk4[2] + hk4[3]);

                    es::simd<int32_t, 8> hv = av.template select<8, 1>(0) + av.template select<8, 1>(8);
                    es::simd<int32_t, 4> hv4 = hv.template select<4, 1>(0) + hv.template select<4, 1>(4);
                    const int32_t sum_v = (hv4[0] + hv4[1]) + (hv4[2] + hv4[3]);

                    k_ptr[r * H + o] = static_cast<float>(sum_k) * (se * wk_sc[o]);
                    v_ptr[r * H + o] = static_cast<float>(sum_v) * (se * wv_sc[o]);
                });
        });

        // 3. NemoSand M4-Sparse sentinel gate (NCENG002: Stream-2 trunk-only, RMSNorm + w_gate + signed-sqrt sigmoid)
        //    or legacy NCENG001 cosine gate across NemoChonk's S-stream hyper-connections.
        const float tau = cfg.tau;
        const float alpha0 = cfg.alpha0;
        const float inv_s = 1.0f / static_cast<float>(S);
        const float inv_h = 1.0f / static_cast<float>(H);
        const float inv_sqrt_h = 1.0f / std::sqrt(static_cast<float>(H));
        const bool use_m4 = m4_sparse;
        const float sm0 = smask[0], sm1 = smask[1], sm2 = smask[2];
        const float * wg_ptr = wg_dev;
        int64_t * st_dev = gpu_stats_dev;
        q.submit([&](sycl::handler & h) {
            h.parallel_for(
                sycl::nd_range<2>(sycl::range<2>(rows, 256), sycl::range<2>(1, 256)),
                [=](sycl::nd_item<2> it) {
                    const size_t r = it.get_global_id(0);
                    const size_t tid = it.get_local_id(1);
                    const auto g = it.get_group();
                    float * sr_base = streams_dev + r * static_cast<size_t>(S) * static_cast<size_t>(H);
                    const float * kr = k_ptr + r * static_cast<size_t>(H);
                    const float * vr = v_ptr + r * static_cast<size_t>(H);
                    const float se = es_ptr[r];

                    float sh = 0.0f, sk = 0.0f, sd = 0.0f;
                    const int trunk_s = (S >= 3 && sm2 > 0.0f && sm0 == 0.0f && sm1 == 0.0f) ? 2 : 0;
                    for (int i = static_cast<int>(tid); i < H; i += 256) {
                        float hv = 0.0f;
                        if (use_m4) {
                            hv = sr_base[static_cast<size_t>(trunk_s) * H + i];
                        } else {
                            for (int s = 0; s < S; ++s) hv += sr_base[static_cast<size_t>(s) * H + i];
                            hv *= inv_s;
                        }
                        const float kv = kr[i];
                        sh += hv * hv;
                        sk += kv * kv;
                        sd += use_m4 ? (hv * kv * wg_ptr[i]) : (hv * kv);
                    }
                    sh = sycl::reduce_over_group(g, sh, sycl::plus<float>());
                    sk = sycl::reduce_over_group(g, sk, sycl::plus<float>());
                    sd = sycl::reduce_over_group(g, sd, sycl::plus<float>());

                    float stat_raw = 0.0f;
                    float gate = 0.0f;
                    if (se > 0.0f && sk > 1e-10f) {
                        if (use_m4) {
                            const float rms_x = sycl::rsqrt(sh * inv_h + 1e-6f);
                            const float rms_k = sycl::rsqrt(sk * inv_h + 1e-6f);
                            const float dot = sd * (rms_x * rms_k) * inv_sqrt_h;
                            const float mag = sycl::sqrt(sycl::fmax(sycl::fabs(dot), 1e-6f));
                            const float smag = (dot < 0.0f) ? -mag : mag;
                            const float g_raw = 1.0f / (1.0f + sycl::exp(-smag));
                            stat_raw = g_raw;
                            gate = (g_raw > tau) ? ((g_raw - tau) * alpha0) : 0.0f;
                        } else {
                            const float denom = sycl::sqrt(sh * sk) + 1e-8f;
                            const float cos_sim = sd / denom;
                            stat_raw = cos_sim;
                            gate = (cos_sim > tau) ? ((cos_sim - tau) * alpha0) : 0.0f;
                        }
                    }

                    if (tid == 0) {
                        auto atomic_add_i64 = [](int64_t * ptr, int64_t val) {
                            sycl::atomic_ref<int64_t, sycl::memory_order::relaxed,
                                             sycl::memory_scope::device,
                                             sycl::access::address_space::global_space>
                                ref(*ptr);
                            ref.fetch_add(val);
                        };
                        atomic_add_i64(&st_dev[0], 1);
                        if (gate > 0.0f) atomic_add_i64(&st_dev[1], 1);
                        atomic_add_i64(&st_dev[2], static_cast<int64_t>(stat_raw * 1000000.0f));
                        atomic_add_i64(&st_dev[3], static_cast<int64_t>(gate * 1000000.0f));
                    }
                    if (gate > 0.0f) {
                        const float sm[3] = {sm0, sm1, sm2};
                        for (int s = 0; s < S; ++s) {
                            const float w_s = (s < 3) ? sm[s] : 1.0f;
                            if (w_s == 0.0f) continue;
                            const float g_s = gate * w_s;
                            for (int i = static_cast<int>(tid); i < H; i += 256) {
                                sr_base[static_cast<size_t>(s) * H + i] += g_s * vr[i];
                            }
                        }
                    }
                });
        });
    }

    EngramStats read_stats() const {
        EngramStats out;
        out.cache_hits = cache_hits;
        out.cache_misses = cache_misses;
        if (gpu_stats_dev && q_ptr) {
            int64_t raw[4]{0, 0, 0, 0};
            q_ptr->memcpy(raw, gpu_stats_dev, sizeof(raw)).wait();
            out.calls = static_cast<uint64_t>(raw[0]);
            out.active = static_cast<uint64_t>(raw[1]);
            out.sum_cos = static_cast<double>(raw[2]) / kStatScale;
            out.sum_gate = static_cast<double>(raw[3]) / kStatScale;
        }
        return out;
    }
};

EngramGraft::EngramGraft(sycl::queue & q, const EngramConfig & cfg)
    : impl_(std::make_unique<Impl>(q, cfg)) {}

EngramGraft::~EngramGraft() = default;

void EngramGraft::select_seq(uint64_t seq_key) {
    impl_->wait_prefetch();
    impl_->cur_seq_key = seq_key;
}

void EngramGraft::reset() {
    impl_->wait_prefetch();
    impl_->active_history().clear();
}

void EngramGraft::rollback(size_t new_pos) {
    impl_->wait_prefetch();
    auto & hist = impl_->active_history();
    if (new_pos < hist.size()) {
        hist.resize(new_pos);
    }
}

void EngramGraft::prefetch_async(const int32_t * tokens, size_t n_tokens) {
    impl_->prefetch_async(tokens, n_tokens);
}

void EngramGraft::apply_layer1_prefetched(sycl::queue & q, size_t T, float * streams_dev, int S, int E) {
    impl_->apply_prefetched(q, T, streams_dev, S, E);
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
    std::fprintf(stderr,
                 "[nc-engram] calls=%llu active=%llu (%.1f%%) mean_cos=%.4f mean_gate=%.4f cache_hit=%.1f%%\n",
                 static_cast<unsigned long long>(s.calls),
                 static_cast<unsigned long long>(s.active),
                 active_pct, mean_cos, mean_gate, hit_pct);
}

}  // namespace nc_sycl_engram
