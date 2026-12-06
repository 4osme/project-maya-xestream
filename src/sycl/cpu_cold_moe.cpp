#include "cpu_cold_moe.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

namespace maya::qwen4 {
namespace {

constexpr std::size_t kTileN = 16;
constexpr std::size_t kGroupK = 128;
constexpr std::size_t kMaxGroups = 64; // supports K up to 8192

struct QuantInput {
    alignas(64) std::uint32_t i4_even[kMaxGroups * 16];
    alignas(64) std::uint32_t i4_odd[kMaxGroups * 16];
    alignas(64) std::uint32_t i8_words[kMaxGroups * 32];
    alignas(64) float scales[kMaxGroups];
    alignas(64) std::int32_t sum_q[kMaxGroups];
    std::size_t groups = 0;
};

void quantize_row(const float* src, std::size_t K, QuantInput& q) {
    const std::size_t groups = K / kGroupK;
    q.groups = groups;
    alignas(64) std::int8_t qbuf[kGroupK];
    for (std::size_t g = 0; g < groups; ++g) {
        const float* x = src + g * kGroupK;
        float amax = 0.0f;
        for (std::size_t i = 0; i < kGroupK; ++i) {
            const float a = std::fabs(x[i]);
            if (a > amax) amax = a;
        }
        const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        q.scales[g] = scale;
        std::int32_t sum = 0;
        for (std::size_t i = 0; i < kGroupK; ++i) {
            const float v = x[i] * inv;
            int iv = static_cast<int>(std::nearbyintf(v));
            if (iv > 127) iv = 127;
            if (iv < -127) iv = -127;
            qbuf[i] = static_cast<std::int8_t>(iv);
            sum += iv;
        }
        q.sum_q[g] = sum;
        std::uint32_t* ev = q.i4_even + g * 16;
        std::uint32_t* od = q.i4_odd + g * 16;
        for (std::size_t kw = 0; kw < 16; ++kw) {
            const std::size_t b = kw * 8;
            ev[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 0])) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 2])) << 8) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 4])) << 16) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 6])) << 24);
            od[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 1])) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 3])) << 8) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 5])) << 16) |
                     (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 7])) << 24);
        }
        std::memcpy(q.i8_words + g * 32, qbuf, kGroupK);
    }
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
__attribute__((target("avx2,fma,avxvnni")))
void matvec_i4_avxvnni(const std::uint32_t* w, std::size_t N, std::size_t K,
                       const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t groups = K / kGroupK;
    const __m256i m88 = _mm256_set1_epi32(static_cast<int>(0x88888888u));
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    constexpr std::size_t kBlockWords = (1 + 16) * kTileN; // 272 uint32

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        __m256 f0 = _mm256_setzero_ps();
        __m256 f1 = _mm256_setzero_ps();
        const std::uint32_t* tile_ptr = w + nt * groups * kBlockWords;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint32_t* blk = tile_ptr + g * kBlockWords;
            const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
            const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
            const __m256 as = _mm256_set1_ps(q.scales[g]);
            const __m256i bias = _mm256_set1_epi32(8 * q.sum_q[g]);
            const std::uint32_t* ev = q.i4_even + g * 16;
            const std::uint32_t* od = q.i4_odd + g * 16;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            const std::uint32_t* wp = blk + kTileN;
            for (std::size_t kw = 0; kw < 16; ++kw, wp += kTileN) {
                const __m256i ae = _mm256_set1_epi32(static_cast<int>(ev[kw]));
                const __m256i ao = _mm256_set1_epi32(static_cast<int>(od[kw]));
                const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m88);
                const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m88);
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(wu0, m0f), ae);
                acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(wu0, 4), m0f), ao);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(wu1, m0f), ae);
                acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(wu1, 4), m0f), ao);
            }
            acc0 = _mm256_sub_epi32(acc0, bias);
            acc1 = _mm256_sub_epi32(acc1, bias);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as), f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as), f1);
        }
        _mm256_storeu_ps(out + nt * kTileN, f0);
        _mm256_storeu_ps(out + nt * kTileN + 8, f1);
    }
}

__attribute__((target("avx2,fma,avxvnni")))
void matvec_i8_avxvnni(const std::uint32_t* w, std::size_t N, std::size_t K,
                       const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t groups = K / kGroupK;
    const __m256i m80 = _mm256_set1_epi32(static_cast<int>(0x80808080u));
    constexpr std::size_t kBlockWords = (1 + 32) * kTileN; // 528 uint32

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        __m256 f0 = _mm256_setzero_ps();
        __m256 f1 = _mm256_setzero_ps();
        const std::uint32_t* tile_ptr = w + nt * groups * kBlockWords;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint32_t* blk = tile_ptr + g * kBlockWords;
            const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
            const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
            const __m256 as = _mm256_set1_ps(q.scales[g]);
            const __m256i bias = _mm256_set1_epi32(128 * q.sum_q[g]);
            const std::uint32_t* aw = q.i8_words + g * 32;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            const std::uint32_t* wp = blk + kTileN;
            for (std::size_t kw = 0; kw < 32; ++kw, wp += kTileN) {
                const __m256i av = _mm256_set1_epi32(static_cast<int>(aw[kw]));
                const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m80);
                const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m80);
                acc0 = _mm256_dpbusd_epi32(acc0, wu0, av);
                acc1 = _mm256_dpbusd_epi32(acc1, wu1, av);
            }
            acc0 = _mm256_sub_epi32(acc0, bias);
            acc1 = _mm256_sub_epi32(acc1, bias);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as), f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as), f1);
        }
        _mm256_storeu_ps(out + nt * kTileN, f0);
        _mm256_storeu_ps(out + nt * kTileN + 8, f1);
    }
}

__attribute__((target("avx2,fma")))
void matvec_i4_avx2(const std::uint32_t* w, std::size_t N, std::size_t K,
                    const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t groups = K / kGroupK;
    const __m256i m88 = _mm256_set1_epi32(static_cast<int>(0x88888888u));
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    constexpr std::size_t kBlockWords = (1 + 16) * kTileN;

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        __m256 f0 = _mm256_setzero_ps();
        __m256 f1 = _mm256_setzero_ps();
        const std::uint32_t* tile_ptr = w + nt * groups * kBlockWords;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint32_t* blk = tile_ptr + g * kBlockWords;
            const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
            const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
            const __m256 as = _mm256_set1_ps(q.scales[g]);
            const __m256i bias = _mm256_set1_epi32(8 * q.sum_q[g]);
            const std::uint32_t* ev = q.i4_even + g * 16;
            const std::uint32_t* od = q.i4_odd + g * 16;

            __m256i acc0 = _mm256_setzero_si256();
            __m256i acc1 = _mm256_setzero_si256();
            const std::uint32_t* wp = blk + kTileN;
            for (std::size_t kw = 0; kw < 16; ++kw, wp += kTileN) {
                const __m256i ae = _mm256_set1_epi32(static_cast<int>(ev[kw]));
                const __m256i ao = _mm256_set1_epi32(static_cast<int>(od[kw]));
                const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m88);
                const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m88);
                const __m256i p0e = _mm256_maddubs_epi16(_mm256_and_si256(wu0, m0f), ae);
                const __m256i p0o = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wu0, 4), m0f), ao);
                const __m256i p1e = _mm256_maddubs_epi16(_mm256_and_si256(wu1, m0f), ae);
                const __m256i p1o = _mm256_maddubs_epi16(_mm256_and_si256(_mm256_srli_epi16(wu1, 4), m0f), ao);
                acc0 = _mm256_add_epi32(acc0, _mm256_madd_epi16(_mm256_add_epi16(p0e, p0o), ones16));
                acc1 = _mm256_add_epi32(acc1, _mm256_madd_epi16(_mm256_add_epi16(p1e, p1o), ones16));
            }
            acc0 = _mm256_sub_epi32(acc0, bias);
            acc1 = _mm256_sub_epi32(acc1, bias);
            f0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as), f0);
            f1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as), f1);
        }
        _mm256_storeu_ps(out + nt * kTileN, f0);
        _mm256_storeu_ps(out + nt * kTileN + 8, f1);
    }
}
#endif

void matvec_scalar(const std::uint32_t* w, std::uint8_t bits, std::size_t N, std::size_t K,
                   const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t groups = K / kGroupK;
    const std::size_t per_word = 32u / bits;
    const std::size_t k_words = kGroupK / per_word;
    const std::size_t block_words = (1 + k_words) * kTileN;
    const std::uint32_t mask = (1u << bits) - 1u;
    const int sign_bit = 1 << (bits - 1);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        float acc[kTileN]{};
        const std::uint32_t* tile_ptr = w + nt * groups * block_words;
        for (std::size_t g = 0; g < groups; ++g) {
            const std::uint32_t* blk = tile_ptr + g * block_words;
            const auto* w_scales = reinterpret_cast<const float*>(blk);
            const float a_scale = q.scales[g];
            const auto* aq = reinterpret_cast<const std::int8_t*>(q.i8_words + g * 32);
            std::int32_t dot[kTileN]{};
            for (std::size_t kw = 0; kw < k_words; ++kw) {
                const std::uint32_t* wp = blk + (1 + kw) * kTileN;
                for (std::size_t nl = 0; nl < kTileN; ++nl) {
                    const std::uint32_t word = wp[nl];
                    for (std::size_t p = 0; p < per_word; ++p) {
                        int v = static_cast<int>((word >> (p * bits)) & mask);
                        if (v >= sign_bit) v -= (sign_bit << 1);
                        dot[nl] += v * static_cast<int>(aq[kw * per_word + p]);
                    }
                }
            }
            for (std::size_t nl = 0; nl < kTileN; ++nl) {
                acc[nl] += static_cast<float>(dot[nl]) * w_scales[nl] * a_scale;
            }
        }
        std::memcpy(out + nt * kTileN, acc, kTileN * sizeof(float));
    }
}

void run_matvec(const std::uint32_t* w, std::uint8_t bits, std::size_t N, std::size_t K,
                const QuantInput& q, float* out, bool use_avxvnni, bool use_avx2) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
    if (use_avxvnni) {
        if (bits == 4) { matvec_i4_avxvnni(w, N, K, q, out); return; }
        if (bits == 8) { matvec_i8_avxvnni(w, N, K, q, out); return; }
    }
    if (use_avx2 && bits == 4) {
        matvec_i4_avx2(w, N, K, q, out);
        return;
    }
#else
    (void)use_avxvnni;
    (void)use_avx2;
#endif
    matvec_scalar(w, bits, N, K, q, out);
}

void run_one_job(const CpuColdJob& job, std::size_t hidden, std::size_t inter,
                 bool use_avxvnni, bool use_avx2) {
    QuantInput q_in;
    quantize_row(job.input, hidden, q_in);

    alignas(64) std::array<float, 2048> gate_buf{};
    alignas(64) std::array<float, 2048> up_buf{};
    run_matvec(job.gate, job.gate_bits, inter, hidden, q_in, gate_buf.data(), use_avxvnni, use_avx2);
    run_matvec(job.up, job.up_bits, inter, hidden, q_in, up_buf.data(), use_avxvnni, use_avx2);

    for (std::size_t i = 0; i < inter; ++i) {
        const float g = gate_buf[i];
        const float silu = g / (1.0f + std::exp(-g));
        float p = silu * up_buf[i];
        if (!std::isfinite(p)) p = 0.0f;
        gate_buf[i] = p;
    }

    QuantInput q_mid;
    quantize_row(gate_buf.data(), inter, q_mid);
    run_matvec(job.down, job.down_bits, hidden, inter, q_mid, job.output, use_avxvnni, use_avx2);
}

} // namespace

struct CpuColdMoeExecutor::Impl {
    bool use_avxvnni = false;
    bool use_avx2 = false;
    std::size_t num_threads = 1;

    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    bool stop = false;
    std::uint64_t generation = 0;
    std::size_t active_workers = 0;

    std::span<const CpuColdJob> cur_jobs;
    std::size_t cur_hidden = 0;
    std::size_t cur_inter = 0;
    std::atomic<std::size_t> next_job{0};

    explicit Impl(std::size_t requested_threads) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
        __builtin_cpu_init();
        use_avxvnni = __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
        const std::size_t hw = std::max<std::size_t>(1, std::thread::hardware_concurrency());
        num_threads = requested_threads ? std::min(requested_threads, hw) : std::clamp<std::size_t>(hw, 1, 8);
        workers.reserve(num_threads > 1 ? num_threads - 1 : 0);
        for (std::size_t t = 1; t < num_threads; ++t) {
            workers.emplace_back([this]() { worker_loop(); });
        }
    }

    ~Impl() {
        {
            std::lock_guard<std::mutex> lk(mu);
            stop = true;
            ++generation;
        }
        cv_work.notify_all();
        for (auto& w : workers) {
            if (w.joinable()) w.join();
        }
    }

    void execute_assigned() {
        const std::size_t n = cur_jobs.size();
        while (true) {
            const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
            if (idx >= n) break;
            run_one_job(cur_jobs[idx], cur_hidden, cur_inter, use_avxvnni, use_avx2);
        }
    }

    void worker_loop() {
        std::uint64_t seen = 0;
        while (true) {
            {
                std::unique_lock<std::mutex> lk(mu);
                cv_work.wait(lk, [&]() { return generation != seen; });
                seen = generation;
                if (stop) return;
            }
            execute_assigned();
            {
                std::lock_guard<std::mutex> lk(mu);
                if (--active_workers == 0) {
                    cv_done.notify_one();
                }
            }
        }
    }

    void run_batch(std::span<const CpuColdJob> jobs, std::size_t hidden, std::size_t inter) {
        if (jobs.empty()) return;
        if (jobs.size() == 1 || num_threads <= 1) {
            for (const auto& j : jobs) run_one_job(j, hidden, inter, use_avxvnni, use_avx2);
            return;
        }
        cur_jobs = jobs;
        cur_hidden = hidden;
        cur_inter = inter;
        next_job.store(0, std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lk(mu);
            active_workers = workers.size();
            ++generation;
        }
        cv_work.notify_all();
        execute_assigned();
        {
            std::unique_lock<std::mutex> lk(mu);
            cv_done.wait(lk, [&]() { return active_workers == 0; });
        }
    }
};

CpuColdMoeExecutor::CpuColdMoeExecutor(std::size_t threads) : impl_(new Impl(threads)) {}
CpuColdMoeExecutor::~CpuColdMoeExecutor() { delete impl_; }

void CpuColdMoeExecutor::run_batch(std::span<const CpuColdJob> jobs, std::size_t hidden, std::size_t intermediate) {
    impl_->run_batch(jobs, hidden, intermediate);
}

bool CpuColdMoeExecutor::has_avx_vnni() const noexcept { return impl_->use_avxvnni; }
std::size_t CpuColdMoeExecutor::thread_count() const noexcept { return impl_->num_threads; }

} // namespace maya::qwen4
