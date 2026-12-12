#include "cpu_cold_moe.hpp"

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#include <immintrin.h>
#ifdef _WIN32
#include <intrin.h>
#endif
#endif

#if defined(__clang__) || defined(__GNUC__)
#define MAYA_CPU_TARGET(x) __attribute__((target(x)))
#else
#define MAYA_CPU_TARGET(x)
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
MAYA_CPU_TARGET("avx2,fma,avxvnni")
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

MAYA_CPU_TARGET("avx2,fma,avxvnni")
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

MAYA_CPU_TARGET("avx2,fma")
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

void fwht_inplace_scalar(float* x, std::size_t n) {
    for (std::size_t len = 1; len < n; len <<= 1) {
        const std::size_t step = len << 1;
        for (std::size_t i = 0; i < n; i += step) {
            for (std::size_t j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    const float inv_sqrt = 1.0f / std::sqrt(static_cast<float>(n));
    for (std::size_t i = 0; i < n; ++i) x[i] *= inv_sqrt;
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
MAYA_CPU_TARGET("avx2,fma")
void fwht_inplace_avx2(float* x, std::size_t n) {
    for (std::size_t len = 1; len < 8 && len < n; len <<= 1) {
        const std::size_t step = len << 1;
        for (std::size_t i = 0; i < n; i += step) {
            for (std::size_t j = 0; j < len; ++j) {
                const float a = x[i + j];
                const float b = x[i + j + len];
                x[i + j] = a + b;
                x[i + j + len] = a - b;
            }
        }
    }
    for (std::size_t len = 8; len < n; len <<= 1) {
        const std::size_t step = len << 1;
        for (std::size_t i = 0; i < n; i += step) {
            for (std::size_t j = 0; j < len; j += 8) {
                const __m256 a = _mm256_loadu_ps(x + i + j);
                const __m256 b = _mm256_loadu_ps(x + i + j + len);
                _mm256_storeu_ps(x + i + j, _mm256_add_ps(a, b));
                _mm256_storeu_ps(x + i + j + len, _mm256_sub_ps(a, b));
            }
        }
    }
    const __m256 vs = _mm256_set1_ps(1.0f / std::sqrt(static_cast<float>(n)));
    for (std::size_t i = 0; i < n; i += 8) {
        _mm256_storeu_ps(x + i, _mm256_mul_ps(_mm256_loadu_ps(x + i), vs));
    }
}
#endif

void quantize_row_per_token(const float* src, std::size_t K, QuantInput& q) {
    q.groups = 1;
    float amax = 0.0f;
    for (std::size_t i = 0; i < K; ++i) {
        const float a = std::fabs(src[i]);
        if (a > amax) amax = a;
    }
    const float scale = (amax > 0.0f) ? (amax / 127.0f) : 0.0f;
    const float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    q.scales[0] = scale;
    alignas(64) std::int8_t qbuf[kMaxGroups * kGroupK];
    std::int32_t sum = 0;
    for (std::size_t i = 0; i < K; ++i) {
        const float v = src[i] * inv;
        int iv = static_cast<int>(std::nearbyintf(v));
        if (iv > 127) iv = 127;
        if (iv < -127) iv = -127;
        qbuf[i] = static_cast<std::int8_t>(iv);
        sum += iv;
    }
    q.sum_q[0] = sum;
    const std::size_t k_words_i4 = K / 8;
    for (std::size_t kw = 0; kw < k_words_i4; ++kw) {
        const std::size_t b = kw * 8;
        q.i4_even[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 0])) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 2])) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 4])) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 6])) << 24);
        q.i4_odd[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 1])) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 3])) << 8) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 5])) << 16) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(qbuf[b + 7])) << 24);
    }
    std::memcpy(q.i8_words, qbuf, K);
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
MAYA_CPU_TARGET("avx2,fma,avxvnni")
void matvec_pc_i4_avxvnni(const std::uint32_t* w, std::size_t N, std::size_t K,
                          const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t k_words = K / 8;
    const std::size_t tile_words = (1 + k_words) * kTileN;
    const __m256i m88 = _mm256_set1_epi32(static_cast<int>(0x88888888u));
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256 as = _mm256_set1_ps(q.scales[0]);
    const __m256i bias = _mm256_set1_epi32(8 * q.sum_q[0]);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        const std::uint32_t* blk = w + nt * tile_words;
        const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
        const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const std::uint32_t* wp = blk + kTileN;
        for (std::size_t kw = 0; kw < k_words; ++kw, wp += kTileN) {
            const __m256i ae = _mm256_set1_epi32(static_cast<int>(q.i4_even[kw]));
            const __m256i ao = _mm256_set1_epi32(static_cast<int>(q.i4_odd[kw]));
            const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m88);
            const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m88);
            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(wu0, m0f), ae);
            acc0 = _mm256_dpbusd_epi32(acc0, _mm256_and_si256(_mm256_srli_epi16(wu0, 4), m0f), ao);
            acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(wu1, m0f), ae);
            acc1 = _mm256_dpbusd_epi32(acc1, _mm256_and_si256(_mm256_srli_epi16(wu1, 4), m0f), ao);
        }
        acc0 = _mm256_sub_epi32(acc0, bias);
        acc1 = _mm256_sub_epi32(acc1, bias);
        _mm256_storeu_ps(out + nt * kTileN, _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as)));
        _mm256_storeu_ps(out + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as)));
    }
}

MAYA_CPU_TARGET("avx2,fma,avxvnni")
void matvec_pc_i8_avxvnni(const std::uint32_t* w, std::size_t N, std::size_t K,
                          const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t k_words = K / 4;
    const std::size_t tile_words = (1 + k_words) * kTileN;
    const __m256i m80 = _mm256_set1_epi32(static_cast<int>(0x80808080u));
    const __m256 as = _mm256_set1_ps(q.scales[0]);
    const __m256i bias = _mm256_set1_epi32(128 * q.sum_q[0]);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        const std::uint32_t* blk = w + nt * tile_words;
        const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
        const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const std::uint32_t* wp = blk + kTileN;
        for (std::size_t kw = 0; kw < k_words; ++kw, wp += kTileN) {
            const __m256i av = _mm256_set1_epi32(static_cast<int>(q.i8_words[kw]));
            const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m80);
            const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m80);
            acc0 = _mm256_dpbusd_epi32(acc0, wu0, av);
            acc1 = _mm256_dpbusd_epi32(acc1, wu1, av);
        }
        acc0 = _mm256_sub_epi32(acc0, bias);
        acc1 = _mm256_sub_epi32(acc1, bias);
        _mm256_storeu_ps(out + nt * kTileN, _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as)));
        _mm256_storeu_ps(out + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as)));
    }
}

MAYA_CPU_TARGET("avx2,fma")
void matvec_pc_i4_avx2(const std::uint32_t* w, std::size_t N, std::size_t K,
                       const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t k_words = K / 8;
    const std::size_t tile_words = (1 + k_words) * kTileN;
    const __m256i m88 = _mm256_set1_epi32(static_cast<int>(0x88888888u));
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256i ones16 = _mm256_set1_epi16(1);
    const __m256 as = _mm256_set1_ps(q.scales[0]);
    const __m256i bias = _mm256_set1_epi32(8 * q.sum_q[0]);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        const std::uint32_t* blk = w + nt * tile_words;
        const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
        const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
        __m256i acc0 = _mm256_setzero_si256();
        __m256i acc1 = _mm256_setzero_si256();
        const std::uint32_t* wp = blk + kTileN;
        for (std::size_t kw = 0; kw < k_words; ++kw, wp += kTileN) {
            const __m256i ae = _mm256_set1_epi32(static_cast<int>(q.i4_even[kw]));
            const __m256i ao = _mm256_set1_epi32(static_cast<int>(q.i4_odd[kw]));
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
        _mm256_storeu_ps(out + nt * kTileN, _mm256_mul_ps(_mm256_cvtepi32_ps(acc0), _mm256_mul_ps(ws0, as)));
        _mm256_storeu_ps(out + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(acc1), _mm256_mul_ps(ws1, as)));
    }
}
#endif

void matvec_pc_scalar(const std::uint32_t* w, std::uint8_t bits, std::size_t N, std::size_t K,
                      const QuantInput& q, float* out) {
    const std::size_t tiles = N / kTileN;
    const std::size_t per_word = 32u / bits;
    const std::size_t k_words = K / per_word;
    const std::size_t tile_words = (1 + k_words) * kTileN;
    const std::uint32_t mask = (1u << bits) - 1u;
    const int sign_bit = 1 << (bits - 1);
    const float a_scale = q.scales[0];
    const auto* aq = reinterpret_cast<const std::int8_t*>(q.i8_words);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        const std::uint32_t* blk = w + nt * tile_words;
        const auto* w_scales = reinterpret_cast<const float*>(blk);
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
            out[nt * kTileN + nl] = static_cast<float>(dot[nl]) * w_scales[nl] * a_scale;
        }
    }
}

void run_matvec_pc(const std::uint32_t* w, std::uint8_t bits, std::size_t N, std::size_t K,
                   const QuantInput& q, float* out, bool use_avxvnni, bool use_avx2) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
    if (use_avxvnni) {
        if (bits == 4) { matvec_pc_i4_avxvnni(w, N, K, q, out); return; }
        if (bits == 8) { matvec_pc_i8_avxvnni(w, N, K, q, out); return; }
    }
    if (use_avx2 && bits == 4) {
        matvec_pc_i4_avx2(w, N, K, q, out);
        return;
    }
#else
    (void)use_avxvnni;
    (void)use_avx2;
#endif
    matvec_pc_scalar(w, bits, N, K, q, out);
}

void run_fwht(float* x, std::size_t n, bool use_avx2) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
    if (use_avx2 && n >= 8 && (n % 8 == 0)) {
        fwht_inplace_avx2(x, n);
        return;
    }
#else
    (void)use_avx2;
#endif
    fwht_inplace_scalar(x, n);
}

void run_one_job(const CpuColdJob& job, std::size_t hidden, std::size_t inter,
                 bool use_avxvnni, bool use_avx2) {
    QuantInput q_in;
    alignas(64) std::array<float, 2048> gate_buf{};
    alignas(64) std::array<float, 2048> up_buf{};

    if (job.hadamard) {
        alignas(64) std::array<float, 2048> in_rot{};
        std::memcpy(in_rot.data(), job.input, hidden * sizeof(float));
        run_fwht(in_rot.data(), hidden, use_avx2);
        quantize_row_per_token(in_rot.data(), hidden, q_in);

        run_matvec_pc(job.gate, job.gate_bits, inter, hidden, q_in, gate_buf.data(), use_avxvnni, use_avx2);
        run_matvec_pc(job.up, job.up_bits, inter, hidden, q_in, up_buf.data(), use_avxvnni, use_avx2);

        for (std::size_t i = 0; i < inter; ++i) {
            const float g = gate_buf[i];
            const float silu = g / (1.0f + std::exp(-g));
            float p = silu * up_buf[i];
            if (!std::isfinite(p)) p = 0.0f;
            gate_buf[i] = p;
        }

        run_fwht(gate_buf.data(), inter, use_avx2);
        QuantInput q_mid;
        quantize_row_per_token(gate_buf.data(), inter, q_mid);
        run_matvec_pc(job.down, job.down_bits, hidden, inter, q_mid, job.output, use_avxvnni, use_avx2);
        return;
    }

    quantize_row(job.input, hidden, q_in);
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

void pack_prequant_row(const std::int8_t* qbuf, float scale, std::size_t K, QuantInput& q) {
    q.groups = 1;
    q.scales[0] = scale;
    std::int32_t sum = 0;
    const std::size_t k_words_i4 = K / 8;
    for (std::size_t kw = 0; kw < k_words_i4; ++kw) {
        const std::size_t b = kw * 8;
        const std::int8_t v0 = qbuf[b + 0], v1 = qbuf[b + 1], v2 = qbuf[b + 2], v3 = qbuf[b + 3];
        const std::int8_t v4 = qbuf[b + 4], v5 = qbuf[b + 5], v6 = qbuf[b + 6], v7 = qbuf[b + 7];
        sum += static_cast<int>(v0) + static_cast<int>(v1) + static_cast<int>(v2) + static_cast<int>(v3) +
               static_cast<int>(v4) + static_cast<int>(v5) + static_cast<int>(v6) + static_cast<int>(v7);
        q.i4_even[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(v0)) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v2)) << 8) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v4)) << 16) |
                        (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v6)) << 24);
        q.i4_odd[kw] = static_cast<std::uint32_t>(static_cast<std::uint8_t>(v1)) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v3)) << 8) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v5)) << 16) |
                       (static_cast<std::uint32_t>(static_cast<std::uint8_t>(v7)) << 24);
    }
    q.sum_q[0] = sum;
    std::memcpy(q.i8_words, qbuf, K);
}

#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
MAYA_CPU_TARGET("avx2,fma,avxvnni")
void matvec_pc_i4_4row_avxvnni(const std::uint32_t* w, std::size_t N, std::size_t K,
                               const QuantInput* const qs[4], float* const outs[4]) {
    const std::size_t tiles = N / kTileN;
    const std::size_t k_words = K / 8;
    const std::size_t tile_words = (1 + k_words) * kTileN;
    const __m256i m88 = _mm256_set1_epi32(static_cast<int>(0x88888888u));
    const __m256i m0f = _mm256_set1_epi32(0x0F0F0F0F);
    const __m256 as0 = _mm256_set1_ps(qs[0]->scales[0]);
    const __m256 as1 = _mm256_set1_ps(qs[1]->scales[0]);
    const __m256 as2 = _mm256_set1_ps(qs[2]->scales[0]);
    const __m256 as3 = _mm256_set1_ps(qs[3]->scales[0]);
    const __m256i b0 = _mm256_set1_epi32(8 * qs[0]->sum_q[0]);
    const __m256i b1 = _mm256_set1_epi32(8 * qs[1]->sum_q[0]);
    const __m256i b2 = _mm256_set1_epi32(8 * qs[2]->sum_q[0]);
    const __m256i b3 = _mm256_set1_epi32(8 * qs[3]->sum_q[0]);

    for (std::size_t nt = 0; nt < tiles; ++nt) {
        const std::uint32_t* blk = w + nt * tile_words;
        const __m256 ws0 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk));
        const __m256 ws1 = _mm256_loadu_ps(reinterpret_cast<const float*>(blk + 8));
        __m256i a00 = _mm256_setzero_si256(), a01 = _mm256_setzero_si256();
        __m256i a10 = _mm256_setzero_si256(), a11 = _mm256_setzero_si256();
        __m256i a20 = _mm256_setzero_si256(), a21 = _mm256_setzero_si256();
        __m256i a30 = _mm256_setzero_si256(), a31 = _mm256_setzero_si256();
        const std::uint32_t* wp = blk + kTileN;
        for (std::size_t kw = 0; kw < k_words; ++kw, wp += kTileN) {
            const __m256i wu0 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp)), m88);
            const __m256i wu1 = _mm256_xor_si256(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(wp + 8)), m88);
            const __m256i w0e = _mm256_and_si256(wu0, m0f);
            const __m256i w0o = _mm256_and_si256(_mm256_srli_epi16(wu0, 4), m0f);
            const __m256i w1e = _mm256_and_si256(wu1, m0f);
            const __m256i w1o = _mm256_and_si256(_mm256_srli_epi16(wu1, 4), m0f);

            const __m256i e0 = _mm256_set1_epi32(static_cast<int>(qs[0]->i4_even[kw]));
            const __m256i o0 = _mm256_set1_epi32(static_cast<int>(qs[0]->i4_odd[kw]));
            a00 = _mm256_dpbusd_epi32(a00, w0e, e0); a00 = _mm256_dpbusd_epi32(a00, w0o, o0);
            a01 = _mm256_dpbusd_epi32(a01, w1e, e0); a01 = _mm256_dpbusd_epi32(a01, w1o, o0);

            const __m256i e1 = _mm256_set1_epi32(static_cast<int>(qs[1]->i4_even[kw]));
            const __m256i o1 = _mm256_set1_epi32(static_cast<int>(qs[1]->i4_odd[kw]));
            a10 = _mm256_dpbusd_epi32(a10, w0e, e1); a10 = _mm256_dpbusd_epi32(a10, w0o, o1);
            a11 = _mm256_dpbusd_epi32(a11, w1e, e1); a11 = _mm256_dpbusd_epi32(a11, w1o, o1);

            const __m256i e2 = _mm256_set1_epi32(static_cast<int>(qs[2]->i4_even[kw]));
            const __m256i o2 = _mm256_set1_epi32(static_cast<int>(qs[2]->i4_odd[kw]));
            a20 = _mm256_dpbusd_epi32(a20, w0e, e2); a20 = _mm256_dpbusd_epi32(a20, w0o, o2);
            a21 = _mm256_dpbusd_epi32(a21, w1e, e2); a21 = _mm256_dpbusd_epi32(a21, w1o, o2);

            const __m256i e3 = _mm256_set1_epi32(static_cast<int>(qs[3]->i4_even[kw]));
            const __m256i o3 = _mm256_set1_epi32(static_cast<int>(qs[3]->i4_odd[kw]));
            a30 = _mm256_dpbusd_epi32(a30, w0e, e3); a30 = _mm256_dpbusd_epi32(a30, w0o, o3);
            a31 = _mm256_dpbusd_epi32(a31, w1e, e3); a31 = _mm256_dpbusd_epi32(a31, w1o, o3);
        }
        _mm256_storeu_ps(outs[0] + nt * kTileN,     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a00, b0)), _mm256_mul_ps(ws0, as0)));
        _mm256_storeu_ps(outs[0] + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a01, b0)), _mm256_mul_ps(ws1, as0)));
        _mm256_storeu_ps(outs[1] + nt * kTileN,     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a10, b1)), _mm256_mul_ps(ws0, as1)));
        _mm256_storeu_ps(outs[1] + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a11, b1)), _mm256_mul_ps(ws1, as1)));
        _mm256_storeu_ps(outs[2] + nt * kTileN,     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a20, b2)), _mm256_mul_ps(ws0, as2)));
        _mm256_storeu_ps(outs[2] + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a21, b2)), _mm256_mul_ps(ws1, as2)));
        _mm256_storeu_ps(outs[3] + nt * kTileN,     _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a30, b3)), _mm256_mul_ps(ws0, as3)));
        _mm256_storeu_ps(outs[3] + nt * kTileN + 8, _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(a31, b3)), _mm256_mul_ps(ws1, as3)));
    }
}
#endif

void run_matvec_pc_4row(const std::uint32_t* w, std::uint8_t bits, std::size_t N, std::size_t K,
                        const QuantInput* const qs[4], float* const outs[4],
                        bool use_avxvnni, bool use_avx2) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
    if (use_avxvnni && bits == 4) {
        matvec_pc_i4_4row_avxvnni(w, N, K, qs, outs);
        return;
    }
#endif
    for (int r = 0; r < 4; ++r) {
        run_matvec_pc(w, bits, N, K, *qs[r], outs[r], use_avxvnni, use_avx2);
    }
}

void run_one_prefill_job(const CpuColdPrefillJob& job, const QuantInput* q_rows,
                         std::size_t hidden, std::size_t inter,
                         bool use_avxvnni, bool use_avx2) {
    alignas(64) std::array<float, 4 * 2048> gate_buf{};
    alignas(64) std::array<float, 4 * 2048> up_buf{};
    std::array<QuantInput, 4> q_mid{};

    std::size_t r = 0;
    for (; r + 4 <= job.count; r += 4) {
        const QuantInput* q_ptrs[4] = {
            &q_rows[job.tok_indices[r + 0]], &q_rows[job.tok_indices[r + 1]],
            &q_rows[job.tok_indices[r + 2]], &q_rows[job.tok_indices[r + 3]],
        };
        float* g_ptrs[4] = {
            gate_buf.data() + 0 * inter, gate_buf.data() + 1 * inter,
            gate_buf.data() + 2 * inter, gate_buf.data() + 3 * inter,
        };
        float* u_ptrs[4] = {
            up_buf.data() + 0 * inter, up_buf.data() + 1 * inter,
            up_buf.data() + 2 * inter, up_buf.data() + 3 * inter,
        };
        run_matvec_pc_4row(job.gate, job.gate_bits, inter, hidden, q_ptrs, g_ptrs, use_avxvnni, use_avx2);
        run_matvec_pc_4row(job.up, job.up_bits, inter, hidden, q_ptrs, u_ptrs, use_avxvnni, use_avx2);
        const QuantInput* qm_ptrs[4] = {&q_mid[0], &q_mid[1], &q_mid[2], &q_mid[3]};
        float* o_ptrs[4] = {
            job.out_base + (r + 0) * hidden, job.out_base + (r + 1) * hidden,
            job.out_base + (r + 2) * hidden, job.out_base + (r + 3) * hidden,
        };
        for (int k = 0; k < 4; ++k) {
            float* gb = g_ptrs[k];
            const float* ub = u_ptrs[k];
            for (std::size_t i = 0; i < inter; ++i) {
                const float g = gb[i];
                const float silu = g / (1.0f + std::exp(-g));
                float p = silu * ub[i];
                if (!std::isfinite(p)) p = 0.0f;
                gb[i] = p;
            }
            run_fwht(gb, inter, use_avx2);
            quantize_row_per_token(gb, inter, q_mid[k]);
        }
        run_matvec_pc_4row(job.down, job.down_bits, hidden, inter, qm_ptrs, o_ptrs, use_avxvnni, use_avx2);
    }
    for (; r < job.count; ++r) {
        const QuantInput& qi = q_rows[job.tok_indices[r]];
        run_matvec_pc(job.gate, job.gate_bits, inter, hidden, qi, gate_buf.data(), use_avxvnni, use_avx2);
        run_matvec_pc(job.up, job.up_bits, inter, hidden, qi, up_buf.data(), use_avxvnni, use_avx2);
        for (std::size_t i = 0; i < inter; ++i) {
            const float g = gate_buf[i];
            const float silu = g / (1.0f + std::exp(-g));
            float p = silu * up_buf[i];
            if (!std::isfinite(p)) p = 0.0f;
            gate_buf[i] = p;
        }
        run_fwht(gate_buf.data(), inter, use_avx2);
        quantize_row_per_token(gate_buf.data(), inter, q_mid[0]);
        run_matvec_pc(job.down, job.down_bits, hidden, inter, q_mid[0], job.out_base + r * hidden, use_avxvnni, use_avx2);
    }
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

    int task_mode = 0; // 0 = decode jobs, 1 = prefill pack, 2 = prefill jobs
    std::span<const CpuColdJob> cur_jobs;
    std::span<const CpuColdPrefillJob> cur_pjobs;
    const std::int8_t* cur_pc_q = nullptr;
    const float* cur_pc_sc = nullptr;
    std::size_t cur_total_rows = 0;
    std::vector<QuantInput> prefill_q_rows;
    std::size_t cur_hidden = 0;
    std::size_t cur_inter = 0;
    std::atomic<std::size_t> next_job{0};

    explicit Impl(std::size_t requested_threads) {
#if (defined(__x86_64__) || defined(_M_X64)) && !defined(__SYCL_DEVICE_ONLY__)
#if defined(_WIN32)
        int regs[4] = {0, 0, 0, 0};
        __cpuidex(regs, 0, 0);
        const int max_leaf = regs[0];
        bool has_avx2 = false;
        bool has_fma = false;
        bool has_avxvnni = false;
        if (max_leaf >= 1) {
            __cpuidex(regs, 1, 0);
            has_fma = (regs[2] & (1 << 12)) != 0;
            const bool has_osxsave = (regs[2] & (1 << 27)) != 0;
            const bool has_avx = (regs[2] & (1 << 28)) != 0;
            if (has_osxsave && has_avx && ((_xgetbv(0) & 6) == 6) && max_leaf >= 7) {
                __cpuidex(regs, 7, 0);
                has_avx2 = (regs[1] & (1 << 5)) != 0;
                if (regs[0] >= 1) {
                    __cpuidex(regs, 7, 1);
                    has_avxvnni = (regs[0] & (1 << 4)) != 0;
                }
            }
        }
        use_avxvnni = has_avxvnni && has_avx2 && has_fma;
        use_avx2 = has_avx2 && has_fma;
#else
        __builtin_cpu_init();
        use_avxvnni = __builtin_cpu_supports("avxvnni") && __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
        use_avx2 = __builtin_cpu_supports("avx2") && __builtin_cpu_supports("fma");
#endif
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
        if (task_mode == 0) {
            const std::size_t n = cur_jobs.size();
            while (true) {
                const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                run_one_job(cur_jobs[idx], cur_hidden, cur_inter, use_avxvnni, use_avx2);
            }
        } else if (task_mode == 1) {
            const std::size_t n = cur_total_rows;
            while (true) {
                const std::size_t r0 = next_job.fetch_add(16, std::memory_order_relaxed);
                if (r0 >= n) break;
                const std::size_t r1 = std::min(r0 + 16, n);
                for (std::size_t r = r0; r < r1; ++r) {
                    pack_prequant_row(cur_pc_q + r * cur_hidden, cur_pc_sc[r], cur_hidden, prefill_q_rows[r]);
                }
            }
        } else {
            const std::size_t n = cur_pjobs.size();
            while (true) {
                const std::size_t idx = next_job.fetch_add(1, std::memory_order_relaxed);
                if (idx >= n) break;
                run_one_prefill_job(cur_pjobs[idx], prefill_q_rows.data(), cur_hidden, cur_inter, use_avxvnni, use_avx2);
            }
        }
    }

    void dispatch_parallel(int mode) {
        task_mode = mode;
        next_job.store(0, std::memory_order_relaxed);
        if (num_threads <= 1) {
            execute_assigned();
            return;
        }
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
        dispatch_parallel(0);
    }

    void run_prefill_batch(std::span<const CpuColdPrefillJob> jobs,
                           const std::int8_t* pc_in_q, const float* pc_in_sc,
                           std::size_t total_rows, std::size_t hidden, std::size_t inter) {
        if (jobs.empty() || total_rows == 0) return;
        if (prefill_q_rows.size() < total_rows) prefill_q_rows.resize(total_rows);
        cur_pc_q = pc_in_q;
        cur_pc_sc = pc_in_sc;
        cur_total_rows = total_rows;
        cur_hidden = hidden;
        cur_inter = inter;
        dispatch_parallel(1);
        cur_pjobs = jobs;
        dispatch_parallel(2);
    }
};

CpuColdMoeExecutor::CpuColdMoeExecutor(std::size_t threads) : impl_(new Impl(threads)) {}
CpuColdMoeExecutor::~CpuColdMoeExecutor() { delete impl_; }

void CpuColdMoeExecutor::run_batch(std::span<const CpuColdJob> jobs, std::size_t hidden, std::size_t intermediate) {
    impl_->run_batch(jobs, hidden, intermediate);
}

void CpuColdMoeExecutor::run_prefill_batch(std::span<const CpuColdPrefillJob> jobs,
                                           const std::int8_t* pc_in_q, const float* pc_in_sc,
                                           std::size_t total_rows, std::size_t hidden, std::size_t intermediate) {
    impl_->run_prefill_batch(jobs, pc_in_q, pc_in_sc, total_rows, hidden, intermediate);
}

bool CpuColdMoeExecutor::has_avx_vnni() const noexcept { return impl_->use_avxvnni; }
std::size_t CpuColdMoeExecutor::thread_count() const noexcept { return impl_->num_threads; }

} // namespace maya::qwen4
