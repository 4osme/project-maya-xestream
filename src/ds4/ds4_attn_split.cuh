// src/ds4/ds4_attn_split.cuh - pure-C++ Split-KV ("flash-decoding") sparse attention for decode (T=1) & verify (T=2..5)
// Adapted from Strata's dsv41/ds4_attn_split.cuh (pure C++, no PTX: works on CUDA, HIP, and Intel SYCL).
#pragma once
#include "ds4_kernels.cuh"
#include "ds4_numerics.cuh"
#include <cuda_fp16.h>
#include <algorithm>
#include <cstdlib>
#include <mutex>

namespace maya::ds4 {
namespace attnsplit {

__device__ __forceinline__ uint16_t f2bf_exact(float f) {
    return (uint16_t) (__float_as_uint(f) >> 16);
}
__device__ __forceinline__ float e2m1_x2p14(uint32_t c) {
    return __half2float(__ushort_as_half((unsigned short) (((c & 8u) << 12) | ((c & 7u) << 9))));
}
__device__ __forceinline__ float wsum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float wmax(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

// d = 512 only (a thread owns 2 output values, a lane 16 values of a row)
template <int G, int R>
__global__ void __launch_bounds__(256) attn_part(const float* __restrict__ q, const uint16_t* __restrict__ win,
                                                 const uint8_t* __restrict__ ckv, size_t ckv_row_bytes,
                                                 const int* __restrict__ sel, int sel_stride, AttnRows ar, int heads,
                                                 float scale, float* __restrict__ part, float* __restrict__ ml,
                                                 int nsplit) {
    constexpr int D = 512;
    __shared__ __align__(16) uint16_t rows[R][D];
    __shared__ float sc[G][R];
    __shared__ float4 pr[R][(G + 3) / 4];
    __shared__ float mloc[G], lloc[G];
    const int hg = blockIdx.x, chunk = blockIdx.y, t = blockIdx.z;
    const int n_win = ar.nwin[t], n_sel = ar.nsel[t], total = n_win + n_sel;
    const int j0 = chunk * R;
    if (j0 >= total) return;
    const int nr = min(R, total - j0);
    const int lane = threadIdx.x & 31, wp = threadIdx.x >> 5;
    float qv[G][16];
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const float4* qp = (const float4*) (q + ((size_t) t * heads + hg * G + g) * D + lane * 16);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 v = qp[i];
            qv[g][4 * i] = v.x;
            qv[g][4 * i + 1] = v.y;
            qv[g][4 * i + 2] = v.z;
            qv[g][4 * i + 3] = v.w;
        }
    }
    constexpr int RPW = (R + 7) / 8;
    uint4 wa[RPW][2];
    uint2 cwv[RPW];
    uint32_t sbv[RPW];
    int rowoff[RPW];
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int jj = wp + 8 * i, j = j0 + jj;
        rowoff[i] = -1;
        if (jj < nr) {
            if (j < n_win) {
                const uint4* src = (const uint4*) (win + (size_t) (ar.win0[t] + j) * D + lane * 16);
                wa[i][0] = src[0];
                wa[i][1] = src[1];
            } else {
                rowoff[i] = sel[(size_t) t * sel_stride + (j - n_win)];
            }
        }
    }
#pragma unroll
    for (int i = 0; i < RPW; ++i)
        if (rowoff[i] >= 0) {
            const uint8_t* r = ckv + (size_t) rowoff[i] * ckv_row_bytes;
            cwv[i] = *(const uint2*) (r + lane * 8);
            sbv[i] = r[D / 2 + lane];
        }
#pragma unroll
    for (int i = 0; i < RPW; ++i) {
        const int jj = wp + 8 * i;
        if (jj >= nr) continue;
        uint4* dst = (uint4*) &rows[jj][lane * 16];
        if (rowoff[i] < 0) {
            dst[0] = wa[i][0];
            dst[1] = wa[i][1];
        } else {
            const float s = e4m3_value((uint8_t) sbv[i]) * 16384.0f;
            uint32_t o[8];
#pragma unroll
            for (int w = 0; w < 2; ++w) {
                const uint32_t c = w ? cwv[i].y : cwv[i].x;
#pragma unroll
                for (int x = 0; x < 4; ++x) {
                    const uint32_t b = c >> (8 * x);
                    const uint16_t lo = f2bf_exact(e2m1_x2p14(b) * s), hi = f2bf_exact(e2m1_x2p14(b >> 4) * s);
                    o[4 * w + x] = (uint32_t) lo | ((uint32_t) hi << 16);
                }
            }
            dst[0] = make_uint4(o[0], o[1], o[2], o[3]);
            dst[1] = make_uint4(o[4], o[5], o[6], o[7]);
        }
    }
    __syncthreads();
    for (int jj = wp; jj < nr; jj += 8) {
        const uint4 a = *(const uint4*) &rows[jj][lane * 16], b = *(const uint4*) &rows[jj][lane * 16 + 8];
        float kv[16];
        const uint32_t w[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            kv[2 * i] = __uint_as_float(w[i] << 16);
            kv[2 * i + 1] = __uint_as_float(w[i] & 0xffff0000u);
        }
#pragma unroll
        for (int g = 0; g < G; ++g) {
            float s = 0.f;
#pragma unroll
            for (int i = 0; i < 16; ++i) s += qv[g][i] * kv[i];
            s = wsum(s);
            if (lane == 0) sc[g][jj] = s * scale;
        }
    }
    __syncthreads();
    if (wp < G) {
        float m = -INFINITY;
        for (int j = lane; j < nr; j += 32) m = fmaxf(m, sc[wp][j]);
        m = wmax(m);
        float l = 0.f;
        for (int j = lane; j < nr; j += 32) {
            const float p = __expf(sc[wp][j] - m);
            sc[wp][j] = p;
            l += p;
        }
        l = wsum(l);
        if (lane == 0) {
            mloc[wp] = m;
            lloc[wp] = l;
        }
    }
    __syncthreads();
    for (int i = threadIdx.x; i < nr * G; i += 256) {
        const int j = i / G, g = i % G;
        ((float*) &pr[j][0])[g] = sc[g][j];
    }
    __syncthreads();
    float o0[G], o1[G];
#pragma unroll
    for (int g = 0; g < G; ++g) o0[g] = o1[g] = 0.f;
    const int c = threadIdx.x * 2;
    for (int j = 0; j < nr; ++j) {
        const uint32_t kw = *(const uint32_t*) &rows[j][c];
        const float k0 = __uint_as_float(kw << 16), k1 = __uint_as_float(kw & 0xffff0000u);
        const float* p = (const float*) &pr[j][0];
#pragma unroll
        for (int g = 0; g < G; ++g) {
            o0[g] += p[g] * k0;
            o1[g] += p[g] * k1;
        }
    }
#pragma unroll
    for (int g = 0; g < G; ++g) {
        const size_t bi = ((size_t) t * heads + hg * G + g) * nsplit + chunk;
        *(float2*) (part + bi * D + c) = make_float2(o0[g], o1[g]);
        if (threadIdx.x == 0) {
            ml[bi * 2] = mloc[g];
            ml[bi * 2 + 1] = lloc[g];
        }
    }
}

__global__ void __launch_bounds__(256) attn_merge(const float* __restrict__ part, const float* __restrict__ ml,
                                                  const float* __restrict__ sink, int heads, int nsplit, int R,
                                                  AttnRows ar, float* __restrict__ out) {
    constexpr int D = 512;
    const int h = blockIdx.x, t = blockIdx.y;
    const int total = ar.nwin[t] + ar.nsel[t];
    const int ns = (total + R - 1) / R;
    const size_t base = ((size_t) t * heads + h) * nsplit;
    float M = sink[h];
    for (int s = 0; s < ns; ++s) M = fmaxf(M, ml[(base + s) * 2]);
    float den = __expf(sink[h] - M);
    for (int s = 0; s < ns; ++s) den += ml[(base + s) * 2 + 1] * __expf(ml[(base + s) * 2] - M);
    const int c = threadIdx.x * 2;
    float a0 = 0.f, a1 = 0.f;
    for (int s = 0; s < ns; ++s) {
        const float w = __expf(ml[(base + s) * 2] - M);
        const float2 v = *(const float2*) (part + (base + s) * D + c);
        a0 += w * v.x;
        a1 += w * v.y;
    }
    *(float2*) (out + ((size_t) t * heads + h) * D + c) = make_float2(a0 / den, a1 / den);
}

struct SplitBuf {
    float* part = nullptr;
    float* ml = nullptr;
    size_t cap_blocks = 0;   // T * heads * nsplit
};

inline bool ensure_split_buf(int dev, size_t need_blocks, SplitBuf& out) {
    static std::mutex mu;
    static SplitBuf bufs[16];
    if (dev < 0 || dev >= 16) return false;
    std::lock_guard<std::mutex> lk(mu);
    SplitBuf& b = bufs[dev];
    if (need_blocks > b.cap_blocks) {
        if (b.part) cudaFree(b.part);
        if (b.ml) cudaFree(b.ml);
        b.part = nullptr;
        b.ml = nullptr;
        b.cap_blocks = 0;
        const size_t cap = std::max(need_blocks, (size_t) 5 * 64 * 32);
        if (cudaMalloc(&b.part, cap * 512 * sizeof(float)) != cudaSuccess ||
            cudaMalloc(&b.ml, cap * 2 * sizeof(float)) != cudaSuccess) {
            if (b.part) cudaFree(b.part);
            if (b.ml) cudaFree(b.ml);
            b.part = nullptr;
            b.ml = nullptr;
            return false;
        }
        b.cap_blocks = cap;
    }
    out = b;
    return true;
}

inline bool try_sparse_attn_split(const float* q, const uint16_t* win, const uint8_t* ckv, const int* sel,
                                  int sel_stride, const AttnRows& ar, const float* sink, int heads, int T, float scale,
                                  float* out, cudaStream_t s) {
    static const bool enabled = [] {
        const char* e = std::getenv("DS4_ATTN_SPLIT");
        return e == nullptr ? true : (std::atoi(e) != 0);
    }();
    if (!enabled || ar.gen != 0 || ar.tree != 0 || T < 1 || T > 5 || (heads % 4) != 0) return false;
    int total_max = 0;
    for (int t = 0; t < T; ++t) total_max = std::max(total_max, ar.nwin[t] + ar.nsel[t]);
    constexpr int G = 4;
    constexpr int R = 32;   // 32 KB SLM (fits 64 KB SLM limit on Intel Xe2 with 2+ WG/Xe-core)
    if (total_max < R * 2) return false;   // need >= 2 chunks to beat single-pass
    const int nsplit = (total_max + R - 1) / R;
    int dev = 0;
    cudaGetDevice(&dev);
    SplitBuf sc{};
    if (!ensure_split_buf(dev, (size_t) T * heads * nsplit, sc)) return false;
    const size_t ckv_row_bytes = kv_row_bytes(kKvFp4, 512);
    attn_part<G, R><<<dim3(heads / G, nsplit, T), 256, 0, s>>>(
        q, win, ckv, ckv_row_bytes, sel, sel_stride, ar, heads, scale, sc.part, sc.ml, nsplit);
    attn_merge<<<dim3(heads, T), 256, 0, s>>>(sc.part, sc.ml, sink, heads, nsplit, R, ar, out);
    return true;
}

}   // namespace attnsplit
}   // namespace maya::ds4
