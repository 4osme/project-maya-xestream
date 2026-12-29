// src/ds4/ds4_xe2_opt.hpp - Helper utilities for Xe2 DS4.1 optimizations
// Keeps src/ds4/ds4_model.cu line-count neutral for tools/intel_src_pass.py LINE_PATCH.
#pragma once

#include "maya/platform/env_unified.hpp"
#include "ds4_gguf.cuh"

#include <cuda_runtime.h>

#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

namespace maya::ds4::xe2opt {

struct DraftHeadQ4State {
    uint8_t* ptr = nullptr;
    size_t ld = 0;
    bool tried = false;
};

inline bool try_run_draft_head_q4(DraftHeadQ4State& st, std::vector<void*>& dev_allocs,
                                  int dev_id, int head_fmt, const void* head_raw, int head_ld, int head_n,
                                  int D, const float* xn, int r0, int rows, float* out, size_t ld,
                                  cudaStream_t s) {
#ifdef MAYA_USE_SYCL
    static const bool draft_q4_on = maya::platform::env_bool("MAYA_DRAFT_HEAD_Q4", false, "DS4_DRAFT_HEAD_Q4");
    if (!draft_q4_on || head_fmt != 1 /* gg::kFmtQ8_0 */ || head_raw == nullptr ||
        (D & 255) != 0 || rows <= 0 || rows > 16) {
        return false;
    }
    if (!st.tried) {
        const size_t src_ld = head_ld > 0 ? (size_t) head_ld : (size_t) (D / 32) * 34u;
        const size_t q4_ld = (size_t) (D >> 8) * 144u;
        const size_t q4_bytes = (size_t) head_n * q4_ld;
        size_t free_b = 0, tot_b = 0;
        if (cudaMemGetInfo(&free_b, &tot_b) == cudaSuccess && free_b >= q4_bytes + (192ull << 20)) {
            st.tried = true;
            uint8_t* p = nullptr;
            if (cudaMalloc(&p, q4_bytes) == cudaSuccess &&
                maya::ds4::xe2::pack_q8_to_q4_xe2((const uint8_t*) head_raw, src_ld, D, head_n, p, q4_ld, s)) {
                st.ptr = p;
                st.ld = q4_ld;
                dev_allocs.push_back(p);
                std::fprintf(stderr,
                             "ds4: MAYA_DRAFT_HEAD_Q4=1: draft-only Q4 lm_head (%.1f MiB on CUDA%d; target stays exact Q8_0)\n",
                             (double) q4_bytes / (1024.0 * 1024.0), dev_id);
            } else if (p != nullptr) {
                cudaFree(p);
            }
        }
    }
    if (st.ptr != nullptr) {
        return maya::ds4::xe2::q4_mv_head_xe2(st.ptr, st.ld, D, head_n,
                                              xn + (size_t) r0 * D, rows,
                                              out + (size_t) r0 * ld, ld, s);
    }
#else
    (void) st; (void) dev_allocs; (void) dev_id; (void) head_fmt; (void) head_raw; (void) head_ld;
    (void) head_n; (void) D; (void) xn; (void) r0; (void) rows; (void) out; (void) ld; (void) s;
#endif
    return false;
}

// Persistent zero-spawn-overhead worker thread for async CPU-lane decode overlap with B70 PCIe DMA + GPU kernels.
struct AsyncCpuWorker {
    std::mutex mu;
    std::condition_variable cv;
    std::function<void()> fn;
    bool busy = false;
    bool stop = false;
    std::thread th;

    void ensure_started() {
        if (th.joinable()) return;
        stop = false;
        th = std::thread([this] {
            for (;;) {
                std::function<void()> job;
                {
                    std::unique_lock<std::mutex> lk(mu);
                    cv.wait(lk, [&] { return stop || busy; });
                    if (stop && !busy) break;
                    job = std::move(fn);
                }
                if (job) job();
                {
                    std::lock_guard<std::mutex> lk(mu);
                    busy = false;
                }
                cv.notify_all();
            }
        });
    }

    void start(std::function<void()> f) {
        ensure_started();
        {
            std::lock_guard<std::mutex> lk(mu);
            fn = std::move(f);
            busy = true;
        }
        cv.notify_one();
    }

    void wait() {
        std::unique_lock<std::mutex> lk(mu);
        cv.wait(lk, [&] { return !busy; });
    }

    ~AsyncCpuWorker() {
        if (th.joinable()) {
            {
                std::lock_guard<std::mutex> lk(mu);
                stop = true;
            }
            cv.notify_all();
            th.join();
        }
    }
};

// Parse MAYA_CPU_DECODE_EXPERTS (legacy DS4_SYNC_CPU_N):
//   "auto" or "-1" -> -1 (adaptive split scaled to n_off: ~38% capped at 6)
//   0              -> disabled
//   N > 0          -> up to N lightest offloaded experts per layer on async CPU lane
inline int parse_cpu_decode_experts() {
    const char* v = maya::platform::env_get("MAYA_CPU_DECODE_EXPERTS", "DS4_SYNC_CPU_N");
    if (v == nullptr) return 0;
    if (std::strcmp(v, "auto") == 0 || std::strcmp(v, "AUTO") == 0) return -1;
    const int n = std::atoi(v);
    return n < 0 ? -1 : n;
}

inline int resolve_cpu_decode_budget(int cfg, int n_off, int T) {
    if (cfg == 0 || n_off <= 0) return 0;
    if (cfg < 0) {
        // Empirical balance between B70 PCIe Gen5 x16 (56.8 GB/s) and Core Ultra 5 225 INT8 AVX-VNNI (1.65 ms / 4 exp):
        //   T==1 (n_off ~5): 0 on CPU (pure B70 avoids h_x D2H + CPU sync -> 22.9 tok/s)
        //   T>=2 (DSpark verify, n_off ~14-18): 2 lightest 1-token experts (~0.82 ms) overlap completely behind B70 PCIe!
        if (T <= 1) return 0;
        if (n_off >= 6) return 2;
        return (n_off >= 4) ? 1 : 0;
    }
    return cfg < n_off ? cfg : n_off;
}

}  // namespace maya::ds4::xe2opt
