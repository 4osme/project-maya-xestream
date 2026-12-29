// include/maya/platform/env_unified.hpp - Unified model-agnostic MAYA_* environment variable lookup
// with transparent backward-compatible fallback to legacy model-specific names (MAYA_DS4_*, DS4_*, MAYA_NC_*).
//
// Canonical unified env vars shared across maya-ds4 / maya-nemochonk / SYCL / CPU backends:
//   EXL3 / Kernel Tuning:
//     MAYA_EXL3_TILED          (legacy: MAYA_NC_EXL3_TILED, DS4_EXL3_TILED)
//     MAYA_EXL3_T1_PREQ        (legacy: MAYA_NC_EXL3_T1_PREQ)
//     MAYA_EXL3_SMALL_PREQ     (legacy: MAYA_NC_EXL3_SMALL_PREQ)
//     MAYA_EXL3_FAT_ROWS       (legacy: DS4_FAT_ROWS)
//     MAYA_EXL3_RAM_PIN        (legacy: DS4_EXL3_RAM_PIN)
//     MAYA_EXL3_RAM_GB         (legacy: DS4_EXL3_RAM_GB)
//   CPU AVX-VNNI / iGPU Hybrid Decode & Prefill:
//     MAYA_CPU_VNNI_I8         (legacy: DS4_CPU_VNNI_I8)
//     MAYA_CPU_DECODE_EXPERTS  (legacy: DS4_SYNC_CPU_N)
//     MAYA_CPU_DECODE_MAX_TOK  (legacy: DS4_SYNC_CPU_MAX_TOK)
//     MAYA_CPU_PREFILL_EXPERTS (legacy: DS4_PREFILL_CPU_EXPERTS)
//     MAYA_IGPU_HELPER         (legacy: DS4_IGPU_HELPER)
//     MAYA_IGPU_EXPERTS        (legacy: DS4_IGPU_EXPERTS)
//   Drafting / Head / Sampling:
//     MAYA_DRAFT_HEAD_Q4       (legacy: DS4_DRAFT_HEAD_Q4, MAYA_NC_SYCL_Q8_ESIMD)
//     MAYA_GPU_NUCLEUS         (legacy: DS4_GPU_NUCLEUS, MAYA_NC_GPU_NUCLEUS)
//   Multi-GPU / TP / Batching:
//     MAYA_TP                  (legacy: MAYA_NC_TP)
//     MAYA_TP_SHARES           (legacy: MAYA_NC_TP_SHARES)
//     MAYA_AR_OVERLAP          (legacy: MAYA_NC_AR_OVERLAP, MAYA_NC_TP_AR_OVERLAP)
//     MAYA_PREFILL_AR_I8       (legacy: MAYA_NC_PREFILL_AR_I8)
//     MAYA_BATCH_MAX           (legacy: MAYA_NC_BATCH_MAX, DS4_BATCH_MAX)
//   Engram Streaming:
//     MAYA_ENGRAM_THREADS      (legacy: DS4_ENGRAM_THREADS)
//     MAYA_ENGRAM_CACHE_MB     (legacy: DS4_ENGRAM_CACHE_MB)
//     MAYA_ENGRAM_LATE         (legacy: DS4_EG_LATE)
//   Profiling:
//     MAYA_PROF                (legacy: DS4_ROUND_TIMING, MAYA_NC_MICRO_PROF, MAYA_NC_DEC_PROF)
#pragma once

#include <cstdlib>
#include <cstring>

namespace maya::platform {

inline const char* env_get(const char* canonical,
                           const char* legacy1 = nullptr,
                           const char* legacy2 = nullptr,
                           const char* legacy3 = nullptr) {
    const char* keys[4] = {canonical, legacy1, legacy2, legacy3};
    for (const char* k : keys) {
        if (k == nullptr) continue;
        const char* v = std::getenv(k);
        if (v != nullptr && v[0] != '\0') return v;
    }
    return nullptr;
}

inline int env_int(const char* canonical, int default_val,
                   const char* legacy1 = nullptr,
                   const char* legacy2 = nullptr,
                   const char* legacy3 = nullptr) {
    const char* v = env_get(canonical, legacy1, legacy2, legacy3);
    return v != nullptr ? std::atoi(v) : default_val;
}

inline double env_double(const char* canonical, double default_val,
                         const char* legacy1 = nullptr,
                         const char* legacy2 = nullptr,
                         const char* legacy3 = nullptr) {
    const char* v = env_get(canonical, legacy1, legacy2, legacy3);
    return v != nullptr ? std::atof(v) : default_val;
}

inline bool env_bool(const char* canonical, bool default_val,
                     const char* legacy1 = nullptr,
                     const char* legacy2 = nullptr,
                     const char* legacy3 = nullptr) {
    const char* v = env_get(canonical, legacy1, legacy2, legacy3);
    if (v == nullptr) return default_val;
    auto eq_ci = [v](const char* w) {
        for (int i = 0;; ++i) {
            char a = v[i], b = w[i];
            if (a >= 'A' && a <= 'Z') a = (char) (a - 'A' + 'a');
            if (a != b) return false;
            if (a == '\0') return true;
        }
    };
    if (eq_ci("0") || eq_ci("false") || eq_ci("off") || eq_ci("no")) return false;
    return true;
}

}  // namespace maya::platform
