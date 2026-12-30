#pragma once
// Native Intel Xe2 ESIMD XMX FP16 DPAS kernels for NemoChonk-Nano Sparse-MQA prefill:
//   1) DSA Lightning Indexer scores (Ih == 4, Id == 128, F16 & Q8_0 idx_k_cache, M=32/64/128)
//   2) DSA Indexer Top-K (2-pass 128B LSC ESIMD radix + in-SLM refinement)
//   3) Flash MQA Prefill (H <= 16, D == 256, Vd == 256, F16 & Q8_0 KV cache, dense & top-k sparse, VRAM & ring+RAM)

#include <cstdint>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace nc_sycl_mqa {

void launch_indexer_scores_xe2_f16(sycl::queue & q,
                                   const float * idx_q, const float * idx_w,
                                   const uint8_t * idx_k_cache, float * scores,
                                   int score_stride, int T, int n_vis_base);

void launch_indexer_scores_xe2_q8(sycl::queue & q,
                                  const float * idx_q, const float * idx_w,
                                  const uint8_t * idx_k_cache, float * scores,
                                  int score_stride, int T, int n_vis_base);

void launch_indexer_topk_xe2(sycl::queue & q,
                             const float * scores, int score_stride,
                             int n_vis_base, int T, int topk, int32_t * sel);

void launch_mqa_flash_prefill_256_xe2_f16(sycl::queue & q,
                                          const float * q_in,
                                          const uint8_t * k_cache, const uint8_t * v_cache,
                                          const int32_t * sel, float * out,
                                          int H, int T, int topk, float attn_scale, int n_vis_base,
                                          const uint8_t * k_ram = nullptr, const uint8_t * v_ram = nullptr,
                                          int64_t kv_res = 0, int64_t ring_lo = 0);

void launch_mqa_flash_prefill_256_xe2_q8(sycl::queue & q,
                                         const float * q_in,
                                         const uint8_t * k_cache, const uint8_t * v_cache,
                                         const int32_t * sel, float * out,
                                         int H, int T, int topk, float attn_scale, int n_vis_base,
                                         const uint8_t * k_ram = nullptr, const uint8_t * v_ram = nullptr,
                                         int64_t kv_res = 0, int64_t ring_lo = 0);

}  // namespace nc_sycl_mqa
