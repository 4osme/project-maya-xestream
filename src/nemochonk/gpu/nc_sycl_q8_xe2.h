#pragma once
// Native Intel Xe2 ESIMD kernels for packed Q8_0 weights (q8_q + q8_d) in maya-nemochonk:
//   1) Fast ESIMD FP32 -> Q8_0 activation quantizer (32-elem blocks)
//   2) Decode / MTP verify (T = 1..8) ESIMD dp4a single & multi-projection GEMV (256B LSC loads)
//   3) Fused lm_head + argmax (T = 1..4) and lm_head + online_sumexp (T = 1)
//   4) On-GPU INT4 draft-only lm_head packer + fused online_sumexp kernel (zero target accuracy loss)
//   5) Prefill (T > 8) native Xe2 INT8 XMX DPAS GEMM directly on packed Q8_0 with fused clamped_relu2

#include <cstdint>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace nc_sycl_q8 {

struct Q8MultiDesc {
    int n_mats = 0;
    const int32_t * Wq[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    const uint16_t * Wd[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    float * y[6] = {nullptr, nullptr, nullptr, nullptr, nullptr, nullptr};
    int n_out[6] = {0, 0, 0, 0, 0, 0};
    int y_stride[6] = {0, 0, 0, 0, 0, 0};
    int cum_out[7] = {0, 0, 0, 0, 0, 0, 0};
};

// Quantize FP32 x[T, n_in] (stride x_stride) into packed int8 xq[T, n_in] (as int32_t[T, n_in/4])
// and per-32 FP32 scales xd[T, n_in/32]. Requires (n_in % 32) == 0.
void launch_q8_quant_x_xe2(sycl::queue & q,
                           const float * x, int x_stride,
                           int32_t * xq, float * xd,
                           int n_in, int T);

// Single-matrix packed Q8_0 ESIMD dp4a GEMV/small-GEMM for T = 1..8.
void launch_q8_gemv_xe2(sycl::queue & q,
                        const int32_t * Wq, const uint16_t * Wd,
                        const int32_t * xq, const float * xd,
                        float * y, int y_stride,
                        int n_out, int n_in, int T, bool relu2);

// Fused multi-projection (up to 6 packed Q8_0 matrices sharing xq/xd) ESIMD dp4a GEMV for T = 1..8.
void launch_q8_gemv_multi_xe2(sycl::queue & q,
                              const Q8MultiDesc & desc,
                              const int32_t * xq, const float * xd,
                              int n_in, int T);

// Fused packed Q8_0 lm_head + argmax for T = 1..4.
// Writes part_max[t * parts + p] and part_id[t * parts + p] for p in [0, parts).
void launch_q8_output_argmax_xe2(sycl::queue & q,
                                 const int32_t * Wq, const uint16_t * Wd,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int T, int parts,
                                 float * part_max, int32_t * part_id);

// Fused packed Q8_0 lm_head + online sumexp + argmax for T = 1 (MTP draft_p).
void launch_q8_output_online_xe2(sycl::queue & q,
                                 const int32_t * Wq, const uint16_t * Wd,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int parts,
                                 float * part_max, int32_t * part_id, float * part_sum);

// Pack Q8_0 output.weight [n_out, n_in] on-GPU into symmetric offset-8 INT4 [n_out, n_in/2] + half scales [n_out, n_in/32]
// for draft-only MTP lm_head (target verification always uses exact Q8_0 output.weight).
void launch_q8_to_q4_pack_xe2(sycl::queue & q,
                              const int32_t * Wq, const uint16_t * Wd,
                              uint32_t * Wq4, uint16_t * Wd4,
                              int n_out, int n_in);

// Fused INT4 draft-only lm_head + online sumexp + argmax for T = 1.
void launch_q4_output_online_xe2(sycl::queue & q,
                                 const uint32_t * Wq4, const uint16_t * Wd4,
                                 const int32_t * xq, const float * xd,
                                 int n_out, int n_in, int parts,
                                 float * part_max, int32_t * part_id, float * part_sum);

// INT4 draft-only lm_head writing full logits [n_out] for T = 1 (for GPU nucleus draft_nucleus).
void launch_q4_output_logits_xe2(sycl::queue & q,
                                 const uint32_t * Wq4, const uint16_t * Wd4,
                                 const int32_t * xq, const float * xd,
                                 float * logits_out, int n_out, int n_in);

// Native Xe2 INT8 XMX DPAS GEMM directly on packed Q8_0 weights for Prefill (T > 8, n_in % 64 == 0).
void launch_q8_gemm_xmx_s8_xe2(sycl::queue & q,
                               const int32_t * Wq, const uint16_t * Wd,
                               const int32_t * xq, const float * xd,
                               float * y, int y_stride,
                               int n_out, int n_in, int T, bool relu2);

}  // namespace nc_sycl_q8
