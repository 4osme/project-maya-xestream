#pragma once
// Native Intel Xe2 ESIMD kernels for EXL3-INT8 (cb == 3, mul24 = 0x00DCD12D) routed MoE experts in maya-nemochonk.
// Supports k2 in {3, 4, 5, 6, 8} (1.5, 2.0, 2.5, 3.0, 4.0 bpw) with fused Hadamard-128, su/svh scaling,
// clamped_relu2(x, 16.0f) for MoE UP, and router weight scaling for MoE DOWN.

#include <cstddef>
#include <cstdint>

namespace sycl {
inline namespace _V1 {
class queue;
}
}  // namespace sycl

namespace nc_sycl_exl3 {

// T = 1 decode MoE UP:
//   y[slot * n_out + r] = clamped_relu2( (W_up[eid] . x) )
// W: [n_exp, n_in/16, n_out/16, 4*k2] uint32_t trellis (or per-expert table[eid])
// su: [n_exp, n_in] uint16_t FP16 input signs/scales
// svh: [n_exp, n_out] uint16_t FP16 output scales
void launch_exl3_moe_up_t1(sycl::queue & q, uint32_t type,
                           const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                           const uint16_t * su, const uint16_t * svh,
                           int n_in, int n_out, const int32_t * ids_d, int k,
                           const float * x_d, float * y_d,
                           void * scratch_d = nullptr, size_t scratch_bytes = 0);

// T = 1 decode MoE DOWN:
//   slot_out[slot * n_out + r] = wts[slot] * (W_dn[eid] . xup[slot])
void launch_exl3_moe_down_t1(sycl::queue & q, uint32_t type,
                             const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                             const uint16_t * su, const uint16_t * svh,
                             int n_in, int n_out, const int32_t * ids_d, const float * wts_d, int k,
                             const float * xup_d, float * slot_out_d,
                             void * scratch_d = nullptr, size_t scratch_bytes = 0);

// T >= 2 grouped MoE UP (M=32 XMX INT8 DPAS, optional pre-quantized scratch & M-tile load balancing):
void launch_exl3_moe_up_grouped(sycl::queue & q, uint32_t type,
                                const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                const uint16_t * su, const uint16_t * svh,
                                int n_in, int n_out, int k,
                                const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                const float * x_d, float * y_d,
                                void * scratch_d = nullptr, size_t scratch_bytes = 0, int n_pairs = 0,
                                const int32_t * tile_u_d = nullptr, const int32_t * tile_c0_d = nullptr,
                                const int32_t * n_tiles_d = nullptr, int max_tiles = 0,
                                const uint16_t * dn_su = nullptr, int32_t * dn_xq_d = nullptr, float * dn_xs_d = nullptr);

// T >= 2 grouped MoE DOWN (M=32 XMX INT8 DPAS, optional pre-quantized scratch & M-tile load balancing):
void launch_exl3_moe_down_grouped(sycl::queue & q, uint32_t type,
                                  const uint8_t * W, const uint8_t * const * table, uint64_t expert_stride,
                                  const uint16_t * su, const uint16_t * svh,
                                  int n_in, int n_out,
                                  const int32_t * uniq_eids_d, const int32_t * exp_off_d,
                                  const int32_t * sorted_pairs_d, const int32_t * n_uniq_d, int max_u,
                                  const float * wts_d, const float * xup_d, float * slot_out_d,
                                  void * scratch_d = nullptr, size_t scratch_bytes = 0, int n_pairs = 0,
                                  const int32_t * tile_u_d = nullptr, const int32_t * tile_c0_d = nullptr,
                                  const int32_t * n_tiles_d = nullptr, int max_tiles = 0,
                                  const int32_t * preq_xq_d = nullptr, const float * preq_xs_d = nullptr);

}  // namespace nc_sycl_exl3
