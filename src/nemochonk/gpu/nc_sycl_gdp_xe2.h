#pragma once

#include <sycl/sycl.hpp>

namespace nc_sycl {

// Xe2 ESIMD XMX FP16 DPAS kernels for GDP (Gated Delta Product) WY chunked prefill.
// Uses the exact FP32 wy_base layout (kGdpWyBlkFloats = 18240 floats per (chunk, head))
// with dynamic max-abs FP16 scaling to prevent overflow/underflow and full FP32 state S.
// Requires Vh == 64 (standard NemoChonk-Nano).

void launch_gdp_wy_mat_xe2_f16(
    sycl::queue &q,
    const float *conv,
    const float *decay_log,
    const float *beta_log,
    const float *ssm_a,
    const float *dt_bias,
    float *wy_base,
    int G, int Vh, int T);

void launch_gdp_wy_state_xe2_f16(
    sycl::queue &q,
    const float *wy_base,
    float *S,
    float *o_all,
    int G, int Vh, int T);

} // namespace nc_sycl
