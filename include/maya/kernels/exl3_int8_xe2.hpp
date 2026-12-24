// include/maya/kernels/exl3_int8_xe2.hpp - Intel Xe2 ESIMD kernels for EXL3-INT8 (cb == 3, mul24 = 0x00DCD12D).
// Dispatched from src/kernels/cuda/exl3.cu when MAYA_USE_SYCL is enabled and cb == kCbMul24 (3).
#pragma once

#include "maya/kernels/exl3.hpp"

namespace maya::kernels::exl3::xe2 {

struct GateUpSwigluJob {
    const Mat* gate;
    const Mat* up;
    const float* xf;
    float* h_out;
    size_t xf_cs;
    size_t h_cs;
    int ncol;
};

bool mv(const MvJob* jobs, int n, cudaStream_t s);
bool mv_gate_up_swiglu(const GateUpSwigluJob* jobs, int n, float limit, cudaStream_t s);
void moe_gate_up(const MoeArgs& a, const float* x, float* h, cudaStream_t s);
void moe_down(const MoeArgs& a, const float* h, const float* sh_out, float* out, cudaStream_t s);
bool win_experts(const WinArgs& a, cudaStream_t s);
void set_gate_up(const SetArgs& sa, const float* x, int ldx, const int* row_idx, uint16_t* h16, int ldh,
                 cudaStream_t s);
void set_down(const SetArgs& sa, const uint16_t* h16, int ldh, float* y, int ldy, cudaStream_t s);
void gemm_rows(const Mat& m, const uint16_t* x16, int ldx, int rows, float* y, int ldy, float beta, cudaStream_t s);
void reconstruct_rows(const Mat& m, uint16_t* dst, bool bf16, cudaStream_t s);
void reconstruct_inner_rows(const Mat& m, uint16_t* dst, cudaStream_t s);
void reconstruct_inner(const Mat& m, uint16_t* dst, cudaStream_t s);

}  // namespace maya::kernels::exl3::xe2
