#pragma once

#include <sycl/sycl.hpp>

#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace maya::xmx {

using Activation = sycl::ext::oneapi::bfloat16;
enum class Bits : unsigned { i2 = 2, i4 = 4, i8 = 8, bf16 = 16 };
// subbyte uses native s2/s4 B operands (validated on Arc Xe2); int8 still
// uses the regular integer path. It requires IntegerScratch.
enum class Dot { bf16, integer, subbyte };
inline constexpr std::size_t group_k = 128;
inline constexpr std::size_t tile_n = 16;

// Row padding used by every quantized kernel's activation scratch: one row
// stays one row (decode), small batches round to the DPAS M tile of 4, and
// larger batches round to 8.
constexpr std::size_t row_pad(std::size_t rows) {
    return rows == 1 ? 1 : rows <= 4 ? 4 : (rows / 8 + (rows % 8 != 0)) * 8;
}

// Optional caller-owned USM activation workspace. Values has capacity
// groups * group_k bytes, scales has capacity groups floats. A shared
// workspace serializes its users via a completion event. Host submissions
// using the same workspace must not be made concurrently.
struct IntegerScratch {
    std::int8_t* values{};
    float* scales{};
    std::size_t groups{};
    float* split_k{};
    std::size_t split_k_floats{};
    std::optional<sycl::event> busy;
    std::optional<sycl::event> prepared;
};

// Quantize BF16 activations [rows, inputs] into `scratch` (slot 0) once so
// multiple projections sharing the same input can call `multiply_prepared`.
sycl::event prepare_integer(sycl::queue& queue, std::size_t rows, std::size_t inputs,
                            const Activation* a, IntegerScratch& scratch,
                            const std::vector<sycl::event>& deps = {});

// Native payload, in words. Outer order: output tile, K group. Each group
// contains 16 IEEE fp32 scales, then [packed K][16] words in VNNI-friendly
// order. Each word stores the low bits of consecutive signed K values,
// earliest K in the least significant bits. Tail values are zero padded.
struct PackedMatrix {
    Bits bits;
    std::size_t outputs;
    std::size_t inputs;
    std::vector<std::uint32_t> words;
};

// Source weights are [outputs][inputs]. This is the baseline group-scale
// quantizer; it does not perform calibration or Hessian error feedback.
PackedMatrix pack_weights(std::span<const float> weights, std::size_t outputs,
                          std::size_t inputs, Bits bits);

std::size_t packed_word_count(std::size_t outputs, std::size_t inputs, Bits bits);
// Group-less per-channel packed layout (XMX-Hadamard):
// Outer order: [N_tile], each tile starts with 16 fp32 scales followed by
// [K_pad * bits / 32][16] packed words (K_pad = ceil(inputs / 32) * 32).
std::size_t per_channel_word_count(std::size_t outputs, std::size_t inputs, Bits bits);
PackedMatrix pack_weights_per_channel(std::span<const float> weights, std::size_t outputs,
                                      std::size_t inputs, Bits bits);

// Native BF16 draft projection. Payload is [N tile][K group][K pair][16]
// uint32 words, two BF16 values per word (earlier K in the low half).
// Both tails are zero padded; no scale words. Weights are 16-byte aligned.
std::size_t bf16_word_count(std::size_t outputs, std::size_t inputs);
sycl::event multiply_bf16(sycl::queue& queue, std::size_t rows, std::size_t outputs,
                          std::size_t inputs, const Activation* a, const std::uint32_t* weights,
                          float* c, const std::vector<sycl::event>& deps = {});

// A [rows][inputs] times transposed weights -> C [rows][outputs].
// All pointers must be USM allocations accessible to queue. The caller
// retains ownership and must keep them live until the returned event ends.
// Only compressed words and scales are read from global memory for weights.
// Direct integer tile loads require 16-byte aligned weight payloads.
sycl::event multiply(sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
                     std::size_t inputs, const Activation* a, const std::uint32_t* weights,
                     float* c, const std::vector<sycl::event>& deps = {}, Dot dot = Dot::bf16,
                     IntegerScratch* scratch = nullptr);

// Independent matrices of identical geometry (e.g. absorbed MLA heads).
// Successive weight matrices are contiguous; A/C strides are in elements.
sycl::event multiply_grouped(sycl::queue& queue, Bits bits, std::size_t matrices,
                             std::size_t rows, std::size_t outputs, std::size_t inputs,
                             const Activation* a, std::size_t a_stride, const std::uint32_t* weights,
                             float* c, std::size_t c_stride, const std::vector<sycl::event>& deps = {},
                             Dot dot = Dot::bf16, IntegerScratch* scratch = nullptr);

// Multiply using activations already quantized into `scratch` at `matrix_slot`.
sycl::event multiply_prepared(sycl::queue& queue, Bits bits, std::size_t matrices,
                              std::size_t rows, std::size_t outputs, std::size_t inputs,
                              const std::uint32_t* weights, float* c, std::size_t c_stride,
                              const std::vector<sycl::event>& deps, Dot dot,
                              const IntegerScratch& scratch, std::size_t matrix_slot = 0);

struct Job {
    const Activation* input;
    const std::uint32_t* weights;
    float* output;
    std::size_t rows = 0; // zero uses the submission row count
};
inline constexpr std::size_t max_jobs = 18;
inline constexpr std::size_t max_indirect_rows = 4096;
// Same bit width, N and K, independently allocated operands. Job::rows may
// shorten an operand to match its routed token count.
sycl::event multiply_indirect(sycl::queue& queue, Bits bits, std::size_t rows,
                              std::size_t outputs, std::size_t inputs, std::span<const Job> jobs,
                              const std::vector<sycl::event>& deps = {}, Dot dot = Dot::bf16,
                              IntegerScratch* scratch = nullptr);

struct ActivationSlot {
    const Activation* input;
    std::size_t rows = 0; // zero uses the submission row count
};
sycl::event prepare_integer_slots(sycl::queue& queue, std::size_t rows, std::size_t inputs,
                                  std::span<const ActivationSlot> slots, IntegerScratch& scratch,
                                  const std::vector<sycl::event>& deps = {});

struct PreparedJob {
    const std::uint32_t* weights;
    float* output;
    std::size_t input_slot = 0;
    std::size_t rows = 0; // zero uses the submission row count
};
sycl::event multiply_indirect_prepared(sycl::queue& queue, Bits bits, std::size_t rows,
                                       std::size_t outputs, std::size_t inputs,
                                       std::span<const PreparedJob> jobs,
                                       const IntegerScratch& scratch,
                                       const std::vector<sycl::event>& deps = {},
                                       Dot dot = Dot::subbyte);

// Device-USM descriptor overload: passes an 8-byte device pointer instead of by-value std::array,
// allowing arbitrary job_count (e.g. 64+ MoE experts) without kernel argument bloat.
sycl::event multiply_indirect_prepared_dev(sycl::queue& queue, Bits bits, std::size_t rows,
                                           std::size_t outputs, std::size_t inputs,
                                           const PreparedJob* jobs_dev, std::size_t job_count,
                                           const IntegerScratch& scratch,
                                           const std::vector<sycl::event>& deps = {},
                                           Dot dot = Dot::subbyte);

// Fused Gate + Up XMX projection + SwiGLU (+ optional clamp) + dynamic int8
// activation quantization into `out_scratch` ready for down_proj.
// `intermediate` must be a positive multiple of `group_k` (128).
struct FusedSwigluJob {
    const std::uint32_t* gate_weights;
    const std::uint32_t* up_weights;
    std::size_t input_slot = 0;
    std::size_t output_slot = 0;
    float limit = 0.0f;
    std::size_t rows = 0;
};
sycl::event fused_swiglu_quant_indirect(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, std::span<const FusedSwigluJob> jobs,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    bool clamp_product, const std::vector<sycl::event>& deps = {});

sycl::event fused_swiglu_quant_indirect_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const FusedSwigluJob* jobs_dev, std::size_t job_count,
    const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
    bool clamp_product, const std::vector<sycl::event>& deps = {});

// Read one output row from a packed embedding matrix, into a fp32 activation.
sycl::event gather_int8(sycl::queue& queue, std::size_t rows, std::size_t width, std::size_t row,
                        const std::uint32_t* weights, float* output,
                        const std::vector<sycl::event>& deps = {});
sycl::event gather_int8_batch(sycl::queue& queue, std::size_t rows, std::size_t width,
                              std::size_t count, const std::uint32_t* row_ids,
                              const std::uint32_t* weights, float* output,
                              const std::vector<sycl::event>& deps = {});

// Fused Hyper-Connection up-projection [rows, inputs] @ [inputs, hc_streams * hidden]^T
// with hc_pre_mix (sigmoid(up) * hc_normed averaged across hc_streams -> layer_in, bf_out,
// and group-128 INT8 quantization into out_scratch). Eliminates the hc_delta roundtrip.
sycl::event hc_up_pre_mix_quant(sycl::queue& queue, Bits bits, std::size_t rows,
                                std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
                                const std::uint32_t* up_weights, const float* hc_normed,
                                float* layer_in, Activation* bf_out,
                                const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
                                const std::vector<sycl::event>& deps = {},
                                bool skip_quant = false);

sycl::event hc_up_pre_mix_quant(sycl::queue& queue, Bits bits, std::size_t rows,
                                std::size_t hidden, std::size_t hc_streams, std::size_t inputs,
                                const std::uint32_t* up_weights, const Activation* hc_normed,
                                float* layer_in, Activation* bf_out,
                                const IntegerScratch& in_scratch, IntegerScratch& out_scratch,
                                const std::vector<sycl::event>& deps = {},
                                bool skip_quant = false);

// Decode-optimized XVE (SIMD16) bandwidth-bound W4A16 / W8A16 GEMV for small M (1..4).
// Reads existing packed INT4/INT8 tiles directly with BF16 activations (skips DPAS & int8 quantization).
sycl::event multiply_xve_gemv(sycl::queue& queue, Bits bits, std::size_t rows,
                              std::size_t outputs, std::size_t inputs,
                              const Activation* a, const std::uint32_t* b, float* c,
                              const std::vector<sycl::event>& deps = {});

// Fused XVE GEMV + argmax for lm_head (rows 1..4, large outputs): avoids materializing
// the full [rows, outputs] logits buffer and runs a 2-stage WG->row argmax reduction.
// scratch_vals and scratch_ids each need at least rows * ceil(ceil(outputs/16)/8) elements.
sycl::event multiply_xve_gemv_argmax(sycl::queue& queue, Bits bits, std::size_t rows,
                                     std::size_t outputs, std::size_t inputs,
                                     const Activation* a, const std::uint32_t* b,
                                     std::uint32_t* out_ids,
                                     float* scratch_vals, std::uint32_t* scratch_ids,
                                     const std::vector<sycl::event>& deps = {},
                                     float* out_top1_prob = nullptr,
                                     float* scratch_sums = nullptr);

// ESIMD native dp4a (256B LSC loads) GEMV for Group-128 INT8 weights using pre-quantized
// IntegerScratch (e.g. hc_down 8192->256 during Decode rows=1..4).
sycl::event multiply_g128_dp4a_gemv(sycl::queue& queue, std::size_t rows,
                                    std::size_t outputs, std::size_t inputs,
                                    const std::uint32_t* weights, float* c,
                                    const IntegerScratch& scratch,
                                    const std::vector<sycl::event>& deps = {});

// On-GPU Group-128 INT8 -> Group-128 INT4 re-quantizer (used to build a 2x faster
// INT4 lm_head copy for MTP draft proposals without touching Target INT8 lm_head).
sycl::event requantize_i8_to_i4(sycl::queue& queue, std::size_t outputs, std::size_t inputs,
                                const std::uint32_t* src_i8, std::uint32_t* dst_i4,
                                const std::vector<sycl::event>& deps = {});

struct XveSwigluJob {
    const std::uint32_t* gate_weights;
    const std::uint32_t* up_weights;
    std::size_t input_slot = 0;
    std::size_t output_slot = 0;
};

struct XveDownJob {
    const std::uint32_t* down_weights;
    float* output;
    std::size_t input_slot = 0;
};

// Grouped MoE Gate+Up+SwiGLU (writes FP32/BF16 intermediate to `mid_bf`) and Down GEMV in 1 kernel each.
sycl::event fused_swiglu_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

sycl::event multiply_indirect_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
    std::size_t inputs, const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

// --- XMX-Hadamard (Group-less Per-Channel + Online FWHT) ---

// Orthonormal Walsh-Hadamard transform along `width` (power of 2, <= 4096).
// Supports in-place (src == dst).
sycl::event fwht_bf16(sycl::queue& queue, std::size_t rows, std::size_t width,
                      const Activation* src, Activation* dst,
                      const std::vector<sycl::event>& deps = {});

// Fused FWHT + Per-Token symmetric INT8 quantization (BF16 [rows, width] -> int8 [rows, width] + scale [rows]).
sycl::event fwht_quantize_per_token(sycl::queue& queue, std::size_t rows, std::size_t width,
                                    const Activation* src, std::int8_t* out_q, float* out_scale,
                                    const std::vector<sycl::event>& deps = {});

// Fused SwiGLU + FWHT + Per-Token symmetric INT8 quantization.
sycl::event swiglu_fwht_quantize_per_token(sycl::queue& queue, std::size_t rows, std::size_t width,
                                           const float* gate, const float* up,
                                           std::int8_t* out_q, float* out_scale,
                                           const std::vector<sycl::event>& deps = {});

// Fused FWHT + Per-Token symmetric INT8 quantization from FP32 input (after fused SwiGLU DPAS).
sycl::event fwht_quantize_per_token_f32(sycl::queue& queue, std::size_t rows, std::size_t width,
                                        const float* src_f32, std::int8_t* out_q, float* out_scale,
                                        const std::vector<sycl::event>& deps = {});

// Group-less Per-Channel XMX integer DPAS (K-loop runs entirely in INT32, single epilogue scale).
sycl::event multiply_per_channel_dpas(sycl::queue& queue, Bits bits, std::size_t rows,
                                      std::size_t outputs, std::size_t inputs,
                                      const std::int8_t* a_q, const float* a_scale,
                                      const std::uint32_t* weights, float* c,
                                      const std::vector<sycl::event>& deps = {},
                                      int i2_mode = 0);

struct PcDpasJob {
    const std::uint32_t* weights;
    float* output;
    std::size_t row_offset = 0; // row offset into a_q / a_scale
    std::size_t rows = 0;       // active rows for this job
};

struct PcSwigluDpasJob {
    const std::uint32_t* gate_weights;
    const std::uint32_t* up_weights;
    float* output;              // FP32 SwiGLU output [rows, intermediate]
    std::size_t row_offset = 0; // row offset into a_q / a_scale
    std::size_t rows = 0;       // active rows for this job
};

sycl::event multiply_indirect_per_channel_dpas_dev(
    sycl::queue& queue, Bits bits, std::size_t max_rows, std::size_t outputs, std::size_t inputs,
    const PcDpasJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps = {},
    bool bf16_out = false, int i2_mode = 0);

sycl::event fused_swiglu_indirect_pc_dpas_dev(
    sycl::queue& queue, Bits bits, std::size_t max_rows, std::size_t intermediate, std::size_t inputs,
    const PcSwigluDpasJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q, const float* a_scale,
    const std::vector<sycl::event>& deps = {},
    bool bf16_out = false, int i2_mode = 0);

// Group-less Per-Channel XVE Grouped GEMV (Decode M=1, no group boundaries).
sycl::event fused_swiglu_pc_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t intermediate,
    std::size_t inputs, const XveSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

sycl::event multiply_indirect_pc_xve_gemv_dev(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t outputs,
    std::size_t inputs, const XveDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

// Mixed 4/8-bit single-dispatch Per-Channel XVE Grouped GEMV for Decode (M=1..4, MTP verify included).
// Down kernel fuses 512-point SLM FWHT on mid_bf_slots before GEMV (zero extra FWHT kernel launch).
struct XveMixedSwigluJob {
    const std::uint32_t* gate_weights;
    const std::uint32_t* up_weights;
    std::size_t input_slot = 0;
    std::size_t output_slot = 0;
    std::uint8_t bits = 4; // 4 or 8
};

struct XveMixedDownJob {
    const std::uint32_t* down_weights;
    float* output;
    std::size_t input_slot = 0;
    std::uint8_t bits = 4; // 4 or 8
};

sycl::event fused_swiglu_pc_xve_mixed_dev(
    sycl::queue& queue, std::size_t intermediate, std::size_t inputs,
    const XveMixedSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

sycl::event multiply_indirect_pc_xve_mixed_dev(
    sycl::queue& queue, std::size_t outputs, std::size_t inputs,
    const XveMixedDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

// Multi-row (rows=1..4) Group-less Per-Channel XVE GEMV for non-routed Decode & MTP verify.
// Reads each weight word once and shares it across all active rows.
sycl::event multiply_per_channel_xve_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t outputs, std::size_t inputs,
    const Activation* a, const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps = {});

struct PcXveProj {
    const std::uint32_t* weights{};
    float* out{};
    std::size_t outputs{};
    Bits bits = Bits::i8;
};

// Fused 4-way per-channel XVE GEMV sharing a single BF16 input (e.g. QSA q_gate/k/v/idx_qk
// or GDN qkv/z/a/b): 1 kernel launch instead of 4, shared L1 input, zero tail effect on tiny projs.
sycl::event multiply_per_channel_xve_gemv_multi4(
    sycl::queue& queue, Bits bits, std::size_t rows, std::size_t inputs,
    const Activation* a, const PcXveProj& p0, const PcXveProj& p1,
    const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps = {});

// ESIMD native dp4a (s8 x s8/s4 -> s32) Per-Channel GEMV for INT8/INT4 weights (rows=1..4):
// 256-byte LSC block loads + 4-MAC/instruction dp4a, zero shuffles, zero K-loop dequant.
sycl::event multiply_per_channel_dp4a_gemv(
    sycl::queue& queue, std::size_t rows, std::size_t outputs, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* weights, float* c,
    const std::vector<sycl::event>& deps = {}, Bits bits = Bits::i8);

sycl::event multiply_per_channel_dp4a_gemv_multi4(
    sycl::queue& queue, std::size_t rows, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const PcXveProj& p0, const PcXveProj& p1,
    const PcXveProj& p2, const PcXveProj& p3,
    const std::vector<sycl::event>& deps = {});

// Multi-row (rows=1..4) Fused Gate+Up+SwiGLU Per-Channel ESIMD dp4a GEMV (i4/i8) for shared_expert Decode.
sycl::event fused_swiglu_pc_dp4a_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t intermediate, std::size_t inputs,
    const std::int8_t* a_q, const float* a_scale,
    const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps = {});

// Multi-row (rows=1..4) Fused Gate+Up+SwiGLU Per-Channel XVE GEMV for shared_expert Decode & MTP verify.
sycl::event fused_swiglu_pc_xve_gemv(
    sycl::queue& queue, Bits bits, std::size_t rows,
    std::size_t intermediate, std::size_t inputs,
    const Activation* a, const std::uint32_t* gate_weights, const std::uint32_t* up_weights,
    Activation* mid_bf, const std::vector<sycl::event>& deps = {});

// Deduplicated multi-row (1..4 rows per unique expert) Per-Channel XVE MoE GEMV for MTP verify.
struct XveMultiSwigluJob {
    const std::uint32_t* gate_weights;
    const std::uint32_t* up_weights;
    std::uint8_t count = 0; // 1..4 active rows sharing this expert (0 = empty)
    std::uint8_t in_slot[4]{};
    std::uint8_t out_slot[4]{};
};

struct XveMultiDownJob {
    const std::uint32_t* down_weights;
    std::uint8_t count = 0; // 1..4 active rows sharing this expert (0 = empty)
    std::uint8_t in_slot[4]{};
    std::uint8_t out_slot[4]{}; // slot index into exp_out_base[out_slot * outputs]
};

sycl::event fused_swiglu_pc_xve_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const Activation* a_slots, Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {});

sycl::event multiply_indirect_pc_xve_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const Activation* mid_bf_slots, float* exp_out_base,
    const std::vector<sycl::event>& deps = {});

// ESIMD native dp4a (256B LSC loads + XOR-offset s4/s8 -> ssdp4a) deduplicated MoE kernels
// for rows=1..4 (XveMultiSwigluJob / XveMultiDownJob, count=1..4).
sycl::event fused_swiglu_pc_dp4a_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t intermediate, std::size_t inputs,
    const XveMultiSwigluJob* jobs_dev, std::size_t job_count,
    const std::int8_t* a_q_slots, const float* a_scale_slots,
    Activation* mid_bf_slots,
    const std::vector<sycl::event>& deps = {}, int i2_mode = 0);

sycl::event multiply_indirect_pc_dp4a_multi_dev(
    sycl::queue& queue, Bits bits, std::size_t outputs, std::size_t inputs,
    const XveMultiDownJob* jobs_dev, std::size_t job_count,
    const std::int8_t* mid_q_slots, const float* mid_scale_slots,
    float* exp_out_base,
    const std::vector<sycl::event>& deps = {}, int i2_mode = 0);

} // namespace maya::xmx
