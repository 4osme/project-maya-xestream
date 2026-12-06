# Qwen4-35B-A3B on Intel Arc Battlemage (SYCL / XMX int2, int4, int8)

This package extends `mw00/project-maya` (`4c85ea5` / `v1.1.93` + `0001..0004.patch`) for **Qwen4-35B-A3B** inference on **Intel Arc Battlemage (Xe2)** GPUs using native XMX DPAS (`s8 x s2`, `s8 x s4`, `s8 x s8`, and `bf16`).

## Key Components & Battlemage Optimizations

- **`src/sycl/xmx_quant.{hpp,cpp}`**:
  - Native Intel Xe2 ESIMD XMX DPAS paths for `int2` (`s8 x s2 -> s32`), `int4` (`s8 x s4 -> s32`), and `int8` (`s8 x s8 -> s32`).
  - Double-buffered 2D work-group SLM cooperative tiling (`32 x 128`) enabled from `rows >= 32` for medium-to-wide prefill across `int2`/`int4`/`int8`.
  - Batch-1 decode single-128B A-load fast path extended to `int8` (2-stage pipelined B loads) alongside `int2`/`int4` (4-way parallel B loads).
  - Proper `--xmx-dot integer` widened `s8 x s8` fallback in `multiply_indirect_prepared`.
- **`src/sycl/qwen4_ops.{hpp,cpp}`**:
  - **Gated DeltaNet (GDN, 30 layers)**: fixed numerically stable `softplus(a + dt_bias)` decay (`exp(-exp(A_log) * softplus(a + dt_bias))`), fused 8192-ch 4-tap conv1d + SiLU, Xe2 SIMD16 recurrence.
  - **Qwen Sparse Attention (QSA, 10 layers)**: Q8_0 KV cache + 4-token block indexer (4 Q / 1 K heads, dim 128), parallel GPU work-group top-512 causal block selection, SIMD16 sparse GQA with sigmoid output gate.
  - **4-Stream Low-Rank Hyper-Connections (HC)**: pre/post mixing + final collapse (`hc_width=8192`, `hc_lowrank=256`).
  - **Battlemage XMX BF16 DPAS Router**: 4×4 work-group ESIMD `dpas` router for prefill (`tokens >= 16`) + `float4` vectorized decode router.
  - **MoE (256 experts, top-8, intermediate=512 + gated shared expert)**: fused Gate+Up+SwiGLU+Int8Quant + `multiply_indirect_prepared` across `int2`/`int4`/`int8`, plus `float4` vectorized `combine_experts`.
- **`src/sycl/qwen4_engine.{hpp,cpp}` & `src/sycl/qwen4_main.cpp`**:
  - Full `int2` / `int4` / `int8` expert and `--mixed-projections` support, plus working `--xmx-dot bf16` compatibility path.
  - Batched prefill MoE routing via `PackedRouteMap` + ragged DPAS M-tile grouping (`1`, `4`, `8`) and zero-gather/scatter `M=1` decode fast path.
  - Opt-in `--allow-ram-offload` pinned-host cold-expert streaming with coalesced DMA for single 12 GB Arc B580 cards running `int4`.
  - Layer-1 PLE N-gram SSD streaming, 1-layer BF16 MTP speculative decoding, and 27-layer BF16 Vision Encoder sidecars.
- **`tools/qwen4_sycl_pack.py` & `tests/test_qwen4_sycl_pack.py`**:
  - Aligned with Qwen4-35B-A3B HF checkpoint (fused 3D `gate_up_proj`/`down_proj` + per-expert fallback), `int2`/`int4`/`int8` + GPTQ support, `--pack-sidecars` (`mtp_bf16`, `vision_bf16`), and `--synthetic` 40-layer test fixture generator.

## Build & Run

```bash
cmake -S . -B build-sycl -G Ninja -DCMAKE_CXX_COMPILER=icpx -DMAYA_ENABLE_SYCL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-sycl --target maya-qwen4-sycl maya-xmx-quant-test

# Run packer unit tests (CPU, NumPy only)
python3 tests/test_ling_sycl_pack.py
python3 tests/test_qwen4_sycl_pack.py

# Pack Qwen4-35B-A3B (int4 or int2 experts; add --pack-sidecars for MTP + Vision)
python3 tools/qwen4_sycl_pack.py --checkpoint /path/to/Qwen4-35B-A3B \
  --output ./qwen4-int4 --expert-bits 4 --pack-sidecars --jobs 6

# Run on Intel Arc Battlemage with native subbyte XMX DPAS (int2/int4/int8)
ONEAPI_DEVICE_SELECTOR=level_zero:gpu ./build-sycl/maya-qwen4-sycl \
  --pack ./qwen4-int4 --tokens 1,2,3,4 --context 8192 --prefill-batch 256 \
  --generate 32 --xmx-dot subbyte
```
