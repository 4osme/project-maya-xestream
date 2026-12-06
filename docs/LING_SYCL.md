# Ling-3.2-air on Intel Arc (experimental)

`maya-ling-sycl` is the standalone C++20/SYCL text trunk for the 42-layer
Ling-3.2-air checkpoint. It uses Level Zero and native `joint_matrix_mad`
(Intel XMX/DPAS), not a CUDA or GGUF runtime. The CLI takes token IDs and
returns greedy continuation IDs. Vision, MTP, and server integration are not
included. Use the checkpoint's tokenizer and chat template when preparing IDs.

## Build and pack

Build the [Podman image](SYCL_PODMAN.md) or configure with
`-DMAYA_ENABLE_SYCL=ON -DCMAKE_CXX_COMPILER=icpx -DCMAKE_BUILD_TYPE=Release`.

The converter needs NumPy and the original Hugging Face snapshot (config,
index, and all referenced safetensors shards). Keep the output on a filesystem
with enough free space for the new pack separately from the 129 GB snapshot.
The native payload is about 68.1 GB with `int4` experts or 37.9 GB with `int2`
experts before any changes made by `--hot-bits`.

```bash
python tools/ling_sycl_pack.py --checkpoint /path/to/Ling-3.2-air \
  --output build-sycl-podman/ling-int4 --expert-bits 4
```

The FP8 converter applies the published per-128×128 scale before quantizing
to the native format. `index.txt` (`LINGPACK 1`) describes shapes, precision,
and aligned offsets in `weights.bin`. Weight matrices are packed in 16-output
tiles and 128-input groups: 16 FP32 scales followed by signed packed codes.
The XMX kernel unpacks them into registers and local memory and consumes them
as BF16; it does not allocate a globally dequantized weight tensor.

### Native integer DPAS and BF16 draft projections

`--xmx-dot integer` selects a separate `s8 × s8 → s32` path for packed
matrix projections. It quantizes BF16 activations to symmetric signed
int8 per row and 128-input group at inference time. The Ling engine uses
a reusable integer activation workspace so all output tiles of a GEMM
read the same prepared activations. Int2 and int4 weights
are sign-extended to int8 in work-group local memory; int8 weights read
directly in XMX's packed B layout. The kernel scales each int32 group dot
into FP32 before adding it to the output. This path does not cast weights
to BF16 or materialize a globally dequantized weight matrix. It uses
int8 DPAS operands, not hardware int2/int4 operands, and will not
necessarily match the BF16 compatibility path numerically.

`--xmx-dot subbyte` selects native `s8 × s2 → s32` and `s8 × s4 → s32`
instructions via Intel ESIMD instead. It reads existing int2/int4 weight
words directly as DPAS operands, without widening or staging them in
local memory. Int8 tensors still use `s8 × s8`. This mode was verified on
Arc Pro B70 and Arc B580 (Xe2); use `integer` or `bf16` on hardware where
the subbyte mode is unverified. To run the focused test, use
`maya-xmx-quant-test --subbyte-bench` or configure with
`-DMAYA_XMX_TEST_SUBBYTE=ON`.

To test int2 projections from an existing pack without relying on the router,
run `maya-ling-packed-probe PACK LAYER:EXPERT [LAYER:EXPERT ...]` with one Arc
GPU visible. The probe reads the selected experts' gate, up, and down weights
without modifying the pack. It compares native subbyte DPAS and widened int8
DPAS with a CPU reference using the same quantized activations and packed
weights. This checks kernel correctness, not int2 model quality.

`--mixed-projections` additionally allows already-packed `int2`/`int4`/
`int8` tensors in attention and dense/shared FFN projections; KDA jobs
are batched by precision. This is mixed precision at tensor granularity,
not a GSQ-RCO quantizer or codebook decoder. The embedding/output
matrices remain int8, and the router remains FP32.

Both switches are engine-only: they use the existing pack read-only and
do not repack weights or apply GPTQ.

The engine-side `maya::xmx::multiply_bf16` API is for a BF16 draft
projection whose weights are already in the documented VNNI layout. It
uses BF16 operands and FP32 accumulation without activation
quantization. The API is a building block, not a draft model loader or
a model-specific draft implementation. See the [proposed Ling NextN sidecar
contract](LING_NEXTN_PACK.md) for the official layer-42 draft.

### Speculative greedy verification

For an engine embedding, enable `Settings::speculative` and call
`maya::ling::speculative_greedy` with a draft callback that uses the
target's token IDs and a fresh sequence. Each callback receives committed history only. The
target validates up to four proposed tokens per forward pass and emits
its own greedy token at the first mismatch. This implements greedy
verification, not sampling or a CLI draft model loader.

One on-device KDA checkpoint per recurrent layer is shared across
sequences (about 75 MiB total). On rejection the target restores KDA
history/state and resets the MLA cursor before replaying the accepted
prefix and correction. Rejected MLA rows are out of range and get
overwritten before future attention can see them. Checkpoint copies stay
on their owning GPUs; counters include attempted and replayed work.

The native BF16 draft fixture tests early and mid-block rejection,
rejection of a draft-only EOS, full acceptance, and a short block at the
context boundary. Run `maya-ling-speculative-test STATEFUL_PACK` with
an existing stateful fixture; `--int4-kv` exercises the other MLA cache
format. CMake can register both tests with
`-DMAYA_LING_SPECULATIVE_FIXTURE=/path/to/pack`. This proves the connection
and rollback behavior without loading or converting a real draft model.

On B70 and B580, both native arithmetic paths were verified against CPU
references, and IGC emitted `dpas` with signed-byte and BF16 operands.
For a `4×768×2560` projection on B70, median integer DPAS times including
activation preparation were 52/68/30 µs for int2/int4/int8 weights,
versus 87/59/71 µs for the BF16 compatibility path. In a separate
30-run comparison on the same shape, direct subbyte DPAS took 30.2/29.8 µs
for int2/int4 versus 63.0/71.4 µs for widening to s8. B580 took
35.6/35.1 µs versus 65.3/73.3 µs. IGC emitted `:s2` and `:s4` B operands;
the 42-layer stateful fixture matched the widened s8 path on the shared
sequence in single- and two-GPU runs.

Full conversions write `weights.bin.sha256` from the bytes sent to storage.
Keep it with the pack and run `sha256sum -c weights.bin.sha256` from the pack
directory before using a copied pack. Do not compute a fresh digest on the
copy to replace the original manifest. Synthetic fixtures and GPTQ pilots
do not emit this manifest.

Plain `int4` uses a group-range baseline. For GPTQ, pass `--hessian-dir` with
precomputed upper Cholesky factors of the damped inverse activation Hessian
(`l.<layer>.e.<expert>.<g|u|d>.npy`; `l.<layer>.<g|u|d>.npy` is a fallback).
`--require-gptq` makes missing factors an error for both `int4` and `int2`.
`--expert-bits 2` requires factors unless explicitly opted out with
`--allow-uncalibrated-int2`. Keep hot experts at 4 or 8 bits with
`--hot-profile FILE --hot-per-layer N --hot-bits 4`. Any `int8` routed
expert is always pinned; the loader will not demote it to the cold tier.

## Run

Use `--list-devices` to confirm the GPU indices. The engine assigns contiguous
layer ranges and reserves space for all base weights, KDA state, and compressed
MLA cache before selecting the most frequent hot experts. Without a profile,
only explicitly packed `int8` experts are pinned. Use `--record-profile FILE` on representative
token sequences to collect routing counts, then pass the resulting counts to
`--hot-profile FILE`. Cold expert DMA uses a separate queue and transfers
only packed weights. Cross-GPU traffic carries only the boundary activation.

```bash
"${maya_podman[@]}" run --rm --device /dev/dri/renderD129 --device /dev/dri/renderD130 \
  -v "$PWD/build-sycl-podman/ling-int4:/pack:ro" localhost/project-maya:sycl \
  /opt/maya/build/maya-ling-sycl --pack /pack --gpus 0,1 --tokens 10,20,30 \
  --context 4096 --generate 16
```

Use `--tokens-file` for long prompts. `--vram-mib` and `--host-mib` set
explicit VRAM and pinned RAM budgets. Reported counters distinguish cold
expert DMA bytes/token from layer-boundary bytes/token, router copies, and
logits copies. Prefill and decode have separate counters. The startup log
also reports actual sizes of the engine's device and pinned USM allocations
per GPU (not driver memory or operating-system RSS).
Per-GPU cold DMA counters include exact bytes and copy count per phase.
`--profile-cold-dma` adds summed copy-event durations and bytes per active
copy second. It adds profiling overhead, and the sum is not the wall time
lost to cold DMA (copies can overlap with compute).
`--profile-prefill` reports per-GPU stage intervals for KDA, MLA, dense
FFN and MoE, plus separately measured router GPU, host wait, and host
submission intervals. Attention intervals include normalization and
projections; MoE includes cold streaming and scheduling gaps. Router,
host, and DMA intervals overlap these stages and must not be added to them.
Collect these diagnostics separately from throughput measurements.
`--coalesce-cold-dma` merges each cold Expert's three packed projections
into one DMA without changing the pack. For wide prefill,
`--pipeline-cold-dma` adds a second device staging bank so the next cold
wave can transfer while the previous wave runs. It reserves about 46.4 MiB
of extra VRAM per target GPU (90 MiB on a GPU with a BF16 NextN layer),
which can displace hot experts. Both modes are opt-in.
`--ragged-experts` groups routed jobs with different row counts when they
use the same DPAS M tile (1, 4, or 8). The per-phase `routed FFN kernel
submissions` counter includes routed activation quantization, gate/up,
SwiGLU, and down kernels, but not gather/scatter, DMA, or shared experts.
`--mla-batch-projections` is experimental. It batches the absorbed key and
value projections across prefill rows, while cache appends and causal
context still execute in order. It adds activation workspace and can
increase first-decode latency in a cold process.
`--mla-batch-context` also batches up to 16 causal queries per context
submission. It requires FP32 KV, implies batched projections, and
bounds the extra reduction scratch as the configured context grows.
`--cpu-cold-rows N` (1..4) runs cold int4 Experts with at most N rows on
the CPU lane of a B580. It removes those Experts' compressed DMA but
adds a per-layer activation round trip that waits for the normalized
rows, and it does not reproduce XMX logits bitwise.
See [Ling XMX tuning notes](LING_XMX_TUNING.md) for kernel and placement experiments.

On the tested B70+B580 host, `--vram-mib 31000,11200` with the existing hot
profile reduced cold decode traffic by 27% at batch 1 and 29% at batch 4
relative to `25000,9500`. The same int4 pack and prompts produced identical
tokens and initial logits. Treat these as machine-specific budgets: leave room
for driver allocations and recheck with your intended context and sequence count.

`--prefill-batch N` sets the prompt chunk width (1–2048, default 4), independently
of the number of decode sequences (still limited to four). Try 8 or 16 on longer
prompts; widths above 16 are experimental and use an additional VRAM reserve.
Use 1 as the unbatched control. Within
a chunk, a selected cold expert is transferred once even if multiple tokens
route to it. `--host-staged` disables direct peer DMA when diagnosing a
driver or PCIe topology issue.
`--kda-chunked` experimentally fuses the serial KDA updates of one prompt
chunk into one launch. It does not change the recurrence order, and it does
not combine unrelated decode sequences.

Repeat `--tokens` or `--tokens-file` for up to four independent sequences.
Each sequence has its own KDA and MLA state; the context limit applies per
sequence. Prompts are prefetched one sequence at a time, then decode batches
the active sequences in each step. The CLI prints one generated-ID line per
sequence and removes completed sequences from later batches. For a fixed-size
benchmark use `--ignore-eos`; add `--decode-logits FILE` to compare subsequent
logits in `[step][sequence][vocab]` order (leave it off for timing).
`--decode-timing` reports the first decode step and later throughput separately;
the overall decode rate still includes the first step.

The default `--clamp checkpoint` matches the published implementation and
[Maya PR #1224](https://github.com/mw00/project-maya/pull/1224): clamp the SiLU
gate and up values separately before multiplying. The published shared
expert limits start at zero-based layer 34. `--clamp product` implements
`AGENTS.md`'s alternate formula and starts shared clamping at layer 35.
These modes are not numerically equivalent. The FP32 compressed MLA cache
stores 576 values/token/layer; its seven layers take about 7.9 GiB at 512 Ki
tokens. To meet the 1.2 GB storage target, opt into `--kv int4`: nine groups
of 64 values per token with one FP32 scale per group use 324 bytes/token/layer,
or 1,189,085,184 bytes for seven layers at 512 Ki tokens. This is a lossy
storage option; scores, softmax, and accumulation stay FP32. Use the default
`--kv fp32` for reference parity.

## GPTQ calibration and comparison

Run with representative prompts and `--capture-calibration DIR` to capture
the BF16 inputs the routed projections actually see. `--calibration-layers
38` limits capture to Layer 38 for a pilot; omit it to collect all MoE
layers. Capture is synchronous and should not be enabled for benchmarks.

```bash
OPENBLAS_NUM_THREADS=4 python tools/ling_sycl_calibrate.py \
  --samples build-sycl-podman/capture --output build-sycl-podman/hessians
```

The tool pools input statistics within a layer (gate/up share their inputs;
down pools the selected routed experts). The full converter accepts the
result with `--hessian-dir ... --require-gptq`. For full conversion, use
`--jobs 6` (or another worker count that fits the host), with
`OPENBLAS_NUM_THREADS=1` and `OMP_NUM_THREADS=1` to avoid oversubscription.
Place the output on a project volume with room for a second native pack if
keeping the baseline. For a smaller A/B experiment
on a reflink-capable filesystem, keep the baseline intact and replace only
the selected experts, in the same format:

```bash
OPENBLAS_NUM_THREADS=4 python tools/ling_sycl_gptq_pilot.py \
  --base build-sycl-podman/ling-int4 --checkpoint /path/to/Ling-3.2-air \
  --hessian-dir build-sycl-podman/hessians --expert 38:42 \
  --output build-sycl-podman/ling-gptq-pilot
```

A pilot calibrates only the listed experts and doesn't establish the quality
of a fully calibrated pack. Use held-out prompts for quality comparisons,
and compare logits only for identical input-token histories.

### Measured int4 baseline

The original FP8 snapshot was converted using group-range `int4` for routed
experts. Arc Pro B70 and Arc B580 used a 30/12 layer split with VRAM caps of
25,000 and 9,500 MiB, the PR #1224 routing profile, FP32 MLA cache, and
`--context 192`. These are short runs: 12 measured decode steps at each
width, adding distinct 41–84-token prompts as the width increases.

| Active sequences | Aggregate decode tok/s | Cold expert DMA (MB/token) |
|---:|---:|---:|
| 1 | 20.23 | 448.60 |
| 2 | 27.14 | 353.30 |
| 3 | 27.63 | 393.07 |
| 4 | 31.90 | 363.48 |

For width 4 the engine allocated 26,001,693,952 B and 9,688,472,832 B of
device USM, and 33,520,960,000 B of pinned host USM across both cards.
Pinned host staging used 20,480 B per token at the GPU boundary;
router and logits copies added 2,560 and 628,736 B per token respectively.
The prompt shared across all four runs returned bit-identical post-prompt
logits and identical greedy IDs. These are baseline figures, not full-GPTQ
performance or model-quality results.

### Real-checkpoint GPTQ pilot

Calibration used 231 prompt tokens (1,848 routed down-projection rows per
layer). The pilot replaced the two most-used experts in each of layers 2,
18, and 38 (18 native tensors) in a reflink of the baseline. On four
held-out prompts, first-token top-1 agreed 4/4 and mean KL from the baseline
was 0.00129. All generated token IDs matched (arithmetic, translation,
Python expression evaluation, and JSON formatting). This small comparison
checks the GPTQ conversion and loading path; it is not evidence of quality
when all experts are calibrated.

## Test without model downloads

```bash
python tests/test_ling_sycl_pack.py
python tests/ling_sycl_parity.py build-sycl-podman/ling-reference.bin
python tools/ling_sycl_pack.py --synthetic --output build-sycl-podman/ling-synthetic
```

The parity fixture needs PyTorch CPU. It checks KDA state and output against
five sequential reference steps, partitioned MLA against explicit expanded-K
attention, and layer-38 top-8 routing and both SwiGLU clamp modes against
PyTorch. Run `maya-ling-parity-test FIXTURE` with the fixture mounted in
the container. To exercise all 42 layers without checkpoint weights, mount
`ling-synthetic` as `/pack`, set `--tokens 1,2,1,2,1 --context 16 --generate 1
--hot-profile /pack/hot.txt --hot-per-layer 2`, and verify that the next
token is `3`. `--logits FILE` and `--record-profile FILE` allow bitwise
comparison of single-GPU and two-GPU runs. The synthetic pack is sparse; it
is not a model-quality test. Use `maya-ling-parity-test --long-context` for a
524,288-token synthetic `int4` MLA attention pass.

For multi-sequence isolation tests, build with `--synthetic --stateful-fixture`
to get nonzero KDA and MLA projections. Compare each batched
`--decode-logits` row with the corresponding independently executed prompt.

References: [original Hugging Face checkpoint](https://huggingface.co/inclusionAI/Ling-3.2-air),
[Maya CUDA PR #1224](https://github.com/mw00/project-maya/pull/1224),
[llama.cpp `bailingmoe3`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/bailingmoe3.cpp),
and [vllm-ling-v3](https://github.com/inclusionAI/vllm-ling-v3).
