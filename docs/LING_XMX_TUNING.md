# Ling XMX tuning notes

References are read-only. Keep the native `LINGPACK 1` format, exact Ling
routing and attention, and no globally dequantized weight buffers.

## What to borrow from XeStrata

### XeStrata CPU/PCIe comparison: important differences

XeStrata's `xe0.2.20-1` CPU/PCIe split times CPU Expert work, the GPU
resident Expert work, and one- and two-Expert PCIe fetches. Its planner
accounts for shared RAM bandwidth and chooses how many misses go over
PCIe; it requires a margin rather than assuming every low-row Expert
belongs on the CPU. Its prompt CPU share is separately measured and
adjusted. It preserves each output's original router slot and applies
router weights during the GPU combine, not twice.

The Ling `--cpu-cold-rows` prototype is **not this implementation**:
it routes every qualifying cold int4 Expert to the CPU based only on
row count, and its normalized-activation D2H copy shares an in-order
queue with previously submitted cold DMA. The CPU path can therefore
wait behind cold weight transfers and its measured result must not be
presented as an optimized XeStrata-style hybrid. Its CPU and XMX
arithmetic also differ bitwise, unlike the CPU/GPU parity documented
for XeStrata's Qwen3.8 formats. The native Ling path must retain the
original top-8 routing, slot order, clamp and compressed-weight format.

Candidate next steps, each independently measured against native XMX:
1. Separate activation D2H from the weight-DMA queue and explicitly
   measure actual CPU/PCIe overlap and buffer lifetime correctness.
2. Measure complete Expert latency and contention for CPU, compressed
   DMA and XMX at representative row counts; choose a split only when
   predicted to win with margin, otherwise use the GPU.
3. Investigate CPU/GPU rounding differences before relying on exact
   greedy parity. Preserve full-logit comparisons and error bounds.
4. XeStrata may select a globally dequantized FP16 Expert path for large
   row counts on B70; that path conflicts with this engine's explicit
   zero-global-dequant-buffer rule and is not adopted. Reproduce useful
   tiling and grouping within the fused native int2/int4 XMX path instead.

Reference: [`pcie_split.cpp`](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/core/pcie_split.cpp),
[`expert_source.hpp`](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/include/strata/core/expert_source.hpp),
[`moe_mmq.cpp`](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/prefill/moe_mmq.cpp).

On the same native int4 pack and long inputs (one run each), B70 alone
versus B70+B580 36/6 gave 305.87 vs. 250.12 prefill tok/s and 32.82 vs.
34.31 steady decode tok/s for one sequence. With four distinct long
sequences it gave 354.84 vs. 325.53 prefill tok/s and 49.41 vs. 51.09
aggregate steady decode tok/s. These two GPU-only paths matched all
logits and IDs bitwise. The B70 cold-CPU prototype yielded only
262.18/14.37 and 287.53/17.87 tok/s, respectively, and changed IDs.
These are separate cold processes with 48 forced output tokens; the
single-run results are not a long-duration qualification or a comparison
to XeStrata's own tuned dispatcher. The CPU path's input copy and cold
DMA were on the same ordered queue, so it does not rule out an overlapped
XeStrata-style split.

Adding an opt-in separate activation-copy queue for that fixed CPU split
gave 1-sequence prefill/later-decode 261.39/14.09 vs. 259.32/14.69 tok/s,
and four-sequence 288.96/17.65 vs. 290.90/17.90 tok/s, one run per mode.
CPU-mode logits and IDs matched between queues. The separately configured
fixture had four tests and all passed. Separate queues alone do not prove
the CPU and GPU actually overlapped, and the fixed share still routes all
qualified misses to CPU; it is not XeStrata's measured dispatcher.

| Reference (XeStrata `xe0.2.20-1`) | Experiment for Ling |
| --- | --- |
| [Xe2 prefill GEMM](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/kernels/xe/xmx_gemm.cpp): 8×16×16 FP16/BF16 DPAS tiles, 32×64 output per subgroup, subgroup 16 and 256 GRFs for that larger tile | Compare the existing one-output-tile path with 2 or 4 adjacent output tiles that reuse A. Start with native packed int4 at Ling's `N=768,K=2560` and `N=2560,K=768`, `M=1,4,8,16`; then sweep larger M for a dedicated prefill kernel. Measure register spills and occupancy before requesting extra GRFs. The reference's FP16 tile is not a prescription for int4. |
| [Grouped expert prefill](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/prefill/moe_mmq.cpp) and [its quantized product](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/kernels/xe/iq_mmq.cpp) | Start with reusing the same per-token activation quantization across expert fan-out and gate/up jobs. For wide prefill, group all rows for each expert across a longer layer-local chunk, upload each unique cold expert once, and reduce in the original top-8 slot order. |
| [Expert-shaped PCIe probe](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/core/pcie_split.cpp) | Measure pinned RAM→VRAM on each Arc at one and several expert payloads per submission. Report cold bytes and wall time per device before changing the contiguous split. Test merged expert DMA and ping-pong staging separately from placement changes. |
| [Chunked GDN](https://github.com/MistVVK/XeStrata/blob/xe0.2.20-1/src/prefill/gdn_chunk.cpp) | Use chunking as a design reference, not as a KDA implementation. First carry Ling's recurrent state and convolution history across a chunk inside the kernel without reordering the updates. Verify the end state and continuation before testing a parallel scan. |

Do not use route priors or tail skipping in parity or performance comparisons:
they change which experts contribute. XeStrata and XeMaya Qwen throughput
numbers are not Ling targets under the same conditions: for example, the
[XeMaya Qwen comparison](https://github.com/Jumbomuffin777/XeMaya/blob/main/xemaya/benchmarks/2026-11-11-qwen-ab/README.md)
uses B70+B65, IQ3_S, a 26.8K prompt and speculative windows. The current Ling
comparison uses B70+B580, a native int4 pack, short prompts and greedy decode
without a draft.

## Measurement order

1. Keep the same read-only pack, VRAM budgets, routing profile and token IDs.
   Measure batch-1 decode latency and batch-4 aggregate throughput separately.
   Report first-run time separately from warmed decode and compare alternating
   runs. Include short prompts and a separate long-prompt test.
2. Isolate resident GEMM, expert DMA, and layer execution. Record per-GPU cold
   bytes and router waits; summed event durations are not critical-path time
   when transfers overlap compute.
3. Compare logits and generated IDs, including the first decode step after
   prefill. Keep math-changing alternatives out of the bit-parity benchmark.

### Initial batch-4 result

With the native int4 baseline, `--xmx-dot subbyte`, and B70+B580 budgets of
`31000,11200` MiB, short-prompt prefill widths 4 and 16 produced identical
initial logits and generated IDs in four held-out prompts. In the instrumented
run, width 16 raised prefill from 25.67 to 29.97 tok/s. It also raised the first
decode step from 84 to 920 ms; later decode was 45.36 vs. 45.30 tok/s. This
isolates the slowdown to the first decode step, but does not establish JIT as
its cause. The persistent SYCL cache trial did not complete; it is not a
validated workaround. Keep width 4 as the cold-start default for now.

### Per-GPU cold DMA

With the same int4 baseline, batch 4, and split `[0,31)` / `[31,42)`,
`--profile-cold-dma` measured 212.4 MB/token on B70 and 69.5 MB/token on
B580 during decode. B70 completed 18,705 copies in 426 ms of summed events
(45.9 GB/s while copying); B580 completed 6,126 in 934 ms (6.85 GB/s).
B580 accounted for 25% of the bytes but 69% of the summed copy durations.
These durations can overlap compute and are not wall-time savings estimates.
For placement experiments, test split boundaries that reduce B580's misses
and compare per-GPU bytes and unprofiled decode wall time. The profiled run
kept initial logits and all generated IDs bit-identical.

With the same `31000,11200` MiB budgets and four held-out short prompts,
`--layers-per-gpu 34,8` raised batch-4 decode from 45.46 to 67.22 tok/s and
reduced B580 cold traffic from 69.5 to 11.3 MB/token. With one of those
prompts at batch 1, 31/11 gave 27.24 tok/s, 34/8 gave 36.04, and 35/7 gave
38.10; B580 traffic fell from 88.6 to 0.68 MB/token with 35/7. Initial
logits and generated IDs were bit-identical. These were single short
runs, not a robust default for other GPU pairs or context lengths.

The same A/B also checked indirect W8A8 activation reuse without changing
the 31/11 split. It reduced redundant preparation for identical input
pointers but did not speed up decode at that split (27.24 vs 27.23 at
batch 1 and 45.46 vs 45.39 at batch 4). The compact-workspace kernel test
passed exactly for widened and native subbyte paths. Short prefill became
slower in the one A/B run; investigate cold-start and warmed prefill
separately before treating reuse as a performance win.

### Longer prefill

With the 35/7 cut and context capacity 4096, the int4 baseline processed
a deterministic 1,050-token input at 57.63 tok/s with width 4 and 74.70
tok/s with width 16. Cold DMA fell from 219.9 to 149.7 MB/token; single
sequence decode remained around 38 tok/s. All tested widths and KDA paths
matched the initial logits and generated IDs exactly. Adding
`--kda-chunked` alone resulted in 57.97 tok/s at width 4 and 74.80 tok/s
at width 16; keep the switch experimental.

### DMA submission and overlap

For short prompts at the tuned layer splits, `--coalesce-cold-dma` reduced
copy submissions to one third with identical transferred bytes, initial
logits, and 48 generated tokens. Two alternating runs per mode gave median
decode of 37.74 → 39.41 tok/s at batch 1 (35/7) and 62.88 → 67.37 tok/s
aggregate at batch 4 (34/8).

On the 1,050-token test at width 16 with coalescing already enabled,
`--pipeline-cold-dma` improved median prefill from 75.98 to 82.21 tok/s
with 35/7 layers. Decode stayed near 39 tok/s (39.39 vs. 39.29). All four
runs matched initial logits and generated IDs exactly. The second bank
reserved VRAM before hot placement, slightly increasing cold traffic
(149.72 to 150.06 MB/prompt token) in this test.

The width-16 run sent about 150 MB per prompt token, almost all to B70.
Using the earlier measured B70 cold-copy rate of about 46 GB/s, even a
copy-only estimate at that traffic is only about 300 tokens/s. Reaching
1,000 tokens/s at that rate requires no more than about 46 MB/token
before allowing time for other work. This is an estimate from different
runs, not a measured roofline for this configuration.

Experimental widths 32 and 64 extend layer-local Expert reuse. Compare
16/32/64 in the same build on the same long inputs, report bytes per token
and warm prefill separately, and check logits and generated IDs. Also
compare the new width-16 control with the earlier build to catch
regressions. Width alone does not remove per-token MLA launches or the
host-side MoE routing waits, and the XMX kernels still use small M tiles.

On one 4,096-token prompt with the 34/8 split and both DMA switches, the
all-int4 Expert and 12-Expert int2 pilot results were:

| Width | Int4 prefill tok/s | Pilot prefill tok/s | Int4 / pilot cold MB per token |
| ---: | ---: | ---: | ---: |
| 16 | 96.65 | 96.82 | 140.17 / 140.27 |
| 32 | 107.41 | 107.24 | 113.48 / 113.56 |
| 64 | 120.56 | 120.26 | 83.60 / 83.68 |

Within each pack, all widths produced identical initial logits and 48
forced token IDs. Across packs, the first argmax and all IDs through EOS
(output token 3) matched; the forced traces first diverged at token 19.
The selected Expert set recorded 49 routes for int4 and 58 for the pilot
throughout prefill and forced decode. One run per cell does not establish
a speed or quality effect for a larger int2 tier. Width 64 passed the GPU
fixture suite (6/6) and this single-input comparison; the multi-hour
qualification used width 16.

Per-stage diagnostics (`--profile-prefill --profile-cold-dma`) on the same
4,096-token all-int4 workload matched the baseline initial logits and
generated IDs exactly. At width 64 the summed layer intervals were 44.33 s:
MoE 26.97 s (61%), MLA 12.80 s (29%), KDA 4.52 s, and dense FFN 0.04 s.
Width 16 spent 38.46 s in MoE and 13.46 s in MLA. Router GPU work at width
64 was 0.88 s inside the MoE interval. Cold-copy events summed to 8.20 s;
that overlaps MoE work. Host route submission spans also overlap GPU
work and may include runtime backpressure, not just CPU computation.
Profiling changes throughput; the unprofiled width-64 measurement is the
120.56 tok/s in the table. The data support reducing routed-Expert
dispatches first and batching MLA next, rather than optimizing router
arithmetic alone.

With the same 4,096-token IDs, width 64, the NVMe int4 baseline, and no
profiling, two alternating runs per mode gave 114.97 tok/s by grouping
exact row counts versus 123.56 tok/s with `--ragged-experts` (+7.48%).
Routed FFN kernel submissions fell from 969,270 to 583,010 (−39.85%);
cold DMA remained 83.60 MB/token. Initial logits, all 47 decode logit
rows and all 48 generated IDs were bit-identical. The widened and native
subbyte unit tests also verified a 9/5/9-row grouped job and its untouched
output tail. This option is not covered by the three-hour width-16 run.

The 128/256-width candidate encodes row membership as a bitset and
expert slots as packed nibbles. Eight maps fit in 1,344 bytes of Xe
kernel argument storage. Set bits are visited in ascending row order and
duplicate routes are rejected. The host test covers all 256 rows and
sparse/tail cases; the GPU regression checks a full chunk plus a tail.
Benchmark 64/128/256 with the same ragged and DMA options, with profiling
disabled. Larger widths reuse cold weights over more prompt rows, but
reserve more activation workspace and may change the hot set.

Two runs per width on the same 4,096-token input gave:

| Width | Prefill tok/s | Cold MB/token | Routed FFN kernel submissions |
| ---: | ---: | ---: | ---: |
| 64 | 122.96 | 83.60 | 583,010 |
| 128 | 137.74 | 58.32 | 394,645 |
| 256 | 155.48 | 34.87 | 199,580 |

All six runs matched all 48 output IDs and logit rows against the earlier
width-64 run. The seven-test suite, including the route map test, passed.

At width 256, `--mla-batch-projections` reduced logical MLA key/value head
projection calls from 57,344 to 224. The two-run median improved from
155.08 to 158.10 tok/s; all IDs and logit rows matched bitwise. In a
separate cold-process pair with identical hot hits and decode DMA,
first decode latency rose from 39.61 to 301.21 ms, while later decode was
30.52 vs. 30.51 tok/s. Do not interpret the lower short-run aggregate
decode as a steady regression, or enable the option by default on this
evidence. Causal MLA context still runs separately per row.

`--mla-batch-context` batches 16 contiguous queries on the same 4,096-token
FP32-KV workload, still using the original partition boundaries and
reduction order for each query. With identical hot hits and cold DMA,
two runs per mode raised unprofiled prefill from 157.71 to 181.49 tok/s
(+15.08%) over batched projections alone. Logical context submissions
fell from 28,672 to 1,792. All 48 generated IDs and logit rows matched
bitwise. Median first decode was 312.93 vs. 310.15 ms, so the new context
path did not remove the existing cold-step cost. Sampled resident peaks
(max of two runs) were 31,399.99 → 31,431.21 MiB on B70 and
11,307.56 → 11,337.16 MiB on B580. This experimental mode has no
30-minute qualification yet.

### CPU cold-Expert crossover

`maya-ling-cold-bench PACK LAYER EXPERT` reads native packed weights
without modifying the pack. It measures a complete gate/up, SwiGLU,
and down pass with BF16 input and native groupwise activation quantization.
CPU modes are AVX2 (one or six workers) and AVX-VNNI (six workers).
The GPU cold measurement includes one pinned-host compressed copy and
the XMX FFN, with activations and outputs device-resident. The CPU reuses
the same host weights across samples. Neither measurement models an
overlapped multi-Expert wave or CPU activation round trips.

On Core Ultra 5 225 with Expert 2:252, median microseconds over 31
iterations after warmup (CPU column is AVX-VNNI):

| Rows | int4 CPU / B70 cold / B580 cold | int2 CPU / B70 cold / B580 cold |
| ---: | ---: | ---: |
| 1 | 155 / 143 / 528 | 161 / 116 / 315 |
| 2 | 197 / 151 / 523 | 275 / 124 / 312 |
| 4 | 261 / 139 / 517 | 368 / 111 / 306 |
| 8 | 584 / 173 / 542 | 380 / 117 / 313 |
| 16 | 697 / 174 / 551 | 800 / 142 / 325 |

The six-worker AVX2 path also beat cold B580 for the sampled int4
eight-row case (481 vs. 542 µs), with a much smaller margin. A second
int4 Expert, 38:252, exercised the checkpoint SwiGLU clamp path and
showed a similar one-row crossover. CPU modes matched each other;
GPU and CPU did not match bitwise. Maximum absolute differences were
0.00114802 (int4 2:252), 0.00634128 (int2 2:252), and 2.38419e-7
(int4 38:252), with cosine above 0.999 in every case. The strongest
candidate is an isolated small int4 miss on B580, not a B70 miss or
resident Expert. No engine routing change was made.

### CPU cold-Expert path in the engine (rejected)

**Invalidated:** the run below used the wrong normalization dependency and
reused the host output buffer before asynchronous copies completed. Its
performance and accuracy numbers do not characterize a correct CPU path.
The prototype was fixed, but needs a fresh end-to-end comparison.

Corrected comparison, width 1024 and 768 KiB reserve, two runs per mode:
GPU-only median prefill/decode were 238.38/30.42 tok/s; CPU cold int4
up to four rows yielded 234.37/28.19 tok/s. All 48 IDs matched, but
CPU logits differed in 157,184/157,184 initial and 7,387,635/7,387,648
decode values; max absolute errors were 0.239 and 1.196 respectively.
The CPU mode remains experimental and disabled.

`--cpu-cold-rows N` (N = 1..4) routes cold int4 Experts with at most N
rows to the B580 lane's CPU lane instead of compressed DMA plus DPAS. The
CPU reads the coalesced host-pinned weights directly, the normalized rows
are fetched once per layer, and each Expert's rows are written back into
the routed buffer on the copy queue. The XMX waves for the same layer are
already submitted, so they may run during the CPU work. Same 4,096-token
input, width 256, batched causal MLA, no NextN:

| Mode | Prefill tok/s | Later decode tok/s | Cold MB/token | CPU Experts (prefill/decode) | CPU wall ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| XMX only | 185.77 | 30.27 | 34.87 | 0 / 0 | 0 |
| CPU ≤ 2 rows | 182.56 | 28.13 | 33.84 | 1,350 / 386 | 1,728.87 |
| CPU ≤ 4 rows | 183.37 | 28.18 | 33.56 | 1,726 / 385 | 1,672.78 |

At width 256 the eligible Experts are only a small part of B580's cold
traffic, so the CPU path removed 1.03–1.31 MB/token of 34.87 MB/token.
It still lost 1.3–1.7% of prefill and 6.9–7.1% of decode. In decode every
B580 cold int4 Expert qualifies, so B580 cold DMA fell to 0 B/token, yet
decode slowed: the per-layer host wait for the normalized rows serializes
the submit loop, and that costs more than the removed copies.

Generated IDs stayed identical in both CPU modes, but the logits did not:
every one of the 157,184 values differed, with maximum absolute difference
0.51 against the XMX path (cosine 0.9992 / 0.9991). This option is not a
drop-in replacement. Keep it disabled; the microbenchmark advantage on a
single B580 int4 Expert does not survive the engine's activation round
trip and layer-level scheduling.

### MLA value accumulation

The per-partition value accumulation walked the keys serially for one
latent column at a time, so each lane ran a 256-long dependent FMA chain
and issued one cache load per step. It now accumulates four adjacent
latent columns per lane, which keeps every column's summation order and
adds independent chains. 128 lanes cover the 512 latent columns exactly.

Same 4,096-token input and flags, two unprofiled runs:

| | Prefill tok/s | Later decode tok/s | First decode |
| --- | ---: | ---: | ---: |
| Before | 185.77 | 30.27 | 308.29 ms |
| After (two-run median) | 211.80 | 32.03 | 303.74 ms |

All 48 output IDs, both logit files, and the 48 decode logits stayed
bit-identical to the pre-change run; the seven-test suite passed.
Profiled B70 MLA fell from 5,088 to 3,396 ms. The remaining B70
layer time is now MoE 6,452 ms, MLA 3,396 ms, and KDA 2,900 ms.
The earlier estimate of MoE FLOP/s did not isolate computation from
overlapping waits and should not be treated as measured throughput.
DPAS supports M=1, 4, or 8 here; wider chunks can improve utilization
of M=8, but do not create an M=16 tile.

With device-resident route maps, two unprofiled runs of the same
4,096-token input (single sequence, context 8192, 34/8 layers) yielded:

| Width | Median prefill tok/s | Median later decode tok/s | Cold MB/token | Routed FFN submissions |
| ---: | ---: | ---: | ---: | ---: |
| 256 | 199.45 | 29.93 | 34.87 | 103,975 |
| 512 | 222.89 | 29.09 | 19.42 | 55,230 |
| 1024 | 237.14 | 27.86 | 11.24 | 29,510 |

The three widths' generated IDs and all 48 logit rows matched bitwise.
The second run's process-resident VRAM peaks for B70/B580 were
31,199.85/11,193.18, 31,134.30/11,127.31, and 30,933.46/10,862.35 MiB,
respectively. Higher widths displaced hot Experts under the same budget,
so reduced VRAM peaks do not imply less workspace. These measurements
are not a long-duration qualification; width 1024 remains experimental.

A subsequent width-1024, ragged, batched-causal-MLA soak ran 1,809.75 s
with four long sequences, context 8192 and 96 forced outputs. All 10,752
logit rows and generated IDs matched the width-16 reference bitwise over
28 rounds; inference and VRAM sampling errors were zero, and the kernel
journal had no matching errors. Warm prefill was 332.38 tok/s and aggregate
decode was 39.18 tok/s, compared with width-64's 144.05 and 43.36 tok/s
in the earlier 30-minute run. First decode was 1,299.39 ms cold and
86.81 ms warm. Resident process peaks on B70/B580 were 30,897.73 and
10,841.60 MiB. This is engine-level qualification for this workload,
not a general production or performance qualification.

The experimental `--workspace-row-kib 768` reduces the placement reserve
above width 16 from 1024 KiB to 768 KiB per row. In two single-sequence
width-1024 runs it increased hot residency by about 252 MiB per GPU and
raised later decode from 27.82 to 28.54 tok/s, while prefill remained
236.74 vs. 236.56 tok/s. All 48 IDs and logit rows matched bitwise.
These are short runs, not a 30-minute qualification; the default reserve
is unchanged and the allocation pool still enforces the VRAM budget.

Single-row decode does not use route-map gather or scatter. Avoiding the
unnecessary device route-map uploads on that path raised later decode from
28.47 to 30.49 tok/s (two-run medians) with width 1024 and the experimental
768 KiB reserve. Prefill was 238.12 vs. 237.50 tok/s. Cold DMA and hot hits
were identical, all 48 IDs and logit rows matched bitwise, and seven GPU
tests passed. This change has not undergone a multi-hour soak.

In a first unprofiled split comparison on the same 4,096-token prompt,
34/8, 36/6 and 32/10 layers gave 238.38, 249.40 and 226.70 prefill
tok/s, and 30.42, 34.30 and 25.68 later decode tok/s, respectively.
The 34/8 numbers are the median from a separate two-run control, while
36/6 and 32/10 are single runs. B580 cold prefill traffic was 0.915,
0.047 and 2.385 MB/token, respectively; 36/6 moved cold work toward
the faster B70 link. All 48 IDs and logits matched bitwise. Repeat and
longer-run qualification are required before changing the split.

A later short sweep repeated 36/6 twice: median prefill was 249.08 tok/s
and later decode 34.41 tok/s. Single runs at 37/5 and 38/4 gave
248.71/34.15 and 250.77/33.75 tok/s, respectively. All outputs matched
the 34/8 control bitwise. These are one-sequence results, not evidence
for the four-sequence workload or other prompts.

The width-1024, 36/6 split, 768 KiB reserve and batched-causal-MLA mode
subsequently completed a 1,852.29 s soak with four long sequences and 96
forced outputs. Across 32 rounds, all 12,288 logits rows and generated IDs
matched the width-16 reference bitwise. There were no inference, VRAM
sampling, or matching kernel-journal errors. Warm medians were 362.95
prefill tok/s and 50.17 aggregate decode tok/s, versus 332.38 and 39.18
for the earlier width-1024 34/8 soak. These runs also differ in workspace
reserve and the single-row route-map optimization, so the gains cannot
all be attributed to layer split. First four-row decode was 1,286.27 ms
cold and 78.24 ms warm. Resident process peaks were 31,169.50 MiB B70
and 10,752.90 MiB B580. These results are limited to the stated four
prompts, 8192 context, pack, and 30-minute workload.

On the 4,096-token single-sequence 36/6 workload, `--kda-chunked` changed
the two-run median prefill from 250.15 to 253.62 tok/s (+1.39%); later
decode was 34.44 vs. 34.38 tok/s. All 48 IDs and logits matched bitwise.
It remains experimental and was not part of the 36/6 soak.

Increasing `--mla-query-batch` from its default 16 to 32 reduced context
submissions from 1,792 to 952 for the 4,096-token input, but the two-run
median prefill was effectively unchanged (250.10 vs. 250.22 tok/s).
The 64 MiB scratch cap limits the actual batch to 31 at context 8192.
Hot placement and outputs matched; the larger batch consumed about 30 MiB
more per GPU. It is experimental, and the default remains 16.

With a maximum chunk width of 2048, two unprofiled single-sequence
runs at width 1024 versus 2048 gave median prefill 248.62 vs. 254.44
tok/s and later decode 34.24 vs. 33.33 tok/s. Cold prefill transfer fell
from 11.77 to 6.95 MB/token and routed submissions from 29,295 to 16,010.
All 48 IDs and logit rows matched bitwise and seven tests passed. The
wider workspace displaced hot Experts; width 2048 is not soak-qualified.

Blocking per-layer diagnostics on 4096-token prompts identified where the
first decode delay appears, not its root cause. In a single sequence,
layer 0 took 263.90 ms on the first decode vs. 0.42 ms on the second.
With four identical prompt sequences, first-decode layers 0, 5 and 36
took 468.54, 265.89 and 468.53 ms; their respective second-step times
were roughly 0.69, 3.64 and 1.01 ms. Trace and untraced outputs matched
bitwise. Blocking tracing changes scheduling; these figures must not be
summed with non-profiled timing or interpreted as proof of compilation.
Further blocking stage diagnostics localized these intervals to attention,
not the following output projection or FFN. With four sequences, the
first attention interval at layers 0, 5, and 36 measured 467.39, 266.97,
and 469.22 ms respectively; their second-step intervals were 0.26, 3.02,
and 0.31 ms. The cause of the first-use overhead is not established.
Finer-grained blocking checkpoints showed that the first KDA input
projection interval was 468.94 ms on B70 and 468.21 ms on B580; the
subsequent stateful KDA interval was 0.10–0.15 ms. At the first B70 MLA
layer, input projections took 0.17 ms and the following per-token MLA
attention interval took 266.71 ms. The corresponding trace produced
identical logits and IDs, but the checkpoints serialize work.
An opt-in dummy prefill/decode/reset before the real four-sequence
workload moved that delay to startup: first decode dropped from a
two-run median 1,260.78 ms to 52.34 ms, but warmup took 6.10–6.36 s.
All IDs and logits matched bitwise and seven tests passed. Total process
wall times were 108.20–112.88 s without and 114.46–117.44 s with warmup,
including container and model load; these ranges do not establish a
speedup. Real prefill timing excludes warmup. The experimental CLI
warmup must not be described as reducing end-to-end startup latency.
Skipping the dummy prefill and decoding from the freshly reset slots still
cost 5.92–6.13 s for warmup/reset, with first real decode 52.5–52.7 ms.
IDs and logits again matched, but the total startup-to-exit measurements
do not establish a speedup; no warmup mode is enabled by default.
Executing only one representative KDA and MLA layer per GPU instead of
a full dummy decode still took 5.89–5.96 s including reset; first real
four-row decode was 52.34–52.63 ms. Total wall time including model load
was 111.84–117.62 s, versus 108.20–112.88 s without warmup in separate
runs. All IDs and logits matched and seven tests passed. This mode also
remains opt-in; the result does not prove an end-to-end improvement.
Replacing the host's route-ring scatter wait with a device event dependency
did not help: two-run median single-sequence prefill was 250.04 tok/s
before and 249.21 tok/s after, with identical logits and IDs and 7/7
tests passing. The experiment was reverted; event overlap is not a
measured win under this workload.

### Resident request reuse

`maya-ling-soak PACK HOT_PROFILE B70_LAYERS CONTEXT SECONDS GENERATE LONG SHORT1 SHORT2 SHORT3 SHORT4`
loads once and alternates one long prompt with four short prompts until
the minimum duration and two rounds are both satisfied. It uses width 16,
subbyte XMX, coalesced and two-bank DMA, no draft, and `31000,11200` MiB
budgets. Requests force the fixed generation length past EOS and compare
every target logit row bitwise outside the timing interval. The short
workload's first-token time is the time until all four first IDs are ready.
The runner samples the process's Xe DRM VRAM every 200 ms from startup;
this is not board-wide free VRAM.

On the B70+B580 int4 pack with 34/8 layers and a context capacity of 8192,
one process completed 4 rounds, 8 workloads and 20 sequences over 181 s
after a 59.28 s load. It produced 960 logit rows (240 reference rows and
720 bitwise comparisons), with zero mismatches and zero inference errors.
Each long workload had 4,200 input tokens.

| Workload | First run: all first IDs / first decode | Later median: all first IDs / first decode | Later median: prefill / steady decode |
| --- | --- | --- | --- |
| Long, batch 1 | 43.10 s / 30.45 ms | 38.54 s / 29.41 ms | 108.96 / 33.73 tok/s |
| Short, batch 4 | 1.188 s / 948.96 ms | 1.189 s / 52.40 ms | 147.15 / 67.55 tok/s |

Across 1,186 successful samples, process-resident peaks were 31,339.41 MiB
on the B70 and 11,280.30 MiB on the B580. These leave nominal differences
of 1,317 and 936 MiB from device capacity before accounting for other
clients and driver needs. The first four-row decode remains a startup
latency issue. This mixed workload did not test four concurrent long
prompts, server request handling, or hours-long deployment.

For an all-long qualification, use:

```text
maya-ling-soak --all-long PACK HOT_PROFILE 34 8192 10800 96 LONG1 LONG2 LONG3 LONG4
```

All four slots are filled before batched decode. Prefill still runs one
sequence at a time, so the per-slot first-token timestamps include waiting
for earlier slots in this same workload. The runner reports first decode
latency, warm mean/p95 decode-step latency, and sampled process VRAM peaks
after each round as well as at exit. It verifies the generated IDs and all
logit rows from round two onward against round one. This exercises engine
slot reuse, not a server's concurrent request admission.

The all-long preflight ran two rounds with distinct deterministic inputs
of 2304–2688 tokens per sequence and 48 forced outputs. One process
completed eight sequences in 177.90 s after load; all 192 repeated logit
rows and all repeated output IDs matched, with zero inference and VRAM
sampling errors. Process-resident peaks were 31,328.45 MiB on B70 and
11,276.44 MiB on B580. First batched decode was 957.58 ms cold and
60.58 ms warm; the second round's steady decode was 59.98 tok/s aggregate
(74.19 ms step p95). This is preflight evidence only, not 3-hour qualification.

The full all-long run with the same settings used four inputs of
4096/4352/4608/5120 tokens and 96 forced outputs per sequence. It completed
61 rounds (244 sequences) in 10,903.55 s after load. All 23,040 repeated
logit rows and generated IDs were bit-identical; inference errors, VRAM
sampling errors, and matching GPU-reset/OOM/segfault kernel log lines were
zero. Sampled resident peaks were 31,318.90 MiB on B70 and 11,266.96 MiB
on B580 (54,201 samples). Warm medians were 106.89 prompt tok/s, 44.13
aggregate decode tok/s, and 110.38 ms decode-step p95. The first batched
decode step was 969.98 ms at cold start versus a 72.86 ms warm median.
The four slots' prefills are sequential; time to all first IDs was
174.56 s cold and 170.04 s warm median. These results qualify the tested
offline engine workload, not server admission, other context budgets,
NextN, or experimental widths above 16.

For a cross-configuration qualification, `maya-ling-soak --all-long`
accepts `--reference-out FILE` to save the first round's prompt IDs,
output IDs and full FP32 logits. Use `--reference-in FILE` to check a
candidate against that baseline from its first round. The input token
IDs and generation length must match. Add `--prefill-batch 64
--ragged-experts` to test the wider routed path; no draft is enabled.

The width-64/ragged preflight used the original four 4096–5120-token
inputs, the same int4 pack, and 96 forced outputs per sequence. Its two
rounds matched every one of the width-16 reference's 384 logit rows and
generated IDs in both rounds. It completed eight sequences in 276.99 s
after load with no inference or VRAM sampling errors. Width 64 reached
143.96 prefill tok/s and 43.37 aggregate decode tok/s in the second
round; first decode was 1034.45 ms cold and 73.62 ms on reuse. Sampled
process-resident peaks were 31,516.04 MiB on B70 and 11,377.73 MiB on B580.
The planned multi-hour comparison was stopped by request and replaced
with a 30-minute target, finishing its last complete round. The resulting
1,895.57 s run completed 14 rounds and 56 sequences. All 5,376 logit rows
and generated IDs matched the width-16 reference exactly. There were zero
inference and instrumentation errors and no matching kernel error lines.
Warm medians were 144.05 prefill tok/s (+34.76% over the previous width-16
run) and 43.36 aggregate decode tok/s (−1.74%). All first IDs arrived in
126.18 s warm; the first decode step was 1039.34 ms cold and 73.81 ms warm.
Process-resident peaks were 31,515.11 MiB and 11,371.54 MiB, respectively.
This validates the 30-minute workload, not the prefill performance target.

## Qualification before changing defaults

- Use `--layers-per-gpu` to test an explicit contiguous cut with the same
  VRAM budgets and routing profile. Report actual per-GPU cold bytes, not
  just the predicted miss cost. Keep the automatic split as a fallback
  for unmeasured machine and context combinations.
- Run separate short- and long-prompt tests with a cold process and a
  warmed process. Measure prefill, the first decode step, and steady
  throughput separately. Repeat in alternating order and report medians
  and spread rather than a best run. Keep profiling runs separate.
- For native integer activation reuse, compare both duplicate and distinct
  input pointers, including a partial row tile, with independent GEMMs.
  On real data, preserve committed greedy IDs and compare logits on the
  same token prefixes. Test batch 1 and batch 4 independently.
- For NextN, compare no draft, teacher-forced diagnostic, and the actual
  verifier. Report the acceptance rate before EOS, rollback count,
  throughput including draft cost, and the memory taken away from target
  hot experts. Keep NextN opt-in unless it wins end-to-end.
