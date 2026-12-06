# Ling-3.2-air NextN sidecar, proposed v1

This is a handoff format for the official MTP layer, not a standalone draft
model. `maya-ling-nextn-probe SIDECAR` validates the full index and checks
selected BF16 projections on Arc against a CPU reference. Do not append
these records to `LINGPACK 1`.

## Source and shared weights

Resolve `model.layers.42.*` names through `model.safetensors.index.json`.
The local checkpoint has 25 layer-42 entries in shard 1, 1,452 in shard 12
and 1,620 in shard 13, including FP8 scales. Shard 1 contains the non-routed
tensors. Shards 12 and 13 contain 242 and 270 complete experts respectively.
This was checked against the shard headers, not the payload hashes.

Do not include embeddings or a vocabulary head. The original NextN shares
the target's `model.word_embeddings.weight` and `lm_head.weight`, which are
not tied to each other. The runtime v1 reuses the target pack's int8 `emb`
and `head`. This is a BF16 NextN block with shared int8 embedding/head, not
an all-BF16 reference. Include NextN's own final norm, not the target's norm.

## Files and payload

An independent directory contains `index.txt`, `weights.bin`, and
`weights.bin.sha256` (`sha256sum` format, naming `weights.bin`). Record the
source snapshot identifier with the delivery.

The header is `LINGNEXTN 1`. Each subsequent line is
`NAME TYPE BATCHES OUTPUTS INPUTS OFFSET`, space-separated ASCII. Dimensions
are positive decimal integers; offsets are decimal byte offsets, 64-byte
aligned. Write one unique row per name in increasing, non-overlapping offset
order. Zero inter-tensor padding if present. The last tensor ends at EOF.
All data are little-endian.

- `f32`: contiguous `[batch][output][input]`, no inner padding. Expand the
  source BF16 norms and router to FP32. Keep the router bias FP32.
- `bf16_vnni`: word order `[batch][out_tile][K_group][K_pair][out_lane]`,
  with output tiles of 16 and K groups of 128. Each `uint32` holds BF16 even
  K in the low half and odd K in the high half. Zero-pad the output and K
  tails. No scale words or per-matrix header. A matrix uses
  `ceil(outputs/16) * ceil(inputs/128) * 16 * 128 * 2` bytes, as in
  `maya::xmx::bf16_word_count`.

For FP8, decode E4M3 to FP32, multiply by the FP32
`weight_scale_inv[row/128, col/128]` in source coordinates, then round to
BF16 (round-to-nearest, ties-to-even). Split/transpose `kv_b_proj` after
applying source scales, not before. Do not store the scales in the sidecar.
Reject missing or non-finite inputs/outputs instead of substituting zeros.

## Required index entries

Source names are relative to `model.layers.42.`. Unless specified, each
shape is one matrix, `[output,input]`.

| Native name | Type | Shape | Source |
| --- | --- | --- | --- |
| `eh` | `bf16_vnni` | 2560×5120 | `eh_proj.weight` |
| `enorm`, `hnorm` | `f32` | 1×2560 each | `enorm.weight`, `hnorm.weight` |
| `final_norm` | `f32` | 1×2560 | `final_layernorm.weight` |
| `attn_norm`, `ffn_norm` | `f32` | 1×2560 each | `input_layernorm.weight`, `post_attention_layernorm.weight` |
| `attn.kv_norm` | `f32` | 1×512 | `attention.kv_a_layernorm.weight` |
| `attn.q` | `bf16_vnni` | 6144×2560 | `attention.q_proj.weight` |
| `attn.kv` | `bf16_vnni` | 576×2560 | `attention.kv_a_proj_with_mqa.weight` |
| `attn.g` | `bf16_vnni` | 32×2560 | `attention.g_proj.weight` |
| `attn.o` | `bf16_vnni` | 2560×4096 | `attention.dense.weight` |
| `attn.wk` | `bf16_vnni` | 32 batches, 512×128 | `attention.kv_b_proj.weight`: reshape to `[32,256,512]`, take rows `0:128` per head and transpose the last two axes |
| `attn.wv` | `bf16_vnni` | 32 batches, 128×512 | Same `kv_b_proj` reshape; take rows `128:256` per head without transpose |
| `router` | `f32` | 512×2560 | `mlp.gate.weight` |
| `router_bias` | `f32` | 1×512 | `mlp.gate.expert_bias` |
| `ff.g`, `ff.u` | `bf16_vnni` | 768×2560 each | `mlp.shared_experts.{gate,up}_proj.weight` |
| `ff.d` | `bf16_vnni` | 2560×768 | `mlp.shared_experts.down_proj.weight` |
| `e.N.g`, `e.N.u` | `bf16_vnni` | 768×2560 each | `mlp.experts.N.{gate,up}_proj.weight`, `N=0..511` |
| `e.N.d` | `bf16_vnni` | 2560×768 | `mlp.experts.N.down_proj.weight`, `N=0..511` |

Expect **1,554 records** and **6,147,037,184 bytes (5.725 GiB)** without added
gaps. Account for this memory: NextN could displace target hot experts, so
measure draft acceptance and net throughput together.

## Runtime integration and acceptance

The reference path is `eh(concat(enorm(token_embedding), hnorm(hidden_state)))`
followed by gated MLA and one MoE block. NextN needs the target backbone
hidden state before the target final norm. The current token-history-only
draft callback is insufficient. NextN needs its own MLA cache, with the
valid length reconciled after target acceptance, correction and EOS.
For committed inputs, pair the token at position `p` with the target hidden
row from `p-1`, retaining the last row across prefill chunks. Use the
reference's first-position convention; do not pair rows at the same position.

Start at draft width 1. Compare aligned token/hidden-state inputs and
draft logits to a reference with matching embedding/head precision, then
test wider windows. Verify the target commits the same greedy tokens as
the no-draft baseline and report acceptance, corrections, rollback and
single-sequence end-to-end throughput.

`maya-ling-sycl --nextn-eval SIDECAR` runs the block alongside one greedy
target sequence. It primes the NextN cache with the committed prompt and
scores each next-token prediction against the target's next greedy token.
It never skips target computation and is not a speculative speed mode.
The block runs on the final target GPU, with its routed BF16 experts
in pinned host memory. Initial and subsequent target logits use the
unchanged target head; diagnostic copy traffic is reported separately.

On the B70+B580 int4 baseline, two forced 24-token runs preserved all
target logit rows and generated IDs bit-for-bit. NextN matched 11/23 and
10/23 next-token predictions. The diagnostic scored forced positions
after EOS too, so this is not a production acceptance rate. Keeping all
routed NextN experts cold on the B580 moved about 94 MB per draft step
and reduced decode from about 27.1 to 18.6–18.7 tok/s.

With the B580 first (8 layers) and the B70 last (34), the target alone was
37.96 tok/s and teacher-forced NextN on the B70 was 32.50 tok/s on the same
short prompt. This is about 4.4 ms of additional end-to-end time per token
in that configuration, including placement changes. The target logits and
IDs matched, and the draft again matched 11/23. Moving the draft to the
faster link reduced its cost without changing the amount of draft DMA.

For an accelerated two-row target window, the first token is already known
from the current target logits; only the second token is a proposal. Saving
KDA state immediately after the first row allows rejection to keep that
known prefix without replaying the backbone. MLA can discard the second row
by moving its logical cursor back. Test both outcomes against the target
cursor after verification.

`--nextn-spec SIDECAR` enables the experimental two-row path for one greedy
sequence. The verifier saves target KDA state after the known first row,
reuses its logits after rejection, and only advances the cursor by two on
acceptance. This is separate from `--nextn-eval`; compare it to the no-draft
baseline on the same prompts and machine before deployment.

Read-only math references: [llama.cpp `graph_mtp`](https://github.com/ggml-org/llama.cpp/blob/master/src/models/bailingmoe3.cpp)
and [SGLang Bailing NextN](https://github.com/sgl-project/sglang/blob/main/python/sglang/srt/models/bailing_moe_nextn.py).
