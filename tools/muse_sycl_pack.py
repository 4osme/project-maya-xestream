#!/usr/bin/env python3
"""Build Maya's native Muse-Glimmer-1.5-30B XeStream-M SYCL pack from HF safetensors.

Supports both Dense FFN (19968) and Strata-style MoE-4 (4 x 4992 zero-pad slices)
with block-128 Walsh-Hadamard rotation, per-channel MSE-clipped INT4/INT8 quantization,
and sensitivity-aware edge-layer INT8 protection to prevent quantization-induced
thinking-time inflation.
"""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import json
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ling_sycl_pack import Checkpoint, Spec, TILE, Writer, byte_count, quantized_chunks
from qwen4_sycl_pack import byte_count_per_channel, fwht_rows, pack_matrix_per_channel


LAYERS = 52
HIDDEN = 6656
INTER = 19968
MOE4_EXPERTS = 4
MOE4_INTER = INTER // MOE4_EXPERTS  # 4992 = 39 * 128 (zero-pad XMX aligned)
VOCAB = 202048
Q_HEADS = 32
KV_HEADS = 2
HEAD_DIM = 128
Q_WIDTH = Q_HEADS * HEAD_DIM        # 4096
KV_WIDTH = KV_HEADS * HEAD_DIM      # 256
HADAMARD_BLOCK = 128                # divides 6656, 4096, 4992, 19968 cleanly


def fwht_blocks(w: np.ndarray, block: int = HADAMARD_BLOCK) -> np.ndarray:
    """Block-wise orthonormal Walsh-Hadamard transform along the last axis."""
    rows, cols = w.shape
    if cols % block != 0:
        raise ValueError(f"cols={cols} not divisible by Hadamard block={block}")
    return fwht_rows(w.reshape(rows, cols // block, block)).reshape(rows, cols)


def validate_config(path: Path):
    raw = json.loads((path / "config.json").read_text())
    cfg = raw.get("text_config", raw)
    checks = {
        "num_hidden_layers": LAYERS,
        "hidden_size": HIDDEN,
        "intermediate_size": INTER,
        "num_attention_heads": Q_HEADS,
        "num_key_value_heads": KV_HEADS,
        "head_dim": HEAD_DIM,
        "vocab_size": VOCAB,
    }
    for key, expected in checks.items():
        if key in cfg and cfg[key] != expected:
            raise ValueError(f"unexpected text_config.{key}: {cfg[key]!r} (expected {expected!r})")


def specs(mlp_bits: int, attn_bits: int, edge_w8: int, moe4: bool, emb_bits: int = 8, head_bits: int = 8):
    yield Spec("emb", ("model.language_model.embed_tokens.weight",), VOCAB, HIDDEN, emb_bits)
    yield Spec("head", ("lm_head.weight",), VOCAB, HIDDEN, head_bits)
    yield Spec("norm", ("model.language_model.norm.weight",), 1, HIDDEN, 0)

    for layer in range(LAYERS):
        native = f"l.{layer}."
        hf = f"model.language_model.layers.{layer}."
        is_edge = (layer < edge_w8) or (layer >= LAYERS - edge_w8)
        ff_bits = 8 if is_edge else mlp_bits

        def w(name, src, rows, cols, bits, transform=""):
            return Spec(native + name, (hf + src,), rows, cols, bits, 1, transform)

        yield w("in_norm", "input_layernorm.weight", 1, HIDDEN, 0)
        yield w("post_attn_norm", "post_attention_layernorm.weight", 1, HIDDEN, 0)
        yield w("pre_ffn_norm", "pre_feedforward_layernorm.weight", 1, HIDDEN, 0)
        yield w("post_ffn_norm", "post_feedforward_layernorm.weight", 1, HIDDEN, 0)

        yield w("attn.q", "self_attn.q_proj.weight", Q_WIDTH, HIDDEN, attn_bits)
        yield w("attn.g", "self_attn.gate_proj.weight", Q_WIDTH, HIDDEN, attn_bits)
        yield w("attn.k", "self_attn.k_proj.weight", KV_WIDTH, HIDDEN, attn_bits)
        yield w("attn.v", "self_attn.v_proj.weight", KV_WIDTH, HIDDEN, attn_bits)
        yield w("attn.o", "self_attn.o_proj.weight", HIDDEN, Q_WIDTH, attn_bits)

        if moe4:
            for e in range(MOE4_EXPERTS):
                yield w(f"e.{e}.g", "mlp.gate_proj.weight", MOE4_INTER, HIDDEN, ff_bits, f"moe4_row:{e}")
                yield w(f"e.{e}.u", "mlp.up_proj.weight", MOE4_INTER, HIDDEN, ff_bits, f"moe4_row:{e}")
                yield w(f"e.{e}.d", "mlp.down_proj.weight", HIDDEN, MOE4_INTER, ff_bits, f"moe4_col:{e}")
        else:
            yield w("ff.g", "mlp.gate_proj.weight", INTER, HIDDEN, ff_bits)
            yield w("ff.u", "mlp.up_proj.weight", INTER, HIDDEN, ff_bits)
            yield w("ff.d", "mlp.down_proj.weight", HIDDEN, INTER, ff_bits)


class MuseCheckpoint(Checkpoint):
    def get(self, spec: Spec):
        if spec.transform.startswith("moe4_row:"):
            idx = int(spec.transform.split(":")[1])
            arr = self.tensor(spec.source[0])
            lo, hi = idx * MOE4_INTER, (idx + 1) * MOE4_INTER
            return np.ascontiguousarray(arr[lo:hi, :]).reshape(spec.matrices, spec.rows, spec.cols)
        if spec.transform.startswith("moe4_col:"):
            idx = int(spec.transform.split(":")[1])
            arr = self.tensor(spec.source[0])
            lo, hi = idx * MOE4_INTER, (idx + 1) * MOE4_INTER
            return np.ascontiguousarray(arr[:, lo:hi]).reshape(spec.matrices, spec.rows, spec.cols)
        return super().get(spec)


_worker_ckpt = None


def _init_worker(checkpoint_path: Path):
    global _worker_ckpt
    _worker_ckpt = MuseCheckpoint(checkpoint_path)


def _pack_one(s: Spec, use_per_channel: bool, mse_clip: bool, hadamard_block: int) -> bytes:
    arr = _worker_ckpt.get(s)
    if s.bits == 0:
        return arr.astype("<f4", copy=False).tobytes()
    if use_per_channel:
        chunks = []
        for m in range(s.matrices):
            w = fwht_blocks(arr[m], hadamard_block) if hadamard_block > 0 else arr[m]
            chunks.append(pack_matrix_per_channel(w, s.bits, mse_clip=mse_clip).tobytes())
        return b"".join(chunks)
    return b"".join(quantized_chunks(s, arr, None, mse_clip=mse_clip))


def convert(args):
    validate_config(args.checkpoint)
    args.output.mkdir(parents=True, exist_ok=True)

    writer = Writer(args.output, checksum=True)
    if args.hadamard:
        writer.lines = [
            "LINGPACK 2\n",
            "meta format xmx-hadamard-v2\n",
            "meta expert_quant per_channel\n",
            "meta non_routed_quant per_channel\n",
            f"meta hadamard_gate_up {HADAMARD_BLOCK}\n",
            f"meta hadamard_down {HADAMARD_BLOCK}\n",
            f"meta hadamard_non_routed {HADAMARD_BLOCK}\n",
            f"meta hadamard_o_proj {HADAMARD_BLOCK}\n",
            f"meta hadamard_shared_down {HADAMARD_BLOCK}\n",
        ]

    PC_SUFFIXES = (".attn.q", ".attn.g", ".attn.k", ".attn.v", ".attn.o", ".ff.g", ".ff.u", ".ff.d")
    all_specs = list(specs(args.mlp_bits, args.attn_bits, args.edge_w8, args.moe4))

    pool = None
    pending = deque()
    last_layer = ""

    def flush_one():
        s, fut, expected = pending.popleft()
        payload = fut.result()
        if len(payload) != expected:
            raise RuntimeError(f"size mismatch for {s.name}: {len(payload)} != {expected}")
        offset = writer.offset()
        writer.write_bytes(payload)
        writer.add(s, offset)

    try:
        if args.jobs > 1:
            pool = ProcessPoolExecutor(
                max_workers=args.jobs,
                initializer=_init_worker,
                initargs=(args.checkpoint,),
            )
        else:
            _init_worker(args.checkpoint)

        for s in all_specs:
            layer = s.name.partition(".")[2].partition(".")[0] if s.name.startswith("l.") else s.name
            if last_layer != layer:
                print(f"packing {layer} ({s.name}) ...", flush=True)
                last_layer = layer
            is_expert = ".e." in s.name
            is_pc_nr = s.name.endswith(PC_SUFFIXES)
            use_pc = bool(args.hadamard and (is_expert or is_pc_nr))
            hblock = HADAMARD_BLOCK if use_pc else 0
            expected = byte_count_per_channel(s) if use_pc else byte_count(s)
            if pool is not None:
                pending.append((s, pool.submit(_pack_one, s, use_pc, args.mse_clip, hblock), expected))
                if len(pending) >= 2 * args.jobs:
                    flush_one()
            else:
                payload = _pack_one(s, use_pc, args.mse_clip, hblock)
                if len(payload) != expected:
                    raise RuntimeError(f"size mismatch for {s.name}: {len(payload)} != {expected}")
                offset = writer.offset()
                writer.write_bytes(payload)
                writer.add(s, offset)

        while pending:
            flush_one()
    finally:
        if pool is not None:
            pool.shutdown(wait=True)
    writer.publish()

    # Copy tokenizer & model metadata for standalone loading
    for fname in ("config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja"):
        src = args.checkpoint / fname
        if src.is_file():
            shutil.copy2(src, args.output / fname)

    meta = {
        "model": "muse-glimmer-1.5-30b",
        "format": "XeStream-M",
        "moe4": args.moe4,
        "mlp_bits": args.mlp_bits,
        "attn_bits": args.attn_bits,
        "edge_w8": args.edge_w8,
        "hadamard_block": HADAMARD_BLOCK if args.hadamard else 0,
        "mse_clip": args.mse_clip,
    }
    (args.output / "muse_pack_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"Done! Wrote Muse-Glimmer-1.5 XeStream-M pack to {args.output}", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("checkpoint", type=Path, help="HF Muse-Glimmer-1.5-30B directory")
    p.add_argument("output", type=Path, help="Output directory for LINGPACK 2 pack")
    p.add_argument("--mlp-bits", type=int, default=4, choices=(4, 8), help="MLP quantization bits for middle layers")
    p.add_argument("--attn-bits", type=int, default=8, choices=(4, 8), help="Attention projection bits")
    p.add_argument("--edge-w8", type=int, default=4, help="Keep first/last N layers MLP at INT8 (default: 4)")
    p.add_argument("--moe4", action=argparse.BooleanOptionalAction, default=True, help="Split FFN into 4x4992 MoE4 slices")
    p.add_argument("--hadamard", action=argparse.BooleanOptionalAction, default=True, help="Enable block-128 Hadamard per-channel XeStream-M")
    p.add_argument("--mse-clip", action=argparse.BooleanOptionalAction, default=True, help="Enable 19-point MSE clipping for INT4")
    p.add_argument("--jobs", type=int, default=min(8, os.cpu_count() or 1), help="Parallel worker processes")
    args = p.parse_args()
    convert(args)


if __name__ == "__main__":
    main()
