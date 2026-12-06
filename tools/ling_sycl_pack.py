#!/usr/bin/env python3
"""Build Maya's native Ling-3.2-air text pack from original HF safetensors."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import functools
import hashlib
import json
import mmap
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np


LAYERS, HIDDEN, VOCAB, HEADS = 42, 2560, 157184, 32
KDA, LATENT, NOPE, ROPE, VALUE = 4096, 512, 128, 64, 128
EXPERTS, EXP_INTER, DENSE_INTER = 512, 768, 6144
GROUP, TILE = 128, 16


@dataclass(frozen=True)
class Spec:
    name: str
    source: tuple[str, ...]
    rows: int
    cols: int
    bits: int
    matrices: int = 1
    transform: str = ""


def specs(expert_bits=4, hot_bits=4, hot=frozenset()):
    yield Spec("emb", ("model.word_embeddings.weight",), VOCAB, HIDDEN, 8)
    yield Spec("head", ("lm_head.weight",), VOCAB, HIDDEN, 8)
    yield Spec("norm", ("model.norm.weight",), 1, HIDDEN, 0)
    for layer in range(LAYERS):
        native, hf = f"l.{layer}.", f"model.layers.{layer}."

        def weight(name, src, rows, cols, bits=8, matrices=1, transform=""):
            return Spec(native + name, (hf + src,), rows, cols, bits, matrices, transform)

        yield weight("attn_norm", "input_layernorm.weight", 1, HIDDEN, 0)
        yield weight("ffn_norm", "post_attention_layernorm.weight", 1, HIDDEN, 0)
        if (layer + 1) % 6 == 0:
            yield weight("attn.q", "attention.q_proj.weight", HEADS * (NOPE + ROPE), HIDDEN)
            yield weight("attn.g", "attention.g_proj.weight", HEADS, HIDDEN)
            yield weight("attn.o", "attention.dense.weight", HIDDEN, HEADS * VALUE)
            yield weight("attn.kv", "attention.kv_a_proj_with_mqa.weight", LATENT + ROPE, HIDDEN)
            yield weight("attn.kv_norm", "attention.kv_a_layernorm.weight", 1, LATENT, 0)
            yield weight("attn.wk", "attention.kv_b_proj.weight", LATENT, NOPE, 8, HEADS, "mla-k")
            yield weight("attn.wv", "attention.kv_b_proj.weight", VALUE, LATENT, 8, HEADS, "mla-v")
        else:
            for name in "qkvfg":
                yield weight("attn." + name, f"attention.{name}_proj.weight", KDA, HIDDEN)
            yield weight("attn.b", "attention.b_proj.weight", HEADS, HIDDEN)
            yield weight("attn.o", "attention.o_proj.weight", HIDDEN, KDA)
            yield weight("attn.a_log", "attention.A_log", 1, HEADS, 0)
            yield weight("attn.dt_bias", "attention.dt_bias", 1, KDA, 0)
            yield weight("attn.o_norm", "attention.o_norm.weight", 1, 128, 0)
            yield Spec(native + "attn.conv", tuple(hf + f"attention.{q}_conv1d.weight" for q in "qkv"),
                       3 * KDA, 4, 0, transform="conv")
        inter = DENSE_INTER if layer < 2 else EXP_INTER

        def ff(prefix, original, bits):
            for char, proj, shape in (("g", "gate", (inter, HIDDEN)), ("u", "up", (inter, HIDDEN)),
                                      ("d", "down", (HIDDEN, inter))):
                yield weight(prefix + "." + char, f"{original}.{proj}_proj.weight", *shape, bits)

        yield from ff("ff", "mlp" if layer < 2 else "mlp.shared_experts", 8)
        if layer >= 2:
            yield weight("router", "mlp.gate.weight", EXPERTS, HIDDEN, 0)
            yield weight("router_bias", "mlp.gate.expert_bias", 1, EXPERTS, 0)
            for expert in range(EXPERTS):
                bits = hot_bits if (layer, expert) in hot else expert_bits
                yield from ff(f"e.{expert}", f"mlp.experts.{expert}", bits)


def validate_config(path):
    raw = json.loads((path / "config.json").read_text())
    config = raw.get("text_config", {})
    want = {
        "model_type": "bailing_hybrid", "num_hidden_layers": LAYERS, "hidden_size": HIDDEN,
        "vocab_size": VOCAB, "intermediate_size": DENSE_INTER, "first_k_dense_replace": 2,
        "moe_intermediate_size": EXP_INTER, "moe_shared_expert_intermediate_size": EXP_INTER,
        "num_experts": EXPERTS, "num_experts_per_tok": 8,
        "num_attention_heads": HEADS, "num_key_value_heads": HEADS, "layer_group_size": 6, "head_dim": 128,
        "kv_lora_rank": LATENT, "q_lora_rank": None, "qk_nope_head_dim": NOPE, "qk_rope_head_dim": ROPE,
        "v_head_dim": VALUE, "rope_theta": 6_000_000, "rms_norm_eps": 1e-6, "short_conv_kernel_size": 4,
        "no_kda_lora": True, "kda_safe_gate": True, "kda_lower_bound": -5, "linear_silu": True,
        "score_function": "sigmoid", "n_group": 8, "topk_group": 4, "routed_scaling_factor": 2.5,
        "norm_topk_prob": True, "moe_router_enable_expert_bias": True, "router_dtype": "fp32",
        "gated_attention_proj_granularity_type": "head_wise", "use_qk_norm": True,
        "expert_swiglu_limit_list": [0] * 35 + [4] * 7,
        "share_expert_swiglu_limit_list": [0] * 34 + [5] * 6 + [7] * 2,
    }
    if raw.get("model_type") != "bailing_moe_v3_vl" or raw.get("tie_word_embeddings") is not False:
        raise ValueError("expected the untied Ling-3.2-air original checkpoint")
    for key, value in want.items():
        if key not in config or config[key] != value:
            raise ValueError(f"unexpected text_config.{key}: {config.get(key)!r} (expected {value!r})")
    if not config.get("rope_interleave", True) or config.get("use_qkv_bias", False):
        raise ValueError("expected interleaved RoPE and bias-free attention projections")
    if raw.get("quantization_config", {}).get("weight_block_size") != [128, 128]:
        raise ValueError("expected the original 128x128 FP8 scale blocks")


def fp8_table():
    values = np.arange(256)
    exponent, mantissa = (values >> 3) & 15, values & 7
    decoded = np.where(exponent == 0, mantissa * 2.0**-9, np.ldexp(1 + mantissa / 8, exponent - 7))
    decoded[(exponent == 15) & (mantissa == 7)] = np.nan
    return np.where(values & 128, -decoded, decoded).astype(np.float32)


FP8 = fp8_table()
DTYPES = {"BF16": "<u2", "F32": "<f4", "F8_E4M3": "u1", "F8_E4M3FN": "u1", "F16": "<f2"}


class Checkpoint:
    def __init__(self, path):
        self.path = path
        self.index = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
        self.shards = {}

    def close(self):
        self.kv_b.cache_clear()
        for data, _, _ in self.shards.values():
            data.close()
        self.shards.clear()

    def tensor(self, name, scale=True):
        filename = self.index[name]
        if Path(filename).name != filename:
            raise ValueError("invalid safetensors shard name")
        if filename not in self.shards:
            with (self.path / filename).open("rb") as file:
                data = mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ)
            try:
                size = struct.unpack_from("<Q", data)[0]
                if size > min(100_000_000, len(data) - 8):
                    raise ValueError(f"invalid safetensors header length in {filename}")
                self.shards[filename] = data, json.loads(data[8:8 + size]), 8 + size
            except Exception:
                data.close()
                raise
        data, header, base = self.shards[filename]
        item = header[name]
        dtype = np.dtype(DTYPES[item["dtype"]])
        shape = item["shape"]
        lo, hi = item["data_offsets"]
        size = hi - lo
        if lo < 0 or size != np.prod(shape, dtype=np.int64) * dtype.itemsize or base + hi > len(data):
            raise ValueError(f"invalid safetensors payload for {name}")
        raw = np.frombuffer(data, dtype=dtype, count=size // dtype.itemsize, offset=base + lo).reshape(shape)
        if item["dtype"] == "BF16":
            return (raw.astype(np.uint32) << 16).view(np.float32)
        if item["dtype"] in ("F8_E4M3", "F8_E4M3FN"):
            value = FP8[raw]
            del raw
            if not scale or value.ndim != 2:
                raise ValueError(f"unsupported unscaled FP8 tensor {name}")
            scales = self.tensor(name + "_scale_inv", scale=False)
            rows, cols = value.shape
            if scales.shape != ((rows + 127) // 128, (cols + 127) // 128):
                raise ValueError(f"unexpected FP8 block scales for {name}")
            for r in range(scales.shape[0]):
                value[r * 128:(r + 1) * 128] *= np.repeat(scales[r], 128)[:cols]
            return value
        return raw.astype(np.float32, copy=True)

    @functools.lru_cache(maxsize=1)
    def kv_b(self, name):
        w = self.tensor(name)
        if w.shape != (HEADS * (NOPE + VALUE), LATENT):
            raise ValueError(f"unexpected MLA shape for {name}")
        return w.reshape(HEADS, NOPE + VALUE, LATENT)

    def get(self, spec):
        if spec.transform == "conv":
            arr = np.stack([self.tensor(x).reshape(KDA, 4) for x in spec.source])
        elif spec.transform == "mla-k":
            arr = self.kv_b(spec.source[0])[:, :NOPE].transpose(0, 2, 1)
        elif spec.transform == "mla-v":
            arr = self.kv_b(spec.source[0])[:, NOPE:]
        else:
            arr = self.tensor(spec.source[0])
            if spec.rows > 1 and arr.shape != (spec.rows, spec.cols):
                raise ValueError(f"unexpected shape for {spec.source[0]}: {arr.shape}")
        return arr.reshape(spec.matrices, spec.rows, spec.cols)


def gptq(weight, bits, inverse_cholesky, mse_clip=False):
    """Quantize with GPTQ error feedback; R is the upper Cholesky factor of H^-1."""
    out, width = weight.shape
    if inverse_cholesky.shape != (width, width) or not np.isfinite(inverse_cholesky).all() or \
            np.any(np.diag(inverse_cholesky) <= 0):
        raise ValueError("invalid inverse Hessian Cholesky factor")
    if not np.isfinite(weight).all():
        raise ValueError("non-finite GPTQ source")
    w = weight.copy()
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    groups = (width + GROUP - 1) // GROUP
    codes = np.zeros((out, groups * GROUP), dtype=np.int8)
    scales = np.zeros((out, groups), dtype=np.float32)
    alphas = (np.linspace(0.15, 0.95, 12, dtype=np.float32) if bits == 2 else
              np.linspace(0.60, 1.00, 9, dtype=np.float32)) if mse_clip else None
    for group in range(groups):
        begin, end = group * GROUP, min((group + 1) * GROUP, width)
        block = w[:, begin:end]
        max_scale = np.maximum(np.minimum(block.min(axis=1), 0) / qmin,
                               np.maximum(block.max(axis=1), 0) / qmax)
        if alphas is not None:
            best_err = np.full(out, np.inf, dtype=np.float32)
            best_scale = max_scale.copy()
            for a in alphas:
                sc = max_scale * a
                safe_sc = np.where(sc > 0, sc, np.float32(1))
                q = np.clip(np.rint(block / safe_sc[:, None]), qmin, qmax)
                err = np.sum((block - q * sc[:, None]) ** 2, axis=1)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_scale = np.where(better, sc, best_scale)
            scale = best_scale
        else:
            scale = max_scale
        scales[:, group] = scale
        safe = np.where(scale > 0, scale, np.float32(1))
        errors = np.zeros_like(block)
        for k in range(begin, end):
            code = np.clip(np.rint(w[:, k] / safe), qmin, qmax)
            codes[:, k] = code
            error = (w[:, k] - code * scale) / inverse_cholesky[k, k]
            errors[:, k - begin] = error
            w[:, k + 1:end] -= error[:, None] * inverse_cholesky[k, k + 1:end]
        w[:, end:] -= errors @ inverse_cholesky[begin:end, end:]
    if not np.isfinite(w).all():
        raise ValueError("non-finite weight after GPTQ correction")
    return codes, scales


def pack_matrix(w, bits, inverse_cholesky=None, mse_clip=False):
    rows, cols = w.shape
    tiles = (rows + TILE - 1) // TILE
    groups = (cols + GROUP - 1) // GROUP
    per_word = 32 // bits
    if inverse_cholesky is None:
        padded = np.zeros((tiles * TILE, groups, GROUP), dtype=np.float32)
        padded.reshape(tiles * TILE, groups * GROUP)[:rows, :cols] = w
        if not np.isfinite(w).all():
            raise ValueError("non-finite source weights")
        qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
        scales = np.maximum(np.minimum(padded.min(axis=-1), 0) / qmin,
                            np.maximum(padded.max(axis=-1), 0) / qmax)
        scaled = padded / np.where(scales > 0, scales, np.float32(1))[:, :, None]
        codes = np.clip(np.copysign(np.floor(np.abs(scaled) + 0.5), scaled), qmin, qmax).astype(np.int8)
    else:
        q, s = gptq(w, bits, inverse_cholesky, mse_clip=mse_clip)
        codes = np.zeros((tiles * TILE, groups, GROUP), dtype=np.int8)
        codes[:rows] = q.reshape(rows, groups, GROUP)
        scales = np.zeros((tiles * TILE, groups), dtype=np.float32)
        scales[:rows] = s
    shape = (tiles, TILE, groups, GROUP // per_word, per_word)
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    words = np.bitwise_or.reduce((codes.reshape(shape).astype(np.uint32) & mask) << shifts, axis=-1)
    payload = np.empty((tiles, groups, 1 + GROUP // per_word, TILE), dtype="<u4")
    payload[:, :, 0, :] = scales.astype("<f4", copy=False).view("<u4").reshape(tiles, TILE, groups).transpose(0, 2, 1)
    payload[:, :, 1:, :] = words.transpose(0, 2, 3, 1)
    return payload


def byte_count(s):
    if not s.bits:
        return s.matrices * s.rows * s.cols * 4
    return s.matrices * ((s.rows + TILE - 1) // TILE) * ((s.cols + GROUP - 1) // GROUP) * \
        (1 + GROUP * s.bits // 32) * TILE * 4


class Writer:
    def __init__(self, root, checksum=False):
        self.root = root
        root.mkdir(parents=True, exist_ok=True)
        if any(root.iterdir()):
            raise ValueError(f"output directory is not empty: {root}")
        self.file = (root / "weights.bin").open("xb")
        self.digest = hashlib.sha256() if checksum else None
        self.lines = ["LINGPACK 1\n"]
        self.alias = {}

    def offset(self):
        pad = -self.file.tell() % 64
        self.write_bytes(bytes(pad))
        return self.file.tell()

    def write_bytes(self, payload):
        if self.file.write(payload) != len(payload):
            raise OSError("short write to native Ling payload")
        if self.digest is not None:
            self.digest.update(payload)

    def add(self, s, offset):
        self.lines.append(f"{s.name} {s.bits} {s.matrices} {s.rows} {s.cols} {offset}\n")

    def write(self, s, values, factor=None, mse_clip=False):
        offset = self.offset()
        if not s.bits:
            if not np.isfinite(values).all():
                raise ValueError(f"non-finite fp32 tensor: {s.name}")
            self.write_bytes(values.astype("<f4", copy=False).tobytes())
        else:
            for payload in quantized_chunks(s, values, factor, mse_clip=mse_clip):
                self.write_bytes(payload)
        if self.file.tell() - offset != byte_count(s):
            raise RuntimeError(f"wrong generated payload size: {s.name}")
        self.add(s, offset)

    def write_payload(self, s, payload):
        if len(payload) != byte_count(s):
            raise RuntimeError(f"wrong generated payload size: {s.name}")
        offset = self.offset()
        self.write_bytes(payload)
        self.add(s, offset)

    def synthetic(self, s, entries=(), unit=False):
        if self.digest is not None:
            raise ValueError("streaming checksums do not support sparse fixture writes")
        key = s.bits, s.matrices, s.rows, s.cols, entries, unit
        if key not in self.alias:
            off = self.offset()
            if unit:
                self.file.write(np.ones(s.rows * s.cols, dtype="<f4").tobytes())
            tiles = {}
            for row, col, weight in entries:
                if s.bits:
                    index = row // TILE
                    if index not in tiles:
                        tiles[index] = np.zeros((TILE, s.cols), dtype=np.float32)
                    tiles[index][row % TILE, col] = weight
                else:
                    self.file.seek(off + (row * s.cols + col) * 4)
                    self.file.write(struct.pack("<f", weight))
            tile_count = (s.rows + TILE - 1) // TILE
            for index, tile in tiles.items():
                self.file.seek(off + index * byte_count(s) // (tile_count * s.matrices))
                self.file.write(pack_matrix(tile, s.bits).tobytes())
            self.file.seek(off + byte_count(s))
            self.alias[key] = off
        self.add(s, self.alias[key])

    def publish(self):
        self.file.truncate(self.file.tell())
        if self.digest is not None:
            self.file.flush()
            # Report asynchronous write failures before publishing the index.
            os.fsync(self.file.fileno())
        self.file.close()
        if self.digest is not None:
            (self.root / "weights.bin.sha256").write_text(f"{self.digest.hexdigest()}  weights.bin\n")
        with (self.root / "index.txt").open("x") as index:
            index.writelines(self.lines)


def fixture(root, writer, hot_bits, stateful=False):
    for s in specs(2, hot_bits, {(layer, e) for layer in range(2, LAYERS) for e in (0, 1)}):
        unit = s.bits == 0 and ("norm" in s.name)
        entries = ()
        if s.name == "emb":
            entries = ((1, 0, 1.0), (2, 0, -1.0))
        elif s.name == "head":
            entries = ((3, 0, 1.0),)
        elif s.name.endswith(".router"):
            # Opposite-sign tokens select disjoint experts, forcing >8
            # distinct jobs and reuse of the staging ring in one batch.
            entries = tuple((e, 0, 1.0) for e in range(8)) + tuple((e, 0, -1.0) for e in range(64, 72))
        if ".ff." in s.name or ".e." in s.name:
            entries = ((0, 0, 1.0 / (32 if s.name.endswith(".d") else 64)),)
        if stateful and ".attn." in s.name:
            projection = s.name.rsplit(".", 1)[-1]
            if projection in ("q", "k", "v", "kv"):
                entries = ((0, 0, 0.125),)
            elif projection in ("wk", "wv", "o"):
                entries = ((0, 0, 0.25),)
            elif projection == "conv":
                entries = tuple((i * KDA, t, v) for i in range(3) for t, v in ((0, 0.25), (3, 0.75)))
        writer.synthetic(s, entries=entries, unit=unit)
    writer.publish()
    (root / "hot.txt").write_text("".join(f"{layer} {e} {2-e}\n" for layer in range(2, LAYERS) for e in (0, 1)))


def load_hot(path, count):
    if path is None:
        return frozenset()
    groups = {}
    for line in path.read_text().splitlines():
        layer, expert, hits = map(int, line.split())
        if not (2 <= layer < LAYERS and 0 <= expert < EXPERTS and hits >= 0):
            raise ValueError("invalid hot profile row")
        groups.setdefault(layer, {})[expert] = hits
    return {(layer, expert) for layer, hits in groups.items()
            for expert in sorted(hits, key=lambda e: (-hits[e], e))[:count] if hits[expert] > 0}


def quantized_chunks(s, values, factor, mse_clip=False):
    for matrix in values:
        for start in range(0, s.rows, 1024):
            yield pack_matrix(matrix[start:start + 1024], s.bits, factor, mse_clip=mse_clip).tobytes()


@functools.lru_cache(maxsize=8)
def load_factor(path):
    return np.load(path, allow_pickle=False, mmap_mode="r")


_worker_checkpoint = None


def init_worker(path):
    global _worker_checkpoint
    _worker_checkpoint = Checkpoint(path)


def expert_payload(s, factor_path, mse_clip=False):
    # Workers mmap the source locally and return only the packed tensor,
    # rather than copying full dequantized weights between processes.
    factor = load_factor(factor_path) if factor_path is not None else None
    return b"".join(quantized_chunks(s, _worker_checkpoint.get(s), factor, mse_clip=mse_clip))


def convert(args):
    validate_config(args.checkpoint)
    hot = load_hot(args.hot_profile, args.hot_per_layer)
    writer = Writer(args.output, checksum=True)
    ckpt = Checkpoint(args.checkpoint)
    last_layer = ""
    calibrated = 0
    pool = None
    pending = deque()

    def flush_one():
        s, result = pending.popleft()
        writer.write_payload(s, result.result())

    try:
        if args.jobs > 1:
            pool = ProcessPoolExecutor(max_workers=args.jobs, initializer=init_worker, initargs=(args.checkpoint,))
        for s in specs(args.expert_bits, args.hot_bits, hot):
            layer = s.name.partition(".")[2].partition(".")[0] if s.name.startswith("l.") else s.name
            if last_layer != layer:
                print(f"packing {s.name} ...", flush=True)
                last_layer = layer
            factor_path = None
            is_expert = ".e." in s.name
            if is_expert and s.bits in (2, 4):
                if args.hessian_dir:
                    path = args.hessian_dir / (s.name + ".npy")
                    if not path.is_file():
                        layer_name, _, projection = s.name.partition(".e.")
                        path = args.hessian_dir / (f"{layer_name}.{projection.rsplit('.', 1)[-1]}.npy")
                    if path.is_file():
                        factor_path = path
                        calibrated += 1
                if factor_path is None and (args.require_gptq or (s.bits == 2 and not args.allow_uncalibrated_int2)):
                    raise ValueError(f"missing GPTQ factor for {s.name}")
            if pool is not None and is_expert:
                pending.append((s, pool.submit(expert_payload, s, factor_path, args.mse_clip)))
                if len(pending) >= 2 * args.jobs:
                    flush_one()
            else:
                while pending:
                    flush_one()
                factor = load_factor(factor_path) if factor_path is not None else None
                writer.write(s, ckpt.get(s), factor, mse_clip=args.mse_clip)
        while pending:
            flush_one()
        writer.publish()
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        ckpt.close()
        writer.file.close()
    print(f"wrote {len(writer.lines) - 1} tensors ({calibrated} with GPTQ error feedback) to {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, help="local original inclusionAI/Ling-3.2-air snapshot")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--synthetic", action="store_true", help="generate a full-shape sparse test pack, no weights needed")
    cli.add_argument("--stateful-fixture", action="store_true", help="enable recurrent KDA and MLA in the synthetic pack")
    cli.add_argument("--expert-bits", type=int, choices=[2, 4], default=4)
    cli.add_argument("--hot-bits", type=int, choices=[4, 8], default=4)
    cli.add_argument("--hot-profile", type=Path)
    cli.add_argument("--hot-per-layer", type=int, default=512)
    cli.add_argument("--hessian-dir", type=Path, help="precomputed inverse-Hessian upper Cholesky factors (.npy)")
    cli.add_argument("--require-gptq", action="store_true", help="fail if any int2/int4 expert lacks a factor")
    cli.add_argument("--mse-clip", action="store_true", help="search per-group MSE-optimal clipping scale in GPTQ")
    cli.add_argument("--allow-uncalibrated-int2", action="store_true")
    cli.add_argument("--jobs", type=int, default=1, help="parallel expert conversion workers; use one BLAS thread per worker")
    args = cli.parse_args()
    if args.synthetic == (args.checkpoint is not None):
        cli.error("choose either --synthetic or --checkpoint")
    if args.stateful_fixture and not args.synthetic:
        cli.error("--stateful-fixture requires --synthetic")
    if not 0 <= args.hot_per_layer <= EXPERTS:
        cli.error("--hot-per-layer must be in [0, 512]")
    if not 1 <= args.jobs <= 32:
        cli.error("--jobs must be in [1, 32]")
    if not args.synthetic and args.expert_bits == 2 and not (args.hessian_dir or args.allow_uncalibrated_int2):
        cli.error("int2 requires --hessian-dir or explicit --allow-uncalibrated-int2")
    try:
        if args.synthetic:
            fixture(args.output, Writer(args.output), args.hot_bits, args.stateful_fixture)
            print(f"wrote full-shape synthetic pack to {args.output}")
        else:
            convert(args)
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"ling_sycl_pack: {e}")


if __name__ == "__main__":
    main()
