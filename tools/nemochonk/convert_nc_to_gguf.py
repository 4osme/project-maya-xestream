#!/usr/bin/env python3
"""Streaming converter: Mistral NemoChonk-Nano safetensors -> Maya GGUF (Base MXFP4+Q8_0 or EXL3-RCO-INT8+Q8_0).

Usage:
  # 1) Base GGUF (MXFP4 routed experts + Q8_0 dense/attn/shared/head + BF16 embed, with MTP):
  python3 tools/nemochonk/convert_nc_to_gguf.py \
      --src /mnt/storage/NemoChonk-Nano/model \
      --out /mnt/storage/NemoChonk-Nano/gguf_base/NemoChonk-Nano-Base-MXFP4-Q8.gguf \
      --mode base

  # 2) Final EXL3-RCO-INT8 GGUF (EXL3-INT8 mul24 routed experts + Q8_0 dense/attn/shared/head + BF16 embed):
  python3 tools/nemochonk/convert_nc_to_gguf.py \
      --src /mnt/storage/NemoChonk-Nano/model \
      --out /mnt/storage/NemoChonk-Nano/NemoChonk-Nano-95B-A7B-EXL3-RCO-INT8.gguf \
      --mode exl3 --exl3-dir /mnt/storage/NemoChonk-Nano/exl3_layers
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import pathlib
import struct
import sys
import time
from typing import Callable

import numpy as np

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
ALIGN = 32

# GGUF KV value types
GV_UINT32 = 4
GV_INT32 = 5
GV_FLOAT32 = 6
GV_BOOL = 7
GV_STRING = 8
GV_ARRAY = 9

# GGML tensor type IDs
T_F32 = 0
T_F16 = 1
T_Q8_0 = 8
T_BF16 = 30
T_MXFP4 = 39
# Custom Maya NemoChonk EXL3-INT8 (mul24 = 0x00DCD12D) tensor type IDs
T_EXL3_K3 = 0x133
T_EXL3_K4 = 0x134
T_EXL3_K5 = 0x135
T_EXL3_K6 = 0x136
T_EXL3_K8 = 0x138

EXL3_K2_TO_TYPE = {
    3: T_EXL3_K3,
    4: T_EXL3_K4,
    5: T_EXL3_K5,
    6: T_EXL3_K6,
    8: T_EXL3_K8,
}


def bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, (chr(c) for c in cs)))


def build_tekken_gguf_vocab(tekken_path: pathlib.Path) -> tuple[list[str], list[str], list[int], dict]:
    t0 = time.perf_counter()
    with open(tekken_path, "r", encoding="utf-8") as f:
        tk = json.load(f)

    cfg = tk["config"]
    num_special = int(cfg["default_num_special_tokens"])
    vocab_size = int(cfg["default_vocab_size"])
    b2u = bytes_to_unicode()

    tokens = [""] * vocab_size
    token_types = [1] * vocab_size

    # 1. Special tokens: 0 .. num_special-1
    special_by_rank = {int(s["rank"]): s for s in tk["special_tokens"]}
    for r in range(num_special):
        if r in special_by_rank:
            tokens[r] = special_by_rank[r]["token_str"]
        else:
            tokens[r] = f"<SPECIAL_{r}>"
        token_types[r] = 3  # CONTROL

    # 2. Normal vocab tokens: num_special .. vocab_size-1
    # Build bytes -> rank map for BPE merge reconstruction
    raw_bytes_list: list[bytes] = [b""] * (vocab_size - num_special)
    bytes_to_rank: dict[bytes, int] = {}
    for entry in tk["vocab"]:
        r = int(entry["rank"])
        if r >= vocab_size - num_special:
            continue
        raw = base64.b64decode(entry["token_bytes"])
        raw_bytes_list[r] = raw
        bytes_to_rank[raw] = r
        tokens[num_special + r] = "".join(b2u[b] for b in raw)
        token_types[num_special + r] = 1  # NORMAL

    # 3. Reconstruct BPE merges in rank order (llama.cpp Tekken convention)
    merges: list[str] = []
    for r, raw in enumerate(raw_bytes_list):
        n = len(raw)
        if n < 2:
            continue
        best_pair = None
        best_score = (r, r)
        for split in range(1, n):
            ra = bytes_to_rank.get(raw[:split])
            if ra is None or ra >= r:
                continue
            rb = bytes_to_rank.get(raw[split:])
            if rb is None or rb >= r:
                continue
            # Prefer earliest merge (lowest max rank, then lowest left rank)
            sc = (max(ra, rb), min(ra, rb), ra)
            if best_pair is None or sc < best_score:
                best_score = sc
                best_pair = (ra, rb)
        if best_pair is not None:
            a_str = tokens[num_special + best_pair[0]]
            b_str = tokens[num_special + best_pair[1]]
            merges.append(f"{a_str} {b_str}")

    print(f"[tokenizer] Built Tekken vocab: {len(tokens)} tokens, {len(merges)} merges in {time.perf_counter()-t0:.2f}s", flush=True)
    return tokens, merges, token_types, cfg


def pattern_blocks(pattern: str):
    blocks = []
    for ch in pattern:
        if ch in "M*":
            blocks.append([ch, None])
        elif ch in "-E":
            blocks[-1][1] = ch
        else:
            raise ValueError(pattern)
    return blocks


def sublayer_to_block(pattern: str):
    out, b = [], -1
    for ch in pattern:
        if ch in "M*":
            b += 1
        out.append(b)
    return out


def reorder_updates(w: np.ndarray, heads: int, hh: int) -> np.ndarray:
    rows, cols = w.shape
    return np.ascontiguousarray(
        w.reshape(heads, hh, rows // (heads * hh), cols).transpose(1, 0, 2, 3).reshape(rows, cols)
    )


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32).view(np.uint32)
    # round-to-nearest-even
    rounding_bias = np.uint32(0x7FFF) + ((x >> np.uint32(16)) & np.uint32(1))
    bf16 = ((x + rounding_bias) >> np.uint32(16)).astype("<u2")
    return bf16.tobytes()


def f32_to_q8_0_bytes(arr: np.ndarray) -> bytes:
    x = np.ascontiguousarray(arr, dtype=np.float32)
    n_in = x.shape[-1]
    assert (n_in % 32) == 0, f"Q8_0 requires last dim divisible by 32, got {x.shape}"
    blocks = x.reshape(-1, 32)
    amax = np.max(np.abs(blocks), axis=1)
    d = (amax / 127.0).astype(np.float16)
    d_f32 = d.astype(np.float32)
    inv_d = np.where(d_f32 != 0.0, 1.0 / d_f32, 0.0)
    q = np.clip(np.rint(blocks * inv_d[:, None]), -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.view("<u2").view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def mxfp4_to_gguf_bytes(raw: np.ndarray, scale: np.ndarray) -> bytes:
    rows, half_k = raw.shape
    k = half_k * 2
    nb = k // 32
    assert scale.shape == (rows, nb), (raw.shape, scale.shape)
    codes = np.empty((rows, k), dtype=np.uint8)
    codes[:, 0::2] = raw & 0x0F
    codes[:, 1::2] = (raw >> 4) & 0x0F
    blocks = codes.reshape(rows, nb, 32)
    out = np.empty((rows, nb, 17), dtype=np.uint8)
    out[:, :, 0] = scale
    out[:, :, 1:] = (blocks[:, :, :16] & 0x0F) | ((blocks[:, :, 16:] & 0x0F) << 4)
    return out.tobytes()


class SafetensorsPool:
    def __init__(self, model_dir: pathlib.Path):
        self.model_dir = model_dir
        with open(model_dir / "consolidated.safetensors.index.json", "r", encoding="utf-8") as f:
            self.weight_map: dict[str, str] = json.load(f)["weight_map"]
        self._files = {}
        self._hdrs = {}
        self._bases = {}

    def _open(self, shard: str):
        if shard not in self._files:
            p = self.model_dir / shard
            f = open(p, "rb")
            hlen = struct.unpack("<Q", f.read(8))[0]
            hdr = json.loads(f.read(hlen))
            self._files[shard] = f
            self._hdrs[shard] = hdr
            self._bases[shard] = 8 + hlen
        return self._files[shard], self._hdrs[shard], self._bases[shard]

    def has(self, name: str) -> bool:
        return name in self.weight_map

    def meta(self, name: str) -> dict:
        _, hdr, _ = self._open(self.weight_map[name])
        return hdr[name]

    def read_raw(self, name: str) -> tuple[str, list[int], bytes]:
        f, hdr, base = self._open(self.weight_map[name])
        m = hdr[name]
        a, b = m["data_offsets"]
        f.seek(base + a)
        return m["dtype"], m["shape"], f.read(b - a)

    def read_f32(self, name: str) -> np.ndarray:
        dt, shape, raw = self.read_raw(name)
        if dt == "BF16":
            u = np.frombuffer(raw, dtype="<u2").astype(np.uint32) << 16
            return u.view("<f4").reshape(shape).copy()
        if dt == "F32":
            return np.frombuffer(raw, dtype="<f4").reshape(shape).copy()
        raise ValueError(f"Unsupported dtype {dt} for {name}")

    def read_u8(self, name: str) -> np.ndarray:
        dt, shape, raw = self.read_raw(name)
        assert dt == "U8", f"Expected U8 for {name}, got {dt}"
        return np.frombuffer(raw, dtype=np.uint8).reshape(shape).copy()

    def close(self):
        for f in self._files.values():
            f.close()
        self._files.clear()


def read_st_file(path: pathlib.Path) -> tuple[dict, int, object]:
    f = open(path, "rb")
    hlen = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hlen))
    return hdr, 8 + hlen, f


def encode_str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def encode_kv(key: str, vtype: int, val) -> bytes:
    out = bytearray(encode_str(key))
    out += struct.pack("<I", vtype)
    if vtype == GV_UINT32:
        out += struct.pack("<I", int(val))
    elif vtype == GV_INT32:
        out += struct.pack("<i", int(val))
    elif vtype == GV_FLOAT32:
        out += struct.pack("<f", float(val))
    elif vtype == GV_BOOL:
        out += struct.pack("<B", 1 if val else 0)
    elif vtype == GV_STRING:
        out += encode_str(val)
    elif vtype == GV_ARRAY:
        etype, arr = val
        out += struct.pack("<IQ", etype, len(arr))
        if etype == GV_INT32:
            out += np.asarray(arr, dtype="<i4").tobytes()
        elif etype == GV_STRING:
            for s in arr:
                out += encode_str(s)
        else:
            raise ValueError(f"Unsupported array etype {etype}")
    else:
        raise ValueError(f"Unsupported kv type {vtype}")
    return bytes(out)


def tensor_nbytes(ggml_type: int, ne: tuple[int, ...]) -> int:
    ne0 = ne[0]
    nrows = 1
    for d in ne[1:]:
        nrows *= d
    if ggml_type == T_F32:
        return ne0 * 4 * nrows
    if ggml_type in (T_F16, T_BF16):
        return ne0 * 2 * nrows
    if ggml_type == T_Q8_0:
        assert (ne0 % 32) == 0
        return (ne0 // 32) * 34 * nrows
    if ggml_type == T_MXFP4:
        assert (ne0 % 32) == 0
        return (ne0 // 32) * 17 * nrows
    if ggml_type in (T_EXL3_K3, T_EXL3_K4, T_EXL3_K5, T_EXL3_K6, T_EXL3_K8):
        k2 = ggml_type - 0x130
        assert (ne0 % 256) == 0
        return (ne0 // 256) * (16 * k2) * nrows
    raise ValueError(f"Unknown ggml_type {ggml_type}")


def pad_up(n: int, a: int = ALIGN) -> int:
    return (n + a - 1) // a * a


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", type=pathlib.Path, required=True)
    ap.add_argument("--out", type=pathlib.Path, required=True)
    ap.add_argument("--mode", choices=["base", "exl3"], required=True)
    ap.add_argument("--exl3-dir", type=pathlib.Path, default=None)
    ap.add_argument("--no-mtp", action="store_true")
    args = ap.parse_args()

    t_start = time.perf_counter()
    with open(args.src / "params.json", "r", encoding="utf-8") as f:
        params = json.load(f)

    H = int(params["dim"])
    V = int(params["vocab_size"])
    streams = int(params["residual"]["wide_residual"]["num_residuals"])
    max_forget = float(params["residual"]["wide_residual"]["retention"]["max_forget"])
    gdp = params["gdp"]
    hk, hv, dk, dv, hh, ck = (
        int(gdp["n_qk_heads"]), int(gdp["n_v_heads"]),
        int(gdp["qk_head_dim"]), int(gdp["v_head_dim"]),
        int(gdp["num_householder"]), int(gdp["conv_kernel_size"]),
    )
    moe = params["moe"]
    E = int(moe["num_experts"])
    L = int(moe["expert_latent_dim"])
    Fx = int(moe["expert_hidden_dim"])
    dsa = params["dsa"]
    pattern = params["hybrid_layer_pattern"]
    blocks = pattern_blocks(pattern)
    sub_blocks = sublayer_to_block(pattern)
    n_trunk = len(blocks)
    include_mtp = (not args.no_mtp) and ("mtp" in params and params["mtp"] is not None)

    pool = SafetensorsPool(args.src)

    def key(block: int, rest: str) -> str:
        for sub, b in enumerate(sub_blocks):
            if b == block and pool.has(f"layers.{sub}.{rest}"):
                return f"layers.{sub}.{rest}"
        raise KeyError((block, rest))

    # Build Tekken vocab
    tokens, merges, token_types, _ = build_tekken_gguf_vocab(args.src / "tekken.json")
    tpl_path = pathlib.Path(__file__).resolve().parent / "chat_template.jinja"
    chat_template = tpl_path.read_text(encoding="utf-8") if tpl_path.is_file() else ""

    # Prepare KV metadata
    ff_lens = [int(params["hidden_dim"]) if b[1] == "-" else 0 for b in blocks]
    kv_heads = [0 if b[0] == "M" else int(params["n_kv_heads"]) for b in blocks]
    exp_lens = [Fx if b[1] == "E" else 0 for b in blocks]
    if include_mtp:
        ff_lens.append(0 if params["mtp"]["is_moe"] else int(params["hidden_dim"]))
        kv_heads.append(int(params["n_kv_heads"]))
        exp_lens.append(Fx if params["mtp"]["is_moe"] else 0)

    model_name = "NemoChonk-Nano-95B-A7B-Uncensored-EXL3-RCO-INT8" if args.mode == "exl3" else "NemoChonk-Nano-95B-A7B-Uncensored-Base-MXFP4-Q8"
    kvs = [
        ("general.architecture", GV_STRING, "nemochonk"),
        ("general.name", GV_STRING, model_name),
        ("general.file_type", GV_UINT32, 38),
        ("general.quantization_version", GV_UINT32, 2),
        ("nemochonk.block_count", GV_UINT32, n_trunk + (1 if include_mtp else 0)),
    ]
    if include_mtp:
        kvs.append(("nemochonk.nextn_predict_layers", GV_UINT32, 1))
    kvs += [
        ("nemochonk.context_length", GV_UINT32, int(params["max_position_embeddings"])),
        ("nemochonk.embedding_length", GV_UINT32, H),
        ("nemochonk.feed_forward_length", GV_ARRAY, (GV_INT32, ff_lens)),
        ("nemochonk.attention.head_count", GV_UINT32, int(params["n_heads"])),
        ("nemochonk.attention.head_count_kv", GV_ARRAY, (GV_INT32, kv_heads)),
        ("nemochonk.rope.freq_base", GV_FLOAT32, float(params["rope_theta"])),
        ("nemochonk.attention.layer_norm_rms_epsilon", GV_FLOAT32, float(params["norm_eps"])),
        ("nemochonk.attention.key_length", GV_UINT32, int(params["head_dim"])),
        ("nemochonk.attention.value_length", GV_UINT32, int(params["head_dim"])),
        ("nemochonk.expert_count", GV_UINT32, E),
        ("nemochonk.expert_used_count", GV_UINT32, int(moe["num_experts_per_tok"])),
        ("nemochonk.expert_shared_count", GV_UINT32, int(moe["num_shared_experts"])),
        ("nemochonk.expert_feed_forward_length", GV_ARRAY, (GV_INT32, exp_lens)),
        ("nemochonk.expert_weights_scale", GV_FLOAT32, float(moe["routed_scale"])),
        ("nemochonk.expert_weights_norm", GV_BOOL, True),
        ("nemochonk.expert_gating_func", GV_UINT32, 2),
        ("nemochonk.moe_latent_size", GV_UINT32, L),
        ("nemochonk.attention.indexer.head_count", GV_UINT32, int(dsa["n_heads"])),
        ("nemochonk.attention.indexer.key_length", GV_UINT32, int(dsa["head_dim"])),
        ("nemochonk.attention.indexer.top_k", GV_UINT32, int(dsa["topk"])),
        ("nemochonk.attention.layer_norm_epsilon", GV_FLOAT32, float(dsa["norm_eps"])),
        ("nemochonk.ssm.conv_kernel", GV_UINT32, ck),
        ("nemochonk.ssm.group_count", GV_UINT32, hk),
        ("nemochonk.ssm.state_size", GV_UINT32, dk),
        ("nemochonk.ssm.time_step_rank", GV_UINT32, hv),
        ("nemochonk.ssm.inner_size", GV_UINT32, hv * dv),
        ("nemochonk.router_bias_space", GV_STRING, moe["router_bias_space"]),
        ("nemochonk.hyper_connection.count", GV_UINT32, streams),
        ("tokenizer.ggml.model", GV_STRING, "gpt2"),
        ("tokenizer.ggml.pre", GV_STRING, "tekken-num3"),
        ("tokenizer.ggml.tokens", GV_ARRAY, (GV_STRING, tokens)),
        ("tokenizer.ggml.merges", GV_ARRAY, (GV_STRING, merges)),
        ("tokenizer.ggml.token_type", GV_ARRAY, (GV_INT32, token_types)),
        ("tokenizer.ggml.bos_token_id", GV_UINT32, 1),
        ("tokenizer.ggml.eos_token_id", GV_UINT32, 2),
        ("tokenizer.ggml.unknown_token_id", GV_UINT32, 0),
        ("tokenizer.ggml.padding_token_id", GV_UINT32, 11),
        ("tokenizer.ggml.add_bos_token", GV_BOOL, True),
        ("tokenizer.ggml.add_eos_token", GV_BOOL, False),
        ("tokenizer.chat_template", GV_STRING, chat_template),
        ("nemochonk.vocab_size", GV_UINT32, V),
    ]

    # Build tensor plan: list of (name, ggml_type, ne_tuple, producer_fn)
    # producer_fn() -> bytes (or writes directly via chunked callback)
    plan: list[tuple[str, int, tuple[int, ...], Callable[[], bytes]]] = []

    def add_f32(name: str, shape_c: tuple[int, ...], fn: Callable[[], np.ndarray]):
        ne = tuple(reversed(shape_c))
        plan.append((name, T_F32, ne, lambda: np.ascontiguousarray(fn(), dtype="<f4").tobytes()))

    def add_bf16(name: str, shape_c: tuple[int, ...], fn: Callable[[], np.ndarray]):
        ne = tuple(reversed(shape_c))
        plan.append((name, T_BF16, ne, lambda: f32_to_bf16_bytes(fn())))

    def add_bf16_raw(name: str, src_name: str):
        m = pool.meta(src_name)
        ne = tuple(reversed(m["shape"]))
        if m["dtype"] == "BF16":
            plan.append((name, T_BF16, ne, lambda s=src_name: pool.read_raw(s)[2]))
        else:
            plan.append((name, T_BF16, ne, lambda s=src_name: f32_to_bf16_bytes(pool.read_f32(s))))

    def add_q8(name: str, shape_c: tuple[int, ...], fn: Callable[[], np.ndarray]):
        ne = tuple(reversed(shape_c))
        plan.append((name, T_Q8_0, ne, lambda: f32_to_q8_0_bytes(fn())))

    def add_q8_src(name: str, src_name: str):
        m = pool.meta(src_name)
        add_q8(name, tuple(m["shape"]), lambda s=src_name: pool.read_f32(s))

    def add_f32_src(name: str, src_name: str):
        m = pool.meta(src_name)
        add_f32(name, tuple(m["shape"]), lambda s=src_name: pool.read_f32(s))

    # Top-level tensors
    add_bf16_raw("token_embd.weight", "tok_embeddings.weight")
    add_q8_src("output.weight", "output.weight")
    add_f32_src("output_norm.weight", "norm.weight")
    add_f32("hc_head_read.weight", (streams,), lambda: (1.0 / (1.0 + np.exp(-pool.read_f32("wide_residual_readout.read_logit")))).astype(np.float32))

    def add_routed_experts(bi: int, p: str, lprefix: str):
        exl3_file = (args.exl3_dir / f"layer-{bi:02d}.exl3.safetensors") if args.exl3_dir else None
        if args.mode == "exl3" and exl3_file is not None and exl3_file.is_file():
            hdr, _, f_tmp = read_st_file(exl3_file)
            meta = hdr.get("__metadata__", {})
            k2_up = int(meta["k2_up"])
            k2_dn = int(meta["k2_dn"])
            f_tmp.close()

            def make_exl3_reader(fpath: pathlib.Path, key_name: str):
                def _read() -> bytes:
                    h, base, fh = read_st_file(fpath)
                    a, b = h[key_name]["data_offsets"]
                    fh.seek(base + a)
                    data = fh.read(b - a)
                    fh.close()
                    return data
                return _read

            plan.append((p + "ffn_up_exps.weight", EXL3_K2_TO_TYPE[k2_up], (L, Fx, E), make_exl3_reader(exl3_file, "up.trellis")))
            plan.append((p + "ffn_up_exps.su", T_F16, (L, E), make_exl3_reader(exl3_file, "up.su")))
            plan.append((p + "ffn_up_exps.svh", T_F16, (Fx, E), make_exl3_reader(exl3_file, "up.svh")))
            plan.append((p + "ffn_down_exps.weight", EXL3_K2_TO_TYPE[k2_dn], (Fx, L, E), make_exl3_reader(exl3_file, "dn.trellis")))
            plan.append((p + "ffn_down_exps.su", T_F16, (Fx, E), make_exl3_reader(exl3_file, "dn.su")))
            plan.append((p + "ffn_down_exps.svh", T_F16, (L, E), make_exl3_reader(exl3_file, "dn.svh")))
        else:
            if args.mode == "exl3" and bi < n_trunk:
                raise FileNotFoundError(f"Missing EXL3 layer file: {exl3_file}")

            def make_mxfp4_reader(lp: str, wname: str):
                def _read() -> bytes:
                    chunks = []
                    for e in range(E):
                        raw = pool.read_u8(f"{lp}experts.{e}.{wname}.weight")
                        sc = pool.read_u8(f"{lp}experts.{e}.{wname}.weight_scale")
                        chunks.append(mxfp4_to_gguf_bytes(raw, sc))
                    return b"".join(chunks)
                return _read

            plan.append((p + "ffn_up_exps.weight", T_MXFP4, (L, Fx, E), make_mxfp4_reader(lprefix, "w1")))
            plan.append((p + "ffn_down_exps.weight", T_MXFP4, (Fx, L, E), make_mxfp4_reader(lprefix, "w2")))

    # Trunk blocks 0..39
    for bi, (mix, ffn) in enumerate(blocks):
        p = f"blk.{bi}."
        add_f32_src(p + "attn_norm.weight", key(bi, "attention_norm.weight"))
        k_ar = key(bi, "attention_connection.reader.read_logit")
        k_aw = key(bi, "attention_connection.writer.write_logit")
        k_am = key(bi, "attention_connection.writer.discount.retention_logit")
        add_f32(p + "hc_attn_read.weight", (streams,), lambda s=k_ar: (1.0 / (1.0 + np.exp(-pool.read_f32(s)))).astype(np.float32))
        add_f32(p + "hc_attn_write.weight", (streams,), lambda s=k_aw: (2.0 / (1.0 + np.exp(-pool.read_f32(s)))).astype(np.float32))
        add_f32(p + "hc_attn_mix.weight", (streams, streams), lambda s=k_am: np.diag(1.0 - max_forget / (1.0 + np.exp(pool.read_f32(s)))).astype(np.float32))

        if mix == "M":
            k_q = key(bi, "attention.wq.weight")
            k_k = key(bi, "attention.wk.weight")
            k_v = key(bi, "attention.wv.weight")
            k_g = key(bi, "attention.wo_gate.weight")
            k_o = key(bi, "attention.wo.weight")
            add_q8_src(p + "attn_q.weight", k_q)
            mk = pool.meta(k_k)["shape"]
            mv = pool.meta(k_v)["shape"]
            add_q8(p + "attn_k.weight", tuple(mk), lambda s=k_k: reorder_updates(pool.read_f32(s), hk, hh))
            add_q8(p + "attn_v.weight", tuple(mv), lambda s=k_v: reorder_updates(pool.read_f32(s), hv, hh))
            add_q8_src(p + "attn_gate.weight", k_g)
            add_q8_src(p + "attn_output.weight", k_o)

            k_qc = key(bi, "attention.q_conv1d.weight")
            k_kc = key(bi, "attention.k_conv1d.weight")
            k_vc = key(bi, "attention.v_conv1d.weight")
            qcs = pool.meta(k_qc)["shape"]
            kcs = pool.meta(k_kc)["shape"]
            vcs = pool.meta(k_vc)["shape"]
            add_f32(
                p + "ssm_conv1d.weight",
                (qcs[0] + kcs[0] + vcs[0], qcs[1]),
                lambda sq=k_qc, sk=k_kc, sv=k_vc: np.concatenate([
                    pool.read_f32(sq),
                    reorder_updates(pool.read_f32(sk), hk, hh),
                    reorder_updates(pool.read_f32(sv), hv, hh),
                ], axis=0),
            )
            add_bf16_raw(p + "ssm_alpha.weight", key(bi, "attention.w_decay.weight"))
            k_b = key(bi, "attention.w_beta.weight")
            mb = pool.meta(k_b)["shape"]
            add_bf16(p + "ssm_beta.weight", tuple(mb), lambda s=k_b: reorder_updates(pool.read_f32(s), hv, hh))
            k_a = key(bi, "attention.decay.A_log")
            add_f32(p + "ssm_a.weight", tuple(pool.meta(k_a)["shape"]), lambda s=k_a: (-np.exp(pool.read_f32(s).astype(np.float64))).astype(np.float32))
            add_f32_src(p + "ssm_dt.bias", key(bi, "attention.decay.dt_bias"))
            add_f32_src(p + "ssm_norm.weight", key(bi, "attention.o_norm.weight"))
        else:
            add_q8_src(p + "attn_q.weight", key(bi, "attention.wq.weight"))
            add_bf16_raw(p + "attn_k.weight", key(bi, "attention.wk.weight"))
            add_bf16_raw(p + "attn_v.weight", key(bi, "attention.wv.weight"))
            add_q8_src(p + "attn_output.weight", key(bi, "attention.wo.weight"))
            add_f32_src(p + "indexer.q_norm.weight", key(bi, "attention.indexer.q_input_norm.weight"))
            add_f32_src(p + "indexer.q_norm.bias", key(bi, "attention.indexer.q_input_norm.bias"))
            add_f32_src(p + "indexer.k_norm.weight", key(bi, "attention.indexer.k_norm.weight"))
            add_f32_src(p + "indexer.k_norm.bias", key(bi, "attention.indexer.k_norm.bias"))
            add_bf16_raw(p + "indexer.attn_q_b.weight", key(bi, "attention.indexer.wq_b.weight"))
            add_bf16_raw(p + "indexer.attn_k.weight", key(bi, "attention.indexer.wk.weight"))
            add_f32_src(p + "indexer.proj.weight", key(bi, "attention.indexer.weights_proj.weight"))

        if ffn is not None:
            add_f32_src(p + "ffn_norm.weight", key(bi, "ffn_norm.weight"))
            k_fr = key(bi, "ffn_connection.reader.read_logit")
            k_fw = key(bi, "ffn_connection.writer.write_logit")
            k_fm = key(bi, "ffn_connection.writer.discount.retention_logit")
            add_f32(p + "hc_ffn_read.weight", (streams,), lambda s=k_fr: (1.0 / (1.0 + np.exp(-pool.read_f32(s)))).astype(np.float32))
            add_f32(p + "hc_ffn_write.weight", (streams,), lambda s=k_fw: (2.0 / (1.0 + np.exp(-pool.read_f32(s)))).astype(np.float32))
            add_f32(p + "hc_ffn_mix.weight", (streams, streams), lambda s=k_fm: np.diag(1.0 - max_forget / (1.0 + np.exp(pool.read_f32(s)))).astype(np.float32))

            if ffn == "-":
                add_q8_src(p + "ffn_up.weight", key(bi, "ffn.ffn.w1.weight"))
                add_q8_src(p + "ffn_down.weight", key(bi, "ffn.ffn.w2.weight"))
            else:
                sub = next(s for s, b in enumerate(sub_blocks) if b == bi and pool.has(f"layers.{s}.gate.weight"))
                lp = f"layers.{sub}."
                k_mr = key(bi, "shortcut_moe_reader.read_logit")
                add_f32(p + "hc_moe_read.weight", (streams,), lambda s=k_mr: (1.0 / (1.0 + np.exp(-pool.read_f32(s)))).astype(np.float32))
                add_f32_src(p + "ffn_pre_exp_norm.weight", key(bi, "shortcut_moe_pre_norm.weight"))
                add_f32_src(p + "ffn_gate_inp.weight", lp + "gate.weight")
                add_f32_src(p + "exp_probs_b.bias", lp + "router_biases")
                add_q8_src(p + "ffn_latent_down.weight", lp + "routed_expert_down_proj.weight")
                add_q8_src(p + "ffn_latent_up.weight", lp + "routed_expert_up_proj.weight")
                add_f32_src(p + "ffn_routed_norm.weight", lp + "routed_expert_norm.weight")
                add_q8_src(p + "ffn_up_shexp.weight", lp + "shared_experts.w1.weight")
                add_q8_src(p + "ffn_down_shexp.weight", lp + "shared_experts.w2.weight")
                add_routed_experts(bi, p, lp)

    # MTP block 40
    if include_mtp:
        p = f"blk.{n_trunk}."
        mp = "mtp_layers.0."
        add_f32_src(p + "nextn.enorm.weight", "mtp_norm_e.weight")
        add_f32_src(p + "nextn.hnorm.weight", "mtp_norm_h.weight")
        add_q8_src(p + "nextn.eh_proj.weight", "mtp_linear.weight")
        add_f32_src(p + "nextn.shared_head_norm.weight", "mtp_norm.weight")
        add_f32_src(p + "attn_norm.weight", mp + "attention_norm.weight")
        add_q8_src(p + "attn_q.weight", mp + "attention.wq.weight")
        add_bf16_raw(p + "attn_k.weight", mp + "attention.wk.weight")
        add_bf16_raw(p + "attn_v.weight", mp + "attention.wv.weight")
        add_q8_src(p + "attn_output.weight", mp + "attention.wo.weight")
        add_f32_src(p + "indexer.q_norm.weight", mp + "attention.indexer.q_input_norm.weight")
        add_f32_src(p + "indexer.q_norm.bias", mp + "attention.indexer.q_input_norm.bias")
        add_f32_src(p + "indexer.k_norm.weight", mp + "attention.indexer.k_norm.weight")
        add_f32_src(p + "indexer.k_norm.bias", mp + "attention.indexer.k_norm.bias")
        add_bf16_raw(p + "indexer.attn_q_b.weight", mp + "attention.indexer.wq_b.weight")
        add_bf16_raw(p + "indexer.attn_k.weight", mp + "attention.indexer.wk.weight")
        add_f32_src(p + "indexer.proj.weight", mp + "attention.indexer.weights_proj.weight")
        add_f32_src(p + "ffn_norm.weight", mp + "ffn_norm.weight")
        add_f32_src(p + "ffn_pre_exp_norm.weight", mp + "shortcut_moe_pre_norm.weight")
        add_f32_src(p + "ffn_gate_inp.weight", mp + "gate.weight")
        add_f32_src(p + "exp_probs_b.bias", mp + "router_biases")
        add_q8_src(p + "ffn_latent_down.weight", mp + "routed_expert_down_proj.weight")
        add_q8_src(p + "ffn_latent_up.weight", mp + "routed_expert_up_proj.weight")
        add_f32_src(p + "ffn_routed_norm.weight", mp + "routed_expert_norm.weight")
        add_q8_src(p + "ffn_up_shexp.weight", mp + "shared_experts.w1.weight")
        add_q8_src(p + "ffn_down_shexp.weight", mp + "shared_experts.w2.weight")
        add_routed_experts(n_trunk, p, mp)

    # Compute tensor offsets
    offsets = []
    running = 0
    for name, gtype, ne, _ in plan:
        nb = tensor_nbytes(gtype, ne)
        offsets.append((running, nb))
        running += pad_up(nb)

    print(f"[gguf] Writing {args.out} ({len(plan)} tensors, data={running/1e9:.2f} GB)...", flush=True)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = args.out.with_suffix(".gguf.tmp")
    with open(tmp_out, "wb", buffering=8 * 1024 * 1024) as wf:
        wf.write(GGUF_MAGIC)
        wf.write(struct.pack("<IQQ", GGUF_VERSION, len(plan), len(kvs)))
        for k, vt, v in kvs:
            wf.write(encode_kv(k, vt, v))
        for (name, gtype, ne, _), (off, _) in zip(plan, offsets):
            wf.write(encode_str(name))
            wf.write(struct.pack("<I", len(ne)))
            for d in ne:
                wf.write(struct.pack("<Q", d))
            wf.write(struct.pack("<IQ", gtype, off))
        pos = wf.tell()
        pad0 = pad_up(pos) - pos
        if pad0:
            wf.write(b"\x00" * pad0)
        data_start = wf.tell()

        for idx_t, ((name, gtype, ne, prod), (off, nb)) in enumerate(zip(plan, offsets)):
            cur = wf.tell() - data_start
            assert cur == off, f"Offset mismatch at {name}: {cur} != {off}"
            raw = prod()
            assert len(raw) == nb, f"Byte size mismatch at {name}: {len(raw)} != {nb}"
            wf.write(raw)
            rem = pad_up(nb) - nb
            if rem:
                wf.write(b"\x00" * rem)
            if (idx_t + 1) % 100 == 0 or name.endswith("ffn_down_exps.weight"):
                print(f"  [{idx_t+1:4d}/{len(plan)}] {name} ({nb/1e6:.1f} MB) elapsed={time.perf_counter()-t_start:.1f}s", flush=True)

    os.replace(tmp_out, args.out)
    pool.close()
    print(f"[gguf] DONE: {args.out} ({args.out.stat().st_size/1e9:.2f} GB) in {time.perf_counter()-t_start:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
