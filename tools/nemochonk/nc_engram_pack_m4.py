#!/usr/bin/env python3
"""
Pack the official RNA4219/NemoSand M4-Sparse adapter bundle (`nemosand-m4-sparse-adapter-v0.1.0`)
into maya-nemochonk's `NCENG002` binary format (~42 MiB) for zero-copy SYCL Xe2 inference against
local `/models/DeepSeek-V4.1-Flash-1214-OBLITERATED-EXL3-RCO-INT8/engram/model-engram-01.safetensors`.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import struct
import sys
import time
import numpy as np
from tokenizers import Tokenizer

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))
from gguf_reader import GGUFFile  # noqa: E402
from nemochonk.nc_engram_graft import bytes_to_unicode_inv, dequant_q6_k_row, open_engram_q6k_table  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--adapter-dir",
        default="/mnt/storage/NemoChonk-Nano/nemosand-m4-sparse/nemosand-m4-sparse-adapter-v0.1.0",
    )
    ap.add_argument(
        "--nc-gguf",
        default="/models/NemoChonk-Nano-95B-A7B-EXL3-RCO-INT8/NemoChonk-Nano-95B-A7B-EXL3-RCO-INT8.gguf",
    )
    ap.add_argument(
        "--ds4-dir",
        default="/models/DeepSeek-V4.1-Flash-1214-OBLITERATED-EXL3-RCO-INT8",
    )
    ap.add_argument(
        "--out",
        default="/mnt/storage/NemoChonk-Nano/nemosand_m4_graft.bin",
    )
    args = ap.parse_args()
    t0 = time.time()

    meta = json.load(open(os.path.join(args.adapter_dir, "ds41_engram_meta.json"), encoding="utf-8"))
    primes_l1 = [int(x) for x in meta["head_vocab_sizes"][:24]]
    offs_l1 = [int(x) for x in meta["head_offsets"][:24]]
    mults_l1 = [int(x) for x in meta["layer_multipliers_u64"][:4]]
    pad_id = int(meta["engram_pad_mapped_id"])
    ds4_vocab = int(meta["token_map_size"])

    tm_raw = np.fromfile(os.path.join(args.adapter_dir, "ds41_token_map.bin"), dtype=np.int32)
    if tm_raw.size == ds4_vocab * 2:
        # int64 file
        tm_raw = np.fromfile(os.path.join(args.adapter_dir, "ds41_token_map.bin"), dtype=np.int64)
    assert tm_raw.size == ds4_vocab, f"unexpected token_map size {tm_raw.size} != {ds4_vocab}"
    token_map = tm_raw.astype(np.uint32)

    # Verify local Q6_K model-engram-01.safetensors rows against NemoSand's Q8_0 sample_row_verify!
    engram_st = os.path.join(args.ds4_dir, "engram", "model-engram-01.safetensors")
    ef, data_off, table_rows = open_engram_q6k_table(engram_st)
    print(f"[m4-pack] Local Q6_K table: {table_rows} rows (NemoSand L1 sum={sum(primes_l1)})", flush=True)
    for sv in meta.get("sample_row_verify", []):
        r = int(sv["row"])
        if r >= table_rows:
            continue
        ef.seek(data_off + r * 210)
        vec = dequant_q6_k_row(ef.read(210))
        ref4 = np.array(sv["first4"], dtype=np.float32)
        cos4 = float(np.dot(vec[:4], ref4) / (np.linalg.norm(vec[:4]) * np.linalg.norm(ref4) + 1e-8))
        print(
            f"[m4-pack] Row {r} verify: local_norm={float(np.linalg.norm(vec)):.3f} (ref {sv['norm']:.3f}), "
            f"first4={np.round(vec[:4], 4).tolist()} vs ref={np.round(ref4, 4).tolist()} (cos4={cos4:.5f})",
            flush=True,
        )
    ef.close()

    # Load M4-Sparse folded KV [4, 3072, 6144] FP16 and Gate [3, 3072] FP32
    h_dim = 3072
    e_dim = 6144
    kv_f16 = np.fromfile(os.path.join(args.adapter_dir, "adapter_m4mx_slot0_kv_f16.bin"), dtype=np.float16)
    kv_f16 = kv_f16.reshape(4, h_dim, e_dim)
    wg_f32 = np.fromfile(os.path.join(args.adapter_dir, "adapter_m4mx_slot0_gate_f32.bin"), dtype=np.float32)
    wg_f32 = wg_f32.reshape(3, h_dim)

    wk_s2 = kv_f16[2].astype(np.float32)  # [3072, 6144]
    wv_s2 = kv_f16[3].astype(np.float32)  # [3072, 6144]
    wg_s2 = wg_f32[2].astype(np.float32)  # [3072]
    print(
        f"[m4-pack] Loaded M4-Sparse: W_K rms={float(np.sqrt(np.mean(wk_s2**2))):.5f}, "
        f"W_V rms={float(np.sqrt(np.mean(wv_s2**2))):.5f}, "
        f"w_g mean={float(wg_s2.mean()):.4f} [min={float(wg_s2.min()):.3f}, max={float(wg_s2.max()):.3f}]",
        flush=True,
    )

    def quant_row_i8(M: np.ndarray):
        mx = np.max(np.abs(M), axis=1).astype(np.float32)
        sc = np.maximum(mx / 127.0, 1e-12).astype(np.float32)
        q = np.clip(np.rint(M / sc[:, None]), -127, 127).astype(np.int8)
        err = float(np.sqrt(np.mean((M - q.astype(np.float32) * sc[:, None]) ** 2)) / (np.sqrt(np.mean(M ** 2)) + 1e-12))
        return sc, q, err

    wk_sc, wk_q, wk_err = quant_row_i8(wk_s2)
    wv_sc, wv_q, wv_err = quant_row_i8(wv_s2)
    print(f"[m4-pack] Row-wise INT8 quant rel_rmse: W_K={wk_err:.5f}, W_V={wv_err:.5f}", flush=True)

    # Load NemoChonk Tekken vocab & DS4.1 tokenizer for Causal UTF-8 Suffix Bridge
    gf = GGUFFile(pathlib.Path(args.nc_gguf))
    toks = gf.metadata["tokenizer.ggml.tokens"]
    ttypes = list(gf.metadata.get("tokenizer.ggml.token_type") or [1] * len(toks))
    nc_vocab = len(toks)
    u2b = bytes_to_unicode_inv()
    nc_offs = np.zeros(nc_vocab + 1, dtype=np.uint32)
    nc_blob = bytearray()
    for i, s in enumerate(toks):
        nc_offs[i] = len(nc_blob)
        if ttypes[i] != 1:
            continue
        try:
            raw = bytes(u2b[ch] for ch in s)
            # Keep raw UTF-8 bytes (even partial multibyte pieces!) so multi-token UTF-8 characters reassemble!
            nc_blob.extend(raw)
        except Exception:
            pass
    nc_offs[nc_vocab] = len(nc_blob)

    tok_ds4 = Tokenizer.from_file(os.path.join(args.ds4_dir, "tokenizer.json"))
    seen = set()
    uniq_ds4 = []
    for tid in range(ds4_vocab):
        try:
            s = tok_ds4.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        if s and not s.startswith("<|") and "\ufffd" not in s:
            b = s.encode("utf-8")
            if 1 <= len(b) <= 64 and b not in seen:
                seen.add(b)
                uniq_ds4.append((b, tid))
    ds4_offs = np.zeros(len(uniq_ds4) + 1, dtype=np.uint32)
    ds4_ids = np.zeros(len(uniq_ds4), dtype=np.uint32)
    ds4_blob = bytearray()
    for i, (b, tid) in enumerate(uniq_ds4):
        ds4_offs[i] = len(ds4_blob)
        ds4_ids[i] = tid
        ds4_blob.extend(b)
    ds4_offs[len(uniq_ds4)] = len(ds4_blob)

    smask = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"NCENG002")
        f.write(
            struct.pack(
                "<8I2f",
                h_dim, e_dim, ds4_vocab, nc_vocab,
                pad_id, len(uniq_ds4), len(nc_blob), len(ds4_blob),
                0.9629, 1.0,
            )
        )
        f.write(struct.pack("<24Q", *primes_l1))
        f.write(struct.pack("<24Q", *offs_l1))
        f.write(struct.pack("<4Q", *mults_l1))
        f.write(token_map.tobytes())
        f.write(nc_offs.tobytes())
        f.write(nc_blob)
        f.write(ds4_offs.tobytes())
        f.write(ds4_ids.tobytes())
        f.write(ds4_blob)
        f.write(wk_sc.tobytes())
        f.write(wk_q.tobytes())
        f.write(wv_sc.tobytes())
        f.write(wv_q.tobytes())
        f.write(wg_s2.tobytes())
        f.write(smask.tobytes())
        f.flush()
        os.fsync(f.fileno())

    print(f"[m4-pack] DONE in {time.time() - t0:.1f}s -> {out_path} ({out_path.stat().st_size / (1024*1024):.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
