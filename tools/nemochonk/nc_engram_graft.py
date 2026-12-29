#!/usr/bin/env python3
"""
NemoSand-style cross-model DeepSeek-V4.1 Layer-1 Engram grafting for NemoChonk-Nano-95B-A7B.

Reads directly from:
  - Target: NemoChonk GGUF (`token_embd.weight` BF16 [262144, 3072] + Tekken tokenizer metadata)
  - Donor:  DeepSeek-V4.1-Flash-1214-OBLITERATED-EXL3-RCO-INT8:
              - `shared/model-non-routed.safetensors` (`embed.weight` BF16 [129280, 5120])
              - `engram/model-engram-01.safetensors` (`layers.1.engram.wkv.weight` F8_E4M3 + `.scale` F8_E8M0,
                                                      `layers.1.engram.embed.weight` U8 Q6_K)
              - `tokenizer.json` + DS4 `engram_meta.bin` (primes, offsets, mults, token_map)

Produces `nc_engram_graft.bin` (magic: `NCENG001`) containing:
  1. DeepSeek-V4.1 Layer-1 Engram hash metadata (primes[24], offs[24], mults[4], token_map[129280])
  2. Causal UTF-8 Suffix Bridge tables (NemoChonk Tekken token -> UTF-8 bytes, DS4 UTF-8 bytes -> token id)
  3. Shared-vocabulary Ridge-aligned (and optionally Layer-1 live-calibrated) Key & Value projections:
       W_K_graft [3072 x 6144, row-wise INT8 + f32 scale] (~18 MiB)
       W_V_graft [3072 x 6144, row-wise INT8 + f32 scale] (~18 MiB)
  4. Calibrated RMS scale factor matching NemoChonk Layer-1 residual stream.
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


def build_fp8_e4m3_lut() -> np.ndarray:
    """Exact FP8 E4M3FN lookup table (256 entries -> float32)."""
    lut = np.zeros(256, dtype=np.float32)
    for b in range(256):
        sign = -1.0 if (b & 0x80) else 1.0
        exp = (b >> 3) & 0x0F
        mant = b & 0x07
        if exp == 0:
            val = (mant / 8.0) * (2.0 ** -6)
        elif exp == 15 and mant == 7:
            val = 0.0  # NaN -> 0
        else:
            val = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
        lut[b] = sign * val
    return lut


def build_ue8m0_lut() -> np.ndarray:
    """UE8M0 scale lookup table: byte b -> bit_cast<float>(b << 23) = 2^(b - 127)."""
    u32 = (np.arange(256, dtype=np.uint32) << 23)
    f32 = u32.view(np.float32).copy()
    f32[0] = 0.0
    return f32


def bytes_to_unicode_inv() -> dict[str, int]:
    bs = list(range(0x21, 0x7F)) + list(range(0xA1, 0xAD)) + list(range(0xAE, 0x100))
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


def read_safetensors_tensor(path: str, key: str) -> tuple[np.ndarray, dict]:
    with open(path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
    return raw, info


def load_bf16_safetensors(path: str, key: str) -> np.ndarray:
    raw, info = read_safetensors_tensor(path, key)
    assert info["dtype"] == "BF16", f"expected BF16 for {key}, got {info['dtype']}"
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    return u32.view(np.float32).reshape(info["shape"]).copy()


def load_ds4_engram_wkv(engram_st_path: str) -> np.ndarray:
    """Load DS4.1 layers.1.engram.wkv (F8_E4M3 [25600, 6144] + F8_E8M0 [800, 192]) -> float32 [25600, 6144]."""
    raw_w, info_w = read_safetensors_tensor(engram_st_path, "layers.1.engram.wkv.weight")
    raw_s, info_s = read_safetensors_tensor(engram_st_path, "layers.1.engram.wkv.scale")
    rows, cols = info_w["shape"]
    s_rows, s_cols = info_s["shape"]
    br = rows // s_rows
    bc = cols // s_cols
    assert rows % s_rows == 0 and cols % s_cols == 0, f"shape mismatch {info_w['shape']} vs {info_s['shape']}"
    e4m3_lut = build_fp8_e4m3_lut()
    ue8m0_lut = build_ue8m0_lut()
    w_u8 = np.frombuffer(raw_w, dtype=np.uint8).reshape(s_rows, br, s_cols, bc)
    s_u8 = np.frombuffer(raw_s, dtype=np.uint8).reshape(s_rows, 1, s_cols, 1)
    # Process in row chunks to stay memory-efficient
    out = np.empty((rows, cols), dtype=np.float32)
    for r0 in range(0, s_rows, 64):
        r1 = min(s_rows, r0 + 64)
        blk_w = e4m3_lut[w_u8[r0:r1]]
        blk_s = ue8m0_lut[s_u8[r0:r1]]
        out[r0 * br : r1 * br, :] = (blk_w * blk_s).reshape((r1 - r0) * br, cols)
    return out


def dequant_q6_k_row(raw210: bytes) -> np.ndarray:
    """Dequantize 1 GGML Q6_K superblock (256 values, 210 bytes) -> float32."""
    b = np.frombuffer(raw210, dtype=np.uint8)
    d = float(np.frombuffer(raw210[208:210], dtype=np.float16)[0])
    sc = np.frombuffer(raw210[192:208], dtype=np.int8).astype(np.float32)
    y = np.empty(256, dtype=np.float32)
    for half in range(2):
        ql = b[half * 64 : (half + 1) * 64]
        qh = b[128 + half * 32 : 128 + (half + 1) * 32]
        s = sc[half * 8 : (half + 1) * 8]
        l = np.arange(32)
        is_idx = l // 16
        q0 = ((ql[:32] & 0x0F) | ((qh & 3) << 4)).astype(np.int32) - 32
        q1 = ((ql[32:] & 0x0F) | (((qh >> 2) & 3) << 4)).astype(np.int32) - 32
        q2 = ((ql[:32] >> 4) | (((qh >> 4) & 3) << 4)).astype(np.int32) - 32
        q3 = ((ql[32:] >> 4) | (((qh >> 6) & 3) << 4)).astype(np.int32) - 32
        base = half * 128
        y[base + 0 : base + 32] = d * s[is_idx] * q0
        y[base + 32 : base + 64] = d * s[is_idx + 2] * q1
        y[base + 64 : base + 96] = d * s[is_idx + 4] * q2
        y[base + 96 : base + 128] = d * s[is_idx + 6] * q3
    return y


def open_engram_q6k_table(engram_st_path: str):
    f = open(engram_st_path, "rb")
    hdr_len = struct.unpack("<Q", f.read(8))[0]
    hdr = json.loads(f.read(hdr_len))
    info = hdr["layers.1.engram.embed.weight"]
    data_off = 8 + hdr_len + info["data_offsets"][0]
    n_rows = info["shape"][0]
    assert info["shape"][1] == 210 and info["dtype"] == "U8"
    return f, data_off, n_rows


def load_nc_gguf_emb_and_vocab(gguf_path: str) -> tuple[np.ndarray, list[str], list[int]]:
    gf = GGUFFile(pathlib.Path(gguf_path))
    toks = gf.metadata["tokenizer.ggml.tokens"]
    ttypes = list(gf.metadata.get("tokenizer.ggml.token_type") or [1] * len(toks))
    u2b = bytes_to_unicode_inv()
    decoded: list[str] = []
    for i, s in enumerate(toks):
        if ttypes[i] != 1:
            decoded.append("")
            continue
        try:
            raw = bytes(u2b[ch] for ch in s)
            decoded.append(raw.decode("utf-8"))
        except Exception:
            decoded.append("")
    ti = next(t for t in gf.tensors if t.name == "token_embd.weight")
    assert ti.type_id == 30, f"expected BF16 (30) token_embd.weight, got {ti.type_id}"
    E_dim, V_dim = ti.shape[0], ti.shape[1]
    with open(gguf_path, "rb") as f:
        f.seek(gf.data_start + ti.offset)
        raw = f.read(E_dim * V_dim * 2)
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    emb = u32.view(np.float32).reshape(V_dim, E_dim).copy()
    return emb, decoded, ttypes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--nc-gguf",
        default="/models/NemoChonk-Nano-95B-A7B-EXL3-RCO-INT8/NemoChonk-Nano-95B-A7B-EXL3-RCO-INT8.gguf",
    )
    ap.add_argument(
        "--ds4-dir",
        default="/models/DeepSeek-V4.1-Flash-1214-OBLITERATED-EXL3-RCO-INT8",
    )
    ap.add_argument(
        "--ds4-meta",
        default="/mnt/storage/ds4.1-1214/quant/ds4.1-v31/engram_meta.bin",
    )
    ap.add_argument(
        "--out",
        default="/mnt/storage/NemoChonk-Nano/nc_engram_graft.bin",
    )
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--calib-l1-tokens", default="")
    ap.add_argument("--calib-l1-hidden", default="")
    args = ap.parse_args()

    t0 = time.time()
    print("[nc-graft] Loading NemoChonk GGUF embeddings + Tekken vocab...", flush=True)
    E_nc, nc_strs, nc_types = load_nc_gguf_emb_and_vocab(args.nc_gguf)
    nc_vocab, h_dim = E_nc.shape
    print(f"[nc-graft] NemoChonk emb: {E_nc.shape}, rms={np.sqrt(np.mean(E_nc**2)):.5f}", flush=True)

    print("[nc-graft] Loading DS4.1 tokenizer + BF16 embed.weight...", flush=True)
    tok_ds4 = Tokenizer.from_file(os.path.join(args.ds4_dir, "tokenizer.json"))
    ds4_vocab = tok_ds4.get_vocab_size()
    E_ds4 = load_bf16_safetensors(
        os.path.join(args.ds4_dir, "shared", "model-non-routed.safetensors"),
        "embed.weight",
    )
    d_rows, d_cols = E_ds4.shape
    print(f"[nc-graft] DS4 emb: {E_ds4.shape}, vocab={ds4_vocab}, rms={np.sqrt(np.mean(E_ds4**2)):.5f}", flush=True)

    nc_str2id: dict[str, int] = {}
    for tid, s in enumerate(nc_strs):
        if s and s not in nc_str2id:
            nc_str2id[s] = tid

    ds4_strs = [""] * ds4_vocab
    d_str2id: dict[str, int] = {}
    for tid in range(ds4_vocab):
        try:
            s = tok_ds4.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        ds4_strs[tid] = s
        if s and s not in d_str2id:
            d_str2id[s] = tid

    shared_pairs = []
    for s, nid in nc_str2id.items():
        if s in d_str2id and len(s) >= 2 and not s.startswith("<|") and "\ufffd" not in s:
            did = d_str2id[s]
            if did < d_rows:
                shared_pairs.append((nid, did))
    print(f"[nc-graft] Clean shared UTF-8 anchor tokens: {len(shared_pairs)}", flush=True)

    n_ids = np.array([p[0] for p in shared_pairs], dtype=np.int64)
    d_ids = np.array([p[1] for p in shared_pairs], dtype=np.int64)
    X = E_ds4[d_ids]  # [N, 5120]
    Y = E_nc[n_ids]   # [N, 3072]
    Xn = X / np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-8)
    Yn = Y / np.sqrt(np.mean(Y * Y, axis=1, keepdims=True) + 1e-8)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(shared_pairs))
    n_val = min(5000, len(shared_pairs) // 10)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    print(f"[nc-graft] Fitting Ridge P ({d_cols} -> {h_dim}) on {len(tr_idx)} anchors (val={n_val})...", flush=True)
    Xtr = Xn[tr_idx]
    Ytr = Yn[tr_idx]
    XtX = Xtr.T @ Xtr
    XtX.flat[:: d_cols + 1] += args.ridge_lambda * (len(tr_idx) / 1000.0)
    XtY = Xtr.T @ Ytr
    W = np.linalg.solve(XtX.astype(np.float64), XtY.astype(np.float64)).astype(np.float32)  # [5120, 3072]
    P = W.T  # [3072, 5120]

    Yval = Yn[val_idx]
    Yhat = Xn[val_idx] @ W
    r2 = float(1.0 - np.sum((Yval - Yhat) ** 2) / np.sum((Yval - np.mean(Yval, axis=0, keepdims=True)) ** 2))
    cos = np.sum(Yval * Yhat, axis=1) / (np.linalg.norm(Yval, axis=1) * np.linalg.norm(Yhat, axis=1) + 1e-8)
    print(
        f"[nc-graft] Held-out anchor validation: R^2={r2:.4f}, mean_cos={float(np.mean(cos)):.4f}, median_cos={float(np.median(cos)):.4f}",
        flush=True,
    )

    engram_st = os.path.join(args.ds4_dir, "engram", "model-engram-01.safetensors")
    print(f"[nc-graft] Loading DS4.1 layers.1.engram.wkv (FP8 E4M3+UE8M0) from {engram_st}...", flush=True)
    W_wkv = load_ds4_engram_wkv(engram_st)  # [25600, 6144] = [4*5120 K; 5120 V]
    W_K_donor = W_wkv[: 4 * d_cols].reshape(4, d_cols, 6144).mean(axis=0)  # [5120, 6144]
    W_V_donor = W_wkv[4 * d_cols :]  # [5120, 6144]

    meta_bytes = open(args.ds4_meta, "rb").read()
    pad_id = struct.unpack_from("<Q", meta_bytes, 32)[0]
    primes_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64))
    offs_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64 + 48 * 8))
    mults_l1 = list(struct.unpack_from("<4Q", meta_bytes, 64 + 96 * 8))
    token_map = np.frombuffer(meta_bytes, dtype=np.uint32, count=ds4_vocab, offset=896)

    # Self-verify FP8 wkv + Q6_K table decoding on a factual sentence
    test_text = "The capital of France is Paris, and the capital of Japan is Tokyo."
    t_ids = tok_ds4.encode(test_text, add_special_tokens=False).ids
    c_ids = [int(token_map[t]) for t in t_ids]
    ef, data_off, table_rows = open_engram_q6k_table(engram_st)
    e_vecs = []
    for p_idx in range(3, len(c_ids)):
        prods = [(c_ids[p_idx - s] * mults_l1[s]) & 0xFFFFFFFFFFFFFFFF for s in range(4)]
        rolling = prods[0]
        vec = np.empty(6144, dtype=np.float32)
        for n in range(1, 4):
            rolling ^= prods[n]
            r_s64 = rolling if rolling < (1 << 63) else rolling - (1 << 64)
            for h in range(8):
                c = (n - 1) * 8 + h
                rem = r_s64 - int(r_s64 / primes_l1[c]) * primes_l1[c]
                if rem < 0:
                    rem += primes_l1[c]
                row_id = rem + offs_l1[c]
                ef.seek(data_off + row_id * 210)
                vec[c * 256 : (c + 1) * 256] = dequant_q6_k_row(ef.read(210))
        e_vecs.append(vec)
    E_test = np.stack(e_vecs, axis=0)
    k_out = E_test @ W_K_donor.T
    v_out = E_test @ W_V_donor.T
    h_ref = E_ds4[t_ids[3:]]
    cos_k = float(np.mean(np.sum(k_out * h_ref, axis=1) / (np.linalg.norm(k_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8)))
    cos_v = float(np.mean(np.sum(v_out * h_ref, axis=1) / (np.linalg.norm(v_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8)))
    print(f"[nc-graft] Donor verify: k_rms={np.sqrt(np.mean(k_out**2)):.4f} v_rms={np.sqrt(np.mean(v_out**2)):.4f} cos(k,emb)={cos_k:.4f} cos(v,emb)={cos_v:.4f}", flush=True)

    W_K_graft = (P @ W_K_donor).astype(np.float32)  # [3072, 6144]
    W_V_graft = (P @ W_V_donor).astype(np.float32)  # [3072, 6144]

    h_l1_target_rms = float(np.sqrt(np.mean(E_nc ** 2)))
    if args.calib_l1_tokens and args.calib_l1_hidden and os.path.exists(args.calib_l1_hidden):
        print(f"[nc-graft] Running live Layer-1 manifold calibration from {args.calib_l1_hidden}...", flush=True)
        if args.calib_l1_tokens.endswith(".bin"):
            cal_ids = np.fromfile(args.calib_l1_tokens, dtype=np.int32).tolist()
        else:
            cal_ids = [int(x) for x in open(args.calib_l1_tokens).read().strip().split(",") if x.strip()]
        H_l1 = np.fromfile(args.calib_l1_hidden, dtype=np.float32).reshape(-1, h_dim)
        T_cal = min(len(cal_ids), H_l1.shape[0])
        cal_ids = cal_ids[:T_cal]
        H_l1 = H_l1[:T_cal]
        h_l1_target_rms = float(np.sqrt(np.mean(H_l1 * H_l1) + 1e-12))

        def fetch_engram_seq(seq_ids, shuffled=False):
            E_out = np.zeros((len(seq_ids), 6144), dtype=np.float32)
            for idx_t in range(len(seq_ids)):
                w_start = max(0, idx_t + 1 - 8)
                utf8 = "".join(nc_strs[tid] for tid in seq_ids[w_start : idx_t + 1] if tid < nc_vocab and nc_strs[tid])
                d_toks = tok_ds4.encode(utf8, add_special_tokens=False).ids
                c_toks = [int(token_map[t]) for t in d_toks if t < ds4_vocab]
                if len(c_toks) < 2:
                    continue
                last = len(c_toks) - 1
                prods = [((c_toks[last - s] if last >= s else int(pad_id)) * mults_l1[s]) & 0xFFFFFFFFFFFFFFFF for s in range(4)]
                rolling = prods[0]
                if shuffled:
                    rolling ^= 0x9E3779B97F4A7C15
                for n in range(1, 4):
                    rolling ^= prods[n]
                    r_s64 = rolling if rolling < (1 << 63) else rolling - (1 << 64)
                    for h in range(8):
                        c = (n - 1) * 8 + h
                        rem = r_s64 - int(r_s64 / primes_l1[c]) * primes_l1[c]
                        if rem < 0:
                            rem += primes_l1[c]
                        row_id = rem + offs_l1[c]
                        if row_id < table_rows:
                            ef.seek(data_off + row_id * 210)
                            E_out[idx_t, c * 256 : (c + 1) * 256] = dequant_q6_k_row(ef.read(210))
            return E_out

        E_real = fetch_engram_seq(cal_ids, shuffled=False)
        E_shuf = fetch_engram_seq(cal_ids, shuffled=True)
        valid = np.linalg.norm(E_real, axis=1) > 1e-6
        K_real = E_real[valid] @ W_K_donor.T
        K_shuf = E_shuf[valid] @ W_K_donor.T
        H_v = H_l1[valid]
        H_vn = H_v / (np.linalg.norm(H_v, axis=1, keepdims=True) + 1e-8)
        K_rn = K_real / (np.linalg.norm(K_real, axis=1, keepdims=True) + 1e-8)
        K_sn = K_shuf / (np.linalg.norm(K_shuf, axis=1, keepdims=True) + 1e-8)

        n_tr = int(K_rn.shape[0] * 0.8)
        G_tr = (K_rn[:n_tr] @ K_rn[:n_tr].T).astype(np.float64)
        G_tr.flat[:: n_tr + 1] += 25.0
        alpha_dual = np.linalg.solve(G_tr, H_vn[:n_tr].astype(np.float64))
        P_k = (alpha_dual.T @ K_rn[:n_tr].astype(np.float64)).astype(np.float32)

        kr_hat = K_rn[n_tr:] @ P_k.T
        ks_hat = K_sn[n_tr:] @ P_k.T
        hv = H_vn[n_tr:]
        cos_r = float(np.mean(np.sum(hv * kr_hat, axis=1) / (np.linalg.norm(kr_hat, axis=1) + 1e-8)))
        cos_s = float(np.mean(np.sum(hv * ks_hat, axis=1) / (np.linalg.norm(ks_hat, axis=1) + 1e-8)))
        gap = cos_r - cos_s
        print(f"[nc-graft] L1-val calib-Pk: real_cos={cos_r:.4f} shuf_cos={cos_s:.4f} gap={gap:+.4f}", flush=True)
        if gap > 0.01:
            W_K_graft = (P_k @ W_K_donor).astype(np.float32)
            r2 = max(r2, cos_r)

    ef.close()

    v_test = E_test @ W_V_graft.T
    v_rms_raw = float(np.sqrt(np.mean(v_test * v_test) + 1e-12))
    v_scale = (0.15 * h_l1_target_rms) / max(v_rms_raw, 1e-6)
    print(f"[nc-graft] Calibration: raw v_graft rms={v_rms_raw:.5f}, target H_l1 rms={h_l1_target_rms:.4f}, v_scale={v_scale:.5f}", flush=True)

    def quant_row_i8(M: np.ndarray):
        mx = np.max(np.abs(M), axis=1).astype(np.float32)
        sc = np.maximum(mx / 127.0, 1e-12).astype(np.float32)
        q = np.clip(np.rint(M / sc[:, None]), -127, 127).astype(np.int8)
        return sc, q

    wk_sc, wk_q = quant_row_i8(W_K_graft)
    wv_sc, wv_q = quant_row_i8(W_V_graft * v_scale)

    # Build Causal UTF-8 Suffix Bridge tables
    nc_offs = np.zeros(nc_vocab + 1, dtype=np.uint32)
    nc_blob = bytearray()
    for tid in range(nc_vocab):
        nc_offs[tid] = len(nc_blob)
        s = nc_strs[tid]
        if s:
            nc_blob.extend(s.encode("utf-8"))
    nc_offs[nc_vocab] = len(nc_blob)

    seen = set()
    uniq_ds4 = []
    for tid in range(ds4_vocab):
        s = ds4_strs[tid]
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

    out_path = pathlib.Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(b"NCENG001")
        f.write(
            struct.pack(
                "<8I2f",
                h_dim, 6144, ds4_vocab, nc_vocab,
                int(pad_id), len(uniq_ds4), len(nc_blob), len(ds4_blob),
                float(r2), float(v_scale),
            )
        )
        f.write(struct.pack("<24Q", *primes_l1))
        f.write(struct.pack("<24Q", *offs_l1))
        f.write(struct.pack("<4Q", *mults_l1))
        f.write(token_map.astype(np.uint32).tobytes())
        f.write(nc_offs.tobytes())
        f.write(nc_blob)
        f.write(ds4_offs.tobytes())
        f.write(ds4_ids.tobytes())
        f.write(ds4_blob)
        f.write(wk_sc.tobytes())
        f.write(wk_q.tobytes())
        f.write(wv_sc.tobytes())
        f.write(wv_q.tobytes())
        f.flush()
        os.fsync(f.fileno())

    sz_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[nc-graft] DONE in {time.time() - t0:.1f}s -> {out_path} ({sz_mb:.1f} MiB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
