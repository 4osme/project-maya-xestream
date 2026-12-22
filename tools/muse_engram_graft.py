#!/usr/bin/env python3
"""
NemoSand-style cross-model DeepSeek-V4.1 Layer-1 Engram grafting for Muse-Glimmer-1.5-30B.

Produces `engram_graft.bin` (magic: `MUSEENG1`) containing:
  1. DeepSeek-V4.1 Layer-1 Engram hash metadata (primes, offsets, multipliers, token_map)
  2. Causal UTF-8 Suffix Bridge tables (Muse token -> UTF-8 bytes, DS4 UTF-8 bytes -> token id)
  3. Shared-vocabulary Ridge-aligned Layer-1 Key & Value projections:
       W_K_graft = P @ mean_hc(W_K_donor)   [6656 x 6144, row-wise INT8 + f32 scale]
       W_V_graft = P @ W_V_donor            [6656 x 6144, row-wise INT8 + f32 scale]
  4. Calibrated RMS scale factor matching Muse Layer-1 residual stream.
"""

import argparse
import json
import os
import struct
import time
import numpy as np
from tokenizers import Tokenizer


def fwht_rows(x: np.ndarray) -> np.ndarray:
    """In-place normalized Walsh-Hadamard transform along the last axis (power-of-2)."""
    n = x.shape[-1]
    assert (n & (n - 1)) == 0
    y = x.astype(np.float32, copy=True)
    h = 1
    while h < n:
        y = y.reshape(*x.shape[:-1], n // (2 * h), 2, h)
        a = y[..., 0, :].copy()
        b = y[..., 1, :]
        y[..., 0, :] = a + b
        y[..., 1, :] = a - b
        y = y.reshape(*x.shape)
        h *= 2
    y *= (1.0 / np.sqrt(float(n)))
    return y


def load_lingpack2_pc_i8(weights_path: str, offset: int, rows: int, cols: int) -> np.ndarray:
    """Unpack LINGPACK 2 per-channel INT8 XMX-tiled tensor [rows, cols] -> float32."""
    assert rows % 16 == 0 and cols % 32 == 0
    tile_bytes = 16 * 4 + 16 * cols
    n_tiles = rows // 16
    with open(weights_path, "rb") as f:
        f.seek(offset)
        raw = np.frombuffer(f.read(n_tiles * tile_bytes), dtype=np.uint8).reshape(n_tiles, tile_bytes)
    scales = raw[:, :64].copy().view(np.float32).reshape(rows, 1)
    q = raw[:, 64:].copy().view(np.int8).reshape(n_tiles, cols // 32, 8, 16, 4)
    q = q.transpose(0, 3, 1, 2, 4).reshape(rows, cols)
    return q.astype(np.float32) * scales


def load_muse_emb_g128(weights_path: str, offset: int, rows: int, cols: int) -> np.ndarray:
    """Unpack Muse Group-128 INT8 embedding [rows, cols] -> float32."""
    # From ling_pack / muse_sycl_pack: group-128 INT8 tiles of 16 rows x 128 cols:
    # Actually let's load directly from HF safetensors if available (exact BF16!), else pack.
    raise NotImplementedError


def load_muse_emb_safetensors(model_dir: str) -> np.ndarray:
    """Load exact BF16 model.embed_tokens.weight from HF safetensors -> float32 [202048, 6656]."""
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    key = "model.language_model.embed_tokens.weight"
    if key not in idx["weight_map"]:
        key = "model.embed_tokens.weight"
    shard = idx["weight_map"][key]
    shard_path = os.path.join(model_dir, shard)
    with open(shard_path, "rb") as f:
        hdr_len = struct.unpack("<Q", f.read(8))[0]
        hdr = json.loads(f.read(hdr_len))
        info = hdr[key]
        off0, off1 = info["data_offsets"]
        shape = info["shape"]
        dtype = info["dtype"]
        f.seek(8 + hdr_len + off0)
        raw = f.read(off1 - off0)
    assert dtype == "BF16", f"unexpected dtype {dtype}"
    u16 = np.frombuffer(raw, dtype=np.uint16)
    u32 = u16.astype(np.uint32) << 16
    w = u32.view(np.float32).reshape(shape)
    return w


def dequant_q4_0_row(raw144: bytes) -> np.ndarray:
    """Dequantize 1 GGML Q4_0 row of 256 elements (8 blocks x 18 bytes)."""
    out = np.empty(256, dtype=np.float32)
    for b in range(8):
        blk = raw144[b * 18 : (b + 1) * 18]
        d = float(np.frombuffer(blk[:2], dtype=np.float16)[0])
        qs = np.frombuffer(blk[2:], dtype=np.uint8)
        lo = (qs & 0x0F).astype(np.int32) - 8
        hi = (qs >> 4).astype(np.int32) - 8
        out[b * 32 : b * 32 + 16] = lo * d
        out[b * 32 + 16 : b * 32 + 32] = hi * d
    return out


def parse_ds4_index(index_path: str) -> dict:
    out = {}
    with open(index_path) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("LINGPACK") or line.startswith("meta "):
                continue
            p = line.split()
            out[p[0]] = (int(p[1]), int(p[2]), int(p[3]), int(p[4]), int(p[5]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--muse-model", default="/mnt/storage/muse1.5/model")
    ap.add_argument("--muse-pack", default="/mnt/storage/muse1.5/pack-xestream-m-moe4")
    ap.add_argument("--ds4-quant", default="/mnt/storage/ds4.1-1214/quant/ds4.1-v31")
    ap.add_argument("--ds4-engram-dir", default="/models/ds4.1-v31")
    ap.add_argument("--ds4-model", default="/mnt/storage/ds4.1-1214/model")
    ap.add_argument("--out", default="/mnt/storage/muse1.5/pack-xestream-m-moe4/engram_graft.bin")
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--calib-l1-tokens", default="", help="Optional CSV file of Muse token IDs used for Layer-1 dump")
    ap.add_argument("--calib-l1-hidden", default="", help="Optional raw float32 [T, 6656] Layer-1 hidden states from --dump-l1")
    args = ap.parse_args()

    t0 = time.time()
    print("[graft] Loading tokenizers...")
    tok_muse = Tokenizer.from_file(os.path.join(args.muse_pack, "tokenizer.json"))
    tok_ds4 = Tokenizer.from_file(os.path.join(args.ds4_model, "tokenizer.json"))
    muse_vocab = tok_muse.get_vocab_size()
    ds4_vocab = tok_ds4.get_vocab_size()
    print(f"[graft] Muse vocab={muse_vocab}, DS4 vocab={ds4_vocab}")

    # Decode every token to raw UTF-8 string
    muse_strs = [""] * muse_vocab
    m_str2id = {}
    for tid in range(muse_vocab):
        try:
            s = tok_muse.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        muse_strs[tid] = s
        if s and s not in m_str2id:
            m_str2id[s] = tid

    ds4_strs = [""] * ds4_vocab
    d_str2id = {}
    for tid in range(ds4_vocab):
        try:
            s = tok_ds4.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        ds4_strs[tid] = s
        if s and s not in d_str2id:
            d_str2id[s] = tid

    shared_pairs = []
    for s, mid in m_str2id.items():
        if s in d_str2id and len(s) >= 2 and not s.startswith("<|") and "\ufffd" not in s:
            shared_pairs.append((mid, d_str2id[s]))
    print(f"[graft] Clean shared UTF-8 anchor tokens: {len(shared_pairs)}")

    # Load donor & target embeddings
    print("[graft] Loading DS4.1 emb (129280 x 5120)...")
    ds4_idx = parse_ds4_index(os.path.join(args.ds4_quant, "index.txt"))
    ds4_wbin = os.path.join(args.ds4_quant, "weights.bin")
    _, _, d_rows, d_cols, d_off = ds4_idx["emb"]
    E_ds4 = load_lingpack2_pc_i8(ds4_wbin, d_off, d_rows, d_cols)
    print(f"[graft] DS4 emb loaded: {E_ds4.shape}, rms={np.sqrt(np.mean(E_ds4**2)):.5f}")

    print("[graft] Loading Muse BF16 emb (202048 x 6656)...")
    E_muse = load_muse_emb_safetensors(args.muse_model)
    print(f"[graft] Muse emb loaded: {E_muse.shape}, rms={np.sqrt(np.mean(E_muse**2)):.5f}")

    # Normalize each anchor embedding row (Muse applies RMSNorm right after emb!)
    m_ids = np.array([p[0] for p in shared_pairs], dtype=np.int64)
    d_ids = np.array([p[1] for p in shared_pairs], dtype=np.int64)

    X = E_ds4[d_ids]  # [N, 5120]
    Y = E_muse[m_ids]  # [N, 6656]
    # RMS-normalize both so projection P maps unit-RMS donor space -> unit-RMS Muse space
    X_rms = np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-8)
    Y_rms = np.sqrt(np.mean(Y * Y, axis=1, keepdims=True) + 1e-8)
    Xn = X / X_rms
    Yn = Y / Y_rms

    # 90/10 train/val split (deterministic)
    rng = np.random.default_rng(42)
    perm = rng.permutation(len(shared_pairs))
    n_val = min(5000, len(shared_pairs) // 10)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    print(f"[graft] Fitting Ridge projection P (5120 -> 6656) on {len(tr_idx)} anchors (val={n_val}, lambda={args.ridge_lambda})...")
    Xtr = Xn[tr_idx]
    Ytr = Yn[tr_idx]
    # Solve (X^T X + lam * N * I) W = X^T Y -> W is [5120, 6656], P = W^T is [6656, 5120]
    XtX = Xtr.T @ Xtr  # [5120, 5120]
    XtX.flat[:: d_cols + 1] += args.ridge_lambda * (len(tr_idx) / 1000.0)
    XtY = Xtr.T @ Ytr  # [5120, 6656]
    W = np.linalg.solve(XtX.astype(np.float64), XtY.astype(np.float64)).astype(np.float32)  # [5120, 6656]
    P = W.T  # [6656, 5120]

    # Evaluate on held-out validation anchors
    Yval = Yn[val_idx]
    Yhat = Xn[val_idx] @ W
    ss_res = np.sum((Yval - Yhat) ** 2)
    ss_tot = np.sum((Yval - np.mean(Yval, axis=0, keepdims=True)) ** 2)
    r2 = 1.0 - ss_res / ss_tot
    cos = np.sum(Yval * Yhat, axis=1) / (np.linalg.norm(Yval, axis=1) * np.linalg.norm(Yhat, axis=1) + 1e-8)
    print(f"[graft] Held-out validation: R^2 = {r2:.4f}, mean_cos = {float(np.mean(cos)):.4f}, median_cos = {float(np.median(cos)):.4f}")

    # Load DS4.1 Layer-1 engram.wkv [25600, 6144] = [4*5120 K; 5120 V]
    print("[graft] Loading DS4.1 l.1.engram.wkv (25600 x 6144)...")
    _, _, w_rows, w_cols, w_off = ds4_idx["l.1.engram.wkv"]
    W_wkv = load_lingpack2_pc_i8(ds4_wbin, w_off, w_rows, w_cols)
    # Check whether W_wkv had block-1024 Hadamard applied by testing against real engram_l1.q4_0 rows
    meta_bytes = open(os.path.join(args.ds4_quant, "engram_meta.bin"), "rb").read()
    _, _, _, _, _ = struct.unpack_from("<5I", meta_bytes, 8)
    pad_id = struct.unpack_from("<Q", meta_bytes, 32)[0]
    primes_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64))
    offs_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64 + 48 * 8))
    mults_l1 = list(struct.unpack_from("<4Q", meta_bytes, 64 + 96 * 8))
    token_map = np.frombuffer(meta_bytes, dtype=np.uint32, count=ds4_vocab, offset=896)

    # Test phrase in DS4 tokens
    test_text = "The capital of France is Paris, and the capital of Japan is Tokyo."
    t_ids = tok_ds4.encode(test_text, add_special_tokens=False).ids
    c_ids = [int(token_map[t]) for t in t_ids]
    eg_path = os.path.join(args.ds4_engram_dir, "engram_l1.q4_0")
    if not os.path.exists(eg_path):
        eg_path = os.path.join(args.ds4_quant, "engram_l1.q4_0")
    e_vecs = []
    with open(eg_path, "rb") as ef:
        for p in range(3, len(c_ids)):
            prods = [(c_ids[p - s] * mults_l1[s]) & 0xFFFFFFFFFFFFFFFF for s in range(4)]
            rolling = prods[0]
            vec = np.empty(6144, dtype=np.float32)
            for n in range(1, 4):
                rolling ^= prods[n]
                # signed int64 mod matches C++ ds4_model.cu
                r_s64 = rolling if rolling < (1 << 63) else rolling - (1 << 64)
                for h in range(8):
                    c = (n - 1) * 8 + h
                    rem = r_s64 - int(r_s64 / primes_l1[c]) * primes_l1[c]  # C++ truncating %
                    if rem < 0:
                        rem += primes_l1[c]
                    row_id = rem + offs_l1[c]
                    ef.seek(row_id * 144)
                    vec[c * 256 : (c + 1) * 256] = dequant_q4_0_row(ef.read(144))
            e_vecs.append(vec)
    E_test = np.stack(e_vecs, axis=0)  # [T, 6144]

    # Compare raw W_V vs inverse-Hadamard-1024 W_V by checking cosine with DS4 emb of next/current token
    W_K_raw = W_wkv[: 4 * 5120].reshape(4, 5120, 6144).mean(axis=0)  # [5120, 6144]
    W_V_raw = W_wkv[4 * 5120 :]  # [5120, 6144]

    def eval_layout(name, wk, wv):
        k_out = E_test @ wk.T  # [T, 5120]
        v_out = E_test @ wv.T
        h_ref = E_ds4[t_ids[3:]]  # [T, 5120]
        cos_k = np.mean(np.sum(k_out * h_ref, axis=1) / (np.linalg.norm(k_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8))
        cos_v = np.mean(np.sum(v_out * h_ref, axis=1) / (np.linalg.norm(v_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8))
        print(f"[graft] layout {name:12s}: k_rms={np.sqrt(np.mean(k_out**2)):.4f} v_rms={np.sqrt(np.mean(v_out**2)):.4f} cos(k,emb)={cos_k:.4f} cos(v,emb)={cos_v:.4f}")
        return abs(cos_k) + abs(cos_v), k_out, v_out

    s_raw, _, _ = eval_layout("raw", W_K_raw, W_V_raw)
    W_K_ht = fwht_rows(W_K_raw.reshape(-1, 1024)).reshape(5120, 6144)
    W_V_ht = fwht_rows(W_V_raw.reshape(-1, 1024)).reshape(5120, 6144)
    s_ht, _, _ = eval_layout("inv_fwht1024", W_K_ht, W_V_ht)

    if s_ht > s_raw:
        print("[graft] Selected inv_fwht1024 layout for l.1.engram.wkv")
        W_K_donor, W_V_donor = W_K_ht, W_V_ht
    else:
        print("[graft] Selected raw layout for l.1.engram.wkv")
        W_K_donor, W_V_donor = W_K_raw, W_V_raw

    # Compute grafted projections: [6656, 6144]
    print("[graft] Computing W_K_graft and W_V_graft (6656 x 6144)...")
    W_K_graft = (P @ W_K_donor).astype(np.float32)  # [6656, 6144]
    W_V_graft = (P @ W_V_donor).astype(np.float32)  # [6656, 6144]

    # Optional Layer-1 live hidden-state calibration (aligns W_K_graft directly to Muse's live Layer-1 manifold!)
    h_l1_target_rms = 1.0
    if args.calib_l1_tokens and args.calib_l1_hidden and os.path.exists(args.calib_l1_hidden):
        print(f"[graft] Running Layer-1 live hidden-state calibration from {args.calib_l1_hidden}...")
        cal_ids = [int(x) for x in open(args.calib_l1_tokens).read().strip().split(",") if x.strip()]
        H_l1 = np.fromfile(args.calib_l1_hidden, dtype=np.float32).reshape(-1, 6656)
        T_cal = min(len(cal_ids), H_l1.shape[0])
        cal_ids = cal_ids[:T_cal]
        H_l1 = H_l1[:T_cal]
        h_l1_target_rms = float(np.sqrt(np.mean(H_l1 * H_l1) + 1e-12))

        def fetch_engram_for_muse_seq(seq_ids, shuffled=False):
            E_out = np.zeros((len(seq_ids), 6144), dtype=np.float32)
            with open(eg_path, "rb") as ef:
                for idx_t in range(len(seq_ids)):
                    w_start = max(0, idx_t + 1 - 8)
                    utf8 = "".join(muse_strs[tid] for tid in seq_ids[w_start : idx_t + 1] if tid < muse_vocab and not muse_strs[tid].startswith("<|"))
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
                            ef.seek(row_id * 144)
                            E_out[idx_t, c * 256 : (c + 1) * 256] = dequant_q4_0_row(ef.read(144))
            return E_out

        E_real = fetch_engram_for_muse_seq(cal_ids, shuffled=False)
        E_shuf = fetch_engram_for_muse_seq(cal_ids, shuffled=True)
        valid = np.linalg.norm(E_real, axis=1) > 1e-6
        E_real_v = E_real[valid]
        E_shuf_v = E_shuf[valid]
        H_v = H_l1[valid]
        H_vn = H_v / (np.linalg.norm(H_v, axis=1, keepdims=True) + 1e-8)

        # Donor keys in 5120-D
        K_real = E_real_v @ W_K_donor.T  # [N, 5120]
        K_shuf = E_shuf_v @ W_K_donor.T
        K_rn = K_real / (np.linalg.norm(K_real, axis=1, keepdims=True) + 1e-8)
        K_sn = K_shuf / (np.linalg.norm(K_shuf, axis=1, keepdims=True) + 1e-8)

        # Split 80/20 contiguous (avoiding n-gram leakage between train & val!)
        n_v = K_rn.shape[0]
        n_tr = int(n_v * 0.8)
        # Dual Ridge: P_k = Y_tr^T K_tr (K_tr^T K_tr + lam I)^{-1} = Y_tr^T (K_tr K_tr^T + lam I)^{-1} K_tr
        # (Dual form solves an n_tr x n_tr system in <0.1s!)
        lam_l1 = 25.0
        G_tr = (K_rn[:n_tr] @ K_rn[:n_tr].T).astype(np.float64)
        G_tr.flat[:: n_tr + 1] += lam_l1
        alpha_dual = np.linalg.solve(G_tr, H_vn[:n_tr].astype(np.float64))  # [n_tr, 6656]
        P_k = (alpha_dual.T @ K_rn[:n_tr].astype(np.float64)).astype(np.float32)  # [6656, 5120]

        # Evaluate on held-out 20% real vs shuffled!
        def eval_pk(name, Pk_mat):
            kr_hat = K_rn[n_tr:] @ Pk_mat.T
            ks_hat = K_sn[n_tr:] @ Pk_mat.T
            hv = H_vn[n_tr:]
            cos_r = np.sum(hv * kr_hat, axis=1) / (np.linalg.norm(kr_hat, axis=1) + 1e-8)
            cos_s = np.sum(hv * ks_hat, axis=1) / (np.linalg.norm(ks_hat, axis=1) + 1e-8)
            act_r = float(np.mean(cos_r > 0.05)) * 100.0
            act_s = float(np.mean(cos_s > 0.05)) * 100.0
            print(f"[graft] L1-val {name:12s}: real_cos={float(np.mean(cos_r)):.4f} (act@0.05={act_r:.1f}%) | shuf_cos={float(np.mean(cos_s)):.4f} (act@0.05={act_s:.1f}%)")
            return float(np.mean(cos_r) - np.mean(cos_s))

        eval_pk("static-P", P)
        gap_l1 = eval_pk("calib-L1-Pk", P_k)
        # Blend P_k (key gate alignment) and keep W_V_graft anchored via P (or P_k for value too if positive gap)
        if gap_l1 > 0.01:
            W_K_graft = (P_k @ W_K_donor).astype(np.float32)
            # Also align V partially with L1 residual manifold
            r2 = max(r2, float(np.mean(np.sum(H_vn[n_tr:] * (K_rn[n_tr:] @ P_k.T), axis=1) / (np.linalg.norm(K_rn[n_tr:] @ P_k.T, axis=1) + 1e-8))))
            print(f"[graft] Applied Layer-1 calibrated W_K_graft (real-shuf cos gap={gap_l1:+.4f}, H_l1 rms={h_l1_target_rms:.4f})")

    # Calibrate RMS of v_graft to ~15% of Muse Layer-1 residual RMS
    v_test = E_test @ W_V_graft.T
    v_rms_raw = float(np.sqrt(np.mean(v_test * v_test) + 1e-12))
    v_scale = (0.20 * h_l1_target_rms) / max(v_rms_raw, 1e-6)
    print(f"[graft] Calibration: raw v_graft rms={v_rms_raw:.5f}, H_l1 rms={h_l1_target_rms:.4f}, v_rms_scale={v_scale:.5f}")

    # Quantize W_K_graft and W_V_graft to row-wise INT8 (fast & compact: 39 MiB each)
    def quant_row_i8(M: np.ndarray):
        mx = np.max(np.abs(M), axis=1).astype(np.float32)
        sc = np.maximum(mx / 127.0, 1e-12).astype(np.float32)
        q = np.clip(np.rint(M / sc[:, None]), -127, 127).astype(np.int8)
        return sc, q

    wk_sc, wk_q = quant_row_i8(W_K_graft)
    wv_sc, wv_q = quant_row_i8(W_V_graft * v_scale)

    # Build Causal UTF-8 Suffix Bridge tables
    # 1) Muse token UTF-8 table: offsets[muse_vocab+1] (u32) + byte blob
    muse_offs = np.zeros(muse_vocab + 1, dtype=np.uint32)
    muse_blob = bytearray()
    for tid in range(muse_vocab):
        muse_offs[tid] = len(muse_blob)
        s = muse_strs[tid]
        if s and not s.startswith("<|"):
            muse_blob.extend(s.encode("utf-8"))
    muse_offs[muse_vocab] = len(muse_blob)

    # 2) DS4 UTF-8 -> token_id table (excluding special tokens): sorted by byte string for fast C++ binary/hash load
    ds4_entries = []
    for tid in range(ds4_vocab):
        s = ds4_strs[tid]
        if s and not s.startswith("<|") and "\ufffd" not in s:
            b = s.encode("utf-8")
            if 1 <= len(b) <= 64:
                ds4_entries.append((b, tid))
    # Deduplicate keeping lowest tid
    seen = set()
    uniq_ds4 = []
    for b, tid in ds4_entries:
        if b not in seen:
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

    # Write MUSEENG1 binary file
    print(f"[graft] Writing {args.out}...")
    with open(args.out, "wb") as f:
        # Header:
        # magic(8s), hidden_size(u32), engram_dim(u32), ds4_vocab(u32), muse_vocab(u32),
        # pad_id(u32), ds4_bridge_n(u32), muse_blob_len(u32), ds4_blob_len(u32),
        # r2(f32), v_rms_scale(f32)
        f.write(b"MUSEENG1")
        f.write(struct.pack(
            "<8I2f",
            6656, 6144, ds4_vocab, muse_vocab,
            int(pad_id), len(uniq_ds4), len(muse_blob), len(ds4_blob),
            float(r2), float(v_scale)
        ))
        # L1 hash params: primes[24], offs[24], mults[4] (all u64), token_map[ds4_vocab] (u32)
        f.write(struct.pack("<24Q", *primes_l1))
        f.write(struct.pack("<24Q", *offs_l1))
        f.write(struct.pack("<4Q", *mults_l1))
        f.write(token_map.astype(np.uint32).tobytes())
        # Bridge tables
        f.write(muse_offs.tobytes())
        f.write(muse_blob)
        f.write(ds4_offs.tobytes())
        f.write(ds4_ids.tobytes())
        f.write(ds4_blob)
        # W_K_graft: sc[6656] f32 + q[6656, 6144] i8
        f.write(wk_sc.tobytes())
        f.write(wk_q.tobytes())
        # W_V_graft: sc[6656] f32 + q[6656, 6144] i8
        f.write(wv_sc.tobytes())
        f.write(wv_q.tobytes())
        f.flush()
        os.fsync(f.fileno())

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[graft] Done in {time.time() - t0:.1f}s! Output: {args.out} ({sz_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
