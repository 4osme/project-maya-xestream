#!/usr/bin/env python3
"""
NemoSand-style cross-model DeepSeek-V4.1 Layer-1 Engram grafting for Qwen4-35B-A3B.

Produces `engram_graft_qwen4.bin` (magic: `QWEN4ENG`) containing:
  1. DeepSeek-V4.1 Layer-1 Engram hash metadata (primes, offsets, multipliers, token_map)
  2. Causal UTF-8 Suffix Bridge tables (Qwen4 token -> UTF-8 bytes, DS4 UTF-8 bytes -> token id)
  3. Ridge-aligned Layer-1 Key & Value projections (2048 x 6144, row-wise INT8 + f32 scale),
     optionally calibrated directly against Qwen4's live Layer-1 post-PLE mean-stream hidden states
     dumped by `maya-qwen4-sycl --dump-l1 DIR`.
"""

import argparse
import json
import os
import struct
import time
import numpy as np
from tokenizers import Tokenizer


def fwht_rows(x: np.ndarray) -> np.ndarray:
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


def load_qwen4_emb_safetensors(model_dir: str) -> np.ndarray:
    idx_path = os.path.join(model_dir, "model.safetensors.index.json")
    with open(idx_path) as f:
        idx = json.load(f)
    for key in ("model.language_model.embed_tokens.weight", "model.embed_tokens.weight"):
        if key in idx["weight_map"]:
            break
    else:
        raise KeyError("embed_tokens.weight not found in model.safetensors.index.json")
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
    return u32.view(np.float32).reshape(shape)


def dequant_q4_0_row(raw144: bytes) -> np.ndarray:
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
    ap.add_argument("--qwen4-model", default="/mnt/storage/quant/qwen4-35b/model")
    ap.add_argument("--qwen4-tokenizer", default="/mnt/storage/quant/qwen4-35b/model/tokenizer-compat/tokenizer.json")
    ap.add_argument("--ds4-quant", default="/mnt/storage/ds4.1-1214/quant/ds4.1-v31")
    ap.add_argument("--ds4-engram-dir", default="/models/ds4.1-v31")
    ap.add_argument("--ds4-model", default="/mnt/storage/ds4.1-1214/model")
    ap.add_argument("--out", default="/mnt/storage/quant/swift-qwen4-35b/engram_graft_qwen4.bin")
    ap.add_argument("--ridge-lambda", type=float, default=10.0)
    ap.add_argument("--calib-l1-dir", default="", help="Dir containing l1_tokens.u32 and l1_hidden.f32 from --dump-l1")
    args = ap.parse_args()

    t0 = time.time()
    print("[qwen4-graft] Loading tokenizers...")
    tok_q4 = Tokenizer.from_file(args.qwen4_tokenizer)
    tok_ds4 = Tokenizer.from_file(os.path.join(args.ds4_model, "tokenizer.json"))
    q4_vocab = tok_q4.get_vocab_size()
    ds4_vocab = tok_ds4.get_vocab_size()
    print(f"[qwen4-graft] Qwen4 vocab={q4_vocab}, DS4 vocab={ds4_vocab}")

    q4_strs = [""] * q4_vocab
    q_str2id = {}
    for tid in range(q4_vocab):
        try:
            s = tok_q4.decode([tid], skip_special_tokens=False)
        except Exception:
            s = ""
        q4_strs[tid] = s
        if s and s not in q_str2id:
            q_str2id[s] = tid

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
    for s, qid in q_str2id.items():
        if s in d_str2id and len(s) >= 2 and not s.startswith("<|") and "\ufffd" not in s:
            shared_pairs.append((qid, d_str2id[s]))
    print(f"[qwen4-graft] Clean shared UTF-8 anchor tokens: {len(shared_pairs)}")

    print("[qwen4-graft] Loading DS4.1 emb (129280 x 5120)...")
    ds4_idx = parse_ds4_index(os.path.join(args.ds4_quant, "index.txt"))
    ds4_wbin = os.path.join(args.ds4_quant, "weights.bin")
    _, _, d_rows, d_cols, d_off = ds4_idx["emb"]
    E_ds4 = load_lingpack2_pc_i8(ds4_wbin, d_off, d_rows, d_cols)
    print(f"[qwen4-graft] DS4 emb loaded: {E_ds4.shape}, rms={np.sqrt(np.mean(E_ds4**2)):.5f}")

    print("[qwen4-graft] Loading Qwen4 BF16 emb (248320 x 2048)...")
    E_q4 = load_qwen4_emb_safetensors(args.qwen4_model)
    q4_hidden = E_q4.shape[1]
    assert q4_hidden == 2048, f"expected hidden=2048, got {q4_hidden}"
    print(f"[qwen4-graft] Qwen4 emb loaded: {E_q4.shape}, rms={np.sqrt(np.mean(E_q4**2)):.5f}")

    q_ids = np.array([p[0] for p in shared_pairs], dtype=np.int64)
    d_ids = np.array([p[1] for p in shared_pairs], dtype=np.int64)

    X = E_ds4[d_ids]
    Y = E_q4[q_ids]
    Xn = X / np.sqrt(np.mean(X * X, axis=1, keepdims=True) + 1e-8)
    Yn = Y / np.sqrt(np.mean(Y * Y, axis=1, keepdims=True) + 1e-8)

    rng = np.random.default_rng(42)
    perm = rng.permutation(len(shared_pairs))
    n_val = min(5000, len(shared_pairs) // 10)
    val_idx = perm[:n_val]
    tr_idx = perm[n_val:]

    print(f"[qwen4-graft] Fitting Ridge projection P (5120 -> 2048) on {len(tr_idx)} anchors (val={n_val})...")
    Xtr = Xn[tr_idx]
    Ytr = Yn[tr_idx]
    XtX = Xtr.T @ Xtr
    XtX.flat[:: d_cols + 1] += args.ridge_lambda * (len(tr_idx) / 1000.0)
    XtY = Xtr.T @ Ytr
    W = np.linalg.solve(XtX.astype(np.float64), XtY.astype(np.float64)).astype(np.float32)  # [5120, 2048]
    P = W.T  # [2048, 5120]

    Yval = Yn[val_idx]
    Yhat = Xn[val_idx] @ W
    ss_res = np.sum((Yval - Yhat) ** 2)
    ss_tot = np.sum((Yval - np.mean(Yval, axis=0, keepdims=True)) ** 2)
    r2 = float(1.0 - ss_res / ss_tot)
    cos = np.sum(Yval * Yhat, axis=1) / (np.linalg.norm(Yval, axis=1) * np.linalg.norm(Yhat, axis=1) + 1e-8)
    print(f"[qwen4-graft] Held-out validation: R^2 = {r2:.4f}, mean_cos = {float(np.mean(cos)):.4f}, median_cos = {float(np.median(cos)):.4f}")

    print("[qwen4-graft] Loading DS4.1 l.1.engram.wkv (25600 x 6144)...")
    _, _, w_rows, w_cols, w_off = ds4_idx["l.1.engram.wkv"]
    W_wkv = load_lingpack2_pc_i8(ds4_wbin, w_off, w_rows, w_cols)
    meta_bytes = open(os.path.join(args.ds4_quant, "engram_meta.bin"), "rb").read()
    pad_id = struct.unpack_from("<Q", meta_bytes, 32)[0]
    primes_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64))
    offs_l1 = list(struct.unpack_from("<24Q", meta_bytes, 64 + 48 * 8))
    mults_l1 = list(struct.unpack_from("<4Q", meta_bytes, 64 + 96 * 8))
    token_map = np.frombuffer(meta_bytes, dtype=np.uint32, count=ds4_vocab, offset=896)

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
                r_s64 = rolling if rolling < (1 << 63) else rolling - (1 << 64)
                for h in range(8):
                    c = (n - 1) * 8 + h
                    rem = r_s64 - int(r_s64 / primes_l1[c]) * primes_l1[c]
                    if rem < 0:
                        rem += primes_l1[c]
                    row_id = rem + offs_l1[c]
                    ef.seek(row_id * 144)
                    vec[c * 256 : (c + 1) * 256] = dequant_q4_0_row(ef.read(144))
            e_vecs.append(vec)
    E_test = np.stack(e_vecs, axis=0)

    W_K_raw = W_wkv[: 4 * 5120].reshape(4, 5120, 6144).mean(axis=0)
    W_V_raw = W_wkv[4 * 5120 :]

    def eval_layout(name, wk, wv):
        k_out = E_test @ wk.T
        v_out = E_test @ wv.T
        h_ref = E_ds4[t_ids[3:]]
        cos_k = np.mean(np.sum(k_out * h_ref, axis=1) / (np.linalg.norm(k_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8))
        cos_v = np.mean(np.sum(v_out * h_ref, axis=1) / (np.linalg.norm(v_out, axis=1) * np.linalg.norm(h_ref, axis=1) + 1e-8))
        print(f"[qwen4-graft] layout {name:12s}: k_rms={np.sqrt(np.mean(k_out**2)):.4f} v_rms={np.sqrt(np.mean(v_out**2)):.4f} cos(k,emb)={cos_k:.4f} cos(v,emb)={cos_v:.4f}")
        return abs(cos_k) + abs(cos_v)

    s_raw = eval_layout("raw", W_K_raw, W_V_raw)
    W_K_ht = fwht_rows(W_K_raw.reshape(-1, 1024)).reshape(5120, 6144)
    W_V_ht = fwht_rows(W_V_raw.reshape(-1, 1024)).reshape(5120, 6144)
    s_ht = eval_layout("inv_fwht1024", W_K_ht, W_V_ht)
    W_K_donor, W_V_donor = (W_K_ht, W_V_ht) if s_ht > s_raw else (W_K_raw, W_V_raw)

    W_K_graft = (P @ W_K_donor).astype(np.float32)  # [2048, 6144]
    W_V_graft = (P @ W_V_donor).astype(np.float32)  # [2048, 6144]

    h_l1_target_rms = 1.0
    if args.calib_l1_dir:
        tok_path = os.path.join(args.calib_l1_dir, "l1_tokens.u32")
        hid_path = os.path.join(args.calib_l1_dir, "l1_hidden.f32")
        if os.path.exists(tok_path) and os.path.exists(hid_path):
            print(f"[qwen4-graft] Running Layer-1 live hidden-state calibration from {args.calib_l1_dir}...")
            cal_ids = np.fromfile(tok_path, dtype=np.uint32).tolist()
            H_l1 = np.fromfile(hid_path, dtype=np.float32).reshape(-1, 2048)
            T_cal = min(len(cal_ids), H_l1.shape[0])
            cal_ids = cal_ids[:T_cal]
            H_l1 = H_l1[:T_cal]
            h_l1_target_rms = float(np.sqrt(np.mean(H_l1 * H_l1) + 1e-12))

            def fetch_engram_for_q4_seq(seq_ids, shuffled=False):
                E_out = np.zeros((len(seq_ids), 6144), dtype=np.float32)
                with open(eg_path, "rb") as ef:
                    for idx_t in range(len(seq_ids)):
                        w_start = max(0, idx_t + 1 - 8)
                        utf8 = "".join(q4_strs[tid] for tid in seq_ids[w_start : idx_t + 1] if tid < q4_vocab and not q4_strs[tid].startswith("<|"))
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

            E_real = fetch_engram_for_q4_seq(cal_ids, shuffled=False)
            E_shuf = fetch_engram_for_q4_seq(cal_ids, shuffled=True)
            valid = np.linalg.norm(E_real, axis=1) > 1e-6
            E_real_v = E_real[valid]
            E_shuf_v = E_shuf[valid]
            H_v = H_l1[valid]
            H_vn = H_v / (np.linalg.norm(H_v, axis=1, keepdims=True) + 1e-8)

            K_real = E_real_v @ W_K_donor.T
            K_shuf = E_shuf_v @ W_K_donor.T
            K_rn = K_real / (np.linalg.norm(K_real, axis=1, keepdims=True) + 1e-8)
            K_sn = K_shuf / (np.linalg.norm(K_shuf, axis=1, keepdims=True) + 1e-8)

            n_v = K_rn.shape[0]
            n_tr = int(n_v * 0.8)
            lam_l1 = 25.0
            G_tr = (K_rn[:n_tr] @ K_rn[:n_tr].T).astype(np.float64)
            G_tr.flat[:: n_tr + 1] += lam_l1
            alpha_dual = np.linalg.solve(G_tr, H_vn[:n_tr].astype(np.float64))
            P_k = (alpha_dual.T @ K_rn[:n_tr].astype(np.float64)).astype(np.float32)  # [2048, 5120]

            def eval_pk(name, Pk_mat):
                kr_hat = K_rn[n_tr:] @ Pk_mat.T
                ks_hat = K_sn[n_tr:] @ Pk_mat.T
                hv = H_vn[n_tr:]
                cos_r = np.sum(hv * kr_hat, axis=1) / (np.linalg.norm(kr_hat, axis=1) + 1e-8)
                cos_s = np.sum(hv * ks_hat, axis=1) / (np.linalg.norm(ks_hat, axis=1) + 1e-8)
                act_r = float(np.mean(cos_r > 0.05)) * 100.0
                act_s = float(np.mean(cos_s > 0.05)) * 100.0
                print(f"[qwen4-graft] L1-val {name:12s}: real_cos={float(np.mean(cos_r)):.4f} (act@0.05={act_r:.1f}%) | shuf_cos={float(np.mean(cos_s)):.4f} (act@0.05={act_s:.1f}%)")
                return float(np.mean(cos_r) - np.mean(cos_s))

            eval_pk("static-P", P)
            gap_l1 = eval_pk("calib-L1-Pk", P_k)
            if gap_l1 > 0.01:
                W_K_graft = (P_k @ W_K_donor).astype(np.float32)
                print(f"[qwen4-graft] Applied Layer-1 calibrated W_K_graft (real-shuf cos gap={gap_l1:+.4f}, H_l1 rms={h_l1_target_rms:.4f})")

    v_test = E_test @ W_V_graft.T
    v_rms_raw = float(np.sqrt(np.mean(v_test * v_test) + 1e-12))
    v_scale = (0.15 * h_l1_target_rms) / max(v_rms_raw, 1e-6)
    print(f"[qwen4-graft] Calibration: raw v_graft rms={v_rms_raw:.5f}, H_l1 rms={h_l1_target_rms:.4f}, v_rms_scale={v_scale:.5f}")

    def quant_row_i8(M: np.ndarray):
        mx = np.max(np.abs(M), axis=1).astype(np.float32)
        sc = np.maximum(mx / 127.0, 1e-12).astype(np.float32)
        q = np.clip(np.rint(M / sc[:, None]), -127, 127).astype(np.int8)
        return sc, q

    wk_sc, wk_q = quant_row_i8(W_K_graft)
    wv_sc, wv_q = quant_row_i8(W_V_graft * v_scale)

    q4_offs = np.zeros(q4_vocab + 1, dtype=np.uint32)
    q4_blob = bytearray()
    for tid in range(q4_vocab):
        q4_offs[tid] = len(q4_blob)
        s = q4_strs[tid]
        if s and not s.startswith("<|"):
            q4_blob.extend(s.encode("utf-8"))
    q4_offs[q4_vocab] = len(q4_blob)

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

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    print(f"[qwen4-graft] Writing {args.out}...")
    with open(args.out, "wb") as f:
        f.write(b"QWEN4ENG")
        f.write(struct.pack(
            "<8I2f",
            2048, 6144, ds4_vocab, q4_vocab,
            int(pad_id), len(uniq_ds4), len(q4_blob), len(ds4_blob),
            float(r2), float(v_scale)
        ))
        f.write(struct.pack("<24Q", *primes_l1))
        f.write(struct.pack("<24Q", *offs_l1))
        f.write(struct.pack("<4Q", *mults_l1))
        f.write(token_map.astype(np.uint32).tobytes())
        f.write(q4_offs.tobytes())
        f.write(q4_blob)
        f.write(ds4_offs.tobytes())
        f.write(ds4_ids.tobytes())
        f.write(ds4_blob)
        f.write(wk_sc.tobytes())
        f.write(wk_q.tobytes())
        f.write(wv_sc.tobytes())
        f.write(wv_q.tobytes())
        f.flush()
        os.fsync(f.fileno())

    sz_mb = os.path.getsize(args.out) / (1024 * 1024)
    print(f"[qwen4-graft] Done in {time.time() - t0:.1f}s! Output: {args.out} ({sz_mb:.1f} MiB)")


if __name__ == "__main__":
    main()
