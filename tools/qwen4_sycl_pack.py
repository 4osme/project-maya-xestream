#!/usr/bin/env python3
"""Build Maya's native Qwen4-35B-A3B text pack (int2/int4/int8 XMX tiles) and optional BF16 sidecars."""

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import functools
import hashlib
import json
import os
import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from ling_sycl_pack import Checkpoint, Spec, TILE, Writer, byte_count, load_factor, pack_matrix, quantized_chunks
from vq4d_lut import VQ4D_CODEBOOK_F32, VQ4D_SCALE

_VQ4D_C = np.ascontiguousarray(VQ4D_CODEBOOK_F32, dtype=np.float32)
_VQ4D_C_T = np.ascontiguousarray(_VQ4D_C.T, dtype=np.float32)
_VQ4D_C_NORM2 = np.sum(_VQ4D_C * _VQ4D_C, axis=1).astype(np.float32)

LAYERS, HIDDEN, VOCAB = 40, 2048, 248320
EXPERTS, EXP_INTER, SHARED_INTER = 256, 512, 512
HC_STREAMS, HC_LOWRANK = 4, 256
HC_WIDTH = HC_STREAMS * HIDDEN  # 8192

GDN_K_HEADS, GDN_V_HEADS, GDN_DIM, CONV_TAPS = 16, 32, 128, 4
GDN_K_WIDTH, GDN_V_WIDTH = GDN_K_HEADS * GDN_DIM, GDN_V_HEADS * GDN_DIM
GDN_QKV_WIDTH = 2 * GDN_K_WIDTH + GDN_V_WIDTH  # 8192

QSA_Q_HEADS, QSA_KV_HEADS, QSA_HEAD_DIM = 16, 2, 256
QSA_Q_WIDTH = QSA_Q_HEADS * QSA_HEAD_DIM       # 4096
QSA_Q_GATE_WIDTH = 2 * QSA_Q_WIDTH             # 8192
QSA_KV_WIDTH = QSA_KV_HEADS * QSA_HEAD_DIM     # 512
QSA_IDX_Q_HEADS, QSA_IDX_K_HEADS, QSA_IDX_DIM = 4, 1, 128
QSA_IDX_QK_WIDTH = (QSA_IDX_Q_HEADS + QSA_IDX_K_HEADS) * QSA_IDX_DIM  # 640

PLE_LAYER = 1
PLE_WIDTH = 8192
PLE_CONV_TAPS = 4


def specs(expert_bits=4, hot_bits=4, hot=frozenset(), proj_bits=8, include_norm=False, non_routed_w4=False, selective_nr_w4=False, keep_gdn_o_w8=False, keep_shared_w8=False):
    large_nr_bits = 4 if non_routed_w4 else proj_bits
    gdn_nr_bits = 4 if (non_routed_w4 or selective_nr_w4) else proj_bits
    gdn_o_bits = proj_bits if keep_gdn_o_w8 else gdn_nr_bits
    shared_nr_bits = proj_bits if keep_shared_w8 else (4 if (non_routed_w4 or selective_nr_w4) else proj_bits)
    yield Spec("emb", ("model.language_model.embed_tokens.weight",), VOCAB, HIDDEN, 8)
    yield Spec("head", ("lm_head.weight",), VOCAB, HIDDEN, 8)
    if include_norm:
        yield Spec("norm", ("model.language_model.norm.weight",), 1, HIDDEN, 0)

    yield Spec("hc.final.norm", ("model.language_model.hyper_connection_mixer.hc_norm.weight",), 1, HC_WIDTH, 0)
    yield Spec("hc.final.down", ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",),
               HC_LOWRANK, HC_WIDTH, proj_bits)
    yield Spec("hc.final.up", ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",),
               HC_WIDTH, HC_LOWRANK, proj_bits)

    for layer in range(LAYERS):
        native, hf = f"l.{layer}.", f"model.language_model.layers.{layer}."

        def weight(name, src, rows, cols, bits=proj_bits, transform=""):
            sources = src if isinstance(src, tuple) else (hf + src,)
            return Spec(native + name, sources, rows, cols, bits, 1, transform)

        for tag, hf_hc in (("hc_attn", "attn_hyper_connection"), ("hc_mlp", "mlp_hyper_connection")):
            yield weight(f"{tag}.norm", f"{hf_hc}.hc_norm.weight", 1, HC_WIDTH, 0)
            yield weight(f"{tag}.down", f"{hf_hc}.input_mix_weight_down.weight", HC_LOWRANK, HC_WIDTH, proj_bits)
            yield weight(f"{tag}.up", f"{hf_hc}.input_mix_weight_up.weight", HC_WIDTH, HC_LOWRANK, proj_bits)
            yield weight(f"{tag}.inject",
                         (hf + f"{hf_hc}.block_inject_weight.weight", hf + f"{hf_hc}.block_inject_weight"),
                         HC_STREAMS, HC_WIDTH, 0, transform="first_present")

        if (layer + 1) % 4 == 0:
            yield weight("attn.q_gate", "self_attn.q_proj.weight", QSA_Q_GATE_WIDTH, HIDDEN, large_nr_bits)
            yield weight("attn.k", "self_attn.k_proj.weight", QSA_KV_WIDTH, HIDDEN, proj_bits)
            yield weight("attn.v", "self_attn.v_proj.weight", QSA_KV_WIDTH, HIDDEN, proj_bits)
            yield weight("attn.o", "self_attn.o_proj.weight", HIDDEN, QSA_Q_WIDTH, large_nr_bits)
            yield weight("attn.q_norm", "self_attn.q_norm.weight", 1, QSA_HEAD_DIM, 0)
            yield weight("attn.k_norm", "self_attn.k_norm.weight", 1, QSA_HEAD_DIM, 0)
            yield weight("attn.idx_qk", "self_attn.indexer.index_qk_proj.weight", QSA_IDX_QK_WIDTH, HIDDEN, proj_bits)
            yield weight("attn.idx_q_norm", "self_attn.indexer.q_layernorm.weight", 1, QSA_IDX_DIM, 0)
            yield weight("attn.idx_k_norm", "self_attn.indexer.k_layernorm.weight", 1, QSA_IDX_DIM, 0)
        else:
            yield weight("attn.qkv", "linear_attn.in_proj_qkv.weight", GDN_QKV_WIDTH, HIDDEN, gdn_nr_bits)
            yield weight("attn.z", "linear_attn.in_proj_z.weight", GDN_V_WIDTH, HIDDEN, gdn_nr_bits)
            yield weight("attn.a", "linear_attn.in_proj_a.weight", GDN_V_HEADS, HIDDEN, proj_bits)
            yield weight("attn.b", "linear_attn.in_proj_b.weight", GDN_V_HEADS, HIDDEN, proj_bits)
            yield weight("attn.conv", "linear_attn.conv1d.weight", GDN_QKV_WIDTH, CONV_TAPS, 0, transform="squeeze_conv")
            yield weight("attn.norm", "linear_attn.norm.weight", 1, GDN_DIM, 0)
            yield weight("attn.o", "linear_attn.out_proj.weight", HIDDEN, GDN_V_WIDTH, gdn_o_bits)
            yield weight("attn.a_log", "linear_attn.A_log", 1, GDN_V_HEADS, 0)
            yield weight("attn.dt_bias", "linear_attn.dt_bias", 1, GDN_V_HEADS, 0)

        if layer == PLE_LAYER:
            yield weight("ple.conv",
                         (hf + "ple.conv1d.weight", hf + "ple.short_conv.conv.weight"),
                         PLE_WIDTH, PLE_CONV_TAPS, 0, transform="squeeze_conv")
            yield weight("ple.key", "ple.key_proj.weight", PLE_WIDTH, HIDDEN, proj_bits)
            yield weight("ple.value", "ple.value_proj.weight", HIDDEN, HIDDEN, proj_bits)
            yield weight("ple.norm_conv",
                         (hf + "ple.norm_conv.weight", hf + "ple.short_conv.norm.weight"),
                         1, PLE_WIDTH, 0, transform="first_present")
            yield weight("ple.norm_key",
                         (hf + "ple.norm_key.weight", hf + "ple.key_norm.weight"),
                         1, PLE_WIDTH, 0, transform="first_present")
            yield weight("ple.norm_query",
                         (hf + "ple.norm_query.weight", hf + "ple.query_norm.weight"),
                         1, PLE_WIDTH, 0, transform="first_present")

        yield weight("router", "mlp.gate.weight", EXPERTS, HIDDEN, 0)
        yield weight("ff.g", "mlp.shared_expert.gate_proj.weight", SHARED_INTER, HIDDEN, shared_nr_bits)
        yield weight("ff.u", "mlp.shared_expert.up_proj.weight", SHARED_INTER, HIDDEN, shared_nr_bits)
        yield weight("ff.d", "mlp.shared_expert.down_proj.weight", HIDDEN, SHARED_INTER, shared_nr_bits)
        yield weight("ff.gate", "mlp.shared_expert_gate.weight", 1, HIDDEN, 0)

        for expert in range(EXPERTS):
            bits = hot_bits if (layer, expert) in hot else expert_bits
            yield weight(f"e.{expert}.g",
                         (hf + "mlp.experts.gate_up_proj", hf + f"mlp.experts.{expert}.gate_proj.weight"),
                         EXP_INTER, HIDDEN, bits, transform=f"exp_gate:{expert}")
            yield weight(f"e.{expert}.u",
                         (hf + "mlp.experts.gate_up_proj", hf + f"mlp.experts.{expert}.up_proj.weight"),
                         EXP_INTER, HIDDEN, bits, transform=f"exp_up:{expert}")
            yield weight(f"e.{expert}.d",
                         (hf + "mlp.experts.down_proj", hf + f"mlp.experts.{expert}.down_proj.weight"),
                         HIDDEN, EXP_INTER, bits, transform=f"exp_down:{expert}")


def validate_config(path: Path):
    raw = json.loads((path / "config.json").read_text())
    cfg = raw.get("text_config", raw)
    checks = {
        "hidden_size": HIDDEN,
        "hc_count": HC_STREAMS,
        "hc_lowrank": HC_LOWRANK,
        "head_dim": QSA_HEAD_DIM,
        "indexer_budget": 2048,
        "indexer_compress_ratio": 4,
        "indexer_head_dim": QSA_IDX_DIM,
        "indexer_kv_heads": QSA_IDX_K_HEADS,
        "indexer_n_heads": QSA_IDX_Q_HEADS,
    }
    for key, expected in checks.items():
        if key in cfg and cfg[key] != expected:
            raise ValueError(f"unexpected Qwen4 text_config.{key}: {cfg[key]!r} (expected {expected!r})")
    if "num_hidden_layers" in cfg and cfg["num_hidden_layers"] != LAYERS:
        raise ValueError(f"unexpected num_hidden_layers: {cfg['num_hidden_layers']} (expected {LAYERS})")


def load_ablate_edits(path: Path | None, scale: float = 1.0) -> dict[str, tuple[np.ndarray, float]]:
    """Load directional ablation bases (B [hidden, k], strength s) from edit.safetensors."""
    if path is None:
        return {}
    from safetensors import safe_open
    edits: dict[str, tuple[np.ndarray, float]] = {}
    with safe_open(str(path), framework="numpy") as f:
        keys = set(f.keys())
        for k in sorted(keys):
            if not k.endswith(".B"):
                continue
            base = k[:-2]
            s_key = base + ".s"
            B = np.ascontiguousarray(f.get_tensor(k).astype(np.float32))
            s_val = float(np.asarray(f.get_tensor(s_key), dtype=np.float32).reshape(-1)[0]) * float(scale)
            edits[base] = (B, s_val)
    return edits


class Qwen4Checkpoint(Checkpoint):
    """Extends Checkpoint with fused 3D expert tensor slicing, Qwen4 layout transforms, and optional directional ablation."""

    def __init__(self, path: Path, ablate_edit: Path | None = None, ablate_scale: float = 1.0):
        super().__init__(path)
        self._ablate_edits = load_ablate_edits(ablate_edit, ablate_scale)
        self._ablate_applied: set[str] = set()

    def tensor(self, name: str):
        arr = super().tensor(name)
        edit = self._ablate_edits.get(name)
        if edit is not None:
            B, s = edit
            if arr.ndim == 2 and arr.shape[0] == B.shape[0]:
                arr = arr - (s * B) @ (B.T @ arr)
            elif arr.ndim == 3 and arr.shape[1] == B.shape[0]:
                arr = arr - np.matmul(s * B, np.matmul(B.T, arr))
            else:
                raise ValueError(f"ablate shape mismatch for {name}: W={arr.shape}, B={B.shape}")
            self._ablate_applied.add(name)
        return arr

    @functools.lru_cache(maxsize=2)
    def fused_3d(self, name: str):
        return self.tensor(name)

    def get(self, spec: Spec):
        if spec.transform == "first_present":
            for name in spec.source:
                if name in self.index:
                    arr = self.tensor(name)
                    return arr.reshape(spec.matrices, spec.rows, spec.cols)
            raise KeyError(f"none of {spec.source} found in checkpoint index")
        if spec.transform == "squeeze_conv":
            name = next((n for n in spec.source if n in self.index), spec.source[0])
            arr = self.tensor(name)
            return arr.reshape(spec.matrices, spec.rows, spec.cols)
        if spec.transform.startswith(("exp_gate:", "exp_up:", "exp_down:")):
            kind, idx_s = spec.transform.split(":")
            idx = int(idx_s)
            fused_name, split_name = spec.source
            if fused_name in self.index:
                arr = self.fused_3d(fused_name)
                if kind == "exp_gate":
                    sl = arr[idx, :EXP_INTER, :]
                elif kind == "exp_up":
                    sl = arr[idx, EXP_INTER:2 * EXP_INTER, :]
                else:
                    sl = arr[idx]
                return np.ascontiguousarray(sl).reshape(spec.matrices, spec.rows, spec.cols)
            arr = self.tensor(split_name)
            return arr.reshape(spec.matrices, spec.rows, spec.cols)
        return super().get(spec)

    def raw_bf16_bytes(self, name: str):
        arr = self.tensor(name)
        # Convert float32 -> BF16 (round-to-nearest-even)
        u32 = arr.astype("<f4", copy=False).view("<u4")
        lsb = (u32 >> 16) & 1
        bf16 = ((u32 + np.uint32(0x7FFF) + lsb) >> 16).astype("<u2")
        return list(arr.shape), bf16.tobytes()


def export_bf16_sidecar(ckpt: Qwen4Checkpoint, output_dir: Path, stem: str, prefix: str):
    names = sorted(k for k in ckpt.index if k.startswith(prefix))
    if not names:
        return 0
    bin_path = output_dir / f"{stem}.bin"
    json_path = output_dir / f"{stem}.json"
    meta = []
    with bin_path.open("wb") as out:
        for name in names:
            pad = -out.tell() % 64
            if pad:
                out.write(bytes(pad))
            offset = out.tell()
            shape, payload = ckpt.raw_bf16_bytes(name)
            out.write(payload)
            meta.append({"name": name, "shape": shape, "offset": offset, "nbytes": len(payload)})
    json_path.write_text(json.dumps({"format": "QWEN4_BF16_SIDECAR_V1", "tensors": meta}, indent=2) + "\n")
    return len(meta)


def export_quant_mtp_sidecar(ckpt: Qwen4Checkpoint, output_dir: Path, bits: int, mse_clip: bool = True):
    """Export self-contained MTP sidecar: BF16 non-routed tensors + native XMX int4/int8 routed experts."""
    assert bits in (4, 8), f"unsupported MTP expert bits: {bits}"
    stem = f"mtp_w{bits}"
    prefix = "mtp."
    gu_name = "mtp.layers.0.mlp.experts.gate_up_proj"
    dn_name = "mtp.layers.0.mlp.experts.down_proj"
    names = sorted(k for k in ckpt.index if k.startswith(prefix))
    if not names:
        return 0
    bin_path = output_dir / f"{stem}.bin"
    json_path = output_dir / f"{stem}.json"
    sha_path = output_dir / f"{stem}.bin.sha256"
    meta = []
    hasher = hashlib.sha256()

    def write_aligned(out, payload: bytes) -> int:
        pad = -out.tell() % 64
        if pad:
            z = bytes(pad)
            out.write(z)
            hasher.update(z)
        offset = out.tell()
        out.write(payload)
        hasher.update(payload)
        return offset

    with bin_path.open("wb") as out:
        for name in names:
            if name in (gu_name, dn_name) or ".mlp.experts." in name:
                continue
            shape, payload = ckpt.raw_bf16_bytes(name)
            offset = write_aligned(out, payload)
            meta.append({"name": name, "shape": shape, "offset": offset, "nbytes": len(payload)})

        # Pack 256 routed experts as native XMX subbyte tiles (int4 or int8)
        for e in range(EXPERTS):
            for tag, rows, cols, transform, srcs in (
                ("g", EXP_INTER, HIDDEN, f"exp_gate:{e}", (gu_name, f"mtp.layers.0.mlp.experts.{e}.gate_proj.weight")),
                ("u", EXP_INTER, HIDDEN, f"exp_up:{e}", (gu_name, f"mtp.layers.0.mlp.experts.{e}.up_proj.weight")),
                ("d", HIDDEN, EXP_INTER, f"exp_down:{e}", (dn_name, f"mtp.layers.0.mlp.experts.{e}.down_proj.weight")),
            ):
                sp = Spec(f"mtp.e.{e}.{tag}", srcs, rows, cols, bits, 1, transform)
                payload = b"".join(quantized_chunks(sp, ckpt.get(sp), None, mse_clip=mse_clip))
                offset = write_aligned(out, payload)
                meta.append({"name": sp.name, "shape": [rows, cols], "offset": offset, "nbytes": len(payload)})

    json_path.write_text(json.dumps({
        "format": "QWEN4_BF16_SIDECAR_V1",
        "expert_bits": bits,
        "tensors": meta,
    }, indent=2) + "\n")
    sha_path.write_text(f"{hasher.hexdigest()}  {bin_path.name}\n")
    return len(meta)


def load_hot(path: Path | None, count: int):
    if path is None:
        return frozenset()
    groups: dict[int, dict[int, int]] = {}
    for line in path.read_text().splitlines():
        layer, expert, hits = map(int, line.split())
        if not (0 <= layer < LAYERS and 0 <= expert < EXPERTS and hits >= 0):
            raise ValueError("invalid Qwen4 hot profile row")
        groups.setdefault(layer, {})[expert] = hits
    return frozenset(
        (layer, expert)
        for layer, hits in groups.items()
        for expert in sorted(hits, key=lambda e: (-hits[e], e))[:count]
        if hits[expert] > 0
    )


def build_synthetic(root: Path, writer: Writer, expert_bits: int, hot_bits: int, proj_bits: int):
    hot = {(layer, e) for layer in range(LAYERS) for e in (0, 1)}
    for s in specs(expert_bits=expert_bits, hot_bits=hot_bits, hot=hot, proj_bits=proj_bits, include_norm=True):
        unit = s.bits == 0 and ("norm" in s.name)
        entries = ()
        if s.name == "emb":
            entries = ((1, 0, 1.0), (2, 0, -1.0))
        elif s.name == "head":
            entries = ((3, 0, 1.0),)
        elif s.name.endswith(".inject"):
            entries = tuple((stream, stream * HIDDEN, 0.25) for stream in range(HC_STREAMS))
        elif s.name.endswith(".router"):
            entries = tuple((e, 0, 1.0) for e in range(8)) + tuple((e, 0, -1.0) for e in range(8, 16))
        elif ".ff." in s.name and not s.name.endswith(".gate"):
            entries = ((0, 0, 1.0 / (32 if s.name.endswith(".d") else 64)),)
        elif ".e." in s.name:
            entries = ((0, 0, 1.0 / (32 if s.name.endswith(".d") else 64)),)
        writer.synthetic(s, entries=entries, unit=unit)
    writer.publish()
    (root / "hot.txt").write_text("".join(f"{layer} {e} {2 - e}\n" for layer in range(LAYERS) for e in (0, 1)))


_worker_ckpt: Qwen4Checkpoint | None = None


def _init_worker(path: Path, ablate_edit: Path | None = None, ablate_scale: float = 1.0):
    global _worker_ckpt
    _worker_ckpt = Qwen4Checkpoint(path, ablate_edit=ablate_edit, ablate_scale=ablate_scale)


def load_hot_json(path: Path | None):
    if path is None:
        return frozenset()
    data = json.loads(path.read_text())
    layers = data.get("layers", {})
    out = set()
    for layer_s, experts in layers.items():
        layer = int(layer_s)
        for e in experts:
            out.add((layer, int(e)))
    return frozenset(out)


def fwht_rows(x: np.ndarray) -> np.ndarray:
    """Deterministic orthonormal Walsh-Hadamard transform along the last axis."""
    n = x.shape[-1]
    if n <= 0 or (n & (n - 1)) != 0:
        raise ValueError(f"FWHT length must be a power of 2, got {n}")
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
    y *= np.float32(1.0 / np.sqrt(n))
    return y


def byte_count_per_channel(s: Spec) -> int:
    if not s.bits:
        return s.matrices * s.rows * s.cols * 4
    tiles = (s.rows + TILE - 1) // TILE
    k_pad = ((s.cols + 31) // 32) * 32
    return s.matrices * tiles * (1 + k_pad * s.bits // 32) * TILE * 4


def _optimal_i2_odd_scales(w: np.ndarray, mse_clip: bool) -> np.ndarray:
    """Per-row optimal scale for symmetric odd 2-bit grid {-3, -1, +1, +3} (w ≈ s * (2*q + 1))."""
    rows = w.shape[0]
    max_abs = np.max(np.abs(w), axis=1).astype(np.float32)
    if not mse_clip:
        return max_abs / np.float32(3.0)
    row_std = np.std(w, axis=1, dtype=np.float32)
    alphas = np.linspace(0.32, 0.72, 21, dtype=np.float32)
    best_err = np.full(rows, np.inf, dtype=np.float32)
    best_scale = max_abs / np.float32(3.0)
    for a in alphas:
        sc = row_std * a
        safe_sc = np.where(sc > 0, sc, np.float32(1.0))
        q = np.clip(np.floor(w / (np.float32(2.0) * safe_sc[:, None])), -2.0, 1.0)
        deq = (np.float32(2.0) * q + np.float32(1.0)) * sc[:, None]
        err = np.sum((w - deq) ** 2, axis=1)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale = np.where(better, sc, best_scale)
    for _ in range(2):
        safe_sc = np.where(best_scale > 0, best_scale, np.float32(1.0))
        q = np.clip(np.floor(w / (np.float32(2.0) * safe_sc[:, None])), -2.0, 1.0)
        lvl = np.float32(2.0) * q + np.float32(1.0)
        denom = np.sum(lvl * lvl, axis=1)
        num = np.sum(w * lvl, axis=1)
        refined = np.where((denom > 0) & (num > 0), num / np.where(denom > 0, denom, np.float32(1.0)), best_scale)
        best_scale = np.where(max_abs > 0, refined, np.float32(0.0))
    return best_scale


def gptq_per_channel(w: np.ndarray, bits: int, inverse_cholesky: np.ndarray,
                     mse_clip: bool = False, block_size: int = 128,
                     i2_odd: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel GPTQ in Hadamard space; inverse_cholesky is the upper Cholesky factor of H^-1."""
    rows, cols = w.shape
    if inverse_cholesky.shape != (cols, cols) or not np.isfinite(inverse_cholesky).all() or \
            np.any(np.diag(inverse_cholesky) <= 0):
        raise ValueError(f"invalid inverse Hessian Cholesky factor shape {inverse_cholesky.shape} for cols={cols}")
    if not np.isfinite(w).all():
        raise ValueError("non-finite GPTQ source weights")

    work = w.astype(np.float32, copy=True)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1
    use_odd = (bits == 2 and i2_odd)
    if use_odd:
        scales = _optimal_i2_odd_scales(work, mse_clip=mse_clip)
    else:
        max_scale = np.maximum(np.minimum(work.min(axis=1), 0) / qmin,
                               np.maximum(work.max(axis=1), 0) / qmax)
        if mse_clip and bits in (2, 4):
            alphas = (np.linspace(0.20, 0.95, 16, dtype=np.float32) if bits == 2 else
                      np.linspace(0.55, 1.00, 19, dtype=np.float32))
            best_err = np.full(rows, np.inf, dtype=np.float32)
            best_scale = max_scale.copy()
            for a in alphas:
                sc = max_scale * a
                safe_sc = np.where(sc > 0, sc, np.float32(1.0))
                q = np.clip(np.rint(work / safe_sc[:, None]), qmin, qmax)
                err = np.sum((work - q * sc[:, None]) ** 2, axis=1)
                better = err < best_err
                best_err = np.where(better, err, best_err)
                best_scale = np.where(better, sc, best_scale)
            scales = best_scale
        else:
            scales = max_scale

    safe = np.where(scales > 0, scales, np.float32(1.0))
    codes = np.zeros((rows, cols), dtype=np.int8)
    for begin in range(0, cols, block_size):
        end = min(begin + block_size, cols)
        errors = np.zeros((rows, end - begin), dtype=np.float32)
        for k in range(begin, end):
            if use_odd:
                code = np.clip(np.floor(work[:, k] / (np.float32(2.0) * safe)), -2.0, 1.0)
                codes[:, k] = code
                error = (work[:, k] - (np.float32(2.0) * code + np.float32(1.0)) * scales) / inverse_cholesky[k, k]
            else:
                code = np.clip(np.rint(work[:, k] / safe), qmin, qmax)
                codes[:, k] = code
                error = (work[:, k] - code * scales) / inverse_cholesky[k, k]
            errors[:, k - begin] = error
            if k + 1 < end:
                work[:, k + 1:end] -= error[:, None] * inverse_cholesky[k, k + 1:end]
        if end < cols:
            work[:, end:] -= errors @ inverse_cholesky[begin:end, end:]
    if not np.isfinite(work).all():
        raise ValueError("non-finite weight after per-channel GPTQ correction")
    return codes, scales


def gptq_vq4d_per_channel(w: np.ndarray, inverse_cholesky: np.ndarray | None,
                          block_size: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Per-channel 4D Vector Quantization (2.00 bpw, 256 int8 codewords) + 4D Block-GPTQ."""
    rows, cols = w.shape
    if cols % 4 != 0:
        raise ValueError(f"vq4d requires cols divisible by 4, got {cols}")
    if inverse_cholesky is not None:
        if inverse_cholesky.shape != (cols, cols) or not np.isfinite(inverse_cholesky).all() or \
                np.any(np.diag(inverse_cholesky) <= 0):
            raise ValueError(f"invalid inverse Hessian Cholesky factor shape {inverse_cholesky.shape} for cols={cols}")
    if not np.isfinite(w).all():
        raise ValueError("non-finite VQ4D source weights")

    work = w.astype(np.float32, copy=True)
    row_std = np.sqrt(np.mean(work * work, axis=1)).astype(np.float32)
    safe_std = np.where(row_std > 0, row_std, np.float32(1.0))
    work /= safe_std[:, None]

    indices = np.empty((rows, cols // 4), dtype=np.uint8)
    if inverse_cholesky is None:
        for b in range(0, cols, 4):
            blk = work[:, b:b + 4]
            scores = _VQ4D_C_NORM2[None, :] - np.float32(2.0) * (blk @ _VQ4D_C_T)
            indices[:, b >> 2] = np.argmin(scores, axis=1).astype(np.uint8)
    else:
        for begin in range(0, cols, block_size):
            end = min(begin + block_size, cols)
            deltas = np.zeros((rows, end - begin), dtype=np.float32)
            for b in range(begin, end, 4):
                blk = work[:, b:b + 4]
                scores = _VQ4D_C_NORM2[None, :] - np.float32(2.0) * (blk @ _VQ4D_C_T)
                idx = np.argmin(scores, axis=1).astype(np.uint8)
                indices[:, b >> 2] = idx
                err = blk - _VQ4D_C[idx]
                u_bb_inv = np.linalg.inv(inverse_cholesky[b:b + 4, b:b + 4]).astype(np.float32, copy=False)
                delta = err @ u_bb_inv
                deltas[:, b - begin:b - begin + 4] = delta
                if b + 4 < end:
                    work[:, b + 4:end] -= delta @ inverse_cholesky[b:b + 4, b + 4:end]
            if end < cols:
                work[:, end:] -= deltas @ inverse_cholesky[begin:end, end:]
        if not np.isfinite(work).all():
            raise ValueError("non-finite weight after 4D Block-GPTQ correction")

    scales = row_std / np.float32(VQ4D_SCALE)
    return indices, scales


def pack_matrix_per_channel(w: np.ndarray, bits: int, mse_clip: bool = False,
                            inverse_cholesky: np.ndarray | None = None,
                            i2_mode: int = 0) -> np.ndarray:
    rows, cols = w.shape
    if not np.isfinite(w).all():
        raise ValueError("non-finite source weights")
    tiles = (rows + TILE - 1) // TILE
    k_pad = ((cols + 31) // 32) * 32
    per_word = 32 // bits

    if bits == 2 and i2_mode == 2:
        idx_u8 = np.zeros((tiles * TILE, k_pad // 4), dtype=np.uint8)
        scales = np.zeros(tiles * TILE, dtype=np.float32)
        q_idx, sc = gptq_vq4d_per_channel(w, inverse_cholesky)
        idx_u8[:rows, :cols // 4] = q_idx
        scales[:rows] = sc
        u = idx_u8.reshape(tiles, TILE, k_pad // 16, 4).astype(np.uint32)
        words = u[..., 0] | (u[..., 1] << 8) | (u[..., 2] << 16) | (u[..., 3] << 24)
        payload = np.empty((tiles, 1 + k_pad // 16, TILE), dtype="<u4")
        payload[:, 0, :] = scales.astype("<f4", copy=False).view("<u4").reshape(tiles, TILE)
        payload[:, 1:, :] = words.transpose(0, 2, 1)
        return payload

    i2_odd = (i2_mode == 1)
    qmin, qmax = -(1 << (bits - 1)), (1 << (bits - 1)) - 1

    codes = np.zeros((tiles * TILE, k_pad), dtype=np.int8)
    scales = np.zeros(tiles * TILE, dtype=np.float32)
    if inverse_cholesky is not None:
        q, sc = gptq_per_channel(w, bits, inverse_cholesky, mse_clip=mse_clip, i2_odd=i2_odd)
        codes[:rows, :cols] = q
        scales[:rows] = sc
    else:
        padded = np.zeros((tiles * TILE, k_pad), dtype=np.float32)
        padded[:rows, :cols] = w

        if bits == 2 and i2_odd:
            scales = _optimal_i2_odd_scales(padded[:, :cols], mse_clip=mse_clip)
            safe = np.where(scales > 0, scales, np.float32(1.0))
            codes = np.clip(np.floor(padded / (np.float32(2.0) * safe[:, None])), -2.0, 1.0).astype(np.int8)
        else:
            max_scale = np.maximum(np.minimum(padded.min(axis=1), 0) / qmin,
                                   np.maximum(padded.max(axis=1), 0) / qmax)
            if mse_clip and bits == 4:
                alphas = np.linspace(0.55, 1.00, 19, dtype=np.float32)
                best_err = np.full(tiles * TILE, np.inf, dtype=np.float32)
                best_scale = max_scale.copy()
                active = padded[:, :cols]
                for a in alphas:
                    sc = max_scale * a
                    safe = np.where(sc > 0, sc, np.float32(1.0))
                    q = np.clip(np.rint(active / safe[:, None]), qmin, qmax)
                    err = np.sum((active - q * sc[:, None]) ** 2, axis=1)
                    better = err < best_err
                    best_err = np.where(better, err, best_err)
                    best_scale = np.where(better, sc, best_scale)
                scales = best_scale
            else:
                scales = max_scale

            safe = np.where(scales > 0, scales, np.float32(1.0))
            scaled = padded / safe[:, None]
            codes = np.clip(np.copysign(np.floor(np.abs(scaled) + 0.5), scaled), qmin, qmax).astype(np.int8)

    shape = (tiles, TILE, k_pad // per_word, per_word)
    mask = (1 << bits) - 1
    shifts = np.arange(per_word, dtype=np.uint32) * bits
    words = np.bitwise_or.reduce((codes.reshape(shape).astype(np.uint32) & mask) << shifts, axis=-1)
    payload = np.empty((tiles, 1 + k_pad // per_word, TILE), dtype="<u4")
    payload[:, 0, :] = scales.astype("<f4", copy=False).view("<u4").reshape(tiles, TILE)
    payload[:, 1:, :] = words.transpose(0, 2, 1)
    return payload


def _expert_payload(s: Spec, factor_path: Path | None, mse_clip: bool, hadamard: bool = False, i2_mode: int = 0):
    arr = _worker_ckpt.get(s)
    factor = load_factor(factor_path) if factor_path is not None else None
    if hadamard:
        chunks = []
        for m in range(s.matrices):
            w_rot = fwht_rows(arr[m])
            chunks.append(pack_matrix_per_channel(w_rot, s.bits, mse_clip=mse_clip, inverse_cholesky=factor, i2_mode=i2_mode).tobytes())
        return b"".join(chunks)
    return b"".join(quantized_chunks(s, arr, factor, mse_clip=mse_clip))


def convert(args):
    validate_config(args.checkpoint)
    hot = load_hot_json(args.hot_json) if args.hot_json else load_hot(args.hot_profile, args.hot_per_layer)
    ckpt = Qwen4Checkpoint(args.checkpoint, ablate_edit=args.ablate_edit, ablate_scale=args.ablate_scale)
    if args.ablate_edit:
        print(f"loaded {len(ckpt._ablate_edits)} directional ablation edits from {args.ablate_edit} (scale={args.ablate_scale})", flush=True)
    include_norm = "model.language_model.norm.weight" in ckpt.index
    i2_mode = 2 if args.i2_vq4d else (1 if args.i2_odd else 0)
    writer = Writer(args.output, checksum=True)
    if args.hadamard:
        if args.non_routed_hadamard:
            writer.lines = [
                "LINGPACK 2\n",
                "meta format xmx-hadamard-v2\n",
                "meta expert_quant per_channel\n",
                "meta non_routed_quant per_channel\n",
                f"meta hadamard_gate_up {HIDDEN}\n",
                f"meta hadamard_down {EXP_INTER}\n",
                f"meta hadamard_non_routed {HIDDEN}\n",
                f"meta hadamard_o_proj {GDN_V_WIDTH}\n",
                f"meta hadamard_shared_down {SHARED_INTER}\n",
            ]
        else:
            writer.lines = [
                "LINGPACK 2\n",
                "meta format xmx-hadamard-v1\n",
                "meta expert_quant per_channel\n",
                f"meta hadamard_gate_up {HIDDEN}\n",
                f"meta hadamard_down {EXP_INTER}\n",
            ]
        if i2_mode == 2:
            writer.lines.append("meta i2_grid vq4d\n")
        elif i2_mode == 1:
            writer.lines.append("meta i2_grid odd\n")
    pool = None
    pending = deque()
    last_layer = ""
    calibrated = 0

    def write_raw_payload(s: Spec, payload: bytes, expected_bytes: int):
        if len(payload) != expected_bytes:
            raise RuntimeError(f"wrong generated payload size: {s.name} ({len(payload)} != {expected_bytes})")
        offset = writer.offset()
        writer.write_bytes(payload)
        writer.add(s, offset)

    def flush_one():
        s, fut, expected = pending.popleft()
        write_raw_payload(s, fut.result(), expected)

    try:
        if args.jobs > 1:
            pool = ProcessPoolExecutor(
                max_workers=args.jobs,
                initializer=_init_worker,
                initargs=(args.checkpoint, args.ablate_edit, args.ablate_scale),
            )
        NON_ROUTED_PC_SUFFIXES = (
            ".attn.qkv", ".attn.z", ".attn.a", ".attn.b",
            ".attn.q_gate", ".attn.k", ".attn.v", ".attn.idx_qk",
            ".attn.o", ".ff.g", ".ff.u", ".ff.d",
        )
        for s in specs(args.expert_bits, args.hot_bits, hot, args.proj_bits,
                       include_norm=include_norm, non_routed_w4=args.non_routed_w4,
                       selective_nr_w4=args.selective_nr_w4, keep_gdn_o_w8=args.keep_gdn_o_w8,
                       keep_shared_w8=args.keep_shared_w8):
            layer = s.name.partition(".")[2].partition(".")[0] if s.name.startswith("l.") else s.name
            if last_layer != layer:
                print(f"packing {s.name} ...", flush=True)
                last_layer = layer
            factor_path = None
            is_expert = ".e." in s.name
            is_non_routed_pc = s.name.endswith(NON_ROUTED_PC_SUFFIXES)
            use_hadamard = bool(args.hadamard and (is_expert or (args.non_routed_hadamard and is_non_routed_pc)))
            if (is_expert or is_non_routed_pc) and s.bits in (2, 4):
                if args.hessian_dir:
                    cand = args.hessian_dir / (s.name + ".npy")
                    if not cand.is_file() and is_expert:
                        layer_name, _, proj = s.name.partition(".e.")
                        cand = args.hessian_dir / f"{layer_name}.{proj.rsplit('.', 1)[-1]}.npy"
                    if cand.is_file():
                        factor_path = cand
                        calibrated += 1
                if is_expert and factor_path is None and (args.require_gptq or (s.bits == 2 and not args.allow_uncalibrated_int2)):
                    raise ValueError(f"missing GPTQ factor for {s.name}")
            if pool is not None and is_expert:
                expected = byte_count_per_channel(s) if use_hadamard else byte_count(s)
                pending.append((s, pool.submit(_expert_payload, s, factor_path, args.mse_clip, use_hadamard, i2_mode), expected))
                if len(pending) >= 2 * args.jobs:
                    flush_one()
            else:
                while pending:
                    flush_one()
                factor = load_factor(factor_path) if factor_path is not None else None
                if use_hadamard:
                    arr = ckpt.get(s)
                    payload = b"".join(
                        pack_matrix_per_channel(fwht_rows(arr[m]), s.bits, mse_clip=args.mse_clip, inverse_cholesky=factor, i2_mode=i2_mode).tobytes()
                        for m in range(s.matrices)
                    )
                    write_raw_payload(s, payload, byte_count_per_channel(s))
                else:
                    writer.write(s, ckpt.get(s), factor, mse_clip=args.mse_clip)
        while pending:
            flush_one()
        writer.publish()
        if args.pack_sidecars:
            mtp_n = export_bf16_sidecar(ckpt, args.output, "mtp_bf16", "mtp.")
            vis_n = export_bf16_sidecar(ckpt, args.output, "vision_bf16", "model.visual.")
            print(f"exported BF16 sidecars: mtp={mtp_n} tensors, vision={vis_n} tensors", flush=True)
        if args.pack_quant_mtp:
            for mbits in (8, 4):
                mn = export_quant_mtp_sidecar(ckpt, args.output, mbits, mse_clip=args.mse_clip)
                print(f"exported quantized MTP sidecar mtp_w{mbits}: {mn} tensors", flush=True)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
        ckpt.close()
        writer.file.close()
    print(f"wrote {len(writer.lines) - 1} tensors ({calibrated} GPTQ) to {args.output}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint", type=Path, help="local Qwen/Qwen4-35B-A3B safetensors directory")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--synthetic", action="store_true", help="generate a full-shape 40-layer sparse test pack")
    cli.add_argument("--expert-bits", type=int, choices=[2, 4, 8], default=4)
    cli.add_argument("--hot-bits", type=int, choices=[4, 8], default=4)
    cli.add_argument("--proj-bits", type=int, choices=[2, 4, 8], default=8,
                     help="bit width for attention/HC/shared projections (use --mixed-projections if != 8)")
    cli.add_argument("--hot-profile", type=Path)
    cli.add_argument("--hot-json", type=Path, help="hot_experts.json specifying per-layer hot expert IDs")
    cli.add_argument("--hot-per-layer", type=int, default=EXPERTS)
    cli.add_argument("--hadamard", action="store_true",
                     help="apply Local Walsh-Hadamard rotation + group-less per-channel quantization to routed experts (LINGPACK 2)")
    cli.add_argument("--non-routed-hadamard", action="store_true",
                     help="also apply Per-Channel Hadamard quantization to att_proj/o_proj/shared_expert (xmx-hadamard-v2)")
    cli.add_argument("--non-routed-w4", action="store_true",
                     help="quantize large non-routed projections (qkv/z/q_gate/o_proj/shared) to INT4 for W4 speed tier")
    cli.add_argument("--selective-nr-w4", action="store_true",
                     help="quantize tolerant GDN (qkv/z/o_proj) and shared FFN to INT4 while keeping QSA/HC/head INT8")
    cli.add_argument("--keep-gdn-o-w8", action="store_true",
                     help="keep GDN out_proj (attn.o) at INT8 for maximum accuracy with --selective-nr-w4")
    cli.add_argument("--keep-shared-w8", action="store_true",
                     help="keep shared expert FFN (ff.g/u/d) at INT8 with --selective-nr-w4 or --non-routed-w4")
    cli.add_argument("--hessian-dir", type=Path, help="precomputed inverse-Hessian upper Cholesky factors (.npy)")
    cli.add_argument("--require-gptq", action="store_true")
    cli.add_argument("--mse-clip", action="store_true")
    cli.add_argument("--i2-odd", action="store_true",
                     help="use symmetric odd 2-bit grid {-3,-1,+1,+3} (w = s*(2q+1)) for per-channel INT2")
    cli.add_argument("--i2-vq4d", action="store_true",
                     help="use 4D Direct int8 LUT Vector Quantization (2.00 bpw, 256 codewords) + 4D Block-GPTQ")
    cli.add_argument("--allow-uncalibrated-int2", action="store_true")
    cli.add_argument("--pack-sidecars", action="store_true",
                     help="also export mtp_bf16.{bin,json} and vision_bf16.{bin,json}")
    cli.add_argument("--pack-quant-mtp", action="store_true",
                     help="also export mtp_w8.{bin,json} and mtp_w4.{bin,json} XMX sidecars")
    cli.add_argument("--only-quant-mtp", action="store_true",
                     help="export only mtp_w8 and mtp_w4 XMX sidecars from --checkpoint into --output")
    cli.add_argument("--ablate-edit", type=Path, default=None,
                     help="optional directional ablation edit.safetensors (<name>.B, <name>.s) applied in fp32 before quantization")
    cli.add_argument("--ablate-scale", type=float, default=1.0,
                     help="multiplier on edit.safetensors strength s (default: 1.0)")
    cli.add_argument("--jobs", type=int, default=1)
    args = cli.parse_args()

    if args.only_quant_mtp:
        if args.checkpoint is None:
            cli.error("--only-quant-mtp requires --checkpoint")
        args.output.mkdir(parents=True, exist_ok=True)
        ckpt = Qwen4Checkpoint(args.checkpoint)
        try:
            for mbits in (8, 4):
                mn = export_quant_mtp_sidecar(ckpt, args.output, mbits, mse_clip=args.mse_clip)
                print(f"exported quantized MTP sidecar mtp_w{mbits}: {mn} tensors", flush=True)
        finally:
            ckpt.close()
        return

    if args.synthetic == (args.checkpoint is not None):
        cli.error("choose either --synthetic or --checkpoint")
    if not 0 <= args.hot_per_layer <= EXPERTS:
        cli.error(f"--hot-per-layer must be in [0, {EXPERTS}]")
    if not 1 <= args.jobs <= 32:
        cli.error("--jobs must be in [1, 32]")
    if args.i2_odd and args.i2_vq4d:
        cli.error("--i2-odd and --i2-vq4d are mutually exclusive")
    if not args.synthetic and args.expert_bits == 2 and not (args.hessian_dir or args.allow_uncalibrated_int2):
        cli.error("int2 requires --hessian-dir or explicit --allow-uncalibrated-int2")

    try:
        if args.synthetic:
            build_synthetic(args.output, Writer(args.output), args.expert_bits, args.hot_bits, args.proj_bits)
            print(f"wrote synthetic Qwen4-35B-A3B pack (expert_bits={args.expert_bits}, proj_bits={args.proj_bits}) to {args.output}")
        else:
            convert(args)
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"qwen4_sycl_pack: {e}")


if __name__ == "__main__":
    main()
