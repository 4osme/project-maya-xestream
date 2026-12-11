#!/usr/bin/env python3
"""Build Hadamard-space damped GPTQ inverse Cholesky factors from maya-qwen4-sycl captures."""

import argparse
import os
import re
from pathlib import Path

import numpy as np

WIDTHS = {
    "attn.qkv": 2048,
    "attn.o": 4096,
    "ff.g": 2048,
    "ff.d": 512,
    "d": 512,
}


def inverse_factor(q_path: Path, s_path: Path, width: int, damp: float) -> tuple[np.ndarray, int]:
    s = np.fromfile(s_path, dtype="<f4")
    n = len(s)
    if n == 0:
        raise ValueError(f"empty scale file: {s_path}")
    q_bytes = q_path.stat().st_size
    if q_bytes != n * width:
        raise ValueError(f"size mismatch for {q_path}: {q_bytes} != {n} * {width}")
    q = np.memmap(q_path, dtype=np.int8, mode="r", shape=(n, width))
    hessian = np.zeros((width, width), dtype=np.float64)
    for begin in range(0, n, 1024):
        end = min(begin + 1024, n)
        x = q[begin:end].astype(np.float64) * s[begin:end, None].astype(np.float64)
        hessian += x.T @ x
    hessian /= n
    strength = float(hessian.trace() / width)
    if not (np.isfinite(strength) and strength > 0):
        raise ValueError(f"non-positive activation energy for {q_path}")
    hessian.flat[::width + 1] += damp * strength
    chol = np.linalg.cholesky(hessian)
    inv = np.linalg.solve(chol, np.eye(width))
    return np.linalg.cholesky(inv.T @ inv).T.astype(np.float32), n


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--damp", type=float, default=0.01)
    args = parser.parse_args()
    if not np.isfinite(args.damp) or not 0 < args.damp <= 1:
        parser.error("--damp must be in (0, 1]")

    q_files = sorted(args.samples.glob("l.*.q.i8"))
    if not q_files:
        parser.error(f"no captured activations in {args.samples}")
    args.output.mkdir(parents=True, exist_ok=True)

    for q_path in q_files:
        stem = q_path.name[:-len(".q.i8")]
        m = re.fullmatch(r"l\.(\d+)\.(attn\.qkv|attn\.o|ff\.g|ff\.d|d)", stem)
        if m is None:
            print(f"skip unrecognized: {q_path.name}", flush=True)
            continue
        layer, kind = int(m[1]), m[2]
        width = WIDTHS[kind]
        s_path = args.samples / f"{stem}.s.f32"
        factor, n = inverse_factor(q_path, s_path, width, args.damp)
        out = args.output / f"{stem}.npy"
        np.save(out, factor, allow_pickle=False)
        # Share identical input Hessians via hardlinks
        links = []
        if kind == "attn.qkv":
            links.append(args.output / f"l.{layer}.attn.z.npy")
        elif kind == "ff.g":
            links.extend([
                args.output / f"l.{layer}.ff.u.npy",
                args.output / f"l.{layer}.g.npy",
                args.output / f"l.{layer}.u.npy",
            ])
        for dst in links:
            if dst.exists():
                dst.unlink()
            os.link(out, dst)
        print(f"{out.name}: {n} samples, width={width} (+{len(links)} links)", flush=True)


if __name__ == "__main__":
    main()
