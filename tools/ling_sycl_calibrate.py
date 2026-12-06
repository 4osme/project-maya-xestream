#!/usr/bin/env python3
"""Build layer-shared damped GPTQ factors from native Ling activation captures."""

import argparse
import os
import re
from pathlib import Path

import numpy as np

from ling_sycl_pack import EXP_INTER, HIDDEN, LAYERS


def inverse_factor(samples, damp):
    if samples.ndim != 2 or not samples.shape[0] or not np.isfinite(samples).all():
        raise ValueError("expected a nonempty finite activation matrix")
    hessian = np.zeros((samples.shape[1], samples.shape[1]), dtype=np.float64)
    for begin in range(0, len(samples), 1024):
        x = np.asarray(samples[begin:begin + 1024], dtype=np.float64)
        hessian += x.T @ x
    hessian /= len(samples)
    strength = float(hessian.trace() / hessian.shape[0])
    if not strength > 0:
        raise ValueError("zero activation energy; use a representative calibration corpus")
    hessian.flat[::hessian.shape[0] + 1] += damp * strength
    chol = np.linalg.cholesky(hessian)
    inv = np.linalg.solve(chol, np.eye(len(chol)))
    return np.linalg.cholesky(inv.T @ inv).T.astype(np.float32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--damp", type=float, default=0.01)
    args = parser.parse_args()
    if not np.isfinite(args.damp) or not 0 < args.damp <= 1:
        parser.error("--damp must be in (0, 1]")
    files = sorted(args.samples.glob("l.*.f32"))
    if not files:
        parser.error("no captured activations")
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        parser.error("factor output must be empty")
    for path in files:
        m = re.fullmatch(r"l\.(\d+)\.([gd])\.f32", path.name)
        if m is None or not 2 <= int(m[1]) < LAYERS:
            parser.error(f"unrecognized sample file: {path.name}")
        width = HIDDEN if m[2] == "g" else EXP_INTER
        row_bytes = width * 4
        length = path.stat().st_size
        if not length or length % row_bytes:
            parser.error(f"invalid activation rows: {path.name}")
        samples = np.memmap(path, dtype="<f4", mode="r", shape=(length // row_bytes, width))
        factor = inverse_factor(samples, args.damp)
        output = args.output / (path.stem + ".npy")
        np.save(output, factor, allow_pickle=False)
        if m[2] == "g":  # gate and up have the same input
            os.link(output, args.output / f"l.{m[1]}.u.npy")
        print(f"{output.name}: {len(samples)} samples, width={width}", flush=True)


if __name__ == "__main__":
    main()
