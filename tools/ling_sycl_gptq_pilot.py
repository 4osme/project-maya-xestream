#!/usr/bin/env python3
"""Create a copy-on-write Ling pack for an end-to-end GPTQ expert pilot."""

import argparse
import fcntl
import sys
from pathlib import Path

import numpy as np

from ling_sycl_pack import Checkpoint, EXPERTS, LAYERS, byte_count, pack_matrix, specs, validate_config


FICLONE = 0x40049409  # Linux _IOW(0x94, 9, int)


def read_index(root):
    lines = (root / "index.txt").read_text().splitlines()
    if not lines or lines[0] != "LINGPACK 1":
        raise ValueError("expected a LINGPACK 1 base")
    index = {}
    for line in lines[1:]:
        name, *data = line.split()
        if len(data) != 5 or name in index:
            raise ValueError(f"invalid base index row: {name}")
        index[name] = tuple(map(int, data))
    return index


def convert(args):
    selected = {tuple(map(int, entry.split(":"))) for entry in args.expert}
    if any(not (2 <= layer < LAYERS and 0 <= expert < EXPERTS) for layer, expert in selected):
        raise ValueError("--expert requires a trunk MoE layer and expert, e.g. 38:42")
    if args.output.resolve() == args.base.resolve():
        raise ValueError("pilot requires a separate output directory")
    validate_config(args.checkpoint)
    index = read_index(args.base)
    chosen = {}
    for s in specs():
        name = s.name.split(".")
        if len(name) == 5 and name[2] == "e" and (int(name[1]), int(name[3])) in selected:
            chosen[s.name] = s
    if len(chosen) != 3 * len(selected):
        raise ValueError("missing expert projections")
    # Reject alias offsets (including synthetic shared tensors): writing an
    # expert must not silently alter other tensors in the cloned pack.
    offsets = sorted((record[-1], name) for name, record in index.items())
    length = (args.base / "weights.bin").stat().st_size
    bounds = {name: (offsets[i + 1][0] if i + 1 < len(offsets) else length)
              for i, (_, name) in enumerate(offsets)}
    aliases = {a[0] for a, b in zip(offsets, offsets[1:]) if a[0] == b[0]}
    factors = {}
    for name, s in chosen.items():
        bits, matrices, rows, cols, offset = index[name]
        if (bits, matrices, rows, cols) != (4, s.matrices, s.rows, s.cols) or offset in aliases or \
                offset < 0 or offset % 64 or offset + byte_count(s) > bounds[name]:
            raise ValueError(f"pilot requires a non-aliased int4 base tensor: {name}")
        factor = args.hessian_dir / (name + ".npy")
        if not factor.is_file():
            layer, path = name.split(".e.")
            factor = args.hessian_dir / f"{layer}.{path.rsplit('.', 1)[-1]}.npy"
        if not factor.is_file():
            raise ValueError(f"missing GPTQ factor for {name}")
        factors[name] = factor
    args.output.mkdir(parents=True, exist_ok=True)
    if any(args.output.iterdir()):
        raise ValueError("pilot output must be empty")
    checkpoint = Checkpoint(args.checkpoint)
    written = 0
    try:
        with (args.base / "weights.bin").open("rb") as original, (args.output / "weights.bin").open("xb") as target:
            try:
                fcntl.ioctl(target, FICLONE, original.fileno())
            except OSError as e:
                raise ValueError("pilot requires reflink support on the same filesystem as the base pack") from e
            for name, spec in chosen.items():
                weight = checkpoint.get(spec)[0]
                factor = np.load(factors[name], allow_pickle=False)
                payload = pack_matrix(weight, spec.bits, factor).tobytes()
                if len(payload) != byte_count(spec):
                    raise RuntimeError(f"wrong GPTQ payload size for {name}")
                target.seek(index[name][-1])
                target.write(payload)
                written += len(payload)
                print(f"GPTQ {name}: {len(payload)} bytes", flush=True)
        (args.output / "index.txt").write_bytes((args.base / "index.txt").read_bytes())
    finally:
        checkpoint.close()
    print(f"GPTQ pilot: {len(chosen)} tensors, {written} modified payload bytes; base left intact")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path, help="native int4 pack to reflink")
    parser.add_argument("--checkpoint", required=True, type=Path, help="original HF checkpoint")
    parser.add_argument("--hessian-dir", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--expert", action="append", required=True, metavar="LAYER:EXPERT")
    args = parser.parse_args()
    try:
        convert(args)
    except (OSError, KeyError, ValueError) as e:
        sys.exit(f"ling_sycl_gptq_pilot: {e}")


if __name__ == "__main__":
    main()
