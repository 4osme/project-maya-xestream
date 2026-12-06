#!/usr/bin/env python3
"""Run reproducible real-pack probes; keep model mounts read-only."""
import argparse
import json
import pathlib
import subprocess

CHAT = (
    "248045,846,198,47452,19087,417,22,15,18602,33,20,23,15,210812,28452,"
    "247206,172808,1710,159930,3950,44,96307,98096,175437,18232,1354,102005,"
    "5205,241456,246822,96833,5205,51901,68,246822,96833,15303,247991,52122,"
    "5205,24797,36,174635,15303,71376,99135,67813,29554,473,14,17655,99454,"
    "19054,150606,100821,196797,28452,241256,96754,151131,68798,1710,51025,"
    "5205,48,16451,18,13,20,12,18,20,33,6481,18,33,172060,24797,36,174635,"
    "28452,17,101184,15303,48213,15685,223685,16711,139476,5205,187323,160305,"
    "150501,110500,67813,113672,95909,247399,27279,247309,161148,247206,"
    "172808,1710,248046,198,248045,74455,198"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=pathlib.Path)
    parser.add_argument("--pack", default="/models/qwen4-35b-xmx")
    parser.add_argument("--image", default="localhost/ds4-arc:latest")
    parser.add_argument("--generate", default=64, type=int)
    parser.add_argument("--prompt-length", type=int, help="use synthetic IDs 1..N instead of chat")
    parser.add_argument("--modes", default="subbyte-no-mtp,subbyte-mtp")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--batch", default=256, type=int)
    parser.add_argument("--split", help="explicit layer split, e.g. 32,8")
    parser.add_argument("--gpus", help="GPU indices, e.g. 0 for B70 only")
    args = parser.parse_args()
    root = pathlib.Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True, exist_ok=True)
    tokens = CHAT if args.prompt_length is None else ",".join(map(str, range(1, args.prompt_length + 1)))
    results = {}
    for mode in args.modes.split(","):
        dot, mtp = mode.split("-", 1)
        cmd = [
            "podman", "run", "--rm", "--device", "/dev/dri",
            "-v", f"{root}:/work", "-v", f"{args.pack}:/pack:ro", "-w", "/work",
            args.image, "env", "ONEAPI_DEVICE_SELECTOR=level_zero:0,1",
            "./build-sycl/maya-qwen4-sycl", "--pack", "/pack", "--tokens", tokens,
            "--context", str(max(4096, len(tokens.split(",")) + args.generate + 2)),
            "--generate", str(args.generate), "--prefill-batch", str(args.batch),
            "--xmx-dot", dot, "--mtp" if mtp == "mtp" else "--no-mtp",
        ]
        if args.trace:
            cmd.append("--trace-mtp")
        if args.split:
            cmd.extend(["--layers-per-gpu", args.split])
        if args.gpus:
            cmd.extend(["--gpus", args.gpus])
        run = subprocess.run(cmd, text=True, capture_output=True)
        (args.output / f"{mode}.stdout").write_text(run.stdout)
        (args.output / f"{mode}.stderr").write_text(run.stderr)
        ids = list(map(int, run.stdout.split())) if run.returncode == 0 else []
        results[mode] = {"exit": run.returncode, "ids": ids, "command": cmd}
        print(mode, "exit=", run.returncode, flush=True)
        print("\n".join(line for line in run.stderr.splitlines() if line.startswith(("prefill ", "GPU "))), flush=True)
        if run.returncode:
            print(run.stderr[-4000:], flush=True)
    baseline = next(iter(results.values()))["ids"]
    for mode, result in results.items():
        prefix = 0
        for a, b in zip(baseline, result["ids"]):
            if a != b:
                break
            prefix += 1
        result["common_prefix"] = prefix
        print(mode, "common_prefix=", prefix, flush=True)
    (args.output / "results.json").write_text(json.dumps(results, indent=2) + "\n")
    return int(any(r["exit"] for r in results.values()))


if __name__ == "__main__":
    raise SystemExit(main())
