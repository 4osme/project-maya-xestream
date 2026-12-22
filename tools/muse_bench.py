#!/usr/bin/env python3
"""
End-to-end benchmark & evaluation harness for Muse-Glimmer-1.5-30B XeStream-M on Intel Arc SYCL/XMX.
Supports comparing:
  - Reasoning strength (low=8, medium=32, high=256)
  - Thinking-budget & loop-guard (--max-think-tokens, --think-loop-guard)
  - NemoSand Layer-1 DeepSeek-V4.1 Engram grafting (--engram, --engram-shuffled)
  - Strata-style lossless n-gram lookup (--ngram-lookup) and MoE-4 top-k (--moe-top-k)
"""

import argparse
import re
import subprocess
import time
from tokenizers import Tokenizer

EFFORT_MAP = {"low": 8, "medium": 32, "high": 256, "xhigh": 512}

BENCH_PROMPTS = [
    {
        "id": "ja_math_inc_exc",
        "prompt": "1から100までの整数のうち、3の倍数でも5の倍数でもない数はいくつありますか？簡潔に答えてください。",
        "expect": ["53"],
        "category": "reasoning_ja",
    },
    {
        "id": "en_math_trains",
        "prompt": "A train travels 120 km in 1.5 hours, then 180 km in 2.5 hours. What is its average speed in km/h for the entire trip? Answer concisely.",
        "expect": ["75"],
        "category": "reasoning_en",
    },
    {
        "id": "en_logic_bats",
        "prompt": "A bat and a ball cost $1.10 in total. The bat costs $1.00 more than the ball. How much does the ball cost in cents? Answer with just the number and unit.",
        "expect": ["5 cents", "5¢", "$0.05", "5 cent"],
        "category": "reasoning_en",
    },
    {
        "id": "fact_engram_1",
        "prompt": "What is the chemical symbol for Tungsten and its atomic number? Answer concisely.",
        "expect": ["W", "74"],
        "require_all": True,
        "category": "factual",
    },
    {
        "id": "fact_engram_2",
        "prompt": "Who discovered penicillin and in what year? Answer concisely.",
        "expect": ["Fleming", "1928"],
        "require_all": True,
        "category": "factual",
    },
]


def format_chat(user_prompt: str, effort: str = "medium") -> str:
    strength = EFFORT_MAP[effort]
    return (
        "<|start|>system<|message|>"
        "You are a helpful AI assistant.\n\n"
        f"Reasoning strength: {strength}."
        "<|eot|>"
        "<|start|>user<|message|>"
        f"{user_prompt}"
        "<|eot|>"
        "<|start|>assistant to=self<|message|>"
    )


def run_one(tok: Tokenizer, prompt_text: str, extra_args: list[str], max_tokens: int, effort: str) -> dict:
    chat = format_chat(prompt_text, effort)
    ids = tok.encode(chat, add_special_tokens=False).ids
    # Prepend BOS (200000)
    ids_csv = ",".join(str(x) for x in ([200000] + ids))

    cmd = [
        "podman", "run", "--rm",
        "--device=/dev/dri",
        "-v", "/mnt/storage/muse1.5:/mnt/muse",
        "-v", "/models/ds4.1-v31:/mnt/ds4:ro",
        "localhost/ds4-arc:latest",
        "bash", "-lc",
        "source /opt/intel/oneapi/setvars.sh --force >/dev/null 2>&1 && "
        f"/mnt/muse/build-sycl/maya-muse-sycl /mnt/muse/pack-xestream-m-moe4 "
        f"--tokens {ids_csv} --max-tokens {max_tokens} --profile " + " ".join(extra_args),
    ]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    wall = time.time() - t0
    if p.returncode != 0:
        raise RuntimeError(f"maya-muse-sycl failed (rc={p.returncode}):\n{p.stderr[-1000:]}")

    gen_ids = []
    for line in p.stdout.splitlines():
        if line.startswith("GENERATED_IDS:"):
            raw = line.split(":", 1)[1].strip()
            if raw:
                gen_ids = [int(x) for x in raw.split(",")]
            break

    full_text = tok.decode(gen_ids, skip_special_tokens=False)
    # Split to=self vs to=user
    if "<|eom|>" in full_text:
        think_part, rest = full_text.split("<|eom|>", 1)
    else:
        think_part, rest = full_text, ""
    if "to=user<|message|>" in rest:
        ans_part = rest.split("to=user<|message|>", 1)[1]
    else:
        ans_part = rest
    ans_part = ans_part.replace("<|eot|>", "").replace("<|end_of_text|>", "").strip()

    # Parse stderr metrics
    decode_tps = 0.0
    decode_sec = 0.0
    think_toks = 0
    ans_toks = 0
    ngram_info = ""
    engram_info = ""
    for line in p.stderr.splitlines():
        m = re.search(r"Decode (\d+) tok in ([0-9.]+)s \(([0-9.]+) tok/s\) \| think=(\d+) answer=(\d+)", line)
        if m:
            decode_sec = float(m.group(2))
            decode_tps = float(m.group(3))
            think_toks = int(m.group(4))
            ans_toks = int(m.group(5))
        if "ngram=" in line:
            ngram_info = line.split("ngram=", 1)[1].strip()
        if "[muse-engram] calls=" in line:
            engram_info = line.strip()

    return {
        "wall_sec": wall,
        "decode_sec": decode_sec,
        "decode_tps": decode_tps,
        "think_toks": think_toks,
        "ans_toks": ans_toks,
        "total_gen": len(gen_ids),
        "think_text": think_part.strip(),
        "answer_text": ans_part,
        "ngram_info": ngram_info,
        "engram_info": engram_info,
        "stderr": p.stderr,
    }


def check_correct(item: dict, answer: str) -> bool:
    ans_l = answer.lower()
    if item.get("require_all"):
        return all(e.lower() in ans_l for e in item["expect"])
    return any(e.lower() in ans_l for e in item["expect"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--effort", default="medium", choices=list(EFFORT_MAP.keys()))
    ap.add_argument("--max-tokens", type=int, default=384)
    ap.add_argument("--max-think-tokens", type=int, default=0)
    ap.add_argument("--think-loop-guard", action="store_true")
    ap.add_argument("--ngram-lookup", type=int, default=0)
    ap.add_argument("--moe-top-k", type=int, default=4)
    ap.add_argument("--engram", action="store_true")
    ap.add_argument("--engram-shuffled", action="store_true")
    ap.add_argument("--engram-alpha", type=float, default=0.80)
    ap.add_argument("--engram-tau", type=float, default=0.05)
    ap.add_argument("--label", default="run")
    args = ap.parse_args()

    tok = Tokenizer.from_file("/mnt/storage/muse1.5/pack-xestream-m-moe4/tokenizer.json")
    extra = []
    if args.max_think_tokens > 0:
        extra += ["--max-think-tokens", str(args.max_think_tokens)]
    if args.think_loop_guard:
        extra += ["--think-loop-guard"]
    if args.ngram_lookup > 0:
        extra += ["--ngram-lookup", str(args.ngram_lookup)]
    if args.moe_top_k < 4:
        extra += ["--moe-top-k", str(args.moe_top_k)]
    if args.engram:
        extra += [
            "--engram-graft", "/mnt/muse/pack-xestream-m-moe4/engram_graft.bin",
            "--engram-table", "/mnt/ds4/engram_l1.q4_0",
            "--engram-alpha", str(args.engram_alpha),
            "--engram-tau", str(args.engram_tau),
        ]
        if args.engram_shuffled:
            extra += ["--engram-shuffled"]

    print(f"=== BENCH: {args.label} (effort={args.effort}, extra={' '.join(extra)}) ===")
    correct = 0
    tot_think = 0
    tot_gen = 0
    tot_decode_sec = 0.0
    for item in BENCH_PROMPTS:
        res = run_one(tok, item["prompt"], extra, args.max_tokens, args.effort)
        ok = check_correct(item, res["answer_text"])
        correct += int(ok)
        tot_think += res["think_toks"]
        tot_gen += res["total_gen"]
        tot_decode_sec += res["decode_sec"]
        ans_short = res["answer_text"].replace("\n", " ")[:80]
        print(
            f"  [{ 'OK' if ok else 'NG' }] {item['id']:16s} | think={res['think_toks']:3d} gen={res['total_gen']:3d} "
            f"| {res['decode_tps']:5.2f} tok/s ({res['decode_sec']:.2f}s) | ans={ans_short!r}"
        )
        if res["ngram_info"]:
            print(f"       ngram={res['ngram_info']}")
        if res["engram_info"]:
            print(f"       {res['engram_info']}")

    sec_per_correct = tot_decode_sec / max(correct, 1)
    print(
        f"SUMMARY [{args.label}]: acc={correct}/{len(BENCH_PROMPTS)} "
        f"| mean_think={tot_think/len(BENCH_PROMPTS):.1f} | mean_gen={tot_gen/len(BENCH_PROMPTS):.1f} "
        f"| total_decode={tot_decode_sec:.2f}s | sec/correct={sec_per_correct:.2f}s\n"
    )


if __name__ == "__main__":
    main()
