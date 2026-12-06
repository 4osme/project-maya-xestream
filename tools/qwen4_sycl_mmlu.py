#!/usr/bin/env python3
"""Fast MMLU evaluator for maya-qwen4-sycl using --eval-stdin persistent process."""

import argparse
import json
import shlex
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path

import tiktoken
from tiktoken.load import load_tiktoken_bpe
from datasets import load_dataset


PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


def load_qwen4_encoding(pack_dir: Path) -> tiktoken.Encoding:
    vocab_file = pack_dir / "tiktoken.model"
    cfg = json.loads((pack_dir / "tokenizer_config.json").read_text())
    added = cfg.get("added_tokens_decoder", {})
    known_specials = {int(k): v["content"] for k, v in added.items()}
    mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
    first_special = len(mergeable_ranks)
    special_tokens = {
        known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
        for tid in range(first_special, first_special + 276)
    }
    return tiktoken.Encoding(
        name="qwen4",
        pat_str=PAT_STR,
        mergeable_ranks=mergeable_ranks,
        special_tokens=special_tokens,
    )


LETTERS = ["A", "B", "C", "D"]


def format_mmlu_item(ex: dict, include_answer: bool = False) -> str:
    lines = [ex["question"].strip()]
    for letter, choice in zip(LETTERS, ex["choices"]):
        lines.append(f"{letter}. {choice.strip()}")
    if include_answer:
        lines.append(f"Answer: {LETTERS[ex['answer']]}")
    else:
        lines.append("Answer:")
    return "\n".join(lines)


def build_5shot_prompt(subject: str, dev_examples: list[dict], test_ex: dict) -> str:
    pretty = subject.replace("_", " ")
    header = f"The following are multiple choice questions (with answers) about {pretty}.\n\n"
    shots = "\n\n".join(format_mmlu_item(e, include_answer=True) for e in dev_examples[:5])
    q = format_mmlu_item(test_ex, include_answer=False)
    return f"{header}{shots}\n\n{q}"


def build_chat_prompt(subject: str, test_ex: dict) -> str:
    pretty = subject.replace("_", " ")
    q = format_mmlu_item(test_ex, include_answer=False)
    user_msg = (
        f"Answer the following multiple choice question about {pretty}. "
        f"Reply with only the single letter (A, B, C, or D).\n\n{q}"
    )
    return (
        "<|im_start|>user\n"
        f"{user_msg}<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def stratified_sample(ds, total_n: int) -> list[dict]:
    by_subj = defaultdict(list)
    for row in ds:
        by_subj[row["subject"]].append(row)
    subjects = sorted(by_subj.keys())
    selected = []
    idx = 0
    while len(selected) < total_n:
        added_any = False
        for s in subjects:
            if idx < len(by_subj[s]):
                selected.append(by_subj[s][idx])
                added_any = True
                if len(selected) >= total_n:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--mode", choices=["5shot", "chat"], default="5shot")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--device-selector", default="level_zero:gpu")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--podman-image", default="localhost/ds4-arc:latest")
    ap.add_argument("--work-dir", default="/home/underdone/project-maya")
    args = ap.parse_args()

    enc = load_qwen4_encoding(args.pack)
    choice_strs = [" A", " B", " C", " D"] if args.mode == "5shot" else ["A", "B", "C", "D"]
    choice_ids = [enc.encode(s, allowed_special="all")[0] for s in choice_strs]
    choice_str_csv = ",".join(str(x) for x in choice_ids)

    test_ds = load_dataset("cais/mmlu", "all", split="test")
    dev_by_subj = defaultdict(list)
    if args.mode == "5shot":
        dev_ds = load_dataset("cais/mmlu", "all", split="dev")
        for row in dev_ds:
            dev_by_subj[row["subject"]].append(row)

    samples = stratified_sample(test_ds, args.limit)
    print(f"Loaded {len(samples)} stratified MMLU questions (mode={args.mode}, choices={choice_strs} -> {choice_ids})", flush=True)

    cmd = [
        "podman", "run", "--rm", "-i",
        "--device", "/dev/dri",
        "-e", f"ONEAPI_DEVICE_SELECTOR={args.device_selector}",
        "-v", f"{args.work_dir}:/work",
        "-v", f"{args.pack}:/pack:ro",
        "-w", "/work",
        args.podman_image,
        "./build-sycl/maya-qwen4-sycl",
        "--pack", "/pack",
        "--eval-stdin",
        "--no-mtp",
        "--no-vision",
        "--context", "4096",
        "--prefill-batch", "512",
        "--xmx-dot", "subbyte",
        *shlex.split(args.extra_args),
    ]

    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=sys.stderr,
        text=True,
        bufsize=1,
    )

    ready = proc.stdout.readline().strip()
    if ready != "READY":
        proc.kill()
        raise RuntimeError(f"Expected READY from maya-qwen4-sycl, got: {ready!r}")

    t0 = time.monotonic()
    correct_choice = 0
    correct_top1 = 0
    for i, ex in enumerate(samples, 1):
        if args.mode == "5shot":
            prompt_text = build_5shot_prompt(ex["subject"], dev_by_subj[ex["subject"]], ex)
        else:
            prompt_text = build_chat_prompt(ex["subject"], ex)
        toks = enc.encode(prompt_text, allowed_special="all")
        if len(toks) > 4000:
            toks = toks[-4000:]
        req = f"CHOICE {choice_str_csv} | {','.join(str(t) for t in toks)}\n"
        proc.stdin.write(req)
        proc.stdin.flush()
        resp = proc.stdout.readline().strip()
        parts = resp.split()
        if len(parts) != 5:
            raise RuntimeError(f"Unexpected response at item {i}: {resp!r}")
        scores = [float(x) for x in parts[:4]]
        top1 = int(parts[4])
        pred = max(range(4), key=lambda k: scores[k])
        if pred == ex["answer"]:
            correct_choice += 1
        if top1 == choice_ids[ex["answer"]]:
            correct_top1 += 1
        if i % 50 == 0 or i == len(samples):
            dt = time.monotonic() - t0
            print(
                f"[{i}/{len(samples)}] acc={correct_choice/i*100:.2f}% "
                f"(top1={correct_top1/i*100:.2f}%) elapsed={dt:.1f}s ({i/dt:.2f} q/s)",
                flush=True,
            )

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()
    print(
        f"FINAL mode={args.mode} n={len(samples)} "
        f"acc={correct_choice}/{len(samples)} ({correct_choice/len(samples)*100:.2f}%) "
        f"top1={correct_top1}/{len(samples)} ({correct_top1/len(samples)*100:.2f}%)",
        flush=True,
    )


if __name__ == "__main__":
    main()
