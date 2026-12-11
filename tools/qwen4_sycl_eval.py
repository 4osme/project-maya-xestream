#!/usr/bin/env python3
"""Multi-benchmark apples-to-apples evaluator for maya-qwen4-sycl (--eval-stdin)."""

import argparse
import json
import os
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
LETTERS = ["A", "B", "C", "D"]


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


def format_mmlu_item(ex: dict, include_answer: bool = False) -> str:
    lines = [ex["question"].strip()]
    for letter, choice in zip(LETTERS, ex["choices"]):
        lines.append(f"{letter}. {choice.strip()}")
    lines.append(f"Answer: {LETTERS[ex['answer']]}" if include_answer else "Answer:")
    return "\n".join(lines)


def stratified_mmlu(ds, total_n: int) -> list[dict]:
    by_subj = defaultdict(list)
    for row in ds:
        by_subj[row["subject"]].append(row)
    subjects = sorted(by_subj.keys())
    selected = []
    idx = 0
    while len(selected) < total_n:
        added = False
        for s in subjects:
            if idx < len(by_subj[s]):
                selected.append(by_subj[s][idx])
                added = True
                if len(selected) >= total_n:
                    break
        if not added:
            break
        idx += 1
    return selected


def build_tasks() -> dict[str, tuple[list[str], list[tuple[str, int]]]]:
    tasks = {}

    # 1) MMLU 5-shot (570 stratified = 10 per subject across all 57 subjects)
    mmlu_test = load_dataset("cais/mmlu", "all", split="test")
    mmlu_dev = load_dataset("cais/mmlu", "all", split="dev")
    dev_by_subj = defaultdict(list)
    for row in mmlu_dev:
        dev_by_subj[row["subject"]].append(row)

    items_5shot = []
    for ex in stratified_mmlu(mmlu_test, 570):
        pretty = ex["subject"].replace("_", " ")
        header = f"The following are multiple choice questions (with answers) about {pretty}.\n\n"
        shots = "\n\n".join(format_mmlu_item(e, True) for e in dev_by_subj[ex["subject"]][:5])
        q = format_mmlu_item(ex, False)
        items_5shot.append((f"{header}{shots}\n\n{q}", ex["answer"]))
    tasks["mmlu_5shot"] = ([" A", " B", " C", " D"], items_5shot)

    # 2) MMLU 0-shot Chat (300 stratified, thinking off)
    items_chat = []
    for ex in stratified_mmlu(mmlu_test, 300):
        pretty = ex["subject"].replace("_", " ")
        q = format_mmlu_item(ex, False)
        user_msg = (
            f"Answer the following multiple choice question about {pretty}. "
            f"Reply with only the single letter (A, B, C, or D).\n\n{q}"
        )
        prompt = (
            "<|im_start|>user\n"
            f"{user_msg}<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n"
        )
        items_chat.append((prompt, ex["answer"]))
    tasks["mmlu_chat"] = (["A", "B", "C", "D"], items_chat)

    # 3) ARC-Challenge (300 test questions, 4-choice A/B/C/D)
    arc_test = load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test")
    items_arc = []
    for ex in arc_test:
        labels = ex["choices"]["label"]
        texts = ex["choices"]["text"]
        if len(labels) != 4:
            continue
        ans_key = ex["answerKey"]
        if ans_key not in labels:
            continue
        ans_idx = labels.index(ans_key)
        lines = [f"Question: {ex['question'].strip()}"]
        for letter, text in zip(LETTERS, texts):
            lines.append(f"{letter}. {text.strip()}")
        lines.append("Answer:")
        items_arc.append(("\n".join(lines), ans_idx))
        if len(items_arc) >= 300:
            break
    tasks["arc_challenge"] = ([" A", " B", " C", " D"], items_arc)

    # 4) HellaSwag (300 validation questions, 4-choice A/B/C/D)
    hs_val = load_dataset("Rowan/hellaswag", split="validation")
    items_hs = []
    for ex in hs_val:
        endings = ex["endings"]
        if len(endings) != 4 or ex["label"] not in ("0", "1", "2", "3"):
            continue
        ans_idx = int(ex["label"])
        lines = [
            "Choose the most plausible continuation (A, B, C, or D) for the following scenario.",
            f"Context: {ex['ctx'].strip()}",
        ]
        for letter, end in zip(LETTERS, endings):
            lines.append(f"{letter}. {end.strip()}")
        lines.append("Answer:")
        items_hs.append(("\n".join(lines), ans_idx))
        if len(items_hs) >= 300:
            break
    tasks["hellaswag"] = ([" A", " B", " C", " D"], items_hs)

    return tasks


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", type=Path, required=True)
    ap.add_argument("--ple-path", type=Path, default=None)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--device-selector", default="level_zero:gpu")
    ap.add_argument("--extra-args", default="")
    ap.add_argument("--podman-image", default="localhost/ds4-arc:latest")
    ap.add_argument("--work-dir", default="/home/underdone/project-maya")
    args = ap.parse_args()

    enc = load_qwen4_encoding(args.pack)
    tasks = build_tasks()
    print(f"Prepared {len(tasks)} benchmarks for {args.label}: "
          + ", ".join(f"{k}={len(v[1])}" for k, v in tasks.items()), flush=True)

    cmd = [
        "podman", "run", "--rm", "-i",
        "--device", "/dev/dri",
        "-e", f"ONEAPI_DEVICE_SELECTOR={args.device_selector}",
        "-v", f"{args.work_dir}:/work",
        "-v", f"{args.pack}:/pack:ro",
    ]
    if args.ple_path is not None:
        cmd += ["-v", f"{args.ple_path}:/ple:ro"]
    if os.environ.get("MAYA_NO_BF16_STREAMS"):
        cmd += ["-e", "MAYA_NO_BF16_STREAMS=1"]
    cmd += [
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
    ]
    if args.ple_path is not None:
        cmd += ["--ple-path", "/ple"]
    cmd += shlex.split(args.extra_args)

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

    results = {"label": args.label, "pack": str(args.pack), "benchmarks": {}}
    for tname, (choice_strs, items) in tasks.items():
        choice_ids = [enc.encode(s, allowed_special="all")[0] for s in choice_strs]
        choice_csv = ",".join(str(x) for x in choice_ids)
        t0 = time.monotonic()
        correct = 0
        correct_top1 = 0
        for i, (prompt, ans) in enumerate(items, 1):
            toks = enc.encode(prompt, allowed_special="all")
            if len(toks) > 4000:
                toks = toks[-4000:]
            proc.stdin.write(f"CHOICE {choice_csv} | {','.join(str(t) for t in toks)}\n")
            proc.stdin.flush()
            resp = proc.stdout.readline().strip().split()
            if len(resp) != 5:
                raise RuntimeError(f"Bad response at {tname}[{i}]: {resp!r}")
            scores = [float(x) for x in resp[:4]]
            top1 = int(resp[4])
            pred = max(range(4), key=lambda k: scores[k])
            if pred == ans:
                correct += 1
            if top1 == choice_ids[ans]:
                correct_top1 += 1
            if i % 100 == 0 or i == len(items):
                dt = time.monotonic() - t0
                print(
                    f"[{args.label} {tname} {i}/{len(items)}] "
                    f"acc={correct/i*100:.2f}% top1={correct_top1/i*100:.2f}% ({dt:.1f}s)",
                    flush=True,
                )
        results["benchmarks"][tname] = {
            "n": len(items),
            "correct": correct,
            "acc": correct / len(items) * 100.0,
            "top1_correct": correct_top1,
            "top1_acc": correct_top1 / len(items) * 100.0,
        }

    proc.stdin.write("QUIT\n")
    proc.stdin.flush()
    proc.wait()

    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(results, indent=2) + "\n")
    print(f"Saved results to {args.out_json}", flush=True)


if __name__ == "__main__":
    main()
