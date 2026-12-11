#!/usr/bin/env python3
"""ISTA-DASLab GSQ-RCO-eval compatible runner for AIME25, GPQA-Diamond, and LiveCodeBench v6.

Uses OpenAI-compatible server (serve/qwen4_sycl_server.py) with:
  - reasoning_effort="xhigh"
  - temperature=1.0, top_p=1.0, max_tokens=128000
  - AIME25: avg@10 (30 problems x 10)
  - GPQA-Diamond: n=3 (198 problems x 3)
  - LiveCodeBench v6: n=3 (175 problems x 3)
Supports JSONL checkpointing / resume per problem.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import sys
import time
from pathlib import Path

from datasets import load_dataset
from huggingface_hub import hf_hub_download
from openai import OpenAI


def extract_boxed(text: str) -> str | None:
    if not text:
        return None
    matches = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if matches:
        return matches[-1].strip()
    m = re.findall(r"(?:answer is|final answer[:\s]*)\s*([0-9]+)", text, re.IGNORECASE)
    if m:
        return m[-1].strip()
    return None


def normalize_int_answer(s: str | None) -> str | None:
    if s is None:
        return None
    s = s.strip().replace(",", "").lstrip("0") or "0"
    m = re.search(r"-?\d+", s)
    return m.group(0) if m else s


def extract_mc_choice(text: str) -> str | None:
    if not text:
        return None
    boxed = re.findall(r"\\boxed\{([^{}]*(?:\{[^{}]*\}[^{}]*)*)\}", text)
    if boxed:
        inner = re.sub(r"\\(?:text|mathrm|mathbf|textbf|boldsymbol|mathrm)\{([^}]*)\}", r"\1", boxed[-1]).strip()
        m = re.match(r"^\(?([ABCD])(?:\)|\.|\b)", inner, re.IGNORECASE)
        if m:
            return m.group(1).upper()
        m = re.search(r"\b([ABCD])\b", inner, re.IGNORECASE)
        if m:
            return m.group(1).upper()
    for pat in (
        r"(?:Answer|answer|final answer|choice)\s*[:\-is]*\s*\*{0,2}\(?([ABCD])\)?\*{0,2}\b",
        r"\b([ABCD])\b\s*$",
    ):
        m = re.findall(pat, text.strip())
        if m:
            return m[-1].upper()
    return None


def extract_python_code(text: str) -> str:
    if not text:
        return ""
    blocks = re.findall(r"```(?:python)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    if blocks:
        return blocks[-1].strip()
    return text.strip()


def load_done(jsonl_path: Path) -> dict[str, dict]:
    done = {}
    if jsonl_path.is_file():
        for line in jsonl_path.read_text().splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            done[str(row["id"])] = row
    return done


def run_aime25(client: OpenAI, model: str, out_dir: Path, n_samples: int, max_tokens: int):
    ds = load_dataset("math-ai/aime25", split="test")
    out_path = out_dir / "aime25.jsonl"
    done = load_done(out_path)
    print(f"[AIME25] total={len(ds)}, already_done={len(done)}, n={n_samples}", flush=True)

    with out_path.open("a") as f:
        for idx, ex in enumerate(ds):
            qid = str(ex.get("id", idx))
            if qid in done:
                continue
            prompt = (
                f"{ex['problem'].strip()}\n\n"
                "Please reason step by step, and put your final answer within \\boxed{}."
            )
            t0 = time.monotonic()
            gold = normalize_int_answer(str(ex["answer"]))
            hits = 0
            preds = []
            for _s in range(n_samples):
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                    top_p=1.0,
                    n=1,
                    max_tokens=max_tokens,
                    extra_body={"reasoning_effort": "xhigh"},
                )
                pred = normalize_int_answer(extract_boxed(resp.choices[0].message.content or ""))
                preds.append(pred)
                if pred is not None and pred == gold:
                    hits += 1
            acc = hits / n_samples
            rec = {"id": qid, "gold": gold, "preds": preds, "hits": hits, "n": n_samples, "acc": acc, "sec": round(time.monotonic() - t0, 1)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[qid] = rec
            avg_so_far = sum(r["acc"] for r in done.values()) / len(done) * 100.0
            print(f"[AIME25 {len(done)}/{len(ds)}] id={qid} hits={hits}/{n_samples} avg={avg_so_far:.2f}% ({rec['sec']}s)", flush=True)

    score = sum(r["acc"] for r in done.values()) / len(ds) * 100.0
    print(f"[AIME25 FINAL] avg@{n_samples} = {score:.2f}% ({len(done)}/{len(ds)})", flush=True)
    return score


def run_gpqa_diamond(client: OpenAI, model: str, out_dir: Path, n_samples: int, max_tokens: int):
    ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
    out_path = out_dir / "gpqa_diamond.jsonl"
    done = load_done(out_path)
    print(f"[GPQA-Diamond] total={len(ds)}, already_done={len(done)}, n={n_samples}", flush=True)

    rng = random.Random(42)
    letters = ["A", "B", "C", "D"]
    with out_path.open("a") as f:
        for idx, ex in enumerate(ds):
            qid = str(idx)
            choices = [
                ex["Correct Answer"].strip(),
                ex["Incorrect Answer 1"].strip(),
                ex["Incorrect Answer 2"].strip(),
                ex["Incorrect Answer 3"].strip(),
            ]
            order = [0, 1, 2, 3]
            rng.shuffle(order)
            gold = letters[order.index(0)]
            if qid in done:
                continue
            q_lines = [ex["Question"].strip(), ""]
            for l_i, orig_i in enumerate(order):
                q_lines.append(f"{letters[l_i]}) {choices[orig_i]}")
            q_lines.append("\nPut your final choice letter (A, B, C, or D) within \\boxed{}.")
            prompt = "\n".join(q_lines)

            t0 = time.monotonic()
            hits = 0
            preds = []
            for _s in range(n_samples):
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                    top_p=1.0,
                    n=1,
                    max_tokens=max_tokens,
                    extra_body={"reasoning_effort": "xhigh"},
                )
                pred = extract_mc_choice(resp.choices[0].message.content or "")
                preds.append(pred)
                if pred == gold:
                    hits += 1
            acc = hits / n_samples
            rec = {"id": qid, "gold": gold, "preds": preds, "hits": hits, "n": n_samples, "acc": acc, "sec": round(time.monotonic() - t0, 1)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[qid] = rec
            avg_so_far = sum(r["acc"] for r in done.values()) / len(done) * 100.0
            print(f"[GPQA-D {len(done)}/{len(ds)}] id={qid} hits={hits}/{n_samples} avg={avg_so_far:.2f}% ({rec['sec']}s)", flush=True)

    score = sum(r["acc"] for r in done.values()) / len(ds) * 100.0
    print(f"[GPQA-D FINAL] pass@1 (n={n_samples}) = {score:.2f}% ({len(done)}/{len(ds)})", flush=True)
    return score


def run_lcb_v6(client: OpenAI, model: str, out_dir: Path, n_samples: int, max_tokens: int, lcb_repo: Path):
    sys.path.insert(0, str(lcb_repo))
    from lcb_runner.evaluation.compute_code_generation_metrics import check_correctness

    p = hf_hub_download("livecodebench/code_generation_lite", "test6.jsonl", repo_type="dataset")
    rows = [json.loads(line) for line in open(p)]
    out_path = out_dir / "lcb_v6.jsonl"
    done = load_done(out_path)
    print(f"[LCB v6] total={len(rows)}, already_done={len(done)}, n={n_samples}", flush=True)

    with out_path.open("a") as f:
        for idx, ex in enumerate(rows):
            qid = str(ex["question_id"])
            if qid in done:
                continue
            starter = ex.get("starter_code", "").strip()
            prompt = (
                "You are an expert Python programmer. You will be given a question (problem specification) "
                "and will generate a correct Python program that matches the specification and passes all tests.\n\n"
                f"### Question:\n{ex['question_content'].strip()}\n\n"
            )
            if starter:
                prompt += f"### Starter Code:\n```python\n{starter}\n```\n\n"
            prompt += "### Format:\nRead the inputs from stdin and write the answer to stdout (or complete the starter code). Wrap your final Python code in ```python ... ```."

            t0 = time.monotonic()
            sample_dict = {
                "input_output": ex["public_test_cases"],
                "fn_name": json.loads(ex.get("metadata", "{}")).get("func_name"),
            }
            hits = 0
            for _s in range(n_samples):
                resp = client.chat.completions.create(
                    model=model,
                    messages=[{"role": "user", "content": prompt}],
                    temperature=1.0,
                    top_p=1.0,
                    n=1,
                    max_tokens=max_tokens,
                    extra_body={"reasoning_effort": "xhigh"},
                )
                code = extract_python_code(resp.choices[0].message.content or "")
                try:
                    res = check_correctness(sample_dict, code, timeout=6, debug=False)
                    if all(x is True for x in res):
                        hits += 1
                except Exception:
                    pass
            acc = hits / n_samples
            rec = {"id": qid, "hits": hits, "n": n_samples, "acc": acc, "sec": round(time.monotonic() - t0, 1)}
            f.write(json.dumps(rec) + "\n")
            f.flush()
            done[qid] = rec
            avg_so_far = sum(r["acc"] for r in done.values()) / len(done) * 100.0
            print(f"[LCB v6 {len(done)}/{len(rows)}] id={qid} hits={hits}/{n_samples} avg={avg_so_far:.2f}% ({rec['sec']}s)", flush=True)

    score = sum(r["acc"] for r in done.values()) / len(rows) * 100.0
    print(f"[LCB v6 FINAL] pass@1 (n={n_samples}) = {score:.2f}% ({len(done)}/{len(rows)})", flush=True)
    return score


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-url", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--tasks", nargs="+", default=["aime25", "gpqa", "lcb"], choices=["aime25", "gpqa", "lcb"])
    ap.add_argument("--max-tokens", type=int, default=128000)
    ap.add_argument("--aime-n", type=int, default=10)
    ap.add_argument("--gpqa-n", type=int, default=3)
    ap.add_argument("--lcb-n", type=int, default=3)
    ap.add_argument("--lcb-repo", type=Path, default=Path("/home/underdone/.gemini/antigravity-cli/brain/56755031-7c9c-49a3-9830-47c843aaa7c0/scratch/eval/LiveCodeBench"))
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    client = OpenAI(base_url=args.base_url, api_key="local", timeout=7200.0, max_retries=0)

    summary = {}
    if "aime25" in args.tasks:
        summary["aime25"] = run_aime25(client, args.model, args.out_dir, args.aime_n, args.max_tokens)
    if "gpqa" in args.tasks:
        summary["gpqa_diamond"] = run_gpqa_diamond(client, args.model, args.out_dir, args.gpqa_n, args.max_tokens)
    if "lcb" in args.tasks:
        summary["lcb_v6"] = run_lcb_v6(client, args.model, args.out_dir, args.lcb_n, args.max_tokens, args.lcb_repo)
    if len(summary) == 3:
        summary["task_average"] = sum(summary.values()) / 3.0
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("SUMMARY:", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
