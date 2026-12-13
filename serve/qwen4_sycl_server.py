#!/usr/bin/env python3
"""OpenAI-compatible API server backed by maya-qwen4-sycl (--eval-stdin SAMPLE mode).

Supports:
  - GET  /health, /v1/models
  - POST /v1/chat/completions (streaming SSE & non-streaming, n>=1, reasoning_effort=xhigh/high/low/off)
  - POST /v1/completions
  - Official Qwen4 chat template (encoding_qwen4.py) & <think> -> reasoning_content parsing
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import random
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import tiktoken
from tiktoken.load import load_tiktoken_bpe


PAT_STR = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)"
    r"|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+"
    r"|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
    r"|\s*[\r\n]+"
    r"|\s+(?!\S)"
    r"|\s+"
)


DEFAULT_QWEN4_SPECIAL_TOKENS: dict[int, str] = {
    248044: "<|endoftext|>",
    248045: "<|im_start|>",
    248046: "<|im_end|>",
    248047: "<|object_ref_start|>",
    248048: "<|object_ref_end|>",
    248049: "<|box_start|>",
    248050: "<|box_end|>",
    248051: "<|quad_start|>",
    248052: "<|quad_end|>",
    248053: "<|vision_start|>",
    248054: "<|vision_end|>",
    248055: "<|vision_pad|>",
    248056: "<|image_pad|>",
    248057: "<|video_pad|>",
    248058: "<tool_call>",
    248059: "</tool_call>",
    248060: "<|fim_prefix|>",
    248061: "<|fim_middle|>",
    248062: "<|fim_suffix|>",
    248063: "<|fim_pad|>",
    248064: "<|repo_name|>",
    248065: "<|file_sep|>",
    248066: "<tool_response>",
    248067: "</tool_response>",
    248068: "<think>",
    248069: "</think>",
    248070: "<|audio_start|>",
    248071: "<|audio_end|>",
    248072: "<tts_pad>",
    248073: "<tts_text_bos>",
    248074: "<tts_text_eod>",
    248075: "<tts_text_bos_single>",
    248076: "<|audio_pad|>",
}


def _resolve_pack_dir(pack_dir: Path) -> Path:
    p = pack_dir.resolve()
    if (p / "index.txt").is_file() and (p / "weights.bin").is_file():
        return p
    if p.is_dir():
        variants = sorted(
            d for d in p.iterdir()
            if d.is_dir() and (d / "index.txt").is_file() and (d / "weights.bin").is_file()
        )
        if len(variants) == 1:
            print(f"[qwen4-server] auto-selected pack variant: {variants[0]}", flush=True)
            return variants[0]
        if len(variants) > 1:
            names = ", ".join(v.name for v in variants)
            raise SystemExit(
                f"[qwen4-server] multiple XeStream pack variants found in {p} ({names}); "
                f"pass --pack {variants[0]}"
            )
    return p


def _resolve_pack_file(pack_dir: Path, name: str) -> Path:
    p = pack_dir / name
    if p.is_file():
        return p
    parent_p = pack_dir.parent / name
    if parent_p.is_file():
        return parent_p
    return p


class Qwen4TiktokenAdapter:
    """Minimal TokenizerProtocol adapter for encoding_qwen4.Qwen4ChatEncoder (no xgrammar)."""

    def __init__(self, pack_dir: Path):
        vocab_file = _resolve_pack_file(pack_dir, "tiktoken.model")
        tok_cfg_path = _resolve_pack_file(pack_dir, "tokenizer_config.json")
        if tok_cfg_path.is_file():
            cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
            added = cfg.get("added_tokens_decoder", {})
            known_specials = {int(k): v["content"] for k, v in added.items()}
        else:
            known_specials = dict(DEFAULT_QWEN4_SPECIAL_TOKENS)
        mergeable_ranks = load_tiktoken_bpe(str(vocab_file))
        first_special = len(mergeable_ranks)
        self.special_tokens = {
            known_specials.get(tid, f"<|reserved_token_{tid}|>"): tid
            for tid in range(first_special, first_special + 276)
        }
        self.enc = tiktoken.Encoding(
            name="qwen4",
            pat_str=PAT_STR,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        self.im_end_id = self.special_tokens.get("<|im_end|>", 248046)
        self.eot_id = self.special_tokens.get("<|endoftext|>", 248044)
        self.think_close_id = self.special_tokens.get("</think>")

    def tokenize_segment(self, text: str, *, allow_special: bool = False) -> list[int]:
        if allow_special:
            return self.enc.encode(text, allowed_special="all")
        return self.enc.encode(text, disallowed_special=())

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return self.tokenize_segment(text, allow_special=add_special_tokens)

    def decode(self, token_ids: int | list[int], skip_special_tokens: bool = False) -> str:
        if isinstance(token_ids, int):
            token_ids = [token_ids]
        if skip_special_tokens:
            sp_ids = set(self.special_tokens.values())
            token_ids = [t for t in token_ids if t not in sp_ids]
        return self.enc.decode(token_ids)


def load_encoding_module(pack_dir: Path):
    mod_path = _resolve_pack_file(pack_dir, "encoding_qwen4.py")
    spec = importlib.util.spec_from_file_location("encoding_qwen4", str(mod_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load {mod_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["encoding_qwen4"] = mod
    spec.loader.exec_module(mod)
    return mod


class EngineBackend:
    def __init__(self, args: argparse.Namespace):
        self.args = args
        self.lock = threading.Lock()
        resolved_pack = _resolve_pack_dir(args.pack)
        args.pack = resolved_pack
        self.tok = Qwen4TiktokenAdapter(resolved_pack)
        self.enc_mod = load_encoding_module(resolved_pack)
        self.chat_encoder = self.enc_mod.Qwen4ChatEncoder(self.tok)

        pack_abs = os.path.abspath(str(resolved_pack))
        pack_parent = os.path.dirname(pack_abs)
        pack_in_container = f"/models/{os.path.basename(pack_abs)}" if args.podman_image else pack_abs
        sycl_args = [
            args.binary,
            "--pack", pack_in_container,
            "--eval-stdin",
            "--context", str(args.context),
            "--prefill-batch", str(args.prefill_batch),
            "--xmx-dot", "subbyte",
            *shlex.split(args.extra_args, posix=(os.name != "nt")),
        ]
        if args.podman_image:
            cmd = [
                "podman", "run", "--rm", "-i",
                "--entrypoint", "",
                "--device", "/dev/dri",
                "-e", f"ONEAPI_DEVICE_SELECTOR={args.device_selector}",
                "-e", "SYCL_CACHE_PERSISTENT=1",
                "-v", f"{args.work_dir}:/work",
                "-v", f"{pack_parent}:/models:ro",
                "-v", "/tmp/sycl_cache:/root/.cache",
                "-w", "/work",
                args.podman_image,
                "bash", "-c",
                'if [ -f /opt/intel/oneapi/setvars.sh ]; then source /opt/intel/oneapi/setvars.sh >/dev/null 2>&1; fi; exec "$@"',
                "--",
                *sycl_args,
            ]
        else:
            cmd = sycl_args

        env = os.environ.copy()
        if not args.podman_image and args.device_selector:
            env["ONEAPI_DEVICE_SELECTOR"] = args.device_selector

        print(f"[qwen4-server] launching backend: {' '.join(cmd)}", flush=True)
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
            env=env,
        )
        ready = self.proc.stdout.readline().strip()
        if ready != "READY":
            self.proc.kill()
            raise RuntimeError(f"Backend did not emit READY (got {ready!r})")
        print("[qwen4-server] backend READY", flush=True)

    def close(self):
        with self.lock:
            if self.proc.poll() is None:
                try:
                    self.proc.stdin.write("QUIT\n")
                    self.proc.stdin.flush()
                    self.proc.wait(timeout=5)
                except Exception:
                    self.proc.kill()

    def _sample_once(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop_ids: list[int],
    ):
        stop_csv = ",".join(str(x) for x in stop_ids) if stop_ids else "-"
        prompt_csv = ",".join(str(x) for x in prompt_ids)
        req = f"SAMPLE {max_tokens} {temperature} {top_p} {top_k} {seed} {stop_csv} | {prompt_csv}\n"
        self.proc.stdin.write(req)
        self.proc.stdin.flush()
        while True:
            line = self.proc.stdout.readline()
            if not line:
                raise RuntimeError("Backend process terminated unexpectedly")
            line = line.strip()
            if line.startswith("T "):
                yield ("token", int(line[2:]))
            elif line.startswith("DONE "):
                parts = line.split()
                yield ("done", int(parts[1]), int(parts[2]), parts[3])
                return
            else:
                raise RuntimeError(f"Unexpected backend line: {line!r}")

    def sample_stream(
        self,
        prompt_ids: list[int],
        max_tokens: int,
        temperature: float,
        top_p: float,
        top_k: int,
        seed: int,
        stop_ids: list[int],
        thinking_temperature: float | None = None,
        thinking_on: bool = False,
    ):
        tc_id = self.tok.think_close_id
        if (
            thinking_on
            and thinking_temperature is not None
            and abs(thinking_temperature - temperature) > 1e-6
            and tc_id is not None
        ):
            stage1_stops = [tc_id] + [s for s in stop_ids if s != tc_id]
            stage1_ids: list[int] = []
            s1_reason = "length"
            for ev in self._sample_once(prompt_ids, max_tokens, thinking_temperature, top_p, top_k, seed, stage1_stops):
                if ev[0] == "token":
                    stage1_ids.append(ev[1])
                    yield ev
                elif ev[0] == "done":
                    s1_reason = ev[3]
            if s1_reason != "stop":
                yield ("done", len(prompt_ids), len(stage1_ids), s1_reason)
                return
            rem = max_tokens - len(stage1_ids) - 1
            yield ("token", tc_id)
            if rem <= 0:
                yield ("done", len(prompt_ids), len(stage1_ids) + 1, "length")
                return
            stage2_prompt = prompt_ids + stage1_ids + [tc_id]
            s2_emitted = 0
            s2_reason = "length"
            for ev in self._sample_once(stage2_prompt, rem, temperature, top_p, top_k, seed + 1, stop_ids):
                if ev[0] == "token":
                    s2_emitted += 1
                    yield ev
                elif ev[0] == "done":
                    s2_reason = ev[3]
            yield ("done", len(prompt_ids), len(stage1_ids) + 1 + s2_emitted, s2_reason)
            return

        yield from self._sample_once(prompt_ids, max_tokens, temperature, top_p, top_k, seed, stop_ids)

    def split_reasoning(self, token_ids: list[int], thinking_on: bool) -> tuple[str | None, str]:
        if not thinking_on:
            return None, self.tok.decode(token_ids, skip_special_tokens=True)
        tc = self.tok.think_close_id
        if tc is not None and tc in token_ids:
            idx = token_ids.index(tc)
            r_text = self.tok.decode(token_ids[:idx], skip_special_tokens=True).strip()
            c_text = self.tok.decode(token_ids[idx + 1:], skip_special_tokens=True).lstrip("\n")
            return (r_text if r_text else None), c_text
        # If generation ended before </think>, treat all as reasoning_content
        raw = self.tok.decode(token_ids, skip_special_tokens=True)
        if "</think>" in raw:
            r_part, c_part = raw.split("</think>", 1)
            return r_part.strip() or None, c_part.lstrip("\n")
        return raw.strip() or None, ""


def make_handler(backend: EngineBackend, model_name: str, default_effort: str, default_thinking_temp: float | None = None):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: Any):
            sys.stderr.write(f"[http] {self.address_string()} - {fmt % args}\n")

        def send_json(self, code: int, obj: dict[str, Any]):
            data = json.dumps(obj).encode("utf-8")
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == "/health":
                self.send_json(200, {"status": "ok"})
            elif self.path in ("/v1/models", "/models"):
                self.send_json(200, {
                    "object": "list",
                    "data": [{
                        "id": model_name,
                        "object": "model",
                        "created": int(time.time()),
                        "owned_by": "project-maya",
                    }],
                })
            else:
                self.send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def do_POST(self):
            length = int(self.headers.get("Content-Length", "0"))
            raw = self.rfile.read(length)
            try:
                body = json.loads(raw.decode("utf-8"))
            except Exception as e:
                self.send_json(400, {"error": {"message": f"Invalid JSON: {e}"}})
                return

            if self.path in ("/v1/chat/completions", "/chat/completions"):
                self.handle_chat(body)
            elif self.path in ("/v1/completions", "/completions"):
                self.handle_completion(body)
            else:
                self.send_json(404, {"error": {"message": f"Not found: {self.path}"}})

        def handle_chat(self, body: dict[str, Any]):
            messages = body.get("messages", [])
            n = max(1, int(body.get("n", 1)))
            max_tokens = int(body.get("max_completion_tokens") or body.get("max_tokens") or 4096)
            temperature = float(body.get("temperature", 1.0))
            raw_tt = body.get("thinking_temperature", default_thinking_temp)
            thinking_temperature = float(raw_tt) if raw_tt is not None else None
            top_p = float(body.get("top_p", 1.0))
            top_k = int(body.get("top_k", 0))
            stream = bool(body.get("stream", False))
            base_seed = body.get("seed")
            if base_seed is None:
                base_seed = random.SystemRandom().randint(1, (1 << 62) - 1)
            else:
                base_seed = int(base_seed)

            ct_kw = body.get("chat_template_kwargs") or {}
            enable_thinking = ct_kw.get("enable_thinking", ct_kw.get("thinking", None))
            effort = body.get("reasoning_effort") or ct_kw.get("reasoning_effort")
            if effort is None and enable_thinking is None:
                effort = default_effort
            effort_alias = {"none": "off", "minimal": "low", "medium": "high"}
            if isinstance(effort, str):
                effort = effort_alias.get(effort.lower(), effort.lower())
            thinking_on = (effort != "off") and (enable_thinking is not False)

            segs = backend.chat_encoder.encode(
                messages,
                tools=body.get("tools"),
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
                reasoning_effort=effort,
            )
            prompt_ids = backend.chat_encoder.to_tokens(segs)
            stop_ids = [backend.tok.im_end_id, backend.tok.eot_id]

            req_id = f"chatcmpl-{uuid.uuid4().hex[:24]}"
            created = int(time.time())

            if stream and n == 1:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Cache-Control", "no-cache")
                self.send_header("Connection", "close")
                self.end_headers()
                in_think = thinking_on
                tc_id = backend.tok.think_close_id
                with backend.lock:
                    for ev in backend.sample_stream(prompt_ids, max_tokens, temperature, top_p, top_k, base_seed, stop_ids, thinking_temperature=thinking_temperature, thinking_on=thinking_on):
                        if ev[0] == "token":
                            tid = ev[1]
                            if in_think and tc_id is not None and tid == tc_id:
                                in_think = False
                                continue
                            piece = backend.tok.decode([tid], skip_special_tokens=True)
                            if not piece:
                                continue
                            delta = {"reasoning_content": piece} if in_think else {"content": piece}
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": delta, "finish_reason": None}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.flush()
                        elif ev[0] == "done":
                            finish_reason = ev[3]
                            chunk = {
                                "id": req_id,
                                "object": "chat.completion.chunk",
                                "created": created,
                                "model": model_name,
                                "choices": [{"index": 0, "delta": {}, "finish_reason": finish_reason}],
                            }
                            self.wfile.write(f"data: {json.dumps(chunk)}\n\n".encode("utf-8"))
                            self.wfile.write(b"data: [DONE]\n\n")
                            self.wfile.flush()
                return

            choices = []
            total_comp_tokens = 0
            with backend.lock:
                for ci in range(n):
                    gen_ids: list[int] = []
                    finish_reason = "length"
                    seed_i = base_seed + ci * 1000003
                    for ev in backend.sample_stream(prompt_ids, max_tokens, temperature, top_p, top_k, seed_i, stop_ids, thinking_temperature=thinking_temperature, thinking_on=thinking_on):
                        if ev[0] == "token":
                            gen_ids.append(ev[1])
                        elif ev[0] == "done":
                            finish_reason = ev[3]
                    total_comp_tokens += len(gen_ids)
                    r_text, c_text = backend.split_reasoning(gen_ids, thinking_on)
                    msg: dict[str, Any] = {"role": "assistant", "content": c_text}
                    if r_text is not None:
                        msg["reasoning_content"] = r_text
                    choices.append({
                        "index": ci,
                        "message": msg,
                        "finish_reason": finish_reason,
                    })

            self.send_json(200, {
                "id": req_id,
                "object": "chat.completion",
                "created": created,
                "model": model_name,
                "choices": choices,
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": total_comp_tokens,
                    "total_tokens": len(prompt_ids) + total_comp_tokens,
                },
            })

        def handle_completion(self, body: dict[str, Any]):
            prompt = body.get("prompt", "")
            if isinstance(prompt, list):
                prompt = prompt[0] if prompt else ""
            n = max(1, int(body.get("n", 1)))
            max_tokens = int(body.get("max_tokens", 256))
            temperature = float(body.get("temperature", 1.0))
            top_p = float(body.get("top_p", 1.0))
            top_k = int(body.get("top_k", 0))
            base_seed = body.get("seed")
            base_seed = int(base_seed) if base_seed is not None else random.SystemRandom().randint(1, (1 << 62) - 1)
            prompt_ids = backend.tok.encode(prompt, add_special_tokens=True)
            stop_ids = [backend.tok.im_end_id, backend.tok.eot_id]

            choices = []
            total_comp = 0
            with backend.lock:
                for ci in range(n):
                    gen_ids: list[int] = []
                    finish_reason = "length"
                    for ev in backend.sample_stream(prompt_ids, max_tokens, temperature, top_p, top_k, base_seed + ci * 1000003, stop_ids):
                        if ev[0] == "token":
                            gen_ids.append(ev[1])
                        elif ev[0] == "done":
                            finish_reason = ev[3]
                    total_comp += len(gen_ids)
                    choices.append({
                        "index": ci,
                        "text": backend.tok.decode(gen_ids, skip_special_tokens=True),
                        "finish_reason": finish_reason,
                    })

            self.send_json(200, {
                "id": f"cmpl-{uuid.uuid4().hex[:24]}",
                "object": "text_completion",
                "created": int(time.time()),
                "model": model_name,
                "choices": choices,
                "usage": {
                    "prompt_tokens": len(prompt_ids),
                    "completion_tokens": total_comp,
                    "total_tokens": len(prompt_ids) + total_comp,
                },
            })

    return Handler


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--pack", type=Path, required=True, help="Qwen4 XMX pack directory")
    ap.add_argument("--model-name", default="qwen4-35b-a3b", help="Model name reported by /v1/models")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--context", type=int, default=65536)
    ap.add_argument("--prefill-batch", type=int, default=2048)
    ap.add_argument("--default-reasoning-effort", choices=["xhigh", "high", "low", "off"], default="xhigh")
    ap.add_argument("--thinking-temperature", type=float, default=None, help="Optional separate temperature during <think> phase (uses request temperature after </think>)")
    default_binary = "./build-sycl/maya-qwen4-sycl.exe" if os.name == "nt" else "./build-sycl/maya-qwen4-sycl"
    ap.add_argument("--device-selector", default="level_zero:gpu")
    ap.add_argument("--binary", default=default_binary)
    ap.add_argument("--podman-image", default="", help="Optional Podman image (e.g. localhost/ds4-arc:latest)")
    ap.add_argument("--work-dir", default=os.getcwd())
    ap.add_argument("--extra-args", default="", help="Extra flags passed to maya-qwen4-sycl")
    args = ap.parse_args()

    backend = EngineBackend(args)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(backend, args.model_name, args.default_reasoning_effort, args.thinking_temperature))

    def shutdown_handler(_signum, _frame):
        threading.Thread(target=server.shutdown, daemon=True).start()

    signal.signal(signal.SIGINT, shutdown_handler)
    if hasattr(signal, "SIGTERM"):
        signal.signal(signal.SIGTERM, shutdown_handler)
    if hasattr(signal, "SIGBREAK"):
        signal.signal(signal.SIGBREAK, shutdown_handler)

    print(f"[qwen4-server] listening on http://{args.host}:{args.port}/v1 (model={args.model_name}, default_effort={args.default_reasoning_effort})", flush=True)
    try:
        server.serve_forever()
    finally:
        server.server_close()
        backend.close()


if __name__ == "__main__":
    main()
