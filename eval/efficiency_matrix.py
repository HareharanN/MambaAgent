#!/usr/bin/env python3
"""Measure serving capacity across context lengths, one vLLM start per length.

For each length: start ``vllm serve``, wait for startup, parse the engine's own
capacity report from its log, stop the server, wait for GPU memory to be
released, move on. Every server log is kept, so no number depends on terminal
scrollback (journal §17.8).

The headline figure is vLLM's "Maximum concurrency for N tokens per request":
how many sequences of that length fit in the memory left after weights. For a
Transformer it falls as 1/N; for a pure SSM it should be flat.

Mamba models MUST be run with --no-enable-prefix-caching: with caching on, the
engine stores recurrent state per cached block, which makes memory a function
of sequence length and destroys the property being measured.

Usage:
    python efficiency_matrix.py --model /workspace/models/codestral-mamba-7b \\
        --name codestral --lengths 1024 2048 4096 8192 16384 \\
        --extra "--no-enable-prefix-caching --max-num-seqs 64" \\
        --out /workspace/results/matrix_codestral

    python efficiency_matrix.py --model /workspace/models/qwen25-coder-7b-instruct \\
        --name qwen7b --lengths 1024 2048 4096 8192 16384 32768 \\
        --out /workspace/results/matrix_qwen7b
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path

PATTERNS = {
    "max_concurrency": re.compile(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x"),
    "kv_cache_tokens": re.compile(r"GPU KV cache size: ([\d,]+) tokens"),
    "available_gib": re.compile(r"Available KV cache memory: ([\d.]+) GiB"),
    "weights_gib": re.compile(r"Model loading took ([\d.]+) GiB"),
}
READY = "Application startup complete"
# Most specific first: an OOM line explains a start failure better than
# "EngineCore failed to start", which vLLM prints for every cause.
FAILURES = [re.compile(p) for p in (
    r".*OutOfMemoryError.*", r".*ValueError: .*", r".*RuntimeError: .*",
    r".*EngineCore failed to start.*",
)]


def gpu_used_mib() -> int | None:
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=10)
        return int(out.stdout.split()[0])
    except (OSError, ValueError, IndexError, subprocess.TimeoutExpired):
        return None


def wait_for_gpu_release(baseline: int | None, timeout: float = 90) -> None:
    """Block until GPU memory is back near its pre-start level."""
    if baseline is None:
        time.sleep(10)
        return
    deadline = time.time() + timeout
    while time.time() < deadline:
        used = gpu_used_mib()
        if used is not None and used <= baseline + 512:
            return
        time.sleep(3)
    print(f"  ! GPU memory not released after {timeout:.0f}s", file=sys.stderr)


def stop(proc: subprocess.Popen) -> None:
    if proc.poll() is not None:
        return
    for sig, grace in ((signal.SIGTERM, 30), (signal.SIGKILL, 10)):
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=grace)
            return
        except subprocess.TimeoutExpired:
            continue


def parse(text: str) -> dict:
    row: dict = {}
    for key, pat in PATTERNS.items():
        m = pat.findall(text)
        if m:
            row[key] = float(m[-1].replace(",", ""))
    return row


def serve_once(model: str, name: str, length: int, extra: list[str], gpu_mem: float,
               port: int, log_path: Path, timeout: float, vllm: str) -> dict:
    cmd = [vllm, "serve", model, "--served-model-name", name, "--max-model-len", str(length),
           "--gpu-memory-utilization", str(gpu_mem), "--port", str(port), *extra]
    baseline = gpu_used_mib()
    start = time.time()
    with log_path.open("w") as log:
        log.write("$ " + shlex.join(cmd) + "\n")
        log.flush()
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                start_new_session=True)
    status, startup_s = "timeout", float(timeout)
    try:
        while time.time() - start < timeout:
            text = log_path.read_text(errors="replace")
            if READY in text:
                status = "ok"
                break
            if proc.poll() is not None:
                status = "exited"
                break
            time.sleep(2)
        startup_s = time.time() - start
    finally:
        stop(proc)
        wait_for_gpu_release(baseline)
        leftover = subprocess.run(["pgrep", "-g", str(proc.pid)], capture_output=True, text=True)
        if leftover.stdout.strip():  # a surviving server would hold GPU memory
            raise RuntimeError(f"server process group {proc.pid} did not exit; "
                               "stopping so later measurements are not corrupted")

    text = log_path.read_text(errors="replace")
    row = {"model": name, "max_model_len": length, "status": status,
           "startup_s": round(startup_s, 1), **parse(text)}
    if status != "ok":
        row["error"] = next((m.group(0).strip() for pat in FAILURES
                             if (m := pat.search(text))), "see log")[:200]
    return row


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", required=True, help="path or HF id")
    ap.add_argument("--name", required=True, help="served model name")
    ap.add_argument("--lengths", type=int, nargs="+", required=True)
    ap.add_argument("--extra", default="", help="extra vllm serve flags, quoted")
    ap.add_argument("--gpu-mem", type=float, default=0.90)
    ap.add_argument("--port", type=int, default=8100)
    ap.add_argument("--timeout", type=float, default=900, help="per start, seconds")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--vllm", default="vllm", help="vllm executable")
    args = ap.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    extra = shlex.split(args.extra)
    rows = []
    for length in args.lengths:
        log_path = args.out / f"server_{args.name}_{length}.log"
        print(f"{args.name} @ {length:>7,}: starting...", end=" ", flush=True, file=sys.stderr)
        row = serve_once(args.model, args.name, length, extra, args.gpu_mem, args.port,
                         log_path, args.timeout, args.vllm)
        rows.append(row)
        conc = row.get("max_concurrency")
        print(f"{row['status']:<7} concurrency={conc if conc is not None else '-':<8} "
              f"({row['startup_s']:.0f}s){'  ' + row['error'] if 'error' in row else ''}",
              file=sys.stderr)
        with (args.out / "matrix.jsonl").open("a") as fh:  # survives a crash mid-sweep
            fh.write(json.dumps(row) + "\n")

    fields = ["model", "max_model_len", "status", "max_concurrency", "kv_cache_tokens",
              "available_gib", "weights_gib", "startup_s", "error"]
    with (args.out / "matrix.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    print(f"\nwrote {args.out / 'matrix.csv'}", file=sys.stderr)
    return 0 if all(r["status"] == "ok" for r in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
