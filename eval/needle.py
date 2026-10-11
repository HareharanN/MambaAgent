#!/usr/bin/env python3
"""Needle-in-a-haystack recall over source code, against a running vLLM server.

Version 2 (journal §25.28): 50 trials per length by default, from two haystack
corpora x five needles x five depths, written row by row so a stopped run
resumes where it left off.

Each haystack is real Python source (an installed package, files in sorted
order), cut at line ends to a target length measured in the served model's own
tokens via /tokenize. One assignment line -- the needle -- is inserted at a
relative depth, and the model is asked for the assigned string. A hit is the
exact value appearing in the reply. Greedy decoding, 32 new tokens.

The first three needles, the vllm corpus and the depths 0.1, 0.5 and 0.9 are
version 1's nine trials per length, unchanged, so those trials repeat the
earlier run (§25.25).

Coherence (journal §17.6) shows a model does not break at long context; this
checks whether it can still *use* one line from far back.

Standard library only; run it on the pod next to the server:
    python needle.py --model codestral --format mistral \
        --lengths 4000 8000 16000 30000 64000 120000 --out needle2_codestral.csv
"""

from __future__ import annotations

import argparse
import csv
import glob
import importlib.util
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

NEEDLES = [
    ("DEPLOY_REGION_CODE", "kestrel-4417"),
    ("LEGACY_CACHE_SALT", "umber-2291"),
    ("BUILD_CHANNEL_TOKEN", "vireo-7753"),
    ("FALLBACK_SHARD_LABEL", "tamarisk-0638"),
    ("AUDIT_TRAIL_PREFIX", "quillon-5902"),
]
DEPTHS = [0.1, 0.3, 0.5, 0.7, 0.9]
CORPORA = ["vllm", "transformers"]
SYSTEM = "You are an expert software engineer. Answer questions about the code you are given."
FIELDS = ["model", "corpus", "target", "haystack_tokens", "prompt_tokens", "depth",
          "needle", "hit", "seconds", "reply"]


def post(base: str, path: str, payload: dict, timeout: float = 1800.0) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def corpus_root(name: str) -> str:
    """A directory of .py files: a path, or the source tree of an installed package
    (located without importing it)."""
    if os.path.isdir(name):
        return name
    spec = importlib.util.find_spec(name)
    if spec is None or not spec.submodule_search_locations:
        sys.exit(f"corpus {name!r} is neither a directory nor an installed package")
    return next(iter(spec.submodule_search_locations))


def corpus(root: str, chars: int) -> str:
    parts, total = [], 0
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        try:
            with open(path, encoding="utf-8") as fh:
                text = fh.read()
        except (OSError, UnicodeDecodeError):
            continue
        if not text.strip():
            continue
        block = f"# ---- file: {os.path.relpath(path, root)} ----\n{text.rstrip()}\n\n"
        parts.append(block)
        total += len(block)
        if total >= chars:
            break
    return "".join(parts)


def fit(base: str, model: str, text: str, target: int) -> tuple[str, int]:
    """The longest prefix (cut at a line end) of at most `target` tokens."""
    def count(s: str) -> int:
        return post(base, "/tokenize", {"model": model, "prompt": s,
                                        "add_special_tokens": False})["count"]
    chars = min(len(text), target * 3)
    best = ("", 0)
    for _ in range(8):
        cut = text[:chars]
        cut = cut[:cut.rfind("\n") + 1] or cut
        n = count(cut)
        if n <= target and n > best[1]:
            best = (cut, n)
        if 0.98 * target <= n <= target:
            break
        chars = max(1000, int(chars * target / max(n, 1) * (0.995 if n > target else 1.0)))
    if not best[0]:
        sys.exit(f"could not fit {target} tokens; is the corpus large enough?")
    return best


def render(fmt: str, body: str, question: str) -> tuple[str, list[str]]:
    if fmt == "mistral":
        return f"[INST] {SYSTEM}\n\n{body}\n\n{question} [/INST]", []
    if fmt == "chatml":
        return ((f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{body}\n\n"
                 f"{question}<|im_end|>\n<|im_start|>assistant\n"), ["<|im_end|>"])
    raise ValueError(fmt)


def key(row: dict) -> tuple:
    return (row["corpus"], int(row["target"]), float(row["depth"]), row["needle"])


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--format", required=True, choices=["mistral", "chatml"])
    ap.add_argument("--lengths", type=int, nargs="+", required=True,
                    help="haystack sizes in the model's tokens")
    ap.add_argument("--depths", type=float, nargs="+", default=DEPTHS)
    ap.add_argument("--needles", type=int, default=len(NEEDLES),
                    help=f"use the first N of the {len(NEEDLES)} needles")
    ap.add_argument("--corpora", nargs="+", default=CORPORA,
                    help="installed packages or directories of .py files")
    ap.add_argument("--out", required=True, help="CSV, appended to; reruns resume")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--concurrency", type=int, default=1,
                    help="requests in flight; 1 keeps the run order deterministic")
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    needles = NEEDLES[:args.needles]
    done: set[tuple] = set()
    if os.path.exists(args.out):
        with open(args.out, newline="", encoding="utf-8") as fh:
            done = {key(r) for r in csv.DictReader(fh) if r["model"] == args.model}
        print(f"resuming: {len(done)} trials already in {args.out}", flush=True)
    new_file = not os.path.exists(args.out) or os.path.getsize(args.out) == 0

    def trial(corpus_name: str, length: int, n_hay: int, lines: list[str], depth: float,
              name: str, value: str) -> dict:
        at = int(depth * len(lines))
        body = "".join([*lines[:at], f'{name} = "{value}"\n', *lines[at:]])
        question = (f"In the code above, what string is assigned to {name}? "
                    "Reply with the string only.")
        prompt, stop = render(args.format, body, question)
        t0 = time.perf_counter()
        out = post(base, "/v1/completions", {"model": args.model, "prompt": prompt,
                                             "max_tokens": 32, "temperature": 0,
                                             "stop": stop})
        reply = out["choices"][0]["text"]
        return {"model": args.model, "corpus": corpus_name, "target": length,
                "haystack_tokens": n_hay,
                "prompt_tokens": out.get("usage", {}).get("prompt_tokens", -1),
                "depth": depth, "needle": name, "hit": int(value in reply),
                "seconds": round(time.perf_counter() - t0, 2),
                "reply": reply.strip()[:80]}

    roots = {c: corpus_root(c) for c in args.corpora}
    texts = {c: corpus(roots[c], chars=max(args.lengths) * 5) for c in args.corpora}
    with open(args.out, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for length in args.lengths:
            for c in args.corpora:
                todo = [(d, n, v) for d in args.depths for n, v in needles
                        if (c, length, d, n) not in done]
                if not todo:
                    continue
                hay, n_hay = fit(base, args.model, texts[c], length)
                lines = hay.splitlines(keepends=True)
                with ThreadPoolExecutor(max_workers=max(1, args.concurrency)) as pool:
                    jobs = [pool.submit(trial, c, length, n_hay, lines, d, n, v)
                            for d, n, v in todo]
                    for job in jobs:
                        row = job.result()
                        writer.writerow(row)
                        fh.flush()
                        print(f"{args.model:<12} {os.path.basename(c):<12} {length:>7} tok  "
                              f"depth {row['depth']:.1f}  {row['needle']:<20} "
                              f"{'HIT ' if row['hit'] else 'miss'}  {row['seconds']:>6.1f}s  "
                              f"{row['reply'][:30]!r}", flush=True)

    with open(args.out, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["model"] == args.model]
    print(f"\nrecall, {args.model} (hits / trials per length):")
    for length in args.lengths:
        rs = [r for r in rows if int(r["target"]) == length]
        if not rs:
            continue
        by_corpus = "  ".join(f"{c}: {sum(int(r['hit']) for r in rs if r['corpus'] == c)}/"
                              f"{sum(1 for r in rs if r['corpus'] == c)}" for c in args.corpora)
        secs = sum(float(r["seconds"]) for r in rs) / len(rs)
        print(f"  {length:>7} tok  {sum(int(r['hit']) for r in rs)}/{len(rs)}   {by_corpus}"
              f"   mean {secs:.1f} s/trial")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
