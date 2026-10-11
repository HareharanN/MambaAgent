#!/usr/bin/env python3
"""Needle-in-a-haystack recall over source code, against a running vLLM server (journal §25.25)."""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import sys
import time
import urllib.request

NEEDLES = [
    ("DEPLOY_REGION_CODE", "kestrel-4417"),
    ("LEGACY_CACHE_SALT", "umber-2291"),
    ("BUILD_CHANNEL_TOKEN", "vireo-7753"),
]
SYSTEM = "You are an expert software engineer. Answer questions about the code you are given."


def post(base: str, path: str, payload: dict, timeout: float = 900.0) -> dict:
    req = urllib.request.Request(base + path, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def corpus(root: str, chars: int) -> str:
    parts, total = [], 0
    for path in sorted(glob.glob(os.path.join(root, "**", "*.py"), recursive=True)):
        try:
            text = open(path, encoding="utf-8").read()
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
    count = lambda s: post(base, "/tokenize", {"model": model, "prompt": s,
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
        return (f"<|im_start|>system\n{SYSTEM}<|im_end|>\n<|im_start|>user\n{body}\n\n"
                f"{question}<|im_end|>\n<|im_start|>assistant\n", ["<|im_end|>"])
    raise ValueError(fmt)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served model name")
    ap.add_argument("--format", required=True, choices=["mistral", "chatml"])
    ap.add_argument("--lengths", type=int, nargs="+", required=True,
                    help="haystack sizes in the model's tokens")
    ap.add_argument("--depths", type=float, nargs="+", default=[0.1, 0.5, 0.9])
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--corpus", default=None,
                    help="directory of .py files (default: the installed vllm package)")
    args = ap.parse_args()

    base = f"http://{args.host}:{args.port}"
    root = args.corpus
    if root is None:
        import vllm  # noqa: PLC0415 - only to locate its source tree
        root = os.path.dirname(vllm.__file__)
    text = corpus(root, chars=max(args.lengths) * 5)

    rows = []
    for length in args.lengths:
        hay, n_hay = fit(base, args.model, text, length)
        lines = hay.splitlines(keepends=True)
        for depth in args.depths:
            at = int(depth * len(lines))
            for name, value in NEEDLES:
                body = "".join(lines[:at] + [f'{name} = "{value}"\n'] + lines[at:])
                question = (f"In the code above, what string is assigned to {name}? "
                            "Reply with the string only.")
                prompt, stop = render(args.format, body, question)
                t0 = time.perf_counter()
                out = post(base, "/v1/completions", {"model": args.model, "prompt": prompt,
                                                     "max_tokens": 32, "temperature": 0,
                                                     "stop": stop})
                reply = out["choices"][0]["text"]
                hit = value in reply
                rows.append({"model": args.model, "target": length, "haystack_tokens": n_hay,
                             "prompt_tokens": out.get("usage", {}).get("prompt_tokens", -1),
                             "depth": depth, "needle": name, "hit": int(hit),
                             "seconds": round(time.perf_counter() - t0, 2),
                             "reply": reply.strip()[:80]})
                print(f"{args.model:<10} {length:>7} tok  depth {depth:.1f}  {name:<20} "
                      f"{'HIT ' if hit else 'miss'}  {reply.strip()[:40]!r}", flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nrecall, {args.model} (hits / {len(args.depths) * len(NEEDLES)} per length):")
    for length in args.lengths:
        rs = [r for r in rows if r["target"] == length]
        by_depth = "  ".join(f"d{d:.1f}: {sum(r['hit'] for r in rs if r['depth'] == d)}/"
                             f"{len(NEEDLES)}" for d in args.depths)
        print(f"  {length:>7} tok  {sum(r['hit'] for r in rs)}/{len(rs)}   {by_depth}   "
              f"(haystack {rs[0]['haystack_tokens']} tok, prompt {rs[0]['prompt_tokens']} tok)")
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
