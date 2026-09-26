#!/usr/bin/env python3
"""
Coherence probe, version 2: score against ground truth instead of classifying.

WHY THIS REPLACES THE VERDICT APPROACH
--------------------------------------
v1 asked "does this completion look like Java?" and answered with rules.
Two rounds of rule-tuning showed the question is the wrong one. At ~11k
tokens into commons-lang the prompt sits inside ArrayUtils.java, which is
dozens of near-identical overloads. Five different cut points 600 tokens
apart all produced the same `concat(final X[] ... arrays)` stub. That is
valid Java, fully in-vocabulary, and completely uninformative about whether
the model read 11,000 tokens of context -- the local pattern alone predicts
it.

So difficulty varies with WHERE the cut lands, not with HOW FAR the model
had to read, and any classifier measuring only surface form inherits that
confound.

The source text is on disk, so the true continuation after every cut is
known. Scoring the completion against it removes both problems at once:

  - Pattern-echoing that does not match the real continuation scores low.
  - The metric is fuzz.ratio, the Indel-based Edit Similarity confirmed in
    Phase 1 §23.1 as the CodeXGLUE line-completion metric -- so probe
    numbers are directly comparable to the paper's ES column.

TWO OTHER CHANGES
-----------------
1. Each repeat starts from a DIFFERENT FILE in the corpus, so the five
   samples at a given length come from five different regions rather than
   five adjacent boundaries in one file. Without this, a repeat measures
   the file, not the length.

2. A SHORT-PROMPT BASELINE is measured first. The cliff is where ES falls
   substantially below what the model scores on a prompt it can certainly
   handle -- not an absolute threshold picked in advance.

Usage:
    pip install rapidfuzz

    python coherence_probe_v2.py --model ft4096 --port 8002 \
        --source ~/mamba-eval/normalized_commons.txt \
        --targets 500 1000 2000 4000 6000 8000 10000 12000 14000 \
        --repeats 5 --out ft4096_gt.csv

Report the ES column. `empty_rate` is the other number worth reading: the
130M checkpoints fail by returning nothing before they fail by returning
nonsense.
"""

import argparse
import csv
import os
import statistics
import sys
import time

import requests

try:
    from rapidfuzz.fuzz import ratio as fuzz_ratio
except ImportError:
    sys.exit("pip install rapidfuzz")

DEFAULT_TARGETS = [500, 1000, 2000, 4000, 6000, 8000, 10000, 12000, 14000]
TOKEN_TOLERANCE = 25


class Server:
    def __init__(self, host, port, model):
        self.base = f"http://{host}:{port}"
        self.model = model

    def count_tokens(self, text):
        r = requests.post(f"{self.base}/tokenize",
                          json={"model": self.model, "prompt": text},
                          timeout=180)
        r.raise_for_status()
        return r.json()["count"]

    def complete(self, prompt, max_tokens):
        t0 = time.perf_counter()
        r = requests.post(f"{self.base}/v1/completions",
                          json={"model": self.model, "prompt": prompt,
                                "max_tokens": max_tokens, "temperature": 0},
                          timeout=600)
        wall = time.perf_counter() - t0
        r.raise_for_status()
        b = r.json()
        return {"text": b["choices"][0]["text"],
                "prompt_tokens": b["usage"]["prompt_tokens"],
                "completion_tokens": b["usage"]["completion_tokens"],
                "wall_s": round(wall, 3)}


def load_files(path):
    """Return the corpus as a list of (name, text), one entry per file."""
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            text = fh.read()
        # A single pre-concatenated file: split into chunks so that different
        # repeats can start in different regions.
        n_chunks = 24
        size = len(text) // n_chunks
        return [(f"chunk{i:02d}", text[i * size:(i + 1) * size])
                for i in range(n_chunks)]

    out = []
    for root, _dirs, files in os.walk(path):
        for name in sorted(files):
            if name.endswith(".java"):
                full = os.path.join(root, name)
                with open(full, encoding="utf-8", errors="replace") as fh:
                    out.append((name, fh.read()))
    if not out:
        sys.exit(f"no source found at {path}")
    return out


def build_region(files, start_idx, min_chars):
    """Concatenate files from start_idx (wrapping) until long enough."""
    parts, i, total = [], start_idx, 0
    for _ in range(len(files)):
        name, text = files[i % len(files)]
        parts.append(text)
        total += len(text)
        i += 1
        if total >= min_chars:
            break
    return "\n".join(parts)


def cut_at_tokens(server, text, target):
    """Binary search a character offset whose prefix is ~target tokens."""
    lo, hi = 0, len(text)
    best = (0, 0)
    while lo <= hi:
        mid = (lo + hi) // 2
        n = server.count_tokens(text[:mid])
        best = (mid, n)
        if n < target - TOKEN_TOLERANCE:
            lo = mid + 1
        elif n > target + TOKEN_TOLERANCE:
            hi = mid - 1
        else:
            return mid, n
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--source", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--targets", type=int, nargs="+", default=DEFAULT_TARGETS)
    ap.add_argument("--repeats", type=int, default=5)
    ap.add_argument("--max-tokens", type=int, default=64)
    args = ap.parse_args()

    files = load_files(os.path.expanduser(args.source))
    server = Server(args.host, args.port, args.model)
    print(f"corpus: {len(files)} units, "
          f"{sum(len(t) for _, t in files):,} chars", flush=True)

    rows = []
    for target in args.targets:
        # ~4 chars/token is conservative for this corpus; pad for the
        # ground-truth window that follows the cut.
        need = int(target * 5) + 4000

        for rep in range(args.repeats):
            # Spread repeats evenly across the corpus so each samples a
            # different region rather than an adjacent boundary.
            start = (rep * max(1, len(files) // args.repeats)) % len(files)
            region = build_region(files, start, need)

            if server.count_tokens(region) < target + 100:
                print(f"  {target:>6} rep{rep}: region too short, skipping",
                      flush=True)
                continue

            cut, n_tok = cut_at_tokens(server, region, target)
            prompt = region[:cut]

            try:
                res = server.complete(prompt, args.max_tokens)
                err = ""
            except Exception as exc:                       # noqa: BLE001
                res = {"text": "", "prompt_tokens": -1,
                       "completion_tokens": 0, "wall_s": 0.0}
                err = f"{type(exc).__name__}: {exc}"[:160]

            completion = res["text"]
            # Ground truth: the real continuation, matched in length to what
            # the model actually produced, so ES is not a length artifact.
            gt_len = max(len(completion.strip()), 40)
            truth = region[cut:cut + gt_len]

            es = fuzz_ratio(" ".join(completion.split()),
                            " ".join(truth.split())) if completion.strip() else 0.0

            rows.append({
                "model": args.model,
                "target": target,
                "rep": rep,
                "start_unit": files[start][0],
                "prompt_tokens": n_tok,
                "prompt_tokens_server": res["prompt_tokens"],
                "completion_tokens": res["completion_tokens"],
                "es": round(es, 2),
                "is_empty": int(not completion.strip()),
                "wall_s": res["wall_s"],
                "error": err,
                "completion": completion,
                "ground_truth": truth,
            })

            print(f"  {target:>6} rep{rep} @{n_tok:>6} tok  "
                  f"ES={es:>6.2f}  {res['wall_s']:>6.3f}s  "
                  f"{' '.join(completion.split())[:52]!r}", flush=True)

    if not rows:
        sys.exit("no rows collected")

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    print(f"\nwrote {len(rows)} rows to {args.out}\n")
    print(f"{'target':>7} {'n':>3} {'mean ES':>8} {'median':>8} "
          f"{'min':>7} {'max':>7} {'empty':>6}")

    baseline = None
    for target in args.targets:
        g = [r for r in rows if r["target"] == target]
        if not g:
            continue
        scores = [r["es"] for r in g]
        empt = sum(r["is_empty"] for r in g)
        mean = statistics.mean(scores)
        if baseline is None:
            baseline = mean
        print(f"{target:>7} {len(g):>3} {mean:>8.2f} "
              f"{statistics.median(scores):>8.2f} {min(scores):>7.2f} "
              f"{max(scores):>7.2f} {empt:>3}/{len(g)}")

    print(f"\nbaseline (shortest prompt) mean ES = {baseline:.2f}")
    print("Read the cliff as the length where mean ES drops well below the "
          "baseline, or where empties appear.")


if __name__ == "__main__":
    main()
