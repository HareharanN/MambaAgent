#!/usr/bin/env python3
"""Aggregate repeated `vllm bench serve` runs (journal §25.24, §25.28). Stdlib only.

    python bench_stats.py ~/artifact/results/repofix/bench

Reads every result JSON named  MODEL_inIN[_outOUT][_rN].json  (no _out means
256 output tokens; no _r means run 1, the session-4 run), groups the runs of
each model and cell, and prints mean, standard deviation and range for the
duration and the throughputs, the latency means, and p50/p95 where a run saved
them. Then, per cell, the ratio of the two models' mean durations (equal to the
ratio of total-token throughputs, since both process the same tokens), with
the range over runs paired by run number.
"""

from __future__ import annotations

import argparse
import json
import re
import statistics as st
from collections import defaultdict
from pathlib import Path

NAME = re.compile(r"^(?P<model>.+?)_in(?P<inp>\d+)(?:_out(?P<out>\d+))?(?:_r(?P<run>\d+))?\.json$")
METRICS = [("duration", "duration (s)"), ("total_token_throughput", "total tok/s"),
           ("output_throughput", "output tok/s"), ("max_output_tokens_per_s", "peak out tok/s"),
           ("mean_ttft_ms", "mean TTFT (ms)"), ("mean_tpot_ms", "mean TPOT (ms)"),
           ("mean_e2el_ms", "mean E2EL (ms)")]
PCTL = ["p50_ttft_ms", "p95_ttft_ms", "p50_tpot_ms", "p95_tpot_ms", "p50_e2el_ms", "p95_e2el_ms"]


def fmt(xs: list[float]) -> str:
    if not xs:
        return "-"
    if len(xs) == 1:
        return f"{xs[0]:.1f}"
    return f"{st.mean(xs):.1f} ± {st.stdev(xs):.1f} [{min(xs):.1f}-{max(xs):.1f}]"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("dir", type=Path)
    ap.add_argument("--ratio", nargs=2, default=["qwen7b", "codestral"],
                    metavar=("SLOWER", "FASTER"),
                    help="report SLOWER's duration over FASTER's (default qwen7b codestral)")
    args = ap.parse_args()

    runs: dict[tuple, dict[int, dict]] = defaultdict(dict)
    for path in sorted(args.dir.glob("*.json")):
        m = NAME.match(path.name)
        if not m:
            continue
        data = json.loads(path.read_text())
        cell = (m["model"], int(m["inp"]), int(m["out"] or 256))
        run = int(m["run"] or 1)
        done = data.get("completed")
        out_tok = data.get("total_output_tokens")
        if done and out_tok and out_tok != done * cell[2]:
            print(f"! {path.name}: {out_tok} output tokens for {done} requests, "
                  f"not {cell[2]} each -- was --ignore-eos set?")
        if data.get("failed") or (data.get("num_prompts") and done != data.get("num_prompts")):
            print(f"! {path.name}: {done} of {data.get('num_prompts')} requests completed")
        runs[cell][run] = data

    if not runs:
        print(f"no MODEL_inIN[_outOUT][_rN].json files in {args.dir}")
        return 1

    print(f"{'model':<11} {'in->out':>12} {'runs':>4}  " + "  ".join(
        f"{label}" for _, label in METRICS[:4]))
    for (model, inp, out), by_run in sorted(runs.items(), key=lambda kv: (kv[0][1], kv[0][2],
                                                                          kv[0][0])):
        vals = {k: [r[k] for r in by_run.values() if r.get(k) is not None] for k, _ in METRICS}
        print(f"{model:<11} {f'{inp}->{out}':>12} {len(by_run):>4}  " +
              "  ".join(fmt(vals[k]) for k, _ in METRICS[:4]))
        lat = "  ".join(f"{label} {fmt(vals[k])}" for k, label in METRICS[4:])
        pct = [f"{k} {fmt([r[k] for r in by_run.values() if r.get(k) is not None])}"
               for k in PCTL if any(r.get(k) is not None for r in by_run.values())]
        print(f"{'':<11} {'':>12} {'':>4}  {lat}")
        if pct:
            print(f"{'':<11} {'':>12} {'':>4}  " + "  ".join(pct))

    slow, fast = args.ratio
    print(f"\nduration ratio {slow} / {fast} (= total-token throughput ratio):")
    cells = sorted({(i, o) for _, i, o in runs})
    for inp, out in cells:
        a, b = runs.get((slow, inp, out)), runs.get((fast, inp, out))
        if not a or not b:
            continue
        mean_ratio = (st.mean(r["duration"] for r in a.values()) /
                      st.mean(r["duration"] for r in b.values()))
        paired = [a[n]["duration"] / b[n]["duration"] for n in sorted(set(a) & set(b))]
        spread = (f"  paired by run: {min(paired):.2f}-{max(paired):.2f} over {len(paired)} runs"
                  if len(paired) > 1 else "")
        print(f"  {f'{inp}->{out}':>12}  {mean_ratio:.2f}x{spread}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
