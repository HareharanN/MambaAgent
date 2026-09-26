#!/usr/bin/env python3
"""Extract the paper's remaining numbers from result files already on disk.

Fills the gaps the scope audit listed, none of which need a GPU:

* RepoBench per-cell EM/ES under both scorings, for every model, with the
  **server-reported** prompt size. The local packer over-reports at small
  budgets when the in-file code alone exceeds the budget (journal §21.2), so
  the server column is the one to publish.
* HumanEvalFix per-turn cost with the SSH tunnel's round trip subtracted.
  Runs driven from the laptop include network latency in `gen_latency_s`;
  `rtt_s` is measured per turn precisely so it can be removed.
* HumanEvalFix headline numbers recomputed from `results.jsonl` rather than
  copied from a terminal, plus per-bug-type rates and repeat rates.
* The configuration each run was launched with, so provenance is recorded.

Usage:
    python paper_numbers.py --repobench ~/mamba-eval/rq2_results \\
                            --hefix ~/mambaagent/runs
"""

from __future__ import annotations

import argparse
import csv
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

from rescore_repobench import first_code, first_line, score

csv.field_size_limit(10_000_000)


def median_int(values: list[int]) -> str:
    return f"{st.median(values):,.0f}" if values else "—"


# ------------------------------------------------------------------ RepoBench

def repobench(directory: Path) -> None:
    files = sorted(p for p in directory.glob("*.csv") if p.stem != "summary")
    if not files:
        print(f"no CSVs in {directory}\n")
        return
    print("## RepoBench per-cell results\n")
    print("`prompt tok` is the server-reported prompt size (the local count is "
          "overstated at small budgets, §21.2).\n")
    print("| model | cell | n | EM firstline | EM firstcode | ES firstline | "
          "ES firstcode | prompt tok (median) | empty |")
    print("|---|---|---|---|---|---|---|---|---|")
    for path in files:
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        if not rows or "raw" not in rows[0]:
            continue
        model, _, cell = path.stem.partition("_")
        line = [score(first_line(r["raw"]), r["gold"].strip()) for r in rows]
        code = [score(first_code(r["raw"]), r["gold"].strip()) for r in rows]
        served = [int(r["prompt_tokens_server"]) for r in rows
                  if r.get("prompt_tokens_server", "-1").lstrip("-").isdigit()
                  and int(r["prompt_tokens_server"]) > 0]
        empty = sum(not first_code(r["raw"]).strip() for r in rows)
        n = len(rows)
        print(f"| {model} | {cell} | {n} "
              f"| {100 * sum(e for e, _ in line) / n:.2f} "
              f"| {100 * sum(e for e, _ in code) / n:.2f} "
              f"| {st.mean(s for _, s in line):.2f} "
              f"| {st.mean(s for _, s in code):.2f} "
              f"| {median_int(served)} | {empty} |")
    print()


# ------------------------------------------------------------------ HumanEvalFix

def load_run(run: Path) -> tuple[list[dict], list[dict], dict]:
    with (run / "results.jsonl").open(encoding="utf-8") as fh:
        results = {json.loads(l)["task_id"]: json.loads(l) for l in fh if l.strip()}
    live = {r["run_id"] for r in results.values()}
    trace = []
    if (run / "trace.jsonl").exists():
        with (run / "trace.jsonl").open(encoding="utf-8") as fh:
            trace = [t for t in map(json.loads, filter(str.strip, fh))
                     if t.get("run_id") in live]
    config = {}
    if (run / "config.json").exists():
        config = json.loads((run / "config.json").read_text())
    return list(results.values()), trace, config


def hefix(directory: Path) -> None:
    runs = sorted(p for p in directory.iterdir() if (p / "results.jsonl").exists())
    if not runs:
        print(f"no runs under {directory}\n")
        return

    print("## HumanEvalFix headline numbers\n")
    print("| run | n | pass turn 1 | pass final | ≤2 | ≤3 | ≤4 | retries | repeat rate |")
    print("|---|---|---|---|---|---|---|---|---|")
    for run in runs:
        results, trace, _ = load_run(run)
        n = len(results)
        cum = {t: 100 * sum(1 for r in results if r["success_turn"] and
                            r["success_turn"] <= t) / n for t in (1, 2, 3, 4)}
        retries = [t for t in trace if t["turn"] > 1]
        rep = 100 * sum(1 for t in retries if t.get("repeated")) / len(retries) if retries else 0
        print(f"| {run.name} | {n} | {cum[1]:.1f}% "
              f"| {100 * sum(r['success'] for r in results) / n:.1f}% "
              f"| {cum[2]:.1f}% | {cum[3]:.1f}% | {cum[4]:.1f}% "
              f"| {len(retries)} | {rep:.1f}% |")

    print("\n## HumanEvalFix per-turn cost (tunnel round trip removed)\n")
    print("`gen-rtt` subtracts the per-turn round trip to the server, so it "
          "approximates server-side generation time for runs driven over the "
          "SSH tunnel.\n")
    print("| run | turn | attempts | prompt tok | out tok | gen s | gen-rtt s | exec s |")
    print("|---|---|---|---|---|---|---|---|")
    for run in runs:
        _, trace, _ = load_run(run)
        by_turn: dict[int, list[dict]] = defaultdict(list)
        for t in trace:
            by_turn[t["turn"]].append(t)
        rtts = [t["rtt_s"] for t in trace if t.get("rtt_s", -1) >= 0]
        for turn in sorted(by_turn):
            rows = by_turn[turn]
            prompt = [t["prompt_tokens"] for t in rows if t.get("prompt_tokens", -1) > 0]
            adj = [t["gen_latency_s"] - t["rtt_s"] for t in rows if t.get("rtt_s", -1) >= 0]
            cells = [
                run.name, str(turn), str(len(rows)),
                f"{st.mean(prompt):.0f}" if prompt else "—",
                f"{st.mean(t['completion_tokens'] for t in rows):.0f}",
                f"{st.mean(t['gen_latency_s'] for t in rows):.2f}",
                f"{st.mean(adj):.2f}" if adj else "—",
                f"{st.mean(t['exec_s'] for t in rows):.2f}",
            ]
            print("| " + " | ".join(cells) + " |")
        if rtts:
            print(f"| {run.name} | median RTT | {st.median(rtts):.3f} s | | | | | |")

    print("\n## HumanEvalFix by bug type\n")
    bugs: dict[str, set] = defaultdict(set)
    table: dict[str, dict[str, tuple[int, int]]] = {}
    for run in runs:
        results, _, _ = load_run(run)
        per: dict[str, list[bool]] = defaultdict(list)
        for r in results:
            per[r["bug_type"] or "unknown"].append(bool(r["success"]))
        table[run.name] = {k: (sum(v), len(v)) for k, v in per.items()}
        bugs["all"].update(per)
    kinds = sorted(bugs["all"])
    print("| run | " + " | ".join(kinds) + " |")
    print("|---" * (len(kinds) + 1) + "|")
    for name, per in table.items():
        cells = []
        for k in kinds:
            hit, tot = per.get(k, (0, 0))
            cells.append(f"{100 * hit / tot:.1f}% (n={tot})" if tot else "—")
        print(f"| {name} | " + " | ".join(cells) + " |")

    print("\n## Run provenance\n")
    print("| run | model | format | history | feedback | budget | retries | tokenizer |")
    print("|---|---|---|---|---|---|---|---|")
    for run in runs:
        _, _, cfg = load_run(run)
        if not cfg:
            print(f"| {run.name} | (no config.json) | | | | | | |")
            continue
        print(f"| {run.name} | {cfg.get('model','—')} | {cfg.get('format','—')} "
              f"| {cfg.get('history','last')} | {cfg.get('feedback','attempt')} "
              f"| {cfg.get('budget','—')} | {cfg.get('retries','—')} "
              f"| {cfg.get('tokenizer','—')} |")
    print()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repobench", type=Path)
    ap.add_argument("--hefix", type=Path)
    args = ap.parse_args(argv)
    if args.repobench:
        repobench(args.repobench)
    if args.hefix:
        hefix(args.hefix)
    if not (args.repobench or args.hefix):
        ap.error("give --repobench, --hefix, or both")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
