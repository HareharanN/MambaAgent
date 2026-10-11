#!/usr/bin/env python3
"""The oracle-localization table (journal §25.28): three conditions x two models.

    python eval/repofix/oracle_table.py \
        --codestral RETRIEVED_DIR GOLD_IN_DIR GOLD_ONLY_DIR \
        --qwen      RETRIEVED_DIR GOLD_IN_DIR GOLD_ONLY_DIR

Conditions: retrieved (the normal runs), gold-in (the bug's region guaranteed
among the six offered), gold-only (the bug's region the only editable one).
Prints each run's rates with 95% Wilson intervals, then paired tests (exact
McNemar, Newcombe's interval) between conditions within each model and between
the models within each condition, and the same split by whether retrieval alone
found the bug's region on turn 1.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from mambaagent.evals.repofix import _read_rows
from mambaagent.evals.stats import mcnemar_exact, paired_diff_ci, wilson

CONDITIONS = ("retrieved", "gold-in", "gold-only")
KEYS = [("success", "fixed"), ("edited_bug_region", "region edited"),
        ("edited_bug_lines", "function edited")]


def load(path: Path, expect: str) -> dict[str, dict]:
    rows = {r["task_id"]: r for r in _read_rows(path)}
    modes = {str(r.get("regions_mode", "retrieved")) for r in rows.values()}
    if modes != {expect}:
        raise SystemExit(f"{path} holds --regions {'/'.join(sorted(modes))}, expected {expect}")
    errors = [t for t, r in rows.items() if r.get("error")]
    if errors:
        raise SystemExit(f"{path}: {len(errors)} tasks errored ({errors[:3]}...); rerun it first")
    return rows


def rate(rows: list[dict], key: str) -> str:
    k = sum(bool(r.get(key)) for r in rows)
    lo, hi = wilson(k, len(rows))
    return f"{100 * k / len(rows):5.1f}% [{100 * lo:4.1f}, {100 * hi:4.1f}]"


def paired(label: str, A: dict, B: dict, key: str, tasks: list[str]) -> str:
    a = sum(1 for t in tasks if A[t].get(key) and B[t].get(key))
    b = sum(1 for t in tasks if A[t].get(key) and not B[t].get(key))
    c = sum(1 for t in tasks if B[t].get(key) and not A[t].get(key))
    d = len(tasks) - a - b - c
    diff, lo, hi = paired_diff_ci(a, b, c, d)
    n = len(tasks)
    return (f"  {label:<34} {100 * (a + b) / n:5.1f} vs {100 * (a + c) / n:5.1f}  "
            f"diff {100 * diff:+6.1f} [{100 * lo:+6.1f}, {100 * hi:+6.1f}]  "
            f"{b}/{c}  p = {mcnemar_exact(b, c):.4f}  (n={n})")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--codestral", nargs=3, type=Path, required=True,
                    metavar=("RETRIEVED", "GOLD_IN", "GOLD_ONLY"))
    ap.add_argument("--qwen", nargs=3, type=Path, required=True,
                    metavar=("RETRIEVED", "GOLD_IN", "GOLD_ONLY"))
    args = ap.parse_args()

    runs = {m: {c: load(p, c) for c, p in zip(CONDITIONS, dirs, strict=True)}
            for m, dirs in (("Codestral", args.codestral), ("Qwen", args.qwen))}
    tasks = sorted(set.intersection(*(set(r) for c in runs.values() for r in c.values())))
    mismatch = [t for t in tasks
                if len({runs[m][c][t]["mutation_id"] for m in runs for c in CONDITIONS}) > 1]
    if mismatch:
        raise SystemExit(f"task ids name different bugs across runs: {mismatch[:3]}")
    found = [t for t in tasks if runs["Codestral"]["gold-in"][t]["gold_inserted"]
             and not runs["Codestral"]["gold-in"][t]["gold_inserted"][0]]
    missed = [t for t in tasks if t not in found]
    print(f"{len(tasks)} tasks in all six runs; retrieval alone offered the bug's region "
          f"on turn 1 in {len(found)}, missed it in {len(missed)}\n")

    print(f"{'model':<10} {'condition':<10} " + "  ".join(f"{label:<24}" for _, label in KEYS)
          + "  fixed turn 1   parse  validate  exec")
    for m, by_cond in runs.items():
        for c in CONDITIONS:
            rows = [by_cond[c][t] for t in tasks]
            stages = [s for r in rows for s in r["stages"]]
            print(f"{m:<10} {c:<10} " + "  ".join(f"{rate(rows, k):<24}" for k, _ in KEYS)
                  + f"  {100 * sum(r['success_turn'] == 1 for r in rows) / len(rows):5.1f}%"
                  + f"   {stages.count('parse'):>5}  {stages.count('validate'):>8}"
                  + f"  {stages.count('exec'):>4}")

    for key, label in KEYS:
        print(f"\n{label}, paired:")
        for m, by_cond in runs.items():
            for x, y in (("retrieved", "gold-in"), ("gold-in", "gold-only"),
                         ("retrieved", "gold-only")):
                print(paired(f"{m}: {x} vs {y}", by_cond[x], by_cond[y], key, tasks))
        for c in CONDITIONS:
            print(paired(f"Codestral vs Qwen, {c}", runs["Codestral"][c], runs["Qwen"][c],
                         key, tasks))

    # Where retrieval found the bug, gold-in changes nothing on turn 1: the prompt
    # is the normal run's, so the turn-1 attempt should end the same way unless
    # greedy decoding moved across sessions or GPUs (measured at <=2/164, §25.21).
    print("\nconsistency, tasks where retrieval found the bug (turn-1 prompt identical):")
    for m, by_cond in runs.items():
        same = sum(1 for t in found
                   if by_cond["retrieved"][t]["stages"][:1] == by_cond["gold-in"][t]["stages"][:1]
                   and (by_cond["retrieved"][t]["success_turn"] == 1)
                   == (by_cond["gold-in"][t]["success_turn"] == 1))
        print(f"  {m:<10} same turn-1 stage and result in {same} of {len(found)} tasks")

    print("\nfixed, split by whether retrieval alone found the bug's region on turn 1:")
    for subset, ts in (("retrieval found it", found), ("retrieval missed it", missed)):
        if not ts:
            continue
        for c in CONDITIONS:
            print(paired(f"{subset}: Codestral vs Qwen, {c}", runs["Codestral"][c],
                         runs["Qwen"][c], "success", ts))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
