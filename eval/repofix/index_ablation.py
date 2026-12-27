"""AST indexing against fixed line windows: a paired comparison of two dry runs.

    python eval/repofix/index_ablation.py AST_DIR LINES_DIR [--published DIR]

Both directories come from ``mambaagent-repofix --localize-only``, the second
with ``--chunking lines``. No model is involved. Differences are AST minus lines.

R@k, MRR and nDCG@10 score the rank of the bug's region. The two indexes make
regions of different sizes, so six regions are not the same amount of code:
``R@4096tok`` walks each ranking until its regions exceed 4,096 tokens, and
``region tokens`` is what the six offered regions cost. ``bug function whole``
is the share of tasks where the function holding the bug is wholly among the
offered regions, which a whole-function edit needs.

``--published`` checks that the AST run offers what an earlier run offered.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from statistics import mean, median

import numpy as np

from mambaagent.evals.stats import mcnemar_exact, paired_diff_ci

TOKENS = 4096


def load(path: Path, chunking: str | None = None) -> dict[str, dict]:
    with (path / "localize.jsonl").open(encoding="utf-8") as fh:
        rows = {r["task_id"]: r for r in map(json.loads, filter(str.strip, fh))}
    found = {r.get("chunking") for r in rows.values()}
    if chunking and found != {chunking}:
        raise SystemExit(f"{path} holds chunking {found}, expected {chunking}")
    return rows


def at(r: dict, k: int) -> bool:
    return bool(r["region_depth"] and r["region_depth"] <= k)


def in_tokens(r: dict) -> bool:
    d = r["region_depth"]
    return bool(d and sum(r["ranked_tokens"][:d]) <= TOKENS)


def rr(r: dict) -> float:
    return 1 / r["region_depth"] if r["region_depth"] else 0.0


def ndcg(r: dict) -> float:
    return 1 / math.log2(1 + r["region_depth"]) if at(r, 10) else 0.0


def boot(x: np.ndarray) -> tuple[float, float]:
    """Percentile bootstrap over tasks: 10,000 resamples, seed 0."""
    idx = np.random.default_rng(0).integers(0, len(x), (10_000, len(x)))
    lo, hi = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return float(lo), float(hi)


def chance(r: dict, k: int) -> float:
    return min(1.0, k / r["library_regions"])


def report(A: dict[str, dict], B: dict[str, dict], tasks: list[str]) -> None:
    n = len(tasks)
    print(f"\nn = {n}{'':<21}{'AST':>8}{'lines':>8}   AST - lines [95% CI]")
    binary = [("R@1", lambda r: at(r, 1)), ("R@6 (offered)", lambda r: at(r, 6)),
              (f"R@{TOKENS}tok", in_tokens),
              ("bug function whole", lambda r: bool(r["function_whole"]))]
    for name, f in binary:
        a = sum(f(A[t]) and f(B[t]) for t in tasks)
        b = sum(f(A[t]) and not f(B[t]) for t in tasks)
        c = sum(f(B[t]) and not f(A[t]) for t in tasks)
        diff, lo, hi = paired_diff_ci(a, b, c, n - a - b - c)
        print(f"  {name:<24}{100 * (a + b) / n:>8.1f}{100 * (a + c) / n:>8.1f}   "
              f"{100 * diff:+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
              f"{b}/{c}  p = {mcnemar_exact(b, c):.4f}")
    for name, f in (("MRR", rr), ("nDCG@10", ndcg)):
        x, y = (np.array([f(R[t]) for t in tasks]) for R in (A, B))
        d, (lo, hi) = x - y, boot(x - y)
        cis = "  ".join("[{:.3f}, {:.3f}]".format(*boot(v)) for v in (x, y))
        print(f"  {name:<24}{x.mean():>8.3f}{y.mean():>8.3f}   "
              f"{d.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]  each: {cis}")
    for name, f in (("chance R@6", lambda r: 100 * chance(r, 6)),
                    ("library regions", lambda r: r["library_regions"])):
        print(f"  {name:<24}{mean(f(A[t]) for t in tasks):>8.1f}"
              f"{mean(f(B[t]) for t in tasks):>8.1f}")
    for name, key in (("region tokens, median", "region_tokens"),
                      ("prompt tokens, median", "prompt_tokens")):
        print(f"  {name:<24}{median(A[t][key] for t in tasks):>8.0f}"
              f"{median(B[t][key] for t in tasks):>8.0f}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ast", type=Path)
    ap.add_argument("lines", type=Path)
    ap.add_argument("--published", type=Path, help="an earlier AST run to reproduce")
    args = ap.parse_args()
    A, B = load(args.ast, "ast"), load(args.lines, "lines")
    if A.keys() != B.keys():
        raise SystemExit("the two runs hold different tasks")
    counters = {r["token_counter"] for r in [*A.values(), *B.values()]}
    print(f"token counter: {', '.join(sorted(counters))}")
    if len(counters) != 1:
        raise SystemExit("the two runs used different token counters")
    if args.published:
        P = load(args.published)
        same = sum(all(P[t][k] == A[t][k] for k in ("regions", "region_depth", "offered"))
                   for t in A)
        print(f"AST run reproduces {args.published.name}: {same}/{len(A)} tasks identical")
    report(A, B, list(A))
    print("\nwithout inflection (6 library regions, so R@6 is trivial):", end="")
    report(A, B, [t for t in A if A[t]["repo"] != "inflection"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
