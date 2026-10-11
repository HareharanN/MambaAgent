#!/usr/bin/env python3
"""Statistics for needle.py results (journal §25.25, §25.28). Standard library only.

    python needle_stats.py needle2_codestral.csv needle2_qwen7b.csv needle2_qwen7b-yarn.csv

Prints, per served model: recall per haystack length with a 95% Wilson
interval, by depth and by corpus, and the "v1 subset" (vllm corpus, the first
three needles, depths 0.1/0.5/0.9) that repeats the earlier nine trials. Then,
for every pair of models, paired tests on the trials both ran (same corpus,
length, depth and needle): exact McNemar and Newcombe's paired 95% interval,
per length and pooled up to and beyond 32K tokens.
"""

from __future__ import annotations

import argparse
import csv
import itertools
import math
from collections import defaultdict

Z95 = 1.959963984540054
V1_NEEDLES = {"DEPLOY_REGION_CODE", "LEGACY_CACHE_SALT", "BUILD_CHANNEL_TOKEN"}
V1_DEPTHS = {0.1, 0.5, 0.9}


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def paired_diff_ci(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    num: float = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0.0)
    phi = num / denom if denom else 0.0
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return p1 - p2, p1 - p2 - delta, p1 - p2 + eps


def load(paths: list[str]) -> dict[str, dict[tuple, int]]:
    """{model: {(corpus, target, depth, needle): hit}}; the last row for a trial wins."""
    out: dict[str, dict[tuple, int]] = defaultdict(dict)
    for path in paths:
        with open(path, newline="", encoding="utf-8") as fh:
            for r in csv.DictReader(fh):
                k = (r["corpus"], int(r["target"]), float(r["depth"]), r["needle"])
                out[r["model"]][k] = int(r["hit"])
    return out


def rate(k: int, n: int) -> str:
    lo, hi = wilson(k, n)
    return f"{k:>3}/{n:<3} {100 * k / n:5.1f}% [{100 * lo:5.1f}, {100 * hi:5.1f}]"


def describe(model: str, trials: dict[tuple, int]) -> None:
    print(f"\n== {model}")
    targets = sorted({k[1] for k in trials})
    depths = sorted({k[2] for k in trials})
    corpora = sorted({k[0] for k in trials})
    for t in targets:
        ks = [k for k in trials if k[1] == t]
        hits = sum(trials[k] for k in ks)
        by_depth = "  ".join(
            f"d{d:.1f} {sum(trials[k] for k in ks if k[2] == d)}/{sum(1 for k in ks if k[2] == d)}"
            for d in depths)
        by_corpus = "  ".join(
            f"{c} {sum(trials[k] for k in ks if k[0] == c)}/{sum(1 for k in ks if k[0] == c)}"
            for c in corpora)
        v1 = [k for k in ks if k[0] == "vllm" and k[3] in V1_NEEDLES and k[2] in V1_DEPTHS]
        v1s = f"  v1 subset {sum(trials[k] for k in v1)}/{len(v1)}" if v1 else ""
        print(f"  {t:>7} tok  {rate(hits, len(ks))}   {by_depth}   {by_corpus}{v1s}")


def compare(m1: str, t1: dict[tuple, int], m2: str, t2: dict[tuple, int]) -> None:
    common = sorted(set(t1) & set(t2))
    if not common:
        return
    print(f"\n== paired: {m1} vs {m2}  ({len(common)} common trials)")

    def line(label: str, ks: list[tuple]) -> None:
        a = sum(1 for k in ks if t1[k] and t2[k])
        b = sum(1 for k in ks if t1[k] and not t2[k])
        c = sum(1 for k in ks if t2[k] and not t1[k])
        d = len(ks) - a - b - c
        diff, lo, hi = paired_diff_ci(a, b, c, d)
        print(f"  {label:<14} {m1} {100 * (a + b) / len(ks):5.1f}%  {m2} {100 * (a + c) / len(ks):5.1f}%"
              f"  diff {100 * diff:+6.1f} pts [{100 * lo:+6.1f}, {100 * hi:+6.1f}]"
              f"  discordant {b}/{c}  p = {mcnemar_exact(b, c):.4f}  (n={len(ks)})")

    for t in sorted({k[1] for k in common}):
        line(f"{t} tok", [k for k in common if k[1] == t])
    short = [k for k in common if k[1] <= 32768]
    long_ = [k for k in common if k[1] > 32768]
    if len({k[1] for k in short}) > 1:
        line("pooled <=32K", short)
    if len({k[1] for k in long_}) > 1:
        line("pooled >32K", long_)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("csv", nargs="+")
    args = ap.parse_args()
    data = load(args.csv)
    for model, trials in data.items():
        describe(model, trials)
    for m1, m2 in itertools.combinations(list(data), 2):
        compare(m1, data[m1], m2, data[m2])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
