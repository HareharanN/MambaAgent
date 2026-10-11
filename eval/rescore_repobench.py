#!/usr/bin/env python3
"""Re-score RepoBench results from the stored raw model outputs.

Why: `--postprocess firstline` takes the first non-empty line of the response.
Qwen2.5-Coder-7B-Instruct routinely writes an explanatory comment first and the
requested code on the next line, so a correct answer scores near zero:

    RAW : ' // 处理数据库配置\\n            DbDataModel dbDataModel = new DbDataModel();'
    GOLD: 'DbDataModel dbDataModel = new DbDataModel();'

The three extraction rules below are applied identically to every response
and never look at the gold line; `anywhere` is a bound that, by definition,
does:

  firstline  the first non-empty line.
  firstcode  strip markdown fences (take the first fenced block), then skip
             leading blank and comment-only lines; take the first remaining line.
  codeonly   firstcode with the two defects the hand check (journal §25.27)
             found in it corrected:
             (1) a fence that follows code closes it. Qwen-Instruct often writes
                 the code, then a stray ``` and a prose explanation; firstcode
                 took the prose. Use the text before the first fence when it
                 holds a code line, and the first fenced block only when
                 nothing precedes it.
             (2) compare code, not comments: a trailing // comment (outside
                 string and char literals) is dropped from both the prediction
                 and the gold before comparing.
  anywhere   an upper bound, not a metric: the gold line (normalised as in
             codeonly) appears as any line of the response.

EM is whitespace-split equality; ES is the rapidfuzz Indel ratio.

Usage:
    python rescore_repobench.py ~/artifact/results/repobench
    python rescore_repobench.py ~/artifact/results/repobench --csv rescored.csv
    python rescore_repobench.py ~/artifact/results/repobench --audit 30 --seed 2026
"""

from __future__ import annotations

import argparse
import csv
import math
import random
import re
import sys
from math import comb
from pathlib import Path

from rapidfuzz.fuzz import ratio as fuzz_ratio

csv.field_size_limit(10_000_000)

_FENCE = re.compile(r"^\s*(?:`{3,}|~{3,})")
_COMMENT = re.compile(r"^\s*(?://|#|/\*|\*/|\*(?!\w))")
Z95 = 1.959963984540054
RULES = ("firstline", "firstcode", "codeonly", "anywhere")
MODEL_CELL = "sweep_b8192"
MODEL_PAIRS = (("codestral", "qwen7bbase"), ("codestral", "qwen7b"), ("qwen7bbase", "qwen7b"))


def is_comment(line: str) -> bool:
    return bool(_COMMENT.match(line))


def strip_fences(text: str) -> str:
    """Return the contents of the first fenced block, else the text unchanged."""
    lines = text.splitlines()
    starts = [i for i, ln in enumerate(lines) if _FENCE.match(ln)]
    if not starts:
        return text
    i = starts[0]
    end = next((j for j in range(i + 1, len(lines)) if _FENCE.match(lines[j])), len(lines))
    return "\n".join(lines[i + 1:end])


def first_line(text: str) -> str:
    for ln in text.splitlines():
        if ln.strip():
            return ln.strip()
    return ""


def first_code(text: str) -> str:
    body = strip_fences(text)
    for ln in body.splitlines():
        if ln.strip() and not is_comment(ln):
            return ln.strip()
    return first_line(body)


def code_part(line: str) -> str:
    """The line without a trailing // comment; // inside a string or char literal is kept."""
    quote, i = None, 0
    while i < len(line):
        ch = line[i]
        if quote:
            if ch == "\\":
                i += 2
                continue
            if ch == quote:
                quote = None
        elif ch in "\"'":
            quote = ch
        elif line.startswith("//", i):
            return line[:i].rstrip()
        i += 1
    return line.rstrip()


def _body(text: str) -> list[str]:
    """Text before the first fence if it holds code, else the first fenced block."""
    lines = text.splitlines()
    fences = [i for i, ln in enumerate(lines) if _FENCE.match(ln)]
    if not fences:
        return lines
    before = lines[:fences[0]]
    if any(ln.strip() and not is_comment(ln) for ln in before):
        return before
    j = fences[0]
    end = next((k for k in range(j + 1, len(lines)) if _FENCE.match(lines[k])), len(lines))
    return lines[j + 1:end]


def code_only(text: str) -> str:
    body = _body(text)
    for ln in body:
        if ln.strip() and not is_comment(ln):
            return code_part(ln.strip())
    for ln in body:
        if ln.strip():
            return code_part(ln.strip())
    return ""


def score(pred: str, gold: str) -> tuple[int, float]:
    return int(pred.split() == gold.split()), fuzz_ratio(pred, gold)


def anywhere(text: str, gold: str) -> int:
    g = code_part(gold).split()
    return int(any(code_part(ln.strip()).split() == g for ln in text.splitlines()
                   if ln.strip() and not _FENCE.match(ln)))


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def wilson(k: int, n: int, z: float = Z95) -> tuple[float, float]:
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denom
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denom
    return (max(0.0, centre - half), min(1.0, centre + half))


def paired_diff_ci(a: int, b: int, c: int, d: int, z: float = Z95) -> tuple[float, float, float]:
    """p1 - p2 and its Newcombe (1998) method-10 interval; a both, b only 1, c only 2, d neither."""
    n = a + b + c + d
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n, z)
    l2, u2 = wilson(a + c, n, z)
    denom = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    num = a * d - b * c
    if num > 0:
        num = max(num - n / 2, 0.0)
    phi = num / denom if denom else 0.0
    delta = math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    eps = math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return p1 - p2, p1 - p2 - delta, p1 - p2 + eps


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rescore(rows: list[dict]) -> dict:
    n = len(rows)
    out = {"n": n}
    for name, fn in (("firstline", first_line), ("firstcode", first_code), ("codeonly", code_only)):
        ems, ess, empty = [], [], 0
        for r in rows:
            pred = fn(r.get("raw", ""))
            gold = r["gold"].strip()
            em, es = score(pred, code_part(gold) if name == "codeonly" else gold)
            ems.append(em)
            ess.append(es)
            empty += not pred
            r[f"em_{name}"] = em
        out[name] = {"em": 100 * sum(ems) / n, "es": sum(ess) / n, "empty": empty}
    hits = [anywhere(r.get("raw", ""), r["gold"].strip()) for r in rows]
    for r, h in zip(rows, hits, strict=True):
        r["em_anywhere"] = h
    out["anywhere"] = {"em": 100 * sum(hits) / n}
    out["gold_is_comment"] = sum(is_comment(r["gold"]) for r in rows)
    out["gold_trailing_comment"] = sum(code_part(r["gold"].strip()) != r["gold"].strip() for r in rows)
    return out


def cell_name(path: Path) -> tuple[str, str]:
    model, _, rest = path.stem.partition("_")
    return model, rest


def paired(ra: list[dict], rb: list[dict], rule: str) -> str:
    x = [r[f"em_{rule}"] for r in ra]
    y = [r[f"em_{rule}"] for r in rb]
    a = sum(1 for i, j in zip(x, y, strict=True) if i and j)
    b = sum(1 for i, j in zip(x, y, strict=True) if i and not j)
    c = sum(1 for i, j in zip(x, y, strict=True) if j and not i)
    d = len(x) - a - b - c
    diff, lo, hi = paired_diff_ci(a, b, c, d)
    n = len(x)
    return (f"{100 * (a + b) / n:5.1f} vs {100 * (a + c) / n:5.1f}  {b:>2}/{c:<2} discordant  "
            f"p = {mcnemar_exact(b, c):.4f}  diff {100 * diff:+5.1f} [{100 * lo:+5.1f}, {100 * hi:+5.1f}]")


def audit(cells: dict, k: int, seed: int) -> None:
    models = [m for m in ("codestral", "qwen7bbase", "qwen7b") if (m, MODEL_CELL) in cells]
    rows = {m: cells[(m, MODEL_CELL)] for m in models}
    n = len(next(iter(rows.values())))
    sample = sorted(random.Random(seed).sample(range(n), k))
    print(f"\nhand-check sample, {MODEL_CELL}, seed {seed}, k {k}: {sample}")
    for i in sample:
        print(f"\n#{i}  {rows[models[0]][i].get('repo', '')}\n  GOLD: {rows[models[0]][i]['gold']!r}")
        for m in models:
            r = rows[m][i]
            print(f"  {m:<11} firstcode EM {r['em_firstcode']}  codeonly EM {r['em_codeonly']}  "
                  f"pred {first_code(r['raw'])!r}")
            print(f"  {'':<11} raw {chr(10).join(r['raw'].splitlines()[:4])!r}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--csv", type=Path, help="write the table here")
    ap.add_argument("--audit", type=int, default=0, help="print K random tasks for a hand check")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args(argv)

    files = sorted(args.directory.glob("*.csv"))
    if not files:
        return print(f"no CSVs in {args.directory}", file=sys.stderr) or 2

    table, cells = [], {}
    for path in files:
        rows = load(path)
        if not rows or "raw" not in rows[0]:
            continue
        model, cell = cell_name(path)
        res = rescore(rows)
        cells[(model, cell)] = rows
        table.append({
            "model": model, "cell": cell, "n": res["n"],
            **{f"em_{r}": round(res[r]["em"], 2) for r in RULES},
            **{f"es_{r}": round(res[r]["es"], 2) for r in RULES[:3]},
            **{f"empty_{r}": res[r]["empty"] for r in RULES[:3]},
            "gold_is_comment": res["gold_is_comment"],
            "gold_trailing_comment": res["gold_trailing_comment"],
        })

    width = max(len(r["cell"]) for r in table)
    print(f"{'model':<10} {'cell':<{width}} {'EM line':>8} {'EM code':>8} {'EM only':>8} {'EM any':>7}"
          f" {'ES line':>8} {'ES code':>8} {'ES only':>8}")
    for r in sorted(table, key=lambda r: (r["model"], r["cell"])):
        print(f"{r['model']:<10} {r['cell']:<{width}} {r['em_firstline']:>8.2f} {r['em_firstcode']:>8.2f} "
              f"{r['em_codeonly']:>8.2f} {r['em_anywhere']:>7.2f} {r['es_firstline']:>8.2f} "
              f"{r['es_firstcode']:>8.2f} {r['es_codeonly']:>8.2f}")

    print(f"\ngold line is a comment in {max(r['gold_is_comment'] for r in table)}/{table[0]['n']} tasks; "
          f"ends in a // comment in {max(r['gold_trailing_comment'] for r in table)}/{table[0]['n']}")
    print("EM any is an upper bound (the gold line anywhere in the output), not a metric.")

    print("\npaired tests across cells (exact McNemar; Newcombe 95% CI of the difference, EM points):")
    for model in sorted({m for m, _ in cells}):
        for a, b in (("abl2k_retrieve", "abl2k_truncate"), ("abl2k_gold", "abl2k_retrieve_k1"),
                     ("abl2k_retrieve", "abl2k_none")):
            ra, rb = cells.get((model, a)), cells.get((model, b))
            if ra and rb:
                for rule in ("firstcode", "codeonly"):
                    print(f"  {model:<10} {a} vs {b} [{rule}]: {paired(ra, rb, rule)}")

    print(f"\npaired tests across models, {MODEL_CELL}:")
    for a, b in MODEL_PAIRS:
        ra, rb = cells.get((a, MODEL_CELL)), cells.get((b, MODEL_CELL))
        if not ra or not rb:
            continue
        if [r["gold"] for r in ra] != [r["gold"] for r in rb]:
            print(f"  {a} vs {b}: different tasks, skipped")
            continue
        for rule in RULES:
            print(f"  {a:>10} vs {b:<10} [{rule:<9}] {paired(ra, rb, rule)}")

    if args.audit:
        audit(cells, args.audit, args.seed)

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
