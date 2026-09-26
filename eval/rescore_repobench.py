#!/usr/bin/env python3
"""Re-score RepoBench results from the stored raw model outputs.

Why: `--postprocess firstline` takes the first non-empty line of the response.
Qwen2.5-Coder-7B-Instruct routinely writes an explanatory comment first and the
requested code on the next line, so a correct answer scores near zero:

    RAW : ' // 处理数据库配置\\n            DbDataModel dbDataModel = new DbDataModel();'
    GOLD: 'DbDataModel dbDataModel = new DbDataModel();'

Codestral rarely does this. Measuring the two with `firstline` therefore
compares output formatting, not repository-level capability.

`firstcode` applies one fixed rule to every response, identically for both
models and without looking at the gold line: strip markdown fences, then skip
leading blank and comment-only lines, then take the first remaining line. If a
response is nothing but comments, its first non-empty line is used.

The rule mis-scores tasks whose gold line is itself a comment; that fraction is
reported so the cost is visible. Both scorings are printed side by side: the
gap between them is how much of an instruct model's apparent weakness on a raw
completion benchmark is formatting.

Usage:
    python rescore_repobench.py ~/mamba-eval/rq2_results
    python rescore_repobench.py ~/mamba-eval/rq2_results --csv rescored.csv
"""

from __future__ import annotations

import argparse
import csv
import re
import sys
from math import comb
from pathlib import Path

from rapidfuzz.fuzz import ratio as fuzz_ratio

csv.field_size_limit(10_000_000)

_FENCE = re.compile(r"^\s*(?:`{3,}|~{3,})")
_COMMENT = re.compile(r"^\s*(?://|#|/\*|\*/|\*(?!\w))")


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


def score(pred: str, gold: str) -> tuple[int, float]:
    return int(pred.split() == gold.split()), fuzz_ratio(pred, gold)


def mcnemar_exact(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    return min(1.0, 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n)


def load(path: Path) -> list[dict]:
    with path.open(encoding="utf-8", newline="") as fh:
        return list(csv.DictReader(fh))


def rescore(rows: list[dict]) -> dict:
    n = len(rows)
    out = {"n": n}
    for name, fn in (("firstline", first_line), ("firstcode", first_code)):
        ems, ess, empty = [], [], 0
        for r in rows:
            pred = fn(r.get("raw", ""))
            em, es = score(pred, r["gold"].strip())
            ems.append(em)
            ess.append(es)
            empty += not pred
            r[f"em_{name}"] = em
        out[name] = {"em": 100 * sum(ems) / n, "es": sum(ess) / n, "empty": empty}
    out["gold_is_comment"] = sum(is_comment(r["gold"]) for r in rows)
    return out


def cell_name(path: Path) -> tuple[str, str]:
    stem = path.stem
    model, _, rest = stem.partition("_")
    return model, rest


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--csv", type=Path, help="write the table here")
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
            "em_firstline": round(res["firstline"]["em"], 2),
            "em_firstcode": round(res["firstcode"]["em"], 2),
            "es_firstline": round(res["firstline"]["es"], 2),
            "es_firstcode": round(res["firstcode"]["es"], 2),
            "empty_firstline": res["firstline"]["empty"],
            "empty_firstcode": res["firstcode"]["empty"],
            "gold_is_comment": res["gold_is_comment"],
        })

    width = max(len(r["cell"]) for r in table)
    print(f"{'model':<10} {'cell':<{width}} {'EM line':>8} {'EM code':>8} {'Δ':>6}"
          f" {'ES line':>8} {'ES code':>8} {'Δ':>6}")
    for r in sorted(table, key=lambda r: (r["model"], r["cell"])):
        print(f"{r['model']:<10} {r['cell']:<{width}} {r['em_firstline']:>8.2f} "
              f"{r['em_firstcode']:>8.2f} {r['em_firstcode'] - r['em_firstline']:>+6.2f} "
              f"{r['es_firstline']:>8.2f} {r['es_firstcode']:>8.2f} "
              f"{r['es_firstcode'] - r['es_firstline']:>+6.2f}")

    comments = {r["gold_is_comment"] for r in table}
    print(f"\ngold line is itself a comment in {max(comments)}/{table[0]['n']} tasks "
          "(those are mis-scored by firstcode, equally for both models)")

    # Paired tests on the claims that matter, under the corrected scoring.
    print("\npaired tests (McNemar exact, firstcode EM):")
    for model in sorted({m for m, _ in cells}):
        for a, b in (("abl2k_retrieve", "abl2k_truncate"),
                     ("abl2k_gold", "abl2k_retrieve_k1"),
                     ("abl2k_retrieve", "abl2k_none")):
            ra, rb = cells.get((model, a)), cells.get((model, b))
            if not ra or not rb:
                continue
            only_a = sum(x["em_firstcode"] and not y["em_firstcode"] for x, y in zip(ra, rb))
            only_b = sum(y["em_firstcode"] and not x["em_firstcode"] for x, y in zip(ra, rb))
            p = mcnemar_exact(only_a, only_b)
            print(f"  {model:<10} {a} vs {b}: {only_a} / {only_b} discordant, p = {p:.3f}")

    if args.csv:
        with args.csv.open("w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(table[0].keys()))
            w.writeheader()
            w.writerows(table)
        print(f"\nwrote {args.csv}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
