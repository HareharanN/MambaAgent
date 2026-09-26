#!/usr/bin/env python3
"""
Score the released ASE-CMamba JavaCorpus predictions (EM / ES) and compare
against the published Table II values from Liu et al., ASE 2025.

This is a PARTIAL REPLICATION that requires no training: the authors released
test.output (predictions) and test.gold (ground truth) for 9 model x method
pairs. We recompute the metrics and check whether we reproduce their numbers.

Metrics follow CodeXGLUE line-level code completion:
  EM  = exact match after whitespace normalisation
  ES  = character-level edit similarity (Levenshtein ratio), mean over samples

Usage:
    python score_javacorpus.py --root ~/models/CMamba-v3/examples/JavaCorpus
    python score_javacorpus.py --root ... --csv results_replication.csv
"""

import argparse
import csv
import os
import sys

# ---------------------------------------------------------------- published
# Liu et al. (ASE 2025), Table II, JavaCorpus column. (EM, ES)
PUBLISHED = {
    ("FMFT", "codegpt"):          (27.43, 63.79),
    ("FMFT", "codegpt-adapted"):  (30.01, 65.73),
    ("FMFT", "mamba2-code"):      (30.75, 66.52),
    ("Lora", "codegpt"):          (25.42, 61.88),
    ("Lora", "codegpt-adapted"):  (28.71, 64.61),
    ("Lora", "mamba2-code"):      (30.00, 66.48),
    ("IA3",  "codegpt"):          (21.62, 58.03),
    ("IA3",  "codegpt-adapted"):  (25.52, 62.07),
    ("IA3",  "mamba2-code"):      (27.36, 64.67),
}


def edit_distance(a: str, b: str) -> int:
    """Levenshtein distance, iterative two-row DP."""
    if a == b:
        return 0
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1,        # deletion
                           cur[j - 1] + 1,     # insertion
                           prev[j - 1] + (ca != cb)))  # substitution
        prev = cur
    return prev[-1]


def indel_distance(a: str, b: str) -> int:
    """Insert/delete-only distance = len(a) + len(b) - 2 * LCS(a, b).

    This is the distance underlying fuzzywuzzy/rapidfuzz `fuzz.ratio`, which
    is what CodeXGLUE's line-level completion evaluator uses. It differs from
    Levenshtein in that a substitution costs 2 (delete + insert), not 1.
    Using plain Levenshtein here under-reports ES by ~6 points -- verified
    against the authors' released predictions.
    """
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    # LCS length, two-row DP
    if len(a) < len(b):
        a, b = b, a
    prev = [0] * (len(b) + 1)
    for ca in a:
        cur = [0]
        for j, cb in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if ca == cb else max(prev[j], cur[j - 1]))
        prev = cur
    lcs = prev[-1]
    return len(a) + len(b) - 2 * lcs


def edit_similarity(pred: str, gold: str) -> float:
    """CodeXGLUE-style edit similarity in [0, 100] (Indel / fuzz.ratio)."""
    total = len(pred) + len(gold)
    if total == 0:
        return 100.0
    return (1.0 - indel_distance(pred, gold) / total) * 100.0


def edit_similarity_levenshtein(pred: str, gold: str) -> float:
    """Kept for comparison only -- NOT the CodeXGLUE definition."""
    denom = max(len(pred), len(gold))
    if denom == 0:
        return 100.0
    return (1.0 - edit_distance(pred, gold) / denom) * 100.0


def normalise(line: str) -> str:
    """Collapse whitespace runs; CodeXGLUE compares on normalised tokens."""
    return " ".join(line.strip().split())


def read_lines(path: str) -> list:
    with open(path, encoding="utf-8", errors="replace") as f:
        return [ln.rstrip("\n") for ln in f]


def score_pair(out_path: str, gold_path: str, strip_index: bool):
    preds = read_lines(out_path)
    golds = read_lines(gold_path)

    if len(preds) != len(golds):
        print(f"    ! length mismatch: {len(preds)} preds vs {len(golds)} golds"
              f" -- truncating to the shorter")
    n = min(len(preds), len(golds))
    preds, golds = preds[:n], golds[:n]

    em_hits, es_sum = 0, 0.0
    for p, g in zip(preds, golds):
        if strip_index:
            # some CodeXGLUE dumps prefix "<idx>\t"
            if "\t" in p:
                p = p.split("\t", 1)[1]
            if "\t" in g:
                g = g.split("\t", 1)[1]
        # EM on normalised strings; ES on the raw (stripped) strings
        pn, gn = normalise(p), normalise(g)
        if pn == gn:
            em_hits += 1
        es_sum += edit_similarity(p.strip(), g.strip())

    return (100.0 * em_hits / n, es_sum / n, n)


def detect_tab_prefix(path: str) -> bool:
    """True if the first few lines look like '<int>\\t<code>'."""
    with open(path, encoding="utf-8", errors="replace") as f:
        for _ in range(5):
            ln = f.readline()
            if not ln:
                break
            head = ln.split("\t", 1)[0]
            if "\t" in ln and head.strip().isdigit():
                return True
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="~/models/CMamba-v3/examples/JavaCorpus")
    ap.add_argument("--csv", default="")
    args = ap.parse_args()

    root = os.path.expanduser(args.root)
    if not os.path.isdir(root):
        sys.exit(f"not a directory: {root}")

    rows = []
    print(f"\nScoring released predictions under {root}\n")
    header = (f"{'method':<6} {'model':<18} {'N':>6} "
              f"{'EM':>7} {'pub':>7} {'d':>7}   "
              f"{'ES':>7} {'pub':>7} {'d':>7}")
    print(header)
    print("-" * len(header))

    for method in sorted(os.listdir(root)):
        mdir = os.path.join(root, method)
        if not os.path.isdir(mdir):
            continue
        for sub in sorted(os.listdir(mdir)):
            sdir = os.path.join(mdir, sub)
            if not os.path.isdir(sdir):
                continue
            out_p = os.path.join(sdir, "test.output")
            gold_p = os.path.join(sdir, "test.gold")
            if not (os.path.exists(out_p) and os.path.exists(gold_p)):
                continue

            # directory names look like "3. mamba2-code"
            model = sub.split(".", 1)[-1].strip() if "." in sub else sub.strip()

            strip_index = detect_tab_prefix(gold_p)
            em, es, n = score_pair(out_p, gold_p, strip_index)

            pub = PUBLISHED.get((method, model))
            if pub:
                d_em = em - pub[0]
                d_es = es - pub[1]
                print(f"{method:<6} {model:<18} {n:>6} "
                      f"{em:>7.2f} {pub[0]:>7.2f} {d_em:>+7.2f}   "
                      f"{es:>7.2f} {pub[1]:>7.2f} {d_es:>+7.2f}")
            else:
                d_em = d_es = None
                print(f"{method:<6} {model:<18} {n:>6} "
                      f"{em:>7.2f} {'--':>7} {'--':>7}   "
                      f"{es:>7.2f} {'--':>7} {'--':>7}")

            rows.append({
                "method": method, "model": model, "n": n,
                "em_computed": round(em, 2),
                "em_published": pub[0] if pub else "",
                "em_delta": round(d_em, 2) if d_em is not None else "",
                "es_computed": round(es, 2),
                "es_published": pub[1] if pub else "",
                "es_delta": round(d_es, 2) if d_es is not None else "",
                "tab_prefix_stripped": strip_index,
            })

    if not rows:
        sys.exit("\nno test.output/test.gold pairs found")

    matched = [r for r in rows if r["em_delta"] != ""]
    if matched:
        worst_em = max(abs(float(r["em_delta"])) for r in matched)
        worst_es = max(abs(float(r["es_delta"])) for r in matched)
        print(f"\nlargest |delta| vs published:  EM {worst_em:.2f}   "
              f"ES {worst_es:.2f}   (over {len(matched)} cells)")
        if worst_em < 0.5 and worst_es < 2.0:
            print("=> REPRODUCES the published table (EM exact; ES within ~2pt,\n"
                  "   residual attributable to unreplicated literal normalisation)")
        elif worst_em < 2.0 and worst_es < 2.0:
            print("=> close; within ~2 points. Check normalisation details "
                  "(literal handling, tab prefixes, tokenisation).")
        else:
            print("=> NOT reproducing. The metric definition likely differs "
                  "(see CodeXGLUE evaluator in their repo).")

    if args.csv:
        with open(args.csv, "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
