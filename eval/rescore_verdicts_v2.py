#!/usr/bin/env python3
"""
Re-score coherence_probe.py output. Version 2.

v1 failed on the dominant failure mode of these checkpoints: subword noise
that repeats INSIDE a whitespace token. Word-level n-grams never see it, so
'ernateernateernateernate...' and 'dtddtddtddtd...' scored coherent.

v2 adds two checks, both objective and reportable:

  1. CHARACTER-LEVEL consecutive repetition. Catches repetition within a
     token, which word-level checks structurally cannot.

  2. IN-VOCABULARY RATE against the prompt source itself. Extract
     identifier-shaped runs [A-Za-z_][A-Za-z0-9_]* from both the source
     corpus and the completion, and measure what fraction of the
     completion's identifiers actually occur in the corpus. Real Java
     completions draw on the repository's own identifiers and Java
     keywords, so they score high. Tokenizer noise fragments -- ernate,
     dtd, uvant, debted, aeda, opio -- occur nowhere in Java source and
     score near zero.

     This replaces "does it look like Java" as a judgement call with a
     number, which is what the draft's Limitation 3 needs.

Verdicts:

  empty       nothing but whitespace
  whitespace  many tokens generated, almost no content (EOS/newline padding)
  trivial     too little content to judge either way
  degenerate  consecutive repetition, at character or word level
  garbage     substantial non-ASCII, or in-vocabulary rate below the floor
  review      in-vocabulary rate in the ambiguous band -- inspect by hand
  coherent    none of the above

Only `coherent` counts toward a boundary. `review` deliberately does not:
it is a prompt to look, not a result.

Usage:
    python rescore_verdicts.py ft4096_norm.csv \
        --source ~/mamba-eval/normalized_commons.txt --write

    python rescore_verdicts.py ft1024_raw.csv ft4096_raw.csv \
        --source ~/scratch/commons-lang --write

The --source must match the source the sweep was run against; pass the raw
directory for *_raw.csv and the normalised file for *_norm.csv.
"""

import argparse
import csv
import os
import re
import sys

IDENT = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

WHITESPACE_CHAR_FLOOR = 12
WHITESPACE_TOKEN_FLOOR = 32
MIN_CONTENT_WORDS = 5
MIN_IDENTS_TO_JUDGE = 4

CHAR_REPEAT_LIMIT = 3          # 'ernate' x3 back to back is not Java
CHAR_UNIT_MIN, CHAR_UNIT_MAX = 2, 12
WORD_REPEAT_LIMIT = 4
DIVERSITY_FLOOR = 0.30
DIVERSITY_MIN_WORDS = 12

NON_ASCII_LIMIT = 0.05
VOCAB_GARBAGE_FLOOR = 0.40     # below this: not drawn from the corpus at all
VOCAB_REVIEW_FLOOR = 0.70      # between: inspect by hand


def load_vocab(path):
    """Identifier vocabulary of the source corpus (file or directory)."""
    texts = []
    if os.path.isfile(path):
        with open(path, encoding="utf-8", errors="replace") as fh:
            texts.append(fh.read())
    else:
        for root, _dirs, files in os.walk(path):
            for name in files:
                if name.endswith(".java"):
                    with open(os.path.join(root, name),
                              encoding="utf-8", errors="replace") as fh:
                        texts.append(fh.read())
    if not texts:
        sys.exit(f"no source text found at {path}")
    vocab = set()
    for t in texts:
        vocab.update(IDENT.findall(t))
    return vocab


def max_char_repeat(text):
    """(count, unit) of the longest back-to-back repetition of any substring."""
    s = re.sub(r"\s+", "", text)
    n = len(s)
    best = (1, "")
    for unit in range(CHAR_UNIT_MIN, CHAR_UNIT_MAX + 1):
        i = 0
        while i + unit * 2 <= n:
            u = s[i:i + unit]
            k, j = 1, i + unit
            while s[j:j + unit] == u:
                k += 1
                j += unit
            if k > best[0]:
                best = (k, u)
            i += (k - 1) * unit if k > 1 else 1
    return best


def max_word_repeat(words, n):
    if len(words) < n * 2:
        return 1
    grams = [tuple(words[i:i + n]) for i in range(len(words) - n + 1)]
    best = run = 1
    for i in range(n, len(grams), n):
        if grams[i] == grams[i - n]:
            run += 1
            best = max(best, run)
        else:
            run = 1
    return best


def classify(text, completion_tokens, vocab):
    """Returns (verdict, in_vocab_rate_or_empty_string, note)."""
    stripped = text.strip()

    if not stripped:
        return "empty", "", ""

    if completion_tokens >= WHITESPACE_TOKEN_FLOOR and len(stripped) < WHITESPACE_CHAR_FLOOR:
        return "whitespace", "", f"{completion_tokens} tok -> {len(stripped)} chars"

    count, unit = max_char_repeat(stripped)
    if count >= CHAR_REPEAT_LIMIT and len(unit) >= CHAR_UNIT_MIN:
        return "degenerate", "", f"{unit!r} x{count}"

    words = stripped.split()

    for n in (1, 2, 3, 4, 5):
        if max_word_repeat(words, n) >= WORD_REPEAT_LIMIT:
            return "degenerate", "", f"{n}-gram repeat"

    if len(words) >= DIVERSITY_MIN_WORDS:
        if len(set(words)) / len(words) < DIVERSITY_FLOOR:
            return "degenerate", "", "low diversity"

    non_ascii = sum(1 for c in stripped if ord(c) > 127)
    if non_ascii / len(stripped) > NON_ASCII_LIMIT:
        return "garbage", "", "non-ASCII"

    if len(words) < MIN_CONTENT_WORDS:
        return "trivial", "", f"{len(words)} words"

    idents = IDENT.findall(stripped)
    if len(idents) < MIN_IDENTS_TO_JUDGE:
        return "trivial", "", f"{len(idents)} identifiers"

    hits = sum(1 for i in idents if i in vocab)
    rate = hits / len(idents)
    misses = [i for i in idents if i not in vocab][:4]

    if rate < VOCAB_GARBAGE_FLOOR:
        return "garbage", f"{rate:.2f}", "oov: " + ",".join(misses)
    if rate < VOCAB_REVIEW_FLOOR:
        return "review", f"{rate:.2f}", "oov: " + ",".join(misses)
    return "coherent", f"{rate:.2f}", ""


def process(path, vocab, write):
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    if not rows:
        print(f"{path}: empty")
        return

    changed = 0
    for r in rows:
        try:
            ctoks = int(r.get("completion_tokens") or 0)
        except ValueError:
            ctoks = 0
        r["old_verdict"] = r.get("verdict", "")
        verdict, rate, note = classify(r.get("completion", ""), ctoks, vocab)
        r["verdict"] = verdict
        r["in_vocab"] = rate
        r["note"] = note
        if verdict != r["old_verdict"]:
            changed += 1

    print(f"\n=== {os.path.basename(path)}  "
          f"(model={rows[0].get('model','?')}, {len(rows)} rows, "
          f"{changed} changed)")

    targets = []
    for r in rows:
        t = int(r["target"])
        if t not in targets:
            targets.append(t)

    print(f"{'target':>7} {'tok range':>15} {'coh/n':>7}  verdicts")
    boundary, broken = None, False
    for t in targets:
        group = [r for r in rows if int(r["target"]) == t]
        toks = sorted(int(r["prompt_tokens_tokenize"]) for r in group)
        good = sum(1 for r in group if r["verdict"] == "coherent")
        vs = ",".join(sorted({r["verdict"] for r in group}))
        print(f"{t:>7} {toks[0]:>6}-{toks[-1]:<8} {good:>3}/{len(group):<3}  {vs}")
        if good == len(group) and not broken:
            boundary = toks[-1]
        elif good < len(group):
            broken = True

    print(f"\n  coherent at every repeat through "
          f"{boundary if boundary else 'nothing'} verified tokens")

    flagged = [r for r in rows if r["verdict"] == "review"]
    if flagged:
        print(f"\n  NEEDS MANUAL REVIEW ({len(flagged)}):")
        for r in flagged:
            preview = " ".join(r["completion"].split())[:56]
            print(f"    @{int(r['prompt_tokens_tokenize']):>6} "
                  f"vocab={r['in_vocab']}  {r['note']:<28} {preview!r}")

    if write:
        out = path.replace(".csv", "_v2.csv")
        with open(out, "w", newline="", encoding="utf-8") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        print(f"\n  wrote {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("csvs", nargs="+")
    ap.add_argument("--source", required=True,
                    help="the source the sweep ran against (file or directory)")
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()

    vocab = load_vocab(os.path.expanduser(args.source))
    print(f"vocabulary: {len(vocab):,} distinct identifiers from {args.source}")

    for path in args.csvs:
        if not os.path.exists(path):
            print(f"missing: {path}", file=sys.stderr)
            continue
        process(path, vocab, args.write)


if __name__ == "__main__":
    main()
