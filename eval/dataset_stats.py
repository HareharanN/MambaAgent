#!/usr/bin/env python3
"""Token-length statistics for RepoBench v1.1, by level (Table IV)."""
import itertools
import statistics
from collections import defaultdict
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")
SCAN = 40000        # rows to scan for level/token_num (no tokenizing, fast)
TOKENIZE_PER_LEVEL = 60


def assemble(ex):
    parts = []
    ctx = ex.get("context")
    if isinstance(ctx, list):
        for c in ctx:
            parts.append(c.get("snippet") or c.get("content") or ""
                         if isinstance(c, dict) else str(c))
    elif isinstance(ctx, str):
        parts.append(ctx)
    parts.append(ex.get("import_statement") or "")
    parts.append(ex.get("cropped_code") or ex.get("code") or "")
    return "\n".join(p for p in parts if p)


for repo in ["tianyang/repobench_java_v1.1", "tianyang/repobench_python_v1.1"]:
    for split in ["cross_file_first", "cross_file_random"]:
        try:
            ds = load_dataset(repo, split=split, streaming=True)
            rows = list(itertools.islice(ds, SCAN))
        except Exception as e:
            print(f"\n{repo}/{split}: FAILED -- {type(e).__name__}: {e}")
            continue
        if not rows:
            continue

        by_level = defaultdict(list)
        for r in rows:
            by_level[r.get("level", "?")].append(r)

        print(f"\n=== {repo.split('/')[-1]} / {split}   scanned {len(rows):,}")
        print(f"{'level':>8} {'n':>7} {'their tok_num':>26}   {'gpt-neox tokens':>24}")
        print(f"{'':>8} {'':>7} {'mean':>8}{'med':>9}{'max':>9}   "
              f"{'mean':>8}{'med':>8}{'max':>8}")

        for lvl in sorted(by_level, key=lambda s: (len(s), s)):
            grp = by_level[lvl]
            tn = sorted(r["token_num"] for r in grp if r.get("token_num"))
            sub = grp[::max(1, len(grp) // TOKENIZE_PER_LEVEL)][:TOKENIZE_PER_LEVEL]
            gn = sorted(len(tok(assemble(r))["input_ids"]) for r in sub)
            print(f"{lvl:>8} {len(grp):>7} "
                  f"{statistics.mean(tn):>8.0f}{statistics.median(tn):>9.0f}{tn[-1]:>9} "
                  f"  {statistics.mean(gn):>8.0f}{statistics.median(gn):>8.0f}{gn[-1]:>8}")
