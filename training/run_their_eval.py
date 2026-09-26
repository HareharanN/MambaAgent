#!/usr/bin/env python3
"""
Run the AUTHORS' OWN evaluation code against an HF checkpoint directory.

Rather than reimplementing test_line / generate_line_preds / DecodeIds and
their metrics (which is where several subtle bugs came from), this imports
their modules directly and only supplies the glue:

  * builds a MambaHFModel around a plain HF checkpoint dir, instead of the
    trainer-state .bin their --use_pretrain path expects
  * patches ground truth in from test.gold, because the CodeXGLUE
    line-completion test.json ships with "gt": "" (leaderboard split)
  * fabricates the argparse namespace their code reads

Everything that touches generation, decoding, or scoring is THEIRS.

Requires:  pip install fuzzywuzzy python-Levenshtein

Usage:
    python run_their_eval.py \\
        --repo ~/models/CMamba-v3/line_comple \\
        --model ~/runs/ft_1024/best \\
        --gold "~/models/CMamba-v3/examples/JavaCorpus/FMFT/3. mamba2-code/test.gold" \\
        --test ~/data/line_completion/test.json

    # sanity-check the harness itself: score THEIR released predictions.
    # should reproduce their published number almost exactly.
    python run_their_eval.py --score-only \\
        --preds "~/models/CMamba-v3/examples/JavaCorpus/FMFT/3. mamba2-code/test.output" \\
        --gold  "~/models/CMamba-v3/examples/JavaCorpus/FMFT/3. mamba2-code/test.gold"
"""

import argparse
import json
import os
import sys
import types


def score_only(preds_p, gold_p):
    """Their metric, applied to two files. Validates the harness."""
    from fuzzywuzzy import fuzz
    preds = [l.rstrip("\n") for l in
             open(os.path.expanduser(preds_p), encoding="utf-8")]
    gold = [l.rstrip("\n") for l in
            open(os.path.expanduser(gold_p), encoding="utf-8")]
    n = min(len(preds), len(gold))
    es = sum(fuzz.ratio(preds[i], gold[i]) for i in range(n)) / n
    em = 100.0 * sum(preds[i].split() == gold[i].split()
                     for i in range(n)) / n
    print(f"\n  N   {n:,}")
    print(f"  EM  {em:.2f}")
    print(f"  ES  {es:.2f}\n")
    return em, es


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="~/models/CMamba-v3/line_comple",
                    help="their line_comple directory")
    ap.add_argument("--model", default="",
                    help="HF checkpoint dir to evaluate")
    ap.add_argument("--test", default="~/data/line_completion/test.json")
    ap.add_argument("--gold", default="")
    ap.add_argument("--tokenizer", default="",
                    help="default: the model dir. Their code hardcodes "
                         "EleutherAI/gpt-neox-20b -- pass it explicitly to "
                         "match them exactly.")
    ap.add_argument("--block-size", type=int, default=1024)
    ap.add_argument("--max-target-length", type=int, default=100)
    ap.add_argument("--eval-batch-size", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--save", default="")
    ap.add_argument("--score-only", action="store_true")
    ap.add_argument("--preds", default="")
    args = ap.parse_args()

    if args.score_only:
        if not (args.preds and args.gold):
            sys.exit("--score-only needs --preds and --gold")
        score_only(args.preds, args.gold)
        return

    if not args.model:
        sys.exit("--model is required")

    # Their test_line reports EM/ES via logger.info. Without a configured
    # root handler those lines are discarded and the run finishes silently.
    import logging
    logging.basicConfig(level=logging.INFO, format="%(message)s",
                        stream=sys.stdout, force=True)

    repo = os.path.expanduser(args.repo)
    if not os.path.isdir(repo):
        sys.exit(f"not a directory: {repo}")
    sys.path.insert(0, repo)

    try:
        from fuzzywuzzy import fuzz  # noqa: F401
    except ImportError:
        sys.exit("pip install fuzzywuzzy python-Levenshtein")

    import torch
    from transformers import AutoTokenizer, AutoModelForCausalLM

    # --- compatibility shims for transformers 5.x --------------------
    # Their code was written against transformers 4.48. Two symbols it
    # imports at module level were removed in 5.x. Both are only used in
    # their train() path, which we never call, so aliasing them is enough
    # to let the module import; evaluation is unaffected.
    import transformers
    if not hasattr(transformers, "AdamW"):
        from torch.optim import AdamW as _AdamW
        transformers.AdamW = _AdamW
        print("  shim: transformers.AdamW -> torch.optim.AdamW")
    if not hasattr(transformers, "get_linear_schedule_with_warmup"):
        try:
            from transformers.optimization import (
                get_linear_schedule_with_warmup as _gls)
        except Exception:
            def _gls(optimizer, num_warmup_steps, num_training_steps,
                     last_epoch=-1):
                from torch.optim.lr_scheduler import LambdaLR
                return LambdaLR(optimizer, lambda _: 1.0, last_epoch)
        transformers.get_linear_schedule_with_warmup = _gls
        print("  shim: transformers.get_linear_schedule_with_warmup")

    # --- their modules, imported not reimplemented -------------------
    import mamba_hf_main as theirs
    from models import MambaHFModel
    from preprocess import lineEvalDataset

    print(f"\n  using their code from : {repo}")

    # --- ground truth ------------------------------------------------
    test_p = os.path.expanduser(args.test)
    rows = [json.loads(l) for l in
            open(test_p, encoding="utf-8") if l.strip()]
    if args.gold:
        gold = [l.rstrip("\n") for l in
                open(os.path.expanduser(args.gold), encoding="utf-8")]
        if len(gold) < len(rows):
            sys.exit(f"gold {len(gold)} < test {len(rows)}")
        for i, r in enumerate(rows):
            r["gt"] = gold[i]
        print(f"  gold patched in       : {args.gold}")
    if all(not r["gt"].strip() for r in rows):
        sys.exit("\n  ERROR: all ground truth is empty. The CodeXGLUE "
                 "line-completion test.json is the held-out leaderboard "
                 "split.\n  Pass --gold with the authors' test.gold.\n")
    if args.limit:
        rows = rows[:args.limit]

    # their lineEvalDataset reads from a file, so write the patched rows out
    patched = os.path.join(os.path.dirname(test_p) or ".",
                           "_patched_test.json")
    with open(patched, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    # --- the namespace their code expects ----------------------------
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    a = types.SimpleNamespace(
        lang="java",
        block_size=args.block_size,
        max_target_length=args.max_target_length,
        eval_batch_size=args.eval_batch_size,
        device=dev,
        n_gpu=1,
        beam_size=1,
        seed=42,
    )

    # --- tokenizer ---------------------------------------------------
    tok_src = os.path.expanduser(args.tokenizer or args.model)
    tok = AutoTokenizer.from_pretrained(tok_src)
    print(f"  tokenizer             : {tok_src}")
    print(f"    vocab {len(tok)}  eos {tok.eos_token_id}")

    # --- model, wrapped exactly as they wrap it ----------------------
    eos_ids = [tok.convert_tokens_to_ids("\u0120;"),
               tok.convert_tokens_to_ids("\u0120}"),
               tok.convert_tokens_to_ids("\u0120{")]
    print(f"  eos ids               : {eos_ids}")

    try:
        base = AutoModelForCausalLM.from_pretrained(
            os.path.expanduser(args.model), dtype=torch.bfloat16)
    except TypeError:
        base = AutoModelForCausalLM.from_pretrained(
            os.path.expanduser(args.model), torch_dtype=torch.bfloat16)
    model = MambaHFModel(base, a, eos_ids).to(dev)
    print(f"  model                 : {args.model}")

    # --- their dataset, their eval loop ------------------------------
    ds = lineEvalDataset(a, tok, "test", patched)
    print(f"  test rows             : {len(ds):,}\n")

    # Wrap their metric call so we capture predictions and the final
    # numbers directly, instead of depending on their logging. The
    # generation, decoding and scoring are still entirely theirs.
    from fuzzywuzzy import fuzz as _fuzz
    captured = {"preds": [], "gts": []}
    _orig_ratio = _fuzz.ratio

    def _ratio(a_, b_):
        captured["preds"].append(a_)
        captured["gts"].append(b_)
        return _orig_ratio(a_, b_)

    theirs.fuzz.ratio = _ratio
    try:
        theirs.test_line(a, tok, ds, model)
    finally:
        theirs.fuzz.ratio = _orig_ratio

    preds, gts = captured["preds"], captured["gts"]
    n = len(preds)
    if n:
        es = sum(_orig_ratio(preds[i], gts[i]) for i in range(n)) / n
        em = 100.0 * sum(preds[i].split() == gts[i].split()
                         for i in range(n)) / n
        print(f"\n{'='*54}")
        print(f"  N   {n:,}")
        print(f"  EM  {em:.2f}")
        print(f"  ES  {es:.2f}")
        pub = (29.39, 65.91)
        print(f"\n  published (Mamba_code FT): EM {pub[0]}  ES {pub[1]}")
        print(f"  deviation                : "
              f"EM {em-pub[0]:+.2f}  ES {es-pub[1]:+.2f}")
        print(f"{'='*54}\n")

        if args.save:
            with open(os.path.expanduser(args.save), "w",
                      encoding="utf-8") as f:
                for p_ in preds:
                    f.write(p_.replace("\n", " ") + "\n")
            print(f"  wrote {args.save}")
    else:
        print("\n  ! no predictions captured")

    try:
        os.remove(patched)
    except OSError:
        pass


if __name__ == "__main__":
    main()
