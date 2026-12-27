#!/usr/bin/env python3
"""
Repository-level completion harness for RepoBench v1.1.

One interface, any OpenAI-compatible endpoint behind it. Used for both RQ2
(accuracy across context lengths) and RQ4 (retrieval ablation at a fixed
token budget), because the only thing that changes between them is
--context-mode and --budget.

WHAT IT DOES
  1. Streams RepoBench v1.1 samples, filtered to one level.
  2. Assembles a prompt under a token budget B: cross-file context selected
     by --context-mode, then the import statement, then the cropped in-file
     code. The in-file part is never truncated -- it is what the model is
     completing from. Context is what gets cut.
  3. Calls /v1/completions (or /v1/chat/completions with --chat).
  4. Post-processes, then scores EM and ES against `next_line`.

CONTEXT MODES -- RQ4 falls out of this flag
  none      no cross-file context at all (lower bound)
  truncate  context in dataset order, cut to fit (naive baseline)
  gold      only the gold snippet, per `gold_snippet_index` (oracle)
  retrieve  top-k by embedding similarity to the in-file code
            (needs: uv pip install sentence-transformers)

METRICS -- matched to Phase 1 §22.2 so numbers stay comparable
  EM  whitespace-split equality, text.split() == gt.split()
  ES  rapidfuzz Indel ratio (= fuzzywuzzy fuzz.ratio)

POST-PROCESSING
  Both planned 7B arms are instructed models on a raw completion benchmark
  (§15.3), so output may arrive fenced or prefixed with prose. --postprocess
  strips markdown fences and leading commentary, then takes the first
  non-empty line. Run with --postprocess none first to see what a model
  actually emits before deciding.

USAGE
    # local smoke test against ft4096
    python repobench_eval.py --model ft4096 --port 8002 \
        --tokenizer ~/models/ft4096 \
        --level 4k --limit 50 --budget 2048 \
        --context-mode truncate --out rb_ft4096_4k.csv

    # RQ4 ablation: three modes, identical budget
    for M in none truncate retrieve; do
      python repobench_eval.py --model ft4096 --port 8002 \
          --tokenizer ~/models/ft4096 --level 8k --limit 200 \
          --budget 4096 --context-mode $M --out rb_abl_$M.csv
    done
"""

import argparse
import csv
import itertools
import json
import os
import statistics
import sys
from pathlib import Path
import time

import requests

try:
    from rapidfuzz.fuzz import ratio as fuzz_ratio
except ImportError:
    sys.exit("uv pip install rapidfuzz")


# --------------------------------------------------------------------------
# Sample assembly
# --------------------------------------------------------------------------

def snippets(ex):
    """[(path, text)] from the dataset's context field."""
    out = []
    ctx = ex.get("context")
    if isinstance(ctx, list):
        for c in ctx:
            if isinstance(c, dict):
                out.append((c.get("path", ""),
                            c.get("snippet") or c.get("content") or ""))
            else:
                out.append(("", str(c)))
    elif isinstance(ctx, str):
        out.append(("", ctx))
    return [(p, s) for p, s in out if s]


def in_file_part(ex):
    """Import statement + cropped code. Never truncated."""
    imp = ex.get("import_statement") or ""
    code = ex.get("cropped_code") or ex.get("code") or ""
    return (imp + "\n" + code) if imp else code


def order_context(ex, mode, embedder, top_k=0):
    """
    Return snippets in the order they should be packed.

    `top_k` caps how many are returned (0 = no cap). This matters for RQ4:
    without it, `retrieve` ranks every snippet and `pack` fills the whole
    budget, so retrieval ends up packing several times the volume of the
    `gold` oracle. That confounds selection QUALITY with context VOLUME,
    which is the one thing the fixed-budget design exists to avoid.
    Measured at 1.5B: gold packs 1,088 tokens and scores EM 15.50, while
    unrestricted retrieve packs 4,222 and scores EM 13.00 / ES 42.39.
    """
    snips = snippets(ex)
    if mode == "none" or not snips:
        return []
    if mode == "truncate":
        return snips[:top_k] if top_k else snips
    if mode == "gold":
        gi = ex.get("gold_snippet_index")
        if isinstance(gi, int) and 0 <= gi < len(snips):
            return [snips[gi]]
        return []
    if mode == "retrieve":
        query = in_file_part(ex)
        texts = [s for _, s in snips]
        qv = embedder.encode([query], normalize_embeddings=True)
        sv = embedder.encode(texts, normalize_embeddings=True)
        scores = (sv @ qv.T).ravel()
        order = sorted(range(len(snips)), key=lambda i: -scores[i])
        if top_k:
            order = order[:top_k]
        return [snips[i] for i in order]
    raise ValueError(mode)


def pack(ex, mode, budget, tok, embedder, max_new, position="adjacent",
         top_k=0):
    """
    Build the prompt under `budget` tokens.

    The in-file part is reserved first; whatever budget remains goes to
    cross-file context in the chosen order.

    A snippet that does not fit whole is TRUNCATED to the remaining room
    rather than skipped. Skipping silently broke the `gold` arm: an oracle
    that omits the answer snippet 21% of the time is not an oracle. The head
    of a snippet is kept, since class declarations and signatures live there.

    `position` controls where context sits relative to the in-file code:
      adjacent  most relevant snippet LAST, i.e. closest to the completion
                point (common for repo-level completion)
      first     dataset/relevance order preserved, context then imports then
                code -- RepoBench's own prompt convention, which is what the
                models were trained to see
    """
    reserve = max_new + 16
    room = budget - reserve

    tail = in_file_part(ex)
    tail_ids = tok(tail, add_special_tokens=False)["input_ids"]
    if len(tail_ids) > room:
        tail = tok.decode(tail_ids[-room:])
        return tail, 0, len(tail_ids), 0

    room -= len(tail_ids)
    chosen, used, truncated = [], 0, 0
    for path, text in order_context(ex, mode, embedder, top_k):
        block = (f"// {path}\n{text}" if path else text)
        ids = tok(block, add_special_tokens=False)["input_ids"]
        if used + len(ids) <= room:
            chosen.append(block)
            used += len(ids)
            continue
        # does not fit whole: keep the head if there is usable room left
        left = room - used
        if left >= 64:
            chosen.append(tok.decode(ids[:left]))
            used += left
            truncated += 1
        break

    if not chosen:
        return tail, 0, len(tail_ids), 0

    ordered = list(reversed(chosen)) if position == "adjacent" else chosen
    prompt = "\n\n".join(ordered) + "\n\n" + tail
    return prompt, len(chosen), used + len(tail_ids), truncated


# --------------------------------------------------------------------------
# Generation
# --------------------------------------------------------------------------

INSTRUCTION = (
    "Complete the next single line of this code. "
    "Output only that line, with no explanation and no markdown fences.\n\n"
)


def generate(base, model, prompt, max_new, chat, timeout=300):
    t0 = time.perf_counter()
    if chat:
        r = requests.post(
            f"{base}/v1/chat/completions",
            json={"model": model,
                  "messages": [{"role": "user",
                                "content": INSTRUCTION + prompt}],
                  "max_tokens": max_new, "temperature": 0},
            timeout=timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["message"]["content"]
    else:
        r = requests.post(
            f"{base}/v1/completions",
            json={"model": model, "prompt": prompt,
                  "max_tokens": max_new, "temperature": 0},
            timeout=timeout)
        r.raise_for_status()
        text = r.json()["choices"][0]["text"]
    return text, round(time.perf_counter() - t0, 3), r.json()["usage"]


def postprocess(text, mode):
    if mode == "none":
        return text
    s = text
    if "```" in s:
        parts = s.split("```")
        if len(parts) >= 2:
            body = parts[1]
            # drop a leading language tag
            if "\n" in body:
                first, rest = body.split("\n", 1)
                if first.strip().isalpha():
                    body = rest
            s = body
    for line in s.splitlines():
        if line.strip():
            return line
    return ""


# --------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="served-model-name")
    ap.add_argument("--tokenizer", required=True,
                    help="HF path/name for budget accounting; must match the "
                         "served model or the budget is wrong")
    ap.add_argument("--out", required=True)
    ap.add_argument("--host", default="localhost")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--dataset", default="tianyang/repobench_java_v1.1")
    ap.add_argument("--split", default="cross_file_first")
    ap.add_argument("--level", default="8k",
                    help="2k 4k 8k 12k 16k 24k 32k 64k 128k")
    ap.add_argument("--limit", type=int, default=200)
    ap.add_argument("--tasks-file", type=Path,
                    help="cache the selected samples here and reuse them. Every cell of a "
                         "sweep then scores identical tasks, and the dataset is streamed "
                         "once instead of once per cell.")
    ap.add_argument("--scan", type=int, default=40000,
                    help="rows to stream while looking for the level; v1.1 is "
                         "ORDERED by level, so this must be large enough to "
                         "reach it (see journal §14.2)")
    ap.add_argument("--budget", type=int, default=4096)
    ap.add_argument("--max-new", type=int, default=64)
    ap.add_argument("--context-mode", default="truncate",
                    choices=["none", "truncate", "gold", "retrieve"])
    ap.add_argument("--context-position", default="adjacent",
                    choices=["adjacent", "first"],
                    help="adjacent: most relevant snippet closest to the "
                         "completion point. first: RepoBench's own order, "
                         "context then imports then code.")
    ap.add_argument("--top-k", type=int, default=0,
                    help="cap snippets for retrieve/truncate (0 = fill the "
                         "budget). Use --top-k 1 to match the volume of the "
                         "gold oracle and isolate selection quality.")
    ap.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    ap.add_argument("--chat", action="store_true",
                    help="use /v1/chat/completions with an instruction")
    ap.add_argument("--postprocess", default="firstline",
                    choices=["none", "firstline"])
    args = ap.parse_args()

    from datasets import load_dataset
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(os.path.expanduser(args.tokenizer))

    embedder = None
    if args.context_mode == "retrieve":
        from sentence_transformers import SentenceTransformer
        embedder = SentenceTransformer(args.embedder)

    if args.tasks_file and args.tasks_file.exists():
        with args.tasks_file.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()][: args.limit]
        print(f"reusing {len(rows)} samples from {args.tasks_file}", flush=True)
    else:
        print(f"streaming {args.dataset} / {args.split}, looking for level "
              f"{args.level} ...", flush=True)
        ds = load_dataset(args.dataset, split=args.split, streaming=True)
        rows = []
        for ex in itertools.islice(ds, args.scan):
            if ex.get("level") == args.level:
                rows.append(ex)
                if len(rows) >= args.limit:
                    break
        if not rows:
            sys.exit(f"no rows at level {args.level} within {args.scan} scanned; "
                     "raise --scan")
        if args.tasks_file:
            args.tasks_file.parent.mkdir(parents=True, exist_ok=True)
            with args.tasks_file.open("w", encoding="utf-8") as fh:
                for ex in rows:
                    fh.write(json.dumps(dict(ex), ensure_ascii=False) + "\n")
            print(f"  cached {len(rows)} samples to {args.tasks_file}", flush=True)
    print(f"  {len(rows)} samples", flush=True)

    base = f"http://{args.host}:{args.port}"
    out = []
    failed_in_a_row = 0
    for i, ex in enumerate(rows):
        prompt, n_snips, n_tok, n_trunc = pack(
            ex, args.context_mode, args.budget, tok, embedder,
            args.max_new, args.context_position, args.top_k)
        gold = (ex.get("next_line") or "").strip()
        try:
            raw, wall, usage = generate(base, args.model, prompt,
                                        args.max_new, args.chat)
            err = ""
        except Exception as exc:                          # noqa: BLE001
            raw, wall, usage, err = "", 0.0, {}, \
                f"{type(exc).__name__}: {exc}"[:160]
        failed_in_a_row = failed_in_a_row + 1 if err else 0
        if failed_in_a_row >= 5:
            # A dead server would otherwise be scored as wrong answers.
            sys.exit(f"5 requests in a row failed at sample {i}; nothing written. "
                     f"Last error: {err}")

        pred = postprocess(raw, args.postprocess).strip()
        em = int(pred.split() == gold.split())
        es = fuzz_ratio(pred, gold)

        out.append({
            "i": i, "repo": ex.get("repo_name", ""),
            "level": args.level, "mode": args.context_mode,
            "position": args.context_position,
            "top_k": args.top_k,
            "budget": args.budget,
            "snippets_packed": n_snips,
            "snippets_truncated": n_trunc,
            "prompt_tokens_local": n_tok,
            "prompt_tokens_server": usage.get("prompt_tokens", -1),
            "em": em, "es": round(es, 2),
            "wall_s": wall, "error": err,
            "pred": pred, "gold": gold, "raw": raw,
        })
        if (i + 1) % 25 == 0 or i == len(rows) - 1:
            done = out[: i + 1]
            print(f"  {i+1:>4}/{len(rows)}  "
                  f"EM {100*statistics.mean(r['em'] for r in done):5.2f}  "
                  f"ES {statistics.mean(r['es'] for r in done):5.2f}",
                  flush=True)

    with open(args.out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)

    n = len(out)
    em = 100 * statistics.mean(r["em"] for r in out)
    es = statistics.mean(r["es"] for r in out)
    empties = sum(1 for r in out if not r["pred"])
    errs = sum(1 for r in out if r["error"])
    over = sum(1 for r in out
               if r["prompt_tokens_server"] > 0
               and abs(r["prompt_tokens_server"] - r["prompt_tokens_local"])
               > 0.05 * max(1, r["prompt_tokens_local"]))

    print(f"\n{'='*58}")
    print(f"  {args.model}  level {args.level}  mode {args.context_mode}  "
          f"position {args.context_position}  top_k {args.top_k or 'all'}  "
          f"budget {args.budget}")
    print(f"  n {n}   EM {em:.2f}   ES {es:.2f}")
    print(f"  empty predictions : {empties}/{n}")
    print(f"  request errors    : {errs}/{n}")
    print(f"  tokenizer mismatch: {over}/{n}  "
          f"(local vs server prompt_tokens >5% apart)")
    print(f"  no context packed : "
          f"{sum(1 for r in out if r['snippets_packed'] == 0)}/{n}")
    print(f"  snippets truncated: "
          f"{sum(r['snippets_truncated'] for r in out)}")
    print(f"  median packed tok : "
          f"{statistics.median(r['prompt_tokens_local'] for r in out):.0f}")
    print(f"{'='*58}\n  wrote {args.out}")


if __name__ == "__main__":
    main()
