# MambaAgent

Code and per-task results for the MambaAgent paper (under review).

MambaAgent is a retrieval-augmented, sandbox-verified coding agent. Given a
repository and a task, it retrieves relevant code, asks a model to rewrite the
file, runs the tests in an isolated container, and feeds failures back until
the tests pass or the retry budget runs out. It runs unchanged on any model
behind an OpenAI-compatible completions endpoint; the paper evaluates it on
Codestral Mamba 7B (a pure state space model) and Qwen2.5-Coder-7B-Instruct
(a Transformer).

This repository holds the agent, the evaluation harnesses, the Part 1 training
and replication scripts, and the per-task result files behind every table and
figure in the paper.

## Layout

| Path | Contents |
|---|---|
| `src/mambaagent/` | The agent: indexer, hybrid retriever, packer, generator client, Docker sandbox, retry loop |
| `src/mambaagent/evals/` | HumanEvalFix harness (`mambaagent-hefix`) and the repository-repair harness (`mambaagent-repofix`) |
| `eval/repofix/` | Sandbox image, pinned repository list and setup script for repository-level repair |
| `eval/` | RepoBench harness, coherence probe, serving-capacity sweep, re-scoring and analysis scripts |
| `training/` | Part 1: JavaCorpus preparation, fine-tuning, the base paper's own evaluation path, checkpoint conversion |
| `results/` | Per-task outputs behind every table (see below) |
| `examples/demo_repo/` | Small repository with a planted bug, used by the tests and for demos |
| `tests/` | Tests covering chunking, retrieval, packing, edit parsing, the sandbox and the full loop |
| `demo/` | Interactive demo (in progress) |
| `paper/figures/` | The data behind the paper's figures and tables, and the script that draws them |

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dense,dev,eval]"
python -m pytest          # the sandbox test needs Docker; it skips without it
```

The agent needs a running vLLM server and Docker. Nothing here downloads model
weights.

## Run the agent

Serve a model, then point the agent at a repository:

```bash
vllm serve mistralai/Mamba-Codestral-7B-v0.1 --served-model-name codestral \
  --max-model-len 16384 --gpu-memory-utilization 0.90 --max-num-seqs 64 \
  --no-enable-prefix-caching --port 8000

mambaagent run examples/demo_repo "discounted prices come out wrong" \
  --base-url http://localhost:8000 --model codestral --format mistral \
  --test "python -m unittest discover -s tests -t ." --trace runs/demo.jsonl
```

The repository is never modified; the diff is printed, and `--apply` writes it
back. Use `--format mistral` for Codestral Mamba and `--format chatml` for
Qwen. `mambaagent --help` lists the rest.

`--max-num-seqs 64` is required for Codestral Mamba on a 48 GB card: vLLM's
default reserves recurrent state for 256 slots during profiling and runs out of
memory.

## Reproduce the paper's results

Every run writes per-task CSV or JSONL, so results can be re-scored offline
without a GPU.

**HumanEvalFix (agent repair).** Validate the harness with no model, then
evaluate:

```bash
mambaagent-hefix --out runs/hefix --validate
mambaagent-hefix --out runs/hefix_codestral \
  --base-url http://localhost:8000 --model codestral --format mistral \
  --tokenizer mistralai/Mamba-Codestral-7B-v0.1 --budget 16384
mambaagent-hefix --out runs/hefix_codestral_full --history full   # same, full transcript
```

**RepoBench (repository-level completion).** The 200 cached tasks are in
`results/repobench/tasks_java_8k.jsonl`, so every configuration scores
identical samples:

```bash
python eval/repobench_eval.py --model codestral --port 8000 \
  --tokenizer mistralai/Mamba-Codestral-7B-v0.1 --level 8k --limit 200 \
  --tasks-file results/repobench/tasks_java_8k.jsonl \
  --budget 8192 --context-mode retrieve --postprocess firstline \
  --out out/codestral_b8192.csv
```

**Repository-level repair.** Real repositories with an injected single-token
bug and a failing suite. The agent is told nothing about which file is at
fault, so the indexer, retriever and packer all have to work before the model
sees the right code.

```bash
bash eval/repofix/setup.sh ~/repofix-repos     # clone at pinned tags, build the image
```

Task generation needs no GPU: every candidate mutation is kept only if the
repository's own suite passes before it and fails after it, twice. Build the
set once and reuse it for every model, so both arms score identical bugs:

```bash
mambaagent-repofix --build --tasks ~/repofix-repos/tasks.jsonl \
  --repos-file ~/repofix-repos/repos.list \
  --per-repo 8 --candidates 60 --per-file 12 --issue summary
```

The agent is shown **regions**, not files: the `--top-k` highest-ranked spans of
library code, numbered. It replies with the corrected **function**, which is
placed by content (`--edit-unit function`, the default): by the function's
name among the code shown, or, for part of a function too long to show whole,
by the lines it matches. `--edit-unit region` (rewrite a region under
`EDIT [n]`) is kept for comparison; on the 8-task pilot, 1 of 32 Codestral
attempts survived that format. Whole-file rewriting cannot work here: the file
holding a bug runs to 5,504 lines (55K tokens), and in the first task set 52 of
63 buggy files could not be re-emitted within the 2,048-token generation
limit. Test chunks are shown read-only and never count against `--top-k`.

Three checks run before any GPU time, none of which needs a model:

```bash
# every task fixable through the harness's own edit path (runs each suite once)
mambaagent-repofix --tasks ~/repofix-repos/tasks.jsonl --oracle --out runs/oracle
# what retrieval offers on turn 1 -- identical for every model -- and recall by depth
mambaagent-repofix --tasks ~/repofix-repos/tasks.jsonl --localize-only --out runs/localize \
  --tokenizer mistralai/Mamba-Codestral-7B-v0.1
```

Then evaluate each model, pilot first on a disjoint task set:

```bash
mambaagent-repofix --build --tasks ~/repofix-repos/pilot.jsonl \
  --repos-file ~/repofix-repos/repos.list --per-repo 1 --candidates 60 --per-file 12 \
  --issue summary --seed 1 --exclude ~/repofix-repos/tasks.jsonl

C="--base-url http://localhost:8001 --model codestral --format mistral \
   --tokenizer mistralai/Mamba-Codestral-7B-v0.1 --budget 16384"
mambaagent-repofix --tasks ~/repofix-repos/pilot.jsonl --out runs/pilot_codestral $C
mambaagent-repofix --tasks ~/repofix-repos/tasks.jsonl --out runs/repofix_codestral $C
mambaagent-repofix --compare runs/repofix_codestral runs/repofix_qwen7b
```

`--issue summary` is the condition to report. It gives the agent the failing
test names and the exception messages only: the library's paths are removed,
and every line of the buggy file is stripped from both the issue and the
retry feedback, so the agent cannot read the location off a traceback. Under
`--issue traceback` the agent gets the real output, which names the file --
useful as an upper bound, not as a localization result.

Numbers reported: `retrieved` (the bug's region was offered on turn 1 -- the
retriever's localization, identical for every model), `located` and
`located_region` (the agent edited the buggy file / the buggy region), and
`fixed` (the suite passes), each with a 95% Wilson interval, per repository
and per bug kind. `--compare` gives the paired difference with Newcombe's
interval and an exact McNemar test.

**Oracle localization.** To separate finding the code from fixing it, the same
tasks run under `--regions gold-in` (the bug's region is guaranteed among the
`--top-k` offered, replacing the lowest-ranked retrieved region when retrieval
missed it) and `--regions gold-only` (the bug's region is the only editable
region; the read-only test excerpts are kept). Each row records
`gold_inserted`, per turn, whether the region had to be added. Check a mode
without a model first, then run it and tabulate all three conditions:

```bash
mambaagent-repofix --tasks ~/repofix-repos/tasks.jsonl --localize-only --regions gold-in \
  --out runs/localize_gold_in --tokenizer mistralai/Mamba-Codestral-7B-v0.1
mambaagent-repofix --tasks ~/repofix-repos/tasks.jsonl --regions gold-only \
  --out runs/gold_only_codestral $C
python eval/repofix/oracle_table.py \
  --codestral runs/repofix_codestral runs/gold_in_codestral runs/gold_only_codestral \
  --qwen runs/repofix_qwen7b runs/gold_in_qwen7b runs/gold_only_qwen7b
```

**Serving capacity.** One server start per context length, with every server
log kept:

```bash
python eval/efficiency_matrix.py --model <path> --name codestral \
  --lengths 1024 2048 4096 8192 16384 32768 \
  --extra "--no-enable-prefix-caching --max-num-seqs 64" --out out/matrix
```

**Usable context.**

```bash
python eval/coherence_probe_v2.py --model codestral --port 8000 \
  --source <java-source-tree> --targets 1000 4000 8000 16000 32000 \
  --repeats 5 --out out/probe.csv
```

**Recall and throughput.** `eval/needle.py` runs the needle-in-a-haystack test
over Python source (50 trials per length by default) and `eval/needle_stats.py`
gives Wilson intervals and paired tests between models; `eval/bench_stats.py`
aggregates repeated `vllm bench serve` runs per cell.

```bash
python eval/needle.py --model codestral --format mistral \
  --lengths 4000 8000 16000 30000 64000 120000 --out needle2_codestral.csv
python eval/needle_stats.py results/repofix/needle2_codestral.csv results/repofix/needle2_qwen7b.csv
python eval/bench_stats.py results/repofix/bench
```

**Re-scoring and tables.** RepoBench results in the paper use the `codeonly`
rule, the first-code-line rule with two defects found by a hand check
corrected (prose after a stray closing fence, trailing comments), reported
beside `firstline` and `firstcode`; `paper_numbers.py` regenerates the per-cell
and per-turn tables from stored outputs:

```bash
python eval/rescore_repobench.py results/repobench --audit 30 --seed 2026
python eval/paper_numbers.py --repobench results/repobench --hefix results/humanevalfix
```

## Results

| Directory | Behind |
|---|---|
| `results/repobench/` | Context-budget sweep and retrieval ablation: 32 cells across both 7B models, six budgets and four context modes, plus the 200 cached tasks. `qwen7bbase_sweep_b8192.csv` adds the base Qwen2.5-Coder-7B at budget 8,192 (run later, on an L40S) |
| `results/humanevalfix/` | Six agent runs (both 7B models under bounded and full history, and the 1.5B baseline), each with `results.jsonl`, per-turn `trace.jsonl` and the configuration it used |
| `results/probes/` | Long-prompt coherence probes to 512,000 tokens, the serving-capacity sweeps for both models, and every server log |
| `results/coherence/` | The 130M fine-tunes probed on normalized and raw Java source |
| `results/repofix/` | Runs on an L40S 48 GB: repository repair for both models with normal retrieval (`repofix_*`) and with oracle localization (`*_goldin`, `*_goldonly`); the task set, the pilot set and the commit each repository was pinned to (`manifest.txt`); pilot runs; HumanEvalFix reruns (`hefix_*`); needle trials (`needle2_*.csv`; `needle_*.csv` is the first version); throughput runs (`bench/`, three per cell); every server log. Also the model-free checks (`localize*`, `oracle`) |
| `results/session7/` | The paper's model comparisons: repair, HumanEvalFix and RepoBench on one L40S with matched decoding; throughput runs 4-5; power logs; indexing and token-budget checks. See `results/README.md` |
| `paper/figures/` | From an earlier version of the paper: the numbers behind each figure and table of the paper (CSV), every needle trial (`raw/`), the figures, and `make_figures.py`, which redraws them from the CSVs |

The trace files carry every turn's prompt size, output size, temperature, seed,
round-trip time and raw response, which is what the per-turn cost table is
computed from.

**Decoding.** Accuracy and recall requests set temperature 0; the agent raises
it only when retrying after a verbatim repeat. vLLM takes any sampling field a
request leaves unset from the model's `generation_config.json`. For
Qwen2.5-Coder-7B-Instruct that file sets, among others, a repetition penalty
of 1.1, and every Instruct run here was served with it except
`results/repofix/hefix_qwen7b_neutral` and the accuracy runs in
`results/session7/`, served with `--generation-config vllm`.
Throughput runs (`bench/`) send no sampling fields.

## What is not here

The 130M checkpoints and the released predictions of Liu *et al.* are on
Zenodo (DOI 10.5281/zenodo.17103446) and are not redistributed here. Model
weights, virtual environments and Hugging Face caches are excluded.

## Citation

Citation details will be added when the paper is published.

## License

MIT. See `LICENSE`.
