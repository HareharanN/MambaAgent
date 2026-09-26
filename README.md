# MambaAgent

Research artifact for **"Beyond Quadratic Attention: Retrieval-Augmented Mamba
Selective State Space Models for Memory-Efficient Repository-Level Coding
Agents."**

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
| `src/mambaagent/evals/` | HumanEvalFix harness (`mambaagent-hefix`) |
| `eval/` | RepoBench harness, coherence probe, serving-capacity sweep, re-scoring and analysis scripts |
| `training/` | Part 1: JavaCorpus preparation, fine-tuning, the base paper's own evaluation path, checkpoint conversion |
| `results/` | Per-task outputs behind every table (see below) |
| `examples/demo_repo/` | Small repository with a planted bug, used by the tests and for demos |
| `tests/` | Tests covering chunking, retrieval, packing, edit parsing, the sandbox and the full loop |
| `demo/` | Interactive demo (in progress) |
| `paper/` | Paper source and figures |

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

**Re-scoring and tables.** RepoBench results in the paper use the
first-code-line rule, which skips leading blank and comment-only lines before
taking the first line; `paper_numbers.py` regenerates the per-cell and per-turn
tables from stored outputs:

```bash
python eval/rescore_repobench.py results/repobench
python eval/paper_numbers.py --repobench results/repobench --hefix results/humanevalfix
```

## Results

| Directory | Behind |
|---|---|
| `results/repobench/` | Context-budget sweep and retrieval ablation: 32 cells across both 7B models, six budgets and four context modes, plus the 200 cached tasks |
| `results/humanevalfix/` | Six agent runs (both 7B models under bounded and full history, and the 1.5B baseline), each with `results.jsonl`, per-turn `trace.jsonl` and the configuration it used |
| `results/probes/` | Long-prompt coherence probes to 512,000 tokens, the serving-capacity sweeps for both models, and every server log |
| `results/coherence/` | The 130M fine-tunes probed on normalized and raw Java source |

The trace files carry every turn's prompt size, output size, temperature, seed,
round-trip time and raw response, which is what the per-turn cost table is
computed from.

## What is not here

The 130M checkpoints and the released predictions of Liu *et al.* are on
Zenodo (DOI 10.5281/zenodo.17103446) and are not redistributed here. Model
weights, virtual environments and Hugging Face caches are excluded.

## Citation

```bibtex
@inproceedings{hareharan2026mambaagent,
  title  = {Beyond Quadratic Attention: Retrieval-Augmented Mamba Selective
            State Space Models for Memory-Efficient Repository-Level Coding
            Agents},
  author = {Hareharan N},
  year   = {2026}
}
```

## License

MIT. See `LICENSE`.
