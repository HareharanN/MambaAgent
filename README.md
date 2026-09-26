# MambaAgent

A retrieval-augmented, sandbox-verified coding agent. Given a repository and a
task, it retrieves relevant code, asks a model to rewrite the file, runs the
tests in an isolated container, and feeds failures back until the tests pass
or the retry budget runs out.

Built for the MambaAgent paper: the generator is any OpenAI-compatible server,
so the same agent runs against Codestral Mamba 7B and the Qwen2.5-Coder
Transformer baseline with only the prompt format changing.

| Paper stage (Fig. 1) | Module |
|---|---|
| Indexer | `index.py`, `chunking.py` |
| Retriever | `retrieval.py`, `lexical.py` |
| Context packer | `packing.py`, `tokens.py` |
| Generator | `llm.py`, `prompts.py` |
| Executor | `sandbox.py` |
| ReAct loop | `agent.py`, `edits.py` |

## Install

Into the existing laptop environment:

```bash
cd mambaagent
source ~/mamba-eval/.venv/bin/activate
uv pip install -e ".[dense,dev]"
python -m pytest            # 122 passed with Docker; 121 + 1 skipped without
```

The sandbox needs Docker. On WSL, either enable Docker Desktop's WSL
integration or install Docker Engine inside the distribution, then check with
`docker version`. `--sandbox local` runs without isolation, for debugging only.

## Run locally (laptop, 4060)

Serve a small instruction-tuned model:

```bash
export VLLM_WSL2_ENABLE_PIN_MEMORY=1 VLLM_USE_FLASHINFER_SAMPLER=0
vllm serve Qwen/Qwen2.5-Coder-1.5B-Instruct --served-model-name qwen \
  --max-model-len 8192 --gpu-memory-utilization 0.85 --port 8000
```

Then, in another terminal:

```bash
mambaagent run examples/demo_repo "discounted prices come out wrong" \
  --base-url http://localhost:8000 --model qwen --format chatml \
  --test "python -m unittest discover -s tests -t ." \
  --trace runs/demo.jsonl
```

The repository is never modified. The diff is printed on success; add
`--apply` to write it back.

## Run against Codestral on the pod

Forward the pod's vLLM port over SSH rather than using the HTTP proxy, which
can time out on long generations:

```bash
ssh -N -L 8000:localhost:8000 -p <PORT> root@<IP>     # leave running
```

```bash
mambaagent run <repo> "<task>" --base-url http://localhost:8000 \
  --model codestral --format mistral --test "<command>" --trace runs/codestral.jsonl
```

Codestral's HF tokenizer ships without a chat template, so the agent renders
the Mistral `[INST]` format itself and uses `/v1/completions`. Before the first
real run, confirm `[INST]` is read as a control token and not as text:

```bash
curl -s localhost:8000/tokenize -H 'Content-Type: application/json' \
  -d '{"model":"codestral","prompt":"[INST] hi [/INST]","add_special_tokens":false}'
```

Expect a handful of token ids. If `[INST]` expands into several pieces, use
`--format plain`.

## Useful commands

```bash
mambaagent index  <repo>                  # build or refresh the index
mambaagent search <repo> "query" -k 8     # see what retrieval returns
mambaagent run    <repo> "task" ...       # run the agent
```

Key `run` options:

| Option | Default | Meaning |
|---|---|---|
| `--format` | `chatml` | `chatml` (Qwen), `mistral` (Codestral), `chat`, `plain` |
| `--test` | byte-compile | command that must exit 0 |
| `--target` | top retrieved file | file the agent may edit (repeatable) |
| `--budget` | 8192 | prompt + generation tokens; checked against the server |
| `--top-k` | 4 | retrieved excerpts |
| `--retries` | 3 | extra attempts after the first |
| `--tokenizer` | `server` | exact counts via `/tokenize`; or an HF id; or `none` |
| `--embedder` | MiniLM-L6-v2 | any sentence-transformers id, or `hash` (offline) |
| `--retrieval` | `hybrid` | `dense`, `lexical`, or `hybrid` |
| `--history` | `last` | `last` (bounded) or `full` (accumulating, like a chat agent) |
| `--feedback` | `attempt` | `attempt` (failed code + error) or `error` (error only) |

Server settings can be set once with `MAMBAAGENT_BASE_URL`, `MAMBAAGENT_MODEL`,
`MAMBAAGENT_FORMAT` and `MAMBAAGENT_TOKENIZER`.

## Trace format (RQ5)

`--trace` appends one JSON object per turn:

| Field | Meaning |
|---|---|
| `turn`, `ok`, `stage`, `summary` | outcome; stage is `parse`, `validate`, `exec` or `applied` |
| `prompt_tokens` | server-reported prompt size, including template tokens |
| `prompt_tokens_local` | packer's count of system + user text |
| `completion_tokens`, `finish_reason` | generation size; `length` means it was cut off |
| `gen_latency_s` | client-measured generation time |
| `rtt_s` | round trip to `/health` just before generating |
| `exec_s`, `exit_code` | sandbox run |
| `sections` | token cost of system, task, format, feedback, editable, excerpts |
| `editable`, `excerpts`, `edited` | what the model saw and changed |

For a remote server, `gen_latency_s - rtt_s` approximates server-side time.
Prompt size grows across turns as feedback accumulates, which is the
multi-turn cost being measured.

## Evaluation: HumanEvalFix

164 Python functions with human-written bugs, from HumanEvalPack. Each becomes
a two-file repo; the agent may edit only `solution.py` and sees the tests.

```bash
uv pip install -e ".[eval]"

# 1. Check the harness with no model: canonical passes, buggy fails, everywhere.
mambaagent-hefix --out runs/hefix --validate

# 2. Evaluate. Resumable: rerun the same command after an interruption.
mambaagent-hefix --out runs/hefix_qwen15 \
  --base-url http://localhost:8000 --model qwen --format chatml

# 3. Re-print the summary at any time.
mambaagent-hefix --out runs/hefix_qwen15 --summary
```

The summary reports pass on turn 1 (a single attempt, the closest analogue to
published pass@1), pass within all turns (what execution feedback adds), the
cumulative curve, pass rate by bug type, the share of retries that merely
repeat an earlier response, and mean prompt size and latency per turn. Keep
`--workers 1` when latency matters; parallel requests share the GPU.

`--history last` (default) shows the last failed attempt in full and earlier
ones as one-line summaries, so prompts plateau. `--history full` keeps every
attempt, the way a chat-style agent accumulates its transcript, so prompts grow
each turn; when the budget fills, the oldest attempts are compacted first. RQ5
runs both.

## Design decisions

- **Whole-file edits, not diffs.** Small models produce malformed patches far
  more often than they misplace a file. Only files shown in full may be
  rewritten, so a rewrite can never silently drop code the model never saw.
- **Test files are read-only.** Unless named with `--target`, test files are
  shown as context but cannot be edited; otherwise an agent can pass by
  rewriting the test that judges it.
- **Every turn starts from the original code.** Failed edits are reverted, not
  accumulated. Turn N sees the original plus everything it has been told.
- **Few snippets, never padding.** The RQ4 pilot measured roughly 4 ES points
  lost per extra snippet, so the packer fills the budget in priority order
  (instructions, feedback, editable files, then excerpts) and stops.
- **Hybrid retrieval.** Dense and BM25 rankings fused with reciprocal rank
  fusion. The pilot found a general-purpose embedder alone contributed little
  on code; identifier matching with camelCase/snake_case splitting and light
  stemming covers what it misses.
- **Server-side token counts.** The served model's tokenizer counts the budget,
  so it is exact for every model with no tokenizer download.
- **Hardened sandbox.** No network, memory capped with no swap, capped CPU and
  process count, all capabilities dropped, read-only root, non-root user, and
  a timeout that kills the container.

## Tests

```bash
python -m pytest                       # all tests
python -m pytest tests/test_cli.py     # end to end over HTTP
```

The suite drives the full CLI against a local HTTP server that emulates vLLM's
completion, tokenize and detokenize endpoints, so the whole loop is tested
without a GPU. The Docker test runs only where Docker is available.
