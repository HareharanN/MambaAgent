"""Command-line entry point.

    mambaagent index  REPO                 build or refresh the retrieval index
    mambaagent search REPO "query"         inspect what retrieval returns
    mambaagent run    REPO "task" --test "python -m unittest"

Server settings default from MAMBAAGENT_BASE_URL, MAMBAAGENT_MODEL,
MAMBAAGENT_FORMAT and MAMBAAGENT_TOKENIZER so they need setting only once.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
from pathlib import Path

from .agent import SPAN_UNITS, Agent, AgentConfig, Attempt
from .edits import apply_edits
from .index import RepoIndex, make_embedder
from .llm import LLMClient, LLMError
from .packing import PromptBudgetError, PromptPacker
from .prompts import FORMATS
from .retrieval import Retriever
from .sandbox import DockerSandbox, LocalSandbox, Sandbox, SandboxError
from .tokens import ServerCounter, make_counter

DEFAULT_EMBEDDER = "sentence-transformers/all-MiniLM-L6-v2"


def _env(name: str, default: str | None = None) -> str | None:
    return os.environ.get(name, default)


def _add_index_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("repo", type=Path, help="repository root")
    p.add_argument("--embedder", default=_env("MAMBAAGENT_EMBEDDER", DEFAULT_EMBEDDER),
                   help="sentence-transformers model id, or 'hash' for the offline embedder")
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--rebuild", action="store_true", help="ignore the cached index")


def _build_index(args: argparse.Namespace) -> RepoIndex:
    index = RepoIndex.build(args.repo, make_embedder(args.embedder),
                            cache_dir=args.cache_dir, rebuild=args.rebuild)
    s = index.stats
    if s:
        note = "from cache" if s.from_cache else f"{s.files_reembedded} files embedded"
        print(f"index: {s.files} files, {s.chunks} chunks ({note})", file=sys.stderr)
    return index


def cmd_index(args: argparse.Namespace) -> int:
    _build_index(args)
    return 0


def cmd_search(args: argparse.Namespace) -> int:
    index = _build_index(args)
    for rank, hit in enumerate(Retriever(index, mode=args.mode).search(args.query, args.k), 1):
        c = hit.chunk
        src = f"dense#{hit.dense_rank}" if hit.dense_rank is not None else ""
        src += f" lex#{hit.lexical_rank}" if hit.lexical_rank is not None else ""
        print(f"{rank:>2}. {c.id:<50} {hit.score:.4f}  [{src.strip()}]  {c.symbol}")
    return 0


def _print_attempt(a: Attempt) -> None:
    status = "PASS" if a.ok else "FAIL"
    print(f"  turn {a.turn}  {a.stage:<8} {status}  gen {a.gen_latency_s:6.2f}s  "
          f"exec {a.exec_s:5.2f}s  prompt {a.prompt_tokens:>6} tok  "
          f"out {a.completion_tokens:>5} tok  | {a.summary}", file=sys.stderr)


def cmd_run(args: argparse.Namespace) -> int:
    if not args.base_url or not args.model:
        print("error: --base-url and --model are required (or set MAMBAAGENT_BASE_URL/"
              "MAMBAAGENT_MODEL)", file=sys.stderr)
        return 2

    index = _build_index(args)
    tokenizer = None if args.tokenizer == "none" else args.tokenizer
    counter = make_counter(tokenizer, base_url=args.base_url, model=args.model)
    print(f"tokens: {counter.name}", file=sys.stderr)
    limit = counter.max_model_len if isinstance(counter, ServerCounter) else None
    if limit and args.budget > limit:
        print(f"error: --budget {args.budget} exceeds the server's max-model-len {limit}",
              file=sys.stderr)
        return 2

    sandbox: Sandbox
    if args.sandbox == "docker":
        docker = DockerSandbox(args.image, memory=args.memory, timeout=args.timeout)
        try:
            docker.check()
        except SandboxError as exc:
            print(f"error: {exc}\n(use --sandbox local to run WITHOUT isolation)",
                  file=sys.stderr)
            return 2
        sandbox = docker
    else:
        sandbox = LocalSandbox(timeout=args.timeout)

    config = AgentConfig(top_k=args.top_k, editable_files=args.editable,
                         max_retries=args.retries, max_new_tokens=args.max_new_tokens,
                         temperature=args.temperature, seed=args.seed,
                         edit_unit=args.edit_unit)
    agent = Agent(
        index=index,
        retriever=Retriever(index, mode=args.retrieval,
                            max_per_file=0 if args.edit_unit in SPAN_UNITS else 2),
        packer=PromptPacker(counter, args.budget, args.max_new_tokens, history=args.history,
                            feedback=args.feedback),
        llm=LLMClient(args.base_url, args.model, FORMATS[args.format],
                      api_key=_env("MAMBAAGENT_API_KEY")),
        sandbox=sandbox, config=config, test_command=args.test,
        targets=args.target, trace_path=args.trace, on_attempt=_print_attempt,
    )

    print(f"task: {args.task}", file=sys.stderr)
    try:
        result = agent.run(args.task)
    except (LLMError, PromptBudgetError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    if result.success:
        print(f"\nsucceeded on turn {len(result.attempts)}", file=sys.stderr)
        print(result.diff)
        if args.apply:
            apply_edits(index.root, result.edits)
            print(f"applied to {index.root}", file=sys.stderr)
    else:
        print(f"\nfailed after {len(result.attempts)} attempts", file=sys.stderr)

    if args.keep:
        print(f"scratch copy kept at {result.workdir}", file=sys.stderr)
    else:
        shutil.rmtree(result.workdir, ignore_errors=True)
    return 0 if result.success else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="mambaagent", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="count", default=0)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("index", help="build or refresh the retrieval index")
    _add_index_args(p)
    p.set_defaults(func=cmd_index)

    p = sub.add_parser("search", help="show retrieval results for a query")
    _add_index_args(p)
    p.add_argument("query")
    p.add_argument("-k", type=int, default=8)
    p.add_argument("--mode", choices=["dense", "lexical", "hybrid"], default="hybrid")
    p.set_defaults(func=cmd_search)

    p = sub.add_parser("run", help="run the agent on a task")
    _add_index_args(p)
    p.add_argument("task")
    g = p.add_argument_group("model server")
    g.add_argument("--base-url", default=_env("MAMBAAGENT_BASE_URL"))
    g.add_argument("--model", default=_env("MAMBAAGENT_MODEL"))
    g.add_argument("--format", choices=sorted(FORMATS), default=_env("MAMBAAGENT_FORMAT", "chatml"),
                   help="prompt format: chatml (Qwen), mistral (Codestral), chat, plain")
    g.add_argument("--tokenizer", default=_env("MAMBAAGENT_TOKENIZER", "server"),
                   help="'server' (exact, via /tokenize; default), an HF tokenizer id, "
                        "or 'none' to estimate")
    g = p.add_argument_group("agent")
    g.add_argument("--test", help="command that must exit 0, e.g. 'python -m unittest'")
    g.add_argument("--target", action="append", default=[],
                   help="file the agent may edit (repeatable); default: top retrieved file")
    g.add_argument("--budget", type=int, default=8192, help="prompt + generation tokens")
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.add_argument("--top-k", type=int, default=4, help="retrieved excerpts")
    g.add_argument("--editable", type=int, default=1, help="top files shown in full")
    g.add_argument("--edit-unit", choices=["file", "region", "function"], default="file",
                   help="file: rewrite whole files; region: rewrite retrieved spans; "
                        "function: write the corrected function, placed among the "
                        "retrieved spans (both for files too long to rewrite whole)")
    g.add_argument("--retries", type=int, default=3)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--retrieval", choices=["dense", "lexical", "hybrid"], default="hybrid")
    g.add_argument("--history", choices=["last", "full"], default="last",
                   help="last: bounded feedback; full: every attempt, like a chat agent")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--feedback", choices=["attempt", "error", "none"], default="attempt",
                   help="attempt: failed code + error; error: the error only; "
                        "none: no feedback, a retry is a fresh sample (control)")
    g = p.add_argument_group("sandbox")
    g.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    g.add_argument("--image", default="python:3.12-slim")
    g.add_argument("--memory", default="256m")
    g.add_argument("--timeout", type=float, default=60.0)
    g = p.add_argument_group("output")
    g.add_argument("--apply", action="store_true", help="write the successful edits to REPO")
    g.add_argument("--trace", type=Path, help="append per-turn metrics as JSONL")
    g.add_argument("--keep", action="store_true", help="keep the scratch copy")
    p.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    level = logging.WARNING - 10 * min(args.verbose, 2)
    logging.basicConfig(level=level, format="%(levelname)s %(name)s: %(message)s")
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
