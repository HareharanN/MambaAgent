"""HumanEvalFix (HumanEvalPack, Python) evaluation of the agent.

Each of the 164 tasks becomes a two-file repository: ``solution.py`` holds the
buggy function and ``test_solution.py`` its unit tests. The agent receives the
benchmark's instruction, "Fix bugs in <entry_point>.", may edit only
``solution.py``, and sees the tests as a read-only excerpt. That is the
HumanEvalFixTests setting of the OctoPack paper.

Two numbers come out:

* success on turn 1: a single attempt with no execution feedback, the
  closest analogue to published greedy pass@1 (the prompt wording differs);
* success within N turns: what execution feedback adds, together with the
  per-turn prompt-size and latency curves that RQ5 needs.

Run ``--validate`` first. With no model involved it checks that every
canonical solution passes and every buggy one fails in the sandbox; otherwise
a harness defect would be indistinguishable from a model failure.

Results are appended one task at a time, so an interrupted run resumes where
it stopped. Latency measurements are only meaningful with ``--workers 1``:
concurrent requests share the GPU and inflate each other's timings.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import tempfile
import threading
import time
import uuid
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from statistics import mean

from ..agent import Agent, AgentConfig, summarize_failure
from ..index import Embedder, RepoIndex, make_embedder
from ..llm import LLMClient
from ..packing import FeedbackMode, History, PromptBudgetError, PromptPacker
from ..prompts import FORMATS
from ..retrieval import Retriever
from ..sandbox import DockerSandbox, LocalSandbox, Sandbox, SandboxError
from ..tokens import make_counter

log = logging.getLogger(__name__)

DATASET = "bigcode/humanevalpack"
SOLUTION = "solution.py"
TESTS = "test_solution.py"
TEST_CMD = f"python {TESTS}"


@dataclass(frozen=True)
class FixTask:
    task_id: str
    entry_point: str
    buggy: str
    fixed: str
    tests: str
    bug_type: str
    failure_symptoms: str

    @property
    def slug(self) -> str:
        return self.task_id.replace("/", "_")

    @property
    def instruction(self) -> str:
        return f"Fix bugs in {self.entry_point}."


def _test_module(row: dict) -> str:
    test = row["test"]
    call = f"check({row['entry_point']})"
    if not re.search(rf"^\s*{re.escape(call)}", test, re.MULTILINE):
        test = f"{test.rstrip()}\n\n{call}\n"
    setup = row.get("test_setup") or ""
    return f"from solution import *  # noqa: F403\n{setup}\n{test}"


def build_task(row: dict, variant: str = "tests") -> FixTask:
    """``tests``: code without its docstring (HumanEvalFixTests). ``docs``: with it."""
    head = row.get("import") or ""
    prefix = row["prompt"] if variant == "docs" else row["declaration"]
    return FixTask(
        task_id=row["task_id"],
        entry_point=row["entry_point"],
        buggy=head + prefix + row["buggy_solution"],
        fixed=head + row["declaration"] + row["canonical_solution"],
        tests=_test_module(row),
        bug_type=row.get("bug_type", ""),
        failure_symptoms=row.get("failure_symptoms", ""),
    )


def load_tasks(data: Path | None = None, variant: str = "tests") -> list[FixTask]:
    if data:
        with data.open(encoding="utf-8") as fh:
            rows = [json.loads(line) for line in fh if line.strip()]
    else:
        from datasets import load_dataset
        rows = list(load_dataset(DATASET, "python", split="test"))
    return [build_task(r, variant) for r in rows]


def materialize(task: FixTask, root: Path, *, fixed: bool = False) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    (root / SOLUTION).write_text(task.fixed if fixed else task.buggy, encoding="utf-8")
    (root / TESTS).write_text(task.tests, encoding="utf-8")
    return root


# ------------------------------------------------------------------ validation

def validate(tasks: list[FixTask], sandbox: Sandbox) -> list[str]:
    """Every canonical solution must pass and every buggy one must fail."""
    problems = []
    for task in tasks:
        with tempfile.TemporaryDirectory(prefix="hefix-validate-") as tmp:
            good = sandbox.run(materialize(task, Path(tmp) / "fixed", fixed=True), TEST_CMD)
            bad = sandbox.run(materialize(task, Path(tmp) / "buggy"), TEST_CMD)
        if not good.ok:
            problems.append(f"{task.task_id}: canonical solution fails: "
                            f"{summarize_failure(good.output)}")
        if bad.ok:
            problems.append(f"{task.task_id}: buggy solution passes its tests")
    return problems


# ------------------------------------------------------------------ evaluation

@dataclass
class Settings:
    base_url: str
    model: str
    fmt: str
    tokenizer: str | None
    budget: int
    config: AgentConfig
    history: History = "last"
    feedback: FeedbackMode = "attempt"
    keep: bool = False


class _Writer:
    """Append-only, thread-safe JSONL writer."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        path.parent.mkdir(parents=True, exist_ok=True)

    def write(self, row: dict) -> None:
        line = json.dumps(row) + "\n"
        with self._lock, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)


def _done(results_path: Path) -> set[str]:
    if not results_path.exists():
        return set()
    with results_path.open(encoding="utf-8") as fh:
        return {json.loads(line)["task_id"] for line in fh if line.strip()}


def run_task(task: FixTask, s: Settings, embedder: Embedder, sandbox: Sandbox,
             trace_path: Path) -> dict:
    scratch = Path(tempfile.mkdtemp(prefix=f"hefix-{task.slug}-"))
    run_id = uuid.uuid4().hex
    row: dict[str, object] = {
        "task_id": task.task_id, "run_id": run_id, "entry_point": task.entry_point,
        "bug_type": task.bug_type, "failure_symptoms": task.failure_symptoms}
    start = time.perf_counter()
    try:
        repo = materialize(task, scratch / "repo")
        index = RepoIndex.build(repo, embedder, cache_dir=scratch / "cache")
        # Fresh client and counter per task: sessions are not shared across threads.
        llm = LLMClient(s.base_url, s.model, FORMATS[s.fmt])
        counter = make_counter(s.tokenizer, base_url=s.base_url, model=s.model)
        agent = Agent(
            index=index, retriever=Retriever(index),
            packer=PromptPacker(counter, s.budget, s.config.max_new_tokens,
                                history=s.history, feedback=s.feedback),
            llm=llm, sandbox=sandbox, config=s.config, test_command=TEST_CMD,
            targets=[SOLUTION], trace_path=trace_path,
            trace_tags={"task_id": task.task_id, "run_id": run_id},
        )
        result = agent.run(task.instruction)
        ok_turn = next((a.turn for a in result.attempts if a.ok), None)
        row.update(
            success=result.success, success_turn=ok_turn, turns=len(result.attempts),
            stages=[a.stage for a in result.attempts],
            prompt_tokens=[a.prompt_tokens for a in result.attempts],
            gen_s=round(sum(a.gen_latency_s for a in result.attempts), 3), error="",
        )
        if not s.keep:
            shutil.rmtree(result.workdir, ignore_errors=True)
    except PromptBudgetError as exc:
        row.update(success=False, success_turn=None, turns=0, stages=[], prompt_tokens=[],
                   gen_s=0.0, error=f"budget: {exc}")
    finally:
        row["wall_s"] = round(time.perf_counter() - start, 3)
        if not s.keep:
            shutil.rmtree(scratch, ignore_errors=True)
    return row


def evaluate(tasks: list[FixTask], s: Settings, out: Path, *, sandbox: Sandbox,
             embedder: Embedder, workers: int = 1) -> None:
    results = _Writer(out / "results.jsonl")
    trace = out / "trace.jsonl"
    done = _done(results.path)
    todo = [t for t in tasks if t.task_id not in done]
    if done:
        print(f"resuming: {len(done)} done, {len(todo)} to go", file=sys.stderr)

    finished = len(done)
    total = len(done) + len(todo)
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futures = {pool.submit(run_task, t, s, embedder, sandbox, trace): t for t in todo}
        for fut in as_completed(futures):
            try:
                row = fut.result()
            except BaseException:
                # LLM/server errors propagate: fix, then rerun to resume. Drop the
                # queue first, or leaving the pool runs every remaining task and
                # discards its result.
                pool.shutdown(wait=False, cancel_futures=True)
                raise
            results.write(row)
            finished += 1
            status = (f"PASS turn {row['success_turn']}" if row["success"]
                      else ("ERROR " + row["error"][:60] if row["error"] else "FAIL"))
            print(f"[{finished:>3}/{total}] {row['task_id']:<12} {status:<24} "
                  f"{row['bug_type']}", file=sys.stderr)


# ------------------------------------------------------------------ summary

def summarize(out: Path) -> dict:
    with (out / "results.jsonl").open(encoding="utf-8") as fh:
        latest = {}
        for line in fh:
            if line.strip():
                r = json.loads(line)
                latest[r["task_id"]] = r
    results = list(latest.values())
    run_ids = {r["run_id"] for r in results}

    trace = []
    trace_path = out / "trace.jsonl"
    if trace_path.exists():
        with trace_path.open(encoding="utf-8") as fh:
            trace = [row for row in map(json.loads, filter(str.strip, fh))
                     if row.get("run_id") in run_ids]  # drops rows from interrupted runs

    n = len(results)
    max_turn = max((r["turns"] for r in results), default=0)
    cumulative = {t: sum(1 for r in results
                         if r["success_turn"] is not None and r["success_turn"] <= t) / n
                  for t in range(1, max_turn + 1)} if n else {}

    by_bug: dict[str, list[bool]] = defaultdict(list)
    for r in results:
        by_bug[r["bug_type"] or "unknown"].append(r["success"])

    per_turn: dict[int, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for row in trace:
        pt = per_turn[row["turn"]]
        for key in ("prompt_tokens", "completion_tokens", "gen_latency_s", "exec_s"):
            if row.get(key, -1) >= 0:
                pt[key].append(row[key])

    retries = [row for row in trace if row["turn"] > 1]
    return {
        "n": n,
        "retries": len(retries),
        "repeat_rate": (sum(1 for r in retries if r.get("repeated")) / len(retries)
                        if retries else 0.0),
        "pass_turn1": cumulative.get(1, 0.0),
        "pass_by_turn": cumulative,
        "pass_final": sum(r["success"] for r in results) / n if n else 0.0,
        "errors": sum(1 for r in results if r["error"]),
        "by_bug_type": {k: {"n": len(v), "pass": sum(v) / len(v)} for k, v in sorted(by_bug.items())},
        "failed_attempt_stages": dict(Counter(row["stage"] for row in trace if not row["ok"])),
        "per_turn": {t: {k: round(mean(v), 3) for k, v in d.items()} | {"attempts": len(d.get("gen_latency_s", []))}
                     for t, d in sorted(per_turn.items())},
    }


def format_summary(s: dict) -> str:
    lines = [f"HumanEvalFix  n={s['n']}  errors={s['errors']}",
             f"  pass on turn 1         {s['pass_turn1']:.1%}",
             f"  pass within all turns  {s['pass_final']:.1%}"]
    lines.append("  cumulative: " + "  ".join(f"≤{t}: {p:.1%}" for t, p in s["pass_by_turn"].items()))
    lines.append("  by bug type:")
    lines += [f"    {k:<18} n={v['n']:>3}  {v['pass']:.1%}" for k, v in s["by_bug_type"].items()]
    lines.append(f"  failed attempts by stage: {s['failed_attempt_stages']}")
    lines.append(f"  retries identical to an earlier response: {s['repeat_rate']:.1%} "
                 f"of {s['retries']}")
    lines.append("  per turn (means):  turn  attempts  prompt_tok  out_tok  gen_s  exec_s")
    for t, d in s["per_turn"].items():
        lines.append(f"                     {t:>4}  {d.get('attempts', 0):>8}  "
                     f"{d.get('prompt_tokens', 0):>10.0f}  {d.get('completion_tokens', 0):>7.0f}  "
                     f"{d.get('gen_latency_s', 0):>5.2f}  {d.get('exec_s', 0):>6.2f}")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mambaagent-hefix", description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, required=True, help="results directory")
    p.add_argument("--base-url")
    p.add_argument("--model")
    p.add_argument("--format", choices=sorted(FORMATS), default="chatml")
    p.add_argument("--tokenizer", default="server", help="'server', an HF id, or 'none'")
    p.add_argument("--data", type=Path, help="local JSONL instead of the HF dataset")
    p.add_argument("--variant", choices=["tests", "docs"], default="tests")
    p.add_argument("--start", type=int, default=0)
    p.add_argument("--limit", type=int, default=0, help="0 = all tasks")
    p.add_argument("--workers", type=int, default=1,
                   help="parallel tasks; keep 1 when latency matters")
    p.add_argument("--retries", type=int, default=3)
    p.add_argument("--budget", type=int, default=8192)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--history", choices=["last", "full"], default="last",
                   help="last: bounded feedback; full: every attempt (RQ5)")
    p.add_argument("--feedback", choices=["attempt", "error", "none"], default="attempt",
                   help="attempt: failed code + error; error: the error only; "
                        "none: no feedback at all (control for extra sampling)")
    p.add_argument("--embedder", default="hash",
                   help="two-file repos need no semantic retrieval; 'hash' is exact enough")
    p.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    p.add_argument("--image", default="python:3.12-slim")
    p.add_argument("--timeout", type=float, default=15.0,
                   help="per test run; some bugs are infinite loops")
    p.add_argument("--validate", action="store_true", help="check the harness, no model")
    p.add_argument("--summary", action="store_true", help="only print the summary of --out")
    p.add_argument("--keep", action="store_true")
    p.add_argument("-v", "--verbose", action="count", default=0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING - 10 * min(args.verbose, 2),
                        format="%(levelname)s %(name)s: %(message)s")

    if args.summary:
        s = summarize(args.out)
        print(format_summary(s))
        return 0

    tasks = load_tasks(args.data, args.variant)
    tasks = tasks[args.start:args.start + args.limit] if args.limit else tasks[args.start:]

    sandbox: Sandbox
    if args.sandbox == "docker":
        docker = DockerSandbox(args.image, timeout=args.timeout)
        try:
            docker.check()
        except SandboxError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
        sandbox = docker
    else:
        sandbox = LocalSandbox(timeout=args.timeout)

    if args.validate:
        problems = validate(tasks, sandbox)
        for line in problems:
            print(line)
        print(f"validated {len(tasks)} tasks: {len(problems)} problems", file=sys.stderr)
        return 1 if problems else 0

    if not (args.base_url and args.model):
        print("error: --base-url and --model are required", file=sys.stderr)
        return 2
    if args.workers > 1 and args.tokenizer not in ("server", "none"):
        print("error: local HF tokenizers are not thread-safe; use --tokenizer server "
              "with --workers > 1", file=sys.stderr)
        return 2

    settings = Settings(
        base_url=args.base_url, model=args.model, fmt=args.format,
        tokenizer=None if args.tokenizer == "none" else args.tokenizer,
        budget=args.budget, keep=args.keep, history=args.history, feedback=args.feedback,
        config=AgentConfig(max_retries=args.retries, max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, seed=args.seed),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(json.dumps(
        {k: str(v) for k, v in vars(args).items()}, indent=1))

    evaluate(tasks, settings, args.out, sandbox=sandbox,
             embedder=make_embedder(args.embedder), workers=args.workers)
    summary = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    sys.exit(main())
