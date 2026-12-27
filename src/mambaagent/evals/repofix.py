"""Repository-level repair evaluation.

Each task is a real repository with one injected bug and a failing test suite.
The agent receives the failure and must locate the bug itself: no file is
named as editable, so the indexer, the retriever and the packer all have to
work before the generator sees the right code. This is the part of the system
that function-level repair leaves untested.

Two issue formats are supported, because they test different things:

``traceback``
    The tail of the real test output, as a developer would see it. The
    traceback usually names the file the bug is in, so retrieval is helped.

``summary``
    A bug report: the failing test identifiers and the exception messages,
    with the library's own paths removed and every line of the buggy file
    stripped out. The agent must find the code from the symptom alone.

The distinction matters more than it looks. A test runner's default output
quotes the source of the failing frame and prints the file and line the
exception came from, so an agent handed that output is not locating anything
-- it is reading the answer. ``summary`` is therefore the condition to report
for repository-level localization, and ``traceback`` is the upper bound where
the location is given away.

Edit unit. The agent is shown numbered *regions* -- retrieved spans of library
code -- not whole files, and writes back the corrected *function*, which is
placed by its name among the code it was shown (``--edit-unit function``, the
default; see ``placement``). Whole-file rewriting, which suits function-level
repair, fails real repositories by construction: in the first 63-task set, 52
of the buggy files were too long to re-emit within the 2,048-token generation
limit and 15 were too long even to show within the 16,384-token budget
(``more_itertools/more.py`` is 5,504 lines, 55K tokens). Rewriting whole
regions under an ``EDIT [n]`` label (``--edit-unit region``) failed the
8-task pilot on format alone: 1 of 32 Codestral attempts reached the tests
(journal §25.17). Both units show identical context.

Numbers reported, all per task and pooled:

``retrieved``
    The bug's region (whole-file mode: file) was editable on turn 1. The turn-1
    prompt depends only on the task and the retriever, never on the model, so
    this is the retriever's localization and is identical in both model arms.
``located`` / ``located_region`` / ``located_lines``
    The agent applied an edit to the buggy file / to a region holding the bug
    line / (function unit) to code spanning the bug line itself, on any turn.
``fixed``
    The suite passes. Localization is reported separately because an agent
    that cannot find the bug and one that finds it but cannot fix it are
    different failures.

Oracle localization (``--regions``), to separate finding the code from fixing
it on the same tasks:

``gold-in``
    The bug's region is guaranteed among the ``--top-k`` regions offered on
    every turn, replacing the lowest-ranked retrieved one when retrieval missed
    it. The model still has to choose among them.
``gold-only``
    The bug's region is the only editable region; the read-only test excerpts
    retrieval planned are kept, and no other library code is shown.

``gold_inserted`` records, per turn, whether the oracle had to add the region.
Compare either mode with the normal run (``retrieved``) using ``--compare``.

Model-free checks, none of which needs a GPU:

``--localize-only``
    Retrieval dry run: what turn 1 would offer, and recall at each depth.
``--oracle``
    Feeds the ideal edit for the chosen unit through the harness's own parser
    and splicer and runs the suite, proving every task fixable by construction.
``--compare A B``
    Paired comparison of two runs on the same tasks (McNemar, paired CI).
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import sys
import tempfile
import textwrap
import time
import traceback
import uuid
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import mean

import requests

from ..agent import (
    SPAN_UNITS,
    Agent,
    AgentConfig,
    Attempt,
    _trim,
    make_region,
    plan_regions,
)
from ..chunking import PYTHON_CHUNKING, ChunkConfig, chunk_file
from ..edits import (
    Region,
    is_support_path,
    is_test_path,
    parse_region_edits,
    region_text,
    splice,
)
from ..index import Embedder, RepoIndex, make_embedder
from ..llm import LLMClient, LLMError, LLMRequestError
from ..packing import FeedbackMode, History, PromptBudgetError, PromptPacker
from ..placement import Placer, apply_placements, definitions, place_code
from ..prompts import FORMATS
from ..retrieval import Hit, Mode, Retriever
from ..sandbox import DockerSandbox, LocalSandbox, Sandbox, SandboxError
from ..tokens import make_counter
from .mutations import KINDS, Mutation, sample_mutations
from .stats import mcnemar_exact, paired_diff_ci, wilson

log = logging.getLogger(__name__)

DEFAULT_TEST_CMD = "python -m pytest -x -q"
COPY_IGNORE = (".git", ".hg", "__pycache__", ".pytest_cache", ".mypy_cache",
               ".ruff_cache", ".tox", ".venv", "venv", "build", "dist", ".eggs")

_PATH_LINE = re.compile(r'^\s*(?:File ")?[\w./\\-]+\.py["\s:,]', re.MULTILINE)
_PATH_INLINE = re.compile(r"[\w./\\-]*[\w-]+\.py(?::\d+)?")


@dataclass
class RepoSpec:
    name: str
    path: str
    test_command: str = DEFAULT_TEST_CMD

    @staticmethod
    def parse(text: str) -> RepoSpec:
        """``name=path`` or ``name=path::test command``."""
        name, _, rest = text.partition("=")
        path, sep, cmd = rest.partition("::")
        if not name or not path:
            raise ValueError(f"expected name=path[::command], got {text!r}")
        return RepoSpec(name, path, cmd if sep else DEFAULT_TEST_CMD)


@dataclass
class FixTask:
    task_id: str
    repo: str
    repo_path: str
    test_command: str
    mutation: dict
    failure: str          # test output tail, already scrubbed if requested
    issue: str = "traceback"   # how `failure` was built; also governs retry feedback

    @property
    def mut(self) -> Mutation:
        return Mutation(**self.mutation)


def task_line(t: FixTask) -> str:
    """One line per task, as in eval/repofix/expected_*.txt, for diffing builds."""
    m = t.mut
    return (f"{t.task_id:<18} {m.path}:{m.line}:{m.col}  {m.kind:<10} "
            f"{m.old!r} -> {m.new!r}  ({m.symbol})")


def load_tasks(path: Path) -> list[FixTask]:
    with path.open(encoding="utf-8") as fh:
        return [FixTask(**json.loads(line)) for line in fh if line.strip()]


def scrub_paths(text: str) -> str:
    """Remove file paths so the agent cannot read the location off a traceback."""
    out = []
    for line in text.splitlines():
        if _PATH_LINE.match(line):
            continue
        out.append(_PATH_INLINE.sub("<file>", line))
    return "\n".join(out)


_KEEP = re.compile(
    r"""^(?:
        E\s+\w+                       # pytest exception line:  E   ValueError: ...
      | (?:FAILED|ERROR)\s            # pytest short summary
      | (?:FAIL|ERROR):\s             # unittest
      | \w*(?:Error|Exception|Warning)\b.*:   # bare exception line
      | \d+\s+(?:failed|passed|error) # pytest counts
      | (?:Ran\s\d+\stest|FAILED\s\()  # unittest counts
    )""",
    re.VERBOSE,
)


def bug_report(text: str, source: str = "") -> str:
    """Reduce test output to what a bug report would carry.

    Keeps failing test identifiers, exception messages and the pass/fail
    counts; drops quoted source, tracebacks and library paths. ``source`` is
    the content of the mutated file: any line of it that survived the filters
    is removed as well, so the issue text provably contains no line of the
    file the agent is supposed to find.
    """
    leaked = {ln.strip() for ln in source.splitlines() if len(ln.strip()) > 12}
    out: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or not _KEEP.match(stripped):
            continue
        if stripped in leaked:
            continue
        # "E   ValueError: x" -> "ValueError: x"
        if stripped.startswith("E ") or stripped == "E":
            stripped = stripped[1:].strip()
        if any(part in stripped for part in leaked):
            continue
        out.append(stripped)
    deduped = list(dict.fromkeys(out))
    return scrub_paths("\n".join(deduped)) or scrub_paths(text)


def describe(task: FixTask) -> str:
    return ("The test suite of this repository fails. Locate the bug in the "
            "library code and fix it. Do not change the tests.\n\n"
            "Test output:\n" + task.failure)


def names_symbol(task: FixTask) -> bool:
    """Does the issue text name the buggy function, e.g. via a test called after it?

    Failing test identifiers are part of a bug report and stay in the summary
    issue by design, but they make localization easier when a test is named
    after the function it covers. Recorded so results can be split on it.
    """
    symbol = task.mut.symbol.strip("_").lower()
    return len(symbol) >= 4 and symbol in task.failure.lower()


def _region_has(region_id: str, path: str, line: int) -> bool:
    """Does a recorded region id (``path:start-end``) contain ``path:line``?"""
    rpath, _, span = region_id.rpartition(":")
    start, _, end = span.partition("-")
    try:
        return rpath == path and int(start) <= line <= int(end)
    except ValueError:
        return False


# ------------------------------------------------------------------ task building

def _copy(src: Path, dst: Path) -> Path:
    shutil.copytree(src, dst, dirs_exist_ok=True,
                    ignore=shutil.ignore_patterns(*COPY_IGNORE))
    return dst


def build_tasks(repos: list[RepoSpec], sandbox: Sandbox, *, per_repo: int = 5,
                candidates: int = 15, per_file: int = 2, seed: int = 0,
                kinds: tuple[str, ...] = KINDS, issue: str = "traceback",
                failure_chars: int = 3000, confirm: bool = True,
                exclude: set[tuple[str, str]] | None = None) -> list[FixTask]:
    """Mutate, verify, and keep only mutations the test suite actually catches.

    The unmutated suite is run once per repository. A mutation becomes a task
    only if the suite then fails; mutations that leave it passing are either
    semantically equivalent or untested, and are silently dropped.
    ``exclude`` holds (repo, mutation id) pairs never to use, so a pilot set can
    be built disjoint from the evaluation set.
    """
    exclude = exclude or set()
    tasks: list[FixTask] = []
    for spec in repos:
        root = Path(spec.path).expanduser().resolve()
        if not root.is_dir():
            print(f"{spec.name}: not a directory, skipped", file=sys.stderr)
            continue
        with tempfile.TemporaryDirectory(prefix=f"repofix-{spec.name}-") as tmp:
            work = _copy(root, Path(tmp) / "repo")
            base = sandbox.run(work, spec.test_command)
            if not base.ok:
                print(f"{spec.name}: baseline suite does not pass, skipped\n"
                      f"  {base.tail(400)}", file=sys.stderr)
                continue
            print(f"{spec.name}: baseline passes in {base.duration_s:.1f}s",
                  file=sys.stderr)

            kept = 0
            flaky = 0
            for mut in sample_mutations(root, per_file=per_file,
                                        total=candidates, seed=seed, kinds=kinds):
                if (spec.name, mut.id) in exclude:
                    continue
                target = work / mut.path
                try:
                    original = target.read_text(encoding="utf-8")
                    target.write_text(mut.apply(original), encoding="utf-8")
                except (OSError, ValueError) as exc:
                    log.debug("skipping %s: %s", mut.id, exc)
                    continue
                result = sandbox.run(work, spec.test_command)

                if result.ok:
                    target.write_text(original, encoding="utf-8")
                    continue  # equivalent or untested
                if result.timed_out:
                    # A timeout is an infrastructure signal, not a test verdict.
                    # Keeping it would manufacture a task whose bug the suite
                    # never actually detects, and would make the task set depend
                    # on machine load.
                    log.info("skipping %s: suite timed out", mut.id)
                    target.write_text(original, encoding="utf-8")
                    continue
                if confirm:
                    # Re-run before keeping. A suite that fails only sometimes
                    # yields a task the agent cannot be scored on fairly, and
                    # silently changes the task set from run to run.
                    again = sandbox.run(work, spec.test_command)
                    if again.ok or again.timed_out:
                        log.info("skipping %s: failure did not reproduce", mut.id)
                        flaky += 1
                        target.write_text(original, encoding="utf-8")
                        continue
                target.write_text(original, encoding="utf-8")

                if issue == "summary":
                    # Guard against both versions of the file: the traceback
                    # quotes the mutated source, while the agent must not see
                    # the original either.
                    both = original + "\n" + mut.apply(original)
                    failure = bug_report(result.tail(failure_chars * 4), both)
                else:
                    failure = result.tail(failure_chars)
                tasks.append(FixTask(
                    task_id=f"{spec.name}/{kept}", repo=spec.name,
                    repo_path=str(root), test_command=spec.test_command,
                    mutation=asdict(mut), failure=failure, issue=issue))
                kept += 1
                print(f"  [{kept}/{per_repo}] {mut.kind:<11} {mut.path}:{mut.line}:{mut.col} "
                      f"{mut.old!r} -> {mut.new!r}  ({mut.symbol or '-'})",
                      file=sys.stderr)
                if kept >= per_repo:
                    break
            if flaky:
                print(f"{spec.name}: discarded {flaky} mutation(s) whose failure "
                      f"did not reproduce", file=sys.stderr)
            if kept < per_repo:
                print(f"{spec.name}: kept {kept} of {per_repo} requested; raise "
                      f"--candidates or --per-file for more", file=sys.stderr)
    return tasks


def select_tasks(tasks: list[FixTask], *, limit: int = 0,
                 per_repo_limit: int = 0) -> list[FixTask]:
    """A subset for pilots: the first ``per_repo_limit`` of each repository,
    then the first ``limit`` overall. Manifest order within a repository is the
    sampler's seeded random order, so the first task of each is a fair draw."""
    if per_repo_limit:
        seen: Counter[str] = Counter()
        picked = []
        for t in tasks:
            if seen[t.repo] < per_repo_limit:
                picked.append(t)
                seen[t.repo] += 1
        tasks = picked
    return tasks[:limit] if limit else tasks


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
    retrieval: Mode = "hybrid"
    embedder: str = "sentence-transformers/all-MiniLM-L6-v2"
    keep: bool = False
    regions: str = "retrieved"  # span units: "retrieved", or an oracle mode (GoldRegions)


def make_retriever(index: RepoIndex, s: Settings) -> Retriever:
    """Region mode lifts the two-chunks-per-file cap.

    The cap keeps completion context diverse, which is what it was built for;
    for localization it is wrong. A single-module package has one library
    file, and with the cap only 2 of its ~20 regions could ever be offered.
    """
    return Retriever(index, mode=s.retrieval,
                     max_per_file=0 if s.config.edit_unit in SPAN_UNITS else 2)


# ------------------------------------------------------------------ oracle localization

REGION_MODES = ("retrieved", "gold-in", "gold-only")


def bug_region(index: RepoIndex, mut: Mutation) -> Region:
    """The bug's region as the oracle edits it: the first chunk of the index
    that holds the bug line, built as the agent builds regions (blank edges
    trimmed). Raises if no such region exists -- a harness defect, not a model
    failure."""
    source = index.file_text(mut.path)
    chunk = next((c for c in index.chunks
                  if c.path == mut.path and c.start_line <= mut.line <= c.end_line), None)
    if source is None or chunk is None:
        raise ValueError(f"no chunk of the index holds {mut.path}:{mut.line}")
    region = make_region(0, mut.path, chunk.start_line, chunk.end_line, source)
    if region is None or not region.contains(mut.path, mut.line):
        raise ValueError(f"no region holds {mut.path}:{mut.line}")
    return region


class GoldRegions:
    """Oracle-localization conditions for the function and region units.

    ``gold-in``
        Retrieval plans the turn as usual. If no planned region holds the bug
        line, the bug's region replaces the lowest-ranked retrieved region (or
        is appended when fewer than ``k`` were found), trimmed against the
        others. Turns where retrieval already offered the bug are unchanged.
        Measures what retrieval misses cost: the model still chooses among
        ``k`` regions.
    ``gold-only``
        The bug's region is the only editable region. The read-only test
        excerpts retrieval planned are kept; other library code is not shown.
        Measures fixing with the target given: no choice and no distractors.

    ``inserted`` records, per turn, whether the bug's region had to be added
    (on turn 1, the complement of ``retrieved`` in a normal run).
    """

    def __init__(self, mode: str, gold: Region, line: int, source: str, k: int) -> None:
        if mode not in ("gold-in", "gold-only"):
            raise ValueError(f"unknown oracle mode: {mode}")
        self.mode, self.gold, self.line, self.source, self.k = mode, gold, line, source, k
        self.inserted: list[bool] = []

    def _holds(self, r: Region) -> bool:
        return r.contains(self.gold.path, self.line)

    def __call__(self, hits: list[Hit], planned: list[Region],
                 pinned: list[Region]) -> tuple[list[Hit], list[Region]]:
        held = any(self._holds(r) for r in planned)
        self.inserted.append(not held)
        tests = [h for h in hits if is_test_path(h.chunk.path)]
        if self.mode == "gold-only":
            return tests, [self.gold]
        if held:
            return hits, planned
        pinned_ids = {r.id for r in pinned}
        retrieved = [r for r in planned if r.id not in pinned_ids]
        kept = [r for r in planned if r.id in pinned_ids] + (
            retrieved[:-1] if len(retrieved) >= self.k else retrieved)
        span = _trim(self.gold.start, self.gold.end,
                     [(r.start, r.end) for r in kept if r.path == self.gold.path])
        region = (make_region(0, self.gold.path, span[0], span[1], self.source)
                  if span else None)
        if region is None or not self._holds(region):
            raise ValueError(f"the bug's region {self.gold.id} cannot be offered "
                             "without overlapping another region")
        new = [*kept, region]

        def shown(h: Hit) -> bool:
            c = h.chunk
            return is_test_path(c.path) or any(
                r.path == c.path and not (c.end_line < r.start or c.start_line > r.end)
                for r in new)
        return [h for h in hits if shown(h)], new


def _done(path: Path) -> dict[str, str]:
    """Tasks already finished, as {task_id: mutation id}.

    Rows with an error are not finished: a rerun retries them, so a transient
    failure costs one task's time rather than a permanent hole in the results.
    The last row for a task wins, as in ``summarize``.
    """
    if not path.exists():
        return {}
    latest: dict[str, dict] = {}
    with path.open(encoding="utf-8") as fh:
        for line in fh:
            if line.strip():
                r = json.loads(line)
                latest[r["task_id"]] = r
    return {t: str(r.get("mutation_id", "")) for t, r in latest.items() if not r.get("error")}


def _prepare(task: FixTask, scratch: Path) -> tuple[Path, str, str]:
    """Copy the repository into ``scratch`` and inject the bug.

    Returns (repo root, clean text, buggy text) of the mutated file.
    """
    mut = task.mut
    repo = _copy(Path(task.repo_path), scratch / "repo")
    target = repo / mut.path
    clean = target.read_text(encoding="utf-8")
    buggy = mut.apply(clean)
    target.write_text(buggy, encoding="utf-8")
    return repo, clean, buggy


_FAILED_ROW: dict[str, object] = {
    "success": False, "success_turn": None, "turns": 0, "offered_bug_file": False,
    "edited_bug_file": False, "retrieved": False, "offered_bug_region": False,
    "edited_bug_region": False, "edited_bug_lines": None, "edited": [], "stages": [],
    "prompt_tokens": [],
    "gen_s": 0.0, "exec_s": 0.0, "index_files": -1, "index_chunks": -1,
    "gold_inserted": None,
}


def run_task(task: FixTask, s: Settings, embedder: Embedder, sandbox: Sandbox,
             trace_path: Path, on_attempt=None) -> dict:
    scratch = Path(tempfile.mkdtemp(prefix="repofix-"))
    run_id = uuid.uuid4().hex
    mut = task.mut
    by_region = s.config.edit_unit in SPAN_UNITS
    row: dict[str, object] = {
        "task_id": task.task_id, "run_id": run_id, "repo": task.repo,
        "kind": mut.kind, "bug_path": mut.path, "bug_line": mut.line,
        "symbol": mut.symbol, "edit_unit": s.config.edit_unit,
        "regions_mode": s.regions,
        "mutation_id": mut.id, "issue_names_symbol": names_symbol(task),
    }
    if s.regions != "retrieved" and not by_region:
        raise ValueError(f"--regions {s.regions} needs a span unit (function or region)")
    start = time.perf_counter()
    try:
        repo, clean, buggy = _prepare(task, scratch)

        # In summary mode the agent is never shown where the bug is -- including
        # on a failing retry, where the raw traceback would otherwise name the
        # file and quote its source. Without this the localization number would
        # only be meaningful on the first turn.
        feedback_filter = None
        if task.issue == "summary":
            guard = clean + "\n" + buggy
            def feedback_filter(text: str) -> str:
                return bug_report(text, guard)

        index = RepoIndex.build(repo, embedder, cache_dir=scratch / "cache")
        policy = None
        if s.regions != "retrieved":
            policy = GoldRegions(s.regions, bug_region(index, mut), mut.line,
                                 index.file_text(mut.path) or "", s.config.top_k)
        llm = LLMClient(s.base_url, s.model, FORMATS[s.fmt])
        counter = make_counter(s.tokenizer, base_url=s.base_url, model=s.model)
        # Record which counter was actually used. make_counter degrades to a
        # heuristic on any failure, which silently changes every token number in
        # the run; without this the substitution leaves no trace in the results.
        row["token_counter"] = counter.name
        if s.tokenizer and counter.name.startswith("heuristic"):
            log.warning("task %s: requested tokenizer %r but fell back to %r; "
                        "token counts are not comparable with other tasks",
                        task.task_id, s.tokenizer, counter.name)
        agent = Agent(
            index=index, retriever=make_retriever(index, s),
            packer=PromptPacker(counter, s.budget, s.config.max_new_tokens,
                                history=s.history, feedback=s.feedback),
            llm=llm, sandbox=sandbox, config=s.config,
            test_command=task.test_command,
            targets=[],  # the agent must locate the bug itself
            trace_path=trace_path,
            trace_tags={"task_id": task.task_id, "run_id": run_id, "repo": task.repo},
            on_attempt=on_attempt,
            feedback_filter=feedback_filter,
            region_policy=policy,
        )
        result = agent.run(describe(task))

        attempts = result.attempts
        edited = sorted({p for a in attempts for p in a.edited})

        def has_bug(ids: list[str]) -> bool:
            return any(_region_has(i, mut.path, mut.line) for i in ids)

        retrieved = False
        if attempts:
            first = attempts[0]
            retrieved = (has_bug(first.regions) if by_region
                         else mut.path in first.editable)
        row.update(
            success=result.success,
            success_turn=next((a.turn for a in attempts if a.ok), None),
            turns=len(attempts),
            offered_bug_file=any(mut.path in a.editable for a in attempts),
            edited_bug_file=mut.path in edited,
            retrieved=retrieved,
            offered_bug_region=any(has_bug(a.regions) for a in attempts),
            edited_bug_region=any(has_bug(a.edited_regions) for a in attempts),
            # Function unit: the replaced code itself spans the bug line (a
            # region can hold several functions; this is the stricter test).
            edited_bug_lines=(any(has_bug(a.edited_spans) for a in attempts)
                              if s.config.edit_unit == "function" else None),
            edited=edited,
            stages=[a.stage for a in attempts],
            prompt_tokens=[a.prompt_tokens for a in attempts],
            index_files=index.stats.files if index.stats else -1,
            index_chunks=index.stats.chunks if index.stats else -1,
            gen_s=round(sum(a.gen_latency_s for a in attempts), 3),
            exec_s=round(sum(a.exec_s for a in attempts), 3),
            # Oracle modes: per turn, whether the bug's region had to be added
            # (turn 1: retrieval alone would have missed it).
            gold_inserted=policy.inserted if policy else None,
            error="",
        )
        if not s.keep:
            shutil.rmtree(result.workdir, ignore_errors=True)
    except LLMRequestError as exc:
        # The server answered and rejected this prompt: specific to this task.
        row.update(_FAILED_ROW, error=f"{type(exc).__name__}: {exc}")
    except (LLMError, requests.RequestException):
        # The server (or the token counter's server) is unreachable: stop the
        # run. Nothing is written for this task, so rerunning resumes with it.
        raise
    except (PromptBudgetError, SandboxError) as exc:
        row.update(_FAILED_ROW, error=f"{type(exc).__name__}: {exc}")
    except Exception as exc:  # noqa: BLE001 - one harness defect must not end a long run
        log.error("task %s failed inside the harness:\n%s", task.task_id,
                  traceback.format_exc())
        row.update(_FAILED_ROW, error=f"{type(exc).__name__}: {exc}")
    finally:
        row["wall_s"] = round(time.perf_counter() - start, 3)
        if not s.keep:
            shutil.rmtree(scratch, ignore_errors=True)
    return row


def evaluate(tasks: list[FixTask], s: Settings, out: Path, *, sandbox: Sandbox,
             embedder: Embedder) -> None:
    out.mkdir(parents=True, exist_ok=True)
    results, trace = out / "results.jsonl", out / "trace.jsonl"
    previous = _read_rows(out)
    units = {str(r["edit_unit"]) for r in previous if "edit_unit" in r}
    if units - {s.config.edit_unit}:
        raise ValueError(f"{out} holds results for edit unit {'/'.join(sorted(units))}, "
                         f"not {s.config.edit_unit}. Use a new --out directory.")
    # Rows written before oracle modes existed are normal ("retrieved") runs.
    modes = {str(r.get("regions_mode", "retrieved")) for r in previous}
    if modes - {s.regions}:
        raise ValueError(f"{out} holds results for --regions {'/'.join(sorted(modes))}, "
                         f"not {s.regions}. Use a new --out directory.")
    done = _done(results)
    clash = [t.task_id for t in tasks
             if done.get(t.task_id) not in (None, "", t.mut.id)]
    if clash:
        raise ValueError(f"{out} holds results for different bugs under the same task ids "
                         f"({', '.join(clash[:3])}...): the task set was rebuilt. "
                         "Use a new --out directory.")
    todo = [t for t in tasks if t.task_id not in done]
    if done:
        print(f"resuming: {len(done)} done, {len(todo)} to go", file=sys.stderr)

    for i, task in enumerate(todo, len(done) + 1):
        def show(a: Attempt) -> None:
            where = ",".join(a.edited_regions or a.edited) or "-"
            print(f"      turn {a.turn} {a.stage:<8} {'ok' if a.ok else '--'}  "
                  f"edited={where}  | {a.summary[:70]}", file=sys.stderr)

        row = run_task(task, s, embedder, sandbox, trace, on_attempt=show)
        with results.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row) + "\n")
        mark = ("PASS" if row["success"] else
                ("ERROR" if row["error"] else
                 ("found, not fixed" if row["edited_bug_file"] else "not located")))
        print(f"[{i:>3}/{len(done) + len(todo)}] {task.task_id:<22} {mark:<17} "
              f"{row['kind']}", file=sys.stderr)


# ------------------------------------------------------------------ model-free checks

def _bug_function(source: str, line: int) -> tuple[int, int] | None:
    """Lines of the innermost function holding ``line``; None for module-level code."""
    fn = min((d for d in definitions(source) if d.kind == "def" and d.start <= line <= d.end),
             key=lambda d: d.end - d.start, default=None)
    return (fn.start, fn.end) if fn else None


def localize(tasks: list[FixTask], s: Settings, embedder: Embedder, out: Path,
             depth: int = 20, chunking: ChunkConfig | None = None) -> dict:
    """Retrieval dry run: no model, no sandbox.

    For every task, builds the index of the buggy repository, retrieves with
    exactly the turn-1 query, and packs exactly the turn-1 prompt. ``offered``
    is therefore the ``retrieved`` number a real run will report, for any
    model. ``region_depth`` / ``file_depth`` are the rank of the bug's region /
    first region in the bug's file among the library regions the ranking
    yields -- the smallest ``--top-k`` that would have offered it -- so one
    pass gives recall at every depth.

    ``chunking`` replaces the default chunker (the indexing ablation, read by
    ``eval/repofix/index_ablation.py``). For that comparison each row also holds
    the ranked regions with their token counts, and ``function_whole``: whether
    the function holding the bug is wholly shown, by the placement rule.
    """
    chunking = chunking or ChunkConfig()
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for task in tasks:
        mut = task.mut
        scratch = Path(tempfile.mkdtemp(prefix="repofix-loc-"))
        try:
            repo, _, buggy = _prepare(task, scratch)
            index = RepoIndex.build(repo, embedder, chunking=chunking,
                                    cache_dir=scratch / "cache")
            counter = make_counter(s.tokenizer, base_url=s.base_url, model=s.model)
            packer = PromptPacker(counter, s.budget, s.config.max_new_tokens,
                                  history=s.history, feedback=s.feedback)
            query = describe(task)
            ranked = make_retriever(index, s).search(query, s.config.search_depth)

            _, deep = plan_regions(ranked, index, depth)
            region_depth = next((i for i, r in enumerate(deep, 1)
                                 if r.contains(mut.path, mut.line)), None)
            file_depth = next((i for i, r in enumerate(deep, 1) if r.path == mut.path), None)

            shown, regions = plan_regions(ranked, index, s.config.top_k)
            inserted = None
            if s.regions != "retrieved":
                policy = GoldRegions(s.regions, bug_region(index, mut), mut.line,
                                     index.file_text(mut.path) or "", s.config.top_k)
                shown, regions = policy(shown, regions, [])
                inserted = policy.inserted[0]
            packed = packer.pack(query, shown, {}, [], regions=regions,
                                 unit=s.config.edit_unit)
            bug_chunk = next((c for c in chunk_file(mut.path, (repo / mut.path).read_text(
                encoding="utf-8"), chunking) if c.start_line <= mut.line <= c.end_line), None)
            fn = _bug_function(buggy, mut.line)
            placer = Placer(packed.regions, {mut.path: buggy})
            rows.append({
                "task_id": task.task_id, "repo": task.repo, "kind": mut.kind,
                "bug_path": mut.path, "bug_line": mut.line,
                "offered": any(r.contains(mut.path, mut.line) for r in packed.regions),
                "offered_file": mut.path in packed.editable,
                "region_depth": region_depth, "file_depth": file_depth,
                "regions_mode": s.regions, "gold_inserted": inserted,
                "regions": [r.id for r in packed.regions],
                "excerpts": packed.excerpts,
                "prompt_tokens": packed.tokens, "token_counter": counter.name,
                "bug_region_tokens": counter.count(bug_chunk.text) if bug_chunk else -1,
                "index_files": index.stats.files if index.stats else -1,
                "chunking": chunking.python,
                "library_regions": sum(1 for c in index.chunks if not is_test_path(c.path)
                                       and not is_support_path(c.path)),
                "region_tokens": sum(counter.count(r.text) for r in packed.regions),
                "ranked_regions": [r.id for r in deep],
                "ranked_tokens": [counter.count(r.text) for r in deep],
                "function_lines": fn,
                "function_whole": placer.shown(mut.path, *fn) if fn else None,
            })
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        r = rows[-1]
        print(f"{task.task_id:<20} {'offered' if r['offered'] else 'missed':<8} "
              f"region@{r['region_depth'] or '>' + str(depth):<4} "
              f"file@{r['file_depth'] or '>' + str(depth):<4} "
              f"prompt {r['prompt_tokens']} tok", file=sys.stderr)

    with (out / "localize.jsonl").open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    summary = _localize_summary(rows, s.config.top_k, depth)
    (out / "localize_summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def _localize_summary(rows: list[dict], top_k: int, depth: int) -> dict:
    n = len(rows)
    if not n:
        return {"n": 0}
    ks = sorted({1, 2, 3, 4, 6, 8, 10, 15, 20, top_k} & set(range(1, depth + 1)))

    def recall(rs: list[dict], key: str, k: int) -> float:
        return 100 * sum(1 for r in rs if r[key] and r[key] <= k) / len(rs)

    by_repo: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_repo[r["repo"]].append(r)
    inserted = [r["gold_inserted"] for r in rows if r.get("gold_inserted") is not None]
    return {
        "n": n, "top_k": top_k,
        "regions_mode": sorted({str(r.get("regions_mode", "retrieved")) for r in rows}),
        "gold_inserted": 100 * sum(inserted) / len(inserted) if inserted else None,
        "editable_regions": round(mean(len(r["regions"]) for r in rows), 2),
        "offered": 100 * sum(r["offered"] for r in rows) / n,
        "offered_file": 100 * sum(r["offered_file"] for r in rows) / n,
        "region_recall": {k: recall(rows, "region_depth", k) for k in ks},
        "file_recall": {k: recall(rows, "file_depth", k) for k in ks},
        "by_repo": {k: {"n": len(v), "offered": 100 * sum(r["offered"] for r in v) / len(v),
                        "offered_file": 100 * sum(r["offered_file"] for r in v) / len(v)}
                    for k, v in sorted(by_repo.items())},
        "prompt_tokens_max": max(r["prompt_tokens"] for r in rows),
        "bug_region_tokens_max": max(r["bug_region_tokens"] for r in rows),
        "token_counters": sorted({r["token_counter"] for r in rows}),
    }


def format_localize(s: dict) -> str:
    if not s.get("n"):
        return "no tasks"
    modes = "/".join(s.get("regions_mode", ["retrieved"]))
    lines = [(f"Retrieval dry run  n={s['n']}  top_k={s['top_k']}  regions {modes}  "
              f"(identical for every model: turn 1 depends on retrieval only)"),
             f"  bug region editable on turn 1   {s['offered']:.1f}%",
             f"  bug file editable on turn 1     {s['offered_file']:.1f}%",
             f"  editable regions on turn 1      {s.get('editable_regions', 0):.2f} per task",
             *([f"  bug region added by the oracle  {s['gold_inserted']:.1f}% of tasks"]
               if s.get("gold_inserted") is not None else []),
             "  region recall by depth: " + "  ".join(
                 f"@{k}: {v:.0f}%" for k, v in s["region_recall"].items()),
             "  file recall by depth:   " + "  ".join(
                 f"@{k}: {v:.0f}%" for k, v in s["file_recall"].items()),
             "  by repository:"]
    lines += [f"    {k:<16} n={v['n']:>2}  region {v['offered']:5.1f}%  "
              f"file {v['offered_file']:5.1f}%" for k, v in s["by_repo"].items()]
    lines.append(f"  largest turn-1 prompt {s['prompt_tokens_max']} tok; largest bug "
                 f"region {s['bug_region_tokens_max']} tok; counters {s['token_counters']}")
    return "\n".join(lines)


def oracle(tasks: list[FixTask], sandbox: Sandbox, unit: str = "function") -> list[dict]:
    """Is every task fixable through the harness's own edit path?

    For each task, writes the response a perfect model would give and sends it
    through the functions the agent uses, then runs the suite. Region unit:
    ``EDIT [1]`` with the original text of the bug's region, through
    ``parse_region_edits`` and ``splice``. Function unit: the original function
    holding the bug, dedented to column 0 as models often write methods, through
    ``place_code`` -- or, when that function is longer than the region shown,
    the region's original lines, which is what the prompt asks for then. A task
    that fails here is unfixable by construction and must not be in the set; a
    harness bug in parsing, placing or splicing shows up here rather than as a
    silently lower fix rate.
    """
    rows = []
    for task in tasks:
        mut = task.mut
        scratch = Path(tempfile.mkdtemp(prefix="repofix-oracle-"))
        row: dict[str, object] = {"task_id": task.task_id, "repo": task.repo}
        try:
            repo, clean, buggy = _prepare(task, scratch)
            if is_test_path(mut.path) or is_support_path(mut.path):
                raise ValueError(f"{mut.path} is never offered for editing")
            chunk = next(c for c in chunk_file(mut.path, buggy)
                         if c.start_line <= mut.line <= c.end_line)
            # Built exactly as the agent builds regions, blank edges trimmed.
            region = make_region(1, mut.path, chunk.start_line, chunk.end_line, buggy)
            if region is None or not region.contains(mut.path, mut.line):
                raise ValueError(f"no region holds {mut.path}:{mut.line}")
            how = "region"
            if unit == "function":
                fn = min((d for d in definitions(clean) if d.kind == "def"
                          and d.start <= mut.line <= d.end), key=lambda d: d.end - d.start,
                         default=None)
                if fn is not None and region.start <= fn.start and fn.end <= region.end:
                    ideal = textwrap.dedent(region_text(clean, fn.start, fn.end))
                    how = f"function {fn.name}"
                else:
                    ideal = region_text(clean, region.start, region.end)
                    how = "lines"
                placements, dropped = place_code(f"```python\n{ideal}\n```\n", [region],
                                                 {mut.path: buggy})
                if not placements:
                    raise ValueError(f"not placed: {'; '.join(dropped)}")
                fixed = apply_placements(buggy, placements)
            else:
                ideal = region_text(clean, region.start, region.end)
                response = f"EDIT [1]\n```python\n{ideal}\n```\n"
                edits = parse_region_edits(response)
                fixed = splice(buggy, [(region, edits[0].content)])
            (repo / mut.path).write_text(fixed, encoding="utf-8")
            result = sandbox.run(repo, task.test_command)
            row.update(ok=result.ok, restores_file=fixed == clean,
                       region=region.id, placed=how, exec_s=round(result.duration_s, 2),
                       detail="" if result.ok else result.tail(300))
        except Exception as exc:  # noqa: BLE001 - report, never abort the audit
            row.update(ok=False, restores_file=False, region="", exec_s=0.0,
                       detail=f"{type(exc).__name__}: {exc}")
        finally:
            shutil.rmtree(scratch, ignore_errors=True)
        rows.append(row)
        print(f"{task.task_id:<20} {'fixable' if row['ok'] else 'NOT FIXABLE':<12} "
              f"{row['region']}  {'' if row['ok'] else str(row['detail'])[:80]}",
              file=sys.stderr)
    return rows


# ------------------------------------------------------------------ summary

def _read_rows(out: Path) -> list[dict]:
    path = out / "results.jsonl"
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as fh:
        rows = {r["task_id"]: r for r in map(json.loads, filter(str.strip, fh))}
    return list(rows.values())


def summarize(out: Path) -> dict:
    results = _read_rows(out)
    n = len(results)
    if not n:
        return {"n": 0}

    by_repo: dict[str, list[dict]] = defaultdict(list)
    by_kind: dict[str, list[dict]] = defaultdict(list)
    for r in results:
        by_repo[r["repo"]].append(r)
        by_kind[r["kind"]].append(r)

    def count(rs: list[dict], key: str) -> int:
        return sum(bool(r.get(key)) for r in rs)

    def rate(rs: list[dict], key: str) -> float:
        return 100 * count(rs, key) / len(rs)

    def ci(key: str) -> list[float]:
        lo, hi = wilson(count(results, key), n)
        return [round(100 * lo, 1), round(100 * hi, 1)]

    located = [r for r in results if r.get("edited_bug_file")]
    in_region = [r for r in results if r.get("edited_bug_region")]
    lined = [r for r in results if r.get("edited_bug_lines") is not None]
    sized = [r["index_files"] for r in results if r.get("index_files", -1) > 0]
    max_turn = max((r["turns"] for r in results), default=0)
    inserted = [r["gold_inserted"][0] for r in results if r.get("gold_inserted")]
    return {
        "n": n,
        "edit_unit": sorted({str(r.get("edit_unit", "file")) for r in results}),
        "regions_mode": sorted({str(r.get("regions_mode", "retrieved")) for r in results}),
        # Oracle modes: share of tasks whose bug region retrieval missed on turn 1.
        "gold_inserted": (100 * sum(inserted) / len(inserted)) if inserted else None,
        "fixed": rate(results, "success"),
        "fixed_ci95": ci("success"),
        "retrieved": rate(results, "retrieved"),
        "located": rate(results, "edited_bug_file"),
        "located_ci95": ci("edited_bug_file"),
        "located_region": rate(results, "edited_bug_region"),
        "located_region_ci95": ci("edited_bug_region"),
        # Function unit only (None elsewhere): the replaced code spans the bug line.
        "located_lines": rate(lined, "edited_bug_lines") if lined else None,
        "located_lines_ci95": (ci("edited_bug_lines") if len(lined) == n else None),
        "fixed_given_located": (100 * count(located, "success") / len(located)
                                if located else 0.0),
        "fixed_given_region": (100 * count(in_region, "success") / len(in_region)
                               if in_region else 0.0),
        "turn1": 100 * sum(r["success_turn"] == 1 for r in results) / n,
        "by_turn": {t: 100 * sum(1 for r in results
                                 if r["success_turn"] and r["success_turn"] <= t) / n
                    for t in range(1, max_turn + 1)},
        "by_repo": {k: {"n": len(v), "retrieved": rate(v, "retrieved"),
                        "located": rate(v, "edited_bug_file"),
                        "located_region": rate(v, "edited_bug_region"),
                        "fixed": rate(v, "success")}
                    for k, v in sorted(by_repo.items())},
        "by_kind": {k: {"n": len(v), "fixed": rate(v, "success")}
                    for k, v in sorted(by_kind.items())},
        # Failing test names often name the function under test; split on it.
        "by_issue_naming": {
            label: {"n": len(v), "retrieved": rate(v, "retrieved"),
                    "fixed": rate(v, "success")}
            for label, v in (
                ("names the function",
                 [r for r in results if r.get("issue_names_symbol")]),
                ("does not", [r for r in results if not r.get("issue_names_symbol")]))
            if v},
        "errors": sum(1 for r in results if r.get("error")),
        "error_types": dict(Counter(str(r["error"]).split(":")[0]
                                    for r in results if r.get("error"))),
        "stages": dict(Counter(st for r in results for st in r["stages"])),
        "index_files": round(mean(sized), 1) if sized else None,
        # Distinct token counters seen. More than one means some runs silently
        # fell back to heuristic counts and are not comparable.
        "token_counters": sorted({str(r.get("token_counter", "?")) for r in results}),
        "wall_s": round(mean(r["wall_s"] for r in results), 1),
    }


def format_summary(s: dict) -> str:
    if not s.get("n"):
        return "no results"
    size = f"{s['index_files']:.0f}" if s.get("index_files") else "?"

    def ci(key: str) -> str:
        lo, hi = s.get(key) or (0.0, 0.0)
        return f"95% CI {lo:.1f}-{hi:.1f}"

    modes = s.get("regions_mode", ["retrieved"])
    offered = ("  bug offered on turn 1 (retrieval only) " if modes == ["retrieved"] else
               f"  bug offered on turn 1 ({'/'.join(modes)})".ljust(41))
    lines = [
        (f"Repository repair  n={s['n']}  errors={s['errors']}  "
         f"edit unit {'/'.join(s['edit_unit'])}  regions {'/'.join(modes)}  "
         f"mean repo size {size} files"),
        f"{offered}{s['retrieved']:.1f}%",
        *([f"  bug region added by the oracle, turn 1 {s['gold_inserted']:.1f}%"]
          if s.get("gold_inserted") is not None else []),
        (f"  edited the bug's region              {s['located_region']:.1f}%  "
         f"{ci('located_region_ci95')}"),
        *([(f"  edited the bug's function/lines      {s['located_lines']:.1f}%  "
            f"{ci('located_lines_ci95')}")] if s.get("located_lines") is not None else []),
        f"  edited the bug's file                {s['located']:.1f}%  {ci('located_ci95')}",
        f"  tests pass (fixed)                   {s['fixed']:.1f}%  {ci('fixed_ci95')}",
        f"  fixed given region edited            {s['fixed_given_region']:.1f}%",
        f"  fixed given file edited              {s['fixed_given_located']:.1f}%",
        f"  fixed on turn 1                      {s['turn1']:.1f}%",
        "  cumulative: " + "  ".join(f"≤{t}: {p:.1f}%" for t, p in s["by_turn"].items()),
        "  by repository:",
    ]
    lines += [f"    {k:<16} n={v['n']:>2}  retrieved {v['retrieved']:5.1f}%  "
              f"region {v['located_region']:5.1f}%  file {v['located']:5.1f}%  "
              f"fixed {v['fixed']:5.1f}%" for k, v in s["by_repo"].items()]
    lines.append("  by bug kind:")
    lines += [f"    {k:<12} n={v['n']:>2}  fixed {v['fixed']:5.1f}%"
              for k, v in s["by_kind"].items()]
    if s.get("by_issue_naming"):
        lines.append("  by whether the issue names the buggy function:")
        lines += [f"    {k:<20} n={v['n']:>2}  retrieved {v['retrieved']:5.1f}%  "
                  f"fixed {v['fixed']:5.1f}%" for k, v in s["by_issue_naming"].items()]
    lines.append(f"  attempt stages: {s['stages']}")
    if s["errors"]:
        lines.append(f"  errors by type: {s['error_types']}  (rerun the same command "
                     "to retry them)")
    lines.append(f"  token counters: {s['token_counters']}")
    lines.append(f"  mean wall time per task: {s['wall_s']:.0f}s")
    return "\n".join(lines)


def compare(a_dir: Path, b_dir: Path) -> str:
    """Paired comparison of two runs over the tasks both completed."""
    A = {r["task_id"]: r for r in _read_rows(a_dir)}
    B = {r["task_id"]: r for r in _read_rows(b_dir)}
    shared = sorted(set(A) & set(B))
    mismatched = [t for t in shared
                  if A[t].get("mutation_id", "") != B[t].get("mutation_id", "")]
    errored = [t for t in shared if A[t].get("error") or B[t].get("error")]
    common = [t for t in shared if t not in mismatched and t not in errored]
    if not common:
        return "no comparable tasks in common"
    lines = [f"Paired comparison  A={a_dir}  B={b_dir}  n={len(common)} common tasks"]
    if len(shared) < max(len(A), len(B)):
        lines.append(f"  ! only in A: {len(set(A) - set(B))}, only in B: {len(set(B) - set(A))}"
                     " -- finish both runs before reporting")
    if mismatched:
        lines.append(f"  ! {len(mismatched)} task ids name different bugs in A and B "
                     f"(different task sets?): excluded, e.g. {mismatched[:3]}")
    if errored:
        lines.append(f"  ! {len(errored)} tasks errored in at least one run: excluded "
                     f"({errored[:5]}); rerun those runs to retry them")
    keys = [("success", "fixed"), ("edited_bug_file", "located"),
            ("edited_bug_region", "located_region")]
    if all(A[t].get("edited_bug_lines") is not None and B[t].get("edited_bug_lines")
           is not None for t in common):
        keys.append(("edited_bug_lines", "located_lines"))
    for key, label in [*keys, ("retrieved", "retrieved")]:
        a = b = c = d = 0
        for t in common:
            x, y = bool(A[t].get(key)), bool(B[t].get(key))
            a += x and y
            b += x and not y
            c += y and not x
            d += not x and not y
        n = len(common)
        diff, lo, hi = paired_diff_ci(a, b, c, d)
        lines.append(
            f"  {label:<15} A {100 * (a + b) / n:5.1f}%  B {100 * (a + c) / n:5.1f}%  "
            f"diff {100 * diff:+5.1f} pts, 95% CI [{100 * lo:+.1f}, {100 * hi:+.1f}]  "
            f"discordant {b}/{c}  McNemar exact p = {mcnemar_exact(b, c):.3f}")
    mode_a = {str(A[t].get("regions_mode", "retrieved")) for t in common}
    mode_b = {str(B[t].get("regions_mode", "retrieved")) for t in common}
    if mode_a == mode_b:
        lines.append("  retrieved should be identical in A and B (turn 1 does not depend "
                     "on the model); any discordance means the arms saw different prompts.")
    else:
        lines.append(f"  region modes differ (A: {'/'.join(sorted(mode_a))}, B: "
                     f"{'/'.join(sorted(mode_b))}), so retrieved differs by design.")
    return "\n".join(lines)


# ------------------------------------------------------------------ CLI

def _sandbox(args: argparse.Namespace) -> Sandbox | None:
    if args.sandbox == "local":
        return LocalSandbox(timeout=args.timeout)
    docker = DockerSandbox(args.image, memory=args.memory, timeout=args.timeout)
    try:
        docker.check()
    except SandboxError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return None
    return docker


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="mambaagent-repofix",
                                description=__doc__.splitlines()[0])
    p.add_argument("--tasks", type=Path,
                   help="task manifest (JSONL); written by --build, read otherwise")
    p.add_argument("--out", type=Path, help="results directory (not needed for --build)")
    p.add_argument("--build", action="store_true", help="generate tasks, run no model")
    p.add_argument("--summary", action="store_true", help="print the summary of --out")
    p.add_argument("--compare", nargs=2, type=Path, metavar=("RUN_A", "RUN_B"),
                   help="paired comparison of two --out directories")
    p.add_argument("--localize-only", action="store_true",
                   help="retrieval dry run: what turn 1 offers, no model, no sandbox")
    p.add_argument("--oracle", action="store_true",
                   help="apply the ideal fix through the harness and run each suite")
    p.add_argument("--list", action="store_true",
                   help="print one line per task (to diff against eval/repofix/expected_*.txt)")
    p.add_argument("--limit", type=int, default=0, help="use only the first N tasks")
    p.add_argument("--per-repo-limit", type=int, default=0,
                   help="use only the first N tasks of each repository (pilots)")
    g = p.add_argument_group("task generation")
    g.add_argument("--repo", action="append", default=[], metavar="NAME=PATH[::CMD]",
                   help="repository to mutate (repeatable)")
    g.add_argument("--repos-file", type=Path, metavar="PATH",
                   help="file of NAME=PATH[::CMD] lines, one per repository, "
                        "as written by eval/repofix/setup.sh")
    g.add_argument("--per-repo", type=int, default=5, help="validated tasks per repository")
    g.add_argument("--candidates", type=int, default=15, help="mutations tried per repository")
    g.add_argument("--per-file", type=int, default=2,
                   help="candidates drawn from any one file; raise it for small repositories")
    g.add_argument("--kinds", default=",".join(KINDS))
    g.add_argument("--issue", choices=["traceback", "summary"], default="traceback",
                   help="summary removes file paths, so the bug must be found from behaviour")
    g.add_argument("--seed", type=int, default=0)
    g.add_argument("--exclude", type=Path, metavar="TASKS",
                   help="never reuse a mutation found in this manifest (pilot sets)")
    g.add_argument("--no-confirm", action="store_true",
                   help="skip the confirmation re-run of each kept mutation "
                        "(faster, but flaky suites can leak tasks into the set)")
    g = p.add_argument_group("model server")
    g.add_argument("--base-url")
    g.add_argument("--model")
    g.add_argument("--format", choices=sorted(FORMATS), default="chatml")
    g.add_argument("--tokenizer", default="server")
    g = p.add_argument_group("agent")
    g.add_argument("--edit-unit", choices=["function", "region", "file"], default="function",
                   help="function: write the corrected function, placed by content among "
                        "the retrieved spans shown (default); region: rewrite a numbered "
                        "span under EDIT [n]; file: whole files, as in HumanEvalFix (files "
                        "here are too long to rewrite whole)")
    g.add_argument("--budget", type=int, default=16384)
    g.add_argument("--max-new-tokens", type=int, default=2048)
    g.add_argument("--top-k", type=int, default=6,
                   help="region mode: editable library regions per turn (test chunks "
                        "met on the way are shown read-only, at most as many); "
                        "file mode: retrieved excerpts")
    g.add_argument("--editable", type=int, default=1, help="whole-file mode: files shown in full")
    g.add_argument("--retries", type=int, default=3)
    g.add_argument("--temperature", type=float, default=0.0)
    g.add_argument("--history", choices=["last", "full"], default="last")
    g.add_argument("--feedback", choices=["attempt", "error", "none"], default="attempt")
    g.add_argument("--retrieval", choices=["dense", "lexical", "hybrid"], default="hybrid")
    g.add_argument("--chunking", choices=PYTHON_CHUNKING, default="ast",
                   help="ablation, --localize-only: ast (default) indexes Python by "
                        "function and class; lines by fixed line windows")
    g.add_argument("--regions", choices=REGION_MODES, default="retrieved",
                   help="span units: retrieved (default) offers what retrieval finds; "
                        "gold-in guarantees the bug's region among the --top-k offered; "
                        "gold-only makes it the only editable region (oracle localization)")
    g.add_argument("--embedder", default="sentence-transformers/all-MiniLM-L6-v2")
    g = p.add_argument_group("sandbox")
    g.add_argument("--sandbox", choices=["docker", "local"], default="docker")
    g.add_argument("--image", default="mambaagent-repofix:latest")
    g.add_argument("--memory", default="2g")
    g.add_argument("--timeout", type=float, default=300.0)
    p.add_argument("--keep", action="store_true")
    p.add_argument("-v", "--verbose", action="count", default=0)
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.WARNING - 10 * min(args.verbose, 2),
                        format="%(levelname)s %(name)s: %(message)s")

    if args.compare:
        print(compare(*args.compare))
        return 0

    if args.summary:
        if not args.out:
            p.error("--summary needs --out")
        print(format_summary(summarize(args.out)))
        return 0

    if args.tasks is None:
        p.error("--tasks is required")

    if args.build:
        entries = list(args.repo)
        if args.repos_file:
            if not args.repos_file.exists():
                p.error(f"--repos-file not found: {args.repos_file} "
                        "(run eval/repofix/setup.sh first)")
            entries += [ln.strip() for ln in
                        args.repos_file.read_text(encoding="utf-8").splitlines()
                        if ln.strip() and not ln.lstrip().startswith("#")]
        if not entries:
            p.error("--build needs --repos-file or at least one --repo")
        exclude = ({(t.repo, t.mut.id) for t in load_tasks(args.exclude)}
                   if args.exclude else set())
        sandbox = _sandbox(args)
        if sandbox is None:
            return 2
        specs = [RepoSpec.parse(r) for r in entries]
        tasks = build_tasks(specs, sandbox, per_repo=args.per_repo,
                            candidates=args.candidates, per_file=args.per_file,
                            seed=args.seed,
                            kinds=tuple(args.kinds.split(",")), issue=args.issue,
                            confirm=not args.no_confirm, exclude=exclude)
        args.tasks.parent.mkdir(parents=True, exist_ok=True)
        with args.tasks.open("w", encoding="utf-8") as fh:
            for t in tasks:
                fh.write(json.dumps(asdict(t)) + "\n")
        print(f"\nwrote {len(tasks)} tasks to {args.tasks}", file=sys.stderr)
        return 0 if tasks else 1

    if not args.tasks.exists():
        p.error(f"--tasks not found: {args.tasks}")
    tasks = select_tasks(load_tasks(args.tasks), limit=args.limit,
                         per_repo_limit=args.per_repo_limit)
    if not tasks:
        print(f"error: {args.tasks} holds no tasks; run --build first", file=sys.stderr)
        return 2

    if args.list:
        print("\n".join(task_line(t) for t in tasks))
        return 0

    if args.oracle:
        sandbox = _sandbox(args)
        if sandbox is None:
            return 2
        if args.edit_unit not in SPAN_UNITS:
            p.error("--oracle checks a span unit; use --edit-unit function or region")
        rows = oracle(tasks, sandbox, unit=args.edit_unit)
        bad = [r for r in rows if not r["ok"]]
        print(f"\noracle: {len(rows) - len(bad)}/{len(rows)} tasks fixable through the "
              f"harness's edit path" + (f"; NOT fixable: {[r['task_id'] for r in bad]}"
                                        if bad else ""))
        if args.out:
            args.out.mkdir(parents=True, exist_ok=True)
            with (args.out / "oracle.jsonl").open("w", encoding="utf-8") as fh:
                for r in rows:
                    fh.write(json.dumps(r) + "\n")
        return 0 if not bad else 1

    if args.chunking != "ast" and not args.localize_only:
        p.error("--chunking lines is an indexing ablation; use it with --localize-only")
    if args.regions != "retrieved" and args.edit_unit not in SPAN_UNITS:
        p.error(f"--regions {args.regions} needs --edit-unit function or region")
    settings = Settings(
        base_url=args.base_url or "", model=args.model or "", fmt=args.format,
        tokenizer=None if args.tokenizer == "none" else args.tokenizer,
        budget=args.budget, history=args.history, feedback=args.feedback,
        retrieval=args.retrieval, embedder=args.embedder, keep=args.keep,
        regions=args.regions,
        config=AgentConfig(top_k=args.top_k, editable_files=args.editable,
                           max_retries=args.retries, max_new_tokens=args.max_new_tokens,
                           temperature=args.temperature, edit_unit=args.edit_unit),
    )

    if settings.tokenizer and not (args.localize_only and args.tokenizer == "server"
                                   and not args.base_url):
        probe = make_counter(settings.tokenizer, base_url=settings.base_url,
                             model=settings.model)
        if probe.name.startswith("heuristic"):
            print(f"error: tokenizer {settings.tokenizer!r} could not be loaded (see the "
                  "warning above). Token counts would silently become estimates and the "
                  "arms would not be comparable. Fix it, or pass --tokenizer none "
                  "knowingly.", file=sys.stderr)
            return 2

    if args.localize_only:
        if args.edit_unit not in SPAN_UNITS:
            p.error("--localize-only reports region localization; use --edit-unit "
                    "function or region")
        if args.tokenizer == "server" and not args.base_url:
            settings.tokenizer = None  # no server to ask: estimate, it only sizes prompts
        out = args.out or Path("runs/localize")
        summary = localize(tasks, settings, make_embedder(args.embedder), out,
                           chunking=ChunkConfig(python=args.chunking))
        print(format_localize(summary))
        return 0

    if not (args.out and args.base_url and args.model):
        p.error("evaluation needs --out, --base-url and --model")
    sandbox = _sandbox(args)
    if sandbox is None:
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "config.json").write_text(
        json.dumps({k: str(v) for k, v in vars(args).items()}, indent=1))
    try:
        evaluate(tasks, settings, args.out, sandbox=sandbox,
                 embedder=make_embedder(args.embedder))
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except (LLMError, requests.RequestException) as exc:
        print(f"\nerror: the model server stopped answering: {exc}\n"
              "Completed tasks are saved. Restore the server or tunnel and rerun the "
              "same command: it resumes where it stopped.", file=sys.stderr)
        return 3
    summary = summarize(args.out)
    (args.out / "summary.json").write_text(json.dumps(summary, indent=1))
    print(format_summary(summary))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
