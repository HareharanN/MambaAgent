"""The agent loop (paper Fig. 1, stages 3-7).

Each turn: retrieve context for the task (plus the last failure), pack a
budgeted prompt, generate, parse the edits, filter out any the agent must not
apply, apply the rest to a scratch copy of the repository, and run the test
command in the sandbox. A failure becomes feedback for the next turn, up to
``max_retries`` retries.

Every attempt starts from the original repository state. Failed edits are
reverted rather than accumulated, so turn N is "the original code plus
everything the model has been told", never "whatever turn N-1 broke".

Illegal edits (to test files, or to files the model never saw in full) are
dropped rather than failing the whole response: the tests still run against
the original test files, so dropping them cannot let a wrong fix pass, and a
correct fix elsewhere in the same response is not wasted.

At temperature 0 a model that ignores feedback repeats itself exactly, which
burns retries on identical outputs. When a response repeats an earlier one,
the next turn's temperature is raised. Each turn also gets its own seed
(``seed + turn - 1``): a fixed seed would make every turn draw the same random
numbers, so even at higher temperature the model tends to resample the same
tokens. The first real run showed exactly that, repeating at temperature 0.8.
Runs remain fully reproducible.

Edits come in one of three units (``AgentConfig.edit_unit``). ``file``: the
model rewrites whole files, as in the function-level runs. ``region``: the
editable set is the retrieved spans of non-test code, numbered, and the model
rewrites one span, which is spliced back by line range. ``function``: the same
numbered spans are shown, and the model writes the corrected function, which
is placed by its name (or, for part of a long function, by the lines it
matches) -- see ``placement``. Repository-level repair needs one of the last
two: a buggy file can be 5,000 lines, which fits neither the prompt nor the
generation limit when it has to be rewritten whole.

The original repository is never modified; ``AgentResult`` carries the diff.
Each turn is appended to a JSONL trace with token counts, timings and the raw
response, which is the data for the multi-turn cost analysis (RQ5).
"""

from __future__ import annotations

import json
import logging
import math
import re
import shlex
import shutil
import tempfile
import threading
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path

from .edits import (
    EditError,
    FileEdit,
    Region,
    apply_edits,
    check_elision,
    elides,
    is_support_path,
    is_test_path,
    parse_edits,
    parse_region_edits,
    region_text,
    reindent,
    revert,
    rewrite_problem,
    splice,
    unified_diff,
)
from .index import RepoIndex
from .llm import LLMClient
from .packing import Feedback, PromptPacker
from .placement import apply_placements, place_code
from .retrieval import Hit, Retriever
from .sandbox import Sandbox

log = logging.getLogger(__name__)
_TRACE_LOCK = threading.Lock()  # evaluation runs several agents in parallel

# Only caches and VCS metadata; build/ or target/ may be needed by the tests.
COPY_IGNORE = (".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
               ".ruff_cache", ".tox", ".venv", "venv", ".mambaagent")


EditUnit = str  # "file" | "region" | "function"
SPAN_UNITS = ("region", "function")  # units that show retrieved spans, not files

# Span units: called each turn with the planned (shown hits, regions) and the
# regions carried from earlier turns; returns the (hits, regions) to pack. The
# repository-repair harness uses it for its oracle-localization conditions.
RegionPolicy = Callable[[list[Hit], list[Region], list[Region]],
                        tuple[list[Hit], list[Region]]]


@dataclass
class AgentConfig:
    top_k: int = 4
    editable_files: int = 1
    max_retries: int = 3
    max_new_tokens: int = 2048
    temperature: float = 0.0
    temperature_step: float = 0.4   # added when a response repeats an earlier one
    max_temperature: float = 1.0
    seed: int = 0                   # turn t uses seed + t - 1
    feedback_chars: int = 6000
    # "file": rewrite whole files (function-level repair, the published runs);
    #   top_k counts retrieved excerpts, test or not.
    # "region": rewrite retrieved spans, needed when files exceed the budget;
    #   top_k counts editable regions of library code (see plan_regions).
    # "function": the same spans are shown; the model writes the corrected
    #   function and it is placed by content (see placement).
    edit_unit: EditUnit = "file"
    search_depth: int = 50          # span units: ranked hits scanned for top_k regions


@dataclass
class Attempt:
    turn: int
    ok: bool
    stage: str  # "parse" | "validate" | "exec" | "applied"
    summary: str
    prompt_tokens: int
    prompt_tokens_local: int
    completion_tokens: int
    gen_latency_s: float
    rtt_s: float
    exec_s: float
    exit_code: int | None
    finish_reason: str
    temperature: float
    seed: int
    repeated: bool
    history_full: int
    editable: list[str]
    excerpts: list[str]
    edited: list[str]
    dropped: list[str] = field(default_factory=list)
    sections: dict[str, int] = field(default_factory=dict)
    response: str = ""
    regions: list[str] = field(default_factory=list)         # region ids offered
    edited_regions: list[str] = field(default_factory=list)  # region ids applied
    edited_spans: list[str] = field(default_factory=list)    # function unit: lines replaced


@dataclass
class AgentResult:
    success: bool
    attempts: list[Attempt]
    edits: list[FileEdit]
    diff: str
    workdir: Path


_FAILURE_PATTERNS = [
    re.compile(r"\b\w*(?:Error|Exception)\b:.*"),        # "AssertionError: 2 != 3"
    re.compile(r"^E\s+.+"),                              # pytest assertion detail
    re.compile(r"\b(?:FAIL|FAILED|ERROR)\b.*"),
    re.compile(r"error:.*", re.IGNORECASE),              # compilers
]


def summarize_failure(output: str) -> str:
    """One line that says what went wrong, preferring the most specific signal."""
    lines = [ln.strip() for ln in output.splitlines() if ln.strip()]
    for pattern in _FAILURE_PATTERNS:
        for ln in reversed(lines):
            m = pattern.search(ln)
            if m:
                return m.group(0)[:240]
    return lines[-1][:240] if lines else "no output"


def default_check(edits: list[FileEdit]) -> str | None:
    """Without a test command, at least byte-compile edited Python files."""
    py = [e.path for e in edits if e.path.endswith(".py")]
    if not py:
        return None
    return "python -m py_compile " + " ".join(shlex.quote(p) for p in py)


def _fingerprint(text: str) -> str:
    return " ".join(text.split())


def _trim(start: int, end: int, taken: list[tuple[int, int]]) -> tuple[int, int] | None:
    """Cut the lines already claimed by other regions off a span's ends.

    Returns None when nothing is left, or when a claimed span sits strictly
    inside this one (it cannot be cut off an end; the chunker never nests
    spans, so this is only a guard).
    """
    changed = True
    while changed and start <= end:
        changed = False
        for s, e in taken:
            if end < s or start > e:
                continue
            if (s <= start and end <= e) or (start < s and e < end):
                return None
            if start < s:
                end = s - 1
            else:
                start = e + 1
            changed = True
    return (start, end) if start <= end else None


def plan_regions(hits: list[Hit], index: RepoIndex, k: int,
                 pinned: list[Region] | None = None) -> tuple[list[Hit], list[Region]]:
    """Walk down the ranking until ``k`` editable regions of library code are found.

    ``k`` counts regions the model may change, not hits: test chunks are never
    editable, so letting them use up ``k`` would leave a bug in a package with
    well-named tests nothing to be found in. Test chunks met on the way are
    still shown, read-only, at most ``k`` of them -- the failing test is often
    the best description of the expected behaviour.

    Documentation and packaging scripts (``docs/``, ``setup.py``) are skipped
    altogether: they are not code under test.

    ``pinned`` regions -- those the agent edited on earlier turns -- come first,
    stay on offer whatever retrieval now returns, and do not count against
    ``k``; retrieved spans are trimmed around them.

    Returns the hits to show, in rank order, and the regions.
    """
    pinned = list(pinned or [])
    shown: list[Hit] = []
    library: list[Hit] = []
    regions: list[Region] = list(pinned)
    tests = 0
    for h in hits:
        if len(regions) - len(pinned) >= k:
            break
        if is_support_path(h.chunk.path):
            continue
        if is_test_path(h.chunk.path):
            if tests < k:
                shown.append(h)
                tests += 1
            continue
        library.append(h)
        grown = select_regions(library, index, pinned=pinned)
        if len(grown) > len(regions):
            shown.append(h)
        regions = grown
    return shown, regions[:len(pinned) + k]


def select_regions(hits: list[Hit], index: RepoIndex, max_regions: int = 0,
                   pinned: list[Region] | None = None) -> list[Region]:
    """Editable regions for one turn: retrieved spans of non-test code.

    Test chunks stay visible as read-only excerpts, for the same reason test
    files are never editable. The chunker's windows share a few lines with
    their neighbours; the shared lines stay with the higher-ranked region and
    are cut from the other, rather than dropping it, since the lower-ranked
    window may be the one that holds the bug. A region's text is re-read from
    the file so a splice can never disagree with what the model was shown.
    """
    out: list[Region] = list(pinned or [])
    for h in hits:
        c = h.chunk
        if is_test_path(c.path):
            continue
        span = _trim(c.start_line, c.end_line,
                     [(r.start, r.end) for r in out if r.path == c.path])
        source = index.file_text(c.path)
        if span is None or source is None:
            continue
        region = make_region(len(out) + 1, c.path, span[0], span[1], source)
        if region is None:
            continue
        out.append(region)
        if max_regions and len(out) >= max_regions:
            break
    return out


def make_region(rid: int, path: str, start: int, end: int, source: str) -> Region | None:
    """A region over ``start``..``end`` with blank lines trimmed off both edges.

    A trailing blank line cannot be shown: a fenced block absorbs the final
    newline, so the model would never see it and its rewrite would silently
    delete it. Starting and ending on code keeps what is shown and what is
    spliced identical. None if nothing but blank lines remains.
    """
    lines = source.splitlines()
    while start <= end and not lines[start - 1].strip():
        start += 1
    while end >= start and not lines[end - 1].strip():
        end -= 1
    if start > end:
        return None
    return Region(rid, path, start, end, region_text(source, start, end))


class Agent:
    def __init__(self, *, index: RepoIndex, retriever: Retriever, packer: PromptPacker,
                 llm: LLMClient, sandbox: Sandbox, config: AgentConfig | None = None,
                 test_command: str | None = None, targets: list[str] | None = None,
                 trace_path: Path | None = None, trace_tags: dict | None = None,
                 on_attempt: Callable[[Attempt], None] | None = None,
                 feedback_filter: Callable[[str], str] | None = None,
                 region_policy: RegionPolicy | None = None) -> None:
        self.index = index
        self.retriever = retriever
        self.packer = packer
        self.llm = llm
        self.sandbox = sandbox
        self.config = config or AgentConfig()
        self.test_command = test_command
        self.targets = list(targets or [])
        self.trace_path = trace_path
        self.trace_tags = dict(trace_tags or {})
        self.on_attempt = on_attempt
        # Applied to test output before it reaches the prompt. Repository-level
        # repair uses it to keep file paths and source out of the feedback, so
        # a failing retry cannot hand the agent the bug's location.
        self.feedback_filter = feedback_filter
        # Span units only: may change what retrieval planned before packing
        # (oracle conditions guarantee or isolate the bug's region).
        self.region_policy = region_policy

    # ---------------------------------------------------------------- public

    def run(self, task: str) -> AgentResult:
        cfg = self.config
        workdir = Path(tempfile.mkdtemp(prefix="mambaagent-"))
        shutil.copytree(self.index.root, workdir, dirs_exist_ok=True,
                        ignore=shutil.ignore_patterns(*COPY_IGNORE))
        log.info("scratch copy at %s", workdir)

        history: list[Feedback] = []
        attempts: list[Attempt] = []
        applied: list[str] = []
        final: list[FileEdit] = []
        seen: set[str] = set()
        temperature = cfg.temperature
        # Region mode: a region keeps the number it was first shown under for
        # the whole task, and regions the agent has edited stay on offer. The
        # previous answer is replayed in the retry prompt, so a number must
        # mean the same code on every turn.
        self._numbers: dict[str, int] = {}
        self._carried: list[Region] = []

        for turn in range(1, cfg.max_retries + 2):
            attempt, edits, feedback, applied = self._turn(
                turn, task, workdir, history, applied, temperature, seen)
            attempts.append(attempt)
            self._trace(task, attempt)
            if self.on_attempt:
                self.on_attempt(attempt)
            if attempt.ok:
                final = edits
                break
            history.append(feedback)
            if attempt.repeated:
                temperature = min(cfg.max_temperature, temperature + cfg.temperature_step)

        originals = {e.path: self.index.file_text(e.path) for e in final}
        return AgentResult(bool(final), attempts, final, unified_diff(originals, final), workdir)

    # ---------------------------------------------------------------- turn

    def _editable(self, hits: list[Hit]) -> list[str]:
        """Explicit targets, else the top retrieved non-test files.

        Test files stay visible as read-only excerpts but are not offered for
        editing: an agent that rewrites the test it is judged by has not fixed
        anything, and would inflate the success rate.
        """
        if self.targets:
            return self.targets
        ordered = list(dict.fromkeys(h.chunk.path for h in hits))
        code = [p for p in ordered if not is_test_path(p)]
        return (code or ordered)[: self.config.editable_files]

    def _turn(self, turn: int, task: str, workdir: Path, history: list[Feedback],
              applied: list[str], temperature: float, seen: set[str]):
        cfg = self.config
        by_region = cfg.edit_unit in SPAN_UNITS
        by_function = cfg.edit_unit == "function"
        query = task if not history else f"{task}\n{history[-1].summary}"
        if by_region:
            ranked = self.retriever.search(query, cfg.search_depth)
            if self.targets:
                ranked = [h for h in ranked if h.chunk.path in self.targets
                          or is_test_path(h.chunk.path)]
            hits, planned = plan_regions(ranked, self.index, cfg.top_k, pinned=self._carried)
            if self.region_policy is not None:
                hits, planned = self.region_policy(hits, planned, list(self._carried))
            regions = [replace(r, rid=self._numbers.setdefault(r.id, len(self._numbers) + 1))
                       for r in planned]
            packed = self.packer.pack(task, hits, {}, history, regions=regions,
                                      unit=cfg.edit_unit)
        else:
            hits = self.retriever.search(query, cfg.top_k + cfg.editable_files)
            editable_paths = self._editable(hits)
            editable = {p: t for p in editable_paths
                        if (t := self.index.file_text(p)) is not None}
            packed = self.packer.pack(task, hits, editable, history)

        rtt = self.llm.ping()
        seed = cfg.seed + turn - 1
        completion = self.llm.generate(packed.system, packed.user,
                                       max_tokens=cfg.max_new_tokens,
                                       temperature=temperature, seed=seed)

        fp = _fingerprint(completion.text)
        repeated = fp in seen
        seen.add(fp)
        repeat_note = ("Your response was identical to an earlier attempt. "
                       "Try a different approach.\n\n" if repeated else "")
        if by_region:
            allowed = ", ".join(f"[{r.rid}]" for r in packed.regions) or "none"
        else:
            allowed = ", ".join(packed.editable) or "a new file"

        def record(ok: bool, stage: str, summary: str, *, exec_s: float = 0.0,
                   exit_code: int | None = None, edited: list[str] | None = None,
                   dropped: list[str] | None = None,
                   edited_regions: list[str] | None = None,
                   edited_spans: list[str] | None = None) -> Attempt:
            return Attempt(
                turn=turn, ok=ok, stage=stage, summary=summary,
                prompt_tokens=completion.prompt_tokens, prompt_tokens_local=packed.tokens,
                completion_tokens=completion.completion_tokens,
                gen_latency_s=round(completion.latency_s, 4),
                rtt_s=round(rtt, 4) if not math.isnan(rtt) else -1.0,
                exec_s=round(exec_s, 4), exit_code=exit_code,
                finish_reason=completion.finish_reason, temperature=temperature,
                seed=seed, repeated=repeated, history_full=packed.history_full,
                editable=packed.editable, excerpts=packed.excerpts,
                edited=edited or [], dropped=dropped or [], sections=packed.sections,
                response=completion.text,
                regions=[r.id for r in packed.regions],
                edited_regions=edited_regions or [],
                edited_spans=edited_spans or [],
            )

        def rejected(stage: str, msg: str, dropped: list[str] | None = None):
            if completion.finish_reason == "length":
                msg += " (generation hit the max_new_tokens limit)"
            if by_function:
                full = (f"{repeat_note}{msg}\nReply with the complete corrected function in "
                        "one code block." if packed.regions else repeat_note + msg)
            elif by_region:
                full = (f"{repeat_note}{msg}\nWrite each change as `EDIT [n]` followed by the "
                        f"complete new text of region [n]; the regions are {allowed}."
                        if packed.regions else repeat_note + msg)
            else:
                full = f"{repeat_note}{msg}\nWrite your fix as `FILE: {packed.editable[0]}`." \
                    if packed.editable else repeat_note + msg
            return (record(False, stage, msg, dropped=dropped), [],
                    Feedback(turn, completion.text, full, msg), applied)

        edited_regions: list[str] = []
        edited_spans: list[str] = []
        used: list[Region] = []
        if by_function:
            try:
                edits, dropped, used, edited_spans = self._function_edits(
                    completion.text, packed.regions)
            except EditError as exc:
                return rejected("parse", str(exc))
            edited_regions = [r.id for r in used]
            if not edits:
                reasons = "; ".join(dropped)
                return rejected("validate", f"no usable edits ({reasons}). "
                                            f"The code you may change is in regions {allowed}.",
                                dropped)
        elif by_region:
            try:
                region_edits = parse_region_edits(completion.text,
                                                  single=len(packed.regions) == 1)
            except EditError as exc:
                return rejected("parse", str(exc))
            edits, dropped, used = self._region_edits(region_edits, packed.regions)
            edited_regions = [r.id for r in used]
            if not edits:
                reasons = "; ".join(dropped)
                return rejected("validate", f"no usable edits ({reasons}). "
                                            f"The regions you may change are {allowed}.",
                                dropped)
        else:
            fallback = packed.editable[0] if len(packed.editable) == 1 else None
            try:
                edits = parse_edits(completion.text, fallback_path=fallback)
            except EditError as exc:
                return rejected("parse", str(exc))

            edits, dropped = self._filter(self._remap(edits, packed.editable),
                                          set(packed.editable))
            if not edits:
                reasons = "; ".join(dropped)
                return rejected("validate", f"no usable edits ({reasons}). "
                                            f"The only file you may change is {allowed}.",
                                dropped)

        revert(workdir, self.index.root, applied)
        touched = apply_edits(workdir, edits)
        if by_region:
            self._carried += [r for r in used if r.id not in {c.id for c in self._carried}]

        command = self.test_command or default_check(edits)
        if command is None:
            return (record(True, "applied", "applied (no test command)",
                           edited=touched, dropped=dropped, edited_regions=edited_regions,
                           edited_spans=edited_spans),
                    edits, None, touched)

        result = self.sandbox.run(workdir, command)
        # Scratch paths are random; scrub them so prompts are reproducible across runs.
        output = result.tail(cfg.feedback_chars).replace(f"{workdir}/", "").replace(
            str(workdir), ".")
        if self.feedback_filter is not None:
            output = self.feedback_filter(output)
        summary = "passed" if result.ok else summarize_failure(output)
        if dropped:
            summary += f" [ignored: {'; '.join(dropped)}]"
            output = (f"Ignored edits: {'; '.join(dropped)}. "
                      f"Only {allowed} may be changed.\n\n{output}")
        attempt = record(result.ok, "exec", summary, exec_s=result.duration_s,
                         exit_code=result.exit_code, edited=touched, dropped=dropped,
                         edited_regions=edited_regions, edited_spans=edited_spans)
        feedback = Feedback(turn, completion.text, repeat_note + output, summary)
        return attempt, edits, feedback, touched

    # ---------------------------------------------------------------- regions

    def _function_edits(self, text: str, regions: list[Region]
                        ) -> tuple[list[FileEdit], list[str], list[Region], list[str]]:
        """Place the reply's code among the regions; whole-file edits for the sandbox.

        Returns (file edits, reasons for dropped code, regions touched, spans
        replaced). Raises ``EditError`` when the reply holds no code block.
        """
        sources = {p: t for p in dict.fromkeys(r.path for r in regions)
                   if (t := self.index.file_text(p)) is not None}
        placements, dropped = place_code(text, regions, sources)
        edits: list[FileEdit] = []
        kept = []
        for path in dict.fromkeys(pl.path for pl in placements):
            mine = [pl for pl in placements if pl.path == path]
            try:
                edits.append(FileEdit(path, apply_placements(sources[path], mine)))
            except EditError as exc:
                dropped.append(str(exc))
                continue
            kept += mine
        used = [r for r in regions
                if any(pl.path == r.path and not (pl.end < r.start or pl.start > r.end)
                       for pl in kept)]
        return edits, dropped, used, [pl.span for pl in kept]

    def _region_edits(self, region_edits, regions: list[Region]
                      ) -> tuple[list[FileEdit], list[str], list[Region]]:
        """Turn ``EDIT [n]`` blocks into whole-file edits by splicing.

        Returns (file edits, reasons for dropped blocks, regions changed).
        A block for a region that was not offered is dropped rather than
        failing the response, exactly as an edit to an unshown file is. A block
        that leaves its region unchanged is dropped too: rewriting a region
        as-is is not an edit, and must not count as having found the bug.
        """
        by_id = {r.rid: r for r in regions}
        changes: dict[str, list[tuple[Region, str]]] = {}
        dropped: list[str] = []
        for e in region_edits:
            region = by_id.get(e.rid)
            if region is None:
                dropped.append(f"region [{e.rid}] was not offered")
                continue
            if elides(e.content, region.text):
                dropped.append(f"region [{e.rid}] elides code with a placeholder")
                continue
            if reindent(region.text, e.content).rstrip("\n") == region.text:
                dropped.append(f"region [{e.rid}] is unchanged")
                continue
            problem = rewrite_problem(e.rid, region.text, e.content)
            if problem:
                dropped.append(problem)
                continue
            changes.setdefault(region.path, []).append((region, e.content))

        edits: list[FileEdit] = []
        used: list[Region] = []
        for path, pairs in changes.items():
            source = self.index.file_text(path)
            if source is None:
                dropped.append(f"{path} is no longer readable")
                continue
            try:
                edits.append(FileEdit(path, splice(source, pairs)))
            except EditError as exc:
                dropped.append(str(exc))
                continue
            used += [r for r, _ in pairs]
        return edits, dropped, used

    # ---------------------------------------------------------------- checks

    def _remap(self, edits: list[FileEdit], editable: list[str]) -> list[FileEdit]:
        """Repair paths that name an editable file with a missing or extra prefix.

        Small models often write ``FILE: login.py`` for ``auth/login.py``; taken
        literally that creates a new file and leaves the bug in place.
        """
        out = []
        for e in edits:
            if e.path in editable or (self.index.root / e.path).exists():
                out.append(e)
                continue
            matches = [p for p in editable
                       if p.endswith("/" + e.path) or e.path.endswith("/" + p)]
            if len(matches) == 1:
                log.info("remapped %s -> %s", e.path, matches[0])
                out.append(FileEdit(matches[0], e.content))
            else:
                out.append(e)
        return out

    def _filter(self, edits: list[FileEdit],
                editable: set[str]) -> tuple[list[FileEdit], list[str]]:
        """Split edits into those safe to apply and reasons for the rest."""
        kept: list[FileEdit] = []
        dropped: list[str] = []
        for e in edits:
            exists = (self.index.root / e.path).is_file()
            if exists and is_test_path(e.path) and e.path not in self.targets:
                dropped.append(f"{e.path} is a read-only test file")
                continue
            if exists and e.path not in editable:
                dropped.append(f"{e.path} was not shown in full")
                continue
            try:
                check_elision(e, self.index.file_text(e.path))
            except EditError:
                dropped.append(f"{e.path} elides code with a placeholder")
                continue
            kept.append(e)
        return kept, dropped

    def _trace(self, task: str, attempt: Attempt) -> None:
        if not self.trace_path:
            return
        row = {"ts": time.time(), "task": task, "model": self.llm.model,
               "format": self.llm.fmt.name, **self.trace_tags, **asdict(attempt)}
        line = json.dumps(row) + "\n"
        with _TRACE_LOCK:
            self.trace_path.parent.mkdir(parents=True, exist_ok=True)
            with self.trace_path.open("a", encoding="utf-8") as fh:
                fh.write(line)
