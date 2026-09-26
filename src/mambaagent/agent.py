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
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .edits import (
    EditError,
    FileEdit,
    apply_edits,
    check_elision,
    is_test_path,
    parse_edits,
    revert,
    unified_diff,
)
from .index import RepoIndex
from .llm import LLMClient
from .packing import Feedback, PromptPacker
from .retrieval import Hit, Retriever
from .sandbox import Sandbox

log = logging.getLogger(__name__)
_TRACE_LOCK = threading.Lock()  # evaluation runs several agents in parallel

# Only caches and VCS metadata; build/ or target/ may be needed by the tests.
COPY_IGNORE = (".git", ".hg", ".svn", "__pycache__", ".pytest_cache", ".mypy_cache",
               ".ruff_cache", ".tox", ".venv", "venv", ".mambaagent")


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


class Agent:
    def __init__(self, *, index: RepoIndex, retriever: Retriever, packer: PromptPacker,
                 llm: LLMClient, sandbox: Sandbox, config: AgentConfig | None = None,
                 test_command: str | None = None, targets: list[str] | None = None,
                 trace_path: Path | None = None, trace_tags: dict | None = None,
                 on_attempt: Callable[[Attempt], None] | None = None) -> None:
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
        query = task if not history else f"{task}\n{history[-1].summary}"
        hits = self.retriever.search(query, cfg.top_k + cfg.editable_files)
        editable_paths = self._editable(hits)
        editable = {p: t for p in editable_paths if (t := self.index.file_text(p)) is not None}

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
        allowed = ", ".join(packed.editable) or "a new file"

        def record(ok: bool, stage: str, summary: str, *, exec_s: float = 0.0,
                   exit_code: int | None = None, edited: list[str] | None = None,
                   dropped: list[str] | None = None) -> Attempt:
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
            )

        def rejected(stage: str, msg: str, dropped: list[str] | None = None):
            if completion.finish_reason == "length":
                msg += " (generation hit the max_new_tokens limit)"
            full = f"{repeat_note}{msg}\nWrite your fix as `FILE: {packed.editable[0]}`." \
                if packed.editable else repeat_note + msg
            return (record(False, stage, msg, dropped=dropped), [],
                    Feedback(turn, completion.text, full, msg), applied)

        fallback = packed.editable[0] if len(packed.editable) == 1 else None
        try:
            edits = parse_edits(completion.text, fallback_path=fallback)
        except EditError as exc:
            return rejected("parse", str(exc))

        edits, dropped = self._filter(self._remap(edits, packed.editable), set(packed.editable))
        if not edits:
            reasons = "; ".join(dropped)
            return rejected("validate", f"no usable edits ({reasons}). "
                                        f"The only file you may change is {allowed}.", dropped)

        revert(workdir, self.index.root, applied)
        touched = apply_edits(workdir, edits)

        command = self.test_command or default_check(edits)
        if command is None:
            return (record(True, "applied", "applied (no test command)",
                           edited=touched, dropped=dropped), edits, None, touched)

        result = self.sandbox.run(workdir, command)
        # Scratch paths are random; scrub them so prompts are reproducible across runs.
        output = result.tail(cfg.feedback_chars).replace(f"{workdir}/", "").replace(
            str(workdir), ".")
        summary = "passed" if result.ok else summarize_failure(output)
        if dropped:
            summary += f" [ignored: {'; '.join(dropped)}]"
            output = (f"Ignored edits: {'; '.join(dropped)}. "
                      f"Only {allowed} may be changed.\n\n{output}")
        attempt = record(result.ok, "exec", summary, exec_s=result.duration_s,
                         exit_code=result.exit_code, edited=touched, dropped=dropped)
        feedback = Feedback(turn, completion.text, repeat_note + output, summary)
        return attempt, edits, feedback, touched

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
