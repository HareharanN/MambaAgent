"""Parse, validate, apply and diff edits from model output.

Two edit units share one pipeline:

``file``
    The model rewrites a whole file (``FILE: path`` + fenced block). Used for
    function-level repair, where every file is a few dozen lines.

``region``
    The model rewrites one numbered region it was shown (``EDIT [n]`` + fenced
    block); the region is spliced back into its file by line range. Used for
    repository-level repair, where the file holding a bug can run to thousands
    of lines: rewriting it whole cannot fit the prompt or the generation limit,
    so a whole-file agent would fail those tasks by construction.

Both are "rewrite the complete unit you were shown" rather than diffs, because
small models produce malformed patches far more often than they misplace a
file. Region edits are converted to whole-file edits before they are applied,
so the sandbox, revert and diff code is shared. The parsers are tolerant of
cosmetic variation (``### FILE:``, ``**EDIT [2]**``, backticked paths) but
strict about structure, and every failure message is written to be fed
straight back to the model.
"""

from __future__ import annotations

import difflib
import re
import shutil
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path, PurePosixPath

_HEADER = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*FILE\s*:\s*(?:\*\*)?\s*`?(?P<path>[^`*\s]+)`?\s*(?:\*\*)?\s*$",
    re.IGNORECASE,
)
_FENCE = re.compile(r"^\s*(?P<fence>`{3,}|~{3,})[\w+#.-]*\s*$")
_ELISION = re.compile(
    r"(?:rest|remainder) of (?:the )?(?:code|file|class|implementation|methods?)"
    r"|(?:existing|unchanged|remaining) (?:code|methods?|implementation)"
    r"|^\s*(?:#|//)\s*\.\.\.\s*$",
    re.IGNORECASE | re.MULTILINE,
)


_TEST_PATH = re.compile(
    r"(?:^|/)(?:tests?|__tests__|spec)/"      # tests/, test/, __tests__/, spec/
    r"|(?:^|/)src/test/"                       # Maven/Gradle layout
    r"|(?:^|/)test_[^/]+$|_test\.\w+$"         # test_x.py, x_test.go
    r"|[A-Za-z0-9]Tests?\.\w+$"                # FooTest.java, FooTests.cs
    r"|\.(?:test|spec)\.\w+$"                  # foo.test.ts
    r"|(?:^|/)conftest\.py$"                   # pytest configuration: can skip tests
)


def is_test_path(path: str) -> bool:
    """Heuristic: does this path hold tests rather than code under test?"""
    return bool(_TEST_PATH.search(path))


_SUPPORT_PATH = re.compile(r"(?:^|/)docs?/|(?:^|/)setup\.py$")


def is_support_path(path: str) -> bool:
    """Documentation and packaging scripts: never where the code under test lives.

    Region mode offers neither as a place to fix a bug. In the dry run on the
    real task set, ``docs/conf.py`` alone took 3.5 of inflection's 6 editable
    slots per task, because a Sphinx config names the project in every line.
    """
    return bool(_SUPPORT_PATH.search(path))


class EditError(ValueError):
    """The model's response cannot be applied. The message is model-facing."""


@dataclass(frozen=True)
class FileEdit:
    path: str     # repository-relative, POSIX
    content: str


def normalize_path(raw: str) -> str:
    p = raw.strip().strip("'\"").replace("\\", "/")
    while p.startswith("./"):
        p = p[2:]
    pure = PurePosixPath(p)
    if not p or pure.is_absolute() or re.match(r"^[A-Za-z]:", p) or ".." in pure.parts:
        raise EditError(f"invalid path {raw!r}: use a path relative to the repository root")
    return pure.as_posix()


def _closes(line: str, fence: str) -> bool:
    s = line.strip()
    return len(s) >= len(fence) and set(s) == {fence[0]}


def _fenced_blocks(lines: list[str]) -> list[str]:
    blocks, i = [], 0
    while i < len(lines):
        m = _FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, j = m["fence"], i + 1
        while j < len(lines) and not _closes(lines[j], fence):
            j += 1
        blocks.append("\n".join(lines[i + 1:j]) + "\n")
        i = j + 1
    return blocks


def code_blocks(text: str) -> tuple[list[str], bool]:
    """Closed fenced blocks, and whether a final block was left open.

    An open final block means the generation limit cut the reply off; the
    closed blocks before it are complete and usable.
    """
    lines = text.splitlines()
    blocks: list[str] = []
    i = 0
    while i < len(lines):
        m = _FENCE.match(lines[i])
        if not m:
            i += 1
            continue
        fence, j = m["fence"], i + 1
        while j < len(lines) and not _closes(lines[j], fence):
            j += 1
        if j == len(lines):
            return blocks, True
        blocks.append("\n".join(lines[i + 1:j]) + "\n")
        i = j + 1
    return blocks, False


def parse_edits(text: str, fallback_path: str | None = None) -> list[FileEdit]:
    """Extract FILE blocks. Later blocks for the same path replace earlier ones.

    ``fallback_path`` handles a model that ignores the format but emits exactly
    one code block while exactly one file was editable.
    """
    lines = text.splitlines()
    edits: dict[str, str] = {}
    i = 0
    while i < len(lines):
        m = _HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        path = normalize_path(m["path"])
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        fm = _FENCE.match(lines[j]) if j < len(lines) else None
        if fm is None:
            raise EditError(f"`FILE: {path}` must be followed directly by a fenced code block")
        fence, k = fm["fence"], j + 1
        body: list[str] = []
        while k < len(lines) and not _closes(lines[k], fence):
            body.append(lines[k])
            k += 1
        if k == len(lines):
            raise EditError(
                f"the code block for {path} was never closed; the response was probably "
                "cut off. Write shorter files or change fewer of them."
            )
        edits[path] = "\n".join(body) + "\n"
        i = k + 1

    if not edits and fallback_path:
        blocks = _fenced_blocks(lines)
        if len(blocks) == 1:
            edits[normalize_path(fallback_path)] = blocks[0]

    if not edits:
        raise EditError(
            "no file blocks found. Every changed file must be written as `FILE: <path>` "
            "followed by a fenced code block with its complete content."
        )
    return [FileEdit(p, c) for p, c in edits.items()]


def elides(new: str, original: str | None) -> bool:
    """A rewrite that replaces code with a placeholder comment.

    Only flagged when the new text is also clearly shorter than the old one,
    so a legitimate "rest of the code" in a docstring is not a false positive.
    """
    return (original is not None and bool(_ELISION.search(new))
            and len(new) < 0.8 * len(original))


def check_elision(edit: FileEdit, original: str | None) -> None:
    """Reject a whole-file rewrite that elides code with a placeholder comment."""
    if elides(edit.content, original):
        raise EditError(
            f"{edit.path} appears to elide existing code with a placeholder comment. "
            "Write the complete file content."
        )


# ------------------------------------------------------------------ regions

_REGION_HEADER = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*EDIT\s*:?\s*\[\s*(?P<rid>\d+)\s*\]",
    re.IGNORECASE,
)
# Models often answer in the style of their input: accept the prompt's own
# region header, "### [2] pkg/mod.py  lines 40-88  (EDITABLE)", as well.
_ECHOED_HEADER = re.compile(
    r"^\s*(?:#{1,6}\s*)?(?:\*\*)?\s*\[\s*(?P<rid>\d+)\s*\]\s+\S+\s+lines\s+\d+\s*-\s*\d+",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Region:
    """A span of one file that the model is shown and may rewrite."""
    rid: int      # the number the model refers to it by, 1-based
    path: str     # repository-relative, POSIX
    start: int    # 1-based, inclusive
    end: int      # inclusive
    text: str     # the file's lines start..end, joined with "\n"

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"

    def contains(self, path: str, line: int) -> bool:
        return self.path == path and self.start <= line <= self.end


@dataclass(frozen=True)
class RegionEdit:
    rid: int
    content: str


def region_text(source: str, start: int, end: int) -> str:
    """Lines ``start``..``end`` (1-based, inclusive) exactly as they appear."""
    return "\n".join(source.splitlines()[start - 1:end])


def parse_region_edits(text: str, single: bool = False) -> list[RegionEdit]:
    """Extract ``EDIT [n]`` blocks. Later blocks for the same region win.

    A header-like line that is not followed by a code block is taken as prose
    ("Edit [2] is where the comparison goes wrong") and skipped; it is an error
    only if no block parses at all. ``single`` handles a model that ignores the
    format but emits exactly one code block while exactly one region was
    editable.
    """
    lines = text.splitlines()
    edits: dict[int, str] = {}
    unfenced: list[int] = []
    i = 0
    while i < len(lines):
        m = _REGION_HEADER.match(lines[i]) or _ECHOED_HEADER.match(lines[i])
        if not m:
            i += 1
            continue
        rid = int(m["rid"])
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        fm = _FENCE.match(lines[j]) if j < len(lines) else None
        if fm is None:
            unfenced.append(rid)
            i += 1
            continue
        fence, k = fm["fence"], j + 1
        body: list[str] = []
        while k < len(lines) and not _closes(lines[k], fence):
            body.append(lines[k])
            k += 1
        if k == len(lines):
            raise EditError(
                f"the code block for region [{rid}] was never closed; the response was "
                "probably cut off. Rewrite only the region that needs to change."
            )
        edits[rid] = "\n".join(body) + "\n"
        i = k + 1

    if not edits:
        blocks = _fenced_blocks(lines)
        uses_files = any(_HEADER.match(ln) for ln in lines)
        if single and len(blocks) == 1 and not uses_files:
            edits[1] = blocks[0]
        elif uses_files:
            raise EditError(
                "use `EDIT [n]` headers, not `FILE:`. Rewrite only the numbered region "
                "that contains the bug, never a whole file."
            )
    if not edits and unfenced:
        raise EditError(f"`EDIT [{unfenced[0]}]` must be followed directly by a fenced "
                        "code block")
    if not edits:
        raise EditError(
            "no edit blocks found. Write each change as `EDIT [n]` followed by a fenced "
            "code block holding the complete new text of region [n]."
        )
    return [RegionEdit(r, c) for r, c in edits.items()]


_DEFINITION = re.compile(r"^[ \t]*(?:async[ \t]+)?(?:def|class)[ \t]+(\w+)", re.MULTILINE)


def missing_definitions(original: str, new: str) -> list[str]:
    """Functions and classes defined in ``original`` but absent from ``new``.

    A region can hold several small functions merged into one retrieval chunk.
    A model that rewrites only the function it fixed would, once spliced,
    delete the others; this names them so the rewrite can be rejected with
    feedback that says exactly what was left out.
    """
    kept = Counter(_DEFINITION.findall(new))
    missing: list[str] = []
    for name, n in Counter(_DEFINITION.findall(original)).items():
        if kept[name] < n:
            missing.append(name)
    return missing


def _code_indents(text: str) -> list[str]:
    """Leading whitespace of every line that holds code (not blank, not a comment)."""
    out = []
    for ln in text.splitlines():
        body = ln.lstrip(" \t")
        if body and not body.startswith("#"):
            out.append(ln[:len(ln) - len(body)])
    return out


def reindent(original: str, new: str) -> str:
    """Restore a region's indentation when the model dedented all of it.

    A method shown at four spaces often comes back at column zero, which would
    splice a syntax error into the file. The shift is measured on code lines
    only -- a rewrite that opens with a column-0 comment is not dedented -- and
    only a uniform shift in spaces is repaired; anything else is left for the
    tests to judge.
    """
    old_ind, new_ind = _code_indents(original), _code_indents(new)
    if not old_ind or not new_ind or any("\t" in i for i in old_ind + new_ind):
        return new
    shift = len(min(old_ind, key=len)) - len(min(new_ind, key=len))
    if shift <= 0:
        return new
    pad = " " * shift
    return "".join(pad + ln if ln.strip() else ln for ln in new.splitlines(keepends=True))


def rewrite_problem(rid: int, original: str, new: str) -> str | None:
    """Why ``new`` cannot replace region ``rid``, as feedback for the model; None if it can.

    Two failures look alike and need different advice. A partial rewrite --
    only the function that was fixed -- keeps most of its lines from the region;
    text meant for a different region keeps few (at most 0.39 in 99% of the
    5,262 region pairs measured, while every partial rewrite kept at least
    0.67). Both are refused either way; this only picks the message.
    """
    kept = {ln.strip() for ln in original.splitlines() if ln.strip()}
    lines = [ln.strip() for ln in new.splitlines() if ln.strip()]
    contained = sum(ln in kept for ln in lines) / max(1, len(lines))
    if contained < 0.5 and len(kept) >= 4:
        return (f"the text given for region [{rid}] is not a rewrite of region [{rid}]; "
                "region numbers stay the same on every turn, so check which region you mean")
    missing = missing_definitions(original, new)
    if missing:
        names = ", ".join(missing[:4]) + (" ..." if len(missing) > 4 else "")
        return (f"region [{rid}] leaves out {names}; rewrite every line of the region, "
                "not only the part you change")
    if not resembles(original, new):
        return (f"region [{rid}] was only partly rewritten; rewrite every line of the "
                "region, not only the part you change")
    return None


def resembles(original: str, new: str, threshold: float = 0.6) -> bool:
    """Is ``new`` a rewrite of ``original`` rather than of some other region?

    Compares stripped lines, so indentation does not matter. Measured on the
    64-task set: a correct one-token fix scores at least 0.966 against its
    region, while any region's text scored against a different region never
    exceeded 0.543 (5,262 pairs). A model that confuses region numbers is
    therefore told so instead of having the wrong code spliced in. Regions
    under four lines are too short to judge and always pass.
    """
    a = [ln.strip() for ln in original.splitlines()]
    b = [ln.strip() for ln in new.splitlines()]
    if len(a) < 4:
        return True
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio() >= threshold


def splice(source: str, changes: list[tuple[Region, str]]) -> str:
    """Replace each region's lines in ``source`` with its new text.

    Regions must not overlap; they are applied bottom-up so earlier line
    numbers stay valid.
    """
    ordered = sorted(changes, key=lambda rc: rc[0].start, reverse=True)
    for (a, _), (b, _) in pairwise(ordered):
        if b.end >= a.start:
            raise EditError(f"regions [{b.rid}] and [{a.rid}] overlap")
    lines = source.splitlines(keepends=True)
    for region, content in ordered:
        if region_text(source, region.start, region.end) != region.text:
            raise EditError(f"region [{region.rid}] no longer matches {region.path}")
        new = reindent(region.text, content)
        if not new.endswith("\n"):
            new += "\n"
        lines[region.start - 1:region.end] = [new]
    return "".join(lines)


def _inside(root: Path, rel: str) -> Path:
    target = (root / rel).resolve()
    if not target.is_relative_to(root.resolve()):
        raise EditError(f"{rel} resolves outside the repository")
    return target


def apply_edits(workdir: Path, edits: Iterable[FileEdit]) -> list[str]:
    touched = []
    for e in edits:
        target = _inside(workdir, e.path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(e.content, encoding="utf-8")
        touched.append(e.path)
    return touched


def revert(workdir: Path, source: Path, paths: Iterable[str]) -> None:
    """Restore ``paths`` in ``workdir`` from ``source``, deleting files it lacks."""
    for rel in paths:
        dst = _inside(workdir, rel)
        src = source / rel
        if src.is_file():
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)
        elif dst.exists():
            dst.unlink()


def unified_diff(originals: dict[str, str | None], edits: Iterable[FileEdit]) -> str:
    out: list[str] = []
    for e in edits:
        old = originals.get(e.path)
        out.extend(difflib.unified_diff(
            (old or "").splitlines(keepends=True),
            e.content.splitlines(keepends=True),
            fromfile="/dev/null" if old is None else f"a/{e.path}",
            tofile=f"b/{e.path}",
        ))
    return "".join(out)
