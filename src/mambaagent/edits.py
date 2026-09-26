"""Parse, validate, apply and diff whole-file edits from model output.

Whole-file replacement is used rather than diffs because small models produce
malformed patches far more often than they misplace a file. The parser is
tolerant of cosmetic variation (``### FILE:``, ``**FILE:**``, backticked
paths) but strict about structure, and every failure message is written to be
fed straight back to the model.
"""

from __future__ import annotations

import difflib
import re
import shutil
from collections.abc import Iterable
from dataclasses import dataclass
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
)


def is_test_path(path: str) -> bool:
    """Heuristic: does this path hold tests rather than code under test?"""
    return bool(_TEST_PATH.search(path))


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


def check_elision(edit: FileEdit, original: str | None) -> None:
    """Reject a rewrite that elides code with a placeholder comment.

    Only flagged when the new file is also clearly shorter than the old one,
    so a legitimate "rest of the code" in a docstring is not a false positive.
    """
    if original is None or not _ELISION.search(edit.content):
        return
    if len(edit.content) < 0.8 * len(original):
        raise EditError(
            f"{edit.path} appears to elide existing code with a placeholder comment. "
            "Write the complete file content."
        )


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
