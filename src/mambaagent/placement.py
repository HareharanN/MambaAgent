"""Function edits: place the model's code by what it contains, not by a label.

``--edit-unit function`` asks for the corrected function and nothing else -- no
header, no region number, no path. Each code block in the reply is placed in
one of two ways:

1. **Definitions.** A block made of complete ``def``/``class`` statements
   (imports aside) replaces the same-named definitions among the code the model
   was shown. When several share a name, the one the block most resembles wins,
   and a one-token fix leaves no doubt about which that is. A class that holds
   only some of its methods stands for those methods alone; a decorator the
   model leaves off stays in place.
2. **Lines.** Anything else -- part of a function too long to be shown whole,
   a region echoed back -- replaces the window of shown lines it matches best,
   provided that window is clearly better than any other.

Only lines the model was shown can be replaced. A definition must lie wholly
inside the editable regions (blank lines between adjacent regions count as
shown), and a window must lie inside them. Otherwise the head of a 220-line
function, rewritten from the one region the model saw, would silently delete
the rest of it.

Why not region labels: the pilot of ``EDIT [n]`` region rewrites (journal
§25.17) had 1 of 32 attempts reach the tests. Codestral Mamba copied the
example's region number onto code from other regions, rewrote 80-line regions
until the 2,048-token limit cut the reply off, and gave back only the function
it changed. Placing by content removes the label, and asking for one function
keeps replies short; what the model naturally does is what gets applied.

Definitions are placed for Python only; other languages fall back to lines.
"""

from __future__ import annotations

import ast
import difflib
import re
import textwrap
from collections import Counter
from dataclasses import dataclass, field

from .edits import EditError, Region, code_blocks, elides, reindent

_DEF_TYPES = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
_TOKEN = re.compile(r"\w+|[^\w\s]")

# A definition is taken as the model's version of a same-named one only above
# this token similarity; below it the model wrote something else under that
# name. A window of lines must match more closely, and beat every window that
# does not overlap it by a clear margin, because lines carry no name to confirm.
MIN_DEF_SIMILARITY = 0.5
MIN_LINES_SIMILARITY = 0.8
LINES_MARGIN = 0.05


@dataclass(frozen=True)
class Placement:
    """One replacement: lines ``start``..``end`` of ``path`` become ``new``."""
    path: str
    start: int    # 1-based, inclusive
    end: int      # inclusive
    old: str      # the lines replaced, exactly as in the file
    new: str      # the replacement, indentation matched to the file
    target: str   # for messages: "function windowed", "lines 40-52 of pkg/mod.py"

    @property
    def span(self) -> str:
        return f"{self.path}:{self.start}-{self.end}"

    def contains(self, path: str, line: int) -> bool:
        return self.path == path and self.start <= line <= self.end


@dataclass(eq=False)
class _Def:
    name: str
    kind: str          # "def" | "class"
    start: int         # first decorator line, else the def line
    line: int          # the def/class line
    end: int
    col: int
    members: list[_Def] = field(default_factory=list)


def similarity(a: str, b: str) -> float:
    """Token-level likeness of two pieces of code, 0..1; whitespace is ignored."""
    ta, tb = _TOKEN.findall(a), _TOKEN.findall(b)
    if not ta and not tb:
        return 1.0
    return difflib.SequenceMatcher(None, ta, tb, autojunk=False).ratio()


def definitions(source: str) -> list[_Def]:
    """Every function and class in ``source``, nested ones included."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    out: list[_Def] = []

    def walk(node: ast.AST, parent: _Def | None) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, _DEF_TYPES):
                first = min([d.lineno for d in child.decorator_list] + [child.lineno])
                d = _Def(child.name, "class" if isinstance(child, ast.ClassDef) else "def",
                         first, child.lineno, child.end_lineno or child.lineno,
                         child.col_offset)
                out.append(d)
                if parent is not None:
                    parent.members.append(d)
                walk(child, d)
            else:
                walk(child, parent)

    walk(tree, None)
    return out


def _block_defs(block: str) -> tuple[list[ast.stmt], list[str]] | None:
    """The block's top-level definitions, if it holds nothing else but imports."""
    text = textwrap.dedent(block)
    try:
        tree = ast.parse(text)
    except (SyntaxError, ValueError):
        return None
    defs: list[ast.stmt] = []
    for i, stmt in enumerate(tree.body):
        docstring = (i == 0 and isinstance(stmt, ast.Expr)
                     and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str))
        if isinstance(stmt, _DEF_TYPES):
            defs.append(stmt)
        elif not (isinstance(stmt, ast.Import | ast.ImportFrom) or docstring):
            return None
    return (defs, text.splitlines()) if defs else None


def _shift(lines: list[str], old: int, new: int) -> list[str]:
    """Move lines indented at least ``old`` columns so that ``old`` becomes ``new``.

    Lines indented less than ``old`` can only sit inside a multi-line string;
    they are left as written.
    """
    out = []
    for ln in lines:
        body = ln.lstrip(" ")
        if not body.strip():
            out.append("")
            continue
        lead = len(ln) - len(body)
        out.append(" " * (new + lead - old) + body if lead >= old else ln)
    return out


def _merge(spans: list[tuple[int, int]], lines: list[str]) -> list[tuple[int, int]]:
    """Join spans that overlap, touch, or are separated only by blank lines."""
    out: list[tuple[int, int]] = []
    for s, e in sorted(spans):
        if out and all(not lines[i - 1].strip() for i in range(out[-1][1] + 1, s)):
            out[-1] = (out[-1][0], max(out[-1][1], e))
        else:
            out.append((s, e))
    return out


def _same_lines(a: str, b: str) -> bool:
    return [ln.rstrip() for ln in a.splitlines()] == [ln.rstrip() for ln in b.splitlines()]


class Placer:
    """Places code blocks among the editable regions a model was shown."""

    def __init__(self, regions: list[Region], sources: dict[str, str]) -> None:
        self.regions = [r for r in regions if r.path in sources]
        self.lines = {p: s.splitlines() for p, s in sources.items()}
        paths = list(dict.fromkeys(r.path for r in self.regions))
        self.visible = {p: _merge([(r.start, r.end) for r in self.regions if r.path == p],
                                  self.lines[p]) for p in paths}
        self.defs = {p: definitions(sources[p]) for p in paths}

    def shown(self, path: str, start: int, end: int) -> bool:
        return any(s <= start and end <= e for s, e in self.visible.get(path, ()))

    def _rank(self, path: str, line: int) -> int:
        """Number of the region holding ``line``: earlier regions win ties."""
        return min((r.rid for r in self.regions if r.contains(path, line)), default=10**6)

    # ---------------------------------------------------------------- blocks

    def place(self, block: str) -> tuple[list[Placement], list[str]]:
        """Placements for one code block, and why any part of it was not placed."""
        parsed = _block_defs(block)
        problems: list[str] = []
        if parsed:
            nodes, lines = parsed
            out: list[Placement] = []
            for node in nodes:
                got, why = self._place_def(node, lines, None)
                out += got
                problems += why
            if out:
                return out, problems
        placed, why_lines = self._place_lines(block)
        if placed:
            return [placed], []
        return [], problems or [why_lines]

    # ---------------------------------------------------------------- definitions

    def _place_def(self, node: ast.stmt, lines: list[str],
                   pool: list[tuple[str, _Def]] | None) -> tuple[list[Placement], list[str]]:
        assert isinstance(node, _DEF_TYPES)
        kind = "class" if isinstance(node, ast.ClassDef) else "def"
        label = f"{'class' if kind == 'class' else 'function'} {node.name}"
        if pool is None:
            pool = [(p, d) for p, ds in self.defs.items() for d in ds]
        cands = [(p, d) for p, d in pool if d.name == node.name and d.kind == kind]
        if not cands:
            if node.name.lower().startswith("test"):
                # The pilot's most common wrong answer: a failing test, "fixed".
                return [], [(f"{label} is a test, and tests are read-only; fix the library "
                             "code that the test exercises")]
            return [], [f"{label} is not in the code shown"]

        if isinstance(node, ast.ClassDef):
            inner = [s for s in node.body if isinstance(s, _DEF_TYPES)]
            names = {s.name for s in inner}
            hosts = [(p, d) for p, d in cands if names <= {m.name for m in d.members}]
            if inner and hosts:
                p, host = min(hosts, key=lambda pd: self._rank(pd[0], pd[1].line))
                if {m.name for m in host.members} - names:
                    # Only some methods given: each replaces its namesake in the class.
                    out: list[Placement] = []
                    problems: list[str] = []
                    for s in inner:
                        got, why = self._place_def(s, lines, [(p, m) for m in host.members])
                        out += got
                        problems += why
                    return out, problems

        decorated = bool(node.decorator_list)
        first = min([d.lineno for d in node.decorator_list] + [node.lineno])
        mine = lines[(first if decorated else node.lineno) - 1:node.end_lineno]
        scored = []
        for p, d in cands:
            start = d.start if decorated else d.line
            if not self.shown(p, start, d.end):
                continue
            old = "\n".join(self.lines[p][start - 1:d.end])
            scored.append((similarity(old, "\n".join(mine)), -self._rank(p, d.line),
                           p, d, start, old))
        if not scored:
            return [], [f"{label} is only partly shown; rewrite just the lines shown"]
        score, _, p, d, start, old = max(scored, key=lambda t: (t[0], t[1]))
        if score < MIN_DEF_SIMILARITY:
            return [], [(f"{label} does not match the {label} shown; copy it and change "
                         "only what fixes the bug")]
        new = "\n".join(_shift(mine, node.col_offset, d.col))
        return [Placement(p, start, d.end, old, new, label)], []

    # ---------------------------------------------------------------- lines

    def _place_lines(self, block: str) -> tuple[Placement | None, str]:
        new = block.splitlines()
        while new and not new[0].strip():
            new.pop(0)
        while new and not new[-1].strip():
            new.pop()
        if not new:
            return None, "the code block is empty"
        target = [ln.strip() for ln in new]
        text = "\n".join(new)
        n = len(new)
        found: list[tuple[float, int, str, int, int]] = []
        for p, spans in self.visible.items():
            src = self.lines[p]
            for s, e in spans:
                for st in self._anchors(target, src, s, e):
                    for length in range(max(1, n - 3), n + 4):
                        en = st + length - 1
                        if st < s or en > e or not src[st - 1].strip() or not src[en - 1].strip():
                            continue
                        score = similarity("\n".join(src[st - 1:en]), text)
                        found.append((score, -length, p, st, en))
        if not found:
            return None, "the code does not match any lines shown"
        found.sort(reverse=True)
        score, _, p, st, en = found[0]
        rival = next((f for f in found[1:]
                      if f[2] != p or f[4] < st or f[3] > en), None)
        if score < MIN_LINES_SIMILARITY:
            return None, ("the code does not match the code shown closely enough to place "
                          "it; rewrite the complete function that contains the bug")
        if rival is not None and rival[0] > score - LINES_MARGIN:
            return None, ("the lines you wrote match more than one place in the code shown; "
                          "rewrite the complete function that contains the bug")
        old = "\n".join(self.lines[p][st - 1:en])
        return Placement(p, st, en, old, reindent(old, text).rstrip("\n"),
                         f"lines {st}-{en} of {p}"), ""

    @staticmethod
    def _anchors(target: list[str], src: list[str], s: int, e: int) -> set[int]:
        """Likely first lines of the window: where the block's own lines occur."""
        where: dict[str, list[int]] = {}
        for j in range(s, e + 1):
            key = src[j - 1].strip()
            if key:
                where.setdefault(key, []).append(j)
        votes: Counter[int] = Counter()
        for i, t in enumerate(target):
            for j in where.get(t, ()) if len(t) > 1 else ():
                votes[j - i] += 1
        if not votes:
            # Nothing matches exactly: a line or two that is all change.
            return set(range(s, e + 1)) if len(target) <= 3 else set()
        return {st + d for st, _ in votes.most_common(5) for d in (-2, -1, 0, 1, 2)}


def place_code(text: str, regions: list[Region], sources: dict[str, str]
               ) -> tuple[list[Placement], list[str]]:
    """Every placement a reply supports, and why the rest of it was dropped.

    Raises ``EditError`` when the reply holds no code at all. Only complete
    code blocks are used: a final block the generation limit cut off is
    dropped, but the blocks before it still count. A later block for exactly
    the same code replaces an earlier one; one that overlaps it otherwise is
    dropped. Placements that change nothing are dropped silently when others
    remain -- a model that repeats a neighbouring function unchanged has not
    edited it -- and reported when nothing else is left.
    """
    blocks, cut = code_blocks(text)
    dropped: list[str] = []
    if not blocks:
        bare = text.strip()
        if cut:
            raise EditError("the code block was never closed; the response was probably cut "
                            "off. Rewrite only the function that contains the bug.")
        if bare and _block_defs(bare) is not None:
            blocks = [bare + "\n"]
        else:
            raise EditError("no code block found. Reply with the corrected function in one "
                            "fenced code block.")
    elif cut:
        dropped.append("the last code block was cut off")

    placer = Placer(regions, sources)
    placements: list[Placement] = []
    unchanged: list[str] = []
    for block in blocks:
        got, problems = placer.place(block)
        dropped += problems
        for pl in got:
            if _same_lines(pl.new, pl.old):
                unchanged.append(pl.target)
                continue
            if elides(pl.new, pl.old):
                dropped.append(f"{pl.target} elides code with a placeholder")
                continue
            clash = [q for q in placements
                     if q.path == pl.path and not (pl.end < q.start or pl.start > q.end)]
            if clash and any((q.start, q.end) != (pl.start, pl.end) for q in clash):
                dropped.append(f"{pl.target} overlaps an earlier edit")
                continue
            placements = [q for q in placements if q not in clash] + [pl]
    if not placements and unchanged:
        dropped += [f"{t} is unchanged" for t in dict.fromkeys(unchanged)]
    return placements, dropped


def apply_placements(source: str, placements: list[Placement]) -> str:
    """Splice placements into ``source`` bottom-up; they must not overlap."""
    lines = source.splitlines(keepends=True)
    for pl in sorted(placements, key=lambda q: q.start, reverse=True):
        current = "".join(lines[pl.start - 1:pl.end])
        if not _same_lines(current, pl.old):
            raise EditError(f"{pl.target} no longer matches {pl.path}")
        lines[pl.start - 1:pl.end] = [pl.new + "\n"]
    return "".join(lines)
