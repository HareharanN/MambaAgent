"""Inject single-token bugs into real repositories to build repair tasks.

A task is one mutation of one function in a real repository whose test suite
passes before the mutation and fails after it. The agent is given the failing
test output and nothing else: it is not told which file, or even which module,
contains the bug. Locating it is part of the task, which is what separates this
from function-level repair where the buggy file is handed over.

Mutations are applied surgically. The AST is used only to find the exact source
span of one operator or literal, and that span alone is rewritten, so the file
is byte-identical apart from the mutated token. Whole-file round-tripping
through ``ast.unparse`` would reformat everything and leave the agent a diff it
could solve by reverting formatting.

Only mutations that the test suite actually catches become tasks; the rest are
either equivalent or untested, and both are discarded during validation.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

# Operator rewrites. Each maps an AST node class to the source token it is
# written with and the token it is replaced by.
COMPARE_OPS: dict[type, tuple[str, str]] = {
    ast.Lt: ("<", "<="),
    ast.LtE: ("<=", "<"),
    ast.Gt: (">", ">="),
    ast.GtE: (">=", ">"),
    ast.Eq: ("==", "!="),
    ast.NotEq: ("!=", "=="),
}
BINOP_OPS: dict[type, tuple[str, str]] = {
    ast.Add: ("+", "-"),
    ast.Sub: ("-", "+"),
    ast.Mult: ("*", "+"),
    ast.FloorDiv: ("//", "/"),
}
BOOLOP_OPS: dict[type, tuple[str, str]] = {
    ast.And: ("and", "or"),
    ast.Or: ("or", "and"),
}

KINDS = ("comparison", "arithmetic", "boolean", "constant", "negation")


@dataclass(frozen=True)
class Mutation:
    """One surgical source edit: replace ``old`` at a known span with ``new``."""

    path: str        # repository-relative
    line: int        # 1-based
    col: int         # 0-based, within the line
    old: str
    new: str
    kind: str
    symbol: str      # enclosing function or class, for reporting only

    @property
    def id(self) -> str:
        return f"{self.path}:{self.line}:{self.col}:{self.kind}"

    def apply(self, source: str) -> str:
        lines = source.splitlines(keepends=True)
        line = lines[self.line - 1]
        if line[self.col:self.col + len(self.old)] != self.old:
            raise ValueError(f"{self.id}: source does not match {self.old!r}")
        lines[self.line - 1] = line[:self.col] + self.new + line[self.col + len(self.old):]
        return "".join(lines)

    def revert(self, source: str) -> str:
        return Mutation(self.path, self.line, self.col, self.new, self.old,
                        self.kind, self.symbol).apply(source)


def _find_token(lines: list[str], lineno: int, start: int, end: int,
                token: str) -> int | None:
    """Column of ``token`` inside one line's [start, end) region, or None.

    The region between two operands contains the operator and surrounding
    whitespace. Word operators (``and``, ``or``, ``not``) must not match inside
    an identifier, so their boundaries are checked.
    """
    if lineno > len(lines):
        return None
    line = lines[lineno - 1]
    end = min(end, len(line))
    idx = line.find(token, start, end)
    if idx < 0:
        return None
    if token.isalpha():
        before = line[idx - 1] if idx else " "
        after = line[idx + len(token)] if idx + len(token) < len(line) else " "
        if before.isalnum() or before == "_" or after.isalnum() or after == "_":
            return None
    return idx


def _between(lines: list[str], left: ast.expr, right: ast.expr,
             token: str) -> tuple[int, int] | None:
    """Locate an infix token between two operands that share a line."""
    if left.end_lineno != right.lineno or left.end_col_offset is None:
        return None
    col = _find_token(lines, right.lineno, left.end_col_offset, right.col_offset, token)
    return (right.lineno, col) if col is not None else None


def _enclosing(tree: ast.AST) -> dict[int, str]:
    """Map each line to the innermost function or class defined around it."""
    owner: dict[int, str] = {}
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            for ln in range(node.lineno, (node.end_lineno or node.lineno) + 1):
                owner[ln] = node.name
    return owner


def find_mutations(path: str, source: str, kinds: tuple[str, ...] = KINDS) -> list[Mutation]:
    """All single-token mutations available in one file, in source order."""
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return []
    lines = source.splitlines()
    owner = _enclosing(tree)
    out: list[Mutation] = []

    def add(pos: tuple[int, int] | None, old: str, new: str, kind: str) -> None:
        if pos is None or kind not in kinds:
            return
        line, col = pos
        out.append(Mutation(path, line, col, old, new, kind, owner.get(line, "")))

    for node in ast.walk(tree):
        if isinstance(node, ast.Compare) and len(node.ops) == 1:
            pair = COMPARE_OPS.get(type(node.ops[0]))
            if pair:
                add(_between(lines, node.left, node.comparators[0], pair[0]),
                    pair[0], pair[1], "comparison")
        elif isinstance(node, ast.BinOp):
            pair = BINOP_OPS.get(type(node.op))
            if pair:
                add(_between(lines, node.left, node.right, pair[0]),
                    pair[0], pair[1], "arithmetic")
        elif isinstance(node, ast.BoolOp) and len(node.values) >= 2:
            pair = BOOLOP_OPS.get(type(node.op))
            if pair:
                add(_between(lines, node.values[0], node.values[1], pair[0]),
                    pair[0], pair[1], "boolean")
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            col = _find_token(lines, node.lineno, node.col_offset,
                              node.operand.col_offset + 1, "not")
            if col is not None and node.lineno == node.operand.lineno:
                # Drop the keyword and the single space after it.
                add((node.lineno, col), "not ", "", "negation")
        elif isinstance(node, ast.Constant):
            value, ln = node.value, node.lineno
            if ln != node.end_lineno:
                continue
            if value is True or value is False:
                token = "True" if value else "False"
                add((ln, node.col_offset), token, "False" if value else "True", "constant")
            elif isinstance(value, int) and not isinstance(value, bool):
                text = lines[ln - 1][node.col_offset:node.end_col_offset]
                if text == str(value):  # skip hex, underscores, unary minus
                    add((ln, node.col_offset), text, str(value + 1), "constant")

    out.sort(key=lambda m: (m.line, m.col))
    return out


def _is_test_path(rel: str) -> bool:
    parts = Path(rel).parts
    name = Path(rel).name
    return (any(p in ("test", "tests", "testing", "__tests__") for p in parts)
            or name.startswith("test_") or name.endswith("_test.py")
            or name in ("conftest.py", "setup.py"))


def candidate_files(root: Path, max_bytes: int = 200_000) -> list[Path]:
    """Source files a mutation may target: library code, not tests or packaging."""
    out = []
    for path in sorted(root.rglob("*.py")):
        rel = path.relative_to(root).as_posix()
        if any(part.startswith(".") for part in path.relative_to(root).parts):
            continue
        if _is_test_path(rel) or path.is_symlink():
            continue
        try:
            if path.stat().st_size <= max_bytes:
                out.append(path)
        except OSError:
            continue
    return out


def _interleave(groups: list[list[Mutation]]) -> list[Mutation]:
    from itertools import zip_longest
    return [m for rank in zip_longest(*groups) for m in rank if m is not None]


def _function_units(tree: ast.AST) -> dict[int, int]:
    """Map each line to the function that owns it, as a localization target.

    Granularity is the method or top-level function. A function nested inside
    another belongs to the enclosing one: for finding a bug they are one place.
    Lines outside any function are absent.
    """
    owner: dict[int, int] = {}

    def visit(node: ast.AST, in_function: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                if not in_function:
                    for ln in range(child.lineno, (child.end_lineno or child.lineno) + 1):
                        owner[ln] = child.lineno
                visit(child, True)
            else:
                visit(child, in_function)

    visit(tree, False)
    return owner


def sample_mutations(root: Path, per_file: int = 2, total: int = 60, seed: int = 0,
                     kinds: tuple[str, ...] = KINDS, max_files: int = 60) -> list[Mutation]:
    """Spread candidate mutations across files and functions, not clustering in one.

    Files are visited in a seeded random order and contribute up to ``per_file``
    mutations each, and the result is drawn round-robin: one mutation from every
    file before any file supplies a second. Within a file the picks are drawn
    the same way across enclosing functions: one per function before any
    function supplies a second.

    The round-robin matters for localization. Draining one file at a time lets
    the first file fill the whole quota whenever ``per_file`` exceeds the number
    of tasks wanted, which puts every bug in one module and makes "did the agent
    edit the right file" nearly free. The same holds one level down: without
    the per-function spread, 7 of inflection's 8 tasks landed inside
    ``_irregular``, one 51-line function, so a single-module package
    contributed what amounts to one localization problem repeated seven times.
    """
    import random

    rng = random.Random(seed)
    files = candidate_files(root)
    rng.shuffle(files)

    per_file_picks: list[list[Mutation]] = []
    for path in files[:max_files]:
        try:
            source = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            continue
        found = find_mutations(path.relative_to(root).as_posix(), source, kinds)
        # Prefer mutations inside named functions: those have callers, and so
        # are more likely to be exercised by the test suite.
        found = [m for m in found if m.symbol] or found
        if not found:
            continue
        rng.shuffle(found)
        # Group by owning function in shuffled order of first appearance, so the
        # function order is random too, then take one per function per round.
        units = _function_units(ast.parse(source))
        by_unit: dict[int | None, list[Mutation]] = {}
        for m in found:
            by_unit.setdefault(units.get(m.line), []).append(m)
        per_file_picks.append(_interleave(list(by_unit.values()))[:per_file])

    return _interleave(per_file_picks)[:total]
