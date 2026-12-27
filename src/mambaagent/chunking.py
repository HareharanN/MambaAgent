"""Split source files into retrieval units that follow code structure.

Python is parsed with ``ast`` so units are real functions and classes.
C-family languages use a small lexer that tracks brace depth while skipping
strings and comments, so a ``}`` inside a literal never ends a block.
Anything else, or source that fails to parse, falls back to line windows.

Small neighbouring units are merged up to a size cap and oversized units are
split into overlapping windows, so every chunk stays within budget.
"""

from __future__ import annotations

import ast
import hashlib
import json
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath

CHUNKER_VERSION = 1
PYTHON_CHUNKING = ("ast", "lines")

LANGUAGES: dict[str, str] = {
    ".py": "python",
    ".java": "java", ".kt": "kotlin", ".scala": "scala",
    ".js": "javascript", ".jsx": "javascript", ".mjs": "javascript",
    ".ts": "typescript", ".tsx": "typescript",
    ".c": "c", ".h": "c", ".cc": "cpp", ".cpp": "cpp", ".hpp": "cpp",
    ".cs": "csharp", ".go": "go", ".rs": "rust", ".swift": "swift", ".php": "php",
}
_BRACE_LANGUAGES = frozenset(LANGUAGES.values()) - {"python"}
_COMMENT_PREFIXES = ("//", "/*", "*", "#", "@")


def language_for(path: str) -> str:
    return LANGUAGES.get(PurePosixPath(path).suffix.lower(), "text")


@dataclass(frozen=True)
class Chunk:
    path: str        # repository-relative, POSIX separators
    start_line: int  # 1-based, inclusive
    end_line: int    # inclusive
    text: str
    symbol: str = ""

    @property
    def id(self) -> str:
        return f"{self.path}:{self.start_line}-{self.end_line}"

    @property
    def language(self) -> str:
        return language_for(self.path)

    @property
    def n_lines(self) -> int:
        return self.end_line - self.start_line + 1

    def embedding_text(self) -> str:
        """Text used for embedding and lexical indexing: path and symbol carry signal."""
        return f"{self.path} {self.symbol}\n{self.text}".strip()


@dataclass(frozen=True)
class ChunkConfig:
    max_lines: int = 80
    max_chars: int = 4000
    overlap: int = 8
    python: str = "ast"  # "ast", or "lines": ablation, cut Python into line windows

    def __post_init__(self) -> None:
        if self.python not in PYTHON_CHUNKING:
            raise ValueError(f"unknown Python chunking: {self.python!r}")

    def key(self) -> str:
        fields = asdict(self)
        if self.python == "ast":
            del fields["python"]  # the default keeps the key it had before the option
        blob = json.dumps({**fields, "v": CHUNKER_VERSION}, sort_keys=True)
        return hashlib.sha1(blob.encode()).hexdigest()[:12]


@dataclass
class _Unit:
    start: int  # 1-based inclusive
    end: int
    symbols: list[str]


# --------------------------------------------------------------------------- units

def _python_units(source: str, n_lines: int, cfg: ChunkConfig) -> list[_Unit] | None:
    try:
        tree = ast.parse(source)
    except (SyntaxError, ValueError):
        return None

    defs = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)
    units: list[_Unit] = []
    cursor = 1

    def node_span(node: ast.stmt) -> tuple[int, int]:
        start = min([node.lineno] + [d.lineno for d in getattr(node, "decorator_list", [])])
        return start, node.end_lineno or node.lineno

    def label(node: ast.stmt, prefix: str = "") -> str:
        kind = "class" if isinstance(node, ast.ClassDef) else "def"
        return f"{kind} {prefix}{node.name}"  # type: ignore[attr-defined]

    for node in tree.body:
        if not isinstance(node, defs):
            continue
        start, end = node_span(node)
        if start > cursor:
            units.append(_Unit(cursor, start - 1, []))
        if isinstance(node, ast.ClassDef) and end - start + 1 > cfg.max_lines:
            units.extend(_split_class(node, start, end, label(node)))
        else:
            units.append(_Unit(start, end, [label(node)]))
        cursor = end + 1

    if cursor <= n_lines:
        units.append(_Unit(cursor, n_lines, []))
    return units


def _split_class(node: ast.ClassDef, start: int, end: int, class_label: str) -> list[_Unit]:
    """Break an oversized class into its header, methods, and the gaps between."""
    units: list[_Unit] = []
    cursor = start
    for child in node.body:
        if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            continue
        c_start = min([child.lineno] + [d.lineno for d in child.decorator_list])
        c_end = child.end_lineno or child.lineno
        if c_start > cursor:
            units.append(_Unit(cursor, c_start - 1, [class_label]))
        units.append(_Unit(c_start, c_end, [f"{class_label}.{child.name}"]))
        cursor = c_end + 1
    if cursor <= end:
        units.append(_Unit(cursor, end, [class_label]))
    return units


def _brace_boundaries(source: str) -> list[int]:
    """Lines after which a top-level or member-level block closes.

    Tracks ``{``/``}`` depth while skipping line comments, block comments,
    string and char literals, Java/Kotlin text blocks, and JS template strings.
    """
    out: list[int] = []
    depth, line, i, n = 0, 1, 0, len(source)
    while i < n:
        c = source[i]
        if c == "\n":
            line += 1
            i += 1
            continue
        if c == "/" and i + 1 < n and source[i + 1] in "/*":
            if source[i + 1] == "/":
                j = source.find("\n", i)
                i = n if j < 0 else j
            else:
                j = source.find("*/", i + 2)
                end = n if j < 0 else j + 2
                line += source.count("\n", i, end)
                i = end
            continue
        if c in "\"'`":
            if source.startswith('"""', i):
                j = source.find('"""', i + 3)
                end = n if j < 0 else j + 3
            elif c == "`":
                j = source.find("`", i + 1)
                end = n if j < 0 else j + 1
            else:
                j = i + 1
                while j < n and source[j] != c and source[j] != "\n":
                    j += 2 if source[j] == "\\" else 1
                end = min(j + 1, n)
            line += source.count("\n", i, end)
            i = end
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth = max(0, depth - 1)
            if depth <= 1:
                out.append(line)
        i += 1
    return sorted(set(out))


def _brace_symbol(lines: list[str], start: int, end: int) -> str:
    for raw in lines[start - 1:end]:
        s = raw.strip()
        if s and not s.startswith(_COMMENT_PREFIXES):
            return s.split("{")[0].strip()[:100]
    return ""


def _brace_units(source: str, lines: list[str]) -> list[_Unit]:
    units: list[_Unit] = []
    prev = 0
    for b in _brace_boundaries(source):
        if b > prev:
            units.append(_Unit(prev + 1, b, [_brace_symbol(lines, prev + 1, b)]))
            prev = b
    if prev < len(lines):
        units.append(_Unit(prev + 1, len(lines), [_brace_symbol(lines, prev + 1, len(lines))]))
    return units


# ------------------------------------------------------------------ sizing

class _Sizer:
    """O(1) character counts over line spans via prefix sums."""

    def __init__(self, lines: list[str]) -> None:
        self._prefix = [0]
        for ln in lines:
            self._prefix.append(self._prefix[-1] + len(ln) + 1)

    def chars(self, start: int, end: int) -> int:
        return self._prefix[end] - self._prefix[start - 1]


def _is_blank(lines: list[str], unit: _Unit) -> bool:
    return all(not ln.strip() for ln in lines[unit.start - 1:unit.end])


def _windows(unit: _Unit, lines: list[str], sizer: _Sizer, cfg: ChunkConfig) -> list[_Unit]:
    """Split an oversized unit into overlapping windows, ending on blank lines when possible."""
    out: list[_Unit] = []
    start = unit.start
    while start <= unit.end:
        end = min(start + cfg.max_lines - 1, unit.end)
        while end > start and sizer.chars(start, end) > cfg.max_chars:
            end -= 1
        if end < unit.end:
            floor = start + max(1, (end - start) * 4 // 5)
            for cand in range(end, floor - 1, -1):
                if not lines[cand - 1].strip():
                    end = cand
                    break
        out.append(_Unit(start, end, list(unit.symbols)))
        if end >= unit.end:
            break
        start = max(end + 1 - cfg.overlap, start + 1)
    return out


def _fits(start: int, end: int, sizer: _Sizer, cfg: ChunkConfig) -> bool:
    return end - start + 1 <= cfg.max_lines and sizer.chars(start, end) <= cfg.max_chars


def _merge(units: list[_Unit], lines: list[str], cfg: ChunkConfig) -> list[_Unit]:
    sizer = _Sizer(lines)
    out: list[_Unit] = []
    for u in units:
        if _is_blank(lines, u):
            continue
        if not _fits(u.start, u.end, sizer, cfg):
            out.extend(_windows(u, lines, sizer, cfg))
            continue
        if out and _fits(out[-1].start, u.end, sizer, cfg):
            prev = out[-1]
            out[-1] = _Unit(prev.start, u.end, prev.symbols + [s for s in u.symbols if s])
        else:
            out.append(_Unit(u.start, u.end, [s for s in u.symbols if s]))
    return out


# ------------------------------------------------------------------ public API

def chunk_file(path: str, source: str, cfg: ChunkConfig | None = None) -> list[Chunk]:
    """Chunk one file. ``path`` is repository-relative and only used for labels."""
    cfg = cfg or ChunkConfig()
    lines = source.splitlines()
    if not lines:
        return []

    lang = language_for(path)
    units: list[_Unit] | None = None
    if lang == "python" and cfg.python == "ast":
        units = _python_units(source, len(lines), cfg)
    elif lang in _BRACE_LANGUAGES:
        units = _brace_units(source, lines)
    if units is None:
        units = [_Unit(1, len(lines), [])]

    chunks = []
    for u in _merge(units, lines, cfg):
        symbols = [s for s in dict.fromkeys(u.symbols) if s]
        symbol = "; ".join(symbols[:3]) + (" …" if len(symbols) > 3 else "")
        text = "\n".join(lines[u.start - 1:u.end])
        chunks.append(Chunk(path, u.start, u.end, text, symbol))
    return chunks
