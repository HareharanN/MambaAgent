"""Retrieve repository chunks for a task.

Hybrid mode fuses dense and lexical rankings with reciprocal rank fusion (RRF).
RRF uses ranks, not raw scores, so cosine similarities and BM25 scores never
need calibrating against each other.

The RQ4 pilot (journal §16.6) measured a general-purpose sentence embedder
contributing nothing over no context on RepoBench; lexical identifier matching
is the cheap signal that tends to rescue code retrieval, hence hybrid default.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from typing import Literal

from .chunking import Chunk
from .index import RepoIndex

Mode = Literal["dense", "lexical", "hybrid"]


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float
    dense_rank: int | None = None
    lexical_rank: int | None = None


def _overlap(a: Chunk, b: Chunk) -> float:
    """Fraction of the shorter chunk covered by the intersection (same file only)."""
    if a.path != b.path:
        return 0.0
    inter = min(a.end_line, b.end_line) - max(a.start_line, b.start_line) + 1
    return max(0, inter) / min(a.n_lines, b.n_lines)


class Retriever:
    def __init__(self, index: RepoIndex, *, mode: Mode = "hybrid", rrf_k: int = 60,
                 candidates: int = 50, max_per_file: int = 2, max_overlap: float = 0.5) -> None:
        if mode not in ("dense", "lexical", "hybrid"):
            raise ValueError(f"unknown retrieval mode: {mode}")
        self.index = index
        self.mode = mode
        self.rrf_k = rrf_k
        self.candidates = candidates
        self.max_per_file = max_per_file
        self.max_overlap = max_overlap

    def search(self, query: str, k: int) -> list[Hit]:
        if k <= 0 or not self.index.chunks:
            return []
        ranks: dict[int, list[int | None]] = {}
        if self.mode in ("dense", "hybrid"):
            for r, (i, _) in enumerate(self.index.dense_search(query, self.candidates)):
                ranks.setdefault(i, [None, None])[0] = r
        if self.mode in ("lexical", "hybrid"):
            for r, (i, _) in enumerate(self.index.lexical_search(query, self.candidates)):
                ranks.setdefault(i, [None, None])[1] = r

        def fused(i: int) -> float:
            return sum(1.0 / (self.rrf_k + r + 1) for r in ranks[i] if r is not None)

        ordered = sorted(ranks, key=lambda i: (-fused(i), i))
        hits: list[Hit] = []
        per_file: Counter[str] = Counter()
        for i in ordered:
            chunk = self.index.chunks[i]
            if self.max_per_file and per_file[chunk.path] >= self.max_per_file:
                continue  # 0 = no cap: region-level localization needs every span
            if any(_overlap(chunk, h.chunk) > self.max_overlap for h in hits):
                continue
            dr, lr = ranks[i]
            hits.append(Hit(chunk, fused(i), dr, lr))
            per_file[chunk.path] += 1
            if len(hits) == k:
                break
        return hits
