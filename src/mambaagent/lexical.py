"""Lexical retrieval for code.

Code search is identifier-heavy: a query naming ``parseConfig`` should match
``parse_config`` and ``ConfigParser``. Tokens are therefore emitted both whole
and split on camelCase and snake_case boundaries before BM25 scoring.

Natural-language task descriptions need two further steps to meet code:
function words are dropped (otherwise "comes *out* wrong" matches
``OutOfStock``), and a light suffix stemmer adds base forms so "discounted
prices" reaches ``apply_discount`` and ``price``. Stems are added alongside
the original tokens, so exact identifier matches still score highest.

Postings are stored as numpy arrays so a query touches only the documents
containing its terms, and scoring for each term is a single vector operation.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from collections.abc import Iterable, Sequence

import numpy as np

_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_CAMEL = re.compile(r"[A-Z]+(?=[A-Z][a-z])|[A-Z]?[a-z]+|[A-Z]+|\d+")

STOPWORDS = frozenset(["#", "noqa:", "SIM905", "-", "a", "word", "list", "reads", "better", "than", "a", "literal", "a", "an", "and", "are", "as", "at", "be", "been", "but", "by", "can", "could", "did", "do", "does", "for", "from", "had", "has", "have", "how", "if", "in", "into", "is", "it", "its", "may", "might", "more", "most", "no", "not", "of", "off", "on", "only", "or", "out", "over", "should", "so", "some", "such", "than", "that", "the", "their", "them", "then", "there", "these", "they", "this", "those", "to", "too", "up", "very", "was", "were", "what", "when", "where", "which", "while", "who", "why", "will", "with", "would", "you", "your", "bug", "bugs", "fix", "fixed", "fixes", "issue", "wrong", "broken", "instead", "incorrect", "incorrectly", "come", "comes"])
_SUFFIXES = ("ing", "ed", "es", "s")


def stem(word: str) -> str:
    """Tiny suffix stemmer, applied identically to queries and documents.

    Deliberately crude: it only has to make inflected forms collide
    (discounted/discount, prices/price, parsing/parse), not produce words.
    """
    if len(word) <= 3:
        return word
    for suf in _SUFFIXES:
        if word.endswith(suf) and len(word) - len(suf) >= 3 and not word.endswith("ss"):
            word = word[: -len(suf)]
            break
    if len(word) > 3 and word.endswith("e"):
        word = word[:-1]
    return word


def code_tokens(text: str) -> list[str]:
    """Identifiers, their camelCase/snake_case parts, and stems, lower-cased."""
    out: list[str] = []
    for word in _WORD.findall(text):
        lower = word.lower()
        parts = [p.lower() for piece in word.split("_") if piece for p in _CAMEL.findall(piece)]
        for tok in [lower, *(parts if len(parts) > 1 else [])]:
            if len(tok) < 2 or tok in STOPWORDS:
                continue
            out.append(tok)
            base = stem(tok)
            if base != tok:
                out.append(base)
    return out


class BM25:
    """Okapi BM25 over pre-tokenised documents."""

    def __init__(self, docs: Iterable[Sequence[str]], k1: float = 1.5, b: float = 0.75) -> None:
        self.k1, self.b = k1, b
        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        lengths: list[int] = []
        for doc_id, tokens in enumerate(docs):
            lengths.append(len(tokens))
            for term, tf in Counter(tokens).items():
                postings[term].append((doc_id, tf))

        self.n_docs = len(lengths)
        doc_len = np.asarray(lengths, dtype=np.float32)
        avgdl = float(doc_len.mean()) if self.n_docs else 1.0
        # Per-document length normalisation, precomputed once.
        self._norm = k1 * (1.0 - b + b * doc_len / max(avgdl, 1e-9))

        self._postings: dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
        for term, plist in postings.items():
            ids = np.fromiter((d for d, _ in plist), dtype=np.int64, count=len(plist))
            tfs = np.fromiter((t for _, t in plist), dtype=np.float32, count=len(plist))
            df = len(plist)
            idf = math.log(1.0 + (self.n_docs - df + 0.5) / (df + 0.5))
            self._postings[term] = (ids, tfs, idf)

    def search(self, query_tokens: Sequence[str], k: int) -> list[tuple[int, float]]:
        if not self.n_docs or k <= 0:
            return []
        scores = np.zeros(self.n_docs, dtype=np.float32)
        # First-occurrence order, not set order: float32 sums depend on the order
        # terms are added, and set order changes with PYTHONHASHSEED, so near-ties
        # could rank differently in two processes -- e.g. in the two model arms.
        for term in dict.fromkeys(query_tokens):
            entry = self._postings.get(term)
            if entry is None:
                continue
            ids, tfs, idf = entry
            scores[ids] += idf * tfs * (self.k1 + 1.0) / (tfs + self._norm[ids])

        nonzero = np.flatnonzero(scores)
        if nonzero.size == 0:
            return []
        k = min(k, nonzero.size)
        top = nonzero[np.argpartition(-scores[nonzero], k - 1)[:k]]
        top = top[np.argsort(-scores[top], kind="stable")]
        return [(int(i), float(scores[i])) for i in top]
