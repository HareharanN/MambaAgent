"""Repository index: chunks, dense vectors, and a lexical BM25 index.

Built once per repository and cached on disk. Rebuilds are incremental: a file
whose content hash is unchanged keeps its cached chunks and vectors, so
re-indexing after an edit re-embeds only the files that changed.

Dense search uses FAISS when installed and exact numpy inner product otherwise;
both are exact, and at repository scale the difference is only speed.
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
import tempfile
import zlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np

from .chunking import CHUNKER_VERSION, LANGUAGES, Chunk, ChunkConfig, chunk_file
from .lexical import BM25, code_tokens

log = logging.getLogger(__name__)

INDEX_VERSION = 1

DEFAULT_IGNORE_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv", "venv", "env",
    ".tox", ".mypy_cache", ".pytest_cache", ".ruff_cache", "build", "dist",
    "target", ".idea", ".vscode", ".gradle", "site-packages", ".mambaagent",
})


# ------------------------------------------------------------------ embedders

class Embedder(Protocol):
    name: str

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return an (n, dim) float32 array of L2-normalised rows."""


def _normalise(mat: np.ndarray) -> np.ndarray:
    mat = np.asarray(mat, dtype=np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(norms, 1e-12)


class HashEmbedder:
    """Dependency-free hashed bag-of-identifiers embedding.

    Useful offline and in tests. It is a lexical signal in vector form, so in
    hybrid mode it adds little over BM25; use a real model for semantics.
    """

    def __init__(self, dim: int = 512) -> None:
        self.dim = dim
        self.name = f"hash-{dim}"

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            for tok in code_tokens(text):
                out[row, zlib.crc32(tok.encode()) % self.dim] += 1.0
        np.log1p(out, out=out)
        return _normalise(out)


class SentenceTransformerEmbedder:
    """sentence-transformers model, loaded lazily on first use."""

    def __init__(self, model_name: str, batch_size: int = 64, device: str | None = None) -> None:
        self.name = model_name
        self.batch_size = batch_size
        self.device = device
        self._model = None

    @property
    def model(self):
        if self._model is None:
            from sentence_transformers import SentenceTransformer
            log.info("loading embedding model %s", self.name)
            self._model = SentenceTransformer(self.name, device=self.device)
        return self._model

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 1), dtype=np.float32)
        vecs = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True,
            convert_to_numpy=True, show_progress_bar=len(texts) > 512,
        )
        return np.asarray(vecs, dtype=np.float32)


def make_embedder(name: str) -> Embedder:
    """``hash`` / ``hash-<dim>`` for the offline embedder, else a sentence-transformers id."""
    if name == "hash" or name.startswith("hash-"):
        dim = int(name.split("-", 1)[1]) if "-" in name else 512
        return HashEmbedder(dim)
    return SentenceTransformerEmbedder(name)


# ------------------------------------------------------------------ scanning

@dataclass(frozen=True)
class ScanConfig:
    extensions: frozenset[str] = frozenset(LANGUAGES)
    ignore_dirs: frozenset[str] = DEFAULT_IGNORE_DIRS
    max_file_bytes: int = 1_000_000


def scan_repo(root: Path, cfg: ScanConfig) -> Iterator[Path]:
    """Yield indexable source files in deterministic order."""
    root = root.resolve()
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = sorted(
            d for d in dirnames if d not in cfg.ignore_dirs and not d.startswith(".")
        )
        for name in sorted(filenames):
            path = Path(dirpath, name)
            if path.suffix.lower() not in cfg.extensions or path.is_symlink():
                continue
            try:
                if path.stat().st_size <= cfg.max_file_bytes:
                    yield path
            except OSError:
                continue


def read_source(path: Path) -> str | None:
    """Decoded file text, or None for binary or unreadable files."""
    try:
        data = path.read_bytes()
    except OSError:
        return None
    if b"\x00" in data[:8192]:
        return None
    return data.decode("utf-8", errors="replace")


def default_cache_dir(root: Path) -> Path:
    base = Path(os.environ.get("MAMBAAGENT_CACHE", Path.home() / ".cache" / "mambaagent"))
    return base / hashlib.sha1(str(root.resolve()).encode()).hexdigest()[:16]


def _atomic_write(path: Path, write) -> None:
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(fd, "wb") as fh:
            write(fh)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise


# ------------------------------------------------------------------ index

@dataclass
class BuildStats:
    files: int
    files_reembedded: int
    chunks: int
    from_cache: bool


class RepoIndex:
    """Searchable view of one repository."""

    def __init__(self, root: Path, chunks: list[Chunk], vectors: np.ndarray,
                 embedder: Embedder) -> None:
        self.root = root.resolve()
        self.chunks = chunks
        self.vectors = np.ascontiguousarray(vectors, dtype=np.float32)
        self.embedder = embedder
        self.bm25 = BM25(code_tokens(c.embedding_text()) for c in chunks)
        self._faiss = None
        if len(chunks):
            try:
                import faiss  # type: ignore

                self._faiss = faiss.IndexFlatIP(self.vectors.shape[1])
                self._faiss.add(self.vectors)
            except ImportError:
                log.debug("faiss not installed; using numpy inner product")
        self.stats: BuildStats | None = None

    # -------------------------------------------------------------- build

    @classmethod
    def build(cls, root: Path, embedder: Embedder, *, scan: ScanConfig | None = None,
              chunking: ChunkConfig | None = None, cache_dir: Path | None = None,
              rebuild: bool = False) -> RepoIndex:
        root = Path(root).resolve()
        if not root.is_dir():
            raise FileNotFoundError(f"not a directory: {root}")
        scan = scan or ScanConfig()
        chunking = chunking or ChunkConfig()
        cache_dir = Path(cache_dir) if cache_dir else default_cache_dir(root)
        cache_dir.mkdir(parents=True, exist_ok=True)

        current: dict[str, tuple[Path, str]] = {}
        for path in scan_repo(root, scan):
            data = path.read_bytes()
            current[path.relative_to(root).as_posix()] = (path, hashlib.sha1(data).hexdigest())

        signature = {
            "index_version": INDEX_VERSION, "chunker_version": CHUNKER_VERSION,
            "chunk_config": chunking.key(), "embedder": embedder.name,
        }
        cached = None if rebuild else cls._load_cache(cache_dir, signature)

        reuse_chunks: list[Chunk] = []
        reuse_vecs: list[np.ndarray] = []
        stale: list[str] = []
        if cached is not None:
            old_files, old_chunks, old_vecs = cached
            keep = {p for p, (_, h) in current.items() if old_files.get(p) == h}
            for i, ch in enumerate(old_chunks):
                if ch.path in keep:
                    reuse_chunks.append(ch)
                    reuse_vecs.append(old_vecs[i])
            stale = sorted(p for p in current if p not in keep)
        else:
            stale = sorted(current)

        new_chunks: list[Chunk] = []
        for rel in stale:
            text = read_source(current[rel][0])
            if text is not None:
                new_chunks.extend(chunk_file(rel, text, chunking))
        new_vecs = embedder.encode([c.embedding_text() for c in new_chunks]) if new_chunks else None

        pairs = list(zip(reuse_chunks, reuse_vecs, strict=True))
        if new_vecs is not None:
            pairs.extend(zip(new_chunks, new_vecs, strict=True))
        pairs.sort(key=lambda cv: (cv[0].path, cv[0].start_line))

        chunks = [c for c, _ in pairs]
        vectors = (np.stack([v for _, v in pairs]).astype(np.float32)
                   if pairs else np.zeros((0, 1), dtype=np.float32))

        changed = cached is None or bool(stale) or len(cached[0]) != len(current)
        if changed:
            cls._save_cache(cache_dir, signature, {p: h for p, (_, h) in current.items()},
                            chunks, vectors)

        index = cls(root, chunks, vectors, embedder)
        index.stats = BuildStats(len(current), len(stale), len(chunks), not changed)
        log.info("indexed %d files, %d chunks (%d files re-embedded)",
                 len(current), len(chunks), len(stale))
        return index

    @staticmethod
    def _load_cache(cache_dir: Path, signature: dict):
        manifest_p = cache_dir / "manifest.json"
        chunks_p, vecs_p = cache_dir / "chunks.jsonl", cache_dir / "vectors.npy"
        if not (manifest_p.exists() and chunks_p.exists() and vecs_p.exists()):
            return None
        try:
            manifest = json.loads(manifest_p.read_text())
            if any(manifest.get(k) != v for k, v in signature.items()):
                log.info("index cache is from a different configuration; rebuilding")
                return None
            chunks = []
            with chunks_p.open(encoding="utf-8") as fh:
                for line in fh:
                    d = json.loads(line)
                    chunks.append(Chunk(d["path"], d["start"], d["end"], d["text"], d["symbol"]))
            vecs = np.load(vecs_p)
            if len(chunks) != manifest.get("n_chunks") or len(vecs) != len(chunks):
                log.warning("index cache is inconsistent; rebuilding")
                return None
            return manifest["files"], chunks, vecs
        except (OSError, ValueError, KeyError) as exc:
            log.warning("could not read index cache (%s); rebuilding", exc)
            return None

    @staticmethod
    def _save_cache(cache_dir: Path, signature: dict, files: dict[str, str],
                    chunks: list[Chunk], vectors: np.ndarray) -> None:
        def write_chunks(fh):
            for c in chunks:
                row = {"path": c.path, "start": c.start_line, "end": c.end_line,
                       "symbol": c.symbol, "text": c.text}
                fh.write((json.dumps(row, ensure_ascii=False) + "\n").encode("utf-8"))

        _atomic_write(cache_dir / "chunks.jsonl", write_chunks)
        _atomic_write(cache_dir / "vectors.npy", lambda fh: np.save(fh, vectors))
        manifest = {**signature, "n_chunks": len(chunks), "files": files}
        # Manifest last: a crash before this line leaves an inconsistent cache,
        # which _load_cache detects and rebuilds.
        _atomic_write(cache_dir / "manifest.json",
                      lambda fh: fh.write(json.dumps(manifest, indent=1).encode()))

    # -------------------------------------------------------------- search

    def dense_search(self, query: str, k: int) -> list[tuple[int, float]]:
        if not self.chunks or k <= 0:
            return []
        q = self.embedder.encode([query])[0].astype(np.float32)
        k = min(k, len(self.chunks))
        if self._faiss is not None:
            scores, ids = self._faiss.search(q[None, :], k)
            return [(int(i), float(s)) for i, s in zip(ids[0], scores[0], strict=True) if i >= 0]
        sims = self.vectors @ q
        top = np.argpartition(-sims, k - 1)[:k]
        top = top[np.argsort(-sims[top], kind="stable")]
        return [(int(i), float(sims[i])) for i in top]

    def lexical_search(self, query: str, k: int) -> list[tuple[int, float]]:
        return self.bm25.search(code_tokens(query), k)

    def file_text(self, rel_path: str) -> str | None:
        path = (self.root / rel_path).resolve()
        if not path.is_relative_to(self.root) or not path.is_file():
            return None
        return read_source(path)
