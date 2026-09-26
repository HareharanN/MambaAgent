import json
from pathlib import Path

import numpy as np
import pytest

from mambaagent.edits import is_test_path
from mambaagent.index import HashEmbedder, RepoIndex, make_embedder
from mambaagent.lexical import BM25, code_tokens, stem
from mambaagent.retrieval import Retriever


class CountingEmbedder(HashEmbedder):
    """Hash embedder that records how many texts it was asked to embed."""

    def __init__(self):
        super().__init__(128)
        self.calls = 0

    def encode(self, texts):
        self.calls += len(texts)
        return super().encode(texts)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "auth").mkdir()
    (tmp_path / "auth" / "login.py").write_text(
        "def check_password(user, password):\n    return user.password_hash == hash(password)\n"
    )
    (tmp_path / "billing.py").write_text(
        "def compute_invoice_total(items):\n    return sum(i.price for i in items)\n"
    )
    (tmp_path / "Parser.java").write_text(
        "class ConfigParser {\n    void parseConfig() {\n        int x = 1;\n    }\n}\n"
    )
    (tmp_path / ".git").mkdir()
    (tmp_path / ".git" / "junk.py").write_text("def should_not_be_indexed(): pass\n")
    (tmp_path / "blob.py").write_bytes(b"\x00\x01binary")
    return tmp_path


def test_code_tokens_split_identifiers():
    toks = code_tokens("parseConfig(user_name) HTTPServer")
    assert {"parseconfig", "parse", "config", "user_name", "user", "name"} <= set(toks)
    assert "http" in toks and "server" in toks


def test_bm25_ranks_matching_document_first():
    bm = BM25([["alpha", "beta"], ["gamma", "delta"], ["alpha", "alpha", "gamma"]])
    hits = bm.search(["gamma"], 3)
    assert {i for i, _ in hits} == {1, 2}
    assert bm.search(["nothing"], 3) == []
    assert bm.search([], 3) == []


def test_index_skips_ignored_dirs_and_binaries(repo, tmp_path_factory):
    idx = RepoIndex.build(repo, HashEmbedder(64), cache_dir=tmp_path_factory.mktemp("c"))
    paths = {c.path for c in idx.chunks}
    assert paths == {"auth/login.py", "billing.py", "Parser.java"}
    assert idx.vectors.shape == (len(idx.chunks), 64)
    assert np.allclose(np.linalg.norm(idx.vectors, axis=1), 1.0, atol=1e-5)


def test_incremental_rebuild_reembeds_only_changed_files(repo, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    emb = CountingEmbedder()
    first = RepoIndex.build(repo, emb, cache_dir=cache)
    assert not first.stats.from_cache and emb.calls == len(first.chunks)

    emb.calls = 0
    second = RepoIndex.build(repo, emb, cache_dir=cache)
    assert second.stats.from_cache and emb.calls == 0
    assert [c.id for c in second.chunks] == [c.id for c in first.chunks]

    (repo / "billing.py").write_text("def refund(order):\n    return -order.total\n")
    third = RepoIndex.build(repo, emb, cache_dir=cache)
    assert third.stats.files_reembedded == 1
    assert emb.calls == sum(c.path == "billing.py" for c in third.chunks)
    assert any("refund" in c.text for c in third.chunks)


def test_deleted_file_leaves_index(repo, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    RepoIndex.build(repo, HashEmbedder(64), cache_dir=cache)
    (repo / "billing.py").unlink()
    idx = RepoIndex.build(repo, HashEmbedder(64), cache_dir=cache)
    assert "billing.py" not in {c.path for c in idx.chunks}


def test_embedder_change_invalidates_cache(repo, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    RepoIndex.build(repo, HashEmbedder(64), cache_dir=cache)
    idx = RepoIndex.build(repo, HashEmbedder(32), cache_dir=cache)
    assert not idx.stats.from_cache and idx.vectors.shape[1] == 32


def test_corrupt_cache_is_rebuilt(repo, tmp_path_factory):
    cache = tmp_path_factory.mktemp("cache")
    RepoIndex.build(repo, HashEmbedder(64), cache_dir=cache)
    manifest = json.loads((cache / "manifest.json").read_text())
    manifest["n_chunks"] += 7
    (cache / "manifest.json").write_text(json.dumps(manifest))
    idx = RepoIndex.build(repo, HashEmbedder(64), cache_dir=cache)
    assert not idx.stats.from_cache


@pytest.mark.parametrize("mode", ["dense", "lexical", "hybrid"])
def test_retriever_finds_the_relevant_file(repo, tmp_path_factory, mode):
    idx = RepoIndex.build(repo, HashEmbedder(256), cache_dir=tmp_path_factory.mktemp("c"))
    hits = Retriever(idx, mode=mode).search("fix check_password in auth login", 2)
    assert hits and hits[0].chunk.path == "auth/login.py"


def test_hybrid_matches_camel_case_from_snake_query(repo, tmp_path_factory):
    idx = RepoIndex.build(repo, HashEmbedder(256), cache_dir=tmp_path_factory.mktemp("c"))
    hits = Retriever(idx, mode="lexical").search("parse config", 1)
    assert hits[0].chunk.path == "Parser.java"


def test_max_per_file_and_overlap(tmp_path, tmp_path_factory):
    body = "\n".join(f"def f{i}():\n    return {i}\n" for i in range(40))
    (tmp_path / "many.py").write_text(body)
    (tmp_path / "other.py").write_text("def f1():\n    return 'other'\n")
    idx = RepoIndex.build(tmp_path, HashEmbedder(64), cache_dir=tmp_path_factory.mktemp("c"))
    hits = Retriever(idx, mode="lexical", max_per_file=1).search("f1 return", 5)
    assert sum(h.chunk.path == "many.py" for h in hits) <= 1


def test_file_text_blocks_path_escape(repo, tmp_path_factory):
    idx = RepoIndex.build(repo, HashEmbedder(64), cache_dir=tmp_path_factory.mktemp("c"))
    assert idx.file_text("billing.py").startswith("def compute_invoice_total")
    assert idx.file_text("../../etc/passwd") is None


def test_make_embedder_hash():
    assert make_embedder("hash").name == "hash-512"
    assert make_embedder("hash-64").encode(["x y"]).shape == (1, 64)


# ------------------------------------------------------------------ natural-language queries

DEMO = Path(__file__).resolve().parents[1] / "examples" / "demo_repo"


@pytest.mark.parametrize("a,b", [("discounted", "discount"), ("prices", "price"),
                                 ("parsing", "parse"), ("values", "value"),
                                 ("classes", "class")])
def test_stem_collapses_inflections(a, b):
    assert stem(a) == stem(b)


def test_stopwords_do_not_match_split_identifiers():
    toks = code_tokens("prices come out wrong")
    assert "out" not in toks and "wrong" not in toks and "pric" in toks


@pytest.mark.parametrize("query", [
    "discounted prices come out wrong",
    "apply_discount returns the discount amount instead of the reduced price",
])
def test_demo_repo_top_code_file_is_pricing(query, tmp_path):
    idx = RepoIndex.build(DEMO, HashEmbedder(256), cache_dir=tmp_path)
    hits = Retriever(idx).search(query, 5)
    code = [h.chunk.path for h in hits if not is_test_path(h.chunk.path)]
    assert code[0] == "inventory/pricing.py"
