import pytest

from mambaagent.chunking import ChunkConfig, _brace_boundaries, chunk_file, language_for

PY = '''import os

CONST = 1


@decorator
def alpha(x):
    return x + 1


class Beta:
    """Doc."""

    def one(self):
        return 1

    def two(self):
        return 2


def gamma():
    pass
'''


def test_language_detection():
    assert language_for("a/b.py") == "python"
    assert language_for("X.JAVA") == "java"
    assert language_for("README.md") == "text"


def test_python_chunks_cover_file_and_name_symbols():
    chunks = chunk_file("m.py", PY, ChunkConfig(max_lines=8))
    assert chunks[0].start_line == 1
    assert chunks[-1].end_line == len(PY.splitlines())
    symbols = " ".join(c.symbol for c in chunks)
    assert "def alpha" in symbols and "class Beta" in symbols and "def gamma" in symbols


def test_decorator_is_kept_with_function():
    chunks = chunk_file("m.py", PY, ChunkConfig(max_lines=4))
    alpha = next(c for c in chunks if "def alpha" in c.symbol)
    assert alpha.text.lstrip().startswith("@decorator")


def test_oversized_class_splits_into_methods():
    chunks = chunk_file("m.py", PY, ChunkConfig(max_lines=4))
    symbols = [c.symbol for c in chunks]
    assert any("Beta.one" in s for s in symbols)
    assert any("Beta.two" in s for s in symbols)


def test_small_units_merge_up_to_the_cap():
    merged = chunk_file("m.py", PY, ChunkConfig(max_lines=200))
    assert len(merged) == 1


def test_syntax_error_falls_back_to_windows():
    bad = "def broken(:\n" + "x = 1\n" * 50
    chunks = chunk_file("bad.py", bad, ChunkConfig(max_lines=20, overlap=5))
    assert len(chunks) > 1
    assert all(c.n_lines <= 20 for c in chunks)
    assert chunks[1].start_line < chunks[0].end_line + 1  # overlap


def test_brace_lexer_ignores_braces_in_strings_and_comments():
    src = '''class A {
    String s = "}}}{{{";
    char c = '}';
    // } comment brace
    /* } block
       } */
    void m() {
        String t = """
            }}
            """;
    }
}
'''
    # Only the method body (depth 2 -> 1) and the class (1 -> 0) close blocks.
    assert _brace_boundaries(src) == [11, 12]


def test_java_chunking_splits_on_member_boundaries():
    methods = "\n".join(f"    void m{i}() {{\n        int x = {i};\n    }}" for i in range(30))
    src = f"public class Big {{\n{methods}\n}}\n"
    chunks = chunk_file("Big.java", src, ChunkConfig(max_lines=20))
    assert len(chunks) > 1
    assert all(c.n_lines <= 20 for c in chunks)
    assert "void m0()" in chunks[0].text


def test_max_chars_is_respected():
    src = "\n".join("x" * 300 for _ in range(100))
    chunks = chunk_file("data.txt", src, ChunkConfig(max_lines=80, max_chars=2000, overlap=0))
    assert all(len(c.text) <= 2000 for c in chunks)


def test_empty_file_has_no_chunks():
    assert chunk_file("e.py", "") == []


def test_blank_only_gaps_are_dropped():
    src = "def a():\n    pass\n\n\n\n\ndef b():\n    pass\n"
    chunks = chunk_file("g.py", src, ChunkConfig(max_lines=2))
    assert all(c.text.strip() for c in chunks)


def test_line_windows_ignore_python_structure():
    cfg = ChunkConfig(max_lines=4, overlap=1, python="lines")
    chunks = chunk_file("m.py", PY, cfg)
    n = len(PY.splitlines())
    covered = {i for c in chunks for i in range(c.start_line, c.end_line + 1)}
    assert covered == set(range(1, n + 1))
    assert all(c.symbol == "" and c.n_lines <= 4 for c in chunks)
    assert [c.id for c in chunks] != [c.id for c in chunk_file("m.py", PY,
                                                               ChunkConfig(max_lines=4, overlap=1))]


def test_chunking_option_keeps_the_default_key_and_separates_the_ablation():
    # The key every published index was built under.
    assert ChunkConfig().key() == "979e54099858"
    assert ChunkConfig(python="lines").key() != ChunkConfig().key()
    with pytest.raises(ValueError):
        ChunkConfig(python="line")
