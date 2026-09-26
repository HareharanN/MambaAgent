import pytest

from mambaagent.chunking import Chunk
from mambaagent.edits import (
    EditError,
    FileEdit,
    apply_edits,
    check_elision,
    is_test_path,
    normalize_path,
    parse_edits,
    revert,
    unified_diff,
)
from mambaagent.packing import Feedback, PromptBudgetError, PromptPacker
from mambaagent.prompts import FORMATS, code_block, fence_for
from mambaagent.retrieval import Hit
from mambaagent.tokens import HeuristicCounter


def hit(path, text, start=1):
    n = len(text.splitlines())
    return Hit(Chunk(path, start, start + n - 1, text), 1.0)


# ------------------------------------------------------------------ packing

def test_pack_includes_editable_task_and_excerpts():
    packer = PromptPacker(HeuristicCounter(), budget=4000, max_new_tokens=500)
    p = packer.pack("fix the bug", [hit("b.py", "def helper(): pass")],
                    {"a.py": "def main():\n    return 1\n"})
    assert p.editable == ["a.py"] and p.excerpts == ["b.py:1-1"]
    assert "EDITABLE" in p.user and "## Task\nfix the bug" in p.user
    assert p.tokens <= packer.available + 64


def test_pack_skips_excerpt_of_file_already_shown_in_full():
    packer = PromptPacker(HeuristicCounter(), budget=4000, max_new_tokens=500)
    p = packer.pack("t", [hit("a.py", "def main(): pass")], {"a.py": "def main(): pass\n"})
    assert p.excerpts == []


def test_pack_drops_excerpts_that_do_not_fit():
    packer = PromptPacker(HeuristicCounter(), budget=1500, max_new_tokens=500)
    big = "x = 1\n" * 1000  # ~1,700 tokens against ~950 available
    p = packer.pack("t", [hit("big.py", big), hit("small.py", "y = 2")], {})
    assert "big.py:1-1000" in p.dropped and p.excerpts == ["small.py:1-1"]


def test_pack_raises_when_no_editable_file_fits():
    packer = PromptPacker(HeuristicCounter(), budget=1000, max_new_tokens=500)
    with pytest.raises(PromptBudgetError):
        packer.pack("t", [], {"huge.py": "z = 0\n" * 2000})


def test_feedback_keeps_the_tail_of_long_output():
    packer = PromptPacker(HeuristicCounter(), budget=8000, max_new_tokens=500, feedback_tokens=50)
    output = "\n".join(f"noise line {i}" for i in range(500)) + "\nAssertionError: 2 != 3"
    history = [Feedback(1, "FILE: a.py\n```\nx\n```", output, "AssertionError: 2 != 3")]
    p = packer.pack("t", [], {"a.py": "x\n"}, history)
    assert "AssertionError: 2 != 3" in p.user and "noise line 0\n" not in p.user
    assert p.sections["feedback"] > 0


def test_earlier_attempts_are_summarised_not_repeated():
    packer = PromptPacker(HeuristicCounter(), budget=8000, max_new_tokens=500)
    history = [Feedback(i, f"RESPONSE_{i}", "out", f"summary {i}") for i in (1, 2, 3)]
    p = packer.pack("t", [], {"a.py": "x\n"}, history)
    assert "Attempt 1 failed: summary 1" in p.user and "Attempt 2 failed: summary 2" in p.user
    assert "RESPONSE_3" in p.user and "RESPONSE_1" not in p.user


def test_budget_validation():
    with pytest.raises(ValueError):
        PromptPacker(HeuristicCounter(), budget=100, max_new_tokens=100)


# ------------------------------------------------------------------ prompts

def test_render_is_safe_with_braces():
    code = "int main() { return f\"{x}\"; }"
    out = FORMATS["chatml"].render("sys {user}", code)
    assert code in out and out.startswith("<|im_start|>system\nsys {user}")


def test_fence_grows_past_inner_backticks():
    assert fence_for("plain") == "```"
    assert fence_for("has ``` inside") == "````"
    assert code_block("a ```` b").startswith("`````")


# ------------------------------------------------------------------ edits

def test_parse_single_and_multiple_blocks():
    text = "FILE: a.py\n```python\nx = 1\n```\n\n### FILE: `pkg/b.py`\n```\ny = 2\n```"
    edits = parse_edits(text)
    assert edits == [FileEdit("a.py", "x = 1\n"), FileEdit("pkg/b.py", "y = 2\n")]


def test_parse_tolerates_bold_headers_and_longer_fences():
    text = "**FILE: c.py**\n````python\ns = '```'\n````"
    assert parse_edits(text) == [FileEdit("c.py", "s = '```'\n")]


def test_later_block_for_same_path_wins():
    text = "FILE: a.py\n```\nold\n```\nFILE: a.py\n```\nnew\n```"
    assert parse_edits(text) == [FileEdit("a.py", "new\n")]


def test_fallback_to_single_code_block():
    assert parse_edits("Here you go:\n```python\nfixed()\n```", "a.py") == [
        FileEdit("a.py", "fixed()\n")]
    with pytest.raises(EditError):
        parse_edits("```\none\n```\n```\ntwo\n```", "a.py")


@pytest.mark.parametrize("text,needle", [
    ("no blocks here", "no file blocks"),
    ("FILE: a.py\nx = 1", "fenced code block"),
    ("FILE: a.py\n```python\nx = 1\n", "never closed"),
])
def test_parse_errors_are_model_facing(text, needle):
    with pytest.raises(EditError, match=needle):
        parse_edits(text)


@pytest.mark.parametrize("bad", ["../etc/passwd", "/abs/path.py", "C:/win.py", "a/../../b", ""])
def test_path_traversal_is_rejected(bad):
    with pytest.raises(EditError):
        normalize_path(bad)


def test_normalize_path():
    assert normalize_path("./src\\app.py") == "src/app.py"


def test_elision_detected_only_when_file_shrinks():
    original = "def a():\n    pass\n" * 50
    with pytest.raises(EditError, match="elide"):
        check_elision(FileEdit("m.py", "def a():\n    pass\n# ... rest of the code unchanged\n"),
                      original)
    check_elision(FileEdit("m.py", original + "# rest of the file is tests\n"), original)
    check_elision(FileEdit("new.py", "# rest of the code\n"), None)


def test_apply_revert_roundtrip(tmp_path):
    src, work = tmp_path / "src", tmp_path / "work"
    src.mkdir(), work.mkdir()
    (src / "a.py").write_text("original\n")
    (work / "a.py").write_text("original\n")
    touched = apply_edits(work, [FileEdit("a.py", "changed\n"), FileEdit("n/new.py", "new\n")])
    assert (work / "a.py").read_text() == "changed\n" and (work / "n/new.py").exists()
    revert(work, src, touched)
    assert (work / "a.py").read_text() == "original\n" and not (work / "n/new.py").exists()


def test_unified_diff_marks_new_files():
    diff = unified_diff({"a.py": "x\n", "b.py": None},
                        [FileEdit("a.py", "y\n"), FileEdit("b.py", "z\n")])
    assert "--- a/a.py" in diff and "-x" in diff and "+y" in diff
    assert "--- /dev/null" in diff and "+++ b/b.py" in diff


@pytest.mark.parametrize("path,expected", [
    ("tests/test_a.py", True), ("test_a.py", True), ("pkg/test_x.py", True),
    ("a_test.go", True), ("src/FooTest.java", True), ("src/FooTests.cs", True),
    ("web/app.test.ts", True), ("src/test/java/A.java", True), ("__tests__/x.js", True),
    ("stats.py", False), ("latest.py", False), ("contest.py", False),
    ("src/main/java/Latest.java", False), ("testing_utils.py", False),
])
def test_is_test_path(path, expected):
    assert is_test_path(path) is expected


def test_full_history_compacts_oldest_first_when_budget_is_tight():
    # ~246 tokens per full attempt against ~660 of room: at most two fit.
    packer = PromptPacker(HeuristicCounter(), budget=1400, max_new_tokens=500, history="full")
    history = [Feedback(i, f"RESPONSE_{i} " + "x " * 400, "out", f"summary {i}")
               for i in (1, 2, 3, 4)]
    p = packer.pack("t", [], {"a.py": "x\n"}, history)
    assert p.tokens <= packer.available + 64
    assert "RESPONSE_4" in p.user                   # newest kept in full
    assert "Attempt 1 failed: summary 1" in p.user  # oldest compacted
    assert 1 <= p.history_full < 4


def test_editable_file_is_never_crowded_out_by_feedback():
    packer = PromptPacker(HeuristicCounter(), budget=2000, max_new_tokens=500, history="full")
    history = [Feedback(i, "y " * 2000, "z " * 2000, f"s{i}") for i in (1, 2, 3)]
    p = packer.pack("t", [], {"a.py": "def keep_me():\n    pass\n"}, history)
    assert p.editable == ["a.py"] and "keep_me" in p.user


def test_unknown_history_mode_rejected():
    with pytest.raises(ValueError):
        PromptPacker(HeuristicCounter(), 4000, 500, history="everything")


def test_error_feedback_hides_previous_code():
    history = [Feedback(1, "PREVIOUS_CODE_MARKER", "AssertionError: 1 != 2", "AssertionError")]
    for mode, shown in (("attempt", True), ("error", False)):
        packer = PromptPacker(HeuristicCounter(), 4000, 500, feedback=mode)
        user = packer.pack("t", [], {"a.py": "x\n"}, history).user
        assert ("PREVIOUS_CODE_MARKER" in user) is shown
        assert "AssertionError: 1 != 2" in user  # the error is always there
    with pytest.raises(ValueError):
        PromptPacker(HeuristicCounter(), 4000, 500, feedback="silent")


def test_feedback_none_is_the_no_feedback_control():
    history = [Feedback(1, "PREVIOUS_CODE", "AssertionError: 1 != 2", "AssertionError")]
    packer = PromptPacker(HeuristicCounter(), 4000, 500, feedback="none")
    user = packer.pack("t", [], {"a.py": "x\n"}, history).user
    # A retry must be indistinguishable from the first attempt.
    assert "PREVIOUS_CODE" not in user and "AssertionError" not in user
    assert "Previous attempts" not in user
    assert user == packer.pack("t", [], {"a.py": "x\n"}, []).user
