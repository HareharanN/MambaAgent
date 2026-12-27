"""Mutation engine and repository-repair harness.

The end-to-end tests build a small but real repository — a library package and
a unittest suite — so the mutate/validate/repair cycle is exercised against
actual test execution rather than a stub.
"""

import json
import sys
import textwrap
from dataclasses import asdict

import pytest
from test_cli import FakeVLLM

from mambaagent.agent import AgentConfig
from mambaagent.evals.mutations import Mutation, find_mutations, sample_mutations
from mambaagent.evals.repofix import (
    RepoSpec,
    Settings,
    bug_report,
    build_tasks,
    describe,
    evaluate,
    format_summary,
    scrub_paths,
    summarize,
)
from mambaagent.index import HashEmbedder
from mambaagent.sandbox import ExecResult, LocalSandbox

LIB = '''"""Small statistics helpers."""


def mean(values):
    """Arithmetic mean of a non-empty sequence."""
    return sum(values) / len(values)


def clamp(value, low, high):
    if value < low:
        return low
    if value > high:
        return high
    return value


def is_small(n):
    return n < 10 and n >= 0


def running_total(values):
    total = 0
    out = []
    for v in values:
        total = total + v
        out.append(total)
    return out
'''

TEXT = '''"""Small text helpers."""


def truncate(text, width):
    if len(text) <= width:
        return text
    return text[:width - 3] + "..."


def initials(name):
    return "".join(part[0] for part in name.split() if part)
'''

TESTS = '''import unittest

from statkit.core import clamp, is_small, mean, running_total
from statkit.text import initials, truncate


class TestCore(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([2, 4, 6]), 4)

    def test_clamp(self):
        self.assertEqual(clamp(5, 1, 3), 3)
        self.assertEqual(clamp(0, 1, 3), 1)
        self.assertEqual(clamp(2, 1, 3), 2)

    def test_is_small(self):
        self.assertTrue(is_small(0))
        self.assertTrue(is_small(9))
        self.assertFalse(is_small(10))
        self.assertFalse(is_small(-1))

    def test_running_total(self):
        self.assertEqual(running_total([1, 2, 3]), [1, 3, 6])
        self.assertEqual(running_total([]), [])

    def test_truncate(self):
        self.assertEqual(truncate("abc", 5), "abc")
        self.assertEqual(truncate("abcdefgh", 5), "ab...")

    def test_initials(self):
        self.assertEqual(initials("ada lovelace"), "al")
        self.assertEqual(initials(""), "")
'''

TEST_CMD = "python -m unittest discover -s tests -t ."


class PySandbox(LocalSandbox):
    """Runs the harness's 'python' with this interpreter."""

    def run(self, workdir, command):
        return super().run(workdir, command.replace("python", sys.executable, 1))


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "statkit-repo"
    (root / "statkit").mkdir(parents=True)
    (root / "tests").mkdir()
    (root / "statkit" / "__init__.py").write_text("")
    (root / "statkit" / "core.py").write_text(LIB)
    (root / "statkit" / "text.py").write_text(TEXT)
    (root / "tests" / "__init__.py").write_text("")
    (root / "tests" / "test_core.py").write_text(TESTS)
    return root


# ------------------------------------------------------------------ mutations

def test_mutations_are_surgical():
    src = "def f(a, b):\n    return a + b\n"
    muts = find_mutations("f.py", src)
    add = next(m for m in muts if m.kind == "arithmetic")
    assert add.old == "+" and add.new == "-" and add.symbol == "f"
    assert add.apply(src) == "def f(a, b):\n    return a - b\n"
    assert add.revert(add.apply(src)) == src


@pytest.mark.parametrize("src,kind,old,new", [
    ("x = a < b\n", "comparison", "<", "<="),
    ("x = a >= b\n", "comparison", ">=", ">"),
    ("x = a == b\n", "comparison", "==", "!="),
    ("x = a - b\n", "arithmetic", "-", "+"),
    ("x = a // b\n", "arithmetic", "//", "/"),
    ("x = a and b\n", "boolean", "and", "or"),
    ("x = 7\n", "constant", "7", "8"),
    ("x = True\n", "constant", "True", "False"),
])
def test_operator_catalogue(src, kind, old, new):
    mut = next(m for m in find_mutations("m.py", src) if m.kind == kind)
    assert (mut.old, mut.new) == (old, new)
    assert mut.apply(src) == src.replace(old, new, 1)


def test_negation_removes_keyword():
    src = "def f(x):\n    return not x\n"
    mut = next(m for m in find_mutations("m.py", src) if m.kind == "negation")
    assert mut.apply(src) == "def f(x):\n    return x\n"


def test_word_operators_do_not_match_inside_identifiers():
    # "and" appears inside "band"; "not" inside "nothing".
    src = "band = 1\nnothing = 2\nx = band and nothing\n"
    muts = [m for m in find_mutations("m.py", src) if m.kind == "boolean"]
    assert len(muts) == 1 and muts[0].line == 3
    assert muts[0].apply(src).endswith("x = band or nothing\n")


def test_unsafe_literals_are_skipped():
    # Hex, underscored and negative literals would not round-trip textually.
    src = "a = 0xFF\nb = 1_000\nc = -5\n"
    kinds = [m.old for m in find_mutations("m.py", src) if m.kind == "constant"]
    assert "0xFF" not in kinds and "1_000" not in kinds
    assert kinds == ["5"]  # the literal inside the unary minus, written plainly


def test_multiline_expressions_are_skipped():
    src = "x = (\n    a\n    + b\n)\n"
    assert not [m for m in find_mutations("m.py", src) if m.kind == "arithmetic"]


def test_mutation_rejects_mismatched_source():
    mut = Mutation("m.py", 1, 4, "<", "<=", "comparison", "")
    with pytest.raises(ValueError):
        mut.apply("x = a > b\n")


def test_syntax_errors_yield_nothing():
    assert find_mutations("bad.py", "def broken(:\n") == []


def test_sampling_skips_tests_and_spreads_across_files(repo):
    muts = sample_mutations(repo, per_file=1, total=20, seed=1)
    paths = [m.path for m in muts]
    assert paths and all("tests/" not in p for p in paths)
    assert len(set(paths)) == len(paths)  # per_file=1 means no repeats


# ------------------------------------------------------------------ issue text

def test_scrub_paths_hides_the_location_but_keeps_the_symptom():
    raw = textwrap.dedent("""\
        FAIL: test_clamp (tests.test_core.TestCore.test_clamp)
        Traceback (most recent call last):
          File "/tmp/x/tests/test_core.py", line 12, in test_clamp
            self.assertEqual(clamp(5, 1, 3), 3)
          File "/tmp/x/statkit/core.py", line 9, in clamp
            return low
        AssertionError: 1 != 3
        """)
    out = scrub_paths(raw)
    assert "core.py" not in out and "/tmp/x" not in out
    assert "AssertionError: 1 != 3" in out and "test_clamp" in out


# ------------------------------------------------------------------ building

def test_build_keeps_only_mutations_the_suite_catches(repo):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=3, candidates=25, per_file=8, seed=3, confirm=False)
    assert len(tasks) == 3
    for t in tasks:
        assert t.repo == "statkit"
        assert "tests/" not in t.mut.path
        assert t.failure.strip()
        assert "fix" in describe(t).lower() and t.failure in describe(t)


def test_build_skips_a_repository_whose_suite_already_fails(repo, capsys):
    (repo / "statkit" / "core.py").write_text(LIB.replace("/ len(values)", "/ 0"))
    tasks = build_tasks([RepoSpec("broken", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=2, candidates=4, confirm=False)
    assert tasks == []
    assert "baseline suite does not pass" in capsys.readouterr().err


def test_build_leaves_the_source_repository_untouched(repo):
    before = (repo / "statkit" / "core.py").read_text()
    build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                per_repo=2, candidates=8, per_file=8, seed=5, confirm=False)
    assert (repo / "statkit" / "core.py").read_text() == before


# ------------------------------------------------------------------ evaluation

def settings(url, **cfg):
    return Settings(base_url=url, model="m", fmt="chatml", tokenizer="server",
                    budget=8192, embedder="hash",
                    config=AgentConfig(max_new_tokens=1024, top_k=4, **cfg))


def block(path, body):
    return f"FILE: {path}\n```python\n{body}```\n"


def test_evaluate_scores_fix_and_localization(repo, tmp_path):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=1, candidates=25, per_file=8, seed=3, confirm=False)
    assert tasks, "expected at least one validated task"

    # First response edits the wrong file; later ones restore whichever file the
    # prompt says is editable. A positional queue desynchronises from the turns
    # as soon as the agent takes an extra one.
    lib = {"statkit/core.py": LIB, "statkit/text.py": TEXT}
    state = {"first": True}

    def answer(prompt):
        if state["first"]:
            state["first"] = False
            return block("statkit/__init__.py", "VERSION = '1'\n")
        for path, body in lib.items():
            if f"you may change is {path}" in prompt:
                return block(path, body)
        return "no edit"

    server = FakeVLLM(answer)
    out = tmp_path / "out"
    try:
        evaluate(tasks, settings(server.url), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()

    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 1 and rows[0]["success"] is True
    assert rows[0]["edited_bug_file"] is True
    assert rows[0]["bug_path"] == tasks[0].mut.path
    assert rows[0]["index_files"] >= 2

    s = summarize(out)
    assert s["n"] == 1 and s["fixed"] == 100.0 and s["located"] == 100.0
    assert "edited the bug's file" in format_summary(s)


def test_evaluate_records_a_task_it_never_locates(repo, tmp_path):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=1, candidates=25, per_file=8, seed=3, confirm=False)
    never = block("statkit/__init__.py", "VERSION = '1'\n")
    server = FakeVLLM([never] * 4)
    out = tmp_path / "out"
    try:
        evaluate(tasks, settings(server.url, max_retries=1), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()
    s = summarize(out)
    assert s["fixed"] == 0.0 and s["located"] == 0.0 and s["errors"] == 0


def test_evaluate_resumes(repo, tmp_path):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=2, candidates=25, per_file=8, seed=3, confirm=False)
    assert len(tasks) == 2
    out = tmp_path / "out"
    lib = {"statkit/core.py": LIB, "statkit/text.py": TEXT}
    server = FakeVLLM([block(tasks[0].mut.path, lib[tasks[0].mut.path])])
    try:
        # retries=0 pins this to exactly one request per task. Whether the edit
        # lands is the repair tests' business; this one is about resuming.
        evaluate(tasks[:1], settings(server.url, max_retries=0), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()

    server = FakeVLLM([block(tasks[1].mut.path, lib[tasks[1].mut.path])])
    try:
        evaluate(tasks, settings(server.url, max_retries=0), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
        assert len(server.requests) == 1  # the first task was not rerun
    finally:
        server.close()
    assert summarize(out)["n"] == 2


def test_summarize_is_empty_rather_than_crashing(tmp_path):
    assert summarize(tmp_path) == {"n": 0}
    assert format_summary(summarize(tmp_path)) == "no results"


def test_cli_build_then_evaluate(repo, tmp_path, monkeypatch, capsys):
    import mambaagent.evals.repofix as R

    monkeypatch.setattr(R, "_sandbox", lambda args: PySandbox(timeout=60))
    manifest = tmp_path / "tasks.jsonl"
    assert R.main(["--build", "--tasks", str(manifest), "--sandbox", "local",
                   "--repo", f"statkit={repo}::{TEST_CMD}",
                   "--per-repo", "2", "--candidates", "25", "--per-file", "8"]) == 0
    tasks = [json.loads(ln) for ln in manifest.read_text().splitlines()]
    assert len(tasks) == 2

    lib = {"statkit/core.py": LIB, "statkit/text.py": TEXT}

    def answer(prompt):
        """Rewrite whichever file the prompt says is editable, with its original.

        A positional queue desynchronises from the tasks as soon as the agent
        takes a second turn, which it may legitimately do when retrieval does
        not surface the buggy file first.
        """
        for path, body in lib.items():
            if f"you may change is {path}" in prompt:
                return block(path, body)
        return "no edit"

    server = FakeVLLM(answer)
    out = tmp_path / "out"
    try:
        code = R.main(["--tasks", str(manifest), "--out", str(out), "--sandbox", "local",
                       "--base-url", server.url, "--model", "m",
                       "--tokenizer", "server", "--embedder", "hash"])
    finally:
        server.close()
    assert code == 0
    assert "edited the bug's file" in capsys.readouterr().out

    # This test covers the CLI path: build a manifest, evaluate it, write the
    # results and the summary. It deliberately does not assert a fix rate --
    # that depends on whether retrieval surfaces the buggy file first, which is
    # what test_evaluate_scores_fix_and_localization pins down directly.
    summary = json.loads((out / "summary.json").read_text())
    assert summary["n"] == 2
    assert summary["errors"] == 0
    assert set(summary) >= {"fixed", "located", "fixed_given_located", "token_counters"}
    assert summary["token_counters"] == ["server:m"]
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 2
    assert all(r["bug_path"] and r["run_id"] for r in rows)


def test_cli_refuses_an_empty_manifest(tmp_path, capsys):
    import mambaagent.evals.repofix as R

    empty = tmp_path / "none.jsonl"
    empty.write_text("")
    assert R.main(["--tasks", str(empty), "--out", str(tmp_path / "o"),
                   "--base-url", "http://x", "--model", "m"]) == 2
    assert "run --build first" in capsys.readouterr().err


# ---------------------------------------------------------------- leak guards

PYTEST_OUTPUT = """\
    def date_convert(match, ymd=None):
        d = int(d)
>       d = datetime(y, m, d, H, M, S, u, tzinfo=tz)
E           ValueError: hour must be in 0..23

parse/__init__.py:271: ValueError
=========================== short test summary info ====================
FAILED tests/test_bugs.py::test_pm_handling - ValueError: hour must b...
1 failed, 96 passed, 1 skipped in 0.16s
"""

BUGGY_SOURCE = """\
def date_convert(match, ymd=None):
    d = int(d)
    d = datetime(y, m, d, H, M, S, u, tzinfo=tz)
    return d
"""


def test_summary_keeps_only_bug_report_lines():
    out = bug_report(PYTEST_OUTPUT, BUGGY_SOURCE)
    assert "ValueError: hour must be in 0..23" in out
    assert "test_pm_handling" in out
    assert "1 failed, 96 passed" in out


def test_summary_hides_the_buggy_file_and_line():
    out = bug_report(PYTEST_OUTPUT, BUGGY_SOURCE)
    assert "parse/__init__.py" not in out
    assert "271" not in out


def test_summary_contains_no_line_of_the_buggy_file():
    out = bug_report(PYTEST_OUTPUT, BUGGY_SOURCE)
    for line in BUGGY_SOURCE.splitlines():
        if len(line.strip()) > 12:
            assert line.strip() not in out


def test_summary_handles_unittest_output():
    text = ("FAIL: test_total (tests.test_core.CoreTest)\n"
            "AssertionError: 7 != 6\n"
            "Ran 4 tests in 0.01s\n"
            "FAILED (failures=1)\n")
    out = bug_report(text, "")
    assert "test_total" in out and "AssertionError: 7 != 6" in out


def test_summary_falls_back_when_nothing_matches():
    assert bug_report("something unrecognisable", "").strip()


def test_build_summary_issue_hides_location(repo):
    """End to end: a summary-format task must not name the mutated file."""
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=2, candidates=25,
                        per_file=8, seed=3, issue="summary", confirm=False)
    assert tasks, "fixture produced no tasks"
    for task in tasks:
        assert task.mutation["path"] not in task.failure
        assert str(task.mutation["line"]) not in task.failure


def test_summary_tasks_scrub_retry_feedback(repo):
    """The location must stay hidden on failing retries, not just on turn one.

    Without this the agent is handed the traceback after its first wrong edit,
    and the localization number measures nothing beyond the first turn.
    """
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=1, candidates=25,
                        per_file=8, seed=3, issue="summary", confirm=False)
    assert tasks and tasks[0].issue == "summary"
    task = tasks[0]
    guard = (repo / task.mutation["path"]).read_text()

    raw = (f'  File "{task.mutation["path"]}", line {task.mutation["line"]}\n'
           f'E   AssertionError: 7 != 6\n'
           f'FAILED tests/test_core.py::test_total - AssertionError\n')
    filtered = bug_report(raw, guard)
    assert task.mutation["path"] not in filtered
    assert "AssertionError: 7 != 6" in filtered


def test_traceback_tasks_keep_the_real_output(repo):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        PySandbox(timeout=60), per_repo=1, candidates=25,
                        per_file=8, seed=3, issue="traceback", confirm=False)
    assert tasks and tasks[0].issue == "traceback"
    assert len(tasks[0].failure) > len(bug_report(tasks[0].failure))


def test_cli_build_reads_a_repos_file(repo, tmp_path, monkeypatch):
    """setup.sh writes this file; the CLI must accept it instead of --repo."""
    import mambaagent.evals.repofix as R

    monkeypatch.setattr(R, "_sandbox", lambda args: PySandbox(timeout=60))
    listing = tmp_path / "repos.list"
    listing.write_text(f"# comment line\n\nstatkit={repo}::{TEST_CMD}\n")
    tasks = tmp_path / "tasks.jsonl"
    rc = R.main(["--build", "--tasks", str(tasks), "--repos-file", str(listing),
                 "--sandbox", "local", "--per-repo", "1", "--candidates", "20",
                 "--per-file", "8", "--issue", "summary"])
    assert rc == 0
    assert len([ln for ln in tasks.read_text().splitlines() if ln.strip()]) == 1


def test_cli_build_reports_a_missing_repos_file(tmp_path, capsys):
    import mambaagent.evals.repofix as R

    with pytest.raises(SystemExit):
        R.main(["--build", "--tasks", str(tmp_path / "t.jsonl"),
                "--repos-file", str(tmp_path / "absent.list")])
    assert "setup.sh" in capsys.readouterr().err


class FlakySandbox(PySandbox):
    """Fails the first run of each mutated tree, passes the confirmation run."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.seen: set[str] = set()

    def run(self, workdir, command):
        real = super().run(workdir, command)
        if real.ok:
            return real
        key = str(workdir)
        if key in self.seen:
            # Second look at the same tree: pretend the failure went away.
            return ExecResult(0, "ok", "", 0.01)
        self.seen.add(key)
        return real


def test_confirmation_discards_failures_that_do_not_reproduce(repo, capsys):
    """A suite that fails only sometimes must not become a task."""
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        FlakySandbox(timeout=60), per_repo=3, candidates=10,
                        per_file=8, seed=3, confirm=True)
    assert tasks == []
    assert "did not reproduce" in capsys.readouterr().err


class TimeoutSandbox(PySandbox):
    """Baseline passes; every mutated run reports a timeout."""

    def run(self, workdir, command):
        real = super().run(workdir, command)
        if real.ok:
            return real
        return ExecResult(-9, real.stdout, real.stderr, real.duration_s, True)


def test_timeouts_are_not_treated_as_caught_mutations(repo):
    """A timeout is infrastructure noise, not evidence the suite caught a bug."""
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)],
                        TimeoutSandbox(timeout=60), per_repo=3, candidates=10,
                        per_file=8, seed=3, confirm=False)
    assert tasks == []


# ------------------------------------------------------------------ region mode

def restore_clean(prompt):
    """A perfect model: any offered region that differs from the clean source is
    the bug; rewrite it with the clean lines. Fixes whenever the bug is in view."""
    from test_regions import regions_in
    clean = {"statkit/core.py": LIB, "statkit/text.py": TEXT}
    for n, path, body in regions_in(prompt):
        if path not in clean:
            continue
        lines = body.rstrip("\n").split("\n")
        start = int(prompt.split(f"### [{n}] {path}  lines ", 1)[1].split("-")[0])
        want = "\n".join(clean[path].splitlines()[start - 1:start - 1 + len(lines)])
        if want != "\n".join(lines):
            return f"EDIT [{n}]\n```python\n{want}\n```\n"
    return "I cannot see the bug."


def region_settings(url, **cfg):
    return Settings(base_url=url, model="m", fmt="chatml", tokenizer="server",
                    budget=8192, embedder="hash",
                    config=AgentConfig(max_new_tokens=1024, top_k=4, edit_unit="region",
                                       **cfg))


def test_region_mode_fixes_exactly_the_tasks_whose_bug_it_shows(repo, tmp_path):
    """With a perfect model, fixed == the bug's region was offered, task by task.

    Retrieval decides whether the bug is in view, so no fix rate is asserted;
    what the harness controls is that seeing the bug and fixing it coincide.
    """
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    assert len(tasks) == 4
    server = FakeVLLM(restore_clean)
    out = tmp_path / "out"
    try:
        evaluate(tasks, region_settings(server.url), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and not any(r["error"] for r in rows)
    for r in rows:
        assert r["edit_unit"] == "region"
        assert r["success"] == r["offered_bug_region"]
        assert r["edited_bug_region"] == r["offered_bug_region"]
        if r["retrieved"]:
            assert r["success_turn"] == 1
    s = summarize(out)
    assert s["edit_unit"] == ["region"] and s["errors"] == 0
    assert "edited the bug's region" in format_summary(s)


def test_dry_run_predicts_the_turn_one_offer(repo, tmp_path):
    """--localize-only must report exactly what a real run's turn 1 offers."""
    from mambaagent.evals.repofix import localize

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    server = FakeVLLM(restore_clean)
    try:
        evaluate(tasks, region_settings(server.url), tmp_path / "run",
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()
    real = {json.loads(ln)["task_id"]: json.loads(ln)["retrieved"]
            for ln in (tmp_path / "run" / "results.jsonl").read_text().splitlines()}
    dry = region_settings("")
    dry.tokenizer = None
    summary = localize(tasks, dry, HashEmbedder(128), tmp_path / "loc")
    rows = [json.loads(ln) for ln in (tmp_path / "loc" / "localize.jsonl").read_text()
            .splitlines()]
    assert {r["task_id"]: r["offered"] for r in rows} == real
    assert summary["n"] == 4
    for r in rows:
        if r["offered"]:
            assert r["region_depth"] is not None and r["region_depth"] <= 4


def test_line_window_dry_run_is_an_ablation_only(repo, tmp_path):
    """--chunking lines changes the index of a dry run, and no model run accepts it."""
    from mambaagent.evals.repofix import main

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=2, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    path = tmp_path / "tasks.jsonl"
    path.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))
    base = ["--tasks", str(path), "--embedder", "hash", "--tokenizer", "none"]
    for name in ("ast", "lines"):
        assert main([*base, "--localize-only", "--chunking", name,
                     "--out", str(tmp_path / name)]) == 0
    ast_rows, line_rows = ([json.loads(ln) for ln in
                            (tmp_path / d / "localize.jsonl").read_text().splitlines()]
                           for d in ("ast", "lines"))
    assert {r["chunking"] for r in ast_rows} == {"ast"}
    assert {r["chunking"] for r in line_rows} == {"lines"}
    for r in [*ast_rows, *line_rows]:
        assert len(r["ranked_regions"]) == len(r["ranked_tokens"])
        assert r["offered"] == (r["region_depth"] is not None and r["region_depth"] <= 6)
    with pytest.raises(SystemExit):
        main([*base, "--chunking", "lines", "--out", str(tmp_path / "run"),
              "--base-url", "http://localhost:1", "--model", "m"])


def test_oracle_proves_every_task_fixable(repo):
    from mambaagent.evals.repofix import oracle

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, confirm=False)
    rows = oracle(tasks, PySandbox(timeout=60))
    assert len(rows) == 4
    assert all(r["ok"] and r["restores_file"] for r in rows)


def test_oracle_catches_a_task_that_cannot_be_fixed(repo):
    """A 'bug' the suite never sees would pass the oracle trivially -- but a
    task whose clean code fails its own suite must be reported as unfixable."""
    from mambaagent.evals.repofix import oracle

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=1, candidates=25, per_file=8, seed=3, confirm=False)
    broken = tasks[0]
    broken.test_command = "python -c 'raise SystemExit(1)'"
    rows = oracle([broken], PySandbox(timeout=60))
    assert rows[0]["ok"] is False


def test_select_tasks_for_pilots():
    from mambaagent.evals.repofix import FixTask, select_tasks

    def t(repo, i):
        return FixTask(f"{repo}/{i}", repo, "/x", "cmd", {}, "")
    tasks = [t("a", 0), t("a", 1), t("b", 0), t("b", 1), t("c", 0)]
    assert [x.task_id for x in select_tasks(tasks, per_repo_limit=1)] == ["a/0", "b/0", "c/0"]
    assert [x.task_id for x in select_tasks(tasks, limit=2)] == ["a/0", "a/1"]
    assert select_tasks(tasks) == tasks


def test_build_excludes_mutations_already_used(repo):
    first = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=2, candidates=25, per_file=8, seed=3, confirm=False)
    used = {(t.repo, t.mut.id) for t in first}
    again = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=2, candidates=25, per_file=8, seed=3, confirm=False,
                        exclude=used)
    assert again and not ({(t.repo, t.mut.id) for t in again} & used)


def _write_rows(out, rows):
    out.mkdir(parents=True, exist_ok=True)
    with (out / "results.jsonl").open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")


def _row(tid, success, **kw):
    base = {"task_id": tid, "repo": tid.split("/")[0], "kind": "constant",
            "success": success, "success_turn": 1 if success else None, "turns": 1,
            "edited_bug_file": success, "edited_bug_region": success, "retrieved": True,
            "stages": ["exec"], "error": "", "wall_s": 1.0, "index_files": 3}
    return {**base, **kw}


def test_summary_survives_error_rows(tmp_path):
    """An error row lacks per-run fields; the summary must not crash on it."""
    rows = [_row("a/0", True), {"task_id": "a/1", "repo": "a", "kind": "constant",
                                "success": False, "success_turn": None, "turns": 0,
                                "stages": [], "error": "PromptBudgetError: too big",
                                "wall_s": 0.1}]
    _write_rows(tmp_path, rows)
    s = summarize(tmp_path)
    assert s["n"] == 2 and s["errors"] == 1 and s["error_types"] == {"PromptBudgetError": 1}
    assert "errors by type" in format_summary(s)


def test_compare_reports_paired_statistics(tmp_path):
    from mambaagent.evals.repofix import compare

    a = [_row(f"r/{i}", i < 12) for i in range(20)]           # 12 fixed
    b = [_row(f"r/{i}", i < 4 or i >= 18) for i in range(20)]  # 6 fixed, 4 shared
    _write_rows(tmp_path / "A", a)
    _write_rows(tmp_path / "B", b)
    text = compare(tmp_path / "A", tmp_path / "B")
    assert "n=20 common tasks" in text
    assert "discordant 8/2" in text and "McNemar exact p = 0.109" in text


def test_sampling_spreads_across_functions_within_a_file(tmp_path):
    """One long function must not supply every task in a single-module package."""
    big = "def big(a, b):\n" + "".join(f"    x{i} = a + {i}\n" for i in range(30))
    small = "".join(f"\n\ndef f{i}(a):\n    return a + {i}\n" for i in range(4))
    (tmp_path / "m.py").write_text(big + "    return x0\n" + small)
    muts = sample_mutations(tmp_path, per_file=5, total=5, seed=0)
    assert sorted(m.symbol for m in muts) == ["big", "f0", "f1", "f2", "f3"]


def test_a_nested_function_counts_as_part_of_its_parent(tmp_path):
    src = ("def outer(a):\n    def inner(b):\n        return b + 1\n    return inner(a) + 2\n"
           "\n\ndef other(a):\n    return a - 1\n")
    (tmp_path / "m.py").write_text(src)
    for seed in range(5):
        symbols = {m.symbol for m in sample_mutations(tmp_path, per_file=2, total=2,
                                                      seed=seed)}
        assert "other" in symbols and len(symbols & {"outer", "inner"}) == 1


def test_sampling_is_deterministic(repo):
    a = sample_mutations(repo, per_file=8, total=20, seed=7)
    b = sample_mutations(repo, per_file=8, total=20, seed=7)
    assert a == b


def test_list_prints_one_line_per_task(repo, tmp_path, capsys):
    import mambaagent.evals.repofix as R

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=2, candidates=25, per_file=8, seed=3, confirm=False)
    manifest = tmp_path / "t.jsonl"
    manifest.write_text("".join(json.dumps(asdict(t)) + "\n" for t in tasks))
    assert R.main(["--tasks", str(manifest), "--list"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out == [R.task_line(t) for t in tasks] and out[0].startswith("statkit/0")


def test_expected_task_lists_parse():
    """The shipped reference lists are what --list prints for the reference build."""
    from pathlib import Path
    root = Path(__file__).parent.parent / "eval" / "repofix"
    for name, n in (("expected_tasks.txt", 64), ("expected_pilot.txt", 8)):
        lines = [ln for ln in (root / name).read_text().splitlines()
                 if ln.strip() and not ln.startswith("#")]
        assert len(lines) == n
        assert all(" -> " in ln and ":" in ln.split()[1] for ln in lines)


# ------------------------------------------------------------------ unattended runs

def _two_tasks(repo):
    return build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                       per_repo=2, candidates=25, per_file=8, seed=3, confirm=False)


def test_a_lost_token_server_stops_the_run_and_the_task_is_retried(repo, tmp_path,
                                                                  monkeypatch):
    """A network error is not a verdict on the task: stop, write nothing, retry."""
    import requests

    import mambaagent.evals.repofix as R

    class DeadCounter:
        name = "server:m"

        def count(self, text):
            raise requests.ConnectionError("tunnel closed")

        def truncate(self, text, n, keep="head"):
            return text

    tasks = _two_tasks(repo)
    monkeypatch.setattr(R, "make_counter", lambda *a, **k: DeadCounter())
    server = FakeVLLM(restore_clean)
    try:
        with pytest.raises(requests.RequestException):
            evaluate(tasks, region_settings(server.url), tmp_path / "out",
                     sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()
    assert not (tmp_path / "out" / "results.jsonl").exists()


def test_a_rejected_request_is_a_task_error_and_is_retried_on_rerun(repo, tmp_path,
                                                                    monkeypatch):
    import mambaagent.evals.repofix as R
    from mambaagent.llm import LLMRequestError

    class Rejecting(R.LLMClient):
        def generate(self, *a, **k):
            raise LLMRequestError("HTTP 400: maximum context length exceeded")

    tasks = _two_tasks(repo)
    out = tmp_path / "out"
    monkeypatch.setattr(R, "LLMClient", Rejecting)
    server = FakeVLLM(restore_clean)
    try:
        evaluate(tasks, region_settings(server.url), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
        s = summarize(out)
        assert s["n"] == 2 and s["errors"] == 2
        assert s["error_types"] == {"LLMRequestError": 2}

        monkeypatch.undo()                      # the server behaves again
        evaluate(tasks, region_settings(server.url), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))
    finally:
        server.close()
    s = summarize(out)
    assert s["n"] == 2 and s["errors"] == 0     # both retried; last row wins


def test_resuming_into_results_for_other_bugs_is_refused(repo, tmp_path):
    tasks = _two_tasks(repo)
    out = tmp_path / "out"
    _write_rows(out, [_row(tasks[0].task_id, True, mutation_id="other.py:1:0:constant")])
    with pytest.raises(ValueError, match="task set was rebuilt"):
        evaluate(tasks, region_settings("http://unused"), out,
                 sandbox=PySandbox(timeout=60), embedder=HashEmbedder(128))


def test_compare_excludes_errored_and_mismatched_tasks(tmp_path):
    from mambaagent.evals.repofix import compare

    a = [_row("r/0", True, mutation_id="m0"), _row("r/1", True, mutation_id="m1"),
         _row("r/2", False, mutation_id="m2", error="LLMRequestError: 400"),
         _row("r/3", False, mutation_id="m3")]
    b = [_row("r/0", False, mutation_id="m0"), _row("r/1", True, mutation_id="mX"),
         _row("r/2", True, mutation_id="m2"), _row("r/3", False, mutation_id="m3")]
    _write_rows(tmp_path / "A", a)
    _write_rows(tmp_path / "B", b)
    text = compare(tmp_path / "A", tmp_path / "B")
    assert "n=2 common tasks" in text
    assert "1 task ids name different bugs" in text and "1 tasks errored" in text


def test_evaluation_refuses_a_tokenizer_that_did_not_load(repo, tmp_path, capsys):
    import mambaagent.evals.repofix as R

    manifest = tmp_path / "t.jsonl"
    manifest.write_text("".join(json.dumps(asdict(t)) + "\n" for t in _two_tasks(repo)))
    code = R.main(["--tasks", str(manifest), "--out", str(tmp_path / "o"),
                   "--base-url", "http://127.0.0.1:9", "--model", "m",
                   "--tokenizer", "server", "--sandbox", "local"])
    assert code == 2 and "could not be loaded" in capsys.readouterr().err


def test_names_symbol():
    from mambaagent.evals.repofix import FixTask, names_symbol

    def task(symbol, failure):
        return FixTask("r/0", "r", "/x", "cmd",
                       {"path": "m.py", "line": 1, "col": 0, "old": "1", "new": "2",
                        "kind": "constant", "symbol": symbol}, failure)
    assert names_symbol(task("windowed", "FAILED <file>::WindowedTests::test_basic"))
    assert not names_symbol(task("_full", "FAILED <file>::test_distinct"))
    assert not names_symbol(task("f", "FAILED <file>::test_f"))  # too short to mean much


def test_oracle_refuses_a_bug_the_agent_is_never_offered(repo):
    from mambaagent.evals.repofix import FixTask, oracle

    source = (repo / "tests" / "test_core.py").read_text()
    mut = next(m for m in find_mutations("tests/test_core.py", source)
               if m.kind == "constant")
    task = FixTask("statkit/x", "statkit", str(repo), TEST_CMD, asdict(mut), "boom")
    rows = oracle([task], PySandbox(timeout=60))
    assert rows[0]["ok"] is False and "never offered" in rows[0]["detail"]


# ------------------------------------------------------------------ oracle localization

def _gold_fixture():
    from mambaagent.chunking import Chunk
    from mambaagent.retrieval import Hit

    source = "\n".join(f"line{i}" for i in range(1, 61)) + "\n"

    def region(start, end, path="pkg/m.py"):
        from mambaagent.agent import make_region
        return make_region(0, path, start, end, source)

    def hit(path, start, end):
        return Hit(Chunk(path, start, end, "x"), 1.0)

    return source, region, hit


def test_gold_only_offers_the_bug_region_alone_and_keeps_test_excerpts():
    from mambaagent.evals.repofix import GoldRegions

    source, region, hit = _gold_fixture()
    gold = region(40, 49)
    policy = GoldRegions("gold-only", gold, 45, source, k=2)
    hits = [hit("pkg/m.py", 1, 9), hit("tests/test_m.py", 1, 5), hit("pkg/m.py", 10, 19)]
    shown, regions = policy(hits, [region(1, 9), region(10, 19)], [])
    assert regions == [gold]
    assert [h.chunk.path for h in shown] == ["tests/test_m.py"]
    assert policy.inserted == [True]


def test_gold_in_leaves_a_turn_alone_when_retrieval_offered_the_bug():
    from mambaagent.evals.repofix import GoldRegions

    source, region, hit = _gold_fixture()
    policy = GoldRegions("gold-in", region(40, 49), 45, source, k=2)
    planned = [region(1, 9), region(40, 49)]
    hits = [hit("pkg/m.py", 1, 9), hit("pkg/m.py", 40, 49)]
    assert policy(hits, planned, []) == (hits, planned)
    assert policy.inserted == [False]


def test_gold_in_replaces_the_lowest_ranked_region_and_drops_its_excerpt():
    from mambaagent.evals.repofix import GoldRegions

    source, region, hit = _gold_fixture()
    gold = region(40, 49)
    policy = GoldRegions("gold-in", gold, 45, source, k=2)
    hits = [hit("pkg/m.py", 1, 9), hit("tests/test_m.py", 1, 5), hit("pkg/m.py", 20, 29)]
    shown, regions = policy(hits, [region(1, 9), region(20, 29)], [])
    assert [r.id for r in regions] == ["pkg/m.py:1-9", "pkg/m.py:40-49"]
    # The replaced region's chunk must not come back as a read-only excerpt.
    assert [h.chunk.id for h in shown] == ["pkg/m.py:1-9", "tests/test_m.py:1-5"]
    assert policy.inserted == [True]


def test_gold_in_appends_when_retrieval_found_fewer_than_k_and_keeps_pinned_regions():
    from mambaagent.evals.repofix import GoldRegions

    source, region, _ = _gold_fixture()
    pinned = region(50, 55)
    policy = GoldRegions("gold-in", region(40, 49), 45, source, k=2)
    _, regions = policy([], [pinned, region(1, 9)], [pinned])
    assert [r.id for r in regions] == ["pkg/m.py:50-55", "pkg/m.py:1-9", "pkg/m.py:40-49"]
    _, regions = policy([], [pinned, region(1, 9), region(20, 29)], [pinned])
    assert [r.id for r in regions] == ["pkg/m.py:50-55", "pkg/m.py:1-9", "pkg/m.py:40-49"]


def test_gold_in_trims_the_bug_region_against_an_overlapping_neighbour():
    from mambaagent.evals.repofix import GoldRegions

    source, region, _ = _gold_fixture()
    policy = GoldRegions("gold-in", region(36, 49), 45, source, k=2)
    _, regions = policy([], [region(30, 38), region(1, 9)], [])
    assert [r.id for r in regions] == ["pkg/m.py:30-38", "pkg/m.py:39-49"]
    assert regions[-1].contains("pkg/m.py", 45)


def test_bug_region_matches_the_region_the_oracle_edits(repo):
    from mambaagent.chunking import chunk_file
    from mambaagent.evals.repofix import _prepare, bug_region
    from mambaagent.index import RepoIndex

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, confirm=False)
    for task in tasks:
        mut = task.mut
        scratch = repo.parent / f"gold-{task.task_id.replace('/', '-')}"
        root, _, buggy = _prepare(task, scratch)
        index = RepoIndex.build(root, HashEmbedder(64))
        chunk = next(c for c in chunk_file(mut.path, buggy)
                     if c.start_line <= mut.line <= c.end_line)
        gold = bug_region(index, mut)
        assert (gold.start, gold.end) == (chunk.start_line, chunk.end_line)
        assert gold.contains(mut.path, mut.line)


@pytest.mark.parametrize("mode", ["gold-in", "gold-only"])
def test_oracle_modes_let_a_perfect_model_fix_every_task_on_turn_one(repo, tmp_path, mode):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    server = FakeVLLM(restore_clean)
    out = tmp_path / mode
    try:
        settings = region_settings(server.url, max_retries=1)
        settings.regions = mode
        evaluate(tasks, settings, out, sandbox=PySandbox(timeout=60),
                 embedder=HashEmbedder(128))
    finally:
        server.close()
    rows = [json.loads(ln) for ln in (out / "results.jsonl").read_text().splitlines()]
    assert len(rows) == 4 and not any(r["error"] for r in rows)
    for r in rows:
        assert r["regions_mode"] == mode
        assert r["success"] and r["success_turn"] == 1
        assert r["retrieved"] and r["offered_bug_region"] and r["edited_bug_region"]
        assert isinstance(r["gold_inserted"], list) and len(r["gold_inserted"]) == 1
    trace = [json.loads(ln) for ln in (out / "trace.jsonl").read_text().splitlines()]
    if mode == "gold-only":
        assert all(len(t["regions"]) == 1 for t in trace)
    s = summarize(out)
    assert s["regions_mode"] == [mode] and s["fixed"] == 100.0
    assert f"regions {mode}" in format_summary(s)


def test_gold_in_matches_the_normal_run_wherever_retrieval_found_the_bug(repo, tmp_path):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    turn1 = {}
    for mode in ("retrieved", "gold-in"):
        server = FakeVLLM(restore_clean)
        try:
            settings = region_settings(server.url, max_retries=0)
            settings.regions = mode
            evaluate(tasks, settings, tmp_path / mode, sandbox=PySandbox(timeout=60),
                     embedder=HashEmbedder(128))
        finally:
            server.close()
        trace = [json.loads(ln) for ln in
                 (tmp_path / mode / "trace.jsonl").read_text().splitlines()]
        turn1[mode] = {t["task_id"]: t["regions"] for t in trace if t["turn"] == 1}
    rows = {json.loads(ln)["task_id"]: json.loads(ln) for ln in
            (tmp_path / "gold-in" / "results.jsonl").read_text().splitlines()}
    for task_id, regions in turn1["retrieved"].items():
        inserted = rows[task_id]["gold_inserted"][0]
        if not inserted:
            assert turn1["gold-in"][task_id] == regions


def test_dry_run_reports_the_oracle_offer(repo, tmp_path):
    from mambaagent.evals.repofix import localize

    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=4, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    dry = region_settings("")
    dry.tokenizer = None
    normal = localize(tasks, dry, HashEmbedder(128), tmp_path / "normal")
    for mode in ("gold-in", "gold-only"):
        dry.regions = mode
        s = localize(tasks, dry, HashEmbedder(128), tmp_path / mode)
        assert s["offered"] == 100.0 and s["regions_mode"] == [mode]
        assert s["gold_inserted"] == pytest.approx(100.0 - normal["offered"])
        if mode == "gold-only":
            assert s["editable_regions"] == 1.0


def test_an_output_directory_never_mixes_region_modes(repo, tmp_path):
    tasks = build_tasks([RepoSpec("statkit", str(repo), TEST_CMD)], PySandbox(timeout=60),
                        per_repo=1, candidates=25, per_file=8, seed=3, issue="summary",
                        confirm=False)
    out = tmp_path / "run"
    _write_rows(out, [{"task_id": tasks[0].task_id, "mutation_id": tasks[0].mut.id,
                       "error": "", "edit_unit": "region"}])
    settings = region_settings("http://unused")
    settings.regions = "gold-only"
    with pytest.raises(ValueError, match="--regions"):
        evaluate(tasks, settings, out, sandbox=PySandbox(timeout=60),
                 embedder=HashEmbedder(128))
