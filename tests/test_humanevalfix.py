"""HumanEvalFix harness, tested on synthetic rows in the real dataset schema.

The three rows cover the cases that break naive harnesses on the real data:
a plain logic bug, a bug that loops forever (the sandbox must time out), and a
target that depends on a helper declared alongside it.
"""

import json
import sys

import pytest
from test_cli import FakeVLLM

from mambaagent.agent import AgentConfig
from mambaagent.evals.humanevalfix import (
    SOLUTION,
    Settings,
    build_task,
    evaluate,
    format_summary,
    load_tasks,
    materialize,
    summarize,
    validate,
)
from mambaagent.index import HashEmbedder
from mambaagent.sandbox import LocalSandbox

ROWS = [
    {   # the README's Python/0, with a missing abs()
        "task_id": "Python/0", "entry_point": "has_close_elements", "import": "",
        "prompt": "from typing import List\n\n\ndef has_close_elements(numbers: List[float], "
                  "threshold: float) -> bool:\n    \"\"\" Any two closer than threshold? \"\"\"\n",
        "declaration": "from typing import List\n\n\ndef has_close_elements(numbers: "
                       "List[float], threshold: float) -> bool:\n",
        "canonical_solution": "    for i, a in enumerate(numbers):\n        for j, b in "
                              "enumerate(numbers):\n            if i != j and abs(a - b) < "
                              "threshold:\n                return True\n    return False\n",
        "buggy_solution": "    for i, a in enumerate(numbers):\n        for j, b in "
                          "enumerate(numbers):\n            if i != j and a - b < threshold:\n"
                          "                return True\n    return False\n",
        "test": "\n\ndef check(has_close_elements):\n    assert has_close_elements([1.0, 2.0, "
                "3.0], 0.5) is False\n    assert has_close_elements([1.0, 2.8, 3.0], 0.3) is "
                "True\n\ncheck(has_close_elements)\n",
        "bug_type": "missing logic", "failure_symptoms": "incorrect output", "test_setup": "",
    },
    {   # infinite loop: n += 1 never terminates; the test file lacks the check() call
        "task_id": "Python/1", "entry_point": "triangle", "import": "",
        "prompt": "def triangle(n: int) -> int:\n    \"\"\"1 + 2 + ... + n\"\"\"\n",
        "declaration": "def triangle(n: int) -> int:\n",
        "canonical_solution": "    total = 0\n    while n > 0:\n        total += n\n        "
                              "n -= 1\n    return total\n",
        "buggy_solution": "    total = 0\n    while n > 0:\n        total += n\n        "
                          "n += 1\n    return total\n",
        "test": "\n\ndef check(triangle):\n    assert triangle(3) == 6\n    assert triangle(0) "
                "== 0\n",
        "bug_type": "operator misuse", "failure_symptoms": "infinite loop", "test_setup": "",
    },
    {   # the target depends on a helper declared with it (like HumanEval/50)
        "task_id": "Python/2", "entry_point": "decode_shift", "import": "",
        "prompt": "def encode_shift(s: str) -> str:\n    return ''.join(chr(ord(c) + 5) for c "
                  "in s)\n\n\ndef decode_shift(s: str) -> str:\n    \"\"\"Inverse.\"\"\"\n",
        "declaration": "def encode_shift(s: str) -> str:\n    return ''.join(chr(ord(c) + 5) "
                       "for c in s)\n\n\ndef decode_shift(s: str) -> str:\n",
        "canonical_solution": "    return ''.join(chr(ord(c) - 5) for c in s)\n",
        "buggy_solution": "    return ''.join(chr(ord(c) - 4) for c in s)\n",
        "test": "\n\ndef check(decode_shift):\n    for w in ['abc', 'hello']:\n        assert "
                "decode_shift(encode_shift(w)) == w\n\ncheck(decode_shift)\n",
        "bug_type": "value misuse", "failure_symptoms": "incorrect output", "test_setup": "",
    },
]


class _PySandbox(LocalSandbox):
    """LocalSandbox that runs this interpreter for the harness's 'python' command."""

    def run(self, workdir, command):
        return super().run(workdir, command.replace("python", sys.executable, 1))


@pytest.fixture
def data(tmp_path):
    path = tmp_path / "hefix.jsonl"
    path.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
    return path


@pytest.fixture
def tasks(data):
    return load_tasks(data)


def fix_block(task):
    return f"FILE: {SOLUTION}\n```python\n{task.fixed}```\n"


def settings(url, **cfg):
    return Settings(base_url=url, model="m", fmt="chatml", tokenizer="server", budget=8192,
                    config=AgentConfig(max_new_tokens=1024, **cfg))


def test_build_task_variants_and_check_call():
    tests_variant = build_task(ROWS[0], "tests")
    docs_variant = build_task(ROWS[0], "docs")
    assert "Any two closer" not in tests_variant.buggy
    assert "Any two closer" in docs_variant.buggy
    assert tests_variant.instruction == "Fix bugs in has_close_elements."
    loop = build_task(ROWS[1])
    assert loop.tests.rstrip().endswith("check(triangle)")  # appended when missing
    calls = [ln for ln in build_task(ROWS[0]).tests.splitlines()
             if ln.startswith("check(has_close_elements)")]
    assert len(calls) == 1  # already present, so not appended again


def test_materialized_repo_imports_solution(tasks, tmp_path):
    root = materialize(tasks[2], tmp_path / "r", fixed=True)
    result = LocalSandbox(timeout=10).run(root, f"{sys.executable} test_solution.py")
    assert result.ok, result.output


def test_validate_accepts_sound_tasks_including_timeouts(tasks):
    # The infinite-loop bug must fail by timeout, not hang the harness.
    assert validate(tasks, _PySandbox(timeout=2)) == []


def test_validate_reports_broken_tasks(tasks):
    broken = tasks[0].__class__(**{**tasks[0].__dict__, "fixed": tasks[0].buggy})
    problems = validate([broken], _PySandbox(timeout=5))
    assert problems and "canonical solution fails" in problems[0]


def test_evaluate_end_to_end_with_feedback(tasks, tmp_path):
    wrong = f"FILE: {SOLUTION}\n```python\n{tasks[0].buggy}```\n"
    server = FakeVLLM([wrong, fix_block(tasks[0]), fix_block(tasks[1]), fix_block(tasks[2])])
    out = tmp_path / "out"
    try:
        evaluate(tasks, settings(server.url), out, sandbox=_PySandbox(timeout=5),
                 embedder=HashEmbedder(64))
    finally:
        server.close()

    s = summarize(out)
    assert s["n"] == 3 and s["errors"] == 0
    assert s["pass_turn1"] == pytest.approx(2 / 3)
    assert s["pass_final"] == 1.0
    assert s["pass_by_turn"][2] == 1.0
    assert s["per_turn"][1]["attempts"] == 3 and s["per_turn"][2]["attempts"] == 1
    # Turn 2 carries feedback, so its prompt is larger.
    assert s["per_turn"][2]["prompt_tokens"] > s["per_turn"][1]["prompt_tokens"]
    assert "pass on turn 1" in format_summary(s)
    assert s["retries"] == 1 and s["repeat_rate"] == 0.0
    assert "identical to an earlier response" in format_summary(s)


def test_evaluate_resumes_without_redoing_tasks(tasks, tmp_path):
    out = tmp_path / "out"
    server = FakeVLLM([fix_block(tasks[0])])
    try:
        evaluate(tasks[:1], settings(server.url), out, sandbox=_PySandbox(timeout=5),
                 embedder=HashEmbedder(64))
    finally:
        server.close()

    server = FakeVLLM([fix_block(tasks[1]), fix_block(tasks[2])])
    try:
        evaluate(tasks, settings(server.url), out, sandbox=_PySandbox(timeout=5),
                 embedder=HashEmbedder(64))
        assert len(server.requests) == 2  # task 0 was not rerun
    finally:
        server.close()
    assert summarize(out)["n"] == 3


def test_summary_ignores_trace_rows_from_interrupted_runs(tasks, tmp_path):
    out = tmp_path / "out"
    server = FakeVLLM([fix_block(tasks[0])])
    try:
        evaluate(tasks[:1], settings(server.url), out, sandbox=_PySandbox(timeout=5),
                 embedder=HashEmbedder(64))
    finally:
        server.close()
    with (out / "trace.jsonl").open("a") as fh:  # a crashed run left a stray row
        fh.write(json.dumps({"run_id": "dead", "turn": 1, "ok": False, "stage": "parse",
                             "prompt_tokens": 99999, "gen_latency_s": 1.0}) + "\n")
    s = summarize(out)
    assert s["per_turn"][1]["attempts"] == 1
    assert s["failed_attempt_stages"] == {}


def test_a_dead_server_stops_the_run_without_burning_the_queue(tasks, tmp_path, monkeypatch):
    """Queued tasks must not run on after an error: their results would be discarded."""
    from mambaagent.evals import humanevalfix
    from mambaagent.llm import LLMError

    started = []

    def dead(task, *args):
        started.append(task.task_id)
        raise LLMError("connection refused")

    monkeypatch.setattr(humanevalfix, "run_task", dead)
    many = tasks * 20
    with pytest.raises(LLMError):
        evaluate(many, settings("http://localhost:1"), tmp_path / "out",
                 sandbox=_PySandbox(timeout=5), embedder=HashEmbedder(64))
    assert len(started) < len(many)
