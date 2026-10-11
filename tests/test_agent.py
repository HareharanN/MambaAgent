import json
import math
import shutil
import sys

import pytest
import requests

from mambaagent.agent import Agent, AgentConfig, default_check, summarize_failure
from mambaagent.edits import FileEdit
from mambaagent.index import HashEmbedder, RepoIndex
from mambaagent.llm import Completion, LLMClient, LLMError
from mambaagent.packing import PromptPacker
from mambaagent.prompts import FORMATS
from mambaagent.retrieval import Retriever
from mambaagent.sandbox import DockerSandbox, LocalSandbox
from mambaagent.tokens import HeuristicCounter

BUGGY = '''def mean(values):
    """Arithmetic mean of a non-empty sequence."""
    return sum(values) / (len(values) - 1)
'''
TEST = '''import unittest
from stats import mean


class TestMean(unittest.TestCase):
    def test_mean(self):
        self.assertEqual(mean([2, 4, 6]), 4)


if __name__ == "__main__":
    unittest.main()
'''
TEST_CMD = f"{sys.executable} -m unittest -q"


def block(path, body):
    return f"FILE: {path}\n```python\n{body}```\n"


WRONG = block("stats.py", BUGGY.replace("(len(values) - 1)", "(len(values) + 1)"))
RIGHT = block("stats.py", BUGGY.replace("(len(values) - 1)", "len(values)"))


class ScriptedLLM:
    """Replays canned responses and records every prompt it receives."""

    model = "scripted"
    fmt = FORMATS["chatml"]

    def __init__(self, responses):
        self.responses = list(responses)
        self.prompts = []
        self.calls = []  # (temperature, seed) per request

    def ping(self):
        return 0.001

    def generate(self, system, user, *, max_tokens, temperature=0.0, seed=None):
        self.prompts.append(user)
        self.calls.append((temperature, seed))
        text = self.responses.pop(0)
        return Completion(text, len(user) // 4, len(text) // 4, 0.01, "stop")


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "stats.py").write_text(BUGGY)
    (root / "test_stats.py").write_text(TEST)
    return root


def make_agent(repo, tmp_path, responses, **kw):
    index = RepoIndex.build(repo, HashEmbedder(128), cache_dir=tmp_path / "cache")
    llm = ScriptedLLM(responses)
    agent = Agent(
        index=index, retriever=Retriever(index),
        packer=PromptPacker(HeuristicCounter(), 8192, 1024),
        llm=llm, sandbox=LocalSandbox(timeout=30),
        config=AgentConfig(**kw.pop("config", {})),
        test_command=kw.pop("test_command", TEST_CMD),
        targets=kw.pop("targets", ["stats.py"]),
        trace_path=tmp_path / "trace.jsonl", **kw,
    )
    return agent, llm


def test_fixes_bug_on_second_turn_using_feedback(repo, tmp_path):
    agent, llm = make_agent(repo, tmp_path, [WRONG, RIGHT])
    result = agent.run("mean() returns the wrong value; fix it")

    assert result.success and len(result.attempts) == 2
    first, second = result.attempts
    assert not first.ok and first.stage == "exec" and first.exit_code != 0
    assert "AssertionError" in first.summary
    assert second.ok and second.edited == ["stats.py"]

    # The second prompt carries the first failure and is longer: context accumulates.
    assert "AssertionError: 3.0 != 4" in llm.prompts[1] and "(attempt 1)" in llm.prompts[1]
    assert "mambaagent-" not in llm.prompts[1]  # scratch path scrubbed
    assert second.prompt_tokens_local > first.prompt_tokens_local

    assert "-    return sum(values) / (len(values) - 1)" in result.diff
    assert "+    return sum(values) / len(values)" in result.diff
    assert (repo / "stats.py").read_text() == BUGGY  # original untouched
    shutil.rmtree(result.workdir)


def test_trace_has_one_row_per_attempt(repo, tmp_path):
    agent, _ = make_agent(repo, tmp_path, [WRONG, RIGHT])
    agent.run("fix mean")
    rows = [json.loads(ln) for ln in (tmp_path / "trace.jsonl").read_text().splitlines()]
    assert [r["turn"] for r in rows] == [1, 2]
    assert {"prompt_tokens", "gen_latency_s", "rtt_s", "exec_s", "sections"} <= rows[0].keys()


def test_each_turn_starts_from_original_code(repo, tmp_path):
    new_file = block("helper.py", "X = 1\n")
    agent, _ = make_agent(repo, tmp_path, [WRONG + new_file, RIGHT])
    result = agent.run("fix mean")
    assert result.success
    # helper.py from the failed turn was reverted before turn 2 ran.
    assert not (result.workdir / "helper.py").exists()
    shutil.rmtree(result.workdir)


def test_malformed_response_becomes_feedback(repo, tmp_path):
    agent, llm = make_agent(repo, tmp_path, ["I think you should divide by len.", RIGHT])
    result = agent.run("fix mean")
    assert result.success
    assert result.attempts[0].stage == "parse"
    assert "no file blocks" in llm.prompts[1]


def test_editing_a_file_not_shown_in_full_is_rejected(repo, tmp_path):
    (repo / "util.py").write_text("def helper():\n    return 1\n")
    agent, _ = make_agent(repo, tmp_path, [block("util.py", "x = 1\n"), RIGHT])
    result = agent.run("fix mean")
    assert result.attempts[0].stage == "validate"
    assert "not shown in full" in result.attempts[0].summary
    assert result.success


def test_test_files_are_read_only(repo, tmp_path):
    cheat = block("test_stats.py", "import unittest\n")
    agent, llm = make_agent(repo, tmp_path, [cheat, RIGHT])
    result = agent.run("fix mean")
    first = result.attempts[0]
    assert first.stage == "validate" and "read-only test file" in first.summary
    # The feedback names the file the model IS allowed to change.
    assert "FILE: stats.py" in llm.prompts[1] and result.success


def test_illegal_block_is_dropped_but_valid_fix_is_kept(repo, tmp_path):
    # First real run: a small model wrote the fix AND touched the test file.
    # Rejecting the whole response would throw the fix away.
    both = RIGHT + block("test_stats.py", "import unittest\n")
    agent, _ = make_agent(repo, tmp_path, [both])
    result = agent.run("fix mean")
    only = result.attempts[0]
    assert result.success and len(result.attempts) == 1
    assert only.edited == ["stats.py"] and "read-only test file" in only.dropped[0]
    assert "ignored" in only.summary
    # The test that ran was the original, untouched.
    assert (result.workdir / "test_stats.py").read_text() == TEST
    shutil.rmtree(result.workdir)


def test_repeated_response_raises_temperature_and_seed_varies(repo, tmp_path):
    cheat = block("test_stats.py", "import unittest\n")
    agent, llm = make_agent(repo, tmp_path, [cheat, cheat, RIGHT])
    result = agent.run("fix mean")
    assert result.success
    assert [a.repeated for a in result.attempts] == [False, True, False]
    temps = [t for t, _ in llm.calls]
    assert temps[0] == 0.0 and temps[1] == 0.0 and temps[2] > 0.0
    # A fixed seed would redraw the same random numbers every turn.
    assert [s for _, s in llm.calls] == [0, 1, 2]
    assert "identical to an earlier attempt" in llm.prompts[2]


def test_full_history_accumulates_every_attempt(repo, tmp_path):
    wrong = [block("stats.py", BUGGY.replace("(len(values) - 1)", f"(len(values) + {k})"))
             for k in (1, 2, 3)]
    for mode, expect_all in (("last", False), ("full", True)):
        agent, llm = make_agent(repo, tmp_path / mode, [*wrong, RIGHT])
        agent.packer.history = mode
        result = agent.run("fix mean")
        assert result.success and len(result.attempts) == 4
        final_prompt = llm.prompts[3]
        shown = [f"+ {k})" in final_prompt for k in (1, 2, 3)]
        assert shown == ([True] * 3 if expect_all else [False, False, True])
        if mode == "full":
            full = [a.history_full for a in result.attempts]
            assert full == [0, 1, 2, 3]
            sizes = [a.prompt_tokens_local for a in result.attempts]
            assert sizes == sorted(sizes) and sizes[3] > sizes[1]


def test_trace_stores_raw_response(repo, tmp_path):
    agent, _ = make_agent(repo, tmp_path, [RIGHT])
    agent.run("fix mean")
    row = json.loads((tmp_path / "trace.jsonl").read_text())
    assert row["response"] == RIGHT and row["temperature"] == 0.0


def test_explicit_target_may_edit_a_test_file(repo, tmp_path):
    fixed_test = block("test_stats.py", TEST.replace("4)", "4.0)"))
    agent, _ = make_agent(repo, tmp_path, [fixed_test], targets=["test_stats.py"],
                          test_command="true")
    assert agent.run("adjust the test").success


def test_dropped_directory_prefix_is_remapped(tmp_path):
    root = tmp_path / "repo"
    (root / "pkg").mkdir(parents=True)
    (root / "pkg" / "stats.py").write_text(BUGGY)
    (root / "test_stats.py").write_text(TEST.replace("from stats", "from pkg.stats"))
    (root / "pkg" / "__init__.py").write_text("")
    # The model writes "stats.py"; the real file is "pkg/stats.py".
    agent, _ = make_agent(root, tmp_path, [RIGHT], targets=["pkg/stats.py"])
    result = agent.run("fix mean")
    assert result.success and result.edits[0].path == "pkg/stats.py"
    assert not (result.workdir / "stats.py").exists()
    shutil.rmtree(result.workdir)


def test_editable_choice_skips_test_files(repo, tmp_path):
    # A query that ranks the test file first must still make stats.py editable.
    agent, _ = make_agent(repo, tmp_path, [RIGHT], targets=[])
    result = agent.run("TestMean test_mean assertEqual unittest")
    assert result.attempts[0].editable == ["stats.py"]


def test_gives_up_after_max_retries(repo, tmp_path):
    agent, _ = make_agent(repo, tmp_path, [WRONG] * 3, config={"max_retries": 2})
    result = agent.run("fix mean")
    assert not result.success and len(result.attempts) == 3
    assert result.diff == "" and result.edits == []


def test_default_check_compiles_python(repo, tmp_path):
    broken = block("stats.py", "def mean(:\n")
    agent, _ = make_agent(repo, tmp_path, [broken, RIGHT], test_command=None)
    result = agent.run("fix mean")
    assert result.attempts[0].stage == "exec" and not result.attempts[0].ok
    assert result.success


def test_retrieval_picks_editable_file_without_targets(repo, tmp_path):
    agent, _ = make_agent(repo, tmp_path, [RIGHT], targets=[])
    result = agent.run("mean in stats.py divides by the wrong length")
    assert result.success and result.attempts[0].editable == ["stats.py"]


# ------------------------------------------------------------------ helpers

@pytest.mark.parametrize("output,expected", [
    ("Traceback...\n  File x\nAssertionError: 3.0 != 4", "AssertionError: 3.0 != 4"),
    ("E       assert 1 == 2\nFAILED t.py::t", "AssertionError"),  # pattern order check below
    ("src/A.java:3: error: ';' expected", "error: ';' expected"),
    ("", "no output"),
])
def test_summarize_failure(output, expected):
    got = summarize_failure(output)
    if expected == "AssertionError":
        assert got.startswith(("E       assert", "FAILED"))
    else:
        assert expected in got


def test_default_check_ignores_non_python():
    assert default_check([FileEdit("A.java", "")]) is None
    assert "py_compile" in default_check([FileEdit("a b.py", "")])


# ------------------------------------------------------------------ sandbox

def test_local_sandbox_timeout_kills_process_group(tmp_path):
    result = LocalSandbox(timeout=1).run(tmp_path, "sleep 30 & sleep 30")
    assert result.timed_out and not result.ok and result.duration_s < 10


def test_local_sandbox_captures_output(tmp_path):
    result = LocalSandbox(timeout=5).run(tmp_path, "echo out; echo err >&2; exit 3")
    assert result.exit_code == 3 and "out" in result.stdout and "err" in result.stderr
    assert result.tail().startswith("exit code 3")


def test_docker_argv_is_hardened(tmp_path):
    argv = DockerSandbox().argv(tmp_path, "true", "name")
    for flag in ("--network", "--read-only", "--cap-drop", "--pids-limit", "--memory-swap"):
        assert flag in argv
    assert argv[argv.index("--network") + 1] == "none"


@pytest.mark.skipif(shutil.which("docker") is None, reason="docker not available")
def test_docker_sandbox_runs(tmp_path):
    result = DockerSandbox(timeout=60).run(tmp_path, "python -c 'print(6*7)'")
    assert result.ok and "42" in result.stdout


# ------------------------------------------------------------------ llm client

class FakeResponse:
    def __init__(self, status, body):
        self.status_code, self._body, self.text = status, body, str(body)

    def json(self):
        return self._body

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(self.status_code)


class FakeSession:
    def __init__(self, responses):
        self.responses, self.calls, self.headers = list(responses), [], {}

    def post(self, url, json, timeout):
        self.calls.append((url, json))
        item = self.responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    def get(self, url, timeout):
        return FakeResponse(200, {})


OK = {"choices": [{"text": "hi", "finish_reason": "stop"}],
      "usage": {"prompt_tokens": 10, "completion_tokens": 2}}


def test_llm_retries_transient_errors_then_succeeds():
    session = FakeSession([requests.ConnectionError("boom"), FakeResponse(503, "busy"),
                           FakeResponse(200, OK)])
    llm = LLMClient("http://x:8000/v1", "m", FORMATS["mistral"], session=session, backoff=0)
    out = llm.generate("sys", "user", max_tokens=5)
    assert out.text == "hi" and out.prompt_tokens == 10 and len(session.calls) == 3
    url, payload = session.calls[-1]
    assert url == "http://x:8000/v1/completions"
    assert payload["prompt"] == "[INST] sys\n\nuser [/INST]"


def test_llm_does_not_retry_client_errors():
    session = FakeSession([FakeResponse(400, "bad request")])
    llm = LLMClient("http://x:8000", "m", FORMATS["chatml"], session=session, backoff=0)
    with pytest.raises(LLMError, match="400"):
        llm.generate("s", "u", max_tokens=5)
    assert len(session.calls) == 1


def test_llm_chat_endpoint_and_stop_tokens():
    chat_ok = {"choices": [{"message": {"content": "yo"}, "finish_reason": "stop"}]}
    session = FakeSession([FakeResponse(200, chat_ok), FakeResponse(200, OK)])
    llm = LLMClient("http://x", "m", FORMATS["chat"], session=session)
    assert llm.generate("s", "u", max_tokens=5).text == "yo"
    assert session.calls[0][0].endswith("/v1/chat/completions")

    llm = LLMClient("http://x", "m", FORMATS["chatml"], session=session)
    llm.generate("s", "u", max_tokens=5)
    assert session.calls[1][1]["stop"] == ["<|im_end|>"]


def test_ping_returns_nan_when_unreachable():
    class Down(FakeSession):
        def get(self, url, timeout):
            raise requests.ConnectionError("down")

    assert math.isnan(LLMClient("http://x", "m", FORMATS["chatml"], session=Down([])).ping())


def test_feedback_filter_rewrites_output_before_it_reaches_the_prompt(repo, tmp_path):
    """Repository-level repair relies on this to keep the bug's location hidden."""
    agent, llm = make_agent(repo, tmp_path, [WRONG, RIGHT],
                            feedback_filter=lambda text: "REDACTED FAILURE")
    result = agent.run("mean() returns the wrong value; fix it")

    assert result.success and len(result.attempts) == 2
    assert "REDACTED FAILURE" in llm.prompts[1]
    assert "AssertionError" not in llm.prompts[1]
    assert result.attempts[0].summary == "REDACTED FAILURE"
    shutil.rmtree(result.workdir)


def test_without_a_feedback_filter_output_is_unchanged(repo, tmp_path):
    agent, llm = make_agent(repo, tmp_path, [WRONG, RIGHT])
    result = agent.run("mean() returns the wrong value; fix it")
    assert "AssertionError" in llm.prompts[1]
    shutil.rmtree(result.workdir)
