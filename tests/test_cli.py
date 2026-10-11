"""Drive the real CLI against a local HTTP server that speaks vLLM's API."""

import json
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest
from test_agent import BUGGY, RIGHT, TEST, TEST_CMD, WRONG

from mambaagent.cli import main


class FakeVLLM:
    """Completions, /tokenize and /detokenize, with a character-level "tokenizer"."""

    def __init__(self, responses=(), max_model_len=32768):
        # Either a queue of canned replies (the last one repeats once exhausted)
        # or a callable taking the prompt, for tests where the right reply
        # depends on which file the agent was told it may edit.
        self.responses = responses if callable(responses) else list(responses)
        self.requests: list[dict] = []
        self.tokenize_calls = 0
        self.max_model_len = max_model_len
        outer = self

        class Handler(BaseHTTPRequestHandler):
            # Every response below sets Content-Length, so persistent connections
            # are well formed. Under the default HTTP/1.0 the server closes after
            # each response while the client keeps the socket pooled, and the next
            # request intermittently fails with RemoteDisconnected.
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._send(200 if self.path == "/health" else 404, {})

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                if self.path == "/tokenize":
                    outer.tokenize_calls += 1
                    toks = [ord(c) for c in body["prompt"]]
                    return self._send(200, {"count": len(toks), "tokens": toks,
                                            "max_model_len": outer.max_model_len})
                if self.path == "/detokenize":
                    return self._send(200, {"prompt": "".join(map(chr, body["tokens"]))})
                outer.requests.append({"path": self.path, **body})
                # Repeat the final scripted response rather than running out.
                # With targets=[] the agent may legitimately need a second turn
                # -- retrieval does not always put the buggy file in the editable
                # set first -- and exhausting the queue raised inside the handler,
                # which reached the client as a connection reset rather than as
                # anything a test could diagnose.
                if callable(outer.responses):
                    text = outer.responses(body.get("prompt", ""))
                else:
                    text = (outer.responses.pop(0) if len(outer.responses) > 1
                            else (outer.responses[0] if outer.responses else ""))
                self._send(200, {
                    "choices": [{"text": text, "finish_reason": "stop"}],
                    # Same character-level "tokenizer" as /tokenize, as in real vLLM.
                    "usage": {"prompt_tokens": len(body.get("prompt", "")),
                              "completion_tokens": len(text)},
                })

        ThreadingHTTPServer.daemon_threads = True
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self._wait_ready()

    def _wait_ready(self, timeout=5.0):
        """Block until /health answers.

        Clients built against this server (the token counter above all) treat a
        connection failure as a reason to degrade silently rather than raise, so
        a server that is not yet listening turns into a different token counter
        and a differently packed prompt instead of an error.
        """
        import urllib.error
        import urllib.request
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            try:
                with urllib.request.urlopen(self.url + "/health", timeout=0.5):
                    return
            except (urllib.error.URLError, OSError):
                time.sleep(0.01)
        raise RuntimeError("FakeVLLM did not become ready")

    def close(self):
        self.server.shutdown()


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "repo"
    root.mkdir()
    (root / "stats.py").write_text(BUGGY)
    (root / "test_stats.py").write_text(TEST)
    return root


def run_cli(repo, tmp_path, server, *extra):
    return main([
        "run", str(repo), "mean() in stats.py returns the wrong value",
        "--base-url", server.url + "/v1", "--model", "m", "--format", "mistral",
        "--embedder", "hash", "--cache-dir", str(tmp_path / "cache"),
        "--test", TEST_CMD, "--sandbox", "local", "--target", "stats.py", *extra,
    ])


def test_cli_run_end_to_end(repo, tmp_path, capsys):
    server = FakeVLLM([WRONG, RIGHT])
    try:
        code = run_cli(repo, tmp_path, server, "--trace", str(tmp_path / "t.jsonl"))
    finally:
        server.close()
    out = capsys.readouterr()
    assert code == 0
    assert "+    return sum(values) / len(values)" in out.out
    assert "succeeded on turn 2" in out.err
    assert [r["path"] for r in server.requests] == ["/v1/completions"] * 2
    assert server.requests[0]["prompt"].startswith("[INST] ")
    assert len((tmp_path / "t.jsonl").read_text().splitlines()) == 2
    assert (repo / "stats.py").read_text() == BUGGY  # not applied without --apply


def test_cli_apply_writes_repo(repo, tmp_path):
    server = FakeVLLM([RIGHT])
    try:
        assert run_cli(repo, tmp_path, server, "--apply") == 0
    finally:
        server.close()
    assert "len(values)\n" in (repo / "stats.py").read_text()


def test_cli_failure_exit_code(repo, tmp_path):
    server = FakeVLLM([WRONG] * 2)
    try:
        assert run_cli(repo, tmp_path, server, "--retries", "1") == 1
    finally:
        server.close()


def test_cli_requires_server(repo, tmp_path, monkeypatch):
    monkeypatch.delenv("MAMBAAGENT_BASE_URL", raising=False)
    monkeypatch.delenv("MAMBAAGENT_MODEL", raising=False)
    assert main(["run", str(repo), "task", "--embedder", "hash",
                 "--cache-dir", str(tmp_path / "c")]) == 2


def test_cli_search_and_index(repo, tmp_path, capsys):
    args = ["--embedder", "hash", "--cache-dir", str(tmp_path / "c")]
    assert main(["index", str(repo), *args]) == 0
    assert main(["search", str(repo), "mean values", *args]) == 0
    out = capsys.readouterr()
    assert "stats.py" in out.out and "index:" in out.err


def test_python_dash_m_entry_point():
    import subprocess
    out = subprocess.run([sys.executable, "-m", "mambaagent", "--help"],
                         capture_output=True, text=True, check=False)
    assert out.returncode == 0 and "index" in out.stdout and "run" in out.stdout


# ------------------------------------------------------------------ server token counting

def test_server_counter_is_exact_and_cached():
    from mambaagent.tokens import ServerCounter
    server = FakeVLLM(max_model_len=4096)
    try:
        counter = ServerCounter(server.url + "/v1", "m")
        assert counter.max_model_len == 4096
        assert counter.count("hello") == 5
        calls = server.tokenize_calls
        assert counter.count("hello") == 5 and server.tokenize_calls == calls  # cached
        text = "\n".join(f"line {i}" for i in range(100))
        tail = counter.truncate(text, 40, keep="tail")
        assert tail.endswith("line 99") and len(tail) <= 40
        assert counter.truncate("short", 40) == "short"
    finally:
        server.close()


def test_server_counter_falls_back_when_unreachable():
    from mambaagent.tokens import HeuristicCounter, make_counter
    counter = make_counter("server", base_url="http://127.0.0.1:9", model="m")
    assert isinstance(counter, HeuristicCounter)


def test_cli_rejects_budget_over_max_model_len(repo, tmp_path, capsys):
    server = FakeVLLM(max_model_len=4096)
    try:
        assert run_cli(repo, tmp_path, server, "--budget", "8192") == 2
    finally:
        server.close()
    assert "max-model-len 4096" in capsys.readouterr().err


def test_cli_uses_server_token_counts(repo, tmp_path, capsys):
    server = FakeVLLM([RIGHT])
    try:
        assert run_cli(repo, tmp_path, server) == 0
    finally:
        server.close()
    assert "tokens: server:m" in capsys.readouterr().err
    assert server.tokenize_calls > 1
