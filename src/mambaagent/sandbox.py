"""Execute model-written code in isolation.

``DockerSandbox`` is the real executor: no network, capped memory with no swap,
capped CPU and process count, all capabilities dropped, read-only root
filesystem, non-root user, and a hard wall-clock timeout that kills the
container rather than just the client process.

``LocalSandbox`` runs commands directly on the host. It exists for development
machines without Docker and offers no isolation from model-written code.
"""

from __future__ import annotations

import contextlib
import logging
import os
import shutil
import signal
import subprocess
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

log = logging.getLogger(__name__)
_MAX_CAPTURE = 64_000


class SandboxError(RuntimeError):
    """The sandbox itself is unusable (as opposed to the code failing in it)."""


@dataclass(frozen=True)
class ExecResult:
    exit_code: int
    stdout: str
    stderr: str
    duration_s: float
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.exit_code == 0 and not self.timed_out

    @property
    def output(self) -> str:
        parts = [s for s in (self.stdout.strip(), self.stderr.strip()) if s]
        text = "\n".join(parts)
        if self.timed_out:
            text += "\n[timed out]"
        return text

    def tail(self, max_chars: int = 6000) -> str:
        text = f"exit code {self.exit_code}\n{self.output}"
        return text if len(text) <= max_chars else "…" + text[-max_chars:]


class Sandbox(Protocol):
    def run(self, workdir: Path, command: str) -> ExecResult: ...


def _clip(data: bytes) -> str:
    text = data.decode("utf-8", errors="replace")
    return text if len(text) <= _MAX_CAPTURE else "…" + text[-_MAX_CAPTURE:]


def _run(argv: list[str], timeout: float, cwd: Path | None = None,
         on_timeout=None, env: dict[str, str] | None = None) -> ExecResult:
    """Run ``argv`` in its own process group so a timeout kills every descendant."""
    start = time.perf_counter()
    proc = subprocess.Popen(argv, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            stdin=subprocess.DEVNULL, start_new_session=True, env=env)
    try:
        out, err = proc.communicate(timeout=timeout)
        return ExecResult(proc.returncode, _clip(out), _clip(err),
                          time.perf_counter() - start)
    except subprocess.TimeoutExpired:
        if on_timeout:
            on_timeout()
        with contextlib.suppress(ProcessLookupError):
            os.killpg(proc.pid, signal.SIGKILL)
        out, err = proc.communicate()
        return ExecResult(-9, _clip(out), _clip(err), time.perf_counter() - start, True)


class DockerSandbox:
    def __init__(self, image: str = "python:3.12-slim", *, memory: str = "256m",
                 cpus: float = 1.0, pids: int = 256, timeout: float = 60.0,
                 network: bool = False) -> None:
        self.image = image
        self.memory = memory
        self.cpus = cpus
        self.pids = pids
        self.timeout = timeout
        self.network = network
        self._checked = False

    def check(self) -> None:
        if shutil.which("docker") is None:
            raise SandboxError("docker is not installed or not on PATH")
        probe = subprocess.run(["docker", "version", "--format", "{{.Server.Version}}"],
                               capture_output=True, text=True, check=False)
        if probe.returncode != 0:
            raise SandboxError(f"docker daemon unreachable: {probe.stderr.strip()[:300]}")
        if subprocess.run(["docker", "image", "inspect", self.image],
                          capture_output=True, check=False).returncode != 0:
            log.info("pulling sandbox image %s", self.image)
            pulled = subprocess.run(["docker", "pull", self.image], capture_output=True,
                                    text=True, check=False)
            if pulled.returncode != 0:
                raise SandboxError(f"cannot pull {self.image}: {pulled.stderr.strip()[:300]}")
        self._checked = True

    def argv(self, workdir: Path, command: str, name: str) -> list[str]:
        argv = [
            "docker", "run", "--rm", "--name", name,
            "--memory", self.memory, "--memory-swap", self.memory,
            "--cpus", str(self.cpus), "--pids-limit", str(self.pids),
            "--cap-drop", "ALL", "--security-opt", "no-new-privileges",
            "--read-only", "--tmpfs", "/tmp:rw,size=64m",
            "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", "PYTHONDONTWRITEBYTECODE=1",
            "-v", f"{workdir.resolve()}:/work", "-w", "/work",
        ]
        if not self.network:
            argv += ["--network", "none"]
        return [*argv, self.image, "sh", "-c", command]

    def run(self, workdir: Path, command: str) -> ExecResult:
        if not self._checked:
            self.check()
        name = f"mambaagent-{uuid.uuid4().hex[:12]}"

        def kill() -> None:
            subprocess.run(["docker", "kill", name], capture_output=True, check=False)

        # Allow container start-up on top of the command's own time limit.
        return _run(self.argv(workdir, command, name), self.timeout + 15, on_timeout=kill)


class LocalSandbox:
    """UNSAFE: runs model-written code directly on this machine.

    Bytecode caching is switched off, as it is in the Docker image. Python
    trusts a cached ``.pyc`` when the source's size and mtime (in whole
    seconds) match, and a one-token edit often keeps the size: two versions of
    a file written within the same second then run the *first* version's
    bytecode. Measured on schedule and inflection, where suites finish in
    under a second, this dropped three genuinely caught mutations from the
    task set; the confirmation re-run cannot catch it, since the stale file is
    stale for both runs.
    """

    def __init__(self, *, timeout: float = 60.0) -> None:
        self.timeout = timeout
        log.warning("LocalSandbox provides NO isolation; model-written code runs on the host")

    def run(self, workdir: Path, command: str) -> ExecResult:
        env = {**os.environ, "PYTHONDONTWRITEBYTECODE": "1"}
        return _run(["sh", "-c", command], self.timeout, cwd=workdir, env=env)
