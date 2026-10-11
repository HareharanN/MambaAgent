"""Client for any OpenAI-compatible completion server (vLLM in this project).

Transient failures (connection errors, timeouts, 429, 5xx) are retried with
exponential backoff -- about a minute in total by default, enough to ride out
an SSH tunnel being reopened -- and client errors (other 4xx) fail immediately
with the server's message, since retrying a malformed request cannot succeed.

``ping`` measures round-trip time to the server so the agent trace can
separate network latency from generation time when the model is remote.
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass

import requests

from .prompts import PromptFormat

log = logging.getLogger(__name__)
_RETRY_STATUS = frozenset({429, 500, 502, 503, 504})


class LLMError(RuntimeError):
    """The server could not be reached, or kept failing after retries."""


class LLMRequestError(LLMError):
    """The server answered, but rejected this request (HTTP 4xx).

    Unlike a dead server this is specific to one prompt -- e.g. a context-length
    overflow -- so an evaluation records it against that task and moves on.
    """


@dataclass(frozen=True)
class Completion:
    text: str
    prompt_tokens: int      # server-reported; -1 if absent
    completion_tokens: int
    latency_s: float
    finish_reason: str


class LLMClient:
    def __init__(self, base_url: str, model: str, fmt: PromptFormat, *,
                 api_key: str | None = None, timeout: float = 600.0,
                 max_retries: int = 5, backoff: float = 2.0,
                 session: requests.Session | None = None) -> None:
        root = base_url.rstrip("/")
        self.root = root.removesuffix("/v1")
        self.model = model
        self.fmt = fmt
        self.timeout = timeout
        self.max_retries = max_retries
        self.backoff = backoff
        self.session = session or requests.Session()
        if api_key:
            self.session.headers["Authorization"] = f"Bearer {api_key}"

    def ping(self) -> float:
        """Round-trip seconds to ``/health``, or NaN if unreachable."""
        start = time.perf_counter()
        try:
            self.session.get(f"{self.root}/health", timeout=10).raise_for_status()
        except requests.RequestException:
            return math.nan
        return time.perf_counter() - start

    def generate(self, system: str, user: str, *, max_tokens: int,
                 temperature: float = 0.0, seed: int | None = 0) -> Completion:
        payload: dict = {"model": self.model, "max_tokens": max_tokens,
                         "temperature": temperature}
        if seed is not None:
            payload["seed"] = seed
        if self.fmt.chat_endpoint:
            payload["messages"] = [{"role": "system", "content": system},
                                   {"role": "user", "content": user}]
            path = "/v1/chat/completions"
        else:
            payload["prompt"] = self.fmt.render(system, user)
            if self.fmt.stop:
                payload["stop"] = list(self.fmt.stop)
            path = "/v1/completions"

        start = time.perf_counter()
        body = self._post(path, payload)
        latency = time.perf_counter() - start

        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] if self.fmt.chat_endpoint else choice["text"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError(f"unexpected response shape: {str(body)[:300]}") from exc
        usage = body.get("usage") or {}
        return Completion(
            text=text or "",
            prompt_tokens=int(usage.get("prompt_tokens", -1)),
            completion_tokens=int(usage.get("completion_tokens", -1)),
            latency_s=latency,
            finish_reason=str(choice.get("finish_reason") or ""),
        )

    def _post(self, path: str, payload: dict) -> dict:
        url = f"{self.root}{path}"
        last = "no attempt made"
        for attempt in range(self.max_retries + 1):
            if attempt:
                time.sleep(self.backoff * 2 ** (attempt - 1))
            try:
                resp = self.session.post(url, json=payload, timeout=self.timeout)
            except (requests.ConnectionError, requests.Timeout) as exc:
                last = f"{type(exc).__name__}: {exc}"
                log.warning("request to %s failed (%s); retrying", url, last)
                continue
            if resp.status_code in _RETRY_STATUS:
                last = f"HTTP {resp.status_code}: {resp.text[:200]}"
                log.warning("server returned %s; retrying", resp.status_code)
                continue
            if resp.status_code >= 400:
                raise LLMRequestError(f"HTTP {resp.status_code} from {url}: {resp.text[:500]}")
            return resp.json()
        raise LLMError(f"{url} failed after {self.max_retries + 1} attempts: {last}")
