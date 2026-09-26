"""Token counting for prompt budgeting.

The budget is only as accurate as the counter. Codestral (vocab 32,768) and the
GPT-NeoX checkpoints (vocab 50,277) disagree on the same text, so counts never
transfer across models.

Preference order: ``ServerCounter`` asks the serving engine's ``/tokenize``
endpoint, so it is exact by construction and needs no local tokenizer files;
``HFCounter`` loads a tokenizer locally; ``HeuristicCounter`` estimates.
"""

from __future__ import annotations

import logging
import math
import threading
from collections import OrderedDict
from typing import Literal, Protocol

import requests

log = logging.getLogger(__name__)
Keep = Literal["head", "tail"]


class TokenCounter(Protocol):
    name: str

    def count(self, text: str) -> int: ...

    def truncate(self, text: str, max_tokens: int, keep: Keep = "head") -> str: ...


def _snap(text: str, keep: Keep) -> str:
    """Trim a truncated string back to a whole line so fragments stay readable."""
    if keep == "head":
        cut = text.rfind("\n")
        return text[:cut] if cut > len(text) // 2 else text
    cut = text.find("\n")
    return text[cut + 1:] if 0 <= cut < len(text) // 2 else text


class _Cache:
    """Small LRU so the same chunk is not re-tokenised on every agent turn."""

    def __init__(self, size: int = 4096) -> None:
        self._data: OrderedDict[str, int] = OrderedDict()
        self._size = size
        self._lock = threading.Lock()

    def get(self, key: str) -> int | None:
        with self._lock:
            val = self._data.get(key)
            if val is not None:
                self._data.move_to_end(key)
            return val

    def put(self, key: str, val: int) -> None:
        with self._lock:
            self._data[key] = val
            if len(self._data) > self._size:
                self._data.popitem(last=False)


class HeuristicCounter:
    """Character-based estimate. ~3.5 chars/token is conservative for code."""

    def __init__(self, chars_per_token: float = 3.5) -> None:
        self.cpt = chars_per_token
        self.name = f"heuristic-{chars_per_token}"

    def count(self, text: str) -> int:
        return math.ceil(len(text) / self.cpt)

    def truncate(self, text: str, max_tokens: int, keep: Keep = "head") -> str:
        limit = max(0, int(max_tokens * self.cpt))
        if len(text) <= limit:
            return text
        return _snap(text[:limit] if keep == "head" else text[-limit:], keep)


class HFCounter:
    """Exact counts from a Hugging Face tokenizer (downloads tokenizer files only)."""

    def __init__(self, name_or_path: str) -> None:
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(name_or_path)
        self.name = name_or_path
        self._cache = _Cache()

    def _ids(self, text: str) -> list[int]:
        return self.tok(text, add_special_tokens=False)["input_ids"]

    def count(self, text: str) -> int:
        hit = self._cache.get(text)
        if hit is None:
            hit = len(self._ids(text))
            self._cache.put(text, hit)
        return hit

    def truncate(self, text: str, max_tokens: int, keep: Keep = "head") -> str:
        ids = self._ids(text)
        if len(ids) <= max_tokens:
            return text
        ids = ids[:max_tokens] if keep == "head" else ids[-max_tokens:]
        return _snap(self.tok.decode(ids), keep)


class ServerCounter:
    """Exact counts from a vLLM server's ``/tokenize`` and ``/detokenize`` endpoints."""

    def __init__(self, base_url: str, model: str, *, session: requests.Session | None = None,
                 timeout: float = 30.0) -> None:
        root = base_url.rstrip("/")
        self.root = root[:-3] if root.endswith("/v1") else root
        self.model = model
        self.name = f"server:{model}"
        self.session = session or requests.Session()
        self.timeout = timeout
        self.max_model_len: int | None = None
        self._cache = _Cache()
        self._tokenize("probe")  # fail fast if the endpoint is missing

    def _tokenize(self, text: str) -> list[int]:
        resp = self.session.post(f"{self.root}/tokenize", timeout=self.timeout, json={
            "model": self.model, "prompt": text, "add_special_tokens": False})
        resp.raise_for_status()
        body = resp.json()
        self.max_model_len = body.get("max_model_len", self.max_model_len)
        return body["tokens"]

    def count(self, text: str) -> int:
        hit = self._cache.get(text)
        if hit is None:
            hit = len(self._tokenize(text))
            self._cache.put(text, hit)
        return hit

    def truncate(self, text: str, max_tokens: int, keep: Keep = "head") -> str:
        ids = self._tokenize(text)
        if len(ids) <= max_tokens:
            return text
        ids = ids[:max_tokens] if keep == "head" else ids[-max_tokens:]
        try:
            resp = self.session.post(f"{self.root}/detokenize", timeout=self.timeout,
                                     json={"model": self.model, "tokens": ids})
            resp.raise_for_status()
            return _snap(resp.json()["prompt"], keep)
        except (requests.RequestException, KeyError, ValueError):
            # Proportional character cut: never exact, but always within budget
            # once the caller re-counts.
            frac = max_tokens / max(len(self._tokenize(text)), 1)
            n = int(len(text) * frac)
            return _snap(text[:n] if keep == "head" else text[-n:], keep)


def make_counter(tokenizer: str | None, *, base_url: str | None = None,
                 model: str | None = None) -> TokenCounter:
    """``server`` asks the model server; an HF id loads locally; None estimates."""
    if not tokenizer:
        return HeuristicCounter()
    try:
        if tokenizer == "server":
            if not (base_url and model):
                raise ValueError("server token counting needs a base URL and model")
            return ServerCounter(base_url, model)
        return HFCounter(tokenizer)
    except Exception as exc:  # any failure degrades to the heuristic
        log.warning("token counter %r unavailable (%s); using heuristic counts", tokenizer, exc)
        return HeuristicCounter()
