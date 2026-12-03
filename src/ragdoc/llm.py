"""LLM layer behind a small interface. Swapping the model is a change in config.yaml, not in code.

Every call asks for JSON that matches a schema (Ollama structured outputs), so the graph routes on
parsed fields, never on free text. Failures are typed so the API can map them to status codes:

  LLMUnavailable  server unreachable or model not present   -> 503
  LLMTimeout      the call exceeded llm.request_timeout_s    -> 504
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any, Protocol

import httpx

from .config import LLMConfig


class LLMError(Exception):
    """Any failure of the language model backend."""


class LLMUnavailable(LLMError):
    """The backend cannot serve requests (not running, model not pulled, failed to load)."""


class LLMTimeout(LLMError):
    """A single call took longer than the configured timeout."""


@dataclass
class LLMResult:
    data: dict[str, Any] | None          # parsed JSON, or None when the output did not parse
    raw: str
    stats: dict[str, float] = field(default_factory=dict)


class LLM(Protocol):
    model: str

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> LLMResult: ...

    def health(self) -> tuple[bool, str]: ...


class OllamaLLM:
    """Local Ollama server. CPU-only settings (threads, no GPU layers) come from config."""

    def __init__(self, cfg: LLMConfig) -> None:
        self._cfg = cfg
        self.model = cfg.model
        self._client = httpx.Client(base_url=cfg.base_url, timeout=cfg.request_timeout_s)

    def complete_json(self, system: str, user: str, schema: dict[str, Any], max_tokens: int) -> LLMResult:
        payload = {
            "model": self._cfg.model,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "stream": False,
            "format": schema,
            "keep_alive": self._cfg.keep_alive,
            "options": {
                "num_thread": self._cfg.num_thread,
                "num_gpu": self._cfg.num_gpu,
                "num_ctx": self._cfg.num_ctx,
                "num_predict": max_tokens,
                "temperature": self._cfg.temperature,
            },
        }
        start = time.perf_counter()
        try:
            resp = self._client.post("/api/chat", json=payload)
        except httpx.TimeoutException as exc:
            raise LLMTimeout(f"LLM call exceeded {self._cfg.request_timeout_s}s") from exc
        except httpx.TransportError as exc:
            raise LLMUnavailable(f"LLM server unreachable at {self._cfg.base_url}: {exc}") from exc
        if resp.status_code == 404:
            raise LLMUnavailable(f"model {self._cfg.model} is not available: {resp.text[:200]}")
        if resp.status_code >= 500:
            raise LLMUnavailable(f"LLM server error {resp.status_code}: {resp.text[:200]}")
        if resp.status_code != 200:
            raise LLMError(f"LLM request rejected {resp.status_code}: {resp.text[:200]}")
        body = resp.json()
        raw = body.get("message", {}).get("content", "")
        try:
            data = json.loads(raw)
            if not isinstance(data, dict):
                data = None
        except json.JSONDecodeError:  # e.g. output cut by num_predict
            data = None
        stats = {
            "wall_s": round(time.perf_counter() - start, 2),
            "prompt_tokens": body.get("prompt_eval_count", 0),
            "prompt_s": round(body.get("prompt_eval_duration", 0) / 1e9, 2),
            "gen_tokens": body.get("eval_count", 0),
            "gen_s": round(body.get("eval_duration", 0) / 1e9, 2),
        }
        return LLMResult(data, raw, stats)

    def health(self) -> tuple[bool, str]:
        """Cheap check used at startup and by the API: is the server up and the model pulled?"""
        try:
            resp = self._client.get("/api/tags", timeout=5)
            resp.raise_for_status()
        except httpx.HTTPError as exc:
            return False, f"LLM server unreachable at {self._cfg.base_url}: {exc}"
        names = [m.get("name", "") for m in resp.json().get("models", [])]
        if not any(n == self._cfg.model or n.startswith(self._cfg.model + ":") for n in names):
            return False, f"model {self._cfg.model} not pulled (found {names})"
        return True, "ok"

    def warm_up(self) -> None:
        """Load the model into memory so the first real request does not pay the cold start."""
        self.complete_json("Reply with JSON.", 'Return {"ok": true}.',
                           {"type": "object", "properties": {"ok": {"type": "boolean"}}}, 8)


def get_llm(cfg: LLMConfig) -> LLM:
    if cfg.provider == "ollama":
        return OllamaLLM(cfg)
    raise ValueError(f"unknown LLM provider: {cfg.provider}")
