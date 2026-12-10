"""Provider-neutral LLM interface + logging/cost/cache wrapper (owner: Dev B).

Model spec strings (CLI --nlu-model / --agent-model):
  mock                                  deterministic offline test double
  ollama:<model>                        local Ollama  (OLLAMA_BASE_URL)
  groq:<model>                          Groq OpenAI-compatible API (GROQ_API_KEY)
  openai:<model>                        OpenAI (OPENAI_API_KEY)
  compat:<model>                        any OpenAI-compatible server, e.g. vLLM
                                        on BITS Prayogshala (COMPAT_BASE_URL,
                                        COMPAT_API_KEY)
  anthropic:<model>                     Anthropic Messages API (ANTHROPIC_API_KEY)
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import dataclass, field
from pathlib import Path

from ..config import price_for
from ..tokens import count_messages, count_tokens


@dataclass
class LLMResponse:
    text: str
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    model: str
    usage_source: str = "provider"   # provider | estimate
    cached: bool = False
    raw: dict = field(default_factory=dict)


class LLMError(RuntimeError):
    pass


class BaseClient:
    spec: str = "base"

    def complete(self, messages: list[dict], *, temperature: float, max_tokens: int,
                 json_mode: bool, meta: dict) -> LLMResponse:  # pragma: no cover
        raise NotImplementedError


class TrackedLLM:
    """Wraps a client: logs every call, computes cost, optional exact cache."""

    def __init__(self, client: BaseClient, log, cache_path: Path | None = None):
        self.client = client
        self.log = log
        self.spec = client.spec
        self.cache_path = cache_path
        self._cache: dict[str, dict] = {}
        if cache_path and cache_path.exists():
            try:
                self._cache = json.loads(cache_path.read_text(encoding="utf-8"))
            except json.JSONDecodeError:
                self._cache = {}

    def purge(self, term: str) -> int:
        """Drop cached outputs that mention a forgotten value (privacy rule P5)."""
        if not self.cache_path or not term:
            return 0
        before = len(self._cache)
        self._cache = {k: v for k, v in self._cache.items()
                       if term.lower() not in v["text"].lower()}
        self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        return before - len(self._cache)

    def _key(self, messages, temperature, max_tokens, json_mode) -> str:
        blob = json.dumps([self.spec, messages, temperature, max_tokens, json_mode],
                          sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()

    def complete(self, messages: list[dict], *, purpose: str, temperature: float = 0.0,
                 max_tokens: int = 400, json_mode: bool = False, meta: dict | None = None,
                 use_cache: bool = False) -> LLMResponse:
        meta = meta or {}
        key = self._key(messages, temperature, max_tokens, json_mode)
        # Only deterministic calls are cacheable (temperature 0).
        cacheable = use_cache and self.cache_path is not None and temperature == 0.0
        if cacheable and key in self._cache:
            c = self._cache[key]
            resp = LLMResponse(text=c["text"], prompt_tokens=0, completion_tokens=0,
                               latency_ms=0.0, model=self.spec, usage_source="cache",
                               cached=True)
        else:
            try:
                resp = self.client.complete(messages, temperature=temperature,
                                            max_tokens=max_tokens, json_mode=json_mode,
                                            meta=meta)
            except Exception as exc:  # network / provider errors are logged, re-raised
                self.log.emit("llm_call", purpose=purpose, model=self.spec, ok=False,
                              error=f"{type(exc).__name__}: {exc}"[:300],
                              prompt_tokens=count_messages(messages), completion_tokens=0,
                              latency_ms=None, cost_usd=0.0, temperature=temperature)
                raise
            if cacheable:
                self._cache[key] = {"text": resp.text}
                self.cache_path.write_text(json.dumps(self._cache), encoding="utf-8")
        pin, pout = price_for(self.spec)
        cost = (resp.prompt_tokens * pin + resp.completion_tokens * pout) / 1e6
        self.log.emit("llm_call", purpose=purpose, model=self.spec, ok=True,
                      prompt_tokens=resp.prompt_tokens,
                      completion_tokens=resp.completion_tokens,
                      latency_ms=round(resp.latency_ms, 1), cost_usd=round(cost, 8),
                      usage_source=resp.usage_source, cached=resp.cached,
                      temperature=temperature, max_tokens=max_tokens, json_mode=json_mode,
                      **_output_fields(resp.text))
        return resp


def _output_fields(text: str) -> dict:
    """Privacy rule P4: the log keeps no free text by default, only a
    fingerprint + length. Set SERVICEMATE_LOG_TEXT=1 for local debugging."""
    out = {"output_chars": len(text),
           "output_sha": hashlib.sha256(text.encode()).hexdigest()[:10]}
    if os.environ.get("SERVICEMATE_LOG_TEXT") == "1":
        out["output"] = text[:600]
    return out


def _estimate(messages, text, model, t0, raw=None) -> LLMResponse:
    return LLMResponse(text=text, prompt_tokens=count_messages(messages),
                       completion_tokens=count_tokens(text),
                       latency_ms=(time.perf_counter() - t0) * 1000, model=model,
                       usage_source="estimate", raw=raw or {})


def make_llm(spec: str, log, cache_dir: Path | None = None) -> TrackedLLM:
    from .providers import AnthropicClient, OllamaClient, OpenAICompatClient
    from .mock import MockLLM

    if spec == "mock" or spec.startswith("mock:"):
        fault = float(spec.split(":", 1)[1]) if ":" in spec else float(
            os.environ.get("MOCK_FAULT_RATE", "0"))
        client: BaseClient = MockLLM(fault_rate=fault)
    else:
        provider, _, model = spec.partition(":")
        if provider == "ollama":
            client = OllamaClient(model)
        elif provider == "anthropic":
            client = AnthropicClient(model)
        elif provider in ("groq", "openai", "compat"):
            client = OpenAICompatClient(provider, model)
        else:
            raise LLMError(f"unknown model spec {spec!r}")
        client.spec = spec
    cache_path = None
    if cache_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / ("cache_" + spec.replace(":", "_").replace("/", "_") + ".json")
    return TrackedLLM(client, log, cache_path)
