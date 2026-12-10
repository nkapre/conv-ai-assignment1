"""HTTP clients for real LLM providers, stdlib only (owner: Dev B).

Each client returns provider-reported token usage when available, falling
back to the local estimate (usage_source="estimate") otherwise.
"""
from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.request

from .base import BaseClient, LLMError, LLMResponse, _estimate

TIMEOUT_S = float(os.environ.get("LLM_TIMEOUT_S", "60"))


def _post(url: str, payload: dict, headers: dict) -> dict:
    data = json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, method="POST",
                                 headers={"Content-Type": "application/json", **headers})
    last = None
    for attempt in range(3):           # transport-level retry with backoff
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT_S) as r:
                return json.loads(r.read().decode())
        except urllib.error.HTTPError as e:
            body = e.read().decode(errors="replace")[:300]
            last = LLMError(f"HTTP {e.code}: {body}")
            if e.code not in (429, 500, 502, 503, 504):
                break
        except (urllib.error.URLError, TimeoutError) as e:
            last = LLMError(str(e))
        time.sleep(1.5 * (attempt + 1))
    raise last or LLMError("request failed")


class OpenAICompatClient(BaseClient):
    BASES = {"groq": "https://api.groq.com/openai/v1",
             "openai": "https://api.openai.com/v1"}

    def __init__(self, provider: str, model: str):
        self.model = model
        if provider == "compat":
            # one server per model is allowed: COMPAT_BASE_URL_<MODEL> (e.g. COMPAT_BASE_URL_LLAMA8B) wins
            per_model = "COMPAT_BASE_URL_" + re.sub(r"[^A-Za-z0-9]", "_", model).upper()
            self.base = os.environ.get(per_model) or os.environ.get("COMPAT_BASE_URL", "http://localhost:8000/v1")
            self.key = os.environ.get("COMPAT_API_KEY", "none")
        else:
            self.base = self.BASES[provider]
            self.key = os.environ.get(f"{provider.upper()}_API_KEY")
            if not self.key:
                raise LLMError(f"{provider.upper()}_API_KEY is not set (see .env.example)")

    def complete(self, messages, *, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        payload = {"model": self.model, "messages": messages,
                   "temperature": temperature, "max_tokens": max_tokens}
        if json_mode:
            payload["response_format"] = {"type": "json_object"}
        t0 = time.perf_counter()
        out = _post(self.base + "/chat/completions", payload,
                    {"Authorization": f"Bearer {self.key}"})
        text = out["choices"][0]["message"].get("content") or ""
        usage = out.get("usage") or {}
        if "prompt_tokens" not in usage:
            return _estimate(messages, text, self.spec, t0, out)
        return LLMResponse(text=text, prompt_tokens=usage["prompt_tokens"],
                           completion_tokens=usage.get("completion_tokens", 0),
                           latency_ms=(time.perf_counter() - t0) * 1000, model=self.spec)


class OllamaClient(BaseClient):
    def __init__(self, model: str):
        self.model = model
        self.base = os.environ.get("OLLAMA_BASE_URL", "http://localhost:11434")

    def complete(self, messages, *, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        payload = {"model": self.model, "messages": messages, "stream": False,
                   "options": {"temperature": temperature, "num_predict": max_tokens,
                               "seed": 7}}
        if json_mode:
            payload["format"] = "json"
        t0 = time.perf_counter()
        out = _post(self.base + "/api/chat", payload, {})
        text = out.get("message", {}).get("content", "")
        if "prompt_eval_count" not in out:
            return _estimate(messages, text, self.spec, t0, out)
        return LLMResponse(text=text, prompt_tokens=out.get("prompt_eval_count", 0),
                           completion_tokens=out.get("eval_count", 0),
                           latency_ms=(time.perf_counter() - t0) * 1000, model=self.spec)


class AnthropicClient(BaseClient):
    def __init__(self, model: str):
        self.model = model
        self.key = os.environ.get("ANTHROPIC_API_KEY")
        self.base = os.environ.get("ANTHROPIC_API_URL", "https://api.anthropic.com")
        if not self.key:
            raise LLMError("ANTHROPIC_API_KEY is not set (see .env.example)")

    def complete(self, messages, *, temperature, max_tokens, json_mode, meta) -> LLMResponse:
        system = "\n\n".join(m["content"] for m in messages if m["role"] == "system")
        chat = [m for m in messages if m["role"] != "system"] or [
            {"role": "user", "content": "(no message)"}]
        payload = {"model": self.model, "max_tokens": max_tokens,
                   "temperature": temperature, "system": system, "messages": chat}
        t0 = time.perf_counter()
        out = _post(self.base + "/v1/messages", payload,
                    {"x-api-key": self.key, "anthropic-version": "2023-06-01"})
        text = "".join(b.get("text", "") for b in out.get("content", []))
        usage = out.get("usage") or {}
        return LLMResponse(text=text, prompt_tokens=usage.get("input_tokens", 0),
                           completion_tokens=usage.get("output_tokens", 0),
                           latency_ms=(time.perf_counter() - t0) * 1000, model=self.spec)
