"""Token counting (shared utility, owner: Dev C).

Provider-reported usage is always preferred for cost (llm_call events).
For *budgeting before a call* we need a local estimate. If `tiktoken` is
installed we use cl100k_base; otherwise a calibrated heuristic of
~4 characters per token for English (Hinglish/code-mixed text tends to
run ~10-20% higher, which the budget's safety margin absorbs).
"""
from __future__ import annotations

import math

try:  # optional dependency
    import tiktoken  # type: ignore
    _ENC = tiktoken.get_encoding("cl100k_base")
except Exception:  # pragma: no cover - depends on environment
    _ENC = None

METHOD = "tiktoken:cl100k_base" if _ENC else "heuristic:chars/4"


def count_tokens(text: str) -> int:
    if not text:
        return 0
    if _ENC is not None:
        return len(_ENC.encode(text))
    return max(1, math.ceil(len(text) / 4))


def count_messages(messages: list[dict]) -> int:
    # +4 per message approximates role/formatting overhead in chat APIs.
    return sum(count_tokens(m.get("content", "")) + 4 for m in messages)


def truncate_to(text: str, max_tokens: int) -> str:
    if count_tokens(text) <= max_tokens:
        return text
    if _ENC is not None:
        return _ENC.decode(_ENC.encode(text)[:max_tokens]) + " …"
    return text[: max(0, max_tokens * 4 - 2)] + " …"
