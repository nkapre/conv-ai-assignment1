"""Token budget for every prompt (owner: Dev C) — Task 4(e).

A prompt is a list of Sections. Priority 0 sections (system prompt, rules in
force, current task state, the user's message) are never cut. The budget is
settings.context_budget minus settings.reply_reserve.

Strategies
  priority (default)  cut cuttable sections from the lowest priority upward
                      (history first, then summary, then memory, then the
                      oldest scratch steps); each is trimmed, not just dropped.
  fifo (alternative)  concatenate everything in order and drop from the
                      front of the cuttable text until it fits (classic
                      sliding window) - this can cut memory before history.
"""
from __future__ import annotations

from dataclasses import dataclass

from .tokens import count_tokens, truncate_to


@dataclass
class Section:
    name: str
    priority: int        # 0 = never cut; larger = cut earlier
    text: str
    cuttable: bool


def fit(sections: list[Section], settings, log, purpose: str) -> tuple[str, str]:
    """Return (system_text, user_text) within budget; logs a `budget` event."""
    budget = settings.context_budget - settings.reply_reserve
    secs = [Section(s.name, s.priority, s.text or "", s.cuttable) for s in sections]
    before = {s.name: count_tokens(s.text) for s in secs}
    total = sum(before.values())
    cut = {}
    if total > budget:
        if settings.budget_strategy == "fifo":
            over = total - budget
            for s in secs:                       # front of the prompt goes first
                if not s.cuttable or over <= 0:
                    continue
                t = count_tokens(s.text)
                keep = max(0, t - over)
                s.text = _keep_tail(s.text, keep)
                over -= t - count_tokens(s.text)
                cut[s.name] = t - count_tokens(s.text)
        else:
            over = total - budget
            for s in sorted([s for s in secs if s.cuttable], key=lambda s: -s.priority):
                if over <= 0:
                    break
                t = count_tokens(s.text)
                keep = max(0, t - over)
                # history/scratch: keep the newest part; memory/summary: keep the top-ranked start
                s.text = _keep_tail(s.text, keep) if s.name in ("history", "scratch") else truncate_to(s.text, keep)
                over -= t - count_tokens(s.text)
                cut[s.name] = t - count_tokens(s.text)
    after = {s.name: count_tokens(s.text) for s in secs}
    log.emit("budget", purpose=purpose, strategy=settings.budget_strategy, budget=budget,
             before=before, after=after, cut=cut, total_before=total, total_after=sum(after.values()),
             over_budget=sum(after.values()) > budget)
    sys_parts = [s.text for s in secs if s.name in ("system", "rules") and s.text]
    user_parts = [f"## {s.name}\n{s.text}" for s in secs if s.name not in ("system", "rules") and s.text]
    return "\n\n".join(sys_parts), "\n\n".join(user_parts)


def _keep_tail(text: str, keep_tokens: int) -> str:
    if keep_tokens <= 0:
        return ""
    lines = text.splitlines()
    out = []
    for line in reversed(lines):
        if count_tokens("\n".join([line] + out)) > keep_tokens:
            break
        out.insert(0, line)
    return "\n".join(out)
