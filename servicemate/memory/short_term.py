"""Short-term (within-session) memory strategies (owner: Dev C) — Task 4(b).

  full            every turn of the session verbatim
  window          only the last k turns verbatim (older turns are lost)
  summary_window  last k turns verbatim + an LLM-written rolling summary of
                  everything older (summary refreshed when turns fall out)

`history_text()` returns the text that goes into the prompt; `stats` reports
tokens used and turns dropped so eval_memory.py can compare strategies.
"""
from __future__ import annotations

from ..tokens import count_tokens


def _fmt(turns) -> str:
    return "\n".join(f"Customer: {t['user']}\nAssistant: {t['assistant']}" for t in turns)


def history_text(state, settings, llm=None, log=None) -> tuple[str, str, dict]:
    """Return (summary_text, recent_text, stats)."""
    turns = state.history
    k = settings.window_turns
    strategy = settings.stm_strategy
    if strategy == "full" or len(turns) <= k:
        recent, summary, dropped = turns, "", 0
    elif strategy == "window":
        recent, summary, dropped = turns[-k:], "", len(turns) - k
    else:  # summary_window
        older = turns[:-k]
        recent = turns[-k:]
        if llm is not None and state.summarized_upto < len(older):
            msgs = [{"role": "system", "content": (settings.prompts_dir / "summarize.md").read_text(encoding="utf-8")},
                    {"role": "user", "content": (f"Existing summary: {state.summary or '(none)'}\n\n"
                                                 f"New turns:\n{_fmt(older[state.summarized_upto:])}")}]
            resp = llm.complete(msgs, purpose="summarize", temperature=0.0, max_tokens=180,
                                meta={"turns": older}, use_cache=settings.use_cache)
            state.summary = resp.text.strip()
            state.summarized_upto = len(older)
        summary, dropped = state.summary, 0
    recent_text = _fmt(recent)
    stats = {"strategy": strategy, "turns_total": len(turns), "turns_verbatim": len(recent),
             "turns_dropped": dropped, "history_tokens": count_tokens(recent_text),
             "summary_tokens": count_tokens(summary)}
    if log:
        log.emit("memory", op="short_term", **stats)
    return summary, recent_text, stats
