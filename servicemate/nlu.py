"""Understand step: user turn -> validated structured request (owner: Dev B).

Prompting approaches compared in Task 2(b):
  zero_shot  schema + instructions only            (prompts/nlu_zero_shot.md)
  few_shot   schema + 8 worked examples incl. hard  (prompts/nlu_few_shot.md)

Recovery strategy (Task 2c), in order:
  R0  tolerant extraction (code fences, prose around JSON)
  R1  re-prompt once with the exact validation errors ("repair" call)
  R2  deterministic rule parser fallback (nlu_rules.parse) — flagged so the
      manager is more conservative (asks before acting on low-confidence parses)
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from . import nlu_rules
from .validation import check, extract_json

SCHEMA_HINT = """{
  "requests": [ {"intent": "<one of: search_book, check_availability, reserve_book, cancel_reservation, renew_loan, check_fines, list_loans, list_reservations, policy_question, greeting>",
                 "slots": {"title": str?, "author": str?, "query": str?, "book_id": "B###"?, "pickup_branch": "Koramangala|Indiranagar|Jayanagar"?,
                           "reservation_id": "R####"?, "loan_id": "L####"?, "topic": "late_fine|renewals|reservation_hold|cancellation_fee|borrowing_block|loan_period"?},
                 "missing": [names of required details the customer has not given]} ],
  "confirmation": "yes" | "no" | null,
  "out_of_scope": true | false,
  "memory": {"remember": [{"key": "preferred_branch|favourite_genre|favourite_author|contact_channel|reading_format", "value": str}],
             "forget": [key or description], "recall": true | false}
}"""


@dataclass
class Understanding:
    data: dict
    errors: list = field(default_factory=list)
    repairs: list = field(default_factory=list)
    recovery: str = "none"          # none | extracted | reprompt | rules_fallback
    llm_calls: int = 0

    @property
    def requests(self):
        return self.data.get("requests", [])


def _load(prompts_dir: Path, name: str) -> str:
    return (prompts_dir / name).read_text(encoding="utf-8")


def build_messages(user_text: str, *, mode: str, prompts_dir: Path, session_date: str,
                   pending: list | None, last_assistant: str | None) -> list[dict]:
    body = _load(prompts_dir, f"nlu_{mode}.md").replace("{{SCHEMA}}", SCHEMA_HINT)
    body = body.replace("{{DATE}}", session_date)
    ctx = []
    if last_assistant:
        ctx.append(f"Assistant's previous message: {last_assistant[:300]}")
    if pending:
        ctx.append("Requests still waiting for details: " + json.dumps(pending, ensure_ascii=False))
    user = ("\n".join(ctx) + "\n\n" if ctx else "") + f"Customer message: {user_text}\nJSON:"
    return [{"role": "system", "content": body}, {"role": "user", "content": user}]


def understand(user_text: str, *, llm, settings, log, session_date: str,
               pending: list | None = None, last_assistant: str | None = None,
               mode: str | None = None, temperature: float | None = None) -> Understanding:
    mode = mode or settings.nlu_mode
    temperature = settings.nlu_temperature if temperature is None else temperature
    msgs = build_messages(user_text, mode=mode, prompts_dir=settings.prompts_dir,
                          session_date=session_date, pending=pending, last_assistant=last_assistant)
    meta = {"user_text": user_text, "pending": pending}
    u = Understanding(data={})
    attempts = 0
    while True:
        attempts += 1
        resp = llm.complete(msgs, purpose="nlu" if attempts == 1 else "nlu_repair",
                            temperature=temperature, max_tokens=350, json_mode=True,
                            meta={**meta, "attempt": attempts}, use_cache=settings.use_cache)
        u.llm_calls += 1
        try:
            obj = extract_json(resp.text)
            if resp.text.strip()[:1] != "{":
                u.recovery = "extracted"
            clean, errors, repairs = check(obj)
        except (ValueError, json.JSONDecodeError) as e:
            clean, errors, repairs = {}, [f"invalid JSON: {e}"], []
        u.repairs += repairs
        if not errors:
            u.data = clean
            if attempts > 1:
                u.recovery = "reprompt"
            break
        u.errors += errors
        if attempts > settings.max_nlu_retries:
            obj = nlu_rules.parse(user_text)
            clean, errors2, repairs2 = check(obj)
            u.data, u.recovery = clean, "rules_fallback"
            u.repairs += repairs2
            break
        msgs = msgs + [{"role": "assistant", "content": resp.text[:800]},
                       {"role": "user", "content": "Your JSON failed these checks:\n- " +
                        "\n- ".join(errors) + "\nReturn ONLY the corrected JSON object."}]
    log.emit("nlu", mode=mode, temperature=temperature, recovery=u.recovery,
             n_errors=len(u.errors), errors=u.errors[:5], repairs=u.repairs[:5],
             intents=[r["intent"] for r in u.requests],
             slot_keys=[sorted(r["slots"]) for r in u.requests],
             missing=[r["missing"] for r in u.requests],
             confirmation=u.data.get("confirmation"), out_of_scope=u.data.get("out_of_scope"),
             memory_ops={k: (len(v) if isinstance(v, list) else v)
                         for k, v in u.data.get("memory", {}).items()},
             llm_calls=u.llm_calls)
    return u
