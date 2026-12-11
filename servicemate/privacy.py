"""Privacy rules (owner: Dev C) — Task 4(d).

Rules implemented in code (not just in the prompt):
  P1  Ask before saving a personal preference (consent gate in manager).
  P2  "What do you remember about me?" is answered from the stores, not by
      the LLM, so the answer is complete and truthful.
  P3  Every memory/tool query is scoped by customer_id taken from the
      authenticated session, never from model output.
  P4  The log never holds raw personal details: names, emails, phone
      numbers are masked and customer ids are pseudonymised.
  P5  "Forget X" removes X from facts, episodes, summaries and the saved
      conversation state (memory.long_term.forget + state.scrub).
"""
from __future__ import annotations

import hashlib
import re

_EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
_PHONE = re.compile(r"(?:\+?91[\s-]?)?\b[6-9]\d{9}\b")
_CUSTOMER_ID = re.compile(r"\bC\d{3}\b")
_KNOWN_NAMES: set[str] = set()

SALT = "servicemate-v20"   # fixed so pseudonyms are stable across runs


def register_names(names) -> None:
    """Register synthetic customer names so they are masked in logs."""
    for n in names:
        for part in str(n).split():
            if len(part) > 2:
                _KNOWN_NAMES.add(part)


def pseudonym(customer_id: str | None) -> str | None:
    if not customer_id:
        return customer_id
    digest = hashlib.sha256((SALT + customer_id).encode()).hexdigest()[:8]
    return f"cust_{digest}"


def redact(text):
    """Mask personal details in a string (recursively for dict/list)."""
    if isinstance(text, dict):
        return {k: redact(v) for k, v in text.items()}
    if isinstance(text, list):
        return [redact(v) for v in text]
    if not isinstance(text, str):
        return text
    out = _EMAIL.sub("<email>", text)
    out = _PHONE.sub("<phone>", out)
    out = _CUSTOMER_ID.sub(lambda m: pseudonym(m.group(0)), out)
    for name in _KNOWN_NAMES:
        out = re.sub(rf"\b{re.escape(name)}\b", "<name>", out)
    return out


def value_fingerprint(value: str) -> str:
    """Log memory values as a fingerprint only (P4 + P5: forgotten values
    never appear in the append-only log)."""
    return hashlib.sha256((SALT + str(value).lower()).encode()).hexdigest()[:10]


EXPLICIT_CONSENT = re.compile(r"\b(remember|save|note|keep in mind|yaad)\b", re.I)


def has_explicit_consent(user_text: str) -> bool:
    """A user who says "remember that..." has already given consent (P1)."""
    return bool(EXPLICIT_CONSENT.search(user_text or ""))


def what_do_you_remember(store, customer_id: str) -> str:
    """P2: deterministic, complete listing of everything stored."""
    facts = store.list_facts(customer_id)
    episodes = store.list_episodes(customer_id)
    if not facts and not episodes:
        return "I don't have anything saved about you."
    lines = ["Here is everything I have saved about you:"]
    if facts:
        lines.append("Preferences and facts:")
        lines += [f"  - {f['key'].replace('_', ' ')}: {f['value']} (saved {f['updated'][:10]})"
                  for f in facts]
    if episodes:
        lines.append("Past requests:")
        lines += [f"  - {e['session_date']}: {e['text']}" for e in episodes]
    lines.append("You can ask me to forget any of these.")
    return "\n".join(lines)
