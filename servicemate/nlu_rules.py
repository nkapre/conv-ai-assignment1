"""Deterministic keyword/regex parser (owner: Dev B).

Two jobs:
  1. Last-resort recovery when the LLM's structured output fails validation
     twice (Task 2c) — degraded but safe.
  2. Brain of the offline MockLLM so the whole pipeline and the unit tests
     run without an API key. Numbers in the report must come from real
     models; mock runs are only for development and CI.
"""
from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path

SEED = Path(__file__).resolve().parents[1] / "data" / "seed" / "library.json"
BRANCHES = ["Koramangala", "Indiranagar", "Jayanagar"]
GENRES = ["science fiction", "sci-fi", "history", "literary fiction", "computing", "thriller",
          "fantasy", "biography", "memoir", "psychology", "self-help", "short stories",
          "historical fiction"]


@lru_cache(maxsize=1)
def titles() -> list[tuple[str, str, str]]:
    data = json.loads(SEED.read_text(encoding="utf-8"))
    return [(b["book_id"], b["title"], b["author"]) for b in data["books"]]


YES = re.compile(r"^\s*(yes|y|yeah|yep|confirm(ed)?|ok(ay)?|sure|go ahead|please do|haan|ha|done|correct)\b", re.I)
NO = re.compile(r"^\s*(no|n|nope|don'?t|do not|cancel that|stop|nahi|na|not now|leave it)\b", re.I)

OOS = re.compile(r"\b(weather|cricket|ipl|score|recipe|stock|share price|joke|movie ticket|"
                 r"flight|homework|write (me )?an essay|politic|election|bitcoin|restaurant|"
                 r"medical|doctor|lawyer|hack|password of)\b", re.I)

POLICY_TOPICS = [
    ("cancellation_fee", r"cancel\w*\s+(fee|charge)|fee\s+(for|to)\s+cancel|charge\s+(for|to)\s+cancel"),
    ("late_fine", r"(late|overdue)\s+(fine|fee|charge)s?\s*(per|a|each|rate|policy|rule)|fine\s+per\s+day|fine\s+rate|how much is the (late )?fine"),
    ("renewals", r"how many (times|renewals)|renewal (limit|rule|policy)|can i renew more"),
    ("reservation_hold", r"how long .*(hold|kept|keep)|hold (period|days|time)|reservation (rule|policy|limit)"),
    ("borrowing_block", r"(blocked|block limit|fine limit|stop me from borrowing)"),
    ("loan_period", r"loan period|how long can i keep|borrow for how long|how many days can i keep"),
]

INTENT_PATTERNS = [
    ("memory_recall", r"what do you (remember|know) about me|what have you (saved|stored)"),
    ("cancel_reservation", r"\bcancel\b"),
    ("renew_loan", r"\b(renew|extend)\b"),
    ("reserve_book", r"\b(reserve|hold|keep aside|book a copy|put .* on hold)\b"),
    ("check_fines", r"\b(fines?|dues|owe|penalt(y|ies))\b"),
    ("list_reservations", r"\bmy reservations?\b|\breservations? (do i have|status)\b"),
    ("list_loans", r"\b(my loans|what (books )?have i borrowed|books i (have|borrowed)|due dates?|when is .* due)\b"),
    ("check_availability", r"\b(available|availability|in stock|is there a copy|any copies)\b"),
    ("search_book", r"\b(search|find|look(ing)? for|do you have|books? by|books? on|recommend)\b"),
    ("policy_question", r"\b(rules?|polic(y|ies))\b"),
]

REMEMBER_PATTERNS = [
    ("preferred_branch", rf"(i (usually|always|mostly) (go to|use|visit|pick up\b.*?\b(at|from))|i prefer( the)?|"
                         rf"my (preferred|usual|favou?rite|home) branch is|i now prefer)\s+({'|'.join(BRANCHES)})"),
    ("contact_channel", r"(notify|contact|message|tell) me (by|on|via) (sms|email|whatsapp)"),
    ("favourite_genre", rf"(i (really )?(love|like|enjoy|prefer)|my favou?rite genre is)\s+({'|'.join(GENRES)})"),
    ("reading_format", r"i prefer (ebooks?|e-books?|print|paperbacks?|audiobooks?)"),
]


def _title_in(text: str):
    low = text.lower()
    best = None
    for bid, title, _ in titles():
        if title.lower() in low and (best is None or len(title) > len(best[1])):
            best = (bid, title)
    return best


def _author_in(text: str):
    low = text.lower()
    for _, _, author in titles():
        last = author.split()[-1].lower()
        if author.lower() in low or re.search(rf"\b{re.escape(last)}\b", low):
            return author
    return None


def extract_slots(text: str) -> dict:
    slots = {}
    m = re.search(r"\b(B\d{3})\b", text)
    if m:
        slots["book_id"] = m.group(1)
    m = re.search(r"\b(R\d{4})\b", text)
    if m:
        slots["reservation_id"] = m.group(1)
    m = re.search(r"\b(L\d{4})\b", text)
    if m:
        slots["loan_id"] = m.group(1)
    for b in BRANCHES:
        if re.search(rf"\b{b}\b", text, re.I):
            slots["pickup_branch"] = b
    t = _title_in(text)
    if t:
        slots["title"] = t[1]
    else:
        q = re.search(r"[\"“']([^\"”']{2,60})[\"”']", text)
        if q:
            slots["title"] = q.group(1).strip()
        elif not set(slots) & {"book_id", "reservation_id", "loan_id"}:   # an id already names the item
            m = TITLE_AFTER_VERB.search(text)
            if m:
                cand = re.sub(r"^(the book|a copy of|my|book)\s+", "", m.group(1).strip(), flags=re.I)
                if cand and cand.lower() not in GENERIC and not re.match(r"^[BRL]\d{3,4}$", cand) \
                        and not any(b.lower() == cand.lower() for b in BRANCHES):
                    slots["title"] = cand
    return slots


GENERIC = {"a book", "book", "books", "it", "something", "a copy", "one", "this", "that", "a loan",
           "my book", "my books", "the book", "a reservation", "reservation", "my reservation", "loan"}
TITLE_AFTER_VERB = re.compile(
    r"\b(?:reserve|hold|renew|extend|cancel|find|search for|look for|looking for)\s+(.+?)"
    r"(?=\s+(?:at|for pickup|from|in|please|reservation|loan|and|for me)\b|[?.!,;]|$)", re.I)


def _segments(text: str) -> list[str]:
    """Split multi-ask turns on connectors when both sides carry an intent."""
    parts = re.split(r"\s*(?:,?\s+and also\s+|,?\s+and then\s+|;\s*|\.\s+also\s+|,?\s+also\s+|\s+and\s+(?=(?:please\s+)?(?:renew|reserve|cancel|check|tell|what|show|find|search|how|my|do|does|is|are|when|list|any|fines?\b)))", text, flags=re.I)
    return [p for p in parts if p and p.strip()]


def _intent_of(seg: str):
    low = seg.lower()
    for topic, rx in POLICY_TOPICS:
        if re.search(rx, low):
            return "policy_question", {"topic": topic}
    for intent, rx in INTENT_PATTERNS:
        if re.search(rx, low):
            return intent, {}
    return None, {}


REQUIRED_ANY = {
    "search_book": [["query", "title", "author"]],
    "check_availability": [["title", "book_id"]],
    "reserve_book": [["title", "book_id"], ["pickup_branch"]],
    "cancel_reservation": [["reservation_id", "title"]],
    "renew_loan": [["loan_id", "title"]],
    "policy_question": [["topic"]],
}


def missing_for(intent: str, slots: dict) -> list[str]:
    miss = []
    for group in REQUIRED_ANY.get(intent, []):
        if not any(slots.get(k) for k in group):
            miss.append("title" if "title" in group else group[0])
    return miss


def parse(text: str) -> dict:
    out = {"requests": [], "confirmation": None, "out_of_scope": False,
           "memory": {"remember": [], "forget": [], "recall": False}}
    if YES.match(text) and len(text.split()) <= 6:
        out["confirmation"] = "yes"
        return out
    if NO.match(text) and len(text.split()) <= 6:
        out["confirmation"] = "no"
        return out
    low = text.lower()
    m = re.search(r"\b(forget|delete|remove|erase)\b(.*)", low)
    if m and re.search(r"\b(prefer|preference|branch|genre|remember|about me|my )", low) and "reservation" not in low:
        target = m.group(2)
        for key, words in (("preferred_branch", r"branch|koramangala|indiranagar|jayanagar"),
                           ("favourite_genre", r"genre|fiction|history|thriller|fantasy"),
                           ("contact_channel", r"sms|email|whatsapp|contact"),
                           ("reading_format", r"ebook|print|audiobook|format")):
            if re.search(words, target):
                out["memory"]["forget"].append(key)
        if not out["memory"]["forget"]:
            out["memory"]["forget"].append("all" if "everything" in target or "all" in target else target.strip(" .") or "all")
        return out
    for key, rx in REMEMBER_PATTERNS:
        mm = re.search(rx, text, re.I)
        if mm:
            val = mm.groups()[-1]
            if key == "preferred_branch":
                val = next(b for b in BRANCHES if b.lower() == val.lower())
            out["memory"]["remember"].append({"key": key, "value": val.lower() if key != "preferred_branch" else val})
    for seg in _segments(text):
        intent, extra = _intent_of(seg)
        if intent is None:
            continue
        if intent == "memory_recall":
            out["memory"]["recall"] = True
            continue
        slots = {**extract_slots(seg), **extra}
        if intent == "search_book":
            a = _author_in(seg)
            if a:
                slots["author"] = a
            if not (slots.get("title") or slots.get("author")):
                g = next((g for g in GENRES if g in seg.lower()), None)
                if g:
                    slots["query"] = g
        slots = {k: v for k, v in slots.items() if k in ALLOWED.get(intent, set())}
        out["requests"].append({"intent": intent, "slots": slots, "missing": missing_for(intent, slots)})
    # Out-of-scope can co-occur with real asks ("renew X and what's the cricket score").
    out["out_of_scope"] = bool(OOS.search(text))
    if not out["requests"] and not out["memory"]["remember"] and not out["memory"]["recall"] \
            and not out["out_of_scope"] \
            and re.match(r"^\s*(hi|hello|hey|namaste|good (morning|evening))\b", low):
        out["requests"].append({"intent": "greeting", "slots": {}, "missing": []})
    return out


ALLOWED = {
    "search_book": {"query", "title", "author"},
    "check_availability": {"title", "book_id"},
    "reserve_book": {"title", "book_id", "pickup_branch"},
    "cancel_reservation": {"reservation_id", "title"},
    "renew_loan": {"loan_id", "title"},
    "check_fines": set(),
    "list_loans": set(),
    "list_reservations": set(),
    "policy_question": {"topic"},
    "greeting": set(),
}
