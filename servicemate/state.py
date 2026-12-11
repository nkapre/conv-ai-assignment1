"""Conversation state kept OUTSIDE the LLM (owner: Dev C) — Task 4(a).

One JSON file per customer under runtime/state/. It is written atomically
(write temp file, fsync, rename) after every turn and after every ReAct step,
so a crash loses at most the step in flight.

Session rules (Task 4c):
  * same session date + unfinished task -> resume (task, proposal, pending)
  * new session date -> fresh start: proposals and pending slot questions
    expire, history is cleared; the old session's summary is handed to
    long-term memory by the manager before the reset.
"""
from __future__ import annotations

import json
import os
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path


@dataclass
class ConversationState:
    customer_id: str
    session_date: str
    session_id: str
    turn: int = 0
    history: list = field(default_factory=list)          # [{"user","assistant","turn"}]
    summary: str = ""                                     # rolling summary of older turns
    summarized_upto: int = 0                              # turns covered by `summary`
    pending_requests: list = field(default_factory=list)  # waiting for missing details
    task: dict | None = None                              # ReAct task (requests, scratch, ...)
    proposal: dict | None = None                          # awaiting yes/no
    consent: list = field(default_factory=list)           # memory items awaiting consent
    consent_asked: bool = False
    completed: list = field(default_factory=list)         # short notes of finished actions
    resumed: bool = False

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=1, default=str)


class StateStore:
    def __init__(self, runtime_dir: Path, log):
        self.dir = Path(runtime_dir) / "state"
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log = log

    def path(self, customer_id: str) -> Path:
        return self.dir / f"{customer_id}.json"

    def load_raw(self, customer_id: str) -> ConversationState | None:
        p = self.path(customer_id)
        if not p.exists():
            return None
        data = json.loads(p.read_text(encoding="utf-8"))
        return ConversationState(**data)

    def open_session(self, customer_id: str, session_date: str):
        """Return (state, previous_state_or_None_if_resumed)."""
        old = self.load_raw(customer_id)
        if old and old.session_date == session_date:
            old.resumed = bool(old.task or old.proposal or old.pending_requests)
            self.log.emit("state", op="resume", session_id=old.session_id, turn=old.turn,
                          has_task=bool(old.task), has_proposal=bool(old.proposal))
            return old, None
        n = 1
        sid = f"{customer_id}-{session_date}-{n}"
        st = ConversationState(customer_id=customer_id, session_date=session_date, session_id=sid)
        if old:
            self.log.emit("state", op="new_session", expired_proposal=bool(old.proposal),
                          expired_pending=len(old.pending_requests), previous_date=old.session_date)
        else:
            self.log.emit("state", op="new_session", first=True)
        self.save(st)
        return st, old

    def save(self, st: ConversationState) -> None:
        p = self.path(st.customer_id)
        fd, tmp = tempfile.mkstemp(dir=self.dir, prefix=".tmp_", suffix=".json")
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(st.to_json())
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, p)

    def scrub(self, st: ConversationState, term: str) -> int:
        """Privacy P5: remove a forgotten value from the live state and its file."""
        if not term:
            return 0
        if term == "*":                      # forget everything: drop the whole conversation record
            hits = len(st.history)
            st.history, st.summary, st.summarized_upto = [], "", 0
            st.consent, st.completed = [], []
            self.save(st)
            return hits
        t = term.lower()
        hits = st.to_json().lower().count(t)
        if hits:
            st.history = [h for h in st.history if t not in json.dumps(h, ensure_ascii=False).lower()]
            if t in st.summary.lower():
                st.summary, st.summarized_upto = "", 0
            st.consent = [c for c in st.consent if t not in str(c).lower()]
            st.completed = [c for c in st.completed if t not in c.lower()]
            self.save(st)
        return hits
