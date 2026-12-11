"""Append-only JSONL event log (owner: Dev C).

One JSON object per line. Every number in the report is computed from this
file by eval/report_tables.py, so each event carries enough keys to group
by run, case, session, turn, model and purpose.

Event types
  run_start   settings snapshot, git commit, python version
  turn        user text (redacted), route, reply (redacted), turn tokens
  llm_call    purpose, model, prompt/completion tokens, latency, cost, ok
  tool_call   tool, args (redacted), ok, error_code, latency, duplicate
  nlu         parsed requests, validation errors, recovery path
  react_step  step, thought, action, observation summary
  memory      op (write/update/forget/retrieve), key, value fingerprint
  budget      per-section token allocation and what was cut
  state       checkpoint saved / resumed
  case_result eval outcome for one test case
"""
from __future__ import annotations

import json
import os
import platform
import subprocess
import threading
import time
import uuid
from pathlib import Path

from . import privacy

_LOCK = threading.Lock()


class _TapMixin:
    """`with log.tap() as events:` collects every event emitted inside the block."""
    from contextlib import contextmanager as _cm

    @_cm
    def tap(self):
        events: list = []
        self.taps.append(events)
        try:
            yield events
        finally:   # remove by identity: two empty taps compare equal
            self.taps[:] = [t for t in self.taps if t is not events]


class EventLog(_TapMixin):
    def __init__(self, path: Path, run_id: str | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id or os.environ.get("SERVICEMATE_RUN_ID") or uuid.uuid4().hex[:8]
        self.context: dict = {}   # case_id, session_id, customer, turn
        self.taps: list[list] = []  # in-process listeners (manager collects per-turn events)

    def set_context(self, **kv) -> None:
        for k, v in kv.items():
            if k == "customer":
                v = privacy.pseudonym(v)
            elif k == "session_id":
                v = _pseudo_session(v)
            self.context[k] = v

    def emit(self, event: str, **fields) -> dict:
        rec = {"ts": round(time.time(), 3), "run_id": self.run_id, "event": event}
        rec.update(self.context)
        if "session_id" in fields:
            fields["session_id"] = _pseudo_session(fields["session_id"])
        rec.update(privacy.redact(fields))
        line = json.dumps(rec, ensure_ascii=False, default=str)
        with _LOCK, self.path.open("a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        for t in self.taps:
            t.append(rec)
        return rec

    def run_header(self, settings, argv=None) -> None:
        try:
            commit = subprocess.run(["git", "rev-parse", "--short", "HEAD"],
                                    capture_output=True, text=True, timeout=5,
                                    cwd=Path(__file__).parent).stdout.strip() or None
        except Exception:
            commit = None
        self.emit("run_start", settings=settings.snapshot(), argv=argv,
                  python=platform.python_version(), platform=platform.platform(),
                  git_commit=commit, code_sha=code_fingerprint())


def code_fingerprint() -> str:
    """SHA-256 (first 12 hex) over the code, prompts and seed data, so a run can be tied to the exact
    files it used even without git (e.g. a copy unpacked from a ZIP)."""
    import hashlib
    root = Path(__file__).resolve().parents[1]
    h = hashlib.sha256()
    files = [p for pat in ("servicemate/**/*.py", "eval/*.py", "eval/*.sh", "prompts/*", "data/**/*.json")
             for p in root.glob(pat) if p.is_file() and "__pycache__" not in p.parts]
    for p in sorted(set(files)):
        h.update(p.relative_to(root).as_posix().encode() + b"\0" + p.read_bytes() + b"\0")
    return h.hexdigest()[:12]


def _pseudo_session(sid):
    """'C001-2026-11-20-1' -> 'cust_xxxxxxxx-2026-11-20-1' (no raw member id in the log)."""
    if not isinstance(sid, str) or "-" not in sid:
        return sid
    cid, rest = sid.split("-", 1)
    return f"{privacy.pseudonym(cid)}-{rest}" if not cid.startswith("cust_") else sid


class NullLog(_TapMixin):
    """Used by unit tests that do not care about logging."""

    def __init__(self):
        self.run_id = "null"
        self.context = {}
        self.taps = []
        self.events: list[dict] = []

    def emit(self, event: str, **fields) -> dict:
        rec = {"event": event, **self.context, **privacy.redact(fields)}
        self.events.append(rec)
        for t in self.taps:
            t.append(rec)
        return rec

    def run_header(self, settings, argv=None) -> None:
        pass


def read_log(path: Path) -> list[dict]:
    out = []
    with Path(path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
