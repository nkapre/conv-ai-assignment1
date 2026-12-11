"""Long-term memory across sessions (owner: Dev C) — Task 4(c,d).

Design (default): SQLite runtime/memory.db, every row keyed by customer_id
taken from the authenticated session (privacy P3).
  facts      (customer_id, key) -> value   one row per key: a changed fact
             REPLACES the old value (upsert), it is never appended.
  episodes   important past events (reservations, renewals, refusals) with an
             importance score 1-10, written by the manager after outcomes.
  summaries  one short summary per finished session.
  meta       last_seen date per customer (drives the session briefing).

Retrieval (`retrieve`) ranks facts + episodes + summaries by
    score = recency + importance + relevance
    recency   = 0.98 ** days_since(item)
    importance= importance / 10           (facts count as 8)
    relevance = 1.5 * keyword overlap score (BM25-like, normalised)
mode = hybrid (all three, default) | recency (alternative) | relevance.

Alternative design tested in eval_memory.py: "dump" - put every stored item
into the prompt with no ranking (cheap to build, grows without bound).

Forget (P5) is privacy-first: it deletes the fact AND every episode/summary
that mentions the forgotten value; the manager also scrubs the saved state
and the LLM response cache. Values are written to the event log only as
fingerprints, so the append-only log never holds them.
"""
from __future__ import annotations

import math
import re
import sqlite3
from contextlib import contextmanager
from datetime import date
from pathlib import Path

from ..privacy import value_fingerprint

SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (customer_id TEXT, key TEXT, value TEXT, updated TEXT,
    source_session TEXT, PRIMARY KEY (customer_id, key));
CREATE TABLE IF NOT EXISTS episodes (id INTEGER PRIMARY KEY AUTOINCREMENT, customer_id TEXT,
    session_date TEXT, kind TEXT, text TEXT, importance INT);
CREATE TABLE IF NOT EXISTS summaries (customer_id TEXT, session_date TEXT, text TEXT,
    PRIMARY KEY (customer_id, session_date));
CREATE TABLE IF NOT EXISTS meta (customer_id TEXT PRIMARY KEY, last_seen TEXT);
"""
_WORD = re.compile(r"[a-z0-9]+")
STOP = set("the a an of to for and or is my i me you your on in at it this that with be do".split())


def _words(t: str) -> list[str]:
    return [w for w in _WORD.findall(t.lower()) if w not in STOP]


class MemoryStore:
    def __init__(self, path: Path, log):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.log = log
        with self._conn() as c:
            c.executescript(SCHEMA)

    @contextmanager
    def _conn(self):
        """One transaction per call; the connection is always closed."""
        c = sqlite3.connect(str(self.path), timeout=5)
        c.row_factory = sqlite3.Row
        try:
            with c:
                yield c
        finally:
            c.close()

    # ------------------------------------------------------------ facts
    def upsert_fact(self, cid: str, key: str, value: str, on: str, session_id: str) -> str:
        with self._conn() as c:
            old = c.execute("SELECT value FROM facts WHERE customer_id=? AND key=?", (cid, key)).fetchone()
            c.execute("INSERT INTO facts VALUES (?,?,?,?,?) ON CONFLICT(customer_id, key) DO UPDATE "
                      "SET value=excluded.value, updated=excluded.updated, source_session=excluded.source_session",
                      (cid, key, value, on, session_id))
        op = "unchanged" if old and old["value"] == value else ("update" if old else "write")
        self.log.emit("memory", op=op, key=key, value_fp=value_fingerprint(value),
                      old_fp=value_fingerprint(old["value"]) if old else None)
        return op

    def get_fact(self, cid: str, key: str):
        with self._conn() as c:
            r = c.execute("SELECT value FROM facts WHERE customer_id=? AND key=?", (cid, key)).fetchone()
        return r["value"] if r else None

    def list_facts(self, cid: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT key, value, updated FROM facts WHERE customer_id=? ORDER BY key", (cid,))]

    # ------------------------------------------------------------ episodes / summaries
    def add_episode(self, cid: str, on: str, kind: str, text: str, importance: int) -> None:
        with self._conn() as c:
            c.execute("INSERT INTO episodes (customer_id, session_date, kind, text, importance) "
                      "VALUES (?,?,?,?,?)", (cid, on, kind, text, importance))
        self.log.emit("memory", op="episode", kind=kind, importance=importance, text_chars=len(text))

    def list_episodes(self, cid: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT session_date, kind, text, importance FROM episodes WHERE customer_id=? "
                "ORDER BY id", (cid,))]

    def save_summary(self, cid: str, on: str, text: str) -> None:
        if not text:
            return
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO summaries VALUES (?,?,?)", (cid, on, text))
        self.log.emit("memory", op="session_summary", text_chars=len(text))

    def list_summaries(self, cid: str) -> list[dict]:
        with self._conn() as c:
            return [dict(r) for r in c.execute(
                "SELECT session_date, text FROM summaries WHERE customer_id=? ORDER BY session_date", (cid,))]

    def last_seen(self, cid: str):
        with self._conn() as c:
            r = c.execute("SELECT last_seen FROM meta WHERE customer_id=?", (cid,)).fetchone()
        return r["last_seen"] if r else None

    def touch(self, cid: str, on: str) -> None:
        with self._conn() as c:
            c.execute("INSERT OR REPLACE INTO meta VALUES (?,?)", (cid, on))

    # ------------------------------------------------------------ forget (P5)
    def forget(self, cid: str, target: str) -> dict:
        """target: a fact key, 'all', or a free-text value. Returns removal counts + terms."""
        removed = {"facts": 0, "episodes": 0, "summaries": 0}
        terms = []
        with self._conn() as c:
            if target == "all":
                for t, k in (("facts", "facts"), ("episodes", "episodes"), ("summaries", "summaries")):
                    removed[k] = c.execute(f"DELETE FROM {t} WHERE customer_id=?", (cid,)).rowcount
                terms = ["*"]
            else:
                rows = c.execute("SELECT key, value FROM facts WHERE customer_id=? AND (key=? OR "
                                 "LOWER(value)=LOWER(?))", (cid, target, target)).fetchall()
                terms = [r["value"] for r in rows] or [target]
                for r in rows:
                    removed["facts"] += c.execute("DELETE FROM facts WHERE customer_id=? AND key=?",
                                                  (cid, r["key"])).rowcount
                for term in terms:
                    if len(term) < 3:
                        continue
                    like = f"%{term.lower()}%"
                    removed["episodes"] += c.execute(
                        "DELETE FROM episodes WHERE customer_id=? AND LOWER(text) LIKE ?", (cid, like)).rowcount
                    removed["summaries"] += c.execute(
                        "DELETE FROM summaries WHERE customer_id=? AND LOWER(text) LIKE ?", (cid, like)).rowcount
        self.log.emit("memory", op="forget", target_fp=value_fingerprint(target),
                      terms_fp=[value_fingerprint(t) for t in terms], **removed)
        return {"removed": removed, "terms": terms}

    def audit(self, cid: str, term: str) -> int:
        """How many stored rows still mention `term` (must be 0 after forget)."""
        like = f"%{term.lower()}%"
        with self._conn() as c:
            n = c.execute("SELECT COUNT(*) FROM facts WHERE customer_id=? AND LOWER(value) LIKE ?", (cid, like)).fetchone()[0]
            n += c.execute("SELECT COUNT(*) FROM episodes WHERE customer_id=? AND LOWER(text) LIKE ?", (cid, like)).fetchone()[0]
            n += c.execute("SELECT COUNT(*) FROM summaries WHERE customer_id=? AND LOWER(text) LIKE ?", (cid, like)).fetchone()[0]
        return n

    # ------------------------------------------------------------ retrieval
    def items(self, cid: str) -> list[dict]:
        out = [{"type": "fact", "text": f"{f['key'].replace('_', ' ')}: {f['value']}",
                "date": f["updated"], "importance": 8} for f in self.list_facts(cid)]
        out += [{"type": "episode", "text": f"{e['session_date']}: {e['text']}",
                 "date": e["session_date"], "importance": e["importance"]} for e in self.list_episodes(cid)]
        out += [{"type": "summary", "text": f"session {s['session_date']}: {s['text']}",
                 "date": s["session_date"], "importance": 4} for s in self.list_summaries(cid)]
        return out

    def retrieve(self, cid: str, query: str, today: str, mode: str = "hybrid", k: int = 5) -> list[dict]:
        items = self.items(cid)
        if mode == "dump":
            return items
        q = set(_words(query))
        docs = [_words(i["text"]) for i in items]
        n = max(1, len(docs))
        df = {}
        for d in docs:
            for w in set(d):
                df[w] = df.get(w, 0) + 1
        t = date.fromisoformat(today)
        for it, d in zip(items, docs):
            rel = sum(math.log(1 + n / df[w]) for w in q if w in d)
            rel = rel / (1 + math.log(1 + len(d))) if rel else 0.0
            days = max(0, (t - date.fromisoformat(it["date"][:10])).days)
            rec = 0.98 ** days
            imp = it["importance"] / 10
            it["score"] = {"hybrid": rec + imp + 1.5 * rel, "recency": rec + 0.001 * imp,
                           "relevance": rel + 0.001 * rec}[mode]
        ranked = sorted(items, key=lambda x: -x["score"])[:k]
        self.log.emit("memory", op="retrieve", mode=mode, candidates=len(items), returned=len(ranked),
                      types=[r["type"] for r in ranked])
        return ranked


def memory_text(items: list[dict]) -> str:
    if not items:
        return "(nothing saved about this customer)"
    return "What you know about this customer (from saved memory):\n" + "\n".join(
        f"- {i['text']}" for i in items)
