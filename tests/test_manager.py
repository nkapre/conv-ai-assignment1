"""Integration (all devs) - full turns through the Manager with the offline mock."""
import sqlite3
import unittest

from servicemate.library import db
from servicemate.logger import EventLog
from servicemate.manager import Manager
from tests.helpers import cleanup, settings, tmp_runtime


class ManagerTest(unittest.TestCase):
    def setUp(self):
        self.rt = tmp_runtime()
        db.reset(self.rt / "library.db")
        self.s = settings(self.rt)
        self.log = EventLog(self.rt / "log.jsonl", run_id="test")

    def tearDown(self):
        cleanup(self.rt)

    def m(self, cid="C001", day="2026-11-20"):
        return Manager(cid, day, self.s, self.log)

    def test_clarify_then_confirm_reserve(self):
        m = self.m()
        r = m.handle("I want to reserve a book")
        self.assertEqual(r.route, "clarify")
        r = m.handle("Dune at Jayanagar")
        self.assertEqual(r.proposal_pending, "reserve_book")
        r = m.handle("yes")
        self.assertIn("reserve_book", [t["tool"] for t in r.tools])
        c = sqlite3.connect(self.rt / "library.db")
        n = c.execute("SELECT COUNT(*) FROM reservations WHERE customer_id='C001' AND book_id='B001'").fetchone()[0]
        c.close()
        self.assertEqual(n, 1)

    def test_every_llm_and_tool_call_is_logged(self):
        m = self.m()
        m.handle("renew Sapiens")
        events = [l for l in (self.rt / "log.jsonl").read_text().splitlines()]
        self.assertTrue(any('"llm_call"' in e for e in events))
        self.assertTrue(any('"tool_call"' in e for e in events))
        self.assertFalse(any("Asha" in e or "@" in e for e in events))  # no raw PII

    def test_memory_needs_consent_and_survives_restart(self):
        m = self.m()
        r = m.handle("I usually go to Jayanagar")
        self.assertIn("remember", r.reply.lower())
        m.handle("yes")
        r = self.m(day="2026-12-01").handle("what do you remember about me?")
        self.assertIn("Jayanagar", r.reply)


if __name__ == "__main__":
    unittest.main()
