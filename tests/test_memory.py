"""Dev C - long-term memory, state, budget."""
import unittest

from servicemate import budget
from servicemate.config import Settings
from servicemate.logger import NullLog
from servicemate.memory.long_term import MemoryStore
from servicemate.state import StateStore
from tests.helpers import cleanup, tmp_runtime


class LongTermTest(unittest.TestCase):
    def setUp(self):
        self.rt = tmp_runtime()
        self.m = MemoryStore(self.rt / "memory.db", NullLog())

    def tearDown(self):
        cleanup(self.rt)

    def test_fact_is_replaced_not_appended(self):
        self.assertEqual(self.m.upsert_fact("C001", "preferred_branch", "Jayanagar", "2026-11-20", "s1"), "write")
        self.assertEqual(self.m.upsert_fact("C001", "preferred_branch", "Indiranagar", "2026-12-01", "s2"), "update")
        self.assertEqual(self.m.list_facts("C001"), [
            {"key": "preferred_branch", "value": "Indiranagar", "updated": "2026-12-01"}])

    def test_forget_removes_value_everywhere(self):
        self.m.upsert_fact("C001", "preferred_branch", "Indiranagar", "2026-12-01", "s1")
        self.m.add_episode("C001", "2026-12-01", "reserve", "reserved Dune at Indiranagar", 7)
        self.m.save_summary("C001", "2026-12-01", "customer prefers Indiranagar")
        self.m.add_episode("C001", "2026-12-01", "renew", "renewed Sapiens", 6)
        r = self.m.forget("C001", "preferred_branch")
        self.assertEqual(r["removed"], {"facts": 1, "episodes": 1, "summaries": 1})
        self.assertEqual(self.m.audit("C001", "Indiranagar"), 0)
        self.assertEqual(len(self.m.list_episodes("C001")), 1)

    def test_customers_are_isolated(self):
        self.m.upsert_fact("C001", "favourite_genre", "fantasy", "2026-11-20", "s1")
        self.assertEqual(self.m.list_facts("C002"), [])
        self.m.forget("C002", "all")
        self.assertEqual(len(self.m.list_facts("C001")), 1)

    def test_retrieval_modes(self):
        self.m.add_episode("C001", "2026-10-01", "renew", "renewed Sapiens", 6)
        self.m.add_episode("C001", "2026-12-01", "info", "asked about opening hours", 2)
        rec = self.m.retrieve("C001", "Sapiens renewal", "2026-12-02", mode="recency", k=1)
        rel = self.m.retrieve("C001", "Sapiens renewal", "2026-12-02", mode="relevance", k=1)
        self.assertIn("opening", rec[0]["text"])
        self.assertIn("Sapiens", rel[0]["text"])
        self.assertEqual(len(self.m.retrieve("C001", "x", "2026-12-02", mode="dump")), 2)


class StateTest(unittest.TestCase):
    def test_resume_same_day_fresh_next_day(self):
        rt = tmp_runtime()
        s = StateStore(rt, NullLog())
        st, _ = s.open_session("C001", "2026-11-20")
        st.pending_requests = [{"intent": "reserve_book", "slots": {"title": "Dune"}, "missing": ["pickup_branch"]}]
        st.history.append({"turn": 1, "user": "reserve Dune", "assistant": "Which branch?"})
        s.save(st)
        again, prev = s.open_session("C001", "2026-11-20")
        self.assertIsNone(prev)
        self.assertTrue(again.resumed)
        self.assertEqual(again.pending_requests[0]["slots"]["title"], "Dune")
        fresh, prev = s.open_session("C001", "2026-11-21")
        self.assertEqual(fresh.history, [])
        self.assertEqual(prev.session_date, "2026-11-20")
        cleanup(rt)

    def test_scrub(self):
        rt = tmp_runtime()
        s = StateStore(rt, NullLog())
        st, _ = s.open_session("C001", "2026-11-20")
        st.history.append({"turn": 1, "user": "I prefer Indiranagar", "assistant": "ok"})
        s.save(st)
        s.scrub(st, "Indiranagar")
        self.assertNotIn("indiranagar", s.path("C001").read_text().lower())
        cleanup(rt)


class BudgetTest(unittest.TestCase):
    def _secs(self):
        return [budget.Section("system", 0, "system rules " * 50, False),
                budget.Section("memory", 3, "memory item " * 300, True),
                budget.Section("history", 4, "old turn " * 600, True)]

    def test_priority_keeps_system_and_fits(self):
        s = Settings(context_budget=800, reply_reserve=100)
        sys_text, user_text = budget.fit(self._secs(), s, NullLog(), "test")
        self.assertIn("system rules", sys_text)
        from servicemate.tokens import count_tokens
        self.assertLessEqual(count_tokens(sys_text) + count_tokens(user_text), 700 + 20)

    def test_fifo_cuts_front_first(self):
        s = Settings(context_budget=800, reply_reserve=100, budget_strategy="fifo")
        _, user_text = budget.fit(self._secs(), s, NullLog(), "test")
        self.assertNotIn("memory item", user_text)


if __name__ == "__main__":
    unittest.main()
