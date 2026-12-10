"""Dev A - structured output validation + recovery (Task 1b/1d)."""
import unittest

from servicemate import nlu, validation
from servicemate.config import Settings
from servicemate.llm.base import make_llm
from servicemate.llm.mock import MockLLM
from servicemate.logger import NullLog


class ValidationTest(unittest.TestCase):
    def test_extract_json_from_prose_and_fences(self):
        self.assertEqual(validation.extract_json('Sure:\n```json\n{"a": {"b": 1}}\n```'), {"a": {"b": 1}})
        with self.assertRaises(ValueError):
            validation.extract_json('{"a": ')

    def test_unknown_intent_and_forbidden_slot(self):
        obj = {"requests": [{"intent": "book_reservation", "slots": {}}], "confirmation": None,
               "out_of_scope": False, "memory": {"remember": [], "forget": [], "recall": False}}
        _, errors, _ = validation.check(obj)
        self.assertTrue(any("intent" in e for e in errors))
        obj["requests"] = [{"intent": "reserve_book", "slots": {"customer_id": "C002", "title": "Dune"}}]
        _, errors, _ = validation.check(obj)
        self.assertTrue(any("customer_id" in e for e in errors))

    def test_missing_is_recomputed(self):
        obj = {"requests": [{"intent": "reserve_book", "slots": {"title": "Dune"}, "missing": []}],
               "confirmation": None, "out_of_scope": False,
               "memory": {"remember": [], "forget": [], "recall": False}}
        clean, errors, _ = validation.check(obj)
        self.assertEqual(errors, [])
        self.assertIn("pickup_branch", clean["requests"][0]["missing"])


class _Broken(MockLLM):
    """Always returns prose on attempt 1 and 2 -> forces the rule fallback."""
    def _nlu(self, meta):
        return "I think the customer wants a book."


class RecoveryTest(unittest.TestCase):
    def _run(self, client):
        llm = make_llm("mock", NullLog())
        llm.client = client
        return nlu.understand("renew L1001", llm=llm, settings=Settings(), log=NullLog(),
                              session_date="2026-11-20")

    def test_clean_output_needs_no_recovery(self):
        u = self._run(MockLLM())
        self.assertEqual(u.recovery, "none")
        self.assertEqual(u.requests[0]["intent"], "renew_loan")

    def test_invalid_output_falls_back_to_rules(self):
        u = self._run(_Broken())
        self.assertEqual(u.recovery, "rules_fallback")
        self.assertEqual(u.requests[0]["slots"]["loan_id"], "L1001")


class RuleParserTest(unittest.TestCase):
    def test_multi_ask_split_keeps_titles_with_and(self):
        from servicemate import nlu_rules
        intents = lambda t: [r["intent"] for r in nlu_rules.parse(t)["requests"]]
        self.assertEqual(intents("What are my loans and do I owe anything?"), ["list_loans", "check_fines"])
        self.assertEqual(intents("show my loans and fines"), ["list_loans", "check_fines"])
        r = nlu_rules.parse("reserve Thinking, Fast and Slow at Jayanagar")["requests"]
        self.assertEqual(len(r), 1)
        self.assertEqual(r[0]["slots"]["title"], "Thinking, Fast and Slow")


if __name__ == "__main__":
    unittest.main()
