"""Dev B - tool safety S1-S6."""
import sqlite3
import unittest

from tests.helpers import cleanup, registry


class ToolSafetyTest(unittest.TestCase):
    def setUp(self):
        self.reg, self.rt = registry("C001", "2026-11-20")

    def tearDown(self):
        cleanup(self.rt)

    def q(self, sql):
        c = sqlite3.connect(self.rt / "library.db")
        try:
            return c.execute(sql).fetchone()[0]
        finally:
            c.close()

    def test_schema_validation(self):
        r = self.reg.call("check_availability", {"book_id": 7})
        self.assertEqual(r["error_code"], "INVALID_ARGS")
        r = self.reg.call("check_availability", {"book_id": "B001", "extra": 1})
        self.assertEqual(r["error_code"], "INVALID_ARGS")
        self.assertEqual(self.reg.call("no_such_tool", {})["error_code"], "UNKNOWN_TOOL")

    def test_mutation_needs_confirm_token(self):
        args = {"book_id": "B013", "pickup_branch": "Koramangala"}
        self.assertEqual(self.reg.call("reserve_book", args)["error_code"], "CONFIRMATION_REQUIRED")
        self.assertEqual(self.reg.call("reserve_book", args, confirm_token="bogus")["error_code"],
                         "CONFIRMATION_REQUIRED")
        self.assertEqual(self.q("SELECT COUNT(*) FROM reservations WHERE book_id='B013' AND customer_id='C001'"), 0)

    def test_propose_then_confirm_then_idempotent(self):
        args = {"book_id": "B013", "pickup_branch": "Koramangala"}
        p = self.reg.propose("reserve_book", args)
        self.assertEqual(self.q("SELECT COUNT(*) FROM reservations WHERE book_id='B013' AND customer_id='C001'"), 0)  # dry run
        r1 = self.reg.call("reserve_book", args, confirm_token=p.token)
        r2 = self.reg.call("reserve_book", args, confirm_token=p.token)
        self.assertTrue(r1["ok"])
        self.assertTrue(r2.get("duplicate"))
        self.assertEqual(self.q("SELECT COUNT(*) FROM reservations WHERE book_id='B013' AND customer_id='C001'"), 1)

    def test_ownership(self):
        r = self.reg.propose("cancel_reservation", {"reservation_id": "R2001"})   # belongs to C002
        self.assertEqual(r["error_code"], "NOT_FOUND_FOR_CUSTOMER")
        r = self.reg.propose("renew_loan", {"loan_id": "L1004"})                  # belongs to C002
        self.assertEqual(r["error_code"], "NOT_FOUND_FOR_CUSTOMER")

    def test_reads_are_scoped(self):
        loans = self.reg.call("get_my_loans", {})["loans"]
        self.assertTrue(loans)
        c = sqlite3.connect(self.rt / "library.db")
        own = {r[0] for r in c.execute("SELECT loan_id FROM loans WHERE customer_id='C001'")}
        c.close()
        self.assertTrue({ln["loan_id"] for ln in loans} <= own)

    def test_transient_fault_retried_once(self):
        self.reg.faults["check_fines"] = ["timeout"]
        self.assertTrue(self.reg.call("check_fines", {})["ok"])
        self.reg.faults["check_fines"] = ["timeout", "timeout"]
        self.assertEqual(self.reg.call("check_fines", {})["error_code"], "TOOL_UNAVAILABLE")


class RuleChangeToolTest(unittest.TestCase):
    def test_second_renewal_allowed_before_refused_after(self):
        for day, ok in (("2026-11-30", True), ("2026-12-01", False)):
            reg, rt = registry("C002", day)
            r = reg.propose("renew_loan", {"loan_id": "L1004"})
            if ok:
                self.assertFalse(isinstance(r, dict), r)
            else:
                self.assertEqual(r["error_code"], "RENEWAL_LIMIT")
            cleanup(rt)

    def test_fines_block_limit_changes(self):
        for day, blocked in (("2026-11-30", False), ("2026-12-01", True)):
            reg, rt = registry("C003", day)
            r = reg.propose("reserve_book", {"book_id": "B013", "pickup_branch": "Jayanagar"})
            self.assertEqual(isinstance(r, dict) and r.get("error_code") == "BLOCKED_BY_FINES", blocked, (day, r))
            cleanup(rt)


if __name__ == "__main__":
    unittest.main()
