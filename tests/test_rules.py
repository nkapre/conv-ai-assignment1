"""Dev B - versioned rules (V20 special challenge)."""
import unittest
from datetime import date

from servicemate.library import rules as R


class RulesTest(unittest.TestCase):
    def test_values_switch_on_effective_date(self):
        for name, old, new in [("late_fine_per_day", 2, 5), ("max_renewals", 2, 1), ("loan_period_days", 21, 14),
                               ("reservation_hold_days", 5, 3), ("ready_cancel_fee", 0, 20), ("fine_block_limit", 100, 50)]:
            self.assertEqual(R.value(name, "2026-11-30"), old, name)
            self.assertEqual(R.value(name, "2026-12-01"), new, name)

    def test_fine_split_across_change(self):
        total, segs = R.fine_between(date(2026, 11, 23), date(2026, 12, 1))
        self.assertEqual(total, 8 * 2 + 5)
        self.assertEqual([(s["days"], s["rate"]) for s in segs], [(8, 2), (1, 5)])

    def test_policy_mentions_upcoming_change(self):
        p = R.policy_text("late_fine", "2026-11-25")
        self.assertIn("2026-12-01", str(p))

    def test_topics_cover_all_rules(self):
        self.assertGreaterEqual(len(R.topics()), 6)


if __name__ == "__main__":
    unittest.main()
