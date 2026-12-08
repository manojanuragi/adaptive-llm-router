"""The savings benchmark's answer checks and totals (no model calls)."""
import os
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from alr.pipeline import Pipeline
from benchmarks.record_savings import first_stop, is_correct, pick_daily, summarise
from benchmarks.tasks import TASKS


def row(route, cost, ok=True, direct_cost=None):
    return {"routed": {"route": route, "cost": cost, "correct": ok, "escalated": False},
            "direct": None if direct_cost is None else {"cost": direct_cost, "correct": True}}


class TestBenchmark(unittest.TestCase):
    def test_a_month_of_daily_runs_never_repeats_and_covers_every_level(self):
        with tempfile.TemporaryDirectory() as tmp:
            pipeline = Pipeline(db_path=os.path.join(tmp, "t.db"))
            levels = {t["id"]: first_stop(pipeline, t).route.value for t in TASKS}
        self.assertEqual(len(levels), len(TASKS))  # ids are unique
        # Full (--all) runs don't use up daily tasks.
        history = [{"daily": False, "rows": [{"id": i} for i in levels]}]
        seen = []
        for day in range(30):
            ids = pick_daily(levels, history)
            self.assertEqual([levels[i] for i in ids],
                             ["local", "cheap"] if day % 2 else ["tool", "cheap", "frontier"])
            seen += ids
            history.append({"daily": True, "rows": [{"id": i} for i in ids]})
        self.assertEqual(len(seen), 75)
        self.assertEqual(len(set(seen)), 75)
        with self.assertRaises(SystemExit):
            pick_daily(levels, history)

    def test_private_tasks_are_never_sent_straight_to_sonnet(self):
        for task in TASKS:
            if task.get("privacy") == "restricted":
                self.assertIs(task["direct"], False, task["id"])

    def test_answer_checks(self):
        self.assertTrue(is_correct({"all": ["canberra"], "none": ["sydney"]}, "It is **Canberra**."))
        self.assertFalse(is_correct({"all": ["canberra"], "none": ["sydney"]}, "Sydney, or Canberra"))
        self.assertTrue(is_correct({"json": {"a": 1}}, '```json\n{"a": 1.0}\n```'))
        self.assertTrue(is_correct({"json": ["positive"]}, '["Positive"]'))
        self.assertFalse(is_correct({"json": {"a": 1}}, '{"a": 1, "b": 2}'))
        self.assertFalse(is_correct({"json": {"a": 1}}, "no json here"))

    def test_savings_only_count_tasks_sonnet_also_ran(self):
        s = summarise([row("tool", 0.0), row("cheap", 0.001, direct_cost=0.01), row("frontier", 0.01, direct_cost=0.01)])
        self.assertEqual(s["routes"], {"tool": 1, "local": 0, "cheap": 1, "frontier": 1})
        self.assertEqual(s["compared"], 2)
        self.assertEqual(s["saved_pct"], 45.0)


if __name__ == "__main__":
    unittest.main()
