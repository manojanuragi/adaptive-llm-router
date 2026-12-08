"""Cheap cloud tier (tool -> local -> cheap -> frontier) and everyday tools."""
import os
import tempfile
import unittest
from unittest import mock

from alr import tools
from alr.commands import match_command
from alr.frontier_llm import FrontierLLMError, FrontierLLMResponse
from alr.local_llm import LocalLLMResponse
from alr.models import Privacy, Risk, RouteTier, TaskEnvelope
from alr.pipeline import Pipeline

HARD = "Investigate why our payment reconciliation job intermittently double-counts refunds, and return JSON"


def answer(text, cost):
    return FrontierLLMResponse(text=text, raw={}, input_tokens=10, output_tokens=10, cost_usd=cost)


class TestCheapTier(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pipeline = Pipeline(db_path=os.path.join(tmp.name, "t.db"))
        analyze = self.pipeline.analyzer.analyze

        def hard(envelope):
            features = analyze(envelope)
            features.predicted_hard, features.complexity = True, 0.5
            return features
        self.pipeline.analyzer.analyze = hard

    def run_with(self, *replies, **kw):
        with mock.patch("alr.pipeline.call_frontier_llm", side_effect=replies) as call:
            result = self.pipeline.run(TaskEnvelope(task=HARD, **kw))
        return result, [c.args[0].name for c in call.call_args_list]

    def test_good_cheap_answer_is_kept_and_counts_as_saving(self):
        result, models = self.run_with(answer('{"a": 1}', 0.001))
        self.assertEqual((result.route, models), (RouteTier.CHEAP, ["claude-haiku"]))
        self.assertAlmostEqual(result.baseline_cost, 0.02)

    def test_bad_format_moves_up_and_bills_both_calls(self):
        result, models = self.run_with(answer("not json", 0.001), answer('{"a": 1}', 0.02))
        self.assertEqual((result.route, models), (RouteTier.FRONTIER, ["claude-haiku", "claude"]))
        self.assertAlmostEqual(result.cost, 0.021)

    def test_cheap_outage_moves_up(self):
        result, _ = self.run_with(FrontierLLMError("overloaded"), answer('{"a": 1}', 0.02))
        self.assertTrue(result.success and result.escalated)

    def test_claude_down_gives_a_flagged_local_answer(self):
        down = [FrontierLLMError("usage limit")] * 2
        with mock.patch("alr.pipeline.call_local_llm", return_value=LocalLLMResponse(text='{"cause": "race"}', raw={})):
            result, _ = self.run_with(*down)
            self.assertEqual((result.route, result.success), (RouteTier.LOCAL, True))
            self.assertIn("WARNING: Claude was unavailable", result.escalation_reason)
            risky, _ = self.run_with(*down, risk=Risk.HIGH)
        self.assertFalse(risky.success)

    def test_high_risk_skips_the_cheap_model(self):
        _, models = self.run_with(answer('{"a": 1}', 0.02), risk=Risk.HIGH)
        self.assertEqual(models, ["claude"])

    def test_restricted_never_reaches_the_cloud(self):
        with mock.patch("alr.pipeline.call_local_llm", side_effect=tools.ToolError("local called")):
            with self.assertRaisesRegex(tools.ToolError, "local called"):
                self.run_with(privacy=Privacy.RESTRICTED)


class TestCommands(unittest.TestCase):
    def test_every_documented_example_matches_its_tool(self):
        self.assertEqual(set(tools.TOOL_EXAMPLES), set(tools.TOOL_REGISTRY))
        for name, example in tools.TOOL_EXAMPLES.items():
            if name != "test_execution":  # loose pattern in rules.py, needs approval
                with self.subTest(example):
                    self.assertEqual(match_command(example)[0], name)

    def test_lookalikes_go_to_a_model(self):
        for task in ("what is 9/11", "what is 24/7", "what is 2026-12-07", "what is love", "time management tips",
                     "what is 9**9**9", "calculate my taxes", "convert 10 pounds to dollars"):
            with self.subTest(task):
                self.assertIsNone(match_command(task))

    def test_answers(self):
        for task, expected in (("what is 15% of 240?", "36"), ("12 * (3 + 4)", "84"), ("1,000 + 1", "1001"),
                               ("convert 100 f to c", "37.777778"), ("uppercase: hello", "HELLO"),
                               ("days between 2026-01-01 and 2026-01-31", "30 days")):
            with self.subTest(task):
                name, args = match_command(task)
                self.assertIn(expected, tools.run_tool(name, args))

    def test_read_file_refuses_credentials_and_escapes(self):
        for path in (".env", "config/.env", "server.pem", "my-secrets.txt"):
            with self.subTest(path), self.assertRaisesRegex(tools.ToolError, "off limits"):
                tools.read_file({"path": path})
        with self.assertRaises(tools.UnsafePathError):
            tools.read_file({"path": "../../etc/passwd"})
