"""Stage-2 tests: weighted classification, stricter validation, and the
pipeline's escalation/self-consistency behavior. No network, no API keys.
    python3 -m unittest tests.test_stage2 -v
"""
import asyncio
import os
import sys
import tempfile
import unittest
from unittest import mock

import yaml

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from alr.analyzer import TaskAnalyzer
from alr.frontier_llm import FrontierLLMResponse
from alr.local_llm import LocalLLMResponse, LocalLLMUnavailable, _extract_confidence, strip_confidence_line
from alr.models import Privacy, RouteTier, TaskEnvelope
from alr.pipeline import Pipeline
from alr.registry import DEFAULT_CONFIG_PATH, ModelRegistry
from alr.router import AdaptiveRouter
from alr.validator import Validator, agreement_score, is_repetitive, parses_as_json
from tests.helpers import trust_local


def _analyze(task, **kw):
    return TaskAnalyzer().analyze(TaskEnvelope(task=task, **kw))


class TestClassification(unittest.TestCase):
    def test_word_boundaries_prevent_substring_false_positives(self):
        # "plan" inside "explanation", "label" inside "labelled" etc. used to match.
        f = _analyze("Give me an explanation of what this snippet prints")
        self.assertNotEqual(f.category, "planning")

    def test_intent_verb_outweighs_incidental_noun(self):
        self.assertEqual(_analyze("Summarize these deployment logs").category, "summarization")

    def test_question_mentioning_a_tool_is_not_a_tool_call(self):
        f = _analyze("How should we restructure our CI so we run tests faster across shards?")
        self.assertIsNone(f.matched_tool)

    def test_short_command_still_matches_tool(self):
        self.assertEqual(_analyze("run the tests").matched_tool, "test_execution")

    def test_declared_alias_maps_to_canonical_category(self):
        f = _analyze("look at this", task_type="debugging")
        self.assertEqual(f.category, "code_debugging")
        self.assertEqual(f.classification_confidence, 1.0)

    def test_unknown_declared_type_falls_back_to_keywords(self):
        f = _analyze("Summarize this thread", task_type="nonsense")
        self.assertEqual(f.category, "summarization")
        self.assertTrue(any("unknown declared task_type" in s for s in f.signals))

    def test_ambiguous_task_has_low_confidence_and_cautious_bump(self):
        f = _analyze("hello there")
        self.assertEqual(f.category, "general_reasoning")
        self.assertLess(f.classification_confidence, 0.6)
        self.assertGreater(f.complexity, 0.55)

    def test_hard_constraints_raise_complexity(self):
        plain = _analyze("Implement a cache for user profiles")
        hard = _analyze("Implement a thread-safe, distributed cache for user profiles in production")
        self.assertGreater(hard.complexity, plain.complexity)

    def test_multi_step_task_raises_complexity(self):
        steps = "Implement this:\n1. parse input\n2. validate it\n3. store it\n4. emit metrics"
        self.assertGreater(_analyze(steps).complexity, _analyze("Implement input parsing").complexity)

    def test_reasoning_depth_is_estimated_separately(self):
        f = _analyze("Summarize the trade-offs and explain how each option compares")
        self.assertGreater(f.reasoning_depth, f.complexity - 0.01)
        self.assertNotEqual(f.reasoning_depth, _analyze("Summarize this").reasoning_depth)

    def test_router_reasons_include_classification_evidence(self):
        env = TaskEnvelope(task="Summarize these deployment logs")
        f = TaskAnalyzer().analyze(env)
        d = AdaptiveRouter(trust_local(ModelRegistry())).route(env, f)
        self.assertTrue(any("classified as 'summarization'" in r for r in d.reason))


class TestValidation(unittest.TestCase):
    def setUp(self):
        self.v = Validator(trust_local(ModelRegistry()))

    def _check(self, text, category="summarization", conf=0.95, **kw):
        return self.v.validate_local_result(text, "local-coder", category, conf, **kw)

    def test_refusal_is_a_hard_failure(self):
        r = self._check("I'm sorry, but I can't help with that request.")
        self.assertTrue(r.should_escalate)
        self.assertTrue(r.hard_failures)

    def test_json_requested_but_not_returned_escalates(self):
        r = self._check("Sure! The names are Alice and Bob.", category="data_extraction",
                        task="Extract the names and return JSON")
        self.assertTrue(r.should_escalate)

    def test_json_requested_and_returned_passes(self):
        r = self._check('```json\n{"names": ["Alice", "Bob"]}\n```', category="data_extraction",
                        task="Extract the names and return JSON")
        self.assertFalse(r.should_escalate, r.reasons)

    def test_truncated_generation_escalates(self):
        r = self._check("The deployment failed because the database migration", truncated=True)
        self.assertTrue(r.should_escalate)

    def test_repetition_is_penalized(self):
        loop = "The service restarted after the health check failed. " * 5
        clean = self._check("The service restarted after the health check failed.")
        self.assertLess(self._check(loop).confidence, clean.confidence)

    def test_code_task_without_code_is_penalized(self):
        no_code = self._check("You should loop over the list and add the numbers.", category="code_generation")
        code = self._check("```python\ndef total(xs):\n    return sum(xs)\n```", category="code_generation")
        self.assertLess(no_code.confidence, code.confidence)

    def test_overconfident_self_report_is_capped(self):
        r = self._check("A clear, specific answer about the logs.", conf=1.0)
        self.assertTrue(any("capped" in x for x in r.reasons))

    def test_low_self_report_counts_more_than_high(self):
        prior = trust_local(ModelRegistry()).expected_quality("local-coder", "summarization")
        low = self._check("A clear, specific answer about the logs.", conf=prior - 0.4)
        high = self._check("A clear, specific answer about the logs.", conf=min(1.0, prior + 0.4))
        self.assertGreater(prior - low.confidence, high.confidence - prior)

    def test_per_category_threshold_is_used(self):
        r = self._check("```python\nprint('hi')\n```", category="code_generation")
        self.assertEqual(r.threshold, 0.75)

    def test_disagreeing_samples_lower_confidence(self):
        agree = ["The root cause is pool exhaustion."] * 3
        disagree = ["The root cause is pool exhaustion.", "DNS misconfiguration broke it.", "A bad deploy of v2."]
        base = "The root cause is pool exhaustion."
        self.assertGreater(self._check(base, samples=agree).confidence,
                           self._check(base, samples=disagree).confidence)

    def test_helpers(self):
        self.assertTrue(parses_as_json('Here you go: {"a": 1} hope that helps'))
        self.assertFalse(parses_as_json("no json here"))
        self.assertTrue(is_repetitive("This line repeats itself forever. " * 4))
        self.assertAlmostEqual(agreement_score(["same words here", "same words here"]), 1.0)

    def test_confidence_line_is_stripped_and_last_one_wins(self):
        text = "Answer body.\nCONFIDENCE: 0.40\nCONFIDENCE: 0.85"
        self.assertEqual(_extract_confidence(text), 0.85)
        self.assertEqual(strip_confidence_line(text), "Answer body.")


class TestPipelineStage2(unittest.TestCase):
    def setUp(self):
        self.tmp_db = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        self.tmp_db.close()
        self.pipeline = Pipeline(db_path=self.tmp_db.name)
        trust_local(self.pipeline.registry)

    def tearDown(self):
        os.unlink(self.tmp_db.name)

    @mock.patch("alr.pipeline.call_frontier_llm")
    @mock.patch("alr.pipeline.call_local_llm")
    def test_unavailable_local_model_fails_over_to_frontier(self, mock_local, mock_frontier):
        mock_local.side_effect = LocalLLMUnavailable("ollama down")
        mock_frontier.return_value = FrontierLLMResponse(text="Summary.", raw={}, input_tokens=10, output_tokens=5)
        result = self.pipeline.run(TaskEnvelope(task="Summarize these deployment logs"))
        self.assertEqual(result.route, RouteTier.CHEAP)
        self.assertTrue(result.escalated)
        self.assertEqual(result.escalation_reason, "local model unavailable")

    @mock.patch("alr.pipeline.call_frontier_llm")
    @mock.patch("alr.pipeline.call_local_llm")
    def test_restricted_task_never_fails_over_to_cloud(self, mock_local, mock_frontier):
        mock_local.side_effect = LocalLLMUnavailable("ollama down")
        result = self.pipeline.run(TaskEnvelope(task="Summarize these logs", privacy=Privacy.RESTRICTED))
        self.assertFalse(result.success)
        mock_frontier.assert_not_called()

    @mock.patch("alr.pipeline.call_local_llm")
    def test_local_model_receives_attached_context(self, mock_local):
        mock_local.return_value = LocalLLMResponse(text="Two timeouts in payment client.", raw={},
                                                   self_reported_confidence=0.9)
        self.pipeline.run(TaskEnvelope(task="Summarize these logs",
                                       payload={"context_text": "ERROR timeout payment/client.py"}))
        prompt = mock_local.call_args[0][1]
        self.assertIn("ERROR timeout payment/client.py", prompt)

    @mock.patch("alr.pipeline.call_local_llm")
    def test_validation_reasons_are_kept_when_staying_local(self, mock_local):
        mock_local.return_value = LocalLLMResponse(text="Two timeouts in payment client.", raw={},
                                                   self_reported_confidence=0.9)
        result = self.pipeline.run(TaskEnvelope(task="Summarize these logs"))
        self.assertEqual(result.route, RouteTier.LOCAL)
        self.assertTrue(result.validation_reasons)

    def _pipeline_with(self, **escalation):
        with open(DEFAULT_CONFIG_PATH) as f:
            cfg = yaml.safe_load(f)
        cfg["escalation"].update(escalation)
        tmp_cfg = tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False)
        yaml.safe_dump(cfg, tmp_cfg)
        tmp_cfg.close()
        self.addCleanup(os.unlink, tmp_cfg.name)
        pipeline = Pipeline(registry_path=tmp_cfg.name, db_path=self.tmp_db.name)
        trust_local(pipeline.registry)
        return pipeline

    @mock.patch("alr.pipeline.call_local_llm")
    def test_self_consistency_samples_drawn_only_when_borderline(self, mock_local):
        # Force every result into the gray zone with a huge band.
        pipeline = self._pipeline_with(self_consistency_samples=3, self_consistency_gray_zone=1.0)
        mock_local.return_value = LocalLLMResponse(text="Two timeouts in payment client.", raw={},
                                                   self_reported_confidence=0.9)
        result = pipeline.run(TaskEnvelope(task="Summarize these logs"))
        self.assertEqual(mock_local.call_count, 3)
        self.assertTrue(any("self-consistency" in r for r in result.validation_reasons))

        mock_local.reset_mock()
        pipeline = self._pipeline_with(self_consistency_samples=3, self_consistency_gray_zone=0.0)
        pipeline.run(TaskEnvelope(task="Summarize these logs"))
        self.assertEqual(mock_local.call_count, 1)

    @mock.patch("alr.pipeline.call_frontier_llm_async")
    @mock.patch("alr.pipeline.call_local_llm_async")
    def test_async_path_fails_over_too(self, mock_local, mock_frontier):
        async def down(*a, **kw):
            raise LocalLLMUnavailable("down")

        async def ok(*a, **kw):
            return FrontierLLMResponse(text="Summary.", raw={}, input_tokens=10, output_tokens=5)

        mock_local.side_effect = down
        mock_frontier.side_effect = ok
        result = asyncio.run(self.pipeline.run_async(TaskEnvelope(task="Summarize these logs")))
        self.assertEqual(result.route, RouteTier.CHEAP)
        self.assertTrue(result.escalated)


if __name__ == "__main__":
    unittest.main()
