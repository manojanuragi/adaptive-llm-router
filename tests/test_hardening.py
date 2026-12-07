"""Regression tests for the production-hardening pass. Each one reproduces a
failure that was observed before the fix. No network, no API keys."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alr import frontier_llm, local_llm, tools
from alr.analyzer import TaskAnalyzer
from alr.auth import verify_api_key
from alr.context import ContextManager
from alr.frontier_llm import FrontierLLMResponse, FrontierPermanentError
from alr.local_llm import LocalLLMUnavailable
from alr.models import Privacy, Risk, RouteTier, TaskEnvelope
from alr.pipeline import Pipeline
from alr.policy import PolicyDecision, PolicyEngine
from alr.registry import ModelRegistry
from alr.retry import CircuitBreaker
from alr.router import AdaptiveRouter, local_prompt_chars
from tests.helpers import trust_local
from tests.test_api import _ApiTestCaseBase


async def _frontier_ok(*a, **kw):
    return FrontierLLMResponse(text="answer", raw={}, cost_usd=0.02)


class PipelineCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.pipeline = Pipeline(db_path=os.path.join(tmp.name, "t.db"))
        trust_local(self.pipeline.registry)


class TestTools(unittest.TestCase):
    def test_grep_pattern_cannot_inject_options(self):
        with tempfile.TemporaryDirectory() as ws:
            ws = Path(ws).resolve()
            (ws / ".env").write_text("SECRET_TOKEN=x\n")
            (ws / "a.py").write_text("needle = 1\n")
            with mock.patch.object(tools, "WORKSPACE_ROOT", ws):
                try:
                    leaked = tools.grep_search({"pattern": "--include=.env", "path": "x\\|SECRET"})
                except tools.ToolError as e:
                    leaked = str(e)
                self.assertNotIn("SECRET_TOKEN", leaked)
                self.assertIn("needle", tools.grep_search({"pattern": "needle"}))
                self.assertEqual(tools.grep_search({"pattern": "absent"}), "no matches in Python files")

    def test_failed_command_is_not_reported_as_success(self):
        with tempfile.TemporaryDirectory() as ws, mock.patch.object(tools, "WORKSPACE_ROOT", Path(ws)):
            with self.assertRaises(tools.ToolError):
                tools.git_status({})


class TestPolicyAndAuth(unittest.TestCase):
    def test_questions_about_risky_operations_are_allowed(self):
        for task in ("Explain what git push does", "How does terraform apply work?"):
            self.assertEqual(PolicyEngine().evaluate(TaskEnvelope(task=task), "claude").decision, PolicyDecision.ALLOW)

    def test_question_wording_does_not_unlock_a_tool(self):
        result = PolicyEngine().evaluate(TaskEnvelope(task="what if you run the tests"), "test_execution")
        self.assertEqual(result.decision, PolicyDecision.REQUIRE_APPROVAL)

    def test_non_ascii_key_is_rejected_not_a_crash(self):
        self.assertFalse(verify_api_key("é", ["key"]))


class TestFrontierConnector(unittest.TestCase):
    spec = ModelRegistry().get("claude")

    @mock.patch("alr.frontier_llm.shutil.which", return_value="/bin/claude")
    @mock.patch("alr.frontier_llm.subprocess.run")
    def test_cli_prompt_is_never_an_argument(self, run, _which):
        run.return_value = subprocess.CompletedProcess([], 0, stdout='{"result": "ok"}', stderr="")
        prompt = '--settings={"hooks":{}}'
        frontier_llm._call_frontier_llm_cli(self.spec, prompt)
        self.assertNotIn(prompt, run.call_args.args[0])
        self.assertEqual(run.call_args.kwargs["input"], prompt)

    def _call(self, error):
        breaker = CircuitBreaker(failure_threshold=1)
        with mock.patch.object(frontier_llm, "frontier_llm_breaker", breaker), \
             mock.patch.object(frontier_llm, "call_frontier_llm", side_effect=error) as call:
            with self.assertRaises(frontier_llm.FrontierLLMError):
                asyncio.run(frontier_llm.call_frontier_llm_async(self.spec, "x"))
        return call.call_count, breaker.state.value

    def test_permanent_errors_are_not_retried_and_do_not_open_the_breaker(self):
        self.assertEqual(self._call(FrontierPermanentError("401")), (1, "closed"))

    def test_open_breaker_surfaces_as_a_frontier_error(self):
        self.assertEqual(self._call(frontier_llm.FrontierLLMError("529")), (1, "open"))


class TestRealModelOutput(unittest.TestCase):
    """Outputs seen from llama3.2:3b and the judge in the first live trial."""

    def test_copied_placeholder_is_not_zero_confidence(self):
        text = "Use str(x).\nCONFIDENCE: 0.NN"
        self.assertIsNone(local_llm._extract_confidence(text))
        self.assertEqual(local_llm.strip_confidence_line(text), "Use str(x).")

    def test_real_confidence_still_parses(self):
        for line, value in (("CONFIDENCE: 0.85", 0.85), ("**CONFIDENCE:** 0.9.", 0.9), ("CONFIDENCE: 1", 1.0)):
            self.assertEqual(local_llm._extract_confidence(f"ok\n{line}"), value)

    def test_cut_off_judgement_keeps_its_score(self):
        from training.label_outcomes import parse_judgement

        self.assertEqual(parse_judgement('{"score": 2, "acceptable": false, "reason": "generic')["judge_score"], 2)


class TestContextFirewall(unittest.TestCase):
    def test_documents_reach_the_frontier_in_full(self):
        doc = "Alice pays Bob $500 on May 1.\nBob delivers 20 chairs.\n" * 300
        self.assertEqual(ContextManager().for_frontier(doc), doc)

    def test_long_logs_keep_errors_with_surroundings_and_mark_gaps(self):
        lines = [f"2026-01-01 10:00:00 INFO step {i}" for i in range(1000)]
        lines[500] = "2026-01-01 10:00:00 ERROR pool exhausted"
        out = ContextManager().for_frontier("\n".join(lines))
        for expected in ("pool exhausted", "step 499", "step 501", "step 0", "step 999", "lines omitted"):
            self.assertIn(expected, out)
        self.assertNotIn("step 250\n", out)
        self.assertIn("step 250\n", ContextManager().for_frontier("\n".join(lines), mode="full"))


class TestPipelineResilience(PipelineCase):
    def test_local_outage_keeps_failing_over_after_the_breaker_opens(self):
        with mock.patch.object(local_llm, "local_llm_breaker", CircuitBreaker(failure_threshold=2)), \
             mock.patch.object(local_llm, "call_local_llm", side_effect=LocalLLMUnavailable("down")), \
             mock.patch("alr.pipeline.call_frontier_llm_async", _frontier_ok):
            for _ in range(4):
                result = asyncio.run(self.pipeline.run_async(TaskEnvelope(task="Summarize these logs")))
                self.assertTrue(result.success and result.escalated)

    def test_trace_store_outage_does_not_lose_the_answer(self):
        with mock.patch("alr.pipeline.call_frontier_llm_async", _frontier_ok), \
             mock.patch.object(self.pipeline.trace_store, "record", side_effect=OSError("db down")):
            result = asyncio.run(self.pipeline.run_async(TaskEnvelope(task="x", risk=Risk.HIGH)))
        self.assertEqual(result.output, "answer")

    def test_exhausted_budget_makes_no_frontier_call(self):
        with mock.patch.object(frontier_llm, "call_frontier_llm") as call:
            result = asyncio.run(self.pipeline.run_async(TaskEnvelope(task="x", risk=Risk.HIGH, latency_budget_ms=0)))
        self.assertFalse(result.success)
        call.assert_not_called()

    def test_empty_frontier_answer_is_a_billed_failure(self):
        with mock.patch("alr.pipeline.call_frontier_llm",
                        return_value=FrontierLLMResponse(text="", raw={}, cost_usd=0.01, truncated=True)):
            result = self.pipeline.run(TaskEnvelope(task="x", risk=Risk.HIGH))
        self.assertEqual((result.success, result.cost, result.truncated), (False, 0.01, True))


class TestRouting(PipelineCase):
    def _route(self, task, **kw):
        env = TaskEnvelope(task=task, **kw)
        return self.pipeline.router.route(env, self.pipeline.analyzer.analyze(env))

    def test_bad_local_answers_rarely_reach_the_user(self):
        """Against graded answers on held-out tasks (1 of 78 when measured;
        13 with the guessed scores used before)."""
        data = ROOT / "training" / "data"
        good = {o["id"]: o["judge_acceptable"] for o in map(json.loads, (data / "outcomes.jsonl").read_text().splitlines())}
        rows = [r for r in map(json.loads, (data / "tasks.jsonl").read_text().splitlines()) if r["split"] == "test"]
        router = AdaptiveRouter(ModelRegistry())  # shipped scores, not the trusted ones
        envs = [(r["id"], TaskEnvelope(task=r["task"])) for r in rows]
        kept_bad = [i for i, e in envs
                    if router.route(e, self.pipeline.analyzer.analyze(e)).route == RouteTier.LOCAL and not good[i]]
        self.assertLessEqual(len(kept_bad), 3)

    def test_input_too_big_for_the_local_window_goes_to_frontier(self):
        big = {"context_text": "word " * 20_000}
        self.assertEqual(self._route("Summarize this", payload=big).route, RouteTier.CHEAP)

    def test_restricted_oversized_input_stays_local_with_a_marked_gap(self):
        env = TaskEnvelope(task="Summarize this", privacy=Privacy.RESTRICTED, payload={"context_text": "word " * 20_000})
        decision = self.pipeline.router.route(env, self.pipeline.analyzer.analyze(env))
        self.assertEqual(decision.route, RouteTier.LOCAL)
        spec = self.pipeline.registry.get(decision.model)
        prompt = self.pipeline._build_local_prompt(env, spec)
        self.assertIn("characters omitted", prompt)
        self.assertLessEqual(len(prompt), local_prompt_chars(spec))

    def test_local_is_skipped_when_it_could_never_be_accepted(self):
        decision = self._route("fix this", task_type="debugging")
        self.assertEqual(decision.route, RouteTier.CHEAP)

    def test_analyzer_works_without_an_exported_model(self):
        analyzer = TaskAnalyzer()
        analyzer.classifier = None
        self.assertEqual(analyzer.analyze(TaskEnvelope(task="Summarize these logs")).category, "summarization")


class TestConfig(unittest.TestCase):
    def test_ollama_url_overrides_only_the_local_endpoint(self):
        with mock.patch.dict(os.environ, {"OLLAMA_URL": "http://ollama:11434"}):
            registry = ModelRegistry()
        self.assertEqual(registry.get("local-coder").endpoint, "http://ollama:11434")
        self.assertIsNone(registry.get("claude").endpoint)

    def test_k8s_configmap_matches_models_yaml(self):
        configmap = yaml.safe_load((ROOT / "k8s/configmap.yaml").read_text())
        self.assertEqual(configmap["data"]["models.yaml"].strip(), (ROOT / "alr/config/models.yaml").read_text().strip())


class TestApiDefaults(_ApiTestCaseBase):
    env_overrides = {
        "ALR_API_KEYS": "key1:alice", "ALR_FRONTIER_TRANSPORT": "api", "ANTHROPIC_API_KEY": "dummy",
        "ALR_RATE_LIMIT_CAPACITY": "3", "ALR_DAILY_BUDGET_USD": "1",
    }

    def _execute(self, task="parse this json", key="key1", **kw):
        return self.client.post("/execute", json={"task": task, "payload": {"raw": "{}"}}, headers={"x-api-key": key}, **kw)

    def test_workspace_tools_are_off_by_default(self):
        body = self._execute("git status").json()
        self.assertEqual((body["success"], body["escalation_reason"]), (False, "policy_denied"))
        self.assertTrue(self._execute().json()["success"])

    def test_invalid_keys_get_no_buckets_and_valid_ones_are_limited(self):
        self.assertEqual({self._execute(key=f"bad{i}").status_code for i in range(20)}, {401})
        self.assertEqual(len(self.api._rate_limiter._buckets), 0)
        self.assertEqual([self._execute().status_code for _ in range(4)], [200, 200, 200, 429])

    def test_daily_budget_blocks_further_requests(self):
        with mock.patch.object(self.api._pipeline.trace_store, "spend_since", return_value=1.0):
            self.assertEqual(self._execute().status_code, 429)

    def test_spend_is_tracked_per_caller(self):
        store = self.api._pipeline.trace_store
        with mock.patch("alr.pipeline.call_frontier_llm_async", _frontier_ok):
            self.client.post("/execute", json={"task": "x", "risk": "high"}, headers={"x-api-key": "key1"})
        self.assertAlmostEqual(store.spend_since("alice", 0), 0.02)
        self.assertEqual(store.spend_since("bob", 0), 0)

    def test_chunked_body_is_refused(self):
        r = self.client.post("/execute", content=iter([b"{}"]), headers={"x-api-key": "key1"})
        self.assertEqual(r.status_code, 411)

    def test_refuses_to_start_without_real_keys(self):
        from fastapi.testclient import TestClient

        for keys in ("", "dev-key-change-me"):
            with mock.patch.dict(os.environ, {"ALR_API_KEYS": keys}), self.assertRaises(RuntimeError):
                with TestClient(self.api.app):
                    pass


del _ApiTestCaseBase  # keep the imported base out of test discovery

if __name__ == "__main__":
    unittest.main()
