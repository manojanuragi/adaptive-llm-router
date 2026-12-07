"""The core loop from section 41:

  UNDERSTAND -> CLASSIFY -> ESTIMATE COMPLEXITY -> CHECK POLICY ->
  SELECT TOOL/LOCAL/FRONTIER -> EXECUTE -> VALIDATE -> ESCALATE IF NEEDED ->
  MEASURE -> LEARN

This module wires the pieces together. It's intentionally thin — each
step delegates to its own module so you can swap implementations
independently (e.g. router.py Strategy A -> Strategy B) without touching
this file.

Two execution paths are provided:
  - `run()`       — fully synchronous. Used by demo.py / pipeline_demo.py
                    and by the existing sync test suite.
  - `run_async()` — non-blocking; local/frontier calls run in a worker
                    thread via asyncio.to_thread so they don't block the
                    event loop under FastAPI/uvicorn. This is what
                    alr/api.py uses.

Both share the same CHECK POLICY step via alr/policy.py — no execution
path can bypass it, closing the "policy engine missing" gap.
"""
from __future__ import annotations

import asyncio
import os
import time
from typing import Optional

from .analyzer import TaskAnalyzer
from .context import ContextManager, keep_ends
from .frontier_llm import (
    FrontierLLMError,
    call_frontier_llm,
    call_frontier_llm_async,
    estimate_cost,
)
from .local_llm import LocalLLMUnavailable, call_local_llm, call_local_llm_async
from .logging_config import get_logger
from .models import ExecutionResult, Privacy, RouteDecision, RouteTier, TaskEnvelope
from .policy import PolicyDecision, PolicyEngine
from .registry import ModelRegistry
from .router import AdaptiveRouter, local_prompt_chars
from .tools import run_tool
from .tracing import build_trace_store
from .validator import Validator

log = get_logger("pipeline")

# Total time one run_async() may take, all attempts and tiers included. Keep
# the proxy's read timeout above it (nginx.conf), or clients get a 504 for an
# answer you still pay for.
REQUEST_TIMEOUT_S = float(os.environ.get("ALR_REQUEST_TIMEOUT_S", 180))
LOCAL_BUDGET_SHARE = 1 / 3


class PolicyDeniedError(Exception):
    def __init__(self, reasons):
        self.reasons = reasons
        super().__init__("; ".join(reasons))


class Pipeline:
    def __init__(
        self,
        registry_path: Optional[str] = None,
        db_path: str = "alr_traces.db",
        policy_engine: Optional[PolicyEngine] = None,
    ):
        self.registry = ModelRegistry(registry_path) if registry_path else ModelRegistry()
        self.analyzer = TaskAnalyzer()
        self.router = AdaptiveRouter(self.registry)
        self.validator = Validator(self.registry)
        self.context_manager = ContextManager()
        self.trace_store = build_trace_store(db_path)
        self.policy = policy_engine or PolicyEngine()

    # ---------------------------------------------------------------
    # Shared pre-execution steps (policy-checked, identical for both
    # sync and async paths)
    # ---------------------------------------------------------------
    def _plan(self, envelope: TaskEnvelope):
        features = self.analyzer.analyze(envelope)
        decision = self.router.route(envelope, features)

        policy_result = self.policy.evaluate(envelope, tool_or_model=decision.model)
        if policy_result.decision != PolicyDecision.ALLOW:
            log.warning(
                "policy blocked execution",
                extra={"trace_id": envelope.trace_id},
            )
            raise PolicyDeniedError(policy_result.reasons)

        return features, decision

    def _record(self, envelope, decision, result, features=None) -> None:
        """Best effort: a trace-store outage must not throw away an answer
        that has already been produced (and possibly paid for)."""
        try:
            self.trace_store.record(
                decision=decision, result=result,
                task_type=features.category if features else None,
                risk=envelope.risk.value,
                complexity=features.complexity if features else None,
                caller_id=envelope.caller_id,
            )
        except Exception as e:  # noqa: BLE001
            log.error(f"trace write failed, result still returned: {e}", extra={"trace_id": envelope.trace_id})

    def _build_frontier_prompt(self, envelope: TaskEnvelope):
        """Attach payload['context_text'] via the Context Firewall, which only
        shortens long logs (see alr/context.py). Returns (prompt, words_before,
        words_after); word counts are the token proxy used in metrics."""
        raw_context = envelope.payload.get("context_text")
        if not raw_context:
            return envelope.task, None, None
        raw_context = str(raw_context)
        context = self.context_manager.for_frontier(raw_context, mode=envelope.payload.get("context_mode", "auto"))
        prompt = f"{envelope.task}\n\nContext:\n{context}"
        return prompt, len(raw_context.split()), len(context.split())

    @staticmethod
    def _frontier_result(envelope, decision, spec, resp, ctx_before, ctx_after) -> ExecutionResult:
        cost = resp.cost_usd
        if cost is None:
            cost = estimate_cost(spec, resp.input_tokens, resp.output_tokens)
        # A refusal, or a limit hit before any text, comes back empty: that is
        # a failure, though still a billed one.
        has_text = bool(resp.text.strip())
        return ExecutionResult(
            trace_id=envelope.trace_id, route=decision.route, model=decision.model,
            output=resp.text if has_text else "frontier model returned no text",
            confidence=decision.confidence if has_text else 0.0, success=has_text, cost=cost,
            input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
            context_tokens_before=ctx_before, context_tokens_after=ctx_after,
            truncated=resp.truncated,
        )

    def _compute_savings(self, result: ExecutionResult) -> None:
        """Populates result.baseline_cost / cost_saved / cost_saved_pct /
        tokens_saved / tokens_saved_pct in place, for the token/cost
        savings tracking surfaced by /execute and rolled up in
        alr/evaluation.py + alr/tracing.py. This is a proxy, not measured
        ground truth (same honesty caveat as the rest of this MVP's
        economics — see the README's "Honest limitations"):

        - Tool/local responses never reached the frontier model at all, so
          the *entire* frontier-equivalent cost for the same token volume
          (estimated via the registry's frontier `cost_per_1k_tokens` rate)
          counts as saved.
        - Frontier responses (direct or escalated) already paid frontier
          cost — the only savings available there are from the Context
          Firewall (sections 12/23) shrinking the prompt before it was
          sent, so savings are computed from context_tokens_before/after
          when present, and zero otherwise.
        """
        cloud_models = self.registry.cloud_capable_models()
        input_rate = cloud_models[0].input_rate if cloud_models else 0.0

        if result.route in (RouteTier.LOCAL, RouteTier.TOOL) and not result.escalated:
            total_tokens = result.input_tokens + result.output_tokens
            baseline = estimate_cost(cloud_models[0], result.input_tokens, result.output_tokens) if cloud_models else 0.0
            result.baseline_cost = baseline
            result.cost_saved = round(baseline - result.cost, 6)
            result.cost_saved_pct = round((result.cost_saved / baseline) * 100, 2) if baseline > 0 else 0.0
            result.tokens_saved = total_tokens
            result.tokens_saved_pct = 100.0 if total_tokens > 0 else 0.0
            return

        if (
            result.context_tokens_before
            and result.context_tokens_after is not None
            and result.context_tokens_before > 0
        ):
            tokens_saved = max(0, result.context_tokens_before - result.context_tokens_after)
            # Anchor on the real bill plus the input we avoided sending.
            result.cost_saved = round(tokens_saved / 1000.0 * input_rate, 6)
            result.baseline_cost = round(result.cost + result.cost_saved, 6)
            result.cost_saved_pct = (
                round(result.cost_saved / result.baseline_cost * 100, 2) if result.baseline_cost else 0.0
            )
            result.tokens_saved = tokens_saved
            result.tokens_saved_pct = round(tokens_saved / result.context_tokens_before * 100, 2)
        else:
            result.baseline_cost = result.cost

    def _denied_result(self, envelope: TaskEnvelope, decision: RouteDecision, exc: PolicyDeniedError) -> ExecutionResult:
        return ExecutionResult(
            trace_id=envelope.trace_id, route=decision.route, model=decision.model,
            output=f"Blocked by policy engine: {exc}", confidence=0.0, success=False,
            escalation_reason="policy_denied",
        )

    # ---------------------------------------------------------------
    # Shared VALIDATE -> ESCALATE steps (identical for sync and async)
    # ---------------------------------------------------------------
    def _validate_local(self, envelope, decision, features, result, samples=None):
        """Score a Tier-1 result. `samples` are extra ExecutionResults of
        the same prompt for self-consistency; failed samples are ignored."""
        sample_texts = None
        if samples:
            sample_texts = [str(result.output)] + [str(r.output) for r in samples if r.success]
        validation = self.validator.validate_local_result(
            text=str(result.output),
            model_name=decision.model,
            category=features.category,
            self_reported_confidence=getattr(result, "_self_reported_confidence", None),
            task=envelope.task,
            truncated=getattr(result, "_truncated", False),
            samples=sample_texts,
        )
        result.confidence = validation.confidence
        result.validation_reasons = validation.reasons
        return validation

    def _extra_samples_needed(self, validation) -> int:
        n = self.registry.self_consistency_samples
        if n <= 1 or not self.validator.is_borderline(validation):
            return 0
        return n - 1

    def _escalation_decision(self, envelope, decision, features, result, validation) -> Optional[RouteDecision]:
        """Frontier RouteDecision to escalate to, or None to keep the local
        result. Escalates on low validation confidence *and* when the local
        model was unreachable (section 22: fail over, don't fail the task)."""
        if result.success:
            if validation is None or not validation.should_escalate:
                return None
        elif result.escalation_reason != "local model unavailable":
            return None

        target = self.router.escalation_target(features.category)
        if envelope.privacy == Privacy.RESTRICTED or target is None:
            if result.success:
                result.escalation_reason = (
                    "would escalate but privacy=restricted or no frontier model registered"
                )
            return None

        return RouteDecision(
            trace_id=envelope.trace_id,
            route=RouteTier.FRONTIER,
            model=target.name,
            reason=decision.reason + [f"escalated from {decision.model} to {target.name}"],
            confidence=self.registry.expected_quality(target.name, features.category),
        )

    @staticmethod
    def _mark_escalated(escalated: ExecutionResult, local: ExecutionResult, validation) -> ExecutionResult:
        escalated.escalated = True
        if validation is not None:
            escalated.escalation_reason = "; ".join(validation.reasons)
            escalated.validation_reasons = validation.reasons
        else:
            escalated.escalation_reason = local.escalation_reason
        return escalated

    def _build_local_prompt(self, envelope: TaskEnvelope, spec) -> str:
        """Tier 1 gets the raw evidence. Oversized input normally routes to
        the frontier; when it can't (privacy=restricted), keep both ends and
        mark the gap rather than let Ollama drop part of it silently."""
        raw_context = envelope.payload.get("context_text")
        prompt = envelope.task
        limit = local_prompt_chars(spec)
        if raw_context:
            context = keep_ends(str(raw_context), max(0, limit - len(envelope.task) - 100))
            prompt = f"{envelope.task}\n\nContext:\n{context}"
        return keep_ends(prompt, limit)

    # ---------------------------------------------------------------
    # Synchronous path
    # ---------------------------------------------------------------
    def run(self, envelope: TaskEnvelope) -> ExecutionResult:
        start = time.time()

        features, decision = None, None
        try:
            features, decision = self._plan(envelope)
        except PolicyDeniedError as e:
            # Need a decision object to record a trace even when denied
            # pre-execution; re-derive it without re-running policy.
            decision = self.router.route(envelope, self.analyzer.analyze(envelope))
            result = self._denied_result(envelope, decision, e)
            result.latency_ms = int((time.time() - start) * 1000)
            self._record(envelope, decision, result)
            return result

        result = self._execute(envelope, decision)

        if decision.route == RouteTier.LOCAL:
            validation = None
            if result.success:
                validation = self._validate_local(envelope, decision, features, result)
                extra = self._extra_samples_needed(validation)
                if extra:
                    samples = [self._execute(envelope, decision) for _ in range(extra)]
                    validation = self._validate_local(envelope, decision, features, result, samples)
            target = self._escalation_decision(envelope, decision, features, result, validation)
            if target is not None:
                result = self._mark_escalated(self._execute(envelope, target), result, validation)

        self._compute_savings(result)
        result.latency_ms = int((time.time() - start) * 1000)
        self._record(envelope, decision, result, features)
        return result

    def _execute(self, envelope: TaskEnvelope, decision: RouteDecision) -> ExecutionResult:
        if decision.route == RouteTier.TOOL:
            try:
                output = run_tool(decision.model, envelope.payload)
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=output, confidence=1.0, success=True,
                )
            except Exception as e:  # noqa: BLE001
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                )

        if decision.route == RouteTier.LOCAL:
            spec = self.registry.get(decision.model)
            try:
                resp = call_local_llm(spec, self._build_local_prompt(envelope, spec))
                result = ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=resp.text, confidence=decision.confidence, success=True,
                    input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                )
                result._self_reported_confidence = resp.self_reported_confidence  # type: ignore[attr-defined]
                result._truncated = resp.truncated  # type: ignore[attr-defined]
                return result
            except LocalLLMUnavailable as e:
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                    escalation_reason="local model unavailable",
                )

        if decision.route == RouteTier.FRONTIER:
            spec = self.registry.get(decision.model)
            prompt, ctx_before, ctx_after = self._build_frontier_prompt(envelope)
            try:
                resp = call_frontier_llm(spec, prompt)
                return self._frontier_result(envelope, decision, spec, resp, ctx_before, ctx_after)
            except FrontierLLMError as e:
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                    context_tokens_before=ctx_before, context_tokens_after=ctx_after,
                )

        raise ValueError(f"Unknown route: {decision.route}")

    # ---------------------------------------------------------------
    # Async path (used by the FastAPI layer)
    # ---------------------------------------------------------------
    async def run_async(self, envelope: TaskEnvelope) -> ExecutionResult:
        start = time.time()
        budget_s = REQUEST_TIMEOUT_S
        if envelope.latency_budget_ms is not None:
            budget_s = min(budget_s, envelope.latency_budget_ms / 1000.0)
        deadline = time.monotonic() + budget_s
        # Leave most of the budget for the frontier model if local is slow.
        local_deadline = time.monotonic() + budget_s * LOCAL_BUDGET_SHARE
        if envelope.privacy == Privacy.RESTRICTED or not self.registry.cloud_capable_models():
            local_deadline = deadline

        try:
            features, decision = self._plan(envelope)
        except PolicyDeniedError as e:
            decision = self.router.route(envelope, self.analyzer.analyze(envelope))
            result = self._denied_result(envelope, decision, e)
            result.latency_ms = int((time.time() - start) * 1000)
            await asyncio.to_thread(self._record, envelope, decision, result)
            return result

        result = await self._execute_async(envelope, decision, local_deadline if decision.route == RouteTier.LOCAL else deadline)

        if decision.route == RouteTier.LOCAL:
            validation = None
            if result.success:
                validation = self._validate_local(envelope, decision, features, result)
                extra = self._extra_samples_needed(validation)
                if extra:
                    samples = await asyncio.gather(
                        *(self._execute_async(envelope, decision, local_deadline if decision.route == RouteTier.LOCAL else deadline) for _ in range(extra))
                    )
                    validation = self._validate_local(envelope, decision, features, result, list(samples))
            target = self._escalation_decision(envelope, decision, features, result, validation)
            if target is not None:
                result = self._mark_escalated(await self._execute_async(envelope, target, deadline), result, validation)

        self._compute_savings(result)
        result.latency_ms = int((time.time() - start) * 1000)
        await asyncio.to_thread(self._record, envelope, decision, result, features)
        return result

    async def _execute_async(
        self, envelope: TaskEnvelope, decision: RouteDecision, deadline: Optional[float] = None
    ) -> ExecutionResult:
        if decision.route == RouteTier.TOOL:
            try:
                output = await asyncio.to_thread(run_tool, decision.model, envelope.payload)
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=output, confidence=1.0, success=True,
                )
            except Exception as e:  # noqa: BLE001
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                )

        if decision.route == RouteTier.LOCAL:
            spec = self.registry.get(decision.model)
            try:
                resp = await call_local_llm_async(spec, self._build_local_prompt(envelope, spec), deadline=deadline)
                result = ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=resp.text, confidence=decision.confidence, success=True,
                    input_tokens=resp.input_tokens, output_tokens=resp.output_tokens,
                )
                result._self_reported_confidence = resp.self_reported_confidence  # type: ignore[attr-defined]
                result._truncated = resp.truncated  # type: ignore[attr-defined]
                return result
            except LocalLLMUnavailable as e:
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                    escalation_reason="local model unavailable",
                )

        if decision.route == RouteTier.FRONTIER:
            spec = self.registry.get(decision.model)
            prompt, ctx_before, ctx_after = self._build_frontier_prompt(envelope)
            try:
                resp = await call_frontier_llm_async(spec, prompt, deadline=deadline)
                return self._frontier_result(envelope, decision, spec, resp, ctx_before, ctx_after)
            except FrontierLLMError as e:
                return ExecutionResult(
                    trace_id=envelope.trace_id, route=decision.route, model=decision.model,
                    output=str(e), confidence=0.0, success=False,
                    context_tokens_before=ctx_before, context_tokens_after=ctx_after,
                )

        raise ValueError(f"Unknown route: {decision.route}")
