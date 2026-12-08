"""Adaptive Routing Engine — section 9, Strategy A (rule-based MVP).

"Start here... simple, explainable, easy to debug, easy to benchmark."
Swap this module for a learned classifier (Strategy B) later without
touching analyzer.py, tools.py, or the connectors — everything downstream
only depends on RouteDecision.
"""
from __future__ import annotations

from typing import List, Optional, Tuple

from .models import Privacy, RouteDecision, RouteTier, TaskEnvelope, TaskFeatures
from .registry import ModelRegistry, ModelSpec
from .validator import Validator


# Room left in the local model's window for its answer.
LOCAL_OUTPUT_TOKENS = 1024
# Conservative for code and logs (English prose is nearer 4).
CHARS_PER_TOKEN = 3


def local_prompt_chars(spec: ModelSpec) -> int:
    """Longest prompt that fits the model's window; past it Ollama silently
    drops input and answers from what is left."""
    return max(0, spec.context_window - LOCAL_OUTPUT_TOKENS) * CHARS_PER_TOKEN


class AdaptiveRouter:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry
        self.validator = Validator(registry)

    def route(self, envelope: TaskEnvelope, features: TaskFeatures) -> RouteDecision:
        decision = self._route(envelope, features)
        if decision.route != RouteTier.TOOL:
            # Analyzer evidence goes last so the decisive reason stays first.
            decision.reason.append(
                f"classified as '{features.category}' "
                f"(confidence {features.classification_confidence:.2f}, complexity {features.complexity:.2f})"
            )
            decision.reason.extend(features.signals)
        return decision

    def escalation_target(self, category: str, after: RouteTier = RouteTier.LOCAL) -> Optional[Tuple[RouteTier, ModelSpec]]:
        """Next step up from `after`: the cheap cloud model if it is good
        enough for this category, else the frontier model. None at the top."""
        if after == RouteTier.LOCAL:
            cheap = self.registry.cheap_models()
            if cheap:
                best = self._best_model(cheap, category)
                if self.registry.expected_quality(best.name, category) >= self.registry.threshold_for(category):
                    return RouteTier.CHEAP, best
        frontier = self.registry.frontier_models()
        if after == RouteTier.FRONTIER or not frontier:
            return None
        return RouteTier.FRONTIER, self._best_model(frontier, category)

    def _route(self, envelope: TaskEnvelope, features: TaskFeatures) -> RouteDecision:
        reasons: List[str] = []

        # Tier 0 — deterministic tool always wins if one matched. Section 5:
        # "This tier should be preferred whenever possible."
        if features.matched_tool:
            return RouteDecision(
                trace_id=envelope.trace_id,
                route=RouteTier.TOOL,
                model=features.matched_tool,
                tool_args=features.tool_args,
                reason=[f"deterministic tool match: {features.matched_tool}"],
                confidence=1.0,
                estimated_cost=0.0,
            )

        # Privacy is a hard constraint (section 20) — restricted data can
        # never be routed to a cloud model, regardless of complexity.
        local_models = self.registry.local_only_models()
        cloud_models = self.registry.frontier_models()

        if envelope.privacy == Privacy.RESTRICTED:
            if not local_models:
                raise RuntimeError(
                    "Task requires privacy=restricted but no local-only model is registered."
                )
            reasons.append("privacy=restricted: cloud models excluded (hard constraint)")
            chosen = self._best_model(local_models, features.category)
            return RouteDecision(
                trace_id=envelope.trace_id,
                route=RouteTier.LOCAL,
                model=chosen.name,
                reason=reasons,
                confidence=self.registry.expected_quality(chosen.name, features.category),
                estimated_cost=0.0,
                alternatives=[],
            )

        # High complexity or declared high risk skips straight to frontier —
        # section 5, Tier 2 examples include "high-risk decisions".
        if (
            features.complexity >= self.registry.complexity_frontier_threshold
            or envelope.risk.value == "high"
        ):
            if not cloud_models:
                reasons.append("complexity/risk warrants frontier but none registered; falling back to local")
                chosen = self._best_model(local_models, features.category)
                route = RouteTier.LOCAL
            else:
                reasons.append(
                    f"complexity={features.complexity:.2f} >= threshold "
                    f"{self.registry.complexity_frontier_threshold} or risk=high"
                )
                chosen = self._best_model(cloud_models, features.category)
                route = RouteTier.FRONTIER
            return RouteDecision(
                trace_id=envelope.trace_id,
                route=route,
                model=chosen.name,
                reason=reasons,
                confidence=self.registry.expected_quality(chosen.name, features.category),
                estimated_cost=0.0,
                alternatives=[m.name for m in (cloud_models if route == RouteTier.FRONTIER else local_models) if m.name != chosen.name],
            )

        # Skip the local model when its answer could never be accepted: the
        # user would wait for it and then pay for the frontier call anyway.
        if local_models and cloud_models:
            skip = self._why_skip_local(envelope, features, self._best_model(local_models, features.category))
            if skip:
                tier, chosen = self.escalation_target(features.category)
                return RouteDecision(
                    trace_id=envelope.trace_id,
                    route=tier,
                    model=chosen.name,
                    reason=[skip],
                    confidence=self.registry.expected_quality(chosen.name, features.category),
                    estimated_cost=0.0,
                    alternatives=[m.name for m in local_models],
                )

        # Default: try local first, cheapest tier that's plausible.
        # (Escalation on low confidence happens later in the pipeline —
        # this is the *initial* route, not the final word. Section 10/11.)
        if local_models:
            chosen = self._best_model(local_models, features.category)
            reasons.append(f"default local-first routing for category='{features.category}'")
            return RouteDecision(
                trace_id=envelope.trace_id,
                route=RouteTier.LOCAL,
                model=chosen.name,
                reason=reasons,
                confidence=self.registry.expected_quality(chosen.name, features.category),
                estimated_cost=0.0,
                alternatives=[m.name for m in cloud_models],
            )

        # No local model registered at all — fall back to frontier.
        if not cloud_models:
            raise RuntimeError("No models registered in ModelRegistry.")
        tier, chosen = self.escalation_target(features.category)
        reasons.append(f"no local model registered; routing to {tier.value}")
        return RouteDecision(
            trace_id=envelope.trace_id,
            route=tier,
            model=chosen.name,
            reason=reasons,
            confidence=self.registry.expected_quality(chosen.name, features.category),
            estimated_cost=0.0,
        )

    def _why_skip_local(self, envelope: TaskEnvelope, features: TaskFeatures, local: ModelSpec) -> Optional[str]:
        if features.predicted_hard:
            return "classifier predicts the task is too hard for the local model"
        size = len(envelope.task) + len(str(envelope.payload.get("context_text") or ""))
        if size > local_prompt_chars(local):
            return f"input ({size} chars) does not fit {local.name}'s context window"
        if not self.validator.local_can_pass(local.name, features.category):
            return f"{local.name} cannot reach the confidence threshold for '{features.category}'"
        return None

    def _best_model(self, candidates, category: str):
        return max(candidates, key=lambda m: self.registry.expected_quality(m.name, category))
