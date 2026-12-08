"""Confidence & Escalation — section 10 of the design doc.

"Never blindly trust the local model." This module decides, after a
Tier-1 (local) execution, whether the result is trustworthy enough to
return or should escalate to Tier 2 (frontier).

Stage-2 signals, all cheap and deterministic:

- **Registry prior** for model x category (the anchor signal).
- **Self-reported confidence**, asymmetric — LLM self-reports are not
  calibration, so claimed certainty is capped and down-weighted, but an
  admission of doubt (self-report below the prior) counts at full weight.
- **Hedging language** — graded penalty per distinct hedge.
- **Hard failures** that escalate regardless of score: empty/implausibly
  short output, refusals, output cut off at the token limit, and output
  that ignores an explicit format request (e.g. "return JSON" but the
  answer doesn't parse).
- **Soft quality penalties**: unbalanced code fences (truncation),
  degenerate repetition loops, a code task answered with no code.
- **Self-consistency** (optional): when the caller passes extra samples
  of the same prompt, low agreement between them is strong evidence the
  model is guessing. The pipeline only draws those samples when the
  single-shot score is borderline (see `ModelRegistry.self_consistency_*`).

Swap in real calibration later without touching router.py or
pipeline.py — they only depend on ValidationResult.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from itertools import combinations
from typing import List, Optional, Sequence

from .registry import ModelRegistry

HEDGE_PATTERNS = [
    r"\bnot (sure|certain)\b",
    r"\bi don'?t know\b",
    r"\bcannot determine\b",
    r"\bunclear\b",
    r"\bmight be\b",
    r"\bhard to say\b",
    r"\bpossibly\b",
    r"\bi (think|believe|guess)\b",
    r"\bnot enough (information|context)\b",
    r"\bwithout more (information|context|details)\b",
]

REFUSAL_PATTERNS = [
    r"\bas an ai( language)? model\b",
    r"\bi (can(no|')?t|am unable to|'m unable to|am not able to|'m not able to) (help|assist|provide|do that|comply)\b",
    r"\bi'?m sorry,? but i can(no|')?t\b",
    r"\bi (must|have to) decline\b",
]

JSON_REQUEST = re.compile(r"\b(as|in|return|output|respond with|valid)\s+(a\s+)?json\b|\bjson\s+(object|array|format)\b")
CODE_CATEGORIES = {"code_generation"}
CODE_EVIDENCE = re.compile(r"```|^\s*(def|class|function|func|fn|public|import|from|const|let|var)\s", re.M)
CONFIDENCE_LINE = re.compile(r"(?im)^\s*\**confidence:?\**\s*:?\s*[01](?:\.\d+)?\s*$")
WORD = re.compile(r"[a-z0-9_]{3,}")

PRIOR_WEIGHT = 1.0
SELF_REPORT_WEIGHT = 0.5        # when the model claims more than the prior
SELF_DOUBT_WEIGHT = 1.0         # when it admits less — trust doubt, discount bravado
SELF_REPORT_CAP = 0.90
AGREEMENT_WEIGHT = 1.5


@dataclass
class ValidationResult:
    confidence: float
    should_escalate: bool
    reasons: List[str]
    # Checks that force escalation no matter what the blended score says.
    hard_failures: List[str] = field(default_factory=list)
    # Pairwise agreement across samples, when self-consistency ran.
    agreement: Optional[float] = None
    threshold: float = 0.0


def _strip_fences(text: str) -> str:
    m = re.search(r"```(?:json)?\s*(.*?)```", text, re.S)
    return m.group(1) if m else text


def parses_as_json(text: str) -> bool:
    body = CONFIDENCE_LINE.sub("", _strip_fences(text)).strip()
    starts = [i for i in (body.find("{"), body.find("[")) if i >= 0]
    if not starts:
        return False
    try:
        json.loads(body[min(starts):])
        return True
    except ValueError:
        pass
    # Tolerate trailing prose after the JSON value.
    try:
        json.JSONDecoder().raw_decode(body[min(starts):])
        return True
    except ValueError:
        return False


def is_repetitive(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 20]
    if len(lines) >= 6 and len(set(lines)) / len(lines) < 0.5:
        return True
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if len(s.strip()) >= 20]
    return any(sentences.count(s) >= 3 for s in set(sentences))


def agreement_score(samples: Sequence[str]) -> float:
    """Mean pairwise Jaccard similarity of content words across samples."""
    bags = [set(WORD.findall(CONFIDENCE_LINE.sub("", s).lower())) for s in samples]
    pairs = list(combinations(bags, 2))
    if not pairs:
        return 1.0
    sims = [len(a & b) / len(a | b) if (a | b) else 1.0 for a, b in pairs]
    return sum(sims) / len(sims)


class Validator:
    def __init__(self, registry: ModelRegistry):
        self.registry = registry

    def validate_local_result(
        self,
        text: str,
        model_name: str,
        category: str,
        self_reported_confidence: Optional[float],
        task: Optional[str] = None,
        truncated: bool = False,
        samples: Optional[Sequence[str]] = None,
    ) -> ValidationResult:
        reasons: List[str] = []
        hard: List[str] = []
        lowered = text.lower()
        body = CONFIDENCE_LINE.sub("", text).strip()

        prior = self.registry.expected_quality(model_name, category)
        weighted = [(prior, PRIOR_WEIGHT)]
        reasons.append(f"registry prior for {model_name}/{category}: {prior:.2f}")

        if self_reported_confidence is not None:
            capped = min(self_reported_confidence, SELF_REPORT_CAP)
            weight = SELF_DOUBT_WEIGHT if capped < prior else SELF_REPORT_WEIGHT
            weighted.append((capped, weight))
            note = f" (capped at {SELF_REPORT_CAP:.2f})" if capped < self_reported_confidence else ""
            reasons.append(f"self-reported confidence: {self_reported_confidence:.2f}{note}")

        agreement = None
        if samples and len(samples) >= 2:
            agreement = agreement_score(samples)
            # Map raw Jaccard (paraphrases rarely exceed ~0.6) onto 0..1.
            weighted.append((min(1.0, agreement / 0.6), AGREEMENT_WEIGHT))
            reasons.append(f"self-consistency agreement across {len(samples)} samples: {agreement:.2f}")

        score = sum(v * w for v, w in weighted) / sum(w for _, w in weighted)

        penalty = 0.0
        hedge_hits = sum(1 for p in HEDGE_PATTERNS if re.search(p, lowered))
        if hedge_hits:
            p = min(0.30, 0.10 * hedge_hits)
            penalty += p
            reasons.append(f"hedging language detected ({hedge_hits}x) → penalty {p:.2f}")

        if body.count("```") % 2 == 1:
            penalty += 0.15
            reasons.append("unbalanced code fence (likely truncated) → penalty 0.15")

        if is_repetitive(body):
            penalty += 0.20
            reasons.append("degenerate repetition detected → penalty 0.20")

        if category in CODE_CATEGORIES and len(body) > 0 and not CODE_EVIDENCE.search(body):
            penalty += 0.15
            reasons.append("code task but no code in output → penalty 0.15")

        if len(body) < 10:
            hard.append("output empty or implausibly short")
        hard += self._hard_failures(body, task, truncated)

        confidence = max(0.0, score - penalty)
        if hard:
            confidence = min(confidence, 0.1)
            reasons.extend(f"hard failure: {h}" for h in hard)

        threshold = self.registry.threshold_for(category)
        should_escalate = bool(hard) or round(confidence, 6) < threshold
        if should_escalate:
            reasons.append(f"confidence {confidence:.2f} < threshold {threshold:.2f} → escalate")

        return ValidationResult(
            confidence=round(confidence, 3),
            should_escalate=should_escalate,
            reasons=reasons,
            hard_failures=hard,
            agreement=None if agreement is None else round(agreement, 3),
            threshold=threshold,
        )

    @staticmethod
    def _hard_failures(body: str, task: Optional[str], truncated: bool) -> List[str]:
        hard = []
        if any(re.search(p, body.lower()) for p in REFUSAL_PATTERNS):
            hard.append("model refused or deflected the task")
        if truncated:
            hard.append("output hit the generation length limit (truncated)")
        if task and JSON_REQUEST.search(task.lower()) and not parses_as_json(body):
            hard.append("JSON was requested but output does not parse as JSON")
        return hard

    def validate_cheap_result(self, text: str, model_name: str, category: str, task: str, truncated: bool) -> ValidationResult:
        """Only definite failures move a cheap cloud answer up. A short answer
        ("Positive") or an honest "possibly" is normal from a capable model."""
        hard = self._hard_failures(text, task, truncated)
        return ValidationResult(
            confidence=0.1 if hard else self.registry.expected_quality(model_name, category),
            should_escalate=bool(hard),
            reasons=[f"hard failure: {h}" for h in hard] or [f"{model_name} answer passed basic checks"],
            hard_failures=hard,
            threshold=self.registry.threshold_for(category),
        )

    def local_can_pass(self, model_name: str, category: str) -> bool:
        """Could any answer from this model clear the escalation threshold?
        If not, running it first only adds latency before the frontier call."""
        prior = self.registry.expected_quality(model_name, category)
        with_report = (prior * PRIOR_WEIGHT + SELF_REPORT_CAP * SELF_REPORT_WEIGHT) / (PRIOR_WEIGHT + SELF_REPORT_WEIGHT)
        best = max(prior, with_report)
        if self.registry.self_consistency_samples > 1:
            best += self.registry.self_consistency_gray_zone  # extra samples may rescue a borderline score
        return round(best, 6) >= self.registry.threshold_for(category)

    def is_borderline(self, result: ValidationResult) -> bool:
        """True when extra self-consistency samples could change the verdict."""
        if result.hard_failures or result.agreement is not None:
            return False
        return abs(result.confidence - result.threshold) <= self.registry.self_consistency_gray_zone
