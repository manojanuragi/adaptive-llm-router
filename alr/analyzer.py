"""Task Analyzer — section 8 of the design doc.

Keyword rules decide Tier-0 tools and clear-cut categories. Everything else
goes to the small learned classifier (alr/classifier.py), which also predicts
whether a task is too hard for the local model: on the labelled tasks in
training/data the rule complexity score alone was near chance at that.

The rules:

- Keywords are word-boundary regexes, so "plan" no longer fires on
  "explanation" and "bug" no longer double-counts inside "debug".
- Each keyword carries a weight: intent verbs ("summarize", "refactor")
  outweigh incidental nouns ("logs", "file"), so "summarize these logs"
  classifies as summarization rather than whichever category happened to
  come first in the dict.
- The analyzer reports a classification confidence (how far the winning
  category is ahead of the runner-up) and the signals that produced it,
  so the router's reasons — and the trace — say *why* a task landed
  where it did.
- Complexity is the category's base difficulty adjusted by bounded,
  explainable modifiers (length, multi-step structure, hard engineering
  constraints, simplicity cues, ambiguity, context size, declared risk).
  reasoning_depth is now estimated separately instead of copying
  complexity.
- Tier-0 tool matches are guarded: "run tests" in a long "how should I
  restructure our CI so we run tests faster?" question is a reasoning
  task, not a request to execute pytest.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .classifier import load_default_classifier
from .commands import match_command
from .models import TaskEnvelope, TaskFeatures
from .rules import (  # noqa: F401 - some names are re-exported for callers
    CATEGORY_KEYWORDS,
    CATEGORY_RULES,
    CODE_HINTS,
    HARD_CONSTRAINTS,
    REASONING_CUES,
    SIMPLICITY_CUES,
    STEP_MARKERS,
    TASK_TYPE_ALIASES,
    TOOL_BLOCKERS,
    TOOL_MAX_WORDS,
    TOOL_PATTERNS,
)

AMBIGUITY_THRESHOLD = 0.6

# Rules pick the category when at least this sure; otherwise the classifier.
RULES_DECIDE_AT = AMBIGUITY_THRESHOLD
# Tools that are useless without this payload field: without it, a model answers.
TOOL_NEEDS = {"grep_search": "pattern", "json_parse": "raw", "csv_parse": "raw"}
# Categories with at least this base complexity effectively mean "frontier"
# (the local model can't pass validation for them), so a weak guess at one is
# treated as general_reasoning: "What is the capital of France?" must not go
# to the frontier tier because it faintly resembles a security question.
COSTLY_BASE = 0.75
MIN_COSTLY_CONFIDENCE = 0.3
# Near chance (1/13): the text carries no usable signal ("hello there").
MIN_CONFIDENCE = 0.11
# A category the classifier inferred must not force the frontier tier through
# its base complexity; predicted_hard makes that call.
INFERRED_MAX_BASE = 0.60
# Short requests the rules confidently call easy ("Summarize these logs") stay
# local-first: the classifier has too few words to judge them.
EASY_MAX_WORDS = 12
EASY_MAX_BASE = 0.40


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


class TaskAnalyzer:
    def __init__(self):
        self.classifier = load_default_classifier()

    def analyze(self, envelope: TaskEnvelope) -> TaskFeatures:
        raw = envelope.task
        text = raw.lower()
        words = len(text.split())
        is_code = bool(CODE_HINTS.search(text))

        # 1) Tier-0 tool match takes priority — "prefer deterministic tools
        #    whenever possible" (section 5) — but only for command-shaped tasks.
        tool = self._match_tool(raw, text, words, envelope.payload)
        if tool:
            tool_name, category, tool_args = tool
            return TaskFeatures(
                category=category,
                complexity=0.0,
                reasoning_depth=0.0,
                context_size=envelope.context_tokens,
                is_code=True,
                matched_tool=tool_name,
                tool_args=tool_args,
                classification_confidence=1.0,
                signals=[f"tool pattern matched: {tool_name}"],
            )

        # 2) Otherwise score against weighted category rules.
        category, base, cls_conf, signals = self._classify(text, envelope.task_type)

        predicted_hard = False
        if self.classifier is not None:
            pred = self.classifier.predict(raw)
            if cls_conf < RULES_DECIDE_AT:
                cls_conf = pred.category_confidence
                category = pred.category
                base = CATEGORY_RULES[category][0] if category in CATEGORY_RULES else 0.55
                if cls_conf < (MIN_COSTLY_CONFIDENCE if base >= COSTLY_BASE else MIN_CONFIDENCE):
                    category, base = "general_reasoning", 0.55
                base = min(INFERRED_MAX_BASE, base)
                signals.append(f"classifier: best guess {pred.category} (confidence {cls_conf:.2f})")
            clearly_easy = words <= EASY_MAX_WORDS and base <= EASY_MAX_BASE and cls_conf >= RULES_DECIDE_AT
            predicted_hard = pred.is_hard and not clearly_easy
            signals.append(f"classifier: P(hard)={pred.hard_probability:.2f}, cutoff {pred.hard_cutoff:.2f}")

        complexity = base
        mods: List[str] = []

        if words > 400:
            complexity += 0.10
            mods.append("long task (>400 words) +0.10")
        elif words > 150:
            complexity += 0.05
            mods.append("long task (>150 words) +0.05")

        steps = len(STEP_MARKERS.findall(raw))
        if steps >= 3:
            bump = 0.10 if steps >= 6 else 0.05
            complexity += bump
            mods.append(f"multi-step task ({steps} listed items) +{bump:.2f}")

        constraints = sorted({m.group(0) for m in HARD_CONSTRAINTS.finditer(text)})
        if constraints:
            bump = min(0.15, 0.05 * len(constraints))
            complexity += bump
            mods.append(f"hard constraints {constraints} +{bump:.2f}")

        if SIMPLICITY_CUES.search(text) and not constraints:
            complexity -= 0.05
            mods.append("simplicity cue -0.05")

        if cls_conf < AMBIGUITY_THRESHOLD and not envelope.task_type:
            # Uncertain classification — lean cautious rather than assume easy.
            complexity += 0.05
            mods.append(f"ambiguous classification (conf {cls_conf:.2f}) +0.05")

        # Context size and declared risk both push complexity up — a long,
        # high-risk task is less likely to be safely handled locally even
        # if the keywords look mundane.
        if envelope.context_tokens > 50_000:
            complexity += 0.15
            mods.append("context > 50k tokens +0.15")
        if envelope.risk.value == "high":
            complexity += 0.20
            mods.append("risk=high +0.20")
        elif envelope.risk.value == "medium":
            complexity += 0.08
            mods.append("risk=medium +0.08")

        reasoning_hits = len({m.group(0) for m in REASONING_CUES.finditer(text)})
        reasoning_depth = _clamp(base + min(0.20, 0.07 * reasoning_hits) + (0.05 if steps >= 3 else 0.0))

        return TaskFeatures(
            category=category,
            complexity=round(_clamp(complexity), 2),
            reasoning_depth=round(reasoning_depth, 2),
            context_size=envelope.context_tokens,
            is_code=is_code,
            matched_tool=None,
            classification_confidence=round(cls_conf, 2),
            signals=signals + mods,
            predicted_hard=predicted_hard,
        )

    def _match_tool(self, raw: str, text: str, words: int, payload: dict) -> Optional[Tuple[str, str, dict]]:
        command = match_command(raw, payload)
        if command:
            return command[0], "tool_execution", command[1]
        if words > TOOL_MAX_WORDS or TOOL_BLOCKERS.search(text):
            return None
        for pattern, tool_name, category in TOOL_PATTERNS:
            if re.search(pattern, text) and (tool_name not in TOOL_NEEDS or payload.get(TOOL_NEEDS[tool_name])):
                return tool_name, category, {}
        return None

    def _classify(self, text: str, declared_type: Optional[str]) -> Tuple[str, float, float, List[str]]:
        if declared_type:
            canonical = TASK_TYPE_ALIASES.get(declared_type, declared_type)
            if canonical in CATEGORY_RULES:
                return canonical, CATEGORY_RULES[canonical][0], 1.0, [f"declared task_type={declared_type}"]
            if canonical == "general_reasoning":
                return canonical, 0.55, 1.0, [f"declared task_type={declared_type}"]
            # Unknown declared type: fall through to keyword classification.

        scores: Dict[str, float] = {}
        hits: Dict[str, List[str]] = {}
        for category, (_, rules) in CATEGORY_RULES.items():
            for pattern, weight in rules:
                m = re.search(pattern, text)
                if m:
                    scores[category] = scores.get(category, 0.0) + weight
                    hits.setdefault(category, []).append(m.group(0))

        signals = [f"unknown declared task_type={declared_type!r}, ignored"] if declared_type else []
        if not scores:
            # Nothing matched — default to a moderate-complexity generic
            # reasoning task rather than silently assuming "easy".
            return "general_reasoning", 0.55, 0.3, signals + ["no category keywords matched"]

        ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
        best_cat, best_score = ranked[0]
        runner_up = ranked[1][1] if len(ranked) > 1 else 0.0
        # Share of the top-two mass the winner holds (0.5 = tie, 1.0 = no
        # competition), damped when the winner's own evidence is thin.
        margin = best_score / (best_score + runner_up)
        strength = min(1.0, best_score / 2.0)
        cls_conf = margin * (0.6 + 0.4 * strength)

        signals.append(f"category={best_cat} score={best_score:.1f} matched={hits[best_cat]}")
        if len(ranked) > 1:
            signals.append(f"runner-up={ranked[1][0]} score={runner_up:.1f}")
        return best_cat, CATEGORY_RULES[best_cat][0], cls_conf, signals
