"""Task Analyzer — section 8 of the design doc.

Stage-2 implementation: still rule-based and explainable (no model, no
training data needed), but no longer a bag of substring matches:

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

Swap analyze() for an embedding+classifier model in Phase 3 without
touching the router, since it only depends on TaskFeatures.
"""
from __future__ import annotations

import re
from typing import Dict, List, Optional, Tuple

from .models import TaskEnvelope, TaskFeatures

# Tier-0 deterministic-tool patterns (section 5, Tier 0).
# (regex, tool_name, category)
TOOL_PATTERNS: List[Tuple[str, str, str]] = [
    (r"\bgit\s+status\b", "git_status", "tool_execution"),
    (r"\bgit\s+diff\b", "git_diff", "tool_execution"),
    (r"\bgit\s+log\b", "git_log", "tool_execution"),
    (r"\b(list|read)\s+files?\b", "file_listing", "tool_execution"),
    (r"\bgrep\b|\bsearch\s+for\s+(the\s+)?function\b", "grep_search", "retrieval"),
    (r"\brun\s+(the\s+)?tests?\b", "test_execution", "tool_execution"),
    (r"\bparse\s+(this\s+|the\s+)?json\b", "json_parse", "data_extraction"),
    (r"\bparse\s+(this\s+|the\s+)?csv\b", "csv_parse", "data_extraction"),
]

# A tool pattern only counts as a request to *execute* that tool when the
# task reads like a short command. Longer or question-shaped tasks that
# merely mention "git log" or "run tests" are reasoning tasks.
TOOL_MAX_WORDS = 16
TOOL_BLOCKERS = re.compile(
    r"\b(why|how|explain|design|should|compare|improve|optimi[sz]e|refactor|debug|"
    r"what\s+does|what\s+is|help\s+me\s+understand)\b"
)

# category -> (base complexity, [(keyword regex, weight), ...])
# Base complexity: higher => more likely to need frontier-tier reasoning.
# Weights: 2.0 = intent verb / unambiguous phrase, 1.0 = supporting noun.
CATEGORY_RULES: Dict[str, Tuple[float, List[Tuple[str, float]]]] = {
    "architecture": (0.90, [
        (r"\barchitect(ure|ing)?\b", 2.0), (r"\bdesign\s+(a|an|the)\s+\w*\s*(system|service|platform|pipeline)\b", 2.5),
        (r"\bsystem\s+design\b", 2.5), (r"\bdistributed\s+systems?\b", 1.5), (r"\bmicroservices?\b", 1.5),
        (r"\bscalab(le|ility)\b", 1.0), (r"\bhigh[- ]availability\b", 1.0),
    ]),
    "security_review": (0.85, [
        (r"\bsecurity\b", 2.0), (r"\bvulnerab(le|ility|ilities)\b", 2.5), (r"\bexploit(s|able)?\b", 2.0),
        (r"\bcve-?\d*\b", 2.0), (r"\bauth(entication|orization)?\s+bypass\b", 2.5), (r"\b(xss|csrf|ssrf|sql\s+injection)\b", 2.5),
        (r"\bthreat\s+model\b", 2.0), (r"\baudit\b", 1.0),
    ]),
    "code_debugging": (0.75, [
        (r"\bdebug(ging)?\b", 2.0), (r"\broot\s+cause\b", 2.0), (r"\brace\s+condition\b", 2.5), (r"\bdeadlock\b", 2.5),
        (r"\bwhy\s+(is|does|do|did)\b", 1.5), (r"\bfail(ing|s|ed)\b", 1.0), (r"\bbugs?\b", 1.5), (r"\bcrash(es|ing)?\b", 1.5),
        (r"\bfix\b", 1.5), (r"\bmemory\s+leak\b", 2.5), (r"\bsegfault\b", 2.0),
        (r"\binvestigate\b", 1.5), (r"\bwhy\b", 1.0), (r"\b(5\d\d|4\d\d)\s+errors?\b", 1.5),
        (r"\bexceptions?\b", 1.0), (r"\bregression\b", 1.5),
    ]),
    "code_generation": (0.65, [
        (r"\bimplement\b", 2.0), (r"\bwrite\s+(a\s+|the\s+|some\s+)?(code|function|class|script|module|test)s?\b", 2.5),
        (r"\bgenerate\s+(a\s+)?(patch|code|function)\b", 2.5), (r"\brefactor\b", 2.0), (r"\badd\s+(a\s+)?(feature|endpoint|method)\b", 2.0),
        (r"\bport\b.*\bto\b", 1.0), (r"\bunit\s+tests?\b", 1.0),
    ]),
    "planning": (0.60, [
        (r"\bplan\b", 2.0), (r"\broadmap\b", 2.0), (r"\bbreak\s+(it\s+|this\s+)?down\b", 2.0), (r"\bmulti[- ]step\b", 1.0),
        (r"\bmilestones?\b", 1.5), (r"\bprioriti[sz]e\b", 1.5), (r"\bstrategy\b", 1.0),
    ]),
    "code_explanation": (0.40, [
        (r"\bexplain\b", 2.0), (r"\bwhat\s+(does|do)\b.*\bdo\b", 2.0), (r"\bwalk\s+me\s+through\b", 2.0),
        (r"\bhow\s+does\b.*\bwork\b", 2.0), (r"\bexplanation\b", 1.5), (r"\bunderstand\b", 1.0),
    ]),
    "log_analysis": (0.35, [
        (r"\blogs?\b", 1.0), (r"\blog\s+analysis\b", 2.5), (r"\bstack\s*trace\b", 1.5), (r"\btraceback\b", 1.5),
        (r"\berror\s+(rate|count|messages?)\b", 1.5),
    ]),
    "summarization": (0.25, [
        (r"\bsummari[sz]e\b", 2.5), (r"\bsummary\b", 2.0), (r"\btl;?dr\b", 2.5), (r"\brecap\b", 1.5), (r"\bgist\b", 1.5),
    ]),
    "classification": (0.25, [
        (r"\bclassify\b", 2.5), (r"\bcategori[sz]e\b", 2.5), (r"\blabel\b", 1.5), (r"\btag\s+(each|these|the)\b", 1.5),
        (r"\bsentiment\b", 1.5),
    ]),
    "documentation": (0.20, [
        (r"\bdocument\b", 1.5), (r"\bdocstrings?\b", 2.5), (r"\breadme\b", 2.0), (r"\bwrite\s+(the\s+)?docs\b", 2.5),
        (r"\bcomments?\s+(for|to)\b", 1.0), (r"\bchangelog\b", 2.0),
    ]),
    "retrieval": (0.20, [
        (r"\bfind\b", 1.5), (r"\blocate\b", 2.0), (r"\bsearch\b", 1.5), (r"\bwhere\s+is\b", 1.5), (r"\blook\s+up\b", 1.5),
    ]),
    "data_extraction": (0.20, [
        (r"\bextract\b", 2.5), (r"\bconvert\s+(\w+\s+)?to\s+(json|csv|yaml)\b", 2.5), (r"\bstructured\b", 1.0),
        (r"\bpull\s+out\b", 1.5), (r"\bas\s+json\b", 1.5),
    ]),
}

# Backwards-compatible view for callers that only want (keywords, weight).
CATEGORY_KEYWORDS: Dict[str, Tuple[List[str], float]] = {
    cat: ([kw for kw, _ in rules], base) for cat, (base, rules) in CATEGORY_RULES.items()
}

# Declared task_type aliases → canonical categories.
TASK_TYPE_ALIASES: Dict[str, str] = {
    "coding": "code_generation", "code": "code_generation", "generation": "code_generation",
    "debugging": "code_debugging", "debug": "code_debugging",
    "security": "security_review", "design": "architecture",
    "summary": "summarization", "logs": "log_analysis", "extraction": "data_extraction",
    "docs": "documentation", "search": "retrieval", "reasoning": "general_reasoning",
    "explanation": "code_explanation", "explain": "code_explanation",
}

CODE_HINTS = re.compile(
    r"```|\bdef\s|\bclass\s|\bfunction\b|\bimport\s|\btraceback\b|\.(py|js|ts|go|rs|java)\b|\bstack\s*trace\b"
)

# Complexity modifiers. Each is bounded so no single signal can flip a
# summarization task into frontier territory on its own.
HARD_CONSTRAINTS = re.compile(
    r"\b(production|concurren(t|cy)|thread[- ]safe|scal(e|able|ability)|performance|latency|"
    r"distributed|migrat(e|ion)|backwards?[- ]compatib(le|ility)|zero[- ]downtime|consisten(t|cy)|idempoten(t|cy))\b"
)
SIMPLICITY_CUES = re.compile(r"\b(just|quick(ly)?|simple|briefly|one[- ]line(r)?|short)\b")
REASONING_CUES = re.compile(
    r"\b(why|trade[- ]?offs?|compare|pros\s+and\s+cons|prove|justify|explain\s+how|root\s+cause|evaluate|"
    r"which\s+is\s+better|reason\s+about)\b"
)
STEP_MARKERS = re.compile(r"(?m)^\s*(\d+[.)]|[-*])\s+\S")

AMBIGUITY_THRESHOLD = 0.6


def _clamp(x: float) -> float:
    return max(0.0, min(1.0, x))


class TaskAnalyzer:
    def analyze(self, envelope: TaskEnvelope) -> TaskFeatures:
        raw = envelope.task
        text = raw.lower()
        words = len(text.split())
        is_code = bool(CODE_HINTS.search(text))

        # 1) Tier-0 tool match takes priority — "prefer deterministic tools
        #    whenever possible" (section 5) — but only for command-shaped tasks.
        tool = self._match_tool(text, words)
        if tool:
            tool_name, category = tool
            return TaskFeatures(
                category=category,
                complexity=0.0,
                reasoning_depth=0.0,
                context_size=envelope.context_tokens,
                is_code=True,
                matched_tool=tool_name,
                classification_confidence=1.0,
                signals=[f"tool pattern matched: {tool_name}"],
            )

        # 2) Otherwise score against weighted category rules.
        category, base, cls_conf, signals = self._classify(text, envelope.task_type)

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
        )

    def _match_tool(self, text: str, words: int) -> Optional[Tuple[str, str]]:
        if words > TOOL_MAX_WORDS or TOOL_BLOCKERS.search(text):
            return None
        for pattern, tool_name, category in TOOL_PATTERNS:
            if re.search(pattern, text):
                return tool_name, category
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
