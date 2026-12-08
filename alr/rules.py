"""Keyword tables shared by the analyzer and the learned classifier."""
from __future__ import annotations

import re
from typing import Dict, List, Tuple

# Loose Tier-0 patterns (section 5, Tier 0), tried after the exact rules in
# alr/commands.py.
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
    r"write|draft|summari[sz]e|review|fix|difference|"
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
