"""Context Manager / Context Firewall — sections 12 and 23.

`for_frontier()` decides what the frontier model sees. Documents, code and
short logs are sent in full: the model can't answer about text it never
received. Only long, log-shaped text is reduced, to its head, tail, and the
error lines with their surroundings. Callers can force full text with
payload["context_mode"] = "full".

Phase-1 MVP: deterministic truncation + regex extraction of obviously
important lines (errors, exceptions, tracebacks). Swap the `summarize`
step for a real Tier-1 local-LLM call once you're comfortable with the
extra hop's cost/latency — the interface (raw text in, Evidence out)
doesn't change.

`request_more_evidence` implements the progressive-disclosure loop from
section 23: the frontier model can ask for a specific raw slice back.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List

ERROR_PATTERNS = [
    r".*\bError\b.*",
    r".*\bException\b.*",
    r".*\bTraceback\b.*",
    r".*\btimeout\b.*",
    r".*\bfailed\b.*",
    r".*\brefused\b.*",
]

MAX_RAW_CHARS_KEPT = 4000  # raw text is still stored, just not sent to the frontier


LOG_LINE = re.compile(
    r"^\s*(\[?\d{4}[-/]\d\d[-/]\d\d|\[?\d\d:\d\d:\d\d|[A-Z][a-z]{2}\s+\d+\s\d\d:|"
    r"\[?(TRACE|DEBUG|INFO|WARN(ING)?|ERROR|FATAL|CRITICAL)\b)"
)
ERROR_LINE = re.compile(r"error|exception|traceback|timed?\s?-?out|fail|refused|fatal|critical|panic|denied|warn", re.I)
LOG_MIN_LINES = 200        # shorter logs are sent whole
LOG_HEAD_TAIL = 20
LOG_AROUND_ERROR = 2
LOG_MAX_EXCERPT = 300
MAX_FULL_CHARS = 400_000   # ~100k tokens; beyond this keep both ends


def looks_like_log(lines: List[str]) -> bool:
    filled = [ln for ln in lines if ln.strip()]
    return len(filled) >= LOG_MIN_LINES and sum(bool(LOG_LINE.match(ln)) for ln in filled) >= 0.5 * len(filled)


def keep_ends(text: str, max_chars: int) -> str:
    if len(text) <= max_chars:
        return text
    half = max_chars // 2
    return f"{text[:half]}\n...[{len(text) - 2 * half} characters omitted]...\n{text[len(text) - half:]}"


@dataclass
class Evidence:
    summary: Dict[str, object]
    raw_reference_id: str
    raw_store: Dict[str, str] = field(default_factory=dict)  # in-memory for MVP; swap for a real store

    def request_more_evidence(self, query: str) -> str:
        """Progressive disclosure — section 23.

        MVP: return the raw text if it contains the query term, else a
        capped slice around the first match. Swap for real retrieval
        (grep / vector search over the raw store) as the raw corpus grows.
        """
        raw = self.raw_store.get(self.raw_reference_id, "")
        idx = raw.lower().find(query.lower())
        if idx == -1:
            return "No matching raw evidence found for that query."
        start = max(0, idx - 200)
        end = min(len(raw), idx + 200)
        return raw[start:end]


class ContextManager:
    def for_frontier(self, raw_text: str, mode: str = "auto") -> str:
        lines = raw_text.splitlines()
        if mode == "full" or not looks_like_log(lines):
            return keep_ends(raw_text, MAX_FULL_CHARS)

        keep = set(range(LOG_HEAD_TAIL)) | set(range(len(lines) - LOG_HEAD_TAIL, len(lines)))
        errors = [i for i, ln in enumerate(lines) if ERROR_LINE.search(ln)]
        for i in errors:
            if len(keep) >= LOG_MAX_EXCERPT:
                break
            keep.update(range(max(0, i - LOG_AROUND_ERROR), min(len(lines), i + LOG_AROUND_ERROR + 1)))

        out = [f"[Log excerpt: {len(keep)} of {len(lines)} lines; {len(errors)} lines look like errors or "
               "warnings. Omitted lines are marked; say so if the answer depends on them.]"]
        prev = -1
        for i in sorted(keep):
            if i > prev + 1:
                out.append(f"...[{i - prev - 1} lines omitted]...")
            out.append(lines[i])
            prev = i
        return keep_ends("\n".join(out), MAX_FULL_CHARS)

    def compress(self, raw_text: str, reference_id: str) -> Evidence:
        lines = raw_text.splitlines()
        error_lines: List[str] = [
            ln for ln in lines if any(re.match(p, ln, re.IGNORECASE) for p in ERROR_PATTERNS)
        ]

        summary = {
            "total_lines": len(lines),
            "error_line_count": len(error_lines),
            "sample_errors": error_lines[:10],
            "raw_reference_id": reference_id,
            "note": "Raw evidence available on demand via request_more_evidence().",
        }

        evidence = Evidence(summary=summary, raw_reference_id=reference_id)
        evidence.raw_store[reference_id] = raw_text[: max(MAX_RAW_CHARS_KEPT, len(raw_text))]
        return evidence
