"""Tier 1 — local LLM connector. Section 5 (Tier 1) of the design doc.

Talks to an Ollama server over plain urllib so this module has zero
third-party dependencies (works even before you `pip install` anything).
If the local server is unreachable, calls fail closed with
LocalLLMUnavailable so the pipeline can escalate to frontier instead of
crashing — see the "local inference too slow / unavailable" failure mode
in section 22.
"""
from __future__ import annotations

import http.client
import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, Optional

from .registry import ModelSpec


class LocalLLMUnavailable(Exception):
    """Raised when the local inference server can't be reached."""


class LocalDeadlineExceeded(LocalLLMUnavailable):
    """The request's time budget ran out; says nothing about server health."""


@dataclass
class LocalLLMResponse:
    text: str
    raw: Dict[str, Any]
    self_reported_confidence: Optional[float] = None
    input_tokens: int = 0
    output_tokens: int = 0
    # True when the server stopped at its token limit (Ollama
    # done_reason == "length") rather than finishing the answer.
    truncated: bool = False


def call_local_llm(spec: ModelSpec, prompt: str, timeout_s: float = 45.0) -> LocalLLMResponse:
    """Call an Ollama-compatible /api/generate endpoint.

    Ask the model to end its answer with a confidence line so the
    Validator (section 10) has a signal to work with even before you wire
    up real calibration/self-consistency checks.
    """
    if not spec.endpoint:
        raise LocalLLMUnavailable(f"Model spec '{spec.name}' has no endpoint configured")

    system_suffix = (
        "\n\nAfter your answer, add one last line with the word CONFIDENCE:, followed "
        "by a number from 0 to 1 saying how confident you are that the answer is correct."
    )
    url = f"{spec.endpoint.rstrip('/')}/api/generate"
    body = json.dumps({
        "model": spec.model_name,
        "prompt": prompt + system_suffix,
        "stream": False,
        # Ollama's default window is small and it drops overflowing input
        # silently, so always ask for the size the router planned around.
        "options": {"num_ctx": spec.context_window},
    }).encode("utf-8")

    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except (OSError, http.client.HTTPException, ValueError) as e:  # URLError/timeouts are OSErrors
        raise LocalLLMUnavailable(f"Could not reach local LLM at {url}: {e}") from e

    raw_text = data.get("response", "")
    confidence = _extract_confidence(raw_text)
    # The CONFIDENCE line is a signal for the Validator, not part of the
    # answer — keep it out of what callers see.
    text = strip_confidence_line(raw_text)
    # Ollama reports these when stream=False: prompt_eval_count = input
    # tokens, eval_count = output tokens. Best-effort — 0 if the server
    # doesn't report them (e.g. a non-Ollama /api/generate-compatible backend).
    return LocalLLMResponse(
        text=text,
        raw=data,
        self_reported_confidence=confidence,
        input_tokens=int(data.get("prompt_eval_count", 0) or 0),
        output_tokens=int(data.get("eval_count", 0) or 0),
        truncated=data.get("done_reason") == "length",
    )


_CONFIDENCE_RE = re.compile(r"\**CONFIDENCE\**:?\**\s*:?\s*([01](?:\.\d+)?)(?![\w.]*\w)")
# A copied placeholder ("CONFIDENCE: 0.NN") is not a number: drop it from the
# answer, but don't read it as zero confidence.
_PLACEHOLDER_RE = re.compile(r"\**CONFIDENCE\**:?\**\s*:?\s*[01]\.[NX]+\b\.?")


def strip_confidence_line(text: str) -> str:
    return _PLACEHOLDER_RE.sub("", _CONFIDENCE_RE.sub("", text)).rstrip()


def _extract_confidence(text: str) -> Optional[float]:
    matches = _CONFIDENCE_RE.findall(text)
    m = matches[-1] if matches else None
    if m:
        try:
            return max(0.0, min(1.0, float(m)))
        except ValueError:
            return None
    return None


# --- Async wrapper -----------------------------------------------------
# Runs the sync urllib call in a worker thread so it doesn't block the
# event loop under FastAPI/uvicorn, wrapped with retry + circuit breaker
# so one flaky call doesn't hang a request for the full timeout and one
# dead Ollama instance doesn't degrade every concurrent request.
import asyncio  # noqa: E402

from .retry import CircuitBreaker, CircuitOpenError, retry_async  # noqa: E402

local_llm_breaker = CircuitBreaker(failure_threshold=5, reset_after_s=30.0)


async def call_local_llm_async(
    spec: ModelSpec, prompt: str, timeout_s: float = 45.0, max_attempts: int = 2,
    deadline: Optional[float] = None,
) -> LocalLLMResponse:
    """`deadline` (time.monotonic()) bounds all attempts together."""
    async def attempt():
        remaining = timeout_s if deadline is None else min(timeout_s, deadline - time.monotonic())
        if remaining <= 0:
            raise LocalDeadlineExceeded("no time left for the local model")
        return await asyncio.to_thread(call_local_llm, spec, prompt, remaining)

    try:
        return await retry_async(
            attempt,
            retryable_exceptions=(LocalLLMUnavailable,),
            permanent_exceptions=(LocalDeadlineExceeded,),
            max_attempts=max_attempts,
            base_delay_s=0.5,
            breaker=local_llm_breaker,
        )
    except CircuitOpenError as e:
        # Same outcome for callers as an unreachable server: fail over.
        raise LocalLLMUnavailable(f"local model circuit breaker is open: {e}") from e
