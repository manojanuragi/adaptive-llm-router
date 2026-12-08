"""Core data structures shared across the router pipeline.

Deliberately built on stdlib `dataclasses` rather than pydantic so the
engine has zero third-party dependencies. The FastAPI layer (alr/api.py)
wraps these in pydantic models at the HTTP boundary only.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from time import time
from typing import Any, Dict, List, Optional
import uuid


class Privacy(str, Enum):
    PUBLIC = "public"
    PRIVATE = "private"
    RESTRICTED = "restricted"  # hard constraint: never leaves local infra


class Risk(str, Enum):
    LOW = "low"
    MEDIUM = "medium"
    HIGH = "high"


class RouteTier(str, Enum):
    TOOL = "tool"
    LOCAL = "local"
    CHEAP = "cheap"  # low-cost cloud model, tried before the frontier one
    FRONTIER = "frontier"


@dataclass
class TaskEnvelope:
    """Input to the router. Mirrors section 6 of the design doc."""

    task: str
    task_type: Optional[str] = None
    risk: Risk = Risk.LOW
    context_tokens: int = 0
    privacy: Privacy = Privacy.PUBLIC
    # Optional cap on total time for run_async(); None = server default
    # (ALR_REQUEST_TIMEOUT_S). It can shorten that limit, never extend it.
    latency_budget_ms: Optional[int] = None
    payload: Dict[str, Any] = field(default_factory=dict)
    available_models: Optional[List[str]] = None
    trace_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    # Per-caller identity for usage tracking (alr/auth.py resolves this
    # from ALR_API_KEYS' optional `key:identity` labels) — never the raw
    # API key itself. "anonymous" when auth is off or unset.
    caller_id: str = "anonymous"


@dataclass
class TaskFeatures:
    """Output of the Task Analyzer. Section 8 of the design doc."""

    category: str
    complexity: float          # 0..1
    reasoning_depth: float     # 0..1
    context_size: int
    is_code: bool
    matched_tool: Optional[str] = None
    # Arguments read from the request text; the caller's payload wins.
    tool_args: Dict[str, Any] = field(default_factory=dict)
    # How sure the analyzer is about `category` (0..1): 1.0 for tool
    # matches and declared task types, lower when categories compete.
    classification_confidence: float = 1.0
    # Human-readable evidence behind category/complexity, surfaced in
    # RouteDecision.reason so routing stays explainable.
    signals: List[str] = field(default_factory=list)
    # Learned classifier's verdict (alr/classifier.py): skip the local model.
    predicted_hard: bool = False


@dataclass
class RouteDecision:
    trace_id: str
    route: RouteTier
    model: str
    reason: List[str]
    confidence: float
    estimated_cost: float = 0.0
    alternatives: List[str] = field(default_factory=list)
    tool_args: Dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    trace_id: str
    route: RouteTier
    model: str
    output: Any
    confidence: float
    success: bool
    escalated: bool = False
    escalation_reason: Optional[str] = None
    latency_ms: int = 0
    cost: float = 0.0
    started_at: float = field(default_factory=time)
    input_tokens: int = 0
    output_tokens: int = 0
    context_tokens_before: Optional[int] = None
    context_tokens_after: Optional[int] = None
    # Savings tracking (see Pipeline._compute_savings): what the registry's
    # frontier model would have cost for this same response, and how much
    # of that was actually avoided. A proxy, not measured ground truth —
    # see the README's Honest limitations.
    baseline_cost: float = 0.0
    cost_saved: float = 0.0
    cost_saved_pct: float = 0.0
    tokens_saved: int = 0
    tokens_saved_pct: float = 0.0
    # Validator evidence for a Tier-1 result (kept even when it stayed
    # local, so "why did/didn't this escalate?" is always answerable).
    validation_reasons: List[str] = field(default_factory=list)
    # The model stopped at its output token limit; `output` is incomplete.
    truncated: bool = False
