"""HTTP API layer — section 29 (Example MVP API), hardened for deployment.

This is the ONLY file in the project that needs FastAPI/pydantic. The
engine (analyzer/router/validator/context/tools/pipeline) has zero
dependency on this module and can be used as a library directly (see
demo.py / pipeline_demo.py).

Run:
    pip install -r requirements.txt
    export ALR_API_KEYS=your-key-here   # required in production, see below
    uvicorn alr.api:app --host 0.0.0.0 --port 8000

Endpoints:
    POST /route     — dry run: routing decision only, no execution
    POST /execute    — full pipeline: analyze -> route -> execute -> validate
                        -> escalate -> trace (policy-gated)
    GET  /metrics   — rollup metrics from the trace store (section 16)
    GET  /health     — liveness probe (process is up)
    GET  /ready      — readiness probe (dependencies reachable)

Deployment-readiness features in this file:
    - API key auth (alr/auth.py). Refuses to start without ALR_API_KEYS
      unless ALR_ALLOW_NO_AUTH=1 (local development only).
    - Per-key rate limiting (alr/rate_limit.py), applied after auth so made-up
      keys can't mint fresh buckets. Set REDIS_URL for more than one replica.
    - Optional daily spend cap per caller (ALR_DAILY_BUDGET_USD).
    - Workspace tools (git/grep/ls/tests) denied unless
      ALR_API_WORKSPACE_TOOLS=1.
    - Request body size cap, to stop someone sending a 500MB task string.
    - Policy engine (alr/policy.py) is enforced inside Pipeline itself, so
      it can't be bypassed by hitting /execute directly.
    - Structured JSON logging with trace_id on every request.
"""
from __future__ import annotations

import asyncio
import hashlib
import os
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from typing import Any, Dict, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field

from .analyzer import TaskAnalyzer
from .auth import build_fastapi_dependency, load_api_keys_from_env
from .evaluation import compute_evaluation_metrics
from .frontier_llm import FrontierAuthError, validate_frontier_auth
from .logging_config import configure_logging, get_logger
from .models import Privacy, Risk, TaskEnvelope
from .pipeline import Pipeline
from .policy import PolicyEngine
from .rate_limit import build_rate_limiter
from .registry import ModelRegistry
from .router import AdaptiveRouter
from .tools import WORKSPACE_TOOLS

configure_logging()
log = get_logger("api")

MAX_BODY_BYTES = int(os.environ.get("ALR_MAX_BODY_BYTES", 200_000))  # ~200KB
RATE_LIMIT_CAPACITY = int(os.environ.get("ALR_RATE_LIMIT_CAPACITY", 60))
RATE_LIMIT_REFILL_PER_S = float(os.environ.get("ALR_RATE_LIMIT_REFILL_PER_S", 1.0))
# 0 = no cap. Checked before each request, so concurrent requests can overshoot
# by what is already in flight; keep a hard limit on the Anthropic account too.
DAILY_BUDGET_USD = float(os.environ.get("ALR_DAILY_BUDGET_USD") or 0)
# LLM calls block a thread each; asyncio's default pool is only CPUs + 4.
MAX_CONCURRENT_CALLS = int(os.environ.get("ALR_MAX_CONCURRENT_CALLS", 32))
METRICS_FULL_MAX_ROWS = 10_000
PLACEHOLDER_KEY_PREFIXES = ("change-me", "dev-key", "and-another", "your-key")


def _flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


_pipeline: Optional[Pipeline] = None
_registry: Optional[ModelRegistry] = None
_analyzer: Optional[TaskAnalyzer] = None
_router: Optional[AdaptiveRouter] = None
# Redis-backed if REDIS_URL is set and reachable (required once you run more
# than one replica), else falls back to per-process in-memory — see
# alr/rate_limit.py and the README's Autoscaling section.
_rate_limiter = build_rate_limiter(capacity=RATE_LIMIT_CAPACITY, refill_per_second=RATE_LIMIT_REFILL_PER_S)


@asynccontextmanager
async def lifespan(app: FastAPI):
    global _pipeline, _registry, _analyzer, _router
    log.info("starting up")

    api_keys = load_api_keys_from_env()
    if not api_keys:
        if not _flag("ALR_ALLOW_NO_AUTH"):
            raise RuntimeError(
                "ALR_API_KEYS is not set. Set it (e.g. `openssl rand -hex 32`), or set "
                "ALR_ALLOW_NO_AUTH=1 to run without auth on your own machine."
            )
        log.warning("ALR_ALLOW_NO_AUTH=1: auth is DISABLED. Never expose this beyond localhost.")
    if any(key.startswith(PLACEHOLDER_KEY_PREFIXES) for key in api_keys):
        raise RuntimeError("ALR_API_KEYS still contains a placeholder key. Generate one: `openssl rand -hex 32`.")

    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=MAX_CONCURRENT_CALLS))

    if type(_rate_limiter).__name__ != "RedisRateLimiter":
        log.warning(
            "REDIS_URL not set/reachable — rate limiting is per-process in-memory. "
            "Fine for one replica; set REDIS_URL before running more than one "
            "(see README Autoscaling section) or per-key limits become "
            "capacity x replica_count."
        )
    if not os.environ.get("DATABASE_URL"):
        log.warning(
            "DATABASE_URL not set — using SQLite trace store (single-writer, "
            "single-file). Set DATABASE_URL to a Postgres DSN before running "
            "more than one replica."
        )

    _registry = ModelRegistry()

    try:
        validate_frontier_auth(_registry)
    except FrontierAuthError as e:
        log.error(f"refusing to start: {e}")
        raise

    _analyzer = TaskAnalyzer()
    _router = AdaptiveRouter(_registry)
    denied_tools = () if _flag("ALR_API_WORKSPACE_TOOLS") else WORKSPACE_TOOLS
    _pipeline = Pipeline(policy_engine=PolicyEngine(denied_tools=denied_tools))

    yield

    log.info("shutting down")
    _pipeline.trace_store.close()


app = FastAPI(title="Adaptive LLM Router", version="0.3.0", lifespan=lifespan)
authenticate = build_fastapi_dependency()


def require_api_key(
    request: Request, x_api_key: Optional[str] = Header(default=None), caller_id: str = Depends(authenticate)
) -> str:
    """Authenticate, then rate limit. Sync on purpose: FastAPI runs it in a
    worker thread, so the Redis round trip can't stall the event loop. Keys
    are hashed so raw credentials never reach Redis."""
    if load_api_keys_from_env():
        bucket = hashlib.sha256((x_api_key or "").encode("utf-8", "surrogateescape")).hexdigest()
    else:
        bucket = request.client.host if request.client else "unknown"
    if not _rate_limiter.allow(bucket):
        raise HTTPException(status_code=429, detail="Rate limit exceeded")
    return caller_id


def check_budget(caller_id: str = Depends(require_api_key)) -> str:
    if DAILY_BUDGET_USD > 0:
        midnight_utc = time.time() // 86_400 * 86_400
        try:
            spent = _pipeline.trace_store.spend_since(caller_id, midnight_utc)
        except Exception as e:  # noqa: BLE001 - a cap that can't be checked is not a cap
            log.error(f"budget check failed: {e}")
            raise HTTPException(status_code=503, detail="Usage tracking unavailable, try again shortly") from e
        if spent >= DAILY_BUDGET_USD:
            raise HTTPException(status_code=429, detail="Daily budget reached, resets at 00:00 UTC")
    return caller_id


@app.middleware("http")
async def request_guardrails(request: Request, call_next):
    """Body size cap + request logging, applied once at the edge."""
    content_length = request.headers.get("content-length")
    if "transfer-encoding" in request.headers:
        # A chunked body has no declared size, so the cap couldn't apply.
        return JSONResponse(status_code=411, content={"detail": "Content-Length required"})
    if content_length and (not content_length.isdigit() or int(content_length) > MAX_BODY_BYTES):
        return JSONResponse(status_code=413, content={"detail": "Request body too large"})

    start = time.time()
    response = await call_next(request)
    duration_ms = int((time.time() - start) * 1000)
    log.info(f"{request.method} {request.url.path} -> {response.status_code} ({duration_ms}ms)")
    return response


class TaskRequest(BaseModel):
    task: str = Field(..., max_length=50_000)
    task_type: Optional[str] = None
    risk: Risk = Risk.LOW
    context_tokens: int = Field(default=0, ge=0, le=10_000_000)
    privacy: Privacy = Privacy.PUBLIC
    latency_budget_ms: Optional[int] = Field(default=None, ge=100, le=600_000)
    payload: Dict[str, Any] = Field(default_factory=dict)


def _to_envelope(req: TaskRequest, caller_id: str = "anonymous") -> TaskEnvelope:
    return TaskEnvelope(
        task=req.task, task_type=req.task_type, risk=req.risk, context_tokens=req.context_tokens,
        privacy=req.privacy, latency_budget_ms=req.latency_budget_ms,
        payload=req.payload, caller_id=caller_id,
    )


@app.post("/route")
def route(req: TaskRequest, caller_id: str = Depends(require_api_key)) -> Dict[str, Any]:
    """Dry run — section 29 example. Returns the decision without executing."""
    envelope = _to_envelope(req, caller_id)
    features = _analyzer.analyze(envelope)
    decision = _router.route(envelope, features)
    return {
        "trace_id": decision.trace_id, "route": decision.route.value, "model": decision.model,
        "reason": decision.reason, "confidence": decision.confidence,
        "category": features.category, "complexity": features.complexity,
        "classification_confidence": features.classification_confidence,
        "reasoning_depth": features.reasoning_depth,
    }


@app.post("/execute")
async def execute(req: TaskRequest, caller_id: str = Depends(check_budget)) -> Dict[str, Any]:
    """Full pipeline: policy check + route + execute + validate + escalate + trace.
    Runs async so a slow local/frontier call doesn't block other requests.
    Each request is attributed to the caller's identity (from ALR_API_KEYS'
    optional `key:identity` labels — see alr/auth.py) in the trace store,
    so usage can be broken down per caller via GET /metrics/full.
    """
    envelope = _to_envelope(req, caller_id)
    try:
        result = await _pipeline.run_async(envelope)
    except Exception as e:  # noqa: BLE001 — never leak internals to the client
        log.error(f"unhandled pipeline error: {e}", extra={"trace_id": envelope.trace_id})
        raise HTTPException(status_code=500, detail="Internal error processing task") from e

    return {
        "trace_id": result.trace_id, "route": result.route.value, "model": result.model,
        "output": result.output, "confidence": result.confidence, "success": result.success,
        "escalated": result.escalated, "escalation_reason": result.escalation_reason,
        "latency_ms": result.latency_ms, "cost": result.cost,
        "baseline_cost": result.baseline_cost, "cost_saved": result.cost_saved,
        "cost_saved_pct": result.cost_saved_pct, "tokens_saved": result.tokens_saved,
        "tokens_saved_pct": result.tokens_saved_pct, "caller_id": caller_id,
        "validation_reasons": result.validation_reasons, "truncated": result.truncated,
    }


@app.get("/metrics")
def metrics(_key: str = Depends(require_api_key)) -> Dict[str, Any]:
    """Cheap rollup metrics — section 16 (enterprise dashboard numbers)."""
    return _pipeline.trace_store.summary_metrics()


@app.get("/metrics/full")
def metrics_full(_key: str = Depends(require_api_key)) -> Dict[str, Any]:
    """Full evaluation metric set — sections 16, 17, and 18: quality,
    economics, performance (P50/P95 latency), routing correctness
    (false-local / false-frontier rate proxies), context compression
    ratio, and quality-per-dollar/-second. See alr/evaluation.py for the
    definitions and caveats on each proxy metric. Covers the newest
    METRICS_FULL_MAX_ROWS traces.
    """
    rows = _pipeline.trace_store.all_rows(limit=METRICS_FULL_MAX_ROWS)
    return compute_evaluation_metrics(rows, registry=_pipeline.registry).to_dict()


@app.get("/health")
def health() -> Dict[str, str]:
    """Liveness only — does not check dependencies. Unauthenticated on
    purpose: load balancers/orchestrators hit this without a key.
    Includes the container hostname so you can confirm a load balancer
    is actually distributing traffic across replicas rather than pinning
    to one (see README Autoscaling section)."""
    import socket

    return {"status": "ok", "instance": socket.gethostname()}


@app.get("/ready")
def ready() -> JSONResponse:
    """Readiness — actually checks the trace store is reachable, so an
    orchestrator can stop routing traffic here if the DB is down."""
    try:
        _pipeline.trace_store.ping()
        return JSONResponse(status_code=200, content={"status": "ready"})
    except Exception as e:  # noqa: BLE001
        log.error(f"not ready: {e}")  # unauthenticated endpoint: keep details in the log
        return JSONResponse(status_code=503, content={"status": "not ready"})
