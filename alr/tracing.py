"""Observability — section 16. SQLite for the MVP (swap for Postgres later,
same schema). Every routing decision + outcome is recorded so section 24
(router memory) and section 39-1 (routing dataset as the real moat) have
something to learn from.
"""
from __future__ import annotations

import json
import sqlite3
import time
from contextlib import contextmanager
from dataclasses import asdict
from typing import Iterator, Optional

from .models import ExecutionResult, RouteDecision

DEFAULT_DB_PATH = "alr_traces.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS traces (
    trace_id TEXT PRIMARY KEY,
    task_type TEXT,
    complexity REAL,
    risk TEXT,
    selected_route TEXT,
    selected_model TEXT,
    alternatives TEXT,
    estimated_cost REAL,
    actual_cost REAL,
    estimated_quality REAL,
    confidence REAL,
    success INTEGER,
    escalated INTEGER,
    escalation_reason TEXT,
    latency_ms INTEGER,
    input_tokens INTEGER,
    output_tokens INTEGER,
    context_tokens_before INTEGER,
    context_tokens_after INTEGER,
    created_at REAL
);
"""

# Columns added after the original v1 schema. Kept as an explicit list
# (name, SQL type) so both backends can migrate an existing v1 database
# in place with ALTER TABLE ... ADD COLUMN instead of requiring a fresh
# file/database — evaluation.py (section 16/17/18 metrics) needs these.
_V2_COLUMNS = [
    ("estimated_quality", "REAL"),
    ("input_tokens", "INTEGER"),
    ("output_tokens", "INTEGER"),
    ("context_tokens_before", "INTEGER"),
    ("context_tokens_after", "INTEGER"),
]

# v3: per-response token/cost savings tracking (Pipeline._compute_savings).
_V3_COLUMNS = [
    ("baseline_cost", "REAL"),
    ("cost_saved", "REAL"),
    ("cost_saved_pct", "REAL"),
    ("tokens_saved", "INTEGER"),
    ("tokens_saved_pct", "REAL"),
]

# v4: per-caller identity (alr/auth.py's ALR_API_KEYS `key:identity`
# labels — never the raw API key) for per-caller usage tracking.
_V4_COLUMNS = [
    ("caller_id", "TEXT"),
]


def _per_caller_usage(rows: list) -> dict:
    """{caller_id: {"requests": N, "cost": total, "cost_saved": total}} —
    used by alr/evaluation.py; the stores aggregate in SQL. Rows from
    before the v4 caller_id column (or an unlabeled ALR_API_KEYS entry)
    fall under "anonymous", matching record()'s own default.
    """
    usage: dict = {}
    for r in rows:
        caller = r.get("caller_id") or "anonymous"
        bucket = usage.setdefault(caller, {"requests": 0, "cost": 0.0, "cost_saved": 0.0})
        bucket["requests"] += 1
        bucket["cost"] += r.get("actual_cost") or 0.0
        bucket["cost_saved"] += r.get("cost_saved") or 0.0
    for bucket in usage.values():
        bucket["cost"] = round(bucket["cost"], 6)
        bucket["cost_saved"] = round(bucket["cost_saved"], 6)
    return usage


# /metrics and the per-caller daily budget filter on these.
_INDEXES = [
    "CREATE INDEX IF NOT EXISTS traces_created_at ON traces (created_at)",
    "CREATE INDEX IF NOT EXISTS traces_caller_created ON traces (caller_id, created_at)",
]

_SUMMARY_SQL = """
SELECT COUNT(*) AS total,
    SUM(CASE WHEN selected_route = 'frontier' THEN 1 ELSE 0 END) AS frontier,
    SUM(CASE WHEN selected_route = 'cheap' THEN 1 ELSE 0 END) AS cheap,
    SUM(CASE WHEN selected_route = 'local' THEN 1 ELSE 0 END) AS local,
    SUM(CASE WHEN selected_route = 'tool' THEN 1 ELSE 0 END) AS tool,
    SUM(CASE WHEN escalated <> 0 THEN 1 ELSE 0 END) AS escalated,
    SUM(CASE WHEN success <> 0 THEN 1 ELSE 0 END) AS successes,
    COALESCE(SUM(actual_cost), 0) AS cost,
    COALESCE(SUM(baseline_cost), 0) AS baseline,
    COALESCE(SUM(cost_saved), 0) AS saved,
    COALESCE(SUM(tokens_saved), 0) AS tokens_saved
FROM traces
"""

_BY_CALLER_SQL = """
SELECT COALESCE(NULLIF(caller_id, ''), 'anonymous') AS caller, COUNT(*) AS requests,
    COALESCE(SUM(actual_cost), 0) AS cost, COALESCE(SUM(cost_saved), 0) AS saved
FROM traces GROUP BY 1
"""


class _TraceQueries:
    """Read side shared by both backends; they only supply `_query`. `?` is
    the placeholder here (PostgresTraceStore translates it)."""

    def _query(self, sql: str, params: tuple = ()) -> list:
        raise NotImplementedError

    def ping(self) -> None:
        """Cheap reachability check for /ready; raises if the store is down."""
        self._query("SELECT 1 AS ok")

    def all_rows(self, limit: Optional[int] = None) -> list:
        """Trace rows as dicts, oldest first; `limit` keeps the newest N."""
        if limit is None:
            return self._query("SELECT * FROM traces ORDER BY created_at")
        return self._query("SELECT * FROM traces ORDER BY created_at DESC LIMIT ?", (limit,))[::-1]

    def spend_since(self, caller_id: str, since: float) -> float:
        rows = self._query(
            "SELECT COALESCE(SUM(actual_cost), 0) AS cost FROM traces WHERE caller_id = ? AND created_at >= ?",
            (caller_id, since),
        )
        return float(rows[0]["cost"])

    def summary_metrics(self) -> dict:
        """Cheap rollup, aggregated in SQL. For the full metric set see
        alr.evaluation.compute_evaluation_metrics (GET /metrics/full)."""
        r = self._query(_SUMMARY_SQL)[0]
        total = r["total"]
        if not total:
            return {"total_requests": 0}
        return {
            "total_requests": total,
            "frontier_requests": int(r["frontier"]),
            "cheap_requests": int(r["cheap"]),
            "local_requests": int(r["local"]),
            "tool_requests": int(r["tool"]),
            "escalation_rate": round(int(r["escalated"]) / total, 3),
            "task_success_rate": round(int(r["successes"]) / total, 3),
            "total_cost": round(r["cost"], 4),
            "cost_per_successful_task": round(r["cost"] / int(r["successes"]), 6) if r["successes"] else None,
            "total_baseline_cost": round(r["baseline"], 4),
            "total_cost_saved": round(r["saved"], 4),
            "cost_saved_pct": round(r["saved"] / r["baseline"] * 100, 2) if r["baseline"] else 0.0,
            "total_tokens_saved": int(r["tokens_saved"]),
            "usage_by_caller": {
                c["caller"]: {
                    "requests": c["requests"], "cost": round(c["cost"], 6), "cost_saved": round(c["saved"], 6),
                }
                for c in self._query(_BY_CALLER_SQL)
            },
        }


class TraceStore(_TraceQueries):
    """SQLite-backed trace store, WAL-mode for better read/write
    concurrency under a single-process API server. For multi-replica
    deployments, set DATABASE_URL to a Postgres DSN and use
    PostgresTraceStore instead (see bottom of this file) — same schema,
    swapped backend, verified against a live postgres:16-alpine instance
    including a concurrent-startup race (see PostgresTraceStore's
    docstring below and the README's Autoscaling section).
    """

    def __init__(self, db_path: str = DEFAULT_DB_PATH):
        self.db_path = db_path
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute(SCHEMA)
            existing_cols = {row[1] for row in conn.execute("PRAGMA table_info(traces)").fetchall()}
            for name, sql_type in _V2_COLUMNS + _V3_COLUMNS + _V4_COLUMNS:
                if name not in existing_cols:
                    conn.execute(f"ALTER TABLE traces ADD COLUMN {name} {sql_type}")
            for sql in _INDEXES:
                conn.execute(sql)

    @contextmanager
    def _conn(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(self.db_path, timeout=5.0)
        conn.execute("PRAGMA busy_timeout=5000;")
        try:
            yield conn
            conn.commit()
        finally:
            conn.close()

    def record(
        self,
        decision: RouteDecision,
        result: ExecutionResult,
        task_type: Optional[str] = None,
        risk: Optional[str] = None,
        complexity: Optional[float] = None,
        caller_id: Optional[str] = None,
    ) -> None:
        with self._conn() as conn:
            conn.execute(
                """INSERT OR REPLACE INTO traces
                (trace_id, task_type, complexity, risk, selected_route, selected_model,
                 alternatives, estimated_cost, actual_cost, estimated_quality, confidence,
                 success, escalated, escalation_reason, latency_ms, input_tokens,
                 output_tokens, context_tokens_before, context_tokens_after,
                 baseline_cost, cost_saved, cost_saved_pct, tokens_saved, tokens_saved_pct,
                 caller_id, created_at)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (
                    decision.trace_id,
                    task_type,
                    complexity,
                    risk,
                    decision.route.value,
                    decision.model,
                    json.dumps(decision.alternatives),
                    decision.estimated_cost,
                    result.cost,
                    decision.confidence,
                    result.confidence,
                    int(result.success),
                    int(result.escalated),
                    result.escalation_reason,
                    result.latency_ms,
                    result.input_tokens,
                    result.output_tokens,
                    result.context_tokens_before,
                    result.context_tokens_after,
                    result.baseline_cost,
                    result.cost_saved,
                    result.cost_saved_pct,
                    result.tokens_saved,
                    result.tokens_saved_pct,
                    caller_id or "anonymous",
                    time.time(),
                ),
            )

    def _query(self, sql: str, params: tuple = ()) -> list:
        with self._conn() as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(sql, params).fetchall()]

    def close(self) -> None:
        """Connections are per-call; nothing to release."""


# --- Postgres backend (required for multi-replica/autoscaled deployments) --
# Verified against a live postgres:16-alpine container during development
# (redis:7-alpine likewise for the rate limiter — see rate_limit.py) —
# this is no longer a "written but untested" claim. Same public interface
# as TraceStore (record, all_rows, summary_metrics), a drop-in swap in
# pipeline.py's Pipeline.__init__. Only imported if you actually set
# DATABASE_URL; the import is deferred so `psycopg` isn't a hard
# dependency for single-replica SQLite users.
POSTGRES_SCHEMA = SCHEMA.replace("INTEGER PRIMARY KEY", "SERIAL PRIMARY KEY").replace(
    "TEXT PRIMARY KEY", "TEXT PRIMARY KEY"
)

# Arbitrary fixed key for the schema-setup advisory lock (any bigint works —
# it just needs to be the same constant across every replica so they
# actually contend for the same lock).
_SCHEMA_LOCK_ID = 727271


class PostgresTraceStore(_TraceQueries):
    def __init__(self, dsn: str):
        try:
            import psycopg  # type: ignore
            from psycopg_pool import ConnectionPool  # type: ignore
        except ImportError as e:
            raise ImportError(
                "PostgresTraceStore requires `pip install psycopg[binary,pool]`. "
                "This is optional — SQLite's TraceStore has no extra dependency."
            ) from e
        self._psycopg = psycopg
        self.dsn = dsn
        with psycopg.connect(dsn) as conn:
            # Postgres's CREATE TABLE IF NOT EXISTS is NOT safe against
            # concurrent execution — the existence check and the create
            # aren't atomic across sessions, so N replicas booting at once
            # (exactly the autoscaling scenario this store exists for) can
            # all pass the check simultaneously and race on inserting into
            # pg_type, raising "duplicate key value violates unique
            # constraint pg_type_typname_nsp_index". An advisory lock
            # serializes schema setup across replicas: the first one to
            # grab it does the DDL, the rest block briefly then see the
            # table already exists and proceed. Verified against a real
            # 3-replica concurrent-startup race during development.
            conn.execute("SELECT pg_advisory_lock(%s)", (_SCHEMA_LOCK_ID,))
            try:
                conn.execute(POSTGRES_SCHEMA)
                for name, sql_type in _V2_COLUMNS + _V3_COLUMNS + _V4_COLUMNS:
                    conn.execute(f"ALTER TABLE traces ADD COLUMN IF NOT EXISTS {name} {sql_type}")
                for sql in _INDEXES:
                    conn.execute(sql)
                conn.commit()
            finally:
                conn.execute("SELECT pg_advisory_unlock(%s)", (_SCHEMA_LOCK_ID,))
                conn.commit()
        # check=: replace connections a Postgres restart left dead.
        self._pool = ConnectionPool(
            dsn, min_size=1, max_size=5, timeout=5, check=ConnectionPool.check_connection, open=True,
        )

    def record(
        self, decision: RouteDecision, result: ExecutionResult, task_type=None, risk=None,
        complexity=None, caller_id=None,
    ) -> None:
        with self._pool.connection() as conn:
            conn.execute(
                """INSERT INTO traces
                (trace_id, task_type, complexity, risk, selected_route, selected_model,
                 alternatives, estimated_cost, actual_cost, estimated_quality, confidence,
                 success, escalated, escalation_reason, latency_ms, input_tokens,
                 output_tokens, context_tokens_before, context_tokens_after,
                 baseline_cost, cost_saved, cost_saved_pct, tokens_saved, tokens_saved_pct,
                 caller_id, created_at)
                VALUES (%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s,%s)
                ON CONFLICT (trace_id) DO UPDATE SET
                    success = EXCLUDED.success,
                    confidence = EXCLUDED.confidence,
                    escalated = EXCLUDED.escalated,
                    escalation_reason = EXCLUDED.escalation_reason,
                    actual_cost = EXCLUDED.actual_cost,
                    latency_ms = EXCLUDED.latency_ms,
                    input_tokens = EXCLUDED.input_tokens,
                    output_tokens = EXCLUDED.output_tokens,
                    context_tokens_after = EXCLUDED.context_tokens_after,
                    baseline_cost = EXCLUDED.baseline_cost,
                    cost_saved = EXCLUDED.cost_saved,
                    cost_saved_pct = EXCLUDED.cost_saved_pct,
                    tokens_saved = EXCLUDED.tokens_saved,
                    tokens_saved_pct = EXCLUDED.tokens_saved_pct""",
                (
                    decision.trace_id, task_type, complexity, risk, decision.route.value, decision.model,
                    json.dumps(decision.alternatives), decision.estimated_cost, result.cost, decision.confidence,
                    result.confidence, int(result.success), int(result.escalated), result.escalation_reason,
                    result.latency_ms, result.input_tokens, result.output_tokens, result.context_tokens_before,
                    result.context_tokens_after, result.baseline_cost, result.cost_saved, result.cost_saved_pct,
                    result.tokens_saved, result.tokens_saved_pct, caller_id or "anonymous", time.time(),
                ),
            )
            conn.commit()

    def _query(self, sql: str, params: tuple = ()) -> list:
        with self._pool.connection() as conn, conn.cursor(row_factory=self._psycopg.rows.dict_row) as cur:
            return cur.execute(sql.replace("?", "%s"), params or None).fetchall()

    def close(self) -> None:
        self._pool.close()


def build_trace_store(db_path: str = DEFAULT_DB_PATH):
    """Factory: returns PostgresTraceStore if DATABASE_URL is set, else
    the (fully tested) SQLite TraceStore. Used by api.py.
    """
    import os

    dsn = os.environ.get("DATABASE_URL")
    if dsn:
        return PostgresTraceStore(dsn)
    return TraceStore(db_path)
