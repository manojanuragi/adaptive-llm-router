"""Savings benchmark: the router against sending everything to Sonnet.

Runs the everyday tasks in benchmarks/tasks.py through the real Pipeline and,
where plain Sonnet can do the task at all, through Sonnet directly. Answers are
checked against known facts, not graded by a model.

    python3 benchmarks/record_savings.py --routes   # where each task goes first; no model calls, free
    python3 benchmarks/record_savings.py            # the next daily set (what GitHub runs), about 2 to 5 Claude calls
    python3 benchmarks/record_savings.py --all      # every task, roughly 120 Claude calls

A daily set is 2 or 3 tasks no daily run has used before: tool + Haiku + Sonnet,
then local + Haiku, and so on, so two runs cover all four levels. When a level
runs out, the run stops and asks for new tasks instead of repeating old ones.

Real runs are appended to benchmarks/history/. Nothing is recorded if Claude or
the local model is unavailable. Claude auth: see README "Two ways to run Tier 2".
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import tempfile
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from alr.frontier_llm import call_frontier_llm, estimate_cost  # noqa: E402
from alr.models import Privacy, Risk, RouteTier, TaskEnvelope  # noqa: E402
from alr.pipeline import Pipeline  # noqa: E402
from benchmarks.tasks import TASKS  # noqa: E402

HISTORY_DIR = ROOT / "benchmarks" / "history"
DAILY_SETS = (("tool", "cheap", "frontier"), ("local", "cheap"))
TIERS = ("tool", "local", "cheap", "frontier")
HEADER = """# Savings benchmark history

Each row is one run of `benchmarks/record_savings.py`: everyday tasks sent through
the router, and straight to Sonnet for comparison. Daily runs use 2 or 3 new tasks
each time, so one row says little; look at several together. Costs are at API
prices. Every model answer is in `savings_history.jsonl`.

| Run (UTC) | Tasks | Tool | Local | Haiku | Sonnet | Router correct | Same tasks: router / Sonnet correct | Router cost | Sonnet cost | Saved |
|---|---|---|---|---|---|---|---|---|---|---|
"""


def envelope(task: dict) -> TaskEnvelope:
    return TaskEnvelope(
        task=task["task"], risk=Risk(task.get("risk", "low")), privacy=Privacy(task.get("privacy", "public")),
        payload={"context_text": task["context"]} if "context" in task else {},
    )


def normal(value):
    return value.strip().lower() if isinstance(value, str) else value


def same_json(expected, found) -> bool:
    if isinstance(expected, dict):
        return isinstance(found, dict) and expected.keys() == found.keys() and all(
            same_json(v, found[k]) for k, v in expected.items())
    if isinstance(expected, list):
        return isinstance(found, list) and len(expected) == len(found) and all(map(same_json, expected, found))
    return normal(expected) == normal(found)


def is_correct(task: dict, answer: str) -> bool:
    if "json" in task:
        m = re.search(r"\{.*\}|\[.*\]", answer, re.S)
        try:
            return bool(m) and same_json(task["json"], json.loads(m.group(0)))
        except ValueError:
            return False
    text = answer.replace("**", "").replace("`", "")
    return (all(re.search(p, text, re.I) for p in task.get("all", []))
            and not any(re.search(p, text, re.I) for p in task.get("none", [])))


def first_stop(pipeline: Pipeline, task: dict):
    env = envelope(task)
    return pipeline.router.route(env, pipeline.analyzer.analyze(env))


def load_history() -> list:
    path = HISTORY_DIR / "savings_history.jsonl"
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()] if path.exists() else []


def pick_daily(levels: dict, history: list) -> list:
    """Task ids for the next daily run. `levels` maps task id to first stop."""
    daily = [run for run in history if run.get("daily")]
    used = {row["id"] for run in daily for row in run["rows"]}
    picked = []
    for level in DAILY_SETS[len(daily) % len(DAILY_SETS)]:
        unused = [i for i, stop in levels.items() if stop == level and i not in used]
        if not unused:
            sys.exit(f"No unused {level!r} task left: add new ones to benchmarks/tasks.py")
        picked.append(unused[0])
    return picked


def ollama_running(pipeline: Pipeline) -> bool:
    try:
        endpoint = pipeline.registry.local_only_models()[0].endpoint
        urllib.request.urlopen(f"{endpoint}/api/tags", timeout=3).close()
        return True
    except (IndexError, OSError):
        return False


def run_routed(pipeline: Pipeline, task: dict) -> dict:
    first = first_stop(pipeline, task)
    r = pipeline.run(envelope(task))
    claude_failed = not r.success and r.route in (RouteTier.CHEAP, RouteTier.FRONTIER)
    if claude_failed or "Claude was unavailable" in (r.escalation_reason or ""):
        sys.exit(f"Claude unavailable on {task['id']!r}, nothing recorded: {r.escalation_reason or r.output}")
    answer = str(r.output)
    return {"first_stop": first.route.value, "route": r.route.value, "model": r.model, "escalated": r.escalated,
            "escalation_reason": r.escalation_reason, "correct": r.success and is_correct(task, answer),
            "cost": r.cost, "latency_ms": r.latency_ms,
            # Tool output describes the machine it ran on; this file is committed.
            "answer": None if r.route == RouteTier.TOOL else answer}


def run_direct(pipeline: Pipeline, task: dict) -> dict:
    spec = pipeline.registry.frontier_models()[0]
    prompt, _, _ = pipeline._build_frontier_prompt(envelope(task))
    start = time.time()
    resp = call_frontier_llm(spec, prompt)
    cost = resp.cost_usd if resp.cost_usd is not None else estimate_cost(spec, resp.input_tokens, resp.output_tokens)
    return {"correct": is_correct(task, resp.text), "cost": cost,
            "latency_ms": int((time.time() - start) * 1000), "answer": resp.text}


def summarise(rows: list) -> dict:
    compared = [r for r in rows if r["direct"]]
    routed, direct = (sum(r[side]["cost"] for r in compared) for side in ("routed", "direct"))
    return {
        "tasks": len(rows),
        "routes": {t: Counter(r["routed"]["route"] for r in rows)[t] for t in TIERS},
        "escalated": sum(r["routed"]["escalated"] for r in rows),
        "router_correct": sum(r["routed"]["correct"] for r in rows),
        "compared": len(compared),
        "compared_router_correct": sum(r["routed"]["correct"] for r in compared),
        "compared_sonnet_correct": sum(r["direct"]["correct"] for r in compared),
        "router_cost": round(routed, 6), "sonnet_cost": round(direct, 6),
        "saved_pct": round(100 * (1 - routed / direct), 1) if direct else 0.0,
    }


def summary_row(when: str, s: dict) -> str:
    routes = " | ".join(str(s["routes"][t]) for t in TIERS)
    n = s["compared"]
    return (f"| {when[:16].replace('T', ' ')} | {s['tasks']} | {routes} | {s['router_correct']}/{s['tasks']} "
            f"| {s['compared_router_correct']}/{n} / {s['compared_sonnet_correct']}/{n} "
            f"| ${s['router_cost']:.4f} | ${s['sonnet_cost']:.4f} | {s['saved_pct']}% |\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--routes", action="store_true", help="show each task's first stop, without calling a model")
    parser.add_argument("--all", action="store_true", help="run every task instead of the next daily set")
    args = parser.parse_args()

    now = datetime.now(timezone.utc)
    with tempfile.TemporaryDirectory() as tmp:
        pipeline = Pipeline(db_path=os.path.join(tmp, "traces.db"))
        if args.routes:
            counts = Counter()
            for task in TASKS:
                decision = first_stop(pipeline, task)
                counts[decision.route.value] += 1
                print(f"{decision.route.value:9} {task['id']:18} {decision.reason[0]}")
            print(dict(counts))
            return

        levels = {t["id"]: first_stop(pipeline, t).route.value for t in TASKS}
        ids = list(levels) if args.all else pick_daily(levels, load_history())
        tasks = [t for t in TASKS if t["id"] in ids]
        if any(levels[i] == "local" for i in ids) and not ollama_running(pipeline):
            sys.exit("This run includes local tasks: start Ollama first. Nothing recorded.")
        rows = []
        for task in tasks:
            routed = run_routed(pipeline, task)
            direct = run_direct(pipeline, task) if task.get("direct", True) else None
            rows.append({"id": task["id"], "routed": routed, "direct": direct})
            print(f"{task['id']:18} {routed['first_stop']:>8} -> {routed['route']:8} "
                  f"{'ok   ' if routed['correct'] else 'WRONG'} ${routed['cost']:.5f} {routed['latency_ms']:>6}ms | "
                  + (f"sonnet {'ok   ' if direct['correct'] else 'WRONG'} ${direct['cost']:.5f} {direct['latency_ms']:>6}ms"
                     if direct else "not compared"), flush=True)

    summary = summarise(rows)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    with open(HISTORY_DIR / "savings_history.jsonl", "a") as f:
        f.write(json.dumps({"timestamp": now.isoformat(), "daily": not args.all, **summary, "rows": rows}) + "\n")
    table = HISTORY_DIR / "SUMMARY.md"
    if not table.exists():
        table.write_text(HEADER)
    with open(table, "a") as f:
        f.write(summary_row(now.isoformat(), summary))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
