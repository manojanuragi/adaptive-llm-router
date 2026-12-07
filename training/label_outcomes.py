"""Turn training/data/tasks.jsonl into outcome labels for the learned router.

For each task:
  1. Run it on the local model (Tier 1, via Ollama) — free.
  2. Score that answer with the current Stage-2 Validator — free. Stored so
     the validator itself can be calibrated against the judge later.
  3. Ask the frontier model to grade the local answer — **one Claude call
     per task**, billed to your Claude subscription (CLI transport) or API.

Each result is appended to training/data/outcomes.jsonl:
    {"id", "category", "difficulty", "split", "local_output", "local_latency_ms",
     "local_input_tokens", "local_output_tokens", "truncated",
     "validator_confidence", "validator_escalate", "judge_score",
     "judge_acceptable", "judge_reason", "route_label"}

route_label = "local" if the judge accepted the local answer else "frontier".
That's the target the kNN / logistic-regression router learns to predict.

Resumable: already-labeled ids are skipped, so you can stop and rerun.

Usage:
    python3 training/label_outcomes.py --dry-run          # plan + cost, no calls
    python3 training/label_outcomes.py --limit 10         # small trial
    python3 training/label_outcomes.py --split train      # one split
    python3 training/label_outcomes.py --report           # balance report only

Requires Ollama running with the model in alr/config/models.yaml, and the
`claude` CLI logged in (or ALR_FRONTIER_TRANSPORT=api + ANTHROPIC_API_KEY).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alr.frontier_llm import FrontierLLMError, call_frontier_llm  # noqa: E402
from alr.local_llm import LocalLLMUnavailable, call_local_llm  # noqa: E402
from alr.registry import ModelRegistry  # noqa: E402
from alr.validator import Validator  # noqa: E402

DATA_DIR = os.path.join(ROOT, "training", "data")
TASKS_PATH = os.path.join(DATA_DIR, "tasks.jsonl")
OUT_PATH = os.path.join(DATA_DIR, "outcomes.jsonl")

# Score >= this (0-10) counts as "the local answer was good enough".
ACCEPT_SCORE = 7
# Judge answer quality, not speed: laptops can need minutes for a long answer.
LOCAL_TIMEOUT_S = 300
MAX_CONSECUTIVE_FAILURES = 4

JUDGE_PROMPT = """You are grading whether an answer is good enough to give to the user as-is.

TASK:
<<<
{task}
>>>

ANSWER (from a small local model):
<<<
{answer}
>>>

Grade strictly on correctness, completeness for what was asked, and following any
requested format. Do not reward length. A response with a factual or logical error
that matters to the user is not acceptable even if well written.

Reply with ONLY a JSON object, no prose:
{{"score": <integer 0-10>, "acceptable": <true if score >= {accept}>, "reason": "<one sentence>"}}"""


def load_jsonl(path: str) -> list:
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def parse_judgement(text: str) -> dict:
    m = re.search(r"\{.*\}", text, re.S)
    try:
        data = json.loads(m.group(0)) if m else {}
        score = int(data["score"])
    except (ValueError, KeyError):
        # Cut-off or badly escaped JSON usually still has a readable score.
        # Dropping those rows would bias the labels: long reasons are mostly bad answers.
        found = re.search(r'"score"\s*:\s*(\d+)', text)
        if not found:
            raise ValueError(f"judge returned no score: {text[:200]!r}")
        data, score = {"reason": text}, int(found.group(1))
    return {
        "judge_score": score,
        # Recompute from the score rather than trusting the judge's own flag.
        "judge_acceptable": score >= ACCEPT_SCORE,
        "judge_reason": str(data.get("reason", ""))[:500],
    }


def label_one(row: dict, registry: ModelRegistry, validator: Validator, local_spec, judge_spec) -> dict:
    out = {k: row[k] for k in ("id", "category", "difficulty", "split")}

    start = time.time()
    try:
        resp = call_local_llm(local_spec, row["task"], timeout_s=LOCAL_TIMEOUT_S)
    except LocalLLMUnavailable as e:
        raise SystemExit(f"Local model unavailable — start Ollama first ({e})")
    out.update(
        local_output=resp.text,
        local_latency_ms=int((time.time() - start) * 1000),
        local_input_tokens=resp.input_tokens,
        local_output_tokens=resp.output_tokens,
        truncated=resp.truncated,
    )

    v = validator.validate_local_result(
        text=resp.text, model_name=local_spec.name, category=row["category"],
        self_reported_confidence=resp.self_reported_confidence,
        task=row["task"], truncated=resp.truncated,
    )
    out.update(validator_confidence=v.confidence, validator_escalate=v.should_escalate)

    prompt = JUDGE_PROMPT.format(task=row["task"], answer=resp.text or "(empty)", accept=ACCEPT_SCORE)
    judged = call_frontier_llm(judge_spec, prompt, max_tokens=200)
    out.update(parse_judgement(judged.text))
    out["route_label"] = "local" if out["judge_acceptable"] else "frontier"
    return out


def report(outcomes: list) -> None:
    if not outcomes:
        print("No outcomes yet.")
        return
    labels = Counter(o["route_label"] for o in outcomes)
    n = len(outcomes)
    print(f"\n{n} labeled tasks: local={labels['local']} ({labels['local'] / n:.0%})  "
          f"frontier={labels['frontier']} ({labels['frontier'] / n:.0%})")

    by_diff = defaultdict(Counter)
    by_cat = defaultdict(Counter)
    for o in outcomes:
        by_diff[o["difficulty"]][o["route_label"]] += 1
        by_cat[o["category"]][o["route_label"]] += 1
    print("  by difficulty:")
    for d in ("easy", "medium", "hard"):
        if by_diff[d]:
            print(f"    {d:<7} {dict(by_diff[d])}")
    print("  by category:")
    for c in sorted(by_cat):
        print(f"    {c:<18} {dict(by_cat[c])}")

    # Class weights for training (inverse frequency), so an imbalanced
    # label split doesn't teach the model to always predict the majority.
    weights = {k: round(n / (len(labels) * v), 3) for k, v in labels.items()}
    print(f"  suggested class weights: {weights}")
    minority = min(labels.values()) / n if len(labels) > 1 else 0.0
    if minority < 0.3:
        print("  WARNING: labels are imbalanced (<30% minority). Use the class weights above,"
              " or add tasks to the under-represented side before training.")

    # How well does the current validator agree with the judge?
    agree = sum(1 for o in outcomes if o["validator_escalate"] == (o["route_label"] == "frontier"))
    false_keep = sum(1 for o in outcomes if not o["validator_escalate"] and o["route_label"] == "frontier")
    false_esc = sum(1 for o in outcomes if o["validator_escalate"] and o["route_label"] == "local")
    print(f"  current validator vs judge: agreement {agree / n:.0%}, "
          f"kept-bad-answer {false_keep}, escalated-good-answer {false_esc}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", choices=["train", "test"], help="only label one split")
    ap.add_argument("--limit", type=int, help="label at most N new tasks this run")
    ap.add_argument("--dry-run", action="store_true", help="show what would run; make no calls")
    ap.add_argument("--report", action="store_true", help="print the balance report and exit")
    args = ap.parse_args()

    outcomes = load_jsonl(OUT_PATH)
    if args.report:
        report(outcomes)
        return

    tasks = load_jsonl(TASKS_PATH)
    if not tasks:
        raise SystemExit("No tasks found — run `python3 training/build_dataset.py` first.")
    done = {o["id"] for o in outcomes}
    todo = [t for t in tasks if t["id"] not in done and (not args.split or t["split"] == args.split)]
    # Stable pseudo-random order, so a partial run is a mix of categories and
    # difficulties instead of the first category in the file.
    todo.sort(key=lambda t: hashlib.sha256(t["id"].encode()).hexdigest())
    if args.limit:
        todo = todo[: args.limit]

    registry = ModelRegistry()
    local_spec = registry.local_only_models()[0]
    judge_spec = max(registry.cloud_capable_models(), key=lambda m: registry.expected_quality(m.name, "classification"))

    print(f"{len(done)} already labeled, {len(todo)} to label now "
          f"(local={local_spec.model_name}, judge={judge_spec.model_name})")
    print(f"This run makes {len(todo)} local calls and {len(todo)} frontier judge calls.")
    if args.dry_run or not todo:
        return

    os.makedirs(DATA_DIR, exist_ok=True)
    failures = 0
    with open(OUT_PATH, "a") as f:
        for i, row in enumerate(todo, 1):
            try:
                result = label_one(row, registry, Validator(registry), local_spec, judge_spec)
            except (FrontierLLMError, ValueError, KeyError) as e:
                print(f"[{i}/{len(todo)}] {row['id']}: skipped ({e})", flush=True)
                failures += 1
                if failures >= MAX_CONSECUTIVE_FAILURES:
                    raise SystemExit("Stopping: repeated failures (usage limit or login?). Rerun later to resume.")
                continue
            failures = 0
            f.write(json.dumps(result) + "\n")
            f.flush()
            outcomes.append(result)
            print(f"[{i}/{len(todo)}] {row['id']}: score={result['judge_score']} -> {result['route_label']}")

    report(outcomes)


if __name__ == "__main__":
    main()
