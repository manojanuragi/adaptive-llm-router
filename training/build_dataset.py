"""Build the balanced routing dataset from training/seed_tasks.py.

Writes training/data/tasks.jsonl with one row per task:
    {"id", "task", "category", "difficulty", "prior_route", "split", "source"}

- Fails loudly if the grid is unbalanced or a task is duplicated.
- Split is stratified per (category, difficulty) cell and deterministic
  (fixed seed), so train/test stay balanced and reproducible.
- Prints a baseline for the current rule-based analyzer on the same data:
  category accuracy, the worst confusions, and how its initial route lines
  up with each difficulty tier. That's the number a learned classifier has
  to beat.

No network, no model calls. Usage:
    python3 training/build_dataset.py [--test-per-cell 2] [--seed 7]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter, defaultdict

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alr.analyzer import TaskAnalyzer  # noqa: E402
from alr.models import TaskEnvelope  # noqa: E402
from alr.registry import ModelRegistry  # noqa: E402
from alr.router import AdaptiveRouter  # noqa: E402
from training.seed_tasks import SEED_TASKS  # noqa: E402

DATA_DIR = os.path.join(ROOT, "training", "data")
OUT_PATH = os.path.join(DATA_DIR, "tasks.jsonl")
DIFFICULTIES = ("easy", "medium", "hard")
# Author's prior only — the measured label comes from label_outcomes.py.
PRIOR_ROUTE = {"easy": "local", "medium": "local", "hard": "frontier"}


def task_id(category: str, difficulty: str, text: str) -> str:
    digest = hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]
    return f"{category}-{difficulty}-{digest}"


def check_balance() -> int:
    sizes = {(c, d): len(SEED_TASKS[c][d]) for c in SEED_TASKS for d in DIFFICULTIES}
    distinct = set(sizes.values())
    if len(distinct) != 1:
        bad = {k: v for k, v in sizes.items() if v != max(distinct)}
        raise SystemExit(f"Unbalanced grid, cells with a different size: {bad}")
    texts = [t for c in SEED_TASKS for d in DIFFICULTIES for t in SEED_TASKS[c][d]]
    dupes = [t for t, n in Counter(texts).items() if n > 1]
    if dupes:
        raise SystemExit(f"Duplicate tasks: {dupes[:3]}")
    return distinct.pop()


def build_rows(test_per_cell: int, seed: int) -> list:
    rng = random.Random(seed)
    rows = []
    for category in sorted(SEED_TASKS):
        for difficulty in DIFFICULTIES:
            tasks = list(SEED_TASKS[category][difficulty])
            test_idx = set(rng.sample(range(len(tasks)), test_per_cell))
            for i, text in enumerate(tasks):
                rows.append({
                    "id": task_id(category, difficulty, text),
                    "task": text,
                    "category": category,
                    "difficulty": difficulty,
                    "prior_route": PRIOR_ROUTE[difficulty],
                    "split": "test" if i in test_idx else "train",
                    "source": "synthetic-v1",
                })
    return rows


def analyzer_baseline(rows: list) -> None:
    analyzer = TaskAnalyzer()
    router = AdaptiveRouter(ModelRegistry())
    correct = Counter()
    total = Counter()
    confusions = Counter()
    routes = defaultdict(Counter)
    low_conf = 0

    for r in rows:
        env = TaskEnvelope(task=r["task"])
        f = analyzer.analyze(env)
        d = router.route(env, f)
        total[r["category"]] += 1
        if f.category == r["category"]:
            correct[r["category"]] += 1
        else:
            confusions[(r["category"], f.category)] += 1
        if f.classification_confidence < 0.6:
            low_conf += 1
        routes[r["difficulty"]][d.route.value] += 1

    n = sum(total.values())
    print(f"\nRule-based analyzer baseline on {n} tasks")
    print(f"  category accuracy: {sum(correct.values()) / n:.1%}   low-confidence classifications: {low_conf}")
    print("  per category:")
    for cat in sorted(total):
        print(f"    {cat:<18} {correct[cat]:>2}/{total[cat]}  ({correct[cat] / total[cat]:.0%})")
    print("  top confusions (true -> predicted):")
    for (true, pred), k in confusions.most_common(8):
        print(f"    {true} -> {pred}: {k}")
    print("  initial route by difficulty (prior: easy/medium -> local, hard -> frontier):")
    for diff in DIFFICULTIES:
        print(f"    {diff:<7} {dict(routes[diff])}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--test-per-cell", type=int, default=2, help="test tasks per (category, difficulty) cell")
    ap.add_argument("--seed", type=int, default=7)
    args = ap.parse_args()

    per_cell = check_balance()
    if not 0 < args.test_per_cell < per_cell:
        raise SystemExit(f"--test-per-cell must be between 1 and {per_cell - 1}")

    rows = build_rows(args.test_per_cell, args.seed)
    os.makedirs(DATA_DIR, exist_ok=True)
    with open(OUT_PATH, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    split = Counter(r["split"] for r in rows)
    print(f"Wrote {len(rows)} tasks to {os.path.relpath(OUT_PATH, ROOT)}")
    print(f"  {len(SEED_TASKS)} categories x {len(DIFFICULTIES)} difficulties x {per_cell} per cell")
    print(f"  train={split['train']}  test={split['test']}  (stratified, seed={args.seed})")
    analyzer_baseline(rows)


if __name__ == "__main__":
    main()
