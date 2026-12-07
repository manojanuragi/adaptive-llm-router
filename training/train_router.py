"""Train the small text classifier that backs TaskAnalyzer.

Two logistic regressions over the same features (TF-IDF words + bigrams,
plus the keyword-rule scores): task category, and P(hard). Task length is
deliberately NOT a feature: in this synthetic dataset hard tasks are longer,
so it scores well here but would send every long paste to the frontier tier.

Labels come from training/data/tasks.jsonl. "hard" is the dataset author's
difficulty label, not a measured outcome. Once training/label_outcomes.py has
produced outcomes.jsonl, P(hard) is trained on judged outcomes
(route_label == "frontier") for the tasks it covers instead.

scikit-learn is needed only to train. Inference (alr/classifier.py) is pure
Python and reads the exported alr/config/router_model.json.

    pip install scikit-learn
    python3 training/train_router.py            # cross-validate, test, export
    python3 training/train_router.py --cv-only  # tune without touching test/export
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from alr.classifier import MODEL_PATH, featurize, rule_features, tokenize  # noqa: E402

DATA = os.path.join(ROOT, "training", "data")
# Pick the cutoff that sends this share of hard tasks to the frontier tier.
TARGET_HARD_RECALL = 0.80
C_CATEGORY, C_HARD = 10.0, 3.0


def load(name: str) -> list:
    path = os.path.join(DATA, name)
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def build_idf(texts: list) -> dict:
    df = Counter(tok for t in texts for tok in set(tokenize(t)))
    return {tok: 1 + math.log((1 + len(texts)) / (1 + n)) for tok, n in df.items()}


def matrix(texts: list, idf: dict, names: list) -> np.ndarray:
    index = {n: i for i, n in enumerate(names)}
    x = np.zeros((len(texts), len(names)))
    for row, text in enumerate(texts):
        for name, value in featurize(text, idf).items():
            if name in index:
                x[row, index[name]] = value
    return x


def fit(texts, cats, hard):
    idf = build_idf(texts)
    names = sorted({n for t in texts for n in featurize(t, idf)} | set(rule_features("")))
    x = matrix(texts, idf, names)
    kw = dict(max_iter=5000, class_weight="balanced")
    return idf, names, LogisticRegression(C=C_CATEGORY, **kw).fit(x, cats), LogisticRegression(C=C_HARD, **kw).fit(x, hard)


def report(label, cats, pred, hard, p, cutoff):
    sent = p >= cutoff
    print(f"{label}: category accuracy {np.mean(pred == cats):.1%} | hard AUC {roc_auc_score(hard, p):.3f} | "
          f"hard -> frontier {sent[hard].mean():.1%} | not-hard -> frontier {sent[~hard].mean():.1%}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cv-only", action="store_true")
    args = ap.parse_args()

    outcomes = {o["id"]: o["route_label"] == "frontier" for o in load("outcomes.jsonl") if o.get("route_label")}
    rows = load("tasks.jsonl")

    def split(name):
        part = [r for r in rows if r["split"] == name]
        return ([r["task"] for r in part], np.array([r["category"] for r in part]),
                np.array([outcomes.get(r["id"], r["difficulty"] == "hard") for r in part]))

    texts, cats, hard = split("train")
    print(f"{len(texts)} training tasks, {len(outcomes)} judged outcomes available")

    # Out-of-fold predictions: the cutoff is chosen without seeing test data.
    pred, p = np.empty(len(texts), dtype=object), np.zeros(len(texts))
    strata = [f"{c}{h}" for c, h in zip(cats, hard)]
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=0).split(texts, strata):
        idf, names, cm, hm = fit([texts[i] for i in tr], cats[tr], hard[tr])
        x = matrix([texts[i] for i in va], idf, names)
        pred[va], p[va] = cm.predict(x), hm.predict_proba(x)[:, 1]
    cutoff = float(np.quantile(p[hard], 1 - TARGET_HARD_RECALL))
    report("cross-validation", cats, pred, hard, p, cutoff)
    if args.cv_only:
        return

    idf, names, cm, hm = fit(texts, cats, hard)
    t_texts, t_cats, t_hard = split("test")
    x = matrix(t_texts, idf, names)
    report("held-out test", t_cats, cm.predict(x), t_hard, hm.predict_proba(x)[:, 1], cutoff)

    model = {
        "classes": list(cm.classes_),
        "idf": {k: round(v, 4) for k, v in sorted(idf.items())},
        "category_bias": [round(b, 4) for b in cm.intercept_],
        "category_weights": {n: [round(w, 2) for w in cm.coef_[:, i]] for i, n in enumerate(names)},
        "hard_bias": round(float(hm.intercept_[0]), 4),
        "hard_weights": {n: round(float(hm.coef_[0, i]), 3) for i, n in enumerate(names)},
        "hard_cutoff": round(cutoff, 4),
    }
    with open(MODEL_PATH, "w") as f:
        json.dump(model, f, separators=(",", ":"))
    print(f"wrote {MODEL_PATH} ({os.path.getsize(MODEL_PATH) // 1024} KB)")


if __name__ == "__main__":
    main()
