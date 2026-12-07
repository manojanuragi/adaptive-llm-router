"""Learned task classifier: pure-Python inference for the model exported by
training/train_router.py. No third-party dependencies.

Predicts the task category and P(hard). Features are TF-IDF words/bigrams
plus the keyword-rule scores, so the rules still contribute evidence but no
longer decide alone (on their own they matched 35% of the labelled tasks).
"""
from __future__ import annotations

import json
import math
import os
import re
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional

from .rules import CATEGORY_RULES, HARD_CONSTRAINTS, REASONING_CUES, SIMPLICITY_CUES

MODEL_PATH = os.path.join(os.path.dirname(__file__), "config", "router_model.json")
# Instructions sit at the start or end of a task; pasted material in between
# is mostly noise (and can be up to 50k characters).
MAX_WORDS_EACH_END = 150

# Keep rule scores as a hint: at full weight they hurt cross-validated accuracy.
RULE_SCALE = 0.3

_TOKEN = re.compile(r"\w\w+")


def _focus(text: str) -> str:
    words = text.lower().split()
    if len(words) > 2 * MAX_WORDS_EACH_END:
        words = words[:MAX_WORDS_EACH_END] + words[-MAX_WORDS_EACH_END:]
    return " ".join(words)


def tokenize(text: str) -> List[str]:
    words = _TOKEN.findall(_focus(text))
    return words + [f"{a} {b}" for a, b in zip(words, words[1:])]


def rule_features(text: str) -> Dict[str, float]:
    text = _focus(text)
    feats = {
        f"rule:{cat}": min(3.0, sum(w for pattern, w in rules if re.search(pattern, text))) / 3.0
        for cat, (_, rules) in CATEGORY_RULES.items()
    }
    feats["cue:constraints"] = min(3, len({m.group(0) for m in HARD_CONSTRAINTS.finditer(text)})) / 3.0
    feats["cue:reasoning"] = min(3, len({m.group(0) for m in REASONING_CUES.finditer(text)})) / 3.0
    feats["cue:simple"] = 1.0 if SIMPLICITY_CUES.search(text) else 0.0
    return feats


def featurize(text: str, idf: Dict[str, float]) -> Dict[str, float]:
    counts = Counter(tok for tok in tokenize(text) if tok in idf)
    vec = {tok: (1 + math.log(n)) * idf[tok] for tok, n in counts.items()}
    norm = math.sqrt(sum(v * v for v in vec.values())) or 1.0
    feats = {tok: v / norm for tok, v in vec.items()}
    feats.update({name: v * RULE_SCALE for name, v in rule_features(text).items()})
    return feats


@dataclass
class Prediction:
    category: str
    category_confidence: float
    hard_probability: float
    hard_cutoff: float

    @property
    def is_hard(self) -> bool:
        return self.hard_probability >= self.hard_cutoff


class TaskClassifier:
    def __init__(self, path: str = MODEL_PATH):
        with open(path) as f:
            self._m = json.load(f)

    def predict(self, text: str) -> Prediction:
        m = self._m
        scores = list(m["category_bias"])
        hard = m["hard_bias"]
        for name, value in featurize(text, m["idf"]).items():
            weights = m["category_weights"].get(name)
            if weights and value:
                scores = [s + w * value for s, w in zip(scores, weights)]
                hard += m["hard_weights"][name] * value
        top = max(scores)
        exp = [math.exp(s - top) for s in scores]
        best = scores.index(top)
        return Prediction(m["classes"][best], 1.0 / sum(exp), 1 / (1 + math.exp(-hard)), m["hard_cutoff"])


def load_default_classifier() -> Optional[TaskClassifier]:
    """None when no model has been exported; the analyzer then uses rules only."""
    return TaskClassifier() if os.path.exists(MODEL_PATH) else None
