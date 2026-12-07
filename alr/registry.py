"""Model registry — section 14/15 of the design doc.

Loads models.yaml so the router never hard-codes model names. Swap in a
database-backed registry later without touching router.py, since callers
only use ModelRegistry's public methods.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Dict, List, Optional

import yaml

DEFAULT_CONFIG_PATH = os.path.join(os.path.dirname(__file__), "config", "models.yaml")


@dataclass
class ModelSpec:
    name: str
    provider: str
    model_name: str
    capabilities: List[str]
    cost_per_1k_tokens: float
    latency_ms_p50: int
    privacy: str  # "high" (local-only) | "cloud"
    endpoint: Optional[str] = None  # required for local providers (e.g. Ollama)
    transport: Optional[str] = None  # frontier only: "cli" | "api"; None = use ALR_FRONTIER_TRANSPORT env (default "cli")
    tier: Optional[str] = None  # cloud only: "cheap" = try before the frontier model
    context_window: int = 8192  # local only: requested as Ollama's num_ctx
    # Optional split rates; unset falls back to the blended cost_per_1k_tokens.
    input_cost_per_1k: Optional[float] = None
    output_cost_per_1k: Optional[float] = None

    @property
    def input_rate(self) -> float:
        return self.cost_per_1k_tokens if self.input_cost_per_1k is None else self.input_cost_per_1k

    @property
    def output_rate(self) -> float:
        return self.cost_per_1k_tokens if self.output_cost_per_1k is None else self.output_cost_per_1k


class ModelRegistry:
    def __init__(self, config_path: str = DEFAULT_CONFIG_PATH):
        with open(config_path, "r") as f:
            raw = yaml.safe_load(f)

        self._models: Dict[str, ModelSpec] = {}
        for name, cfg in raw.get("models", {}).items():
            # Where the local server lives depends on the deployment, not the
            # model list ("localhost" inside a container is the container).
            is_local = cfg["provider"] == "local"
            endpoint = (os.environ.get("OLLAMA_URL") if is_local else None) or cfg.get("endpoint")
            self._models[name] = ModelSpec(
                name=name,
                provider=cfg["provider"],
                model_name=cfg["model_name"],
                capabilities=cfg.get("capabilities", []),
                cost_per_1k_tokens=float(cfg.get("cost_per_1k_tokens", 0.0)),
                latency_ms_p50=int(cfg.get("latency_ms_p50", 1000)),
                privacy=cfg.get("privacy", "cloud"),
                endpoint=endpoint,
                transport=cfg.get("transport"),
                tier=cfg.get("tier"),
                context_window=int(cfg.get("context_window", 8192)),
                input_cost_per_1k=cfg.get("input_cost_per_1k"),
                output_cost_per_1k=cfg.get("output_cost_per_1k"),
            )

        self._capability_matrix: Dict[str, Dict[str, float]] = raw.get("capability_matrix", {})
        self._escalation_cfg: Dict[str, Any] = raw.get("escalation", {}) or {}

    def get(self, name: str) -> Optional[ModelSpec]:
        return self._models.get(name)

    def all(self) -> List[ModelSpec]:
        return list(self._models.values())

    def local_only_models(self) -> List[ModelSpec]:
        return [m for m in self._models.values() if m.privacy == "high"]

    def cloud_capable_models(self) -> List[ModelSpec]:
        return [m for m in self._models.values() if m.privacy == "cloud"]

    def frontier_models(self) -> List[ModelSpec]:
        """Full-strength cloud models; a lone cheap one has to stand in."""
        cloud = self.cloud_capable_models()
        return [m for m in cloud if m.tier != "cheap"] or cloud

    def cheap_models(self) -> List[ModelSpec]:
        """Low-cost cloud models that have a stronger one behind them."""
        frontier = self.frontier_models()
        return [m for m in self.cloud_capable_models() if m not in frontier]

    def expected_quality(self, model_name: str, category: str) -> float:
        """Prior quality estimate for a model on a task category.

        Falls back to 0.5 (coin flip) for unknown combinations rather than
        raising, so routing degrades gracefully as new task categories show
        up before the capability matrix has been updated for them.
        """
        return self._capability_matrix.get(model_name, {}).get(category, 0.5)

    @property
    def confidence_threshold(self) -> float:
        return float(self._escalation_cfg.get("confidence_threshold", 0.70))

    @property
    def complexity_frontier_threshold(self) -> float:
        return float(self._escalation_cfg.get("complexity_frontier_threshold", 0.80))

    def threshold_for(self, category: str) -> float:
        """Escalation threshold for one category, falling back to the global one.

        Lets you demand more of the local model where mistakes are costly
        (e.g. code_generation) and less where it's near frontier parity.
        """
        per_category = self._escalation_cfg.get("category_thresholds") or {}
        return float(per_category.get(category, self.confidence_threshold))

    @property
    def self_consistency_samples(self) -> int:
        """Total local samples to draw for a borderline result (1 = off)."""
        return max(1, int(self._escalation_cfg.get("self_consistency_samples", 1)))

    @property
    def self_consistency_gray_zone(self) -> float:
        return float(self._escalation_cfg.get("self_consistency_gray_zone", 0.08))
