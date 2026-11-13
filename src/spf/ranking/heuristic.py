from __future__ import annotations

import numpy as np

from ..features.builder import FEATURES

DEFAULT_WEIGHTS = {
    "sim_request": 3.0, "sim_patient": 1.0, "specialty_match": 2.0, "cond_volume": 0.4,
    "distance_norm": -1.5, "wait_days": -0.02, "urgent_wait": -0.02, "panel_open": 0.8,
    "complexity_gap": -0.8, "age_group_share": 0.8, "continuity": 1.0, "rating": 0.4,
    "years": 0.01, "pref_gender": 1.0, "pref_language": 1.0, "pref_race": 1.0, "telehealth_match": 0.2,
}


class HeuristicRanker:
    """Transparent weighted sum. v0 baseline and cold-start ranker."""

    name = "heuristic"

    def __init__(self, weights: dict[str, float] | None = None):
        w = {**DEFAULT_WEIGHTS, **(weights or {})}
        self.w = np.array([w.get(f, 0.0) for f in FEATURES], dtype=np.float32)

    def score(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w


class RandomRanker:
    name = "random"

    def __init__(self, seed: int = 0):
        self.rng = np.random.default_rng(seed)

    def score(self, X):
        return self.rng.random(len(X))


class DistanceRanker:
    name = "distance_only"

    def score(self, X):
        return -X[:, FEATURES.index("distance_miles")]
