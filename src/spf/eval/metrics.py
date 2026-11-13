from __future__ import annotations

import numpy as np


def ndcg_at_k(scores: np.ndarray, labels: np.ndarray, k: int = 10) -> float:
    """Graded NDCG with gain 2^rel - 1. Returns 0 when there is nothing relevant."""
    order = np.argsort(-scores)[:k]
    disc = 1.0 / np.log2(np.arange(2, len(order) + 2))
    dcg = float(((2.0 ** labels[order] - 1) * disc).sum())
    ideal = np.sort(labels)[::-1][:k]
    idcg = float(((2.0 ** ideal - 1) * (1.0 / np.log2(np.arange(2, len(ideal) + 2)))).sum())
    return dcg / idcg if idcg > 0 else 0.0


def mean_ndcg(ranker, X: np.ndarray, y: np.ndarray, groups: list[int], k: int = 10) -> float:
    out, s = [], 0
    for g in groups:
        out.append(ndcg_at_k(ranker.score(X[s:s + g]), y[s:s + g], k))
        s += g
    return float(np.mean(out))
