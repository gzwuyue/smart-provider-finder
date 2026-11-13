from __future__ import annotations

from pathlib import Path

import numpy as np


class ProviderIndex:
    """Brute-force cosine index (fine for thousands of providers; swap for FAISS if it grows)."""

    def __init__(self, ids: list[str], matrix: np.ndarray, model_name: str):
        self.ids = ids
        self.matrix = matrix.astype(np.float32)
        self.model_name = model_name

    def scores(self, qvec: np.ndarray) -> np.ndarray:
        return self.matrix @ qvec

    def search(self, qvec: np.ndarray, mask: np.ndarray, k: int) -> tuple[np.ndarray, np.ndarray]:
        s = self.scores(qvec)
        s = np.where(mask, s, -np.inf)
        k = min(k, int(mask.sum()))
        if k <= 0:
            return np.array([], dtype=int), np.array([])
        top = np.argpartition(-s, k - 1)[:k]
        top = top[np.argsort(-s[top])]
        return top, s[top]

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, ids=np.array(self.ids), matrix=self.matrix, model=np.array(self.model_name))

    @classmethod
    def load(cls, path: Path) -> "ProviderIndex":
        z = np.load(path, allow_pickle=False)
        return cls(list(z["ids"]), z["matrix"], str(z["model"]))
