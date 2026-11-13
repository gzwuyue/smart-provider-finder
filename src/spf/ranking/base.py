from __future__ import annotations

from typing import Protocol

import numpy as np


class Ranker(Protocol):
    name: str

    def score(self, X: np.ndarray) -> np.ndarray:
        """Higher = better. X columns follow spf.features.builder.FEATURES."""
        ...
