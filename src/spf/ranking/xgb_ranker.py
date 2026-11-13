from __future__ import annotations

from pathlib import Path

import numpy as np

from ..features.builder import FEATURES


class XGBRanker:
    """LambdaMART ranker (xgboost rank:ndcg) trained on graded feedback labels (0..3) grouped by request."""

    name = "xgboost"

    def __init__(self, model=None):
        self.model = model

    def fit(self, X: np.ndarray, y: np.ndarray, group_sizes: list[int], seed: int = 0, **params):
        import xgboost as xgb

        p = dict(n_estimators=300, learning_rate=0.08, max_depth=5, subsample=0.8, colsample_bytree=0.8,
                 objective="rank:ndcg", random_state=seed, tree_method="hist")
        p.update(params)
        self.model = xgb.XGBRanker(**p)
        self.model.fit(X, y, group=group_sizes)
        return self

    def score(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X)

    def feature_importance(self) -> dict[str, float]:
        return dict(zip(FEATURES, map(float, self.model.feature_importances_)))

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.model.save_model(str(path))

    @classmethod
    def load(cls, path: Path) -> "XGBRanker":
        import xgboost as xgb

        m = xgb.XGBRanker()
        m.load_model(str(path))
        return cls(m)
