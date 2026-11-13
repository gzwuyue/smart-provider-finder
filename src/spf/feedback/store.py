"""SQLite log of impressions (what we showed, with features) and feedback events (what the patient did)."""
from __future__ import annotations

import json
import sqlite3
import time
from pathlib import Path

import numpy as np

from .. import config
from ..features.builder import FEATURES

LABELS = {"impression": 0, "thumbs_down": 0, "thumbs_up": 1, "booked": 2}


class FeedbackStore:
    def __init__(self, path: Path = config.FEEDBACK_DB):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS impressions(request_id TEXT, patient_id TEXT, provider_id TEXT, rank INTEGER,
                features TEXT, ts REAL, PRIMARY KEY(request_id, provider_id));
            CREATE TABLE IF NOT EXISTS events(request_id TEXT, provider_id TEXT, event TEXT, ts REAL);
        """)

    def log_impressions(self, request_id: str, patient_id: str, ranked) -> None:
        self.db.executemany(
            "INSERT OR REPLACE INTO impressions VALUES(?,?,?,?,?,?)",
            [(request_id, patient_id, r.provider.id, r.rank, json.dumps(r.features), time.time()) for r in ranked])
        self.db.commit()

    def log_event(self, request_id: str, provider_id: str, event: str) -> None:
        assert event in LABELS
        self.db.execute("INSERT INTO events VALUES(?,?,?,?)", (request_id, provider_id, event, time.time()))
        self.db.commit()

    def training_data(self) -> tuple[np.ndarray, np.ndarray, list[int]]:
        """Graded labels per impression = max event label. Only requests with >=1 positive are informative."""
        rows = self.db.execute("""
            SELECT i.request_id, i.features,
                   COALESCE(MAX(CASE e.event WHEN 'booked' THEN 2 WHEN 'thumbs_up' THEN 1 ELSE 0 END), 0)
            FROM impressions i LEFT JOIN events e ON e.request_id=i.request_id AND e.provider_id=i.provider_id
            GROUP BY i.request_id, i.provider_id ORDER BY i.request_id, i.rank""").fetchall()
        by_req: dict[str, list] = {}
        for rid, feats, lab in rows:
            by_req.setdefault(rid, []).append((json.loads(feats), lab))
        X, y, groups = [], [], []
        for items in by_req.values():
            if not any(l > 0 for _, l in items):
                continue
            groups.append(len(items))
            for f, l in items:
                X.append([f[n] for n in FEATURES])
                y.append(l)
        return np.array(X, dtype=np.float32).reshape(-1, len(FEATURES)), np.array(y), groups
