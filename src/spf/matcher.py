"""Retrieval + ranking pipeline (no LLM). Deterministic given data and ranker."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import config
from .data.schemas import MatchRequest, Patient, Provider
from .embeddings.base import Embedder
from .embeddings.text_builders import patient_summary, query_text
from .features.builder import FEATURES, build_features
from .ranking.base import Ranker
from .retrieval.filters import distances, hard_filter
from .retrieval.index import ProviderIndex


@dataclass
class RankedProvider:
    rank: int
    provider: Provider
    score: float
    features: dict[str, float]
    notes: list[str] = field(default_factory=list)


@dataclass
class Candidates:
    providers: list[Provider]
    X: np.ndarray
    notes: list[str]


class Matcher:
    def __init__(self, providers: list[Provider], index: ProviderIndex, embedder: Embedder, ranker: Ranker):
        assert index.ids == [p.id for p in providers], "index/provider mismatch; rebuild the index"
        self.providers, self.index, self.embedder, self.ranker = providers, index, embedder, ranker
        self._pat_vec: dict[str, np.ndarray] = {}

    def patient_vec(self, patient: Patient) -> np.ndarray:
        if patient.id not in self._pat_vec:
            self._pat_vec[patient.id] = self.embedder.encode_queries([patient_summary(patient)])[0]
        return self._pat_vec[patient.id]

    def candidates(self, patient: Patient, req: MatchRequest, qvec: np.ndarray | None = None,
                   k: int = config.RETRIEVE_K) -> Candidates:
        notes: list[str] = []
        dist_all = distances(self.providers, patient, req)
        mask = hard_filter(self.providers, patient, req, dist_all)
        if mask.sum() < 5 and not req.hard_prefs:
            mask = hard_filter(self.providers, patient, req, dist_all, radius_scale=2.0)
            if mask.sum():
                notes.append("Few options nearby, so the search radius was widened.")
        if mask.sum() == 0:
            return Candidates([], np.zeros((0, len(FEATURES)), np.float32), notes + ["No providers match your requirements."])
        if qvec is None:
            qvec = self.embedder.encode_queries([query_text(patient, req)])[0]
        idx, _ = self.index.search(qvec, mask, k)
        provs = [self.providers[i] for i in idx]
        sim_req = self.index.matrix[idx] @ qvec
        sim_pat = self.index.matrix[idx] @ self.patient_vec(patient)
        X = build_features(patient, req, provs, dist_all[idx], sim_req, sim_pat)
        return Candidates(provs, X, notes)

    def match(self, patient: Patient, req: MatchRequest, top_n: int = config.TOP_N,
              qvec: np.ndarray | None = None) -> list[RankedProvider]:
        c = self.candidates(patient, req, qvec)
        if not c.providers:
            return []
        scores = self.ranker.score(c.X)
        order = np.argsort(-scores)[:top_n]
        return [
            RankedProvider(r + 1, c.providers[i], float(scores[i]),
                           dict(zip(FEATURES, map(float, c.X[i]))), list(c.notes))
            for r, i in enumerate(order)
        ]


def reasons(rp: RankedProvider, req: MatchRequest) -> list[str]:
    """Grounded, deterministic facts about why a provider ranked well (also fed to the LLM explainer)."""
    from .data import reference as R

    p, f = rp.provider, rp.features
    out = []
    top = sorted(p.condition_volume, key=p.condition_volume.get, reverse=True)[:2]
    if top:
        out.append(f"{p.specialty}{' (' + p.subspecialty + ')' if p.subspecialty else ''}; experienced with "
                   + " and ".join(R.CONDITIONS[c]["name"].lower() for c in top))
    out.append(f"{f['distance_miles']:.1f} miles away; next opening in ~{int(f['wait_days'])} days"
               + (" (telehealth available)" if p.telehealth else ""))
    if f["continuity"]:
        out.append("you have seen this provider before")
    if f["age_group_share"] >= 0.5:
        out.append("panel is mostly patients in your age group")
    if f["complexity_gap"] <= 0.15:
        out.append("panel complexity is similar to your care needs")
    if f["panel_open"] >= 0.25:
        out.append("has room in their panel")
    prefs = {**req.soft_prefs, **req.hard_prefs}
    if prefs.get("gender") and f["pref_gender"] > 0:
        out.append("matches your gender preference")
    if prefs.get("language") and prefs["language"] != "English" and f["pref_language"] > 0:
        out.append(f"speaks {prefs['language']}")
    if prefs.get("race") and f["pref_race"] > 0:
        out.append("matches your stated preference")
    out.append(f"rated {p.rating:.1f}/5, {p.years_in_practice} years in practice")
    return out
