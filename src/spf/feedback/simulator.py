"""Synthetic feedback: a hidden utility function generates graded labels.

CAVEAT: labels are a function of the same features the ranker sees, so an XGBoost ranker beating the
heuristic here shows the learning loop works, NOT real-world lift. Real feedback must replace this.
"""
from __future__ import annotations

import numpy as np

from ..data import reference as R
from ..data.schemas import MatchRequest, Patient
from ..embeddings.text_builders import query_text
from ..features.builder import FEATURES
from ..matcher import Matcher

_I = {n: i for i, n in enumerate(FEATURES)}


def true_utility(X: np.ndarray) -> np.ndarray:
    """Hidden ground truth: nonlinear, with interactions the linear heuristic cannot capture."""
    f = lambda n: X[:, _I[n]]
    wait_pen = np.minimum(f("wait_days") / 30.0, 1.5) ** 1.5
    return (
        5.0 * f("specialty_match") + 5.0 * f("sim_request") + 2.0 * f("sim_patient") + 0.5 * f("cond_volume")
        - 1.6 * np.clip(f("distance_norm"), 0, 3) ** 0.7
        - 1.0 * wait_pen - 0.08 * np.minimum(f("urgent_wait"), 60) / 3.0
        + 1.5 * f("continuity") - 2.0 * f("complexity_gap") ** 1.5 + 1.0 * f("age_group_share")
        + 0.8 * (f("rating") - 4.0) + 1.2 * f("pref_gender") + 1.2 * f("pref_language")
        + 1.0 * f("pref_race") + 0.3 * f("telehealth_match") + 0.3 * f("panel_open") * f("rating")
    )


def grade(u: np.ndarray) -> np.ndarray:
    """Within-request quantile grades 0..3 (top 10% -> 3, next 20% -> 2, next 30% -> 1)."""
    ranks = np.argsort(np.argsort(-u)) / max(len(u), 1)
    return np.select([ranks < 0.1, ranks < 0.3, ranks < 0.6], [3, 2, 1], default=0)


def sample_request(rng: np.random.Generator, patient: Patient) -> MatchRequest:
    if patient.conditions and rng.random() < 0.7:
        cond = R.CONDITIONS[patient.conditions[rng.integers(len(patient.conditions))]["code"]]
    else:
        codes = [c for c, v in R.CONDITIONS.items() if v["ages"][0] <= patient.age <= v["ages"][1]
                 and v.get("sex", patient.sex) == patient.sex]
        cond = R.CONDITIONS[codes[rng.integers(len(codes))]]
    sym = cond["symptoms"][rng.integers(len(cond["symptoms"]))]
    req = MatchRequest(raw_text=f"I've been having {sym} and need to see someone.", symptoms=[sym],
                       urgency=str(rng.choice(["routine", "soon", "urgent"], p=[0.6, 0.25, 0.15])))
    if rng.random() < 0.7:
        req.specialties = list(cond["spec"][: int(rng.integers(1, 3))])
    req.max_distance_miles = float(rng.choice([10, 15, 25, 25, 40]))
    req.telehealth_ok = bool(rng.random() < 0.25)
    r = rng.random()
    if r < 0.12:
        req.hard_prefs["gender"] = str(rng.choice(["F", "M"]))
    elif r < 0.30:
        req.soft_prefs["gender"] = str(rng.choice(["F", "M"]))
    if patient.language != "English" and rng.random() < 0.5:
        req.soft_prefs["language"] = patient.language
    if rng.random() < 0.04:
        req.soft_prefs["race"] = patient.race
    return req


def build_dataset(matcher: Matcher, patients: list[Patient], n_requests: int, seed: int, noise: float = 0.35):
    """Returns X, noisy_labels (for training), true_labels (for eval), group_sizes, requests."""
    rng = np.random.default_rng(seed)
    reqs = [(patients[rng.integers(len(patients))],) for _ in range(n_requests)]
    reqs = [(p, sample_request(rng, p)) for (p,) in reqs]
    qvecs = matcher.embedder.encode_queries([query_text(p, r) for p, r in reqs])
    Xs, yn, yt, groups, kept = [], [], [], [], []
    for (p, r), q in zip(reqs, qvecs):
        c = matcher.candidates(p, r, q)
        if len(c.providers) < 5:
            continue
        u = true_utility(c.X)
        Xs.append(c.X)
        yt.append(grade(u))
        yn.append(grade(u + rng.normal(0, noise, size=len(u))))
        groups.append(len(u))
        kept.append((p, r))
    return np.vstack(Xs), np.concatenate(yn), np.concatenate(yt), groups, kept
