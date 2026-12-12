"""Per (patient, request, provider) feature vectors for ranking."""
from __future__ import annotations

import numpy as np

from ..config import DEFAULT_MAX_DISTANCE_MILES
from ..data import reference as R
from ..data.schemas import MatchRequest, Patient, Provider

FEATURES = [
    "sim_request", "sim_patient", "specialty_match", "cond_volume", "distance_miles", "distance_norm",
    "wait_days", "urgent_wait", "panel_open", "complexity_gap", "age_group_share", "continuity",
    "rating", "years", "pref_gender", "pref_language", "pref_race", "telehealth_match",
]
URGENCY = {"routine": 0.0, "soon": 1.0, "urgent": 2.0, "emergency": 3.0}


def age_group(age: int) -> str:
    return "child" if age < 18 else "senior" if age >= 65 else "adult"


def target_codes(patient: Patient, req: MatchRequest) -> set[str]:
    """ICD codes relevant to this request: symptom matches + patient conditions in requested specialties."""
    codes: set[str] = set()
    syms = [s.lower() for s in req.symptoms]
    for code in R.CONDITIONS:
        if any(s in t or t in s for s in syms for t in R.condition_terms(code)):
            codes.add(code)
    for c in patient.conditions:
        spec = R.CONDITIONS[c["code"]]["spec"]
        if not req.specialties or any(s in spec for s in req.specialties):
            codes.add(c["code"])
    return codes


SECONDARY_SPECIALTY_FIT = 0.4


def specialty_fit(specialty: str, wanted: list[str]) -> float:
    """1.0 for the first-choice specialty (`wanted` is ordered best first), lower for the others."""
    if not wanted:
        return 1.0
    if specialty not in wanted:
        return 0.0
    first = wanted[0]
    same_primary_care = first in R.PCP_SPECIALTIES and specialty in R.PCP_SPECIALTIES
    return 1.0 if specialty == first or same_primary_care else SECONDARY_SPECIALTY_FIT


def _pref(value: str | None, ok: bool) -> float:
    return 0.0 if not value else (1.0 if ok else -1.0)


def build_features(patient: Patient, req: MatchRequest, providers: list[Provider], dist: np.ndarray,
                   sim_request: np.ndarray, sim_patient: np.ndarray) -> np.ndarray:
    """Rows align with `providers`; `dist`, `sim_*` are already sliced to the same candidates."""
    prefs = {**req.soft_prefs, **req.hard_prefs}
    seen = {e["provider_id"] for e in patient.encounters}
    targets = target_codes(patient, req)
    max_d = req.max_distance_miles or DEFAULT_MAX_DISTANCE_MILES
    urg = URGENCY.get(req.urgency, 0.0)
    grp = age_group(patient.age)
    rows = []
    for i, p in enumerate(providers):
        vol = sum(p.condition_volume.get(c, 0) for c in targets)
        rows.append([
            sim_request[i],
            sim_patient[i],
            specialty_fit(p.specialty, req.specialties),
            float(np.log1p(vol)),
            float(dist[i]),
            float(dist[i] / max_d),
            float(p.next_available_days),
            urg * p.next_available_days,
            float(1 - min(p.panel_size / max(p.panel_capacity, 1), 1.0)),
            abs(patient.complexity - p.panel_complexity),
            p.panel_age_mix.get(grp, 0.0),
            1.0 if p.id in seen else 0.0,
            p.rating,
            float(p.years_in_practice),
            _pref(prefs.get("gender"), p.gender == prefs.get("gender")),
            _pref(prefs.get("language"), prefs.get("language") == "English" or prefs.get("language") in p.languages),
            _pref(prefs.get("race"), p.race == prefs.get("race")),
            1.0 if (req.telehealth_ok and p.telehealth) else 0.0,
        ])
    return np.array(rows, dtype=np.float32).reshape(len(providers), len(FEATURES))
