"""Deterministic hard constraints. The LLM never decides these."""
from __future__ import annotations

import numpy as np

from ..config import DEFAULT_MAX_DISTANCE_MILES
from ..data.schemas import MatchRequest, Patient, Provider
from .geo import haversine_miles


def origin(patient: Patient, req: MatchRequest) -> tuple[float, float]:
    if req.lat is not None and req.lon is not None:
        return req.lat, req.lon
    return patient.lat, patient.lon


def distances(providers: list[Provider], patient: Patient, req: MatchRequest) -> np.ndarray:
    lat, lon = origin(patient, req)
    return haversine_miles(lat, lon, np.array([p.lat for p in providers]), np.array([p.lon for p in providers]))


def filter_steps(providers: list[Provider], patient: Patient, req: MatchRequest,
                 dist: np.ndarray, radius_scale: float = 1.0) -> list[tuple[str, np.ndarray]]:
    """One (label, pass-mask) pair per active hard constraint. Also drives the reviewer funnel."""
    max_d = (req.max_distance_miles or DEFAULT_MAX_DISTANCE_MILES) * radius_scale

    def mask(ok) -> np.ndarray:
        return np.array([ok(p) for p in providers], dtype=bool)

    tele = mask(lambda p: req.telehealth_ok and p.telehealth)
    steps = [
        ("Accepting new patients (or your PCP)", mask(lambda p: p.accepting_new or p.id == patient.pcp_id)),
        (f"Accepts {patient.insurance}", mask(lambda p: not patient.insurance or patient.insurance in p.insurances)),
        (f"Within {max_d:g} miles" + (" or telehealth" if req.telehealth_ok else ""), (dist <= max_d) | tele),
    ]
    if req.specialties:
        steps.append(("Specialty: " + ", ".join(req.specialties), mask(lambda p: p.specialty in req.specialties)))
    elif req.provider_types:
        steps.append(("Type: " + ", ".join(req.provider_types), mask(lambda p: p.type in req.provider_types)))
    hp = req.hard_prefs
    if hp.get("gender"):
        steps.append((f"Required gender: {hp['gender']}", mask(lambda p: p.gender == hp["gender"])))
    if hp.get("language") and hp["language"] != "English":
        steps.append((f"Required language: {hp['language']}", mask(lambda p: hp["language"] in p.languages)))
    if hp.get("race"):
        steps.append((f"Required race: {hp['race']}", mask(lambda p: p.race == hp["race"])))
    return steps


def hard_filter(providers: list[Provider], patient: Patient, req: MatchRequest,
                dist: np.ndarray, radius_scale: float = 1.0) -> np.ndarray:
    """Boolean mask of providers that satisfy every hard constraint."""
    out = np.ones(len(providers), dtype=bool)
    for _, m in filter_steps(providers, patient, req, dist, radius_scale):
        out &= m
    return out
