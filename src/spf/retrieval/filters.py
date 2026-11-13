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


def hard_filter(providers: list[Provider], patient: Patient, req: MatchRequest,
                dist: np.ndarray, radius_scale: float = 1.0) -> np.ndarray:
    """Boolean mask of providers that satisfy every hard constraint."""
    max_d = (req.max_distance_miles or DEFAULT_MAX_DISTANCE_MILES) * radius_scale
    mask = np.ones(len(providers), dtype=bool)
    for i, p in enumerate(providers):
        if not p.accepting_new and p.id != patient.pcp_id:
            mask[i] = False
            continue
        if patient.insurance and patient.insurance not in p.insurances:
            mask[i] = False
            continue
        if dist[i] > max_d and not (req.telehealth_ok and p.telehealth):
            mask[i] = False
            continue
        if req.specialties:
            if p.specialty not in req.specialties:
                mask[i] = False
                continue
        elif req.provider_types and p.type not in req.provider_types:
            mask[i] = False
            continue
        hp = req.hard_prefs
        if hp.get("gender") and p.gender != hp["gender"]:
            mask[i] = False
        elif hp.get("language") and hp["language"] != "English" and hp["language"] not in p.languages:
            mask[i] = False
        elif hp.get("race") and p.race != hp["race"]:
            mask[i] = False
    return mask
