"""Turn structured records into the text that gets embedded."""
from __future__ import annotations

from ..data import reference as R
from ..data.schemas import MatchRequest, Patient, Provider


def provider_text(p: Provider) -> str:
    top = sorted(p.condition_volume, key=p.condition_volume.get, reverse=True)[:6]
    conds = "; ".join(f"{R.CONDITIONS[c]['name']} ({', '.join(R.CONDITIONS[c]['symptoms'][:3])})" for c in top)
    mix = max(p.panel_age_mix, key=p.panel_age_mix.get)
    return (
        f"{p.specialty}{' - ' + p.subspecialty if p.subspecialty else ''} ({p.type}). "
        f"Treats: {conds}. Panel mostly {mix} patients, complexity {p.panel_complexity:.1f}. {p.bio}"
    )


def patient_summary(p: Patient) -> str:
    conds = ", ".join(c["name"] for c in p.conditions) or "no chronic conditions"
    meds = ", ".join(p.medications) or "none"
    seen = sorted({e["specialty"] for e in p.encounters})
    return (
        f"{p.age}-year-old {'female' if p.sex == 'F' else 'male'}. Conditions: {conds}. "
        f"Medications: {meds}. Previously seen by: {', '.join(seen) or 'none'}."
    )


def query_text(patient: Patient, req: MatchRequest) -> str:
    parts = []
    if req.symptoms:
        parts.append("Symptoms: " + ", ".join(req.symptoms) + ".")
    if req.specialties:
        parts.append("Wants: " + ", ".join(req.specialties) + ".")
    if req.raw_text:
        parts.append(req.raw_text)
    parts.append("Patient background: " + patient_summary(patient))
    return " ".join(parts)
