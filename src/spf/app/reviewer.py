"""Developer / reviewer tab: patient longitudinal record, pipeline trace and provider profiles."""
from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd
import streamlit as st

from spf import config
from spf.data import reference as R
from spf.data.schemas import Patient, Provider
from spf.embeddings.text_builders import patient_summary, provider_text, query_text
from spf.matcher import Matcher
from spf.retrieval.filters import distances, filter_steps
from spf.retrieval.geo import haversine_miles


def _table(rows: list[dict], empty: str) -> None:
    if rows:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    else:
        st.caption(empty)


def _patient_record(matcher: Matcher, patient: Patient) -> None:
    by_id = {p.id: p for p in matcher.providers}
    c = st.columns(4)
    c[0].metric("Age / sex", f"{patient.age} / {patient.sex}")
    c[1].metric("Complexity (0-1)", f"{patient.complexity:.2f}")
    c[2].metric("Conditions", len(patient.conditions))
    c[3].metric("Encounters", len(patient.encounters))
    pcp = by_id.get(patient.pcp_id)
    st.write(f"**{patient.name}** ({patient.id}) · {patient.race} · speaks {patient.language} · {patient.metro} "
             f"({patient.lat:.3f}, {patient.lon:.3f}) · {patient.insurance}")
    st.write(f"PCP: {pcp.name + ' (' + pcp.id + ')' if pcp else 'none'} · "
             f"Saved preferences: {patient.preferences or 'none'}")

    st.markdown("**Conditions**")
    _table([{"ICD-10": x["code"], "Condition": x["name"], "Since": x["onset_year"]}
            for x in sorted(patient.conditions, key=lambda x: x["onset_year"])], "No chronic conditions.")
    st.markdown("**Medications**")
    st.write(", ".join(patient.medications) or "None")
    st.markdown("**Encounter history (newest first)**")
    _table([{"Date": e["date"], "Specialty": e["specialty"], "Reason": e["reason"],
             "Provider": by_id[e["provider_id"]].name if e["provider_id"] in by_id else "?",
             "Provider ID": e["provider_id"]}
            for e in sorted(patient.encounters, key=lambda e: e["date"], reverse=True)], "No encounters.")
    with st.expander("Text embedded for this patient"):
        st.write(patient_summary(patient))


def _trace(matcher: Matcher, patient: Patient, turn) -> list:
    """Show how the last request was processed. Returns all scored candidates, best first."""
    if turn is None:
        st.info("Send a message in the Patient view to see how it is processed.")
        return []
    req = turn.request
    st.markdown("**Structured request** (output of intake)")
    st.json(asdict(req), expanded=False)
    if turn.emergency:
        st.warning("Emergency triage triggered, so no matching was run.")
        return []
    if req.clarifying_question and not turn.ranked and not (req.specialties or req.symptoms):
        st.warning("Intake asked a follow-up question, so no matching was run.")
        return []

    with st.expander("Query text sent to the embedding model"):
        st.write(query_text(patient, req))

    cands = matcher.candidates(patient, req)
    dist = distances(matcher.providers, patient, req)
    # candidates() may have doubled the radius; mirror that in the funnel
    widened = any("widened" in n for n in cands.notes)
    left = np.ones(len(matcher.providers), dtype=bool)
    funnel = [{"Step": "All providers", "Remaining": len(matcher.providers)}]
    for label, m in filter_steps(matcher.providers, patient, req, dist, 2.0 if widened else 1.0):
        left &= m
        funnel.append({"Step": label, "Remaining": int(left.sum())})
    funnel.append({"Step": f"Vector retrieval (top {config.RETRIEVE_K})", "Remaining": len(cands.providers)})
    funnel.append({"Step": "Shown to patient", "Remaining": len(turn.ranked)})
    st.markdown("**Candidate funnel**")
    _table(funnel, "")
    for n in cands.notes:
        st.caption(n)
    if not cands.providers:
        return []

    scores = matcher.ranker.score(cands.X)
    order = np.argsort(-scores)
    ranked = [(cands.providers[i], float(scores[i]), cands.X[i]) for i in order]
    st.markdown(f"**All candidates with model features** (ranker: {matcher.ranker.name})")
    from spf.features.builder import FEATURES

    _table([{"Rank": r + 1, "Provider": p.name, "ID": p.id, "Specialty": p.specialty, "Score": round(s, 3),
             **{f: round(float(v), 3) for f, v in zip(FEATURES, x)}}
            for r, (p, s, x) in enumerate(ranked)], "")
    if hasattr(matcher.ranker, "feature_importance"):
        with st.expander("Global feature importance (XGBoost)"):
            imp = pd.Series(matcher.ranker.feature_importance()).sort_values(ascending=False)
            st.bar_chart(imp, horizontal=True)
    return ranked


def _provider_profile(matcher: Matcher, patient: Patient, ranked: list) -> None:
    ranked_ids = [p.id for p, _, _ in ranked]
    scope = st.radio("Choose from", ["Last request's candidates", "All providers"], horizontal=True,
                     index=0 if ranked_ids else 1)
    by_id = {p.id: p for p in matcher.providers}
    ids = ranked_ids if scope == "Last request's candidates" else list(by_id)
    if not ids:
        st.caption("No candidates yet. Send a request, or switch to All providers.")
        return

    def label(i: str) -> str:
        p = by_id[i]
        prefix = f"#{ranked_ids.index(i) + 1} · " if i in ranked_ids else ""
        return f"{prefix}{p.name} · {p.specialty} · {p.metro} ({i})"

    p: Provider = by_id[st.selectbox("Provider", ids, format_func=label)]
    seen = [e for e in patient.encounters if e["provider_id"] == p.id]
    st.write(f"**{p.name}** · {p.type} · {p.specialty}" + (f" / {p.subspecialty}" if p.subspecialty else ""))
    st.write(f"Gender {p.gender} · {p.race} · languages: {', '.join(['English'] + p.languages)} · "
             f"{p.years_in_practice} years · rated {p.rating:.2f}")
    st.write(f"{p.metro} · {float(haversine_miles(patient.lat, patient.lon, p.lat, p.lon)):.1f} mi from patient's home · "
             f"telehealth: {'yes' if p.telehealth else 'no'}")
    st.write(f"Insurance: {', '.join(p.insurances)}")
    st.write(f"History with this patient: {len(seen)} encounter(s)" + (f", latest {max(e['date'] for e in seen)}" if seen else ""))

    st.markdown("**Panel and availability**")
    c = st.columns(4)
    c[0].metric("Panel size", f"{p.panel_size} / {p.panel_capacity}")
    c[1].metric("Accepting new", "Yes" if p.accepting_new else "No")
    c[2].metric("Panel complexity", f"{p.panel_complexity:.2f}")
    c[3].metric("Next opening", f"{p.next_available_days} d")
    _table([{"Age group": k, "Share": f"{v:.0%}"} for k, v in p.panel_age_mix.items()], "")
    st.markdown("**Patients treated per year, by condition**")
    _table([{"ICD-10": code, "Condition": R.CONDITIONS[code]["name"], "Patients / year": n}
            for code, n in sorted(p.condition_volume.items(), key=lambda kv: -kv[1])], "No condition volume.")
    with st.expander("Text embedded for this provider"):
        st.write(provider_text(p))


def render(matcher: Matcher, patient: Patient, turn) -> None:
    st.caption("Internal view of synthetic data. Includes attributes and scores the patient view does not show.")
    record, trace, profile = st.tabs(["Patient record", "Last request trace", "Provider profile"])
    with record:
        _patient_record(matcher, patient)
    with trace:
        ranked = _trace(matcher, patient, turn)
    with profile:
        _provider_profile(matcher, patient, ranked)
