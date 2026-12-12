"""Streamlit chat UI.  Run: streamlit run src/spf/app/chat.py"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import streamlit as st  # noqa: E402

from spf.agent import claude_agent  # noqa: E402
from spf.agent.chat import ChatAgent  # noqa: E402
from spf.app import reviewer  # noqa: E402
from spf.feedback.store import FeedbackStore  # noqa: E402
from spf.runtime import load_matcher  # noqa: E402

st.set_page_config(page_title="Smart Provider Finder", page_icon="🩺", layout="wide")


@st.cache_resource
def _load():
    m, patients = load_matcher()
    return m, patients, FeedbackStore()


try:
    matcher, patients, store = _load()
except FileNotFoundError:
    st.error("No data found. Run `python scripts/generate_data.py` first.")
    st.stop()

with st.sidebar:
    st.header("Demo patient")
    by_id = {p.id: p for p in patients}
    pid = st.selectbox("Synthetic patient", list(by_id),
                       format_func=lambda i: f"{i} · {by_id[i].name}, {by_id[i].age}{by_id[i].sex}, {by_id[i].metro}")
    patient = by_id[pid]
    st.caption(f"Insurance: {patient.insurance}")
    st.caption("Conditions: " + (", ".join(c["name"] for c in patient.conditions) or "none"))
    if patient.preferences:
        st.caption(f"Saved preferences: {patient.preferences}")
    use_claude = st.toggle("Use Claude (intake + explanations)", value=claude_agent.available(),
                           disabled=not claude_agent.available(),
                           help="Needs ANTHROPIC_API_KEY. Off = keyword fallback.")
    st.caption(f"Ranker: {matcher.ranker.name} · Embedder: {matcher.embedder.name}")
    st.caption("Synthetic data only. Not medical advice.")
    if st.button("New conversation"):
        st.session_state.pop("agent", None)
        st.session_state.pop("log", None)
        st.rerun()

if st.session_state.get("agent_key") != (pid, use_claude) or "agent" not in st.session_state:
    st.session_state.agent = ChatAgent(matcher, patient, use_claude=use_claude)
    st.session_state.agent_key = (pid, use_claude)
    st.session_state.log = []

st.title("🩺 Smart Provider Finder")
st.caption("Describe your symptoms or the kind of doctor you need, plus any preferences (distance, gender, language).")


def _feedback(request_id: str, provider_id: str, event: str):
    store.log_event(request_id, provider_id, event)
    st.session_state.setdefault("sent", set()).add((request_id, provider_id, event))


def _render_turn(i: int, turn):
    st.write(turn.text)
    for r in turn.ranked:
        p = r.provider
        with st.container(border=True):
            st.markdown(f"**{r.rank}. {p.name}** · {p.specialty}" + (f" — {p.subspecialty}" if p.subspecialty else ""))
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Distance", f"{r.features['distance_miles']:.1f} mi")
            c2.metric("Next opening", f"{int(r.features['wait_days'])} d")
            c3.metric("Rating", f"{p.rating:.1f}")
            c4.metric("Accepting", "Yes" if p.accepting_new else "Existing only")
            st.write(turn.explanations.get(p.id, ""))
            b1, b2, b3 = st.columns(3)
            done = st.session_state.get("sent", set())
            for col, label, ev in [(b1, "👍 Helpful", "thumbs_up"), (b2, "👎 Not for me", "thumbs_down"), (b3, "📅 Book", "booked")]:
                col.button(label, key=f"{i}-{p.id}-{ev}", on_click=_feedback, args=(turn.request_id, p.id, ev),
                           disabled=(turn.request_id, p.id, ev) in done)


patient_tab, reviewer_tab = st.tabs(["Patient view", "Developer / reviewer view"])

with patient_tab:
    for i, (role, content) in enumerate(st.session_state.log):
        with st.chat_message(role):
            if role == "user":
                st.write(content)
            else:
                _render_turn(i, content)

    if prompt := st.chat_input("e.g. I have knee pain and want an orthopedist within 15 miles, preferably a woman"):
        st.session_state.log.append(("user", prompt))
        turn = st.session_state.agent.send(prompt)
        if turn.request_id:
            store.log_impressions(turn.request_id, patient.id, turn.ranked)
        st.session_state.log.append(("assistant", turn))
        st.rerun()

with reviewer_tab:
    last = next((c for role, c in reversed(st.session_state.log) if role == "assistant"), None)
    reviewer.render(matcher, patient, last)
