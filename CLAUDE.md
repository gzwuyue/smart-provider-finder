# Smart Provider Finder

Agent that matches a patient's chat request to ranked providers (PCP/specialist/surgeon) using
patient + provider embeddings, hard-filter + vector retrieval, and a ranker (heuristic -> XGBoost from feedback).

- Synthetic data only (no PHI). Data lives in `data/` (gitignored); regenerate with `scripts/generate_data.py`.
- Hard constraints (specialty, insurance, accepting-new, distance, stated hard prefs) are enforced in code, never by the LLM.
- Demographic preferences are used only when the patient states them; never inferred.
- Claude (intake + explanations) is optional at runtime: keyword fallback exists so tests/demo work offline.
- Run tests: `python -m pytest`. Run UI: `streamlit run src/spf/app/chat.py`.
- Synthetic-feedback XGBoost gains are circular (labels come from a hidden utility); say so in any report.
