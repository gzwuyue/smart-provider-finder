# Smart Provider Finder

A chat agent that matches a patient to the best-fit providers (PCP, specialist, surgeon). It uses the patient's
longitudinal record, provider profiles and panels, distance, availability and any preferences the patient states.
**All data is synthetic. Not medical advice.**

## How it works
```
chat -> triage (red flags) -> intake (Claude tool-use -> structured request; keyword fallback offline)
     -> hard filters (specialty, insurance, accepting-new, distance, stated hard prefs)  [code, never the LLM]
     -> vector retrieval over provider embeddings (query = request + patient summary) -> top-50
     -> features (embedding sims, condition volume, distance, wait, panel fit, continuity, rating, stated prefs)
     -> ranker (heuristic v0 | XGBoost LambdaMART trained on feedback) -> top-10
     -> explanations (Claude, grounded in computed facts; template fallback)
```
- Demographic preferences (gender/language/race) are used **only when the patient states them**.
- Embeddings are open-source and local (`BAAI/bge-base-en-v1.5` by default; set `SPF_EMBED_MODEL`).
  Other candidates: `e5-base-v2`, `nomic-embed-text-v1.5`, `NeuML/pubmedbert-base-embeddings`, `ncbi/MedCPT`.
- Claude is optional: without `ANTHROPIC_API_KEY` the app uses keyword intake and template explanations.

## Quick start
```bash
pip install -e ".[dev]"
python scripts/generate_data.py            # synthetic providers + patients + embedding index (use --embed hash to stay offline)
python scripts/train_and_eval.py           # simulate feedback, train XGBoost, compare rankers, check constraints
streamlit run src/spf/app/chat.py          # chat UI with feedback buttons
python -m pytest                           # tests
```
Copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` to enable Claude.

## Feedback loop
The UI logs impressions and 👍 / 👎 / 📅 Book events to `data/feedback.sqlite`. `scripts/train_and_eval.py` mixes real
feedback with simulated feedback and retrains; the app loads `data/xgb_ranker.json` automatically if present.

## Caveat on results
Simulated labels come from a hidden utility of the same features the ranker sees, so XGBoost's gain over the heuristic
there shows the learning loop works, not real-world lift. Replace with real feedback before drawing conclusions.
Also add a fairness audit (exposure by provider gender/race) before any real use.

## Public data
Synthea (patients) and CMS NPPES (provider taxonomy/locations) are public; adapters are not built yet. The generator
is self-contained so the project runs offline.
