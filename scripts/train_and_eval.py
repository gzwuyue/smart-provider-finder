"""Simulate feedback, train the XGBoost ranker, and compare rankers on held-out requests.

Usage: python scripts/train_and_eval.py [--train 1500] [--test 400] [--no-save]
Also mixes in real feedback from data/feedback.sqlite if present.
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spf import config  # noqa: E402
from spf.eval.metrics import mean_ndcg, ndcg_at_k  # noqa: E402
from spf.feedback.simulator import build_dataset, true_utility, grade  # noqa: E402
from spf.ranking.heuristic import DistanceRanker, HeuristicRanker, RandomRanker  # noqa: E402
from spf.ranking.xgb_ranker import XGBRanker  # noqa: E402
from spf.retrieval.filters import distances  # noqa: E402
from spf.runtime import load_matcher  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--train", type=int, default=1500)
ap.add_argument("--test", type=int, default=400)
ap.add_argument("--no-save", action="store_true")
a = ap.parse_args()

matcher, patients = load_matcher(use_xgb=False)
print(f"embedder={matcher.embedder.name}  providers={len(matcher.providers)}  patients={len(patients)}")

Xtr, ytr, _, gtr, _ = build_dataset(matcher, patients, a.train, seed=101)
Xte, _, yte, gte, kept = build_dataset(matcher, patients, a.test, seed=202)
print(f"train rows={len(Xtr)} groups={len(gtr)} | test rows={len(Xte)} groups={len(gte)}")

if config.FEEDBACK_DB.exists():
    from spf.feedback.store import FeedbackStore

    Xr, yr, gr = FeedbackStore().training_data()
    if len(gr):
        Xtr, ytr, gtr = np.vstack([Xtr, Xr]), np.concatenate([ytr, yr]), gtr + gr
        print(f"added {len(gr)} real-feedback requests")

xgb = XGBRanker().fit(Xtr, ytr, gtr)
rankers = [RandomRanker(), DistanceRanker(), HeuristicRanker(), xgb]
print("\nHeld-out NDCG (vs noiseless hidden utility; SYNTHETIC labels, so gains are circular):")
print(f"{'ranker':<16}{'NDCG@5':>8}{'NDCG@10':>9}")
for r in rankers:
    print(f"{r.name:<16}{mean_ndcg(r, Xte, yte, gte, 5):>8.3f}{mean_ndcg(r, Xte, yte, gte, 10):>9.3f}")

# retrieval recall@K: are the true top-5 (among ALL hard-filtered providers) inside the retrieved top-K?
rec, viol = [], 0
for p, r in kept[:150]:
    c = matcher.candidates(p, r, k=10**6)
    u = true_utility(c.X)
    top5 = {c.providers[i].id for i in np.argsort(-u)[:5]}
    got = {x.id for x in c.providers[: config.RETRIEVE_K]}
    rec.append(len(top5 & got) / max(len(top5), 1))
    # hard-constraint check on the actually returned list
    for rp in matcher.match(p, r):
        pr = rp.provider
        if (r.hard_prefs.get("gender") and pr.gender != r.hard_prefs["gender"]) or (
            r.specialties and pr.specialty not in r.specialties) or (p.insurance not in pr.insurances):
            viol += 1
print(f"\nretrieval recall@{config.RETRIEVE_K} of true top-5: {np.mean(rec):.3f}")
print(f"hard-constraint violations in returned lists: {viol}")
print("\ntop XGBoost feature importances:")
for k, v in sorted(xgb.feature_importance().items(), key=lambda kv: -kv[1])[:8]:
    print(f"  {k:<18}{v:.3f}")

if not a.no_save:
    xgb.save(config.XGB_MODEL_PATH)
    print(f"\nsaved model -> {config.XGB_MODEL_PATH}")
