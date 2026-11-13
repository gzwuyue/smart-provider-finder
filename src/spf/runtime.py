"""Load data + index + ranker into a ready Matcher."""
from __future__ import annotations

from . import config
from .data.schemas import load_patients, load_providers
from .embeddings.base import get_embedder
from .embeddings.text_builders import provider_text
from .matcher import Matcher
from .ranking.heuristic import HeuristicRanker
from .retrieval.index import ProviderIndex


def build_index(providers, embedder) -> ProviderIndex:
    vecs = embedder.encode_docs([provider_text(p) for p in providers])
    return ProviderIndex([p.id for p in providers], vecs, embedder.name)


def load_matcher(use_xgb: bool = True) -> tuple[Matcher, list]:
    providers = load_providers(config.PROVIDERS_PATH)
    patients = load_patients(config.PATIENTS_PATH)
    index = ProviderIndex.load(config.INDEX_PATH)
    embedder = get_embedder(index.model_name if index.model_name.startswith("hash") else config.EMBED_MODEL)
    ranker = HeuristicRanker()
    if use_xgb and config.XGB_MODEL_PATH.exists():
        from .ranking.xgb_ranker import XGBRanker

        ranker = XGBRanker.load(config.XGB_MODEL_PATH)
    return Matcher(providers, index, embedder, ranker), patients
