import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spf.data.gen_patients import generate_patients  # noqa: E402
from spf.data.gen_providers import generate_providers  # noqa: E402
from spf.embeddings.base import HashingEmbedder  # noqa: E402
from spf.matcher import Matcher  # noqa: E402
from spf.ranking.heuristic import HeuristicRanker  # noqa: E402
from spf.runtime import build_index  # noqa: E402


@pytest.fixture(scope="session")
def world():
    providers = generate_providers(400, seed=1)
    patients = generate_patients(providers, 60, seed=2)
    emb = HashingEmbedder()
    matcher = Matcher(providers, build_index(providers, emb), emb, HeuristicRanker())
    return matcher, providers, patients
