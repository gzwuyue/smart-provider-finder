"""Generate synthetic providers + patients, then build the embedding index.

Usage: python scripts/generate_data.py [--providers 1500] [--patients 800] [--embed bge|hash|<model name>]
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from spf import config  # noqa: E402
from spf.data.gen_patients import generate_patients  # noqa: E402
from spf.data.gen_providers import generate_providers  # noqa: E402
from spf.data.schemas import save_patients, save_providers  # noqa: E402
from spf.embeddings.base import get_embedder  # noqa: E402
from spf.runtime import build_index  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--providers", type=int, default=1500)
ap.add_argument("--patients", type=int, default=800)
ap.add_argument("--seed", type=int, default=7)
ap.add_argument("--embed", default=config.EMBED_MODEL, help="'hash' for the offline embedder")
a = ap.parse_args()

providers = generate_providers(a.providers, a.seed)
patients = generate_patients(providers, a.patients, a.seed + 4)
save_providers(providers, config.PROVIDERS_PATH)
save_patients(patients, config.PATIENTS_PATH)
print(f"wrote {len(providers)} providers, {len(patients)} patients -> {config.DATA_DIR}")

emb = get_embedder(a.embed)
build_index(providers, emb).save(config.INDEX_PATH)
print(f"built index with embedder: {emb.name}")
