from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

try:  # optional
    from dotenv import load_dotenv

    load_dotenv(ROOT / ".env")
except Exception:  # pragma: no cover
    pass

DATA_DIR = Path(os.getenv("SPF_DATA_DIR", ROOT / "data"))
PROVIDERS_PATH = DATA_DIR / "providers.jsonl"
PATIENTS_PATH = DATA_DIR / "patients.jsonl"
INDEX_PATH = DATA_DIR / "provider_index.npz"
FEEDBACK_DB = DATA_DIR / "feedback.sqlite"
XGB_MODEL_PATH = DATA_DIR / "xgb_ranker.json"

EMBED_MODEL = os.getenv("SPF_EMBED_MODEL", "BAAI/bge-base-en-v1.5")
CLAUDE_MODEL = os.getenv("SPF_CLAUDE_MODEL", "claude-sonnet-5-5")

DEFAULT_MAX_DISTANCE_MILES = 25.0
RETRIEVE_K = 50
TOP_N = 10
