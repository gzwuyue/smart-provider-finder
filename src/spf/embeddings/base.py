from __future__ import annotations

import hashlib
import re
import warnings
from typing import Protocol

import numpy as np


class Embedder(Protocol):
    name: str

    def encode_docs(self, texts: list[str]) -> np.ndarray: ...
    def encode_queries(self, texts: list[str]) -> np.ndarray: ...


def _normalize(m: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(m, axis=1, keepdims=True)
    return m / np.clip(n, 1e-9, None)


class HashingEmbedder:
    """Offline bag-of-words/bigram hashing embedder. For tests and demos without model downloads."""

    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hash-{dim}"

    def _one(self, text: str) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        toks = re.findall(r"[a-z0-9]+", text.lower())
        feats = toks + [a + "_" + b for a, b in zip(toks, toks[1:])]
        for f in feats:
            h = int(hashlib.md5(f.encode()).hexdigest()[:8], 16)
            v[h % self.dim] += 1.0 if (h >> 31) & 1 else -1.0
        return v

    def encode_docs(self, texts):
        return _normalize(np.stack([self._one(t) for t in texts]))

    encode_queries = encode_docs


class SentenceTransformerEmbedder:
    """Open-source local embedder (e.g. BAAI/bge-base-en-v1.5, MedCPT, pubmedbert)."""

    QUERY_PREFIX = {
        "bge": "Represent this sentence for searching relevant passages: ",
        "e5": "query: ",
    }
    DOC_PREFIX = {"e5": "passage: "}

    def __init__(self, model_name: str):
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name)
        key = "bge" if "bge" in model_name.lower() else "e5" if "e5" in model_name.lower() else None
        self.qp = self.QUERY_PREFIX.get(key, "")
        self.dp = self.DOC_PREFIX.get(key, "")

    def _enc(self, texts, prefix):
        return self.model.encode([prefix + t for t in texts], normalize_embeddings=True,
                                 show_progress_bar=False, batch_size=64).astype(np.float32)

    def encode_docs(self, texts):
        return self._enc(texts, self.dp)

    def encode_queries(self, texts):
        return self._enc(texts, self.qp)


def get_embedder(name: str) -> Embedder:
    if name.startswith("hash"):
        return HashingEmbedder()
    try:
        return SentenceTransformerEmbedder(name)
    except Exception as e:  # pragma: no cover
        warnings.warn(f"Could not load '{name}' ({e}); falling back to hashing embedder.")
        return HashingEmbedder()
