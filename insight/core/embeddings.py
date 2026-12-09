"""Embedding backends.

`HashingEmbedder` is a dependency-free, deterministic embedder (signed feature hashing over
unigrams + bigrams, sub-linear TF, L2-normalised). It lets the whole system run offline in CI.
`SBertEmbedder` swaps in a neural embedding model when sentence-transformers is installed.
"""
from __future__ import annotations

import math
import zlib
from collections import Counter
from functools import lru_cache

import numpy as np

from .text import tokenize


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim
        self.name = f"hashing-{dim}"

    def embed(self, text: str) -> np.ndarray:
        tokens = tokenize(text)
        feats = Counter(tokens)
        for a, b in zip(tokens, tokens[1:]):
            feats[f"{a}_{b}"] += 0.5  # bigrams carry phrase information at half weight
        vec = np.zeros(self.dim, dtype=np.float32)
        for feat, tf in feats.items():
            h = zlib.crc32(feat.encode())
            sign = 1.0 if (h >> 16) & 1 else -1.0
            weight = 1.0 + math.log(tf) if tf >= 1 else tf  # sub-linear TF
            vec[h % self.dim] += sign * weight
        norm = np.linalg.norm(vec)
        return vec / norm if norm else vec


class SBertEmbedder:
    def __init__(self, model_name: str = "sentence-transformers/all-MiniLM-L6-v2"):
        from sentence_transformers import SentenceTransformer  # optional dependency

        self._model = SentenceTransformer(model_name)
        self.name = f"sbert-{model_name.split('/')[-1]}"
        self.dim = self._model.get_sentence_embedding_dimension()

    def embed(self, text: str) -> np.ndarray:
        v = self._model.encode(text, normalize_embeddings=True)
        return np.asarray(v, dtype=np.float32)


@lru_cache(maxsize=4)
def _build(backend: str):
    if backend == "sbert":
        return SBertEmbedder()
    return HashingEmbedder()


def get_embedder():
    from django.conf import settings

    return _build(settings.RAG["EMBEDDING_BACKEND"])
