"""Vector search over chunk embeddings stored in the SQL database.

Embeddings live in the `Chunk.embedding` column; search is an exact cosine scan with NumPy.
That is fast for tens of thousands of chunks; swap this module for pgvector / FAISS beyond that
(the rest of the system only depends on `search()` and `index_chunks()`).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np

from .embeddings import get_embedder


@dataclass
class Hit:
    chunk_id: int
    document_id: int
    document: str
    chunk_index: int
    score: float
    text: str

    def as_dict(self) -> dict:
        return asdict(self)


def search(query: str, k: int = 5, embedder=None) -> list[Hit]:
    from insight.models import Chunk

    emb = embedder or get_embedder()
    rows = list(Chunk.objects.filter(embedding_model=emb.name).values_list("id", "embedding"))
    if not rows:
        return []
    ids = [r[0] for r in rows]
    matrix = np.vstack([np.frombuffer(bytes(r[1]), dtype=np.float32) for r in rows])
    scores = matrix @ emb.embed(query)
    order = np.argsort(-scores)[:k]
    chunks = Chunk.objects.select_related("document").in_bulk([ids[i] for i in order])
    hits = []
    for i in order:
        c = chunks[ids[i]]
        hits.append(Hit(c.id, c.document_id, c.document.title, c.chunk_index, round(float(scores[i]), 4), c.text))
    return hits
