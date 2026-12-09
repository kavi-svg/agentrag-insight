"""Idempotent document ingestion: hash -> chunk -> embed -> bulk insert (single transaction)."""
from __future__ import annotations

import hashlib
from pathlib import Path

from django.conf import settings
from django.db import transaction

from insight.models import Chunk, Document

from .embeddings import get_embedder
from .text import chunk_text, tokenize


def ingest_text(title: str, text: str, source: str = "") -> tuple[Document, bool]:
    """Returns (document, created). Re-ingesting identical content is a no-op."""
    text = text.strip()
    if not text:
        raise ValueError("document text is empty")
    digest = hashlib.sha256(text.encode()).hexdigest()
    existing = Document.objects.filter(content_hash=digest).first()
    if existing:
        return existing, False
    cfg = settings.RAG
    embedder = get_embedder()
    pieces = chunk_text(text, cfg["CHUNK_WORDS"], cfg["CHUNK_OVERLAP_SENTENCES"])
    with transaction.atomic():
        doc = Document.objects.create(title=title[:255], source=source[:500], content_hash=digest)
        Chunk.objects.bulk_create(
            Chunk(
                document=doc,
                chunk_index=i,
                text=p,
                token_count=len(tokenize(p)),
                embedding=embedder.embed(p).astype("float32").tobytes(),
                embedding_model=embedder.name,
            )
            for i, p in enumerate(pieces)
        )
    return doc, True


def ingest_directory(path: str | Path) -> dict[str, int]:
    stats = {"created": 0, "skipped": 0}
    for f in sorted(Path(path).glob("*.txt")) + sorted(Path(path).glob("*.md")):
        title = f.stem.replace("_", " ").replace("-", " ").title()
        _, created = ingest_text(title, f.read_text(encoding="utf-8"), source=str(f))
        stats["created" if created else "skipped"] += 1
    return stats
