from django.db import models


class Document(models.Model):
    title = models.CharField(max_length=255)
    source = models.CharField(max_length=500, blank=True)
    content_hash = models.CharField(max_length=64, unique=True)  # SHA-256 -> idempotent ingestion
    created_at = models.DateTimeField(auto_now_add=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.title


class Chunk(models.Model):
    document = models.ForeignKey(Document, on_delete=models.CASCADE, related_name="chunks")
    chunk_index = models.PositiveIntegerField()
    text = models.TextField()
    token_count = models.PositiveIntegerField(default=0)
    embedding = models.BinaryField()  # float32 vector bytes
    embedding_model = models.CharField(max_length=64, db_index=True)

    class Meta:
        unique_together = [("document", "chunk_index")]
        ordering = ["document_id", "chunk_index"]

    def __str__(self):
        return f"{self.document_id}#{self.chunk_index}"


class QueryLog(models.Model):
    """Every agent run is persisted: plan, citations, validation, and per-agent trace."""

    question = models.TextField()
    answer = models.TextField()
    intent = models.CharField(max_length=32)
    plan = models.JSONField(default=list)
    citations = models.JSONField(default=list)
    trace = models.JSONField(default=list)
    groundedness = models.FloatField(default=0.0)
    confidence = models.FloatField(default=0.0)
    abstained = models.BooleanField(default=False)
    latency_ms = models.FloatField(default=0.0)
    created_at = models.DateTimeField(auto_now_add=True, db_index=True)

    class Meta:
        ordering = ["-created_at"]

    def __str__(self):
        return self.question[:60]
