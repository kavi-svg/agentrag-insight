from django.contrib import admin

from .models import Chunk, Document, QueryLog


@admin.register(Document)
class DocumentAdmin(admin.ModelAdmin):
    list_display = ("title", "source", "created_at")
    search_fields = ("title", "source")


@admin.register(Chunk)
class ChunkAdmin(admin.ModelAdmin):
    list_display = ("document", "chunk_index", "token_count", "embedding_model")
    exclude = ("embedding",)


@admin.register(QueryLog)
class QueryLogAdmin(admin.ModelAdmin):
    list_display = ("question", "intent", "confidence", "abstained", "latency_ms", "created_at")
    list_filter = ("intent", "abstained")
