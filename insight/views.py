import json
from functools import lru_cache

from django.db.models import Avg, Count
from django.db.models.functions import TruncDate
from django.http import JsonResponse
from django.shortcuts import render
from django.views.decorators.csrf import csrf_exempt
from django.views.decorators.http import require_GET, require_POST

from .core.agents import AgentOrchestrator
from .core.ingestion import ingest_text
from .models import Chunk, Document, QueryLog


@lru_cache(maxsize=1)
def _orchestrator() -> AgentOrchestrator:
    return AgentOrchestrator()


def _body(request) -> dict:
    try:
        data = json.loads(request.body or b"{}")
    except json.JSONDecodeError:
        raise ValueError("body must be valid JSON")
    if not isinstance(data, dict):
        raise ValueError("body must be a JSON object")
    return data


def index(request):
    return render(request, "insight/index.html")


@require_GET
def health(request):
    return JsonResponse({"status": "ok", "documents": Document.objects.count(), "chunks": Chunk.objects.count()})


@csrf_exempt
@require_POST
def ingest(request):
    try:
        data = _body(request)
        title, text = str(data.get("title", "")).strip(), str(data.get("text", ""))
        if not title:
            raise ValueError("'title' is required")
        doc, created = ingest_text(title, text, source=str(data.get("source", "api")))
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse(
        {"id": doc.id, "title": doc.title, "chunks": doc.chunks.count(), "created": created},
        status=201 if created else 200,
    )


@require_GET
def documents(request):
    rows = Document.objects.annotate(n_chunks=Count("chunks")).values("id", "title", "source", "n_chunks", "created_at")
    return JsonResponse({"documents": list(rows)})


@csrf_exempt
@require_POST
def ask(request):
    try:
        question = str(_body(request).get("question", "")).strip()
        if len(question) < 3:
            raise ValueError("'question' must be at least 3 characters")
        if len(question) > 1000:
            raise ValueError("'question' must be at most 1000 characters")
    except ValueError as exc:
        return JsonResponse({"error": str(exc)}, status=400)
    return JsonResponse(_orchestrator().ask(question))


@require_GET
def analytics(request):
    logs = QueryLog.objects
    totals = logs.aggregate(
        queries=Count("id"), avg_latency_ms=Avg("latency_ms"), avg_confidence=Avg("confidence"), avg_groundedness=Avg("groundedness")
    )
    abstained = logs.filter(abstained=True).count()
    by_intent = list(logs.values("intent").annotate(n=Count("id")).order_by("-n"))
    per_day = list(logs.annotate(day=TruncDate("created_at")).values("day").annotate(n=Count("id")).order_by("day"))
    q = totals["queries"] or 0
    return JsonResponse(
        {
            "queries": q,
            "abstain_rate": round(abstained / q, 3) if q else 0.0,
            "avg_latency_ms": round(totals["avg_latency_ms"] or 0, 2),
            "avg_confidence": round(totals["avg_confidence"] or 0, 3),
            "avg_groundedness": round(totals["avg_groundedness"] or 0, 3),
            "by_intent": by_intent,
            "per_day": [{"day": str(r["day"]), "n": r["n"]} for r in per_day],
        }
    )
