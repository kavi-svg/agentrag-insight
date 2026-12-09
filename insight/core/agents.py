"""Multi-agent orchestration: Planner -> Retriever -> Analyst -> Validator.

Each agent reads/writes a shared `RunContext`; the orchestrator times every step and persists the
full trace to SQL (`QueryLog`) so every answer is auditable.
"""
from __future__ import annotations

import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any

from django.conf import settings

from .embeddings import get_embedder
from .llm import get_llm
from .text import split_sentences, tokenize
from .tools import ToolRegistry, ToolValidationError, build_registry

log = logging.getLogger(__name__)

STATS_RE = re.compile(r"\b(how many|number of|count of|corpus|knowledge base|statistics|stats|list (all )?(the )?documents)\b", re.I)
COMPARE_RE = re.compile(
    r"(?:difference between|differences between|compare|comparison of)\s+(.+?)\s+(?:and|vs\.?|versus|with|to)\s+(.+?)[\s?.!]*$",
    re.I,
)
ABSTAIN_TEXT = "I don't have enough information in the indexed documents to answer that reliably."


@dataclass
class RunContext:
    question: str
    intent: str = "lookup"
    plan: list[dict[str, Any]] = field(default_factory=list)
    observations: list[dict[str, Any]] = field(default_factory=list)
    hits: list[dict[str, Any]] = field(default_factory=list)
    contexts: list[dict[str, Any]] = field(default_factory=list)
    stats: dict[str, Any] | None = None
    answer: str = ""
    abstained: bool = False
    validation: dict[str, Any] = field(default_factory=dict)
    trace: list[dict[str, Any]] = field(default_factory=list)


class PlannerAgent:
    """Rule-based intent router that emits a validated tool-call plan.
    (The registry exports Anthropic/OpenAI tool schemas, so this can be swapped for an LLM planner.)"""

    name = "planner"

    def run(self, ctx: RunContext) -> str:
        q = ctx.question.strip()
        k = settings.RAG["TOP_K"]
        m = COMPARE_RE.search(q)
        if STATS_RE.search(q):
            ctx.intent = "stats"
            ctx.plan = [{"tool": "corpus_stats", "args": {}}]
        elif m:
            ctx.intent = "compare"
            ctx.plan = [{"tool": "search_documents", "args": {"query": m.group(i).strip(), "k": 3}} for i in (1, 2)]
        else:
            ctx.intent = "lookup"
            ctx.plan = [{"tool": "search_documents", "args": {"query": q, "k": k}}]
        return f"intent={ctx.intent}, {len(ctx.plan)} tool call(s)"


class RetrieverAgent:
    name = "retriever"

    def __init__(self, registry: ToolRegistry):
        self.registry = registry

    def run(self, ctx: RunContext) -> str:
        best: dict[int, dict] = {}
        for step in ctx.plan:
            try:
                result = self.registry.call(step["tool"], step["args"])
            except ToolValidationError as exc:
                ctx.observations.append({"tool": step["tool"], "error": str(exc)})
                continue
            ctx.observations.append({"tool": step["tool"], "args": step["args"], "n_results": len(result) if isinstance(result, list) else 1})
            if step["tool"] == "corpus_stats":
                ctx.stats = result
            elif step["tool"] == "search_documents":
                for h in result:
                    h["sub_query"] = step["args"]["query"]
                    prev = best.get(h["chunk_id"])
                    if prev is None or h["score"] > prev["score"]:
                        best[h["chunk_id"]] = h
        ctx.hits = sorted(best.values(), key=lambda h: -h["score"])
        floor = settings.RAG["MIN_RETRIEVAL_SCORE"]
        ctx.hits = [h for h in ctx.hits if h["score"] >= floor]  # drop noise before generation
        return f"{len(ctx.hits)} passage(s) above score floor {floor}"


class AnalystAgent:
    name = "analyst"

    def __init__(self):
        self.embedder = get_embedder()
        self.llm = get_llm()

    def run(self, ctx: RunContext) -> str:
        if ctx.intent == "stats" and ctx.stats:
            s = ctx.stats
            top = ", ".join(f"{d['title']} ({d['chunks']})" for d in s["largest_documents"])
            ctx.answer = (
                f"The knowledge base holds {s['documents']} documents split into {s['chunks']} chunks "
                f"(~{s['tokens']} tokens, avg {s['avg_chunk_tokens']} per chunk). Largest by chunks: {top}."
            )
            return "answered from SQL aggregates"
        if not ctx.hits:
            ctx.answer, ctx.abstained = ABSTAIN_TEXT, True
            return "abstained: no passage above score floor"

        for ref, h in enumerate(ctx.hits[:6], 1):
            ctx.contexts.append({"ref": ref, **h})

        if self.llm is not None:
            try:
                text = self.llm.generate(ctx.question, ctx.contexts)
                if "INSUFFICIENT_CONTEXT" in text:
                    ctx.answer, ctx.abstained = ABSTAIN_TEXT, True
                else:
                    ctx.answer = text
                return f"generated with {self.llm.name}"
            except Exception as exc:  # network / key / quota -> degrade gracefully
                log.warning("LLM failed, falling back to extractive: %s", exc)
        ctx.answer = self._extractive(ctx)
        return "extractive answer (offline)"

    def _extractive(self, ctx: RunContext) -> str:
        groups: dict[str, list[dict]] = {}
        for c in ctx.contexts:
            groups.setdefault(c["sub_query"], []).append(c)
        per_group = 3 if len(groups) == 1 else 2
        seen: set[str] = set()
        parts: list[str] = []
        for sub_query, ctxs in groups.items():
            qv = self.embedder.embed(sub_query)
            q_tokens = set(tokenize(sub_query))
            cands = []
            for c in ctxs:
                for sent in split_sentences(c["text"]):
                    toks = tokenize(sent)
                    if len(toks) >= 4 and q_tokens & set(toks):  # must share a term with the query
                        cands.append((float(self.embedder.embed(sent) @ qv), c["ref"], sent))
            cands.sort(key=lambda t: -t[0])
            taken = 0
            for score, ref, sent in cands:
                if sent.lower() in seen or score < 0.08:
                    continue
                seen.add(sent.lower())
                parts.append(f"{sent.rstrip('.!?')} [{ref}].")  # citation inside the sentence
                taken += 1
                if taken == per_group:
                    break
        return " ".join(parts) if parts else ABSTAIN_TEXT


class ValidatorAgent:
    """Groundedness check: every answer sentence must cite a passage and be lexically supported by it."""

    name = "validator"

    def run(self, ctx: RunContext) -> str:
        if ctx.intent == "stats":
            ctx.validation = {"groundedness": 1.0, "confidence": 1.0, "unsupported": [], "basis": "sql_aggregate"}
            return "tool-derived answer, grounded by construction"
        if ctx.abstained:
            ctx.validation = {"groundedness": 0.0, "confidence": 0.0, "unsupported": [], "basis": "abstained"}
            return "abstained"

        support = {c["ref"]: set(tokenize(c["text"])) for c in ctx.contexts}
        all_support = set().union(*support.values()) if support else set()
        coverages, unsupported = [], []
        sentences: list[str] = []
        for s in split_sentences(ctx.answer):
            if re.fullmatch(r"(\[\d+\]\s*)+[.!?]?", s) and sentences:
                sentences[-1] += " " + s  # citation that landed after the full stop
            else:
                sentences.append(s)
        for sent in sentences:
            refs = [int(r) for r in re.findall(r"\[(\d+)\]", sent)]
            toks = set(tokenize(re.sub(r"\[\d+\]", "", sent)))
            if not toks:
                continue
            pool = set().union(*(support.get(r, set()) for r in refs)) if refs else set()
            cov = len(toks & pool) / len(toks)
            coverages.append(cov)
            if not refs or cov < settings.RAG["MIN_GROUNDEDNESS"]:
                unsupported.append({"sentence": sent, "coverage": round(cov, 2), "cited": bool(refs)})
        grounded = sum(coverages) / len(coverages) if coverages else 0.0
        top = ctx.hits[0]["score"] if ctx.hits else 0.0
        confidence = round(0.6 * grounded + 0.4 * min(1.0, top / 0.5), 3)
        ctx.validation = {"groundedness": round(grounded, 3), "confidence": confidence, "unsupported": unsupported, "basis": "lexical_support"}
        return f"groundedness={grounded:.2f}, confidence={confidence:.2f}, unsupported={len(unsupported)}"


class AgentOrchestrator:
    def __init__(self):
        registry = build_registry()
        self.agents = [PlannerAgent(), RetrieverAgent(registry), AnalystAgent(), ValidatorAgent()]
        self.registry = registry

    def ask(self, question: str, persist: bool = True) -> dict[str, Any]:
        ctx = RunContext(question=question)
        t_start = time.perf_counter()
        for agent in self.agents:
            t0 = time.perf_counter()
            summary = agent.run(ctx)
            ctx.trace.append({"agent": agent.name, "ms": round((time.perf_counter() - t0) * 1000, 2), "summary": summary})
        latency = round((time.perf_counter() - t_start) * 1000, 2)

        used = {int(r) for r in re.findall(r"\[(\d+)\]", ctx.answer)}
        citations = [
            {"ref": c["ref"], "document": c["document"], "chunk_id": c["chunk_id"], "score": c["score"], "snippet": c["text"][:240]}
            for c in ctx.contexts
            if c["ref"] in used or not used
        ]
        result = {
            "question": question,
            "answer": ctx.answer,
            "intent": ctx.intent,
            "abstained": ctx.abstained,
            "confidence": ctx.validation.get("confidence", 0.0),
            "groundedness": ctx.validation.get("groundedness", 0.0),
            "unsupported": ctx.validation.get("unsupported", []),
            "citations": citations if not ctx.abstained else [],
            "plan": ctx.plan,
            "trace": ctx.trace,
            "latency_ms": latency,
        }
        if persist:
            from insight.models import QueryLog

            QueryLog.objects.create(
                question=question, answer=ctx.answer, intent=ctx.intent, plan=ctx.plan, citations=result["citations"],
                trace=ctx.trace, groundedness=result["groundedness"], confidence=result["confidence"],
                abstained=ctx.abstained, latency_ms=latency,
            )
        return result
