"""Tool registry with JSON-schema style argument validation.

Agents never call functions directly: every call goes through `ToolRegistry.call`, which validates
the arguments (required / unknown / type / range) *before* execution. The same specs are exportable
in the Anthropic / OpenAI function-calling formats so a real LLM planner can drive the registry.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

_PY_TYPES = {"string": str, "integer": int, "number": (int, float), "boolean": bool}


class ToolValidationError(ValueError):
    pass


@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, dict[str, Any]]
    fn: Callable[..., Any]
    _required: list[str] = field(init=False)

    def __post_init__(self):
        self._required = [p for p, s in self.params.items() if s.get("required")]

    def validate(self, args: dict[str, Any]) -> dict[str, Any]:
        if not isinstance(args, dict):
            raise ToolValidationError(f"{self.name}: arguments must be an object")
        unknown = set(args) - set(self.params)
        if unknown:
            raise ToolValidationError(f"{self.name}: unknown argument(s) {sorted(unknown)}")
        clean: dict[str, Any] = {}
        for pname, spec in self.params.items():
            if pname not in args:
                if spec.get("required"):
                    raise ToolValidationError(f"{self.name}: missing required argument '{pname}'")
                if "default" in spec:
                    clean[pname] = spec["default"]
                continue
            value = args[pname]
            expected = _PY_TYPES[spec["type"]]
            if isinstance(value, bool) and spec["type"] != "boolean":
                raise ToolValidationError(f"{self.name}.{pname}: expected {spec['type']}")
            if not isinstance(value, expected):
                raise ToolValidationError(f"{self.name}.{pname}: expected {spec['type']}, got {type(value).__name__}")
            if spec["type"] == "string":
                value = value.strip()
                if len(value) < spec.get("min_length", 0):
                    raise ToolValidationError(f"{self.name}.{pname}: too short")
                if len(value) > spec.get("max_length", 2000):
                    raise ToolValidationError(f"{self.name}.{pname}: too long")
            if spec["type"] in ("integer", "number"):
                if "min" in spec and value < spec["min"]:
                    raise ToolValidationError(f"{self.name}.{pname}: must be >= {spec['min']}")
                if "max" in spec and value > spec["max"]:
                    raise ToolValidationError(f"{self.name}.{pname}: must be <= {spec['max']}")
            clean[pname] = value
        return clean

    def json_schema(self) -> dict[str, Any]:
        props = {}
        for pname, spec in self.params.items():
            p = {"type": spec["type"], "description": spec.get("description", "")}
            if "min" in spec:
                p["minimum"] = spec["min"]
            if "max" in spec:
                p["maximum"] = spec["max"]
            props[pname] = p
        return {"type": "object", "properties": props, "required": self._required, "additionalProperties": False}


class ToolRegistry:
    def __init__(self):
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> None:
        self._tools[tool.name] = tool

    def call(self, name: str, args: dict[str, Any]) -> Any:
        if name not in self._tools:
            raise ToolValidationError(f"unknown tool '{name}'")
        tool = self._tools[name]
        return tool.fn(**tool.validate(args))

    def as_anthropic_tools(self) -> list[dict]:
        return [{"name": t.name, "description": t.description, "input_schema": t.json_schema()} for t in self._tools.values()]

    def as_openai_tools(self) -> list[dict]:
        return [
            {"type": "function", "function": {"name": t.name, "description": t.description, "parameters": t.json_schema()}}
            for t in self._tools.values()
        ]


# ---- concrete tools ---------------------------------------------------------
def _search_documents(query: str, k: int = 5):
    from .vectorstore import search

    return [h.as_dict() for h in search(query, k=k)]


def _corpus_stats():
    from django.db.models import Avg, Count, Sum

    from insight.models import Chunk, Document

    docs = Document.objects.aggregate(documents=Count("id"))
    chunk_agg = Chunk.objects.aggregate(chunks=Count("id"), tokens=Sum("token_count"), avg_tokens=Avg("token_count"))
    per_doc = list(
        Document.objects.annotate(n=Count("chunks")).order_by("-n", "title").values_list("title", "n")[:5]
    )
    return {
        "documents": docs["documents"],
        "chunks": chunk_agg["chunks"],
        "tokens": chunk_agg["tokens"] or 0,
        "avg_chunk_tokens": round(chunk_agg["avg_tokens"] or 0, 1),
        "largest_documents": [{"title": t, "chunks": n} for t, n in per_doc],
    }


def _list_documents():
    from insight.models import Document

    return [{"id": d.id, "title": d.title} for d in Document.objects.order_by("title")]


def build_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(
        Tool(
            "search_documents",
            "Semantic search over the indexed corpus. Returns the top-k passages with similarity scores.",
            {
                "query": {"type": "string", "required": True, "min_length": 2, "description": "Search query"},
                "k": {"type": "integer", "default": 5, "min": 1, "max": 20, "description": "Passages to return"},
            },
            _search_documents,
        )
    )
    reg.register(Tool("corpus_stats", "SQL aggregate statistics about the indexed corpus.", {}, _corpus_stats))
    reg.register(Tool("list_documents", "List the titles of all indexed documents.", {}, _list_documents))
    return reg
