"""Pluggable LLM providers for the Analyst agent.

Default is `extractive` (no API key, fully offline & deterministic). Set LLM_PROVIDER=anthropic or
openai (+ the matching API key) to switch the Analyst to a generative model with citation prompting.
"""
from __future__ import annotations

import os

SYSTEM_PROMPT = (
    "You are a careful analyst. Answer ONLY from the numbered context passages. "
    "Cite every sentence with its passage number like [1]. "
    "If the context does not contain the answer, reply exactly: INSUFFICIENT_CONTEXT."
)


def build_prompt(question: str, contexts: list[dict]) -> str:
    blocks = "\n\n".join(f"[{c['ref']}] ({c['document']})\n{c['text']}" for c in contexts)
    return f"Context passages:\n{blocks}\n\nQuestion: {question}\nAnswer (with [n] citations):"


class AnthropicLLM:
    name = "anthropic"

    def __init__(self):
        import anthropic  # optional dependency

        self._client = anthropic.Anthropic()
        self._model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")

    def generate(self, question: str, contexts: list[dict]) -> str:
        msg = self._client.messages.create(
            model=self._model,
            max_tokens=700,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": build_prompt(question, contexts)}],
        )
        return "".join(b.text for b in msg.content if getattr(b, "type", "") == "text").strip()


class OpenAILLM:
    name = "openai"

    def __init__(self):
        from openai import OpenAI  # optional dependency

        self._client = OpenAI()
        self._model = os.getenv("OPENAI_MODEL", "gpt-4o-mini")

    def generate(self, question: str, contexts: list[dict]) -> str:
        resp = self._client.chat.completions.create(
            model=self._model,
            temperature=0,
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": build_prompt(question, contexts)},
            ],
        )
        return (resp.choices[0].message.content or "").strip()


def get_llm():
    """Returns a generative LLM or None (None => extractive Analyst)."""
    from django.conf import settings

    provider = settings.RAG["LLM_PROVIDER"]
    if provider == "anthropic":
        return AnthropicLLM()
    if provider == "openai":
        return OpenAILLM()
    return None
