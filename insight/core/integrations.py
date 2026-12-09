"""Optional adapters exposing the same Django-backed retriever to LangChain and CrewAI.

Both imports are lazy: the core system never needs these packages. Install with
`pip install -r requirements-optional.txt`. CrewAI/LangChain agents need an LLM API key to run.
"""
from __future__ import annotations


def langchain_retriever(k: int = 4):
    """A LangChain `BaseRetriever` backed by the SQL vector store (use in any LCEL chain)."""
    from langchain_core.documents import Document as LCDocument
    from langchain_core.retrievers import BaseRetriever

    from .vectorstore import search

    class DjangoVectorRetriever(BaseRetriever):
        top_k: int = k

        def _get_relevant_documents(self, query: str, *, run_manager=None):
            return [
                LCDocument(page_content=h.text, metadata={"document": h.document, "score": h.score, "chunk_id": h.chunk_id})
                for h in search(query, k=self.top_k)
            ]

    return DjangoVectorRetriever(top_k=k)


def build_crew(question: str):
    """A 2-agent CrewAI crew (researcher -> writer) that uses the validated search tool."""
    from crewai import Agent, Crew, Process, Task
    from crewai.tools import tool

    from .tools import build_registry

    registry = build_registry()

    @tool("search_documents")
    def search_documents(query: str) -> str:
        """Search the indexed corpus; returns the top passages with scores."""
        hits = registry.call("search_documents", {"query": query, "k": 4})
        return "\n\n".join(f"[{h['document']}] (score {h['score']}) {h['text']}" for h in hits)

    researcher = Agent(
        role="Research Analyst",
        goal="Collect evidence from the corpus that answers the question",
        backstory="Meticulous analyst who only reports what the documents actually say.",
        tools=[search_documents],
    )
    writer = Agent(
        role="Technical Writer",
        goal="Write a concise, cited answer using only the researcher's evidence",
        backstory="Writes short answers and cites document titles.",
    )
    research = Task(description=f"Find evidence for: {question}", expected_output="Bullet list of evidence with document titles", agent=researcher)
    write = Task(description="Write the final answer with citations.", expected_output="A short cited answer", agent=writer, context=[research])
    return Crew(agents=[researcher, writer], tasks=[research, write], process=Process.sequential)
