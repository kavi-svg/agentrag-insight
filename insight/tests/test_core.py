import json

from django.test import TestCase

from insight.core.agents import AgentOrchestrator
from insight.core.embeddings import HashingEmbedder
from insight.core.ingestion import ingest_text
from insight.core.text import chunk_text, stem, tokenize
from insight.core.tools import ToolValidationError, build_registry
from insight.core.vectorstore import search
from insight.models import Chunk, Document, QueryLog

RAG_DOC = (
    "Retrieval-augmented generation combines a retriever with a language model. "
    "Grounding the answer in retrieved evidence reduces hallucinations because the model can quote facts. "
    "Citations make answers auditable by users."
)
SQL_DOC = (
    "Relational databases store structured data in tables linked by foreign keys. "
    "Indexes speed up lookups at the cost of slower writes. "
    "Aggregate queries with GROUP BY compute counts directly in the database."
)


class TextTests(TestCase):
    def test_stem_and_tokenize(self):
        self.assertEqual(stem("reduces"), stem("reduce"))
        self.assertNotIn("the", tokenize("The model and the data"))

    def test_chunker_keeps_sentences_whole_and_overlaps(self):
        text = " ".join(f"Sentence number {i} talks about topic {i}." for i in range(30))
        chunks = chunk_text(text, max_words=30, overlap_sentences=1)
        self.assertGreater(len(chunks), 2)
        self.assertTrue(all(c.endswith(".") for c in chunks))
        last_of_first = chunks[0].split(". ")[-1]
        self.assertIn(last_of_first.rstrip("."), chunks[1])  # overlap


class EmbeddingTests(TestCase):
    def test_deterministic_and_normalised(self):
        e = HashingEmbedder()
        a, b = e.embed("vector search"), e.embed("vector search")
        self.assertTrue((a == b).all())
        self.assertAlmostEqual(float(a @ a), 1.0, places=4)

    def test_related_text_scores_higher(self):
        e = HashingEmbedder()
        q = e.embed("reduce hallucinations with retrieval")
        self.assertGreater(float(q @ e.embed(RAG_DOC)), float(q @ e.embed(SQL_DOC)))


class IngestionAndSearchTests(TestCase):
    def test_ingestion_is_idempotent(self):
        _, created1 = ingest_text("RAG", RAG_DOC)
        _, created2 = ingest_text("RAG again", RAG_DOC)
        self.assertTrue(created1)
        self.assertFalse(created2)
        self.assertEqual(Document.objects.count(), 1)

    def test_empty_text_rejected(self):
        with self.assertRaises(ValueError):
            ingest_text("x", "   ")

    def test_search_ranks_relevant_document_first(self):
        ingest_text("RAG", RAG_DOC)
        ingest_text("SQL", SQL_DOC)
        hits = search("how are hallucinations reduced", k=2)
        self.assertEqual(hits[0].document, "RAG")
        self.assertGreaterEqual(hits[0].score, hits[1].score)


class ToolTests(TestCase):
    def setUp(self):
        self.reg = build_registry()

    def test_rejects_missing_unknown_and_bad_types(self):
        for bad in ({}, {"query": "ok", "extra": 1}, {"query": 5}, {"query": "ok", "k": "3"}, {"query": "ok", "k": 99}, {"query": "ok", "k": True}):
            with self.assertRaises(ToolValidationError, msg=str(bad)):
                self.reg.call("search_documents", bad)

    def test_unknown_tool(self):
        with self.assertRaises(ToolValidationError):
            self.reg.call("drop_database", {})

    def test_exports_function_calling_schemas(self):
        spec = {t["name"]: t for t in self.reg.as_anthropic_tools()}
        self.assertEqual(spec["search_documents"]["input_schema"]["required"], ["query"])
        self.assertEqual(self.reg.as_openai_tools()[0]["type"], "function")


class AgentTests(TestCase):
    def setUp(self):
        ingest_text("RAG", RAG_DOC)
        ingest_text("SQL", SQL_DOC)
        self.orch = AgentOrchestrator()

    def test_grounded_answer_with_citations_and_trace(self):
        res = self.orch.ask("How does retrieval reduce hallucinations?")
        self.assertFalse(res["abstained"])
        self.assertIn("[1]", res["answer"])
        self.assertEqual(res["citations"][0]["document"], "RAG")
        self.assertEqual([t["agent"] for t in res["trace"]], ["planner", "retriever", "analyst", "validator"])
        self.assertGreaterEqual(res["groundedness"], 0.9)
        self.assertEqual(QueryLog.objects.count(), 1)

    def test_abstains_when_out_of_domain(self):
        res = self.orch.ask("What is the capital of Mars?")
        self.assertTrue(res["abstained"])
        self.assertEqual(res["citations"], [])
        self.assertEqual(res["confidence"], 0.0)

    def test_stats_intent_uses_sql_tool(self):
        res = self.orch.ask("How many documents are in the knowledge base?")
        self.assertEqual(res["intent"], "stats")
        self.assertIn("2 documents", res["answer"])

    def test_compare_intent_plans_two_searches(self):
        res = self.orch.ask("Compare retrieval and databases")
        self.assertEqual(res["intent"], "compare")
        self.assertEqual(len(res["plan"]), 2)

    def test_validator_flags_unsupported_claims(self):
        from insight.core.agents import RunContext, ValidatorAgent

        ctx = RunContext(question="q", intent="lookup")
        ctx.contexts = [{"ref": 1, "text": RAG_DOC}]
        ctx.hits = [{"score": 0.5}]
        ctx.answer = "Quantum blockchain toasters cure everything [1]."
        ValidatorAgent().run(ctx)
        self.assertEqual(len(ctx.validation["unsupported"]), 1)
        self.assertLess(ctx.validation["groundedness"], 0.3)


class ApiTests(TestCase):
    def post(self, url, payload):
        return self.client.post(url, data=json.dumps(payload), content_type="application/json")

    def test_ingest_ask_analytics_flow(self):
        r = self.post("/api/ingest/", {"title": "RAG", "text": RAG_DOC})
        self.assertEqual(r.status_code, 201)
        self.assertEqual(self.post("/api/ingest/", {"title": "RAG", "text": RAG_DOC}).status_code, 200)
        ans = self.post("/api/ask/", {"question": "How are hallucinations reduced?"}).json()
        self.assertTrue(ans["citations"])
        self.post("/api/ask/", {"question": "What is the capital of Mars?"})
        stats = self.client.get("/api/analytics/").json()
        self.assertEqual(stats["queries"], 2)
        self.assertEqual(stats["abstain_rate"], 0.5)
        self.assertEqual(self.client.get("/api/health/").json()["documents"], 1)
        self.assertEqual(len(self.client.get("/api/documents/").json()["documents"]), 1)

    def test_validation_errors_return_400(self):
        self.assertEqual(self.post("/api/ingest/", {"text": "no title"}).status_code, 400)
        self.assertEqual(self.post("/api/ask/", {"question": "x"}).status_code, 400)
        r = self.client.post("/api/ask/", data="not json", content_type="application/json")
        self.assertEqual(r.status_code, 400)

    def test_method_not_allowed_and_dashboard(self):
        self.assertEqual(self.client.get("/api/ask/").status_code, 405)
        self.assertContains(self.client.get("/"), "AgentRAG Insight")
