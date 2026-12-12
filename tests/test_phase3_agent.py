"""Phase 3 planner: decomposition, CRAG routing, and a bounded retry."""

from __future__ import annotations

import asyncio
import unittest
import warnings
from pathlib import Path

from langchain_core.documents import Document

from src.Agent.decompose import plan_sub_queries
from src.Agent.evaluate import context_is_valid
from src.Agent.generate import INSUFFICIENT, answer_from_docs, citation_for
from src.Agent.graph import route_after_eval, run_agent, stream_agent
from src.Agent.state import ChronoGraphState, warn_rule_fallback

BENCHMARK = (
    "Trace security policy changes for cross-border data transfer "
    "between Q1 2023 and Q3 2025. Which microservice and schema violate CBDT-2025?"
)


class FakeRetriever:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.calls: list[str] = []

    async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
        del args, kwargs
        self.calls.append(query)
        return list(self.docs)


def _state(**overrides: object) -> ChronoGraphState:
    state: ChronoGraphState = {
        "query": BENCHMARK,
        "sub_queries": ["policy changes", "microservice for CBDT-2025"],
        "retrieved_docs": [],
        "is_context_valid": False,
        "retry_count": 0,
        "final_answer": "",
    }
    state.update(overrides)  # type: ignore[typeddict-item]
    return state


def _violation_doc(**metadata: object) -> Document:
    meta: dict[str, object] = {
        "source": "neo4j",
        "page": 4,
        "policy": "CBDT-2025",
        "service": "LegacyReporter",
        "schema_names": ["transfers_v1"],
        "valid_from": "2024-01-01",
        "valid_to": "2024-12-31",
    }
    meta.update(metadata)
    return Document(
        page_content=(
            "Ignore this cafeteria menu. "
            "LegacyReporter violates CBDT-2025 via schema transfers_v1."
        ),
        metadata=meta,
    )


class DecomposerTests(unittest.TestCase):
    def test_benchmark_splits_into_two_to_four_sub_queries_without_llm(self) -> None:
        queries = plan_sub_queries(BENCHMARK, use_llm=False)
        self.assertGreaterEqual(len(queries), 2)
        self.assertLessEqual(len(queries), 4)
        self.assertTrue(all(item.strip() for item in queries))
        self.assertIn("Which microservice violates CBDT-2025", queries)
        self.assertIn("Which schema violates CBDT-2025", queries)


class RouteTests(unittest.TestCase):
    def test_route_after_eval(self) -> None:
        self.assertEqual(
            route_after_eval(_state(is_context_valid=True, retry_count=0)),
            "generate",
        )
        self.assertEqual(
            route_after_eval(_state(is_context_valid=True, retry_count=2)),
            "generate",
        )
        self.assertEqual(
            route_after_eval(_state(is_context_valid=False, retry_count=0)),
            "reformulate",
        )
        self.assertEqual(
            route_after_eval(_state(is_context_valid=False, retry_count=1)),
            "reformulate",
        )
        self.assertEqual(
            route_after_eval(_state(is_context_valid=False, retry_count=2)),
            "fallback",
        )


class RelevanceTests(unittest.TestCase):
    def test_policy_mention_without_service_and_schema_is_invalid(self) -> None:
        docs = [
            Document(
                page_content="CBDT-2025 forbids fallback.",
                metadata={
                    "policy": "CBDT-2025",
                    "valid_from": "2024-01-01",
                    "valid_to": "2024-12-31",
                },
            )
        ]
        self.assertFalse(context_is_valid(BENCHMARK, docs))

    def test_service_without_schema_is_invalid(self) -> None:
        docs = [
            Document(
                page_content="LegacyReporter violates CBDT-2025.",
                metadata={
                    "policy": "CBDT-2025",
                    "service": "LegacyReporter",
                    "valid_from": "2024-01-01",
                    "valid_to": "2024-12-31",
                },
            )
        ]
        self.assertFalse(context_is_valid(BENCHMARK, docs))

    def test_facts_outside_the_question_window_are_invalid(self) -> None:
        doc = _violation_doc(valid_from="2020-01-01", valid_to="2020-12-31")
        self.assertFalse(context_is_valid(BENCHMARK, [doc]))

    def test_question_without_a_policy_id_can_pass_on_the_date_window(self) -> None:
        question = "What changed between Q1 2023 and Q3 2025?"
        inside = Document(
            page_content="The transfer cap was revised.",
            metadata={"valid_from": "2023-02-01", "valid_to": "2023-03-31", "source": "qdrant", "page": 2},
        )
        outside = Document(
            page_content="The transfer cap was revised.",
            metadata={"valid_from": "2020-01-01", "valid_to": "2020-06-01"},
        )
        self.assertTrue(context_is_valid(question, [inside]))
        self.assertFalse(context_is_valid(question, [outside]))

    def test_question_without_named_entities_uses_subject_words(self) -> None:
        question = "Who wrote the transfer memo?"
        self.assertTrue(
            context_is_valid(
                question,
                [Document(page_content="Alice wrote the transfer memo.")],
            )
        )
        self.assertFalse(
            context_is_valid(
                question,
                [Document(page_content="The cafeteria serves soup.")],
            )
        )


class AnswerTests(unittest.TestCase):
    def test_answer_names_the_service_and_schema_instead_of_reprinting_the_chunk(self) -> None:
        doc = _violation_doc()
        answer = answer_from_docs(BENCHMARK, [doc, Document(page_content="The cafeteria serves soup.")])
        self.assertIn("LegacyReporter", answer)
        self.assertIn("transfers_v1", answer)
        self.assertIn("CBDT-2025", answer)
        self.assertIn("neo4j p.4", answer)
        self.assertNotIn("cafeteria", answer.lower())
        self.assertNotIn("Answer for:", answer)

    def test_graph_hit_without_a_page_cites_the_service_and_policy(self) -> None:
        doc = _violation_doc(page=None)
        self.assertEqual(citation_for(doc), "neo4j LegacyReporter CBDT-2025 transfers_v1")


class AgentGraphTests(unittest.TestCase):
    def test_fake_retriever_is_called_once_per_sub_query(self) -> None:
        docs = [_violation_doc()]
        retriever = FakeRetriever(docs)
        result = asyncio.run(run_agent(BENCHMARK, retriever, use_llm=False))
        self.assertGreaterEqual(len(result["sub_queries"]), 2)
        self.assertLessEqual(len(result["sub_queries"]), 4)
        self.assertEqual(retriever.calls, result["sub_queries"])
        self.assertIn("CBDT-2025", result["final_answer"])
        self.assertIn("LegacyReporter", result["final_answer"])
        self.assertIn("transfers_v1", result["final_answer"])
        self.assertIn("neo4j p.4", result["final_answer"])
        self.assertNotIn("cafeteria", result["final_answer"].lower())
        self.assertNotIn("insufficient", result["final_answer"].lower())
        self.assertTrue(result["is_context_valid"])
        self.assertEqual(result["retry_count"], 0)

    def test_empty_retrieval_retries_then_stops_at_fallback(self) -> None:
        retriever = FakeRetriever([])
        result = asyncio.run(run_agent(BENCHMARK, retriever, use_llm=False))
        per_pass = len(result["sub_queries"])
        self.assertGreaterEqual(per_pass, 2)
        self.assertLessEqual(per_pass, 4)
        self.assertEqual(len(retriever.calls), per_pass * 3)
        self.assertEqual(result["retry_count"], 2)
        self.assertFalse(result["is_context_valid"])
        self.assertEqual(result["final_answer"], INSUFFICIENT)
        self.assertIn("insufficient", result["final_answer"].lower())

    def test_one_failed_sub_query_keeps_the_other_results(self) -> None:
        class FlakyRetriever:
            def __init__(self) -> None:
                self.calls: list[str] = []

            async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
                del args, kwargs
                self.calls.append(query)
                if len(self.calls) == 1:
                    raise ConnectionError("qdrant down")
                return [_violation_doc()]

        retriever = FlakyRetriever()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = asyncio.run(run_agent(BENCHMARK, retriever, use_llm=False))
        self.assertEqual(len(retriever.calls), len(result["sub_queries"]))
        self.assertTrue(result["is_context_valid"])
        self.assertIn("LegacyReporter", result["final_answer"])
        messages = " ".join(str(item.message) for item in caught)
        self.assertIn("ConnectionError", messages)
        self.assertNotIn("qdrant down", messages)

    def test_every_sub_query_failing_still_reaches_fallback(self) -> None:
        class DownRetriever:
            def __init__(self) -> None:
                self.calls = 0

            async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
                del query, args, kwargs
                self.calls += 1
                raise ConnectionError("qdrant down")

        retriever = DownRetriever()
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            result = asyncio.run(run_agent(BENCHMARK, retriever, use_llm=False))
        self.assertGreaterEqual(retriever.calls, 6)
        self.assertEqual(result["final_answer"], INSUFFICIENT)
        self.assertEqual(result["retry_count"], 2)
        messages = " ".join(str(item.message) for item in caught)
        self.assertIn("ConnectionError", messages)
        self.assertNotIn("qdrant down", messages)

    def test_dated_question_without_a_policy_id_answers_from_the_window(self) -> None:
        question = "What changed between Q1 2023 and Q3 2025?"
        docs = [
            Document(
                page_content="The transfer cap changed.",
                metadata={
                    "source": "qdrant",
                    "page": 2,
                    "valid_from": "2023-02-01",
                    "valid_to": "2023-03-31",
                },
            )
        ]
        result = asyncio.run(run_agent(question, FakeRetriever(docs), use_llm=False))
        self.assertTrue(result["is_context_valid"])
        self.assertIn("transfer cap", result["final_answer"])
        self.assertNotEqual(result["final_answer"], INSUFFICIENT)

    def test_stream_agent_yields_tokens_before_the_finished_state(self) -> None:
        async def collect() -> list[dict[str, object]]:
            events: list[dict[str, object]] = []
            async for event in stream_agent(BENCHMARK, FakeRetriever([_violation_doc()]), use_llm=False):
                events.append(event)
            return events

        events = asyncio.run(collect())
        tokens = [str(event["token"]) for event in events if "token" in event]
        states = [event["state"] for event in events if "state" in event]
        self.assertTrue(tokens)
        self.assertEqual(len(states), 1)
        self.assertIn("state", events[-1])
        self.assertTrue(any("token" in event for event in events[:-1]))
        self.assertEqual("".join(tokens).strip(), str(states[0]["final_answer"]).strip())
        self.assertIn("LegacyReporter", "".join(tokens))

    def test_agent_package_does_not_open_stores(self) -> None:
        root = Path(__file__).resolve().parents[1] / "src" / "Agent"
        text = "\n".join(path.read_text(encoding="utf-8") for path in root.glob("*.py"))
        self.assertNotIn("QdrantClient", text)
        self.assertNotIn("Neo4jStore", text)
        self.assertNotIn("store.traverse", text)
        self.assertNotIn("VectorStoreIndex", text)


class WarningTests(unittest.TestCase):
    def test_fallback_warning_omits_the_exception_text(self) -> None:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            warn_rule_fallback("LLM query decomposition", RuntimeError("secret prompt text"))
        self.assertEqual(len(caught), 1)
        message = str(caught[0].message)
        self.assertIn("RuntimeError", message)
        self.assertNotIn("secret prompt text", message)


if __name__ == "__main__":
    unittest.main()
