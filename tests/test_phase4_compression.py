"""Phase 4: rerank 50 candidates to 5, prune weak sentences, cite the line."""

from __future__ import annotations

import asyncio
import unittest

from langchain_core.documents import Document
from langchain_core.runnables import Runnable

from src.Agent.graph import run_agent
from src.Compression.citations import citation_anchor
from src.Compression.chain import build_citation_chain, citation_prompt, stream_cited_answer
from src.Compression.prune import prune_text, token_count
from src.Compression.rerank import CANDIDATE_N, RERANK_M, CrossEncoderScorer, lexical_score, rerank_documents

BENCHMARK = (
    "Trace security policy changes for cross-border data transfer "
    "between Q1 2023 and Q3 2025. Which microservice and schema violate CBDT-2025?"
)


def _doc(text: str, **metadata: object) -> Document:
    meta: dict[str, object] = {
        "source": "neo4j",
        "page": 4,
        "policy": "CBDT-2025",
        "service": "LegacyReporter",
        "schema_names": ["transfers_v1"],
        "valid_from": "2024-01-01",
        "valid_to": "2024-12-31",
        "bbox": [10, 20, 110, 80],
    }
    meta.update(metadata)
    return Document(page_content=text, metadata=meta)


class RerankTests(unittest.TestCase):
    def test_top_50_candidates_rerank_down_to_5(self) -> None:
        docs = [_doc(f"note {index} transfer policy") for index in range(60)]
        docs[3] = _doc("LegacyReporter violates CBDT-2025 via schema transfers_v1. rank-high")
        docs[55] = _doc("rank-high but past the candidate window")

        def scorer(query: str, text: str) -> float:
            del query
            return 1.0 if "rank-high" in text else 0.0

        ranked = rerank_documents(BENCHMARK, docs, scorer, candidate_n=CANDIDATE_N, top_m=RERANK_M)
        self.assertEqual(len(ranked), RERANK_M)
        self.assertIn("violates CBDT-2025", ranked[0][1].page_content)
        self.assertTrue(all("past the candidate window" not in item[1].page_content for item in ranked))
        self.assertGreater(ranked[0][0], ranked[-1][0])

    def test_cross_encoder_targets_bge_reranker_large_without_loading_it(self) -> None:
        scorer = CrossEncoderScorer()
        self.assertEqual(scorer.model_name, "BAAI/bge-reranker-large")

        class FakeEncoder:
            def __init__(self) -> None:
                self.pairs: list[list[str]] = []

            def predict(self, pairs: list[list[str]]) -> list[float]:
                self.pairs = pairs
                return [2.0, -2.0]

        fake = FakeEncoder()
        scorer._encoder = fake
        scores = scorer.score_pairs([("query", "kept"), ("query", "dropped")])
        self.assertEqual(fake.pairs, [["query", "kept"], ["query", "dropped"]])
        self.assertGreater(scores[0], 0.5)
        self.assertLess(scores[1], 0.5)


class PruneTests(unittest.TestCase):
    def test_pruning_drops_filler_and_cuts_tokens_by_at_least_60_percent(self) -> None:
        filler = "The cafeteria menu rotates every weekday and lists soup salad and bread. "
        relevant = "LegacyReporter violates CBDT-2025 via schema transfers_v1."
        text = filler * 8 + relevant
        before = token_count(text)
        pruned = prune_text(
            "Which schema violates CBDT-2025?",
            text,
            lexical_score,
            threshold=0.02,
        )
        self.assertIsNotNone(pruned)
        assert pruned is not None
        self.assertIn("transfers_v1", pruned)
        self.assertNotIn("cafeteria", pruned.lower())
        self.assertLessEqual(token_count(pruned) / before, 0.4)

    def test_a_sentence_under_the_cutoff_is_dropped(self) -> None:
        text = "The transfer cap was revised."
        self.assertIsNone(prune_text("unrelated question about weather", text, lexical_score))

    def test_cross_encoder_cutoff_drops_a_weak_pair(self) -> None:
        scorer = CrossEncoderScorer()

        class FakeEncoder:
            def predict(self, pairs: list[list[str]]) -> list[float]:
                return [-2.0 if "cafeteria" in text else 2.0 for _query, text in pairs]

        scorer._encoder = FakeEncoder()
        kept = prune_text(
            "Which schema violates CBDT-2025?",
            "The cafeteria menu rotates. LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            scorer,
            threshold=scorer.sentence_threshold,
        )
        self.assertIsNotNone(kept)
        assert kept is not None
        self.assertNotIn("cafeteria", kept.lower())
        self.assertIn("transfers_v1", kept)
        self.assertIsNone(
            prune_text(
                "Which schema violates CBDT-2025?",
                "The cafeteria menu rotates.",
                scorer,
                threshold=scorer.sentence_threshold,
            )
        )


class CitationTests(unittest.TestCase):
    def test_anchor_names_source_page_line_version_and_bbox(self) -> None:
        doc = _doc("LegacyReporter violates CBDT-2025.", line_number=13, version="v2.1")
        anchor = citation_anchor(doc)
        self.assertEqual(
            anchor,
            "[neo4j, Page 4, Line 13, version v2.1, bbox 10,20,110,80]",
        )

    def test_a_validity_date_is_not_labeled_as_the_version(self) -> None:
        doc = _doc("LegacyReporter violates CBDT-2025.", line_number=13)
        self.assertIn("version unversioned", citation_anchor(doc))
        self.assertNotIn("2024-01-01", citation_anchor(doc))


class ChainTests(unittest.TestCase):
    def test_prompt_requires_source_version_and_line(self) -> None:
        rendered = citation_prompt().invoke(
            {
                "question": "Which schema violates CBDT-2025?",
                "context": "[neo4j, Page 4, Line 2, version v2.1] LegacyReporter violates CBDT-2025.",
            }
        )
        text = rendered.to_string()
        self.assertIn("line number", text.lower())
        self.assertIn("version", text.lower())
        self.assertIn("Line 2", text)

    def test_chain_streams_tokens(self) -> None:
        class TokenModel(Runnable):
            def invoke(self, value: object, config: object = None) -> str:
                del value, config
                return "alpha beta"

            async def astream(self, value: object, config: object = None, **kwargs: object):
                del value, config, kwargs
                yield "alpha "
                yield "beta"

        async def collect() -> list[str]:
            chain = build_citation_chain(TokenModel())
            return [
                chunk
                async for chunk in stream_cited_answer(chain, "Which schema violates CBDT-2025?", [_doc("fact")])
            ]

        self.assertEqual(asyncio.run(collect()), ["alpha ", "beta"])


class _FakeRetriever:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs

    async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
        del query, args, kwargs
        return list(self.docs)


class AgentCompressTests(unittest.TestCase):
    def test_agent_prunes_filler_and_cites_the_source_line(self) -> None:
        doc = _doc(
            "Ignore this cafeteria menu.\n"
            "LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            version="v2.1",
            lines=[
                {"text": "Ignore this cafeteria menu.", "bbox": [10, 20, 110, 40], "line": 12},
                {
                    "text": "LegacyReporter violates CBDT-2025 via schema transfers_v1.",
                    "bbox": [12, 48, 100, 70],
                    "line": 13,
                },
            ],
        )
        result = asyncio.run(run_agent(BENCHMARK, _FakeRetriever([doc]), use_llm=False))
        kept = result["retrieved_docs"][0]
        self.assertNotIn("cafeteria", kept.page_content.lower())
        self.assertIn("transfers_v1", kept.page_content)
        self.assertEqual(kept.metadata["line_number"], 13)
        self.assertEqual(kept.metadata["bbox"], [12, 48, 100, 70])
        self.assertIn("LegacyReporter", result["final_answer"])
        self.assertIn("[neo4j, Page 4, Line 13, version v2.1, bbox 12,48,100,70]", result["final_answer"])
        self.assertNotIn("[[", result["final_answer"])
        self.assertNotIn("2024-01-01", result["final_answer"])
        self.assertLessEqual(kept.metadata["tokens_after"] / kept.metadata["tokens_before"], 0.75)

    def test_retrieval_asks_for_50_candidates_and_compression_keeps_rerank_m(self) -> None:
        class PoolRetriever:
            def __init__(self) -> None:
                self.top_n: int | None = None

            async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
                del query, args
                self.top_n = int(kwargs["top_n"])  # type: ignore[arg-type]
                return [
                    _doc(
                        f"LegacyReporter violates CBDT-2025 via schema transfers_v1 item {index}.",
                        version="v2.1",
                        lines=[
                            {
                                "text": (
                                    f"LegacyReporter violates CBDT-2025 via schema transfers_v1 item {index}."
                                ),
                                "bbox": [1, index, 2, index + 1],
                                "line": index + 1,
                            }
                        ],
                    )
                    for index in range(60)
                ]

        retriever = PoolRetriever()
        result = asyncio.run(run_agent(BENCHMARK, retriever, use_llm=False))
        self.assertEqual(retriever.top_n, 50)
        self.assertEqual(len(result["retrieved_docs"]), RERANK_M)

    def test_llm_answer_streams_the_citation_chain(self) -> None:
        from unittest.mock import patch

        from langchain_core.runnables import Runnable

        from src.Agent.generate import citation_llm
        from src.Agent.graph import stream_agent

        seen: dict[str, str] = {}

        class TokenModel(Runnable):
            def invoke(self, value: object, config: object = None) -> str:
                del value, config
                return "alpha beta"

            async def astream(self, value: object, config: object = None, **kwargs: object):
                del config, kwargs
                seen["context"] = str(value.get("context") if isinstance(value, dict) else value)
                yield "alpha "
                yield "[neo4j, Page 4, Line 13]"

        doc = _doc(
            "LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            version="v2.1",
            lines=[
                {
                    "text": "LegacyReporter violates CBDT-2025 via schema transfers_v1.",
                    "bbox": [12, 48, 100, 70],
                    "line": 13,
                }
            ],
        )

        async def collect() -> list[str]:
            tokens: list[str] = []
            async for event in stream_agent(BENCHMARK, _FakeRetriever([doc]), use_llm=True):
                if "token" in event:
                    tokens.append(str(event["token"]))
            return tokens

        with (
            patch("src.Agent.decompose._llm_sub_queries", side_effect=RuntimeError("offline")),
            patch("src.Agent.evaluate._llm_is_relevant", return_value=True),
            patch("src.Agent.generate.citation_llm", return_value=object()),
            patch("src.Agent.generate.build_citation_chain", return_value=TokenModel()),
        ):
            del citation_llm
            tokens = asyncio.run(collect())
        self.assertEqual(tokens, ["alpha ", "[neo4j, Page 4, Line 13]"])
        self.assertIn("Line 13", seen["context"])
        self.assertIn("version v2.1", seen["context"])


class RetrieverPoolTests(unittest.TestCase):
    def test_hybrid_search_can_return_50_fused_candidates(self) -> None:
        from src.Retrieval.hybrid import ChronoHybridRetriever

        class Pool(ChronoHybridRetriever):
            async def _vector_branch(self, query: str):
                del query
                return [
                    Document(
                        page_content=f"chunk {index}",
                        metadata={"source": "qdrant", "fusion_keys": [f"c{index}"], "result_id": f"c{index}"},
                    )
                    for index in range(60)
                ]

            async def _graph_branch(self, query: str):
                del query
                return []

        self.assertGreaterEqual(ChronoHybridRetriever.model_fields["candidate_k"].default, 50)
        docs = asyncio.run(Pool(neo4j_password="unused")._search("policy", top_n=50))
        self.assertEqual(len(docs), 50)

    def test_cross_encoder_rerank_scores_the_batch_once(self) -> None:
        scorer = CrossEncoderScorer()

        class FakeEncoder:
            def __init__(self) -> None:
                self.calls = 0

            def predict(self, pairs: list[list[str]]) -> list[float]:
                self.calls += 1
                self.pairs = pairs
                return [0.2 if "low" in text else 4.0 for _query, text in pairs]

        fake = FakeEncoder()
        scorer._encoder = fake
        ranked = rerank_documents("query", [_doc("low fact"), _doc("high fact")], scorer, top_m=1)
        self.assertEqual(fake.calls, 1)
        self.assertEqual(len(fake.pairs), 2)
        self.assertIn("high fact", ranked[0][1].page_content)


class SourceLineTests(unittest.TestCase):
    def test_parsed_pdf_lines_carry_a_page_line_number_and_box(self) -> None:
        from pathlib import Path

        from src.Ingestion.parser import parse_pdf

        path = Path("data/samples/policy_cross_border_2023_2025.pdf")
        if not path.exists():
            self.skipTest("sample pdf is not present")
        result = parse_pdf(path, include_images=False)
        numbered = [
            line
            for block in result.blocks
            for line in block.metadata.get("lines", [])
            if isinstance(line, dict) and line.get("line") and line.get("bbox")
        ]
        self.assertTrue(numbered)
        self.assertEqual(numbered[0]["line"], 1)
        self.assertEqual(len(numbered[0]["bbox"]), 4)


if __name__ == "__main__":
    unittest.main()
