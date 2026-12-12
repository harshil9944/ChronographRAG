"""Phase 5: 50 grounded triples, Ragas metrics, and the retrieval budget."""

from __future__ import annotations

import asyncio
import unittest
from dataclasses import dataclass

from langchain_core.documents import Document

from src.Evaluation.latency import measure_retrieval_ms, within_budget
from src.Evaluation.ragas_eval import evaluate_responses, ragas_metrics, to_evaluation_dataset
from src.Evaluation.report import BenchmarkReport
from src.Evaluation.synthetic import EvalTriplet, generate_triplets, triplet_is_grounded


def _corpus() -> list[Document]:
    sentences = [
        (
            f"FleetNode{index}a violates CBDT-2025 via schema transfers_v{index} "
            f"between Q1 2023 and Q3 2025."
        )
        for index in range(12)
    ]
    return [Document(page_content=" ".join(sentences))]


class _Retriever:
    def __init__(self, docs: list[Document]) -> None:
        self.docs = docs
        self.top_n: int | None = None

    async def ainvoke(self, query: str, *args: object, **kwargs: object) -> list[Document]:
        del query, args
        if "top_n" in kwargs:
            self.top_n = int(kwargs["top_n"])  # type: ignore[arg-type]
        return list(self.docs)


class SyntheticTests(unittest.TestCase):
    def test_generator_returns_50_grounded_multihop_triples(self) -> None:
        triplets = generate_triplets(_corpus(), count=50)
        self.assertEqual(len(triplets), 50)
        self.assertEqual(len({item.question for item in triplets}), 50)
        self.assertEqual(len({item.reference_contexts for item in triplets}), 50)
        for item in triplets:
            self.assertTrue(triplet_is_grounded(item), item.question)
            self.assertGreaterEqual(len(item.reference_contexts), 2)
            self.assertNotEqual(item.reference, " ".join(item.reference_contexts))
            self.assertIn("violat", item.question.lower())
            self.assertIsNone(item.response)
            self.assertIsNone(item.retrieved_contexts)

    def test_sample_pdfs_can_fill_the_benchmark_set(self) -> None:
        from pathlib import Path

        from src.Evaluation.pipeline import documents_from_pdfs

        paths = [
            Path("data/samples/arch_europe_microservices.pdf"),
            Path("data/samples/policy_cross_border_2023_2025.pdf"),
            Path("data/samples/schema_compliance_audit.pdf"),
        ]
        if not all(path.exists() for path in paths):
            self.skipTest("sample pdfs are not present")
        triplets = generate_triplets(documents_from_pdfs(paths), count=50)
        self.assertEqual(len(triplets), 50)
        self.assertEqual(len({item.reference_contexts for item in triplets}), 50)
        self.assertTrue(any("violat" in item.question.lower() for item in triplets))
        self.assertTrue(all(triplet_is_grounded(item) for item in triplets))
        for item in triplets:
            self.assertNotEqual(item.reference, " ".join(item.reference_contexts))
            if "2099-01-01" in item.question:
                self.assertTrue(all("2099-01-01" in text for text in item.reference_contexts))

    def test_a_date_on_another_row_is_not_added_to_the_question(self) -> None:
        documents = [
            Document(page_content="AuthGateway is listed with CBDT-2025."),
            Document(page_content="CBDT-2025 | 2025-07-01 | 2099-01-01 | No non-EU DR fallback"),
        ]
        triplets = generate_triplets(documents, count=1)
        self.assertNotIn("2099-01-01", triplets[0].question)
        self.assertNotIn("2025-07-01", triplets[0].question)


class RagasTests(unittest.TestCase):
    def test_metric_suite_is_faithfulness_relevancy_and_context_precision(self) -> None:
        names = [metric.name for metric in ragas_metrics()]
        self.assertEqual(
            names,
            [
                "faithfulness",
                "answer_relevancy",
                "llm_context_precision_with_reference",
                "context_recall",
            ],
        )

    def test_agent_answer_and_chunks_are_what_ragas_receives(self) -> None:
        from src.Evaluation.system import collect_system_rows

        documents = [
            Document(page_content="LegacyReporter violates CBDT-2025 via schema transfers_v1."),
            Document(page_content="LegacyReporter still pins CBDT-2023 and is non-compliant."),
        ]
        triplets = generate_triplets(documents, count=1)
        agent_doc = Document(
            page_content="AGENT-CHUNK LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            metadata={"source": "qdrant", "page": 4},
        )
        retriever = _Retriever([agent_doc])

        async def collect():
            return await collect_system_rows(triplets, retriever)

        rows, _elapsed = asyncio.run(collect())
        dataset = to_evaluation_dataset(rows)
        sample = dataset.samples[0]
        self.assertEqual(sample.user_input, triplets[0].question)
        self.assertEqual(sample.reference, triplets[0].reference)
        self.assertNotEqual(sample.response, triplets[0].reference)
        self.assertEqual(sample.retrieved_contexts, [agent_doc.page_content])
        self.assertNotEqual(list(sample.retrieved_contexts), list(triplets[0].reference_contexts))

    def test_warmup_retrieval_is_not_the_recorded_latency(self) -> None:
        from unittest.mock import AsyncMock, patch

        from src.Evaluation.synthetic import EvalTriplet
        from src.Evaluation.system import collect_system_rows

        item = EvalTriplet(
            question="Which records show that LegacyReporter and transfers_v1 violate CBDT-2025?",
            reference="LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            reference_contexts=("LegacyReporter violates CBDT-2025.", "transfers_v1 violates CBDT-2025."),
        )
        calls = {"n": 0}

        async def fake_measure(question: str, retriever: object, scorer: object = None) -> float:
            del question, retriever, scorer
            calls["n"] += 1
            return 5000.0 if calls["n"] == 1 else 12.0

        async def fake_agent(question: str, retriever: object, *, use_llm: bool = False) -> dict:
            del retriever, use_llm
            return {
                "final_answer": f"answered {question}",
                "retrieved_docs": [Document(page_content="retrieved chunk")],
            }

        with patch("src.Evaluation.system.measure_retrieval_ms", fake_measure), patch(
            "src.Evaluation.system.run_agent",
            fake_agent,
        ):
            rows, elapsed = asyncio.run(collect_system_rows([item], AsyncMock()))
        self.assertEqual(elapsed, 12.0)
        self.assertEqual(rows[0].response, f"answered {item.question}")
        self.assertEqual(rows[0].retrieved_contexts, ("retrieved chunk",))

    def test_evaluate_responses_reads_ragas_score_rows_and_applies_the_gates(self) -> None:
        from unittest.mock import patch

        @dataclass
        class _Result:
            scores: list[dict[str, float]]

        triplets = generate_triplets(_corpus(), count=2)
        filled = [
            EvalTriplet(
                question=item.question,
                reference=item.reference,
                reference_contexts=item.reference_contexts,
                response="LegacyReporter violates CBDT-2025 via schema transfers_v1.",
                retrieved_contexts=("LegacyReporter violates CBDT-2025 via schema transfers_v1.",),
            )
            for item in triplets
        ]
        passing = _Result(
            [
                {
                    "faithfulness": 0.93,
                    "answer_relevancy": 0.88,
                    "llm_context_precision_with_reference": 0.86,
                    "context_recall": 0.80,
                }
            ]
        )
        with patch("src.Evaluation.ragas_eval.evaluate", return_value=passing) as evaluate:
            report = evaluate_responses(
                filled,
                llm=object(),
                embeddings=object(),
                retrieval_ms=100,
            )
        self.assertEqual(evaluate.call_count, 1)
        self.assertIs(evaluate.call_args.kwargs["llm"].__class__, object)
        self.assertEqual(len(evaluate.call_args.args[0].samples), 2)
        self.assertIn(
            "LegacyReporter violates CBDT-2025",
            evaluate.call_args.args[0].samples[0].response,
        )
        self.assertIsInstance(report, BenchmarkReport)
        self.assertTrue(report.targets_met())

        failing = _Result(
            [
                {
                    "faithfulness": 0.90,
                    "answer_relevancy": 0.88,
                    "llm_context_precision_with_reference": 0.86,
                    "context_recall": 0.80,
                }
            ]
        )
        with patch("src.Evaluation.ragas_eval.evaluate", return_value=failing):
            short = evaluate_responses(filled, llm=object(), embeddings=object(), retrieval_ms=100)
        self.assertFalse(short.targets_met())

        untimed = BenchmarkReport(
            sample_count=2,
            faithfulness=0.95,
            answer_relevancy=0.90,
            context_precision=0.90,
            context_recall=0.90,
            retrieval_ms=None,
        )
        self.assertFalse(untimed.targets_met())
        self.assertNotIn("NaN", untimed.to_json())
        missing = BenchmarkReport(
            sample_count=1,
            faithfulness=float("nan"),
            answer_relevancy=0.90,
            context_precision=0.90,
            context_recall=0.90,
            retrieval_ms=100,
        )
        self.assertFalse(missing.targets_met())
        self.assertNotIn("NaN", missing.to_json())
        self.assertIn("null", missing.to_json())

    def test_a_system_row_requires_an_agent_answer(self) -> None:
        triplets = generate_triplets(_corpus(), count=1)
        with self.assertRaises(ValueError):
            to_evaluation_dataset(triplets)

    def test_evaluate_command_sends_agent_rows_to_ragas(self) -> None:
        import sys
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from unittest.mock import AsyncMock, patch

        from src.Evaluation.pipeline import main
        from src.Evaluation.report import BenchmarkReport
        from src.Evaluation.synthetic import EvalTriplet

        item = EvalTriplet(
            question="Which records show that LegacyReporter and transfers_v1 violate CBDT-2025?",
            reference="LegacyReporter violates CBDT-2025 via schema transfers_v1.",
            reference_contexts=("one", "two"),
        )
        answered = EvalTriplet(
            question=item.question,
            reference=item.reference,
            reference_contexts=item.reference_contexts,
            response="agent answer",
            retrieved_contexts=("agent chunk",),
        )
        report = BenchmarkReport(1, 0.95, 0.9, 0.9, 0.8, retrieval_ms=10)

        with TemporaryDirectory() as tmp:
            triplet_path = Path(tmp) / "triples.json"
            report_path = Path(tmp) / "report.json"
            triplet_path.write_text("[]", encoding="utf-8")
            argv = ["pipeline", "evaluate", "--triplets", str(triplet_path), "--report", str(report_path)]
            with (
                patch.object(sys, "argv", argv),
                patch("src.Evaluation.pipeline.load_triplets", return_value=[item]),
                patch("src.Retrieval.hybrid.ChronoHybridRetriever", return_value=object()),
                patch(
                    "src.Evaluation.pipeline.collect_system_rows",
                    new=AsyncMock(return_value=([answered], 10.0)),
                ) as collect,
                patch("src.Evaluation.pipeline.ollama_judge", return_value=(object(), object())),
                patch("src.Evaluation.pipeline.evaluate_responses", return_value=report) as score,
            ):
                main()
            self.assertTrue(report_path.exists())
            self.assertNotIn("NaN", report_path.read_text(encoding="utf-8"))
        collect.assert_called_once()
        scored_rows = score.call_args.args[0]
        self.assertEqual(scored_rows[0].response, "agent answer")
        self.assertEqual(scored_rows[0].retrieved_contexts, ("agent chunk",))
        self.assertEqual(score.call_args.kwargs["retrieval_ms"], 10.0)


class LatencyTests(unittest.TestCase):
    def test_retrieval_clock_asks_for_50_and_stays_under_the_budget(self) -> None:
        retriever = _Retriever([Document(page_content="LegacyReporter violates CBDT-2025.")])
        elapsed = asyncio.run(
            measure_retrieval_ms(
                "Which microservice and schema violate CBDT-2025?",
                retriever,
            )
        )
        self.assertEqual(retriever.top_n, 50)
        self.assertTrue(within_budget(elapsed))
        self.assertFalse(within_budget(2000))
        self.assertTrue(within_budget(1999.9))


if __name__ == "__main__":
    unittest.main()
