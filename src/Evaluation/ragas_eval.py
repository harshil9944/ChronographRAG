"""Run Ragas on ChronoGraph-RAG answers.

Metrics are the ones named in the spec: faithfulness, answer relevancy, and
context precision. Context recall is reported beside them.
The rows are the agent's answer and the chunks it retrieved.
"""

from __future__ import annotations

import math
import os

from src.Evaluation.compat import install_ragas_import_shims

install_ragas_import_shims()

from ragas import EvaluationDataset, SingleTurnSample, evaluate
from ragas.metrics import (
    AnswerRelevancy,
    Faithfulness,
    LLMContextPrecisionWithReference,
    LLMContextRecall,
)

from src.Evaluation.report import BenchmarkReport
from src.Evaluation.synthetic import EvalTriplet


def ragas_metrics() -> list:
    return [
        Faithfulness(),
        AnswerRelevancy(),
        LLMContextPrecisionWithReference(),
        LLMContextRecall(),
    ]


def to_evaluation_dataset(triplets: list[EvalTriplet]) -> EvaluationDataset:
    samples = [SingleTurnSample(**_sample_fields(triplet)) for triplet in triplets]
    return EvaluationDataset(samples=samples)


def evaluate_responses(
    triplets: list[EvalTriplet],
    *,
    llm: object,
    embeddings: object,
    show_progress: bool = False,
    retrieval_ms: float | None = None,
) -> BenchmarkReport:
    dataset = to_evaluation_dataset(triplets)
    result = evaluate(
        dataset,
        metrics=ragas_metrics(),
        llm=llm,
        embeddings=embeddings,
        show_progress=show_progress,
    )
    return report_from_result(result, sample_count=len(triplets), retrieval_ms=retrieval_ms)


def report_from_result(
    result: object,
    *,
    sample_count: int,
    retrieval_ms: float | None = None,
) -> BenchmarkReport:
    means = _means(result)
    return BenchmarkReport(
        sample_count=sample_count,
        faithfulness=_required(means, "faithfulness"),
        answer_relevancy=_required(means, "answer_relevancy"),
        context_precision=_required(means, "llm_context_precision_with_reference"),
        context_recall=_required(means, "context_recall"),
        retrieval_ms=retrieval_ms,
    )


def ollama_judge(model: str | None = None) -> tuple[object, object]:
    """Local judge. Ragas scores the answers; it does not replace the retriever."""
    from langchain_core.embeddings import Embeddings
    from langchain_ollama import ChatOllama
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper

    from src.Ingestion.embeddings import embed_texts

    class _LocalEmbeddings(Embeddings):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return embed_texts(list(texts)).tolist()

        def embed_query(self, text: str) -> list[float]:
            return self.embed_documents([text])[0]

    # format="json" makes Ollama return bare JSON. Small models otherwise wrap it in
    # chatter ("Here is the output in JSON format: ...") and Ragas cannot parse it.
    chat = ChatOllama(
        model=model or os.getenv("JUDGE_LLM") or os.getenv("GRAPH_LLM", "llama3.2:3b"),
        temperature=0,
        format="json",
        # Thinking models (qwen3.5) are much slower as judges; JUDGE_NO_THINK=1 turns thinking off.
        **({"reasoning": False} if os.getenv("JUDGE_NO_THINK") == "1" else {}),
        **({"num_ctx": int(os.environ["JUDGE_NUM_CTX"])} if os.getenv("JUDGE_NUM_CTX") else {}),
    )
    return LangchainLLMWrapper(chat), LangchainEmbeddingsWrapper(_LocalEmbeddings())


def _sample_fields(triplet: EvalTriplet) -> dict[str, object]:
    if triplet.response is None or triplet.retrieved_contexts is None:
        raise ValueError(f"Agent answer has not been collected for: {triplet.question}")
    return {
        "user_input": triplet.question,
        "response": triplet.response,
        "retrieved_contexts": list(triplet.retrieved_contexts),
        "reference": triplet.reference,
    }


def _means(result: object) -> dict[str, float]:
    rows = getattr(result, "scores", None)
    if not isinstance(rows, list) or not rows or not isinstance(rows[0], dict):
        raise ValueError("Ragas result has no score rows.")
    means: dict[str, float] = {}
    for key in rows[0]:
        values = [float(row[key]) for row in rows]
        usable = [value for value in values if not math.isnan(value)]
        means[str(key)] = sum(usable) / len(usable) if usable else float("nan")
    return means


def _required(means: dict[str, float], key: str) -> float:
    if key not in means:
        raise ValueError(f"Ragas result is missing {key}.")
    return means[key]
