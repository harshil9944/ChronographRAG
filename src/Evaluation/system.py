"""Run the agent on each benchmark question and keep its answer and chunks."""

from __future__ import annotations

from dataclasses import replace

from langchain_core.documents import Document

from src.Agent.graph import run_agent
from src.Agent.retrieve import SupportsAInvoke
from src.Evaluation.latency import measure_retrieval_ms
from src.Evaluation.synthetic import EvalTriplet


async def collect_system_rows(
    triplets: list[EvalTriplet],
    retriever: SupportsAInvoke,
) -> tuple[list[EvalTriplet], float]:
    """Return agent rows and the slowest retrieval time after a discarded warmup."""
    if not triplets:
        raise ValueError("No benchmark triples to score.")
    await measure_retrieval_ms(triplets[0].question, retriever)
    timings: list[float] = []
    answered: list[EvalTriplet] = []
    for item in triplets:
        elapsed = await measure_retrieval_ms(item.question, retriever)
        state = await run_agent(item.question, retriever, use_llm=False)
        timings.append(elapsed)
        docs = state["retrieved_docs"]
        answered.append(
            replace(
                item,
                response=state["final_answer"],
                retrieved_contexts=tuple(_chunk_text(doc) for doc in docs),
            )
        )
    return answered, max(timings)


def _chunk_text(doc: Document) -> str:
    return doc.page_content
