"""Time multi-hop retrieval and reranking against the 2000 ms budget."""

from __future__ import annotations

import time

from src.Agent.decompose import deterministic_sub_queries
from src.Agent.retrieve import SupportsAInvoke, parallel_retrieve
from src.Agent.state import initial_state
from src.Compression.compress import compress_documents
from src.Compression.rerank import Scorer, lexical_score
from src.Evaluation.report import RETRIEVAL_BUDGET_MS


def within_budget(elapsed_ms: float, budget_ms: float = RETRIEVAL_BUDGET_MS) -> bool:
    return elapsed_ms < budget_ms


async def measure_retrieval_ms(
    question: str,
    retriever: SupportsAInvoke,
    scorer: Scorer | None = None,
) -> float:
    """Clock sub-query retrieval plus compression. Generation is outside this clock."""
    state = initial_state(question)
    state["sub_queries"] = deterministic_sub_queries(question)
    started = time.perf_counter()
    retrieved = await parallel_retrieve(state, retriever)
    compress_documents(question, retrieved["retrieved_docs"], scorer or lexical_score)
    return (time.perf_counter() - started) * 1000
