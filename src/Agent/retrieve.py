"""Fan out sub-queries through an injected ChronoHybridRetriever."""

from __future__ import annotations

import asyncio
from typing import Any, Protocol

from langchain_core.documents import Document

from src.Agent.state import ChronoGraphState, warn_rule_fallback
from src.Compression.rerank import CANDIDATE_N


class SupportsAInvoke(Protocol):
    async def ainvoke(self, query: str, *args: Any, **kwargs: Any) -> list[Document]:
        """Same entry ChronoHybridRetriever exposes. The node does not open stores."""


async def parallel_retrieve(state: ChronoGraphState, retriever: SupportsAInvoke) -> dict[str, list[Document]]:
    sub_queries = state["sub_queries"]
    batches = await asyncio.gather(
        *(retriever.ainvoke(sub_query, top_n=CANDIDATE_N) for sub_query in sub_queries),
        return_exceptions=True,
    )
    ranked: list[list[Document]] = []
    for batch in batches:
        if isinstance(batch, BaseException):
            warn_rule_fallback("Sub-query retrieval", batch)
            continue
        ranked.append(list(batch))
    docs: list[Document] = []
    seen: set[tuple[str, str, str, str]] = set()
    # Interleave by rank (1st of every sub-query, then 2nd, ...). The reranker scores only
    # the first CANDIDATE_N passages, so appending batch after batch meant the second
    # sub-query (e.g. the other version in a comparison) was never scored at all.
    for doc in _round_robin(ranked):
        meta = doc.metadata or {}
        key = (
            doc.page_content,
            str(meta.get("doc_id") or meta.get("source", "")),
            str(meta.get("source", "")),
            str(meta.get("page", "")),
        )
        if key in seen:
            continue
        seen.add(key)
        docs.append(doc)
    return {"retrieved_docs": docs}


def _round_robin(batches: list[list[Document]]) -> list[Document]:
    out: list[Document] = []
    for rank in range(max((len(batch) for batch in batches), default=0)):
        for batch in batches:
            if rank < len(batch):
                out.append(batch[rank])
    return out


def make_retriever(retriever: SupportsAInvoke):
    async def retrieve(state: ChronoGraphState) -> dict[str, list[Document]]:
        return await parallel_retrieve(state, retriever)

    return retrieve
