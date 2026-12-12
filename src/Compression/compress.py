"""Rerank the candidate pool, then prune each surviving chunk."""

from __future__ import annotations

import os

from langchain_core.documents import Document

from src.Compression.citations import citation_anchor
from src.Compression.prune import prune_document
from src.Compression.rerank import CANDIDATE_N, RERANK_M, Scorer, rerank_documents, sentence_threshold_for


VERSION_BONUS = float(os.getenv("VERSION_BONUS", "0.2"))
VERSION_QUOTA = 2


def prefer_versions(ranked: list[tuple[float, Document]], top_m: int) -> list[tuple[float, Document]]:
    """Keep the release the question asks about from being reranked away.

    The reranker scores word overlap, and the words "version 1.0" or "November 2020"
    do not appear in the passages, so a passage from the targeted release gets a small
    bonus. When two or more releases are targeted (a comparison), each keeps at least
    VERSION_QUOTA passages so both sides of the change reach the answer.
    """
    adjusted = sorted(
        ((score + (VERSION_BONUS if (doc.metadata or {}).get("version_match") else 0.0), doc) for score, doc in ranked),
        key=lambda item: item[0],
        reverse=True,
    )
    targets = list(dict.fromkeys(
        str(doc.metadata.get("doc_id")) for _, doc in adjusted if (doc.metadata or {}).get("version_match")
    ))
    if len(targets) < 2:
        return adjusted[:top_m]
    chosen: list[tuple[float, Document]] = []
    for target in targets:
        chosen += [item for item in adjusted if str(item[1].metadata.get("doc_id")) == target][:VERSION_QUOTA]
    chosen = chosen[:top_m]
    picked = {id(doc) for _, doc in chosen}
    chosen += [item for item in adjusted if id(item[1]) not in picked][: top_m - len(chosen)]
    return sorted(chosen, key=lambda item: item[0], reverse=True)


def compress_documents(
    query: str,
    docs: list[Document],
    scorer: Scorer,
    *,
    candidate_n: int = CANDIDATE_N,
    top_m: int = RERANK_M,
    sentence_threshold: float | None = None,
) -> list[Document]:
    """Rank at most 50 candidates down to RERANK_M (default 8) and strip low-scoring lines."""
    cutoff = sentence_threshold_for(scorer) if sentence_threshold is None else sentence_threshold
    ranked = rerank_documents(
        query,
        docs,
        scorer,
        candidate_n=candidate_n,
        top_m=candidate_n,
    )
    ranked = prefer_versions(ranked, top_m)
    compressed: list[Document] = []
    for score, doc in ranked:
        pruned = prune_document(query, doc, scorer, threshold=cutoff)
        if pruned is None:
            continue
        metadata = dict(pruned.metadata)
        metadata["rerank_score"] = round(score, 6)
        compressed.append(Document(page_content=pruned.page_content, metadata=metadata))
    return compressed


def cited_context(docs: list[Document]) -> str:
    return "\n".join(f"{citation_anchor(doc)} {doc.page_content}" for doc in docs)
