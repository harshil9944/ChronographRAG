"""Regression tests for bugs found in the query path on 12 Dec 2026."""

from __future__ import annotations

import asyncio

from langchain_core.documents import Document

from src.Agent.retrieve import parallel_retrieve
from src.Agent.state import initial_state
from src.Compression.compress import compress_documents
from src.Compression.prune import prune_document
from src.Compression.rerank import CANDIDATE_N, lexical_score


class _PerVersion:
    async def ainvoke(self, query, *args, top_n=50, **kwargs):
        tag, doc_id = ("V1", "d1") if "version 1" in query else ("V2", "d2")
        return [
            Document(page_content=f"{tag} passage {i} on the third step assessment",
                     metadata={"source": "qdrant", "page": 3, "doc_id": doc_id, "version_match": True})
            for i in range(50)
        ]


def _comparison_state():
    state = initial_state("How did the third step change between version 1.0 and version 2.0?")
    state["sub_queries"] = ["third step assessment version 1", "third step assessment version 2"]
    return state


def test_every_sub_query_reaches_the_reranker():
    pool = asyncio.run(parallel_retrieve(_comparison_state(), _PerVersion()))["retrieved_docs"]
    head = pool[:CANDIDATE_N]
    assert sum("V1" in d.page_content for d in head) == CANDIDATE_N // 2
    assert sum("V2" in d.page_content for d in head) == CANDIDATE_N // 2


def test_comparison_keeps_both_versions_after_compression():
    state = _comparison_state()
    pool = asyncio.run(parallel_retrieve(state, _PerVersion()))["retrieved_docs"]
    kept = compress_documents(state["query"], pool, lexical_score)
    assert {d.metadata["doc_id"] for d in kept} == {"d1", "d2"}


def test_identical_text_in_two_versions_is_not_merged():
    same = [Document(page_content="The sixth and final step is to re-evaluate.",
                     metadata={"source": "qdrant", "page": 4, "doc_id": d}) for d in ("d1", "d2")]

    class _Same:
        async def ainvoke(self, *a, **k):
            return same

    state = initial_state("What is the sixth step?")
    state["sub_queries"] = ["sixth step"]
    out = asyncio.run(parallel_retrieve(state, _Same()))["retrieved_docs"]
    assert [d.metadata["doc_id"] for d in out] == ["d1", "d2"]


def test_pruning_keeps_whole_sentences_across_pdf_lines():
    lines = [
        {"line": 1, "text": "In the absence of an adequacy decision, you need to rely on one of the"},
        {"line": 2, "text": "tools listed under Article 46 for transfers that are regular and repetitive."},
        {"line": 3, "text": "Only in some cases of occasional and non-repetitive transfers you may be"},
        {"line": 4, "text": "able to rely on one of the derogations in Article 49, if you meet the"},
        {"line": 5, "text": "conditions."},
        {"line": 6, "text": "Supervisory authorities will continue developing guidance for exporters."},
    ]
    doc = Document(page_content="\n".join(l["text"] for l in lines), metadata={"lines": lines})
    pruned = prune_document("When may Article 49 derogations be relied on?", doc, lexical_score, threshold=0.02)
    kept = [l["line"] for l in pruned.metadata["lines"]]
    assert kept[:5] == [1, 2, 3, 4, 5]          # sentences kept whole, incl. "conditions."
    assert pruned.page_content.rstrip().endswith("conditions.")
    assert pruned.metadata["line_number"] == 1


def test_pruning_still_drops_unrelated_sentences():
    lines = [
        {"line": 1, "text": "Derogations under Article 49 must stay exceptional."},
        {"line": 2, "text": "Weather in Brussels was mild that week."},
    ]
    doc = Document(page_content="\n".join(l["text"] for l in lines), metadata={"lines": lines})
    pruned = prune_document("When may Article 49 derogations be relied on?", doc, lexical_score, threshold=0.02)
    assert [l["line"] for l in pruned.metadata["lines"]] == [1]


def test_registry_failure_is_not_cached():
    from src.Retrieval.hybrid import ChronoHybridRetriever

    calls = {"n": 0}

    class _Store:
        async def document_versions(self):
            calls["n"] += 1
            if calls["n"] == 1:
                raise ConnectionError("neo4j restarting")
            return ["ok"]

    retriever = ChronoHybridRetriever.model_construct()
    retriever._registry = None

    async def _store():
        return _Store()

    retriever._graph_store = _store
    assert asyncio.run(retriever._versions()) == []
    assert asyncio.run(retriever._versions()) == ["ok"]
