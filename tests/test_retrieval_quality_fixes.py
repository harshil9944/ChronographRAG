"""Paragraph-size chunks, 8 passages after reranking, looser check for comparison
questions, and a separate answer model (AGENT_LLM)."""

from __future__ import annotations

import importlib

import numpy as np
from langchain_core.documents import Document

from src.Agent.evaluate import (
    comparison_context_is_valid,
    evaluate_context,
    is_comparison_question,
)
from src.Ingestion.chunker import SemanticEntropyChunker, merge_to_size


def test_merge_to_size_joins_sentence_chunks_into_paragraphs():
    pieces = [f"Sentence {i} about cross-border data transfers." for i in range(40)]
    merged = merge_to_size(pieces, min_chars=800, max_chars=1600)
    assert len(merged) < len(pieces) / 10
    assert all(len(p) <= 1600 for p in merged)
    assert all(len(p) >= 400 for p in merged)
    assert " ".join(merged) == " ".join(pieces)


def test_merge_to_size_off_keeps_pieces():
    pieces = ["One.", "Two.", "Three."]
    assert merge_to_size(pieces, 0, 1600) == pieces


def test_merge_never_exceeds_max_even_for_a_long_piece():
    pieces = ["a" * 1500, "b" * 300, "c" * 1500]
    merged = merge_to_size(pieces, min_chars=800, max_chars=1600)
    assert all(len(p) <= 1600 for p in merged)
    assert "".join(merged).replace(" ", "") == "".join(pieces)


def test_chunker_merges_when_every_sentence_is_split(monkeypatch):
    text = " ".join(f"Sentence number {i} explains a transfer rule." for i in range(60))
    # orthogonal vectors -> distance 1.0 between every pair -> split after every sentence
    monkeypatch.setattr("src.Ingestion.chunker.embed_texts", lambda s, **k: np.eye(len(s)))
    raw = SemanticEntropyChunker(min_chars=0)._chunk_text(text)
    merged = SemanticEntropyChunker(min_chars=800, max_chars=1600)._chunk_text(text)
    assert len(raw) == 60
    assert 2 <= len(merged) <= 5


def test_rerank_keeps_eight_by_default_and_reads_env(monkeypatch):
    import src.Compression.rerank as rerank

    monkeypatch.delenv("RERANK_M", raising=False)
    assert importlib.reload(rerank).RERANK_M == 8
    monkeypatch.setenv("RERANK_M", "10")
    assert importlib.reload(rerank).RERANK_M == 10
    monkeypatch.delenv("RERANK_M")
    importlib.reload(rerank)


def _doc(text: str, doc_id: str) -> Document:
    return Document(page_content=text, metadata={"doc_id": doc_id, "source": "qdrant"})


def test_detects_comparison_questions():
    assert is_comparison_question("How did the third step change between version 1.0 and version 2.0?")
    assert is_comparison_question("How does the description of derogations differ in the two versions?")
    assert not is_comparison_question("What is the first step of the roadmap?")


def test_comparison_needs_two_sources_that_share_the_subject():
    v1 = _doc("The third step assesses third country legislation.", "aaa")
    v2 = _doc("The third step assesses law and practices of the third country.", "bbb")
    q = "How did the third step change between version 1.0 and version 2.0?"
    assert comparison_context_is_valid(q, [v1, v2])
    assert not comparison_context_is_valid(q, [v1, _doc("Third step text again.", "aaa")])
    assert not comparison_context_is_valid(q, [_doc("Unrelated cooking recipe.", "aaa"), _doc("Weather.", "bbb")])


def test_comparison_passes_when_strict_check_fails(monkeypatch):
    import src.Agent.evaluate as ev

    monkeypatch.setattr(ev, "_llm_is_relevant", lambda q, d: False)
    q = "How did the third step change between version 1.0 and version 2.0?"
    docs = [_doc("Third step: legislation of the third country.", "aaa"),
            _doc("Third step: law and practices in force.", "bbb")]
    state = {"query": q, "retrieved_docs": docs}
    assert evaluate_context(state, use_llm=True) == {"is_context_valid": True}
    plain = {"query": "What is the third step?", "retrieved_docs": docs}
    assert evaluate_context(plain, use_llm=True) == {"is_context_valid": False}


def test_agent_model_prefers_agent_llm(monkeypatch):
    from src.Agent.llm import agent_chat, agent_model_name

    monkeypatch.delenv("AGENT_LLM", raising=False)
    monkeypatch.setenv("GRAPH_LLM", "llama3.2:3b")
    assert agent_model_name() == "llama3.2:3b"
    monkeypatch.setenv("AGENT_LLM", "qwen3.5:4b")
    monkeypatch.setenv("AGENT_NO_THINK", "1")
    chat = agent_chat()
    assert chat.model == "qwen3.5:4b"
    assert chat.reasoning is False
