"""Rule-based decomposition keeps version numbers whole and works outside the sample corpus."""

from __future__ import annotations

from src.Agent.decompose import deterministic_sub_queries, key_terms
from src.Agent.reformulate import rewrite_sub_queries
from src.Retrieval.versions import parse_version_cues


def test_decimal_version_numbers_are_not_sentence_breaks():
    parts = deterministic_sub_queries("What changed in version 2.1 of the retention guidelines?")
    assert all(p not in {"1", "0"} and not p.startswith("1 ") for p in parts)
    assert any("version 2.1" in p for p in parts)


def test_abbreviations_and_article_numbers_stay_whole():
    parts = deterministic_sub_queries("See Art. 46(1), e.g. standard clauses. What does it require?")
    assert parts[0] == "See Art. 46(1), e.g. standard clauses"


def test_comparison_gets_one_sub_query_per_version_naming_only_that_version():
    parts = deterministic_sub_queries("How did the deletion rule differ between v1.2 and v3.0?")
    per_version = [p for p in parts if p.endswith(("version 1.2", "version 3"))]
    assert len(per_version) == 2
    for part in per_version:
        assert parse_version_cues(part).versions in {("1.2",), ("3",)}


def test_no_microservice_placeholder_for_documents_without_entities():
    parts = deterministic_sub_queries("When must an exporter suspend a transfer?")
    assert len(parts) >= 2
    assert not any("microservice" in p.lower() for p in parts)
    retry = rewrite_sub_queries("When must an exporter suspend a transfer?", [], 0)
    assert not any("microservice" in p.lower() for p in retry)


def test_sample_corpus_split_is_unchanged():
    parts = deterministic_sub_queries(
        "Trace security policy changes between Q1 2023 and Q3 2025. "
        "Which microservice and schema violate CBDT-2025?"
    )
    assert parts == [
        "Trace security policy changes between Q1 2023 and Q3 2025",
        "Which microservice violates CBDT-2025",
        "Which schema violates CBDT-2025",
    ]


def test_key_terms_keep_numbers_and_drop_filler():
    assert key_terms("When may Article 49 derogations be relied on in 2021?") == "Article 49 derogations relied 2021"
