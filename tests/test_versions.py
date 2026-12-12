"""Release timeline, version cues in questions, and version-aware retrieval/reranking.

Uses phrasings and documents that are not in the EDPB benchmark questions.
"""

from __future__ import annotations

import asyncio

from langchain_core.documents import Document

from src.Compression.compress import prefer_versions
from src.Retrieval.extract import parse_query_window
from src.Retrieval.hybrid import ChronoHybridRetriever
from src.Retrieval.versions import (
    DocumentVersion,
    describe_document,
    link_versions,
    parse_version_cues,
    resolve_targets,
    version_facts,
)

DRAFT = "Guidelines 05/2021 on data retention policies Adopted - version for public consultation Adopted on 3 March 2021"
FINAL = ("Guidelines 05/2021 on data retention policies Version 2.1 Adopted on 9 September 2022 "
         "Version history Version 2.1 9 September 2022 Adoption after consultation "
         "Version 1.0 3 March 2021 Adoption for public consultation")
OTHER = "Annual report 2022 of the supervisory board Adopted on 1 May 2023"


def _registry() -> list[DocumentVersion]:
    docs = [
        describe_document(FINAL, file="final.pdf", doc_id="F"),
        describe_document(DRAFT, file="draft.pdf", doc_id="D"),
        describe_document(OTHER, file="report.pdf", doc_id="R"),
    ]
    return link_versions(docs, {"F": FINAL, "D": DRAFT, "R": OTHER})


def test_registry_reads_versions_dates_and_supersedes_from_the_text():
    reg = {d.doc_id: d for d in _registry()}
    assert reg["D"].version == "1.0"            # filled from the final's version history
    assert reg["D"].status == "consultation draft"
    assert reg["F"].version == "2.1" and reg["F"].status is None
    assert reg["F"].supersedes == "D" and reg["D"].valid_to == "2022-09-09"
    assert reg["R"].supersedes is None and reg["R"].series != reg["F"].series
    assert any("supersedes draft.pdf" in fact for fact in version_facts(list(reg.values())))


def test_cues_ignore_document_numbers():
    cues = parse_version_cues("What does Guidelines 05/2021 say about retention?")
    assert cues.windows == () and not cues.any()
    assert parse_query_window("Recommendations 01/2020 overview") == (None, None)
    assert parse_query_window("changes between Q1 2023 and Q3 2025") == ("2023-01-01", "2025-09-30")


def test_cues_read_versions_dates_and_wording():
    c = parse_version_cues("Per v2.1, published 9 September 2022, what is the retention limit?")
    assert c.versions == ("2.1",) and ("2022-09-09", "2022-09-09") in c.windows
    assert parse_version_cues("What did the March 2021 text require?").windows == (("2021-03-01", "2021-03-31"),)
    assert parse_version_cues("In the latest guidelines, who signs off?").latest
    assert parse_version_cues("Compare the draft and the adopted text").comparison


def test_resolve_targets_for_different_phrasings():
    reg = _registry()
    ids = lambda q: [d.doc_id for d in resolve_targets(parse_version_cues(q), reg)]  # noqa: E731
    assert ids("What did the March 2021 version say about deletion?") == ["D"]
    assert ids("Under v2.1, how long can logs be kept?") == ["F"]
    assert ids("In the original consultation text, who approves retention?") == ["D"]
    assert ids("What is the current rule on backups?") == ["F"]
    assert ids("How did the retention rule evolve from the draft to the final text?") == ["D", "F"]
    assert ids("What is the retention limit for logs?") == []      # no cue: no preference


def test_prefer_versions_bonus_and_quota_for_comparisons():
    def doc(i, did, match):
        return Document(page_content=f"p{i}", metadata={"doc_id": did, "version_match": match})
    ranked = [(0.9, doc(1, "F", False)), (0.8, doc(2, "F", False)), (0.75, doc(3, "D", True))]
    assert prefer_versions(ranked, 1)[0][1].page_content == "p3"     # 0.75 + 0.2 beats 0.9
    both = [(0.9 - i * 0.01, doc(i, "F", True)) for i in range(6)] + [(0.1, doc(9, "D", True)), (0.05, doc(10, "D", True))]
    kept = prefer_versions(both, 4)
    assert sum(d.metadata["doc_id"] == "D" for _, d in kept) == 2 and len(kept) == 4
    plain = [(0.5, doc(1, "F", False)), (0.4, doc(2, "D", False))]
    assert [d.page_content for _, d in prefer_versions(plain, 2)] == ["p1", "p2"]


def test_retriever_labels_releases_and_adds_timeline():
    reg = _registry()
    docs = [Document(page_content="x", metadata={"doc_id": "D"}), Document(page_content="y", metadata={"source": "neo4j"})]
    out = ChronoHybridRetriever._label_versions(docs, reg, ["D"])
    assert out[0].metadata["version"].startswith("version 1.0, adopted 2021-03-03")
    assert out[0].metadata["version_match"] is True and "version" not in out[1].metadata
    timeline = ChronoHybridRetriever._timeline_doc(reg, [d for d in reg if d.doc_id == "D"])
    assert timeline is not None and "final.pdf is version 2.1" in timeline.page_content
    assert "report.pdf" not in timeline.page_content


def test_graph_branch_skips_questions_with_nothing_to_anchor():
    retriever = ChronoHybridRetriever.model_construct()
    assert asyncio.run(retriever._graph_branch("What is the first step of the roadmap?")) == []
