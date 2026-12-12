"""Agent prompts are not tied to the sample corpus, and citations name the source file."""

from __future__ import annotations

from langchain_core.documents import Document

from src.Agent.decompose import _DECOMPOSE_SYSTEM
from src.Agent.evaluate import _EVAL_SYSTEM
from src.Agent.reformulate import _REFORMULATE_SYSTEM
from src.Compression.chain import _SYSTEM as ANSWER_SYSTEM
from src.Compression.citations import citation_anchor
from src.Retrieval.hybrid import _file_name


def test_prompts_do_not_require_sample_corpus_entities():
    for prompt in (_DECOMPOSE_SYSTEM, _EVAL_SYSTEM, _REFORMULATE_SYSTEM):
        assert "microservice" not in prompt.lower()
        assert "version" in prompt.lower()


def test_relevance_prompt_accepts_partial_and_one_sided_comparisons():
    assert "even if" in _EVAL_SYSTEM
    assert "at least" in _EVAL_SYSTEM and "one side" in _EVAL_SYSTEM


def test_answer_prompt_handles_versions_and_partial_answers():
    text = ANSWER_SYSTEM.lower()
    assert "which version" in text
    assert "only part" in text
    assert "do not add facts" in text


def test_citation_names_the_file_and_date_when_known():
    doc = Document(page_content="x", metadata={
        "doc_id": "36d34fe340cc140f", "file": "edpb_rec_01_2020_v2_2021-06.pdf",
        "timestamp": "2021-06-21", "page": 4, "line_number": 41})
    assert citation_anchor(doc) == "[edpb_rec_01_2020_v2_2021-06.pdf, Page 4, Line 41, version dated 2021-06-21]"


def test_citation_keeps_old_format_without_file():
    doc = Document(page_content="x", metadata={"source": "neo4j", "page": 4, "line_number": 13, "version": "v2.1"})
    assert citation_anchor(doc) == "[neo4j, Page 4, Line 13, version v2.1]"


def test_file_name_from_windows_and_posix_paths():
    assert _file_name(r"E:\\MY PROJECT\\data\\public\\v1.pdf") == "v1.pdf"
    assert _file_name("data/public/v2.pdf") == "v2.pdf"
    assert _file_name(None) is None


def test_citation_skips_placeholder_timestamp():
    doc = Document(page_content="x", metadata={"file": "v1.pdf", "timestamp": "unversioned", "page": 1})
    assert citation_anchor(doc) == "[v1.pdf, Page 1, version unversioned]"


def test_citation_does_not_repeat_the_word_version():
    doc = Document(page_content="x", metadata={"file": "v1.pdf", "page": 3, "version": "version 1.0, adopted 2020-11-10"})
    assert citation_anchor(doc) == "[v1.pdf, Page 3, version 1.0, adopted 2020-11-10]"


def test_relevance_check_sees_text_beyond_500_characters(monkeypatch):
    import src.Agent.evaluate as ev

    seen = {}

    class _Fake:
        def with_structured_output(self, schema):
            return self

        def invoke(self, messages):
            seen["text"] = messages[1].content
            return ev.RelevanceVerdict(is_relevant=True)

    monkeypatch.setattr("src.Agent.llm.agent_chat", lambda: _Fake())
    long_passage = "Background text. " * 60 + "The key sentence about occasional and non-repetitive transfers."
    ev._llm_is_relevant("When may derogations be used?", [Document(page_content=long_passage)])
    assert "occasional and non-repetitive" in seen["text"]
