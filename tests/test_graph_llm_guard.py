"""LLM graph extraction survives a small model's repetition loop."""

from __future__ import annotations

import json
import warnings

import pytest

from src.Retrieval.extract import (
    extract_graph,
    extract_graph_llm,
    sanitize_extraction,
    text_windows,
)

LOOPED = [{"label": "Topic", "key": name} for name in ("Third country", "Legislation", "Practice")] * 600


class _Reply:
    def __init__(self, content: str) -> None:
        self.content = content


class FakeLLM:
    """Returns canned replies in order, one per window."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def invoke(self, messages):  # noqa: ANN001
        self.calls += 1
        return _Reply(self.replies.pop(0) if self.replies else "{}")


def test_loop_with_half_written_last_item_keeps_unique_valid_entities():
    payload = {"entities": LOOPED + [{"label": "Surveillance"}], "relations": []}
    result = sanitize_extraction(payload)
    assert [e.key for e in result.entities] == ["Third country", "Legislation", "Practice"]


def test_caps_and_drops_invalid_relations():
    relations = [
        {"source_key": "SCC", "source_label": "TransferTool", "target_key": "GDPR",
         "target_label": "Regulation", "rel_type": "GOVERNED_BY"},
        {"source_key": "SCC", "source_label": "TransferTool", "target_key": "GDPR",
         "target_label": "Regulation", "rel_type": "GOVERNED_BY"},
        {"source_key": "", "source_label": "X", "target_key": "Y", "target_label": "Z", "rel_type": "R"},
    ]
    many = [{"label": "Topic", "key": f"k{i}"} for i in range(40)]
    result = sanitize_extraction({"entities": many, "relations": relations})
    assert len(result.entities) == 15
    assert len(result.relations) == 1


def test_windows_cover_only_the_first_max_chars_and_end_on_sentences():
    text = ("Sentence number one is here. " * 400)
    pieces = text_windows(text, max_chars=6000, window=1500)
    assert 4 <= len(pieces) <= 6
    assert sum(len(p) for p in pieces) <= 6000
    assert all(p.endswith(".") for p in pieces[:-1])


def test_one_broken_window_does_not_sink_the_others():
    good = json.dumps({"entities": [{"label": "Regulation", "key": "GDPR"}], "relations": []})
    llm = FakeLLM([good, '{"entities": [{"label": "Surv', good])
    text = "A sentence about transfers. " * 200
    result = extract_graph_llm(text, llm=llm)
    assert llm.calls >= 3
    assert [e.key for e in result.entities] == ["GDPR"]


def test_all_windows_broken_raises_so_rules_take_over():
    llm = FakeLLM(["not json"] * 10)
    with pytest.raises(RuntimeError):
        extract_graph_llm("Short text about CBDT-2025.", llm=llm)


def test_extract_graph_falls_back_to_rules_when_llm_unusable(monkeypatch):
    import src.Retrieval.extract as module

    def broken(text, *, model=None, llm=None):
        raise RuntimeError("no window returned usable JSON")

    monkeypatch.setattr(module, "extract_graph_llm", broken)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = extract_graph("LegacyReporter violates CBDT-2025.", use_llm=True)
    assert any(e.key == "CBDT-2025" for e in result.entities)


@pytest.mark.parametrize(
    ("raw", "iso"),
    [
        ("18 June 2021", "2021-06-18"),
        ("2021-06-18", "2021-06-18"),
        ("June 2021", "2021-06-01"),
        ("Q1 2023", "2023-01-01"),
        ("10/11/2020", "2020-11-10"),
        ("2020", "2020-01-01"),
        ("soon", None),
        (None, None),
    ],
)
def test_iso_date_normalizes_what_the_model_writes(raw, iso):
    from src.Retrieval.extract import iso_date

    assert iso_date(raw) == iso


def test_entity_dates_are_iso_before_they_reach_neo4j():
    payload = {"entities": [{"label": "Document", "key": "Recommendations 01/2020 v2",
                             "valid_from": "18 June 2021", "valid_to": "not stated"}]}
    entity = sanitize_extraction(payload).entities[0]
    assert (entity.valid_from, entity.valid_to) == ("2021-06-18", None)
