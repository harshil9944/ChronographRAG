"""Rows the query console prints. No terminal control codes live here."""

from __future__ import annotations

from dataclasses import dataclass

from langchain_core.documents import Document

from src.Agent.state import ChronoGraphState
from src.Compression.citations import citation_anchor


@dataclass(frozen=True)
class HitRow:
    citation: str
    score: str
    preview: str


def hit_rows(docs: list[Document], *, preview_chars: int = 160) -> list[HitRow]:
    return [_hit_row(doc, preview_chars=preview_chars) for doc in docs]


def _hit_row(doc: Document, *, preview_chars: int) -> HitRow:
    meta = doc.metadata or {}
    score = meta.get("rerank_score", meta.get("rrf_score"))
    if isinstance(score, float):
        shown = f"{score:.4f}"
    elif score is None:
        shown = ""
    else:
        shown = str(score)
    preview = " ".join(doc.page_content.split())
    if len(preview) > preview_chars:
        preview = preview[: preview_chars - 1] + "…"
    return HitRow(citation=citation_anchor(doc), score=shown, preview=preview)


def status_line(state: ChronoGraphState, elapsed_ms: float) -> str:
    verdict = "accepted" if state["is_context_valid"] else "insufficient"
    retries = state["retry_count"]
    return f"{verdict}  {elapsed_ms:.0f} ms  retries {retries}  {len(state['retrieved_docs'])} chunks"
