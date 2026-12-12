"""Drop sentences and source lines that do not clear a relevance threshold."""

from __future__ import annotations

import re

from langchain_core.documents import Document

from src.Compression.rerank import Scorer, score_texts
from src.Ingestion.chunker import split_sentences


def token_count(text: str) -> int:
    return len(text.split())


def prune_text(
    query: str,
    text: str,
    scorer: Scorer,
    *,
    threshold: float = 0.02,
) -> str | None:
    """Return the kept sentences, or None when every sentence is under the cutoff."""
    sentences = split_sentences(text)
    if not sentences:
        return None
    scores = score_texts(scorer, query, sentences)
    kept = [sentence for sentence, score in zip(sentences, scores, strict=True) if score >= threshold]
    if not kept:
        return None
    return " ".join(kept)


def prune_document(
    query: str,
    doc: Document,
    scorer: Scorer,
    *,
    threshold: float,
) -> Document | None:
    """Prune one chunk. A line citation uses the PDF line and that line's box."""
    meta = dict(doc.metadata or {})
    lines = _source_lines(meta.get("lines"))
    if lines:
        kept = _lines_of_kept_sentences(query, lines, scorer, threshold)
        if not kept:
            return None
        text = "\n".join(line["text"] for line in kept)
        meta["lines"] = kept
        meta["line_number"] = kept[0]["line"]
        box = _union_boxes(kept)
        if box is not None:
            meta["bbox"] = box
        else:
            meta.pop("bbox", None)
        return _with_counts(doc, text, meta)

    pruned = prune_text(query, doc.page_content, scorer, threshold=threshold)
    if pruned is None:
        return None
    if pruned != doc.page_content.strip():
        meta.pop("bbox", None)
        meta.pop("line_number", None)
        meta.pop("lines", None)
    return _with_counts(doc, pruned, meta)


def _lines_of_kept_sentences(query: str, lines: list[dict], scorer: Scorer, threshold: float) -> list[dict]:
    """Score whole sentences, then keep every PDF line that a kept sentence touches.

    PDF lines are visual lines that often end mid-sentence. Scoring them one by one
    dropped the half of a sentence that shares no word with the question and left
    broken fragments. Line numbers and boxes are still kept for citations.
    """
    spans: list[tuple[int, int]] = []
    text = ""
    for line in lines:
        start = len(text) + (1 if text else 0)
        text = f"{text} {line['text']}" if text else str(line["text"])
        spans.append((start, len(text)))
    sentences = [(m.start(), m.end()) for m in re.finditer(r"[^.!?]+(?:[.!?]+(?=\s|$)|$)", text) if m.group(0).strip()]
    if not sentences:
        return []
    scores = score_texts(scorer, query, [text[a:b] for a, b in sentences])
    keep = [span for span, score in zip(sentences, scores, strict=True) if score >= threshold]
    return [
        line
        for line, (a, b) in zip(lines, spans, strict=True)
        if any(a < s_end and b > s_start for s_start, s_end in keep)
    ]


def _with_counts(doc: Document, text: str, meta: dict) -> Document:
    meta["tokens_before"] = token_count(doc.page_content)
    meta["tokens_after"] = token_count(text)
    return Document(page_content=text, metadata=meta)


def _source_lines(raw: object) -> list[dict]:
    if not isinstance(raw, list):
        return []
    lines: list[dict] = []
    for item in raw:
        if not isinstance(item, dict) or not item.get("text") or item.get("line") is None:
            continue
        lines.append(item)
    return lines


def _union_boxes(lines: list[dict]) -> list[float] | None:
    boxes = [
        line["bbox"]
        for line in lines
        if isinstance(line.get("bbox"), list) and len(line["bbox"]) == 4
    ]
    if not boxes:
        return None
    return [
        min(float(box[0]) for box in boxes),
        min(float(box[1]) for box in boxes),
        max(float(box[2]) for box in boxes),
        max(float(box[3]) for box in boxes),
    ]
