"""
Semantic entropy chunker (Phase 1 / Days 4–5).

Subclass of LangChain BaseDocumentTransformer. Splits where adjacent sentence
embedding distance clears the distance threshold.
"""

from __future__ import annotations

import re
from typing import Any, Sequence

import numpy as np
from langchain_core.documents import Document
from langchain_core.documents.transformers import BaseDocumentTransformer

from src.Ingestion.embeddings import cosine_distances, embed_texts

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n{2,}")
_ABBREVIATION = re.compile(
    r"\b(?:Fig|Figs|Eq|Eqs|Dr|Mr|Mrs|Ms|Prof|Sr|Jr|St|No|Vol|vs|etc|Inc|Ltd)\.",
    re.IGNORECASE,
)
_INITIALS = re.compile(r"\b(?:[A-Z]\.){2,}")
_PROTECTED_DOT = "\u2219"


def _protect_dots(match: re.Match[str]) -> str:
    return match.group(0).replace(".", _PROTECTED_DOT)


def split_sentences(text: str) -> list[str]:
    protected = _ABBREVIATION.sub(_protect_dots, text)
    protected = _INITIALS.sub(_protect_dots, protected)
    parts = [
        part.strip().replace(_PROTECTED_DOT, ".")
        for part in _SENTENCE_SPLIT.split(protected)
        if part and part.strip()
    ]
    return parts if parts else ([text.strip()] if text.strip() else [])


def find_split_indices(distances: np.ndarray, threshold: float) -> list[int]:
    """
    Return indices AFTER which a new chunk should start.

    A gap splits only when its cosine distance clears `threshold`.
    A smaller bump above the mean is ordinary variation, not a new topic.
    """
    if distances.size == 0:
        return []
    return [i + 1 for i, dist in enumerate(distances) if float(dist) >= threshold]


def group_by_splits(sentences: list[str], split_after: list[int]) -> list[str]:
    if not sentences:
        return []
    boundaries = sorted({0, *split_after, len(sentences)})
    chunks: list[str] = []
    for start, end in zip(boundaries, boundaries[1:]):
        if start >= end:
            continue
        piece = " ".join(sentences[start:end]).strip()
        if piece:
            chunks.append(piece)
    return chunks


def _lines_in_piece(lines: object, piece: str) -> list[dict] | None:
    if not isinstance(lines, list):
        return None
    kept: list[dict] = []
    for line in lines:
        if not isinstance(line, dict):
            continue
        text = str(line.get("text") or "")
        if text and text in piece:
            kept.append(line)
    return kept


def _union_line_boxes(lines: list[dict]) -> list[float] | None:
    boxes = [
        line["bbox"]
        for line in lines
        if isinstance(line.get("bbox"), list) and len(line["bbox"]) == 4
    ]
    if not boxes:
        return None
    return [
        min(box[0] for box in boxes),
        min(box[1] for box in boxes),
        max(box[2] for box in boxes),
        max(box[3] for box in boxes),
    ]


def merge_to_size(pieces: list[str], min_chars: int, max_chars: int) -> list[str]:
    """Join neighbouring pieces until each is at least min_chars, never past max_chars.

    The semantic split can cut after almost every sentence. Sentence-sized chunks
    rarely hold a whole answer, so neighbours are merged back to paragraph size.
    min_chars <= 0 keeps the pieces as they are.
    """
    if min_chars <= 0:
        return list(pieces)
    merged: list[str] = []
    current = ""
    for piece in pieces:
        if not current:
            current = piece
        elif len(current) < min_chars and len(current) + 1 + len(piece) <= max_chars:
            current = f"{current} {piece}"
        else:
            merged.append(current)
            current = piece
    if current:
        if merged and len(current) < min_chars // 2 and len(merged[-1]) + 1 + len(current) <= max_chars:
            merged[-1] = f"{merged[-1]} {current}"
        else:
            merged.append(current)
    return merged


class SemanticEntropyChunker(BaseDocumentTransformer):
    """
    Dynamic topic chunker driven by adjacent embedding distance (semantic entropy).

    Parameters
    ----------
    distance_threshold:
        Cosine distance above which we always split (1 - cos_sim).
    model_name:
        sentence-transformers model id. Empty uses EMBEDDING_MODEL at call time.
    min_chars, max_chars:
        After the semantic split, neighbouring pieces are merged until each is at
        least min_chars long (never past max_chars). 0 turns merging off.
    """

    def __init__(
        self,
        distance_threshold: float = 0.35,
        model_name: str | None = None,
        min_chars: int = 0,
        max_chars: int = 1600,
    ) -> None:
        super().__init__()
        self.distance_threshold = distance_threshold
        self.model_name = model_name
        self.min_chars = min_chars
        self.max_chars = max_chars

    def _chunk_text(self, text: str) -> list[str]:
        sentences = split_sentences(text)
        if len(sentences) <= 1:
            return sentences

        vectors = embed_texts(sentences, model_name=self.model_name)
        distances = cosine_distances(vectors)
        split_at = find_split_indices(distances, self.distance_threshold)
        # A one-sentence piece that cleared the threshold stays its own chunk.
        pieces = group_by_splits(sentences, split_at)
        return merge_to_size(pieces, self.min_chars, self.max_chars)

    def transform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> Sequence[Document]:
        threshold = float(kwargs.get("distance_threshold", self.distance_threshold))
        original_threshold = self.distance_threshold
        self.distance_threshold = threshold
        try:
            out: list[Document] = []
            for doc in documents:
                pieces = self._chunk_text(doc.page_content)
                if not pieces:
                    continue
                for i, piece in enumerate(pieces):
                    meta = dict(doc.metadata)
                    meta["chunk_index"] = i
                    meta["chunk_total"] = len(pieces)
                    meta["chunker"] = "semantic_entropy"
                    lines = _lines_in_piece(meta.get("lines"), piece)
                    if lines is not None:
                        meta["lines"] = lines
                        box = _union_line_boxes(lines)
                        if box is not None:
                            meta["bbox"] = box
                    out.append(Document(page_content=piece, metadata=meta))
            return out
        finally:
            self.distance_threshold = original_threshold

    async def atransform_documents(
        self, documents: Sequence[Document], **kwargs: Any
    ) -> Sequence[Document]:
        return self.transform_documents(documents, **kwargs)
