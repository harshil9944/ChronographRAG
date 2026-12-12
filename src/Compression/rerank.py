"""Cross-encoder rerank: keep the best M of the top N retrieved candidates."""

from __future__ import annotations

import math
import os
import re
from collections.abc import Callable

from langchain_core.documents import Document

CANDIDATE_N = 50
RERANK_M = int(os.getenv("RERANK_M", "8"))  # passages kept after reranking (was 5)
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-large"

_STOPWORDS = frozenset(
    """
    a an the of for and or to in on between which what who how is are was were
    do does did from that this with by into than then about via
    """.split()
)

Scorer = Callable[[str, str], float]


def lexical_score(query: str, text: str) -> float:
    """Share of the question's content words that appear in the text. Range 0 to 1."""
    query_tokens = _content_tokens(query)
    if not query_tokens:
        return 0.0
    return len(query_tokens & _content_tokens(text)) / len(query_tokens)


lexical_score.sentence_threshold = 0.02  # type: ignore[attr-defined]


def score_texts(scorer: Scorer, query: str, texts: list[str]) -> list[float]:
    """Score every text in one batch when the scorer supports it."""
    if not texts:
        return []
    batch = getattr(scorer, "score_pairs", None)
    if batch is not None:
        return [float(value) for value in batch([(query, text) for text in texts])]
    return [float(scorer(query, text)) for text in texts]


def sentence_threshold_for(scorer: Scorer) -> float:
    value = getattr(scorer, "sentence_threshold", None)
    if isinstance(value, (int, float)):
        return float(value)
    return 0.02


def rerank_documents(
    query: str,
    docs: list[Document],
    scorer: Scorer,
    *,
    candidate_n: int = CANDIDATE_N,
    top_m: int = RERANK_M,
) -> list[tuple[float, Document]]:
    """Score at most `candidate_n` documents and return the top `top_m`."""
    pool = list(docs[:candidate_n])
    scores = score_texts(scorer, query, [doc.page_content for doc in pool])
    scored = list(zip(scores, pool, strict=True))
    scored.sort(key=lambda item: item[0], reverse=True)
    return [(score, doc) for score, doc in scored[:top_m]]


class CrossEncoderScorer:
    """Local bge-reranker scores, mapped to 0..1. The model loads on the first call.

    A sigmoid of about 0.12 (logit -2) is a weak pair. Sentences under 0.5 are dropped.
    """

    sentence_threshold = 0.5

    def __init__(self, model_name: str | None = None) -> None:
        self.model_name = model_name or os.getenv("RERANKER_MODEL", DEFAULT_RERANKER_MODEL)
        self._encoder: object | None = None

    def __call__(self, query: str, text: str) -> float:
        scores = self.score_pairs([(query, text)])
        return scores[0] if scores else 0.0

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        if not pairs:
            return []
        encoder = self._load()
        raw = encoder.predict([[query, text] for query, text in pairs])  # type: ignore[attr-defined]
        return [_unit_score(value) for value in raw]

    def _load(self) -> object:
        if self._encoder is None:
            from sentence_transformers import CrossEncoder

            self._encoder = CrossEncoder(self.model_name)
        return self._encoder


def _unit_score(value: object) -> float:
    score = float(value)  # type: ignore[arg-type]
    if 0.0 <= score <= 1.0:
        return score
    return 1.0 / (1.0 + math.exp(-score))


def _content_tokens(text: str) -> set[str]:
    found = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text)
    return {token.lower() for token in found if token.lower() not in _STOPWORDS}
