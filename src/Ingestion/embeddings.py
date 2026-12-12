"""Shared local embedding helper for entropy chunking and Qdrant upserts."""

from __future__ import annotations

import os
from functools import lru_cache

import numpy as np
from sentence_transformers import SentenceTransformer

# Spec default is bge-m3. EMBEDDING_MODEL is read when an embedder is requested,
# so a value loaded from .env after import is still used.
FALLBACK_EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"


def resolve_embedding_model(model_name: str | None = None) -> str:
    if model_name:
        return model_name
    return os.getenv("EMBEDDING_MODEL", FALLBACK_EMBEDDING_MODEL)


@lru_cache(maxsize=4)
def _load_embedder(model_name: str) -> SentenceTransformer:
    return SentenceTransformer(model_name)


def get_embedder(model_name: str | None = None) -> SentenceTransformer:
    """Load an embedder. The resolved model name is the cache key."""
    return _load_embedder(resolve_embedding_model(model_name))


def embed_texts(texts: list[str], model_name: str | None = None) -> np.ndarray:
    if not texts:
        return np.zeros((0, 0), dtype=np.float32)
    model = get_embedder(model_name)
    vectors = model.encode(texts, normalize_embeddings=True, show_progress_bar=False)
    return np.asarray(vectors, dtype=np.float32)


def cosine_distances(vectors: np.ndarray) -> np.ndarray:
    """Adjacent cosine distance: 1 - cos_sim for consecutive rows (L2-normalized)."""
    if len(vectors) < 2:
        return np.asarray([], dtype=np.float32)
    sims = np.sum(vectors[:-1] * vectors[1:], axis=1)
    return (1.0 - sims).astype(np.float32)
