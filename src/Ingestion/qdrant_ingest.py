"""
Qdrant ingestion + similarity query (Phase 1 / Days 6–7).

Uses the raw qdrant-client (no VectorStoreIndex.from_documents shortcut).
"""

from __future__ import annotations

import hashlib
import json
import os
import uuid
from typing import Any, Sequence

from langchain_core.documents import Document
from qdrant_client import QdrantClient
from qdrant_client.http import models as qm

from src.Ingestion.embeddings import embed_texts, get_embedder

DEFAULT_COLLECTION = os.getenv("QDRANT_COLLECTION", "chronograph_chunks")
DEFAULT_URL = os.getenv("QDRANT_URL", "http://localhost:6333")

# One client per location so a second PDF does not reopen a locked local store.
_clients: dict[tuple[str, str], QdrantClient] = {}


def resolve_qdrant_location(
    url: str | None = None,
    path: str | None = None,
) -> tuple[str, str]:
    """Return ("url", http url) or ("path", directory).

    An explicit `path` argument is embedded storage.
    When both QDRANT_URL and QDRANT_PATH are set, the URL wins.
    QDRANT_PATH is used only when the URL is unset or is local/memory.
    """
    if path:
        return ("path", path)

    env_url = os.getenv("QDRANT_URL")
    env_path = os.getenv("QDRANT_PATH")
    target = url if url is not None else env_url

    if target in {"local", "memory", ":memory:"}:
        return ("path", env_path or "data/qdrant_local")
    if target:
        return ("url", target)
    if env_path:
        return ("path", env_path)
    return ("url", DEFAULT_URL)


def get_qdrant_client(url: str | None = None, path: str | None = None) -> QdrantClient:
    """Open Qdrant once per location. An unreachable URL raises."""
    kind, value = resolve_qdrant_location(url, path)
    key = (kind, value)
    cached = _clients.get(key)
    if cached is not None:
        return cached
    if kind == "path":
        client = QdrantClient(path=value)
    else:
        client = QdrantClient(url=value, prefer_grpc=False)
        try:
            client.get_collections()
        except Exception as exc:
            raise ConnectionError(
                f"Qdrant at {value} is unreachable. Start it, or set QDRANT_URL=local "
                "and QDRANT_PATH for embedded storage."
            ) from exc
    _clients[key] = client
    return client


def vector_size_of(vectors: Any) -> int | None:
    """Read a Qdrant vectors config, including named-vector maps."""
    if vectors is None:
        return None
    if isinstance(vectors, dict):
        if not vectors:
            return None
        vectors = next(iter(vectors.values()))
    size = getattr(vectors, "size", None)
    return int(size) if size is not None else None


def _collection_vector_size(client: QdrantClient, collection: str) -> int | None:
    names = {item.name for item in client.get_collections().collections}
    if collection not in names:
        return None
    info = client.get_collection(collection_name=collection)
    return vector_size_of(info.config.params.vectors)


def ensure_collection(
    client: QdrantClient,
    collection: str = DEFAULT_COLLECTION,
    vector_size: int | None = None,
) -> None:
    if vector_size is None:
        probe = embed_texts(["dimension probe"])
        vector_size = int(probe.shape[1])

    existing = _collection_vector_size(client, collection)
    if existing == vector_size:
        return
    if existing is not None:
        raise ValueError(
            f"Qdrant collection {collection!r} has vector size {existing}, "
            f"but this embedder produced {vector_size}. "
            "Choose another collection name, or delete this collection yourself "
            "before ingesting again."
        )

    client.create_collection(
        collection_name=collection,
        vectors_config=qm.VectorParams(size=vector_size, distance=qm.Distance.COSINE),
    )


def _payload_from_document(doc: Document) -> dict[str, Any]:
    meta = doc.metadata or {}
    return {
        "page_content": doc.page_content,
        "doc_id": meta.get("doc_id"),
        "source": meta.get("source"),
        "section": meta.get("section"),
        "timestamp": meta.get("timestamp"),
        "page": meta.get("page"),
        "bbox": meta.get("bbox"),
        "label": meta.get("label"),
        "chunk_index": meta.get("chunk_index"),
        "block_index": meta.get("block_index"),
        "block_indices": meta.get("block_indices"),
        "labels": meta.get("labels"),
        "lines": meta.get("lines"),
        "version": meta.get("version"),
    }


def point_id_for(doc: Document) -> str:
    """Stable id from the whole chunk, so a shared 64-character prefix cannot collide."""
    meta = doc.metadata or {}
    blocks = meta.get("block_indices")
    if blocks is None and meta.get("block_index") is not None:
        blocks = [meta.get("block_index")]
    content_hash = hashlib.sha256(doc.page_content.encode("utf-8")).hexdigest()
    identity = "\n".join(
        [
            str(meta.get("doc_id") or ""),
            str(meta.get("page") or ""),
            ",".join(str(index) for index in (blocks or [])),
            str(meta.get("chunk_index") if meta.get("chunk_index") is not None else ""),
            content_hash,
        ]
    )
    return str(uuid.uuid5(uuid.NAMESPACE_URL, identity))


def _delete_stale_doc_points(
    client: QdrantClient,
    collection: str,
    documents: Sequence[Document],
    kept_ids: list[str],
) -> None:
    """Drop points from a full re-ingest that were not just written."""
    doc_ids = {str(doc.metadata.get("doc_id")) for doc in documents if doc.metadata.get("doc_id")}
    for doc_id in sorted(doc_ids):
        client.delete(
            collection_name=collection,
            points_selector=qm.FilterSelector(
                filter=qm.Filter(
                    must=[
                        qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))
                    ],
                    must_not=[qm.HasIdCondition(has_id=kept_ids)],
                )
            ),
        )


# Qdrant rejects a single JSON body over 32 MiB. Stay under that on purpose.
_UPSERT_BYTE_LIMIT = 24 * 1024 * 1024


def _point_request_bytes(point: qm.PointStruct) -> int:
    """Estimate the JSON size of one point without building the whole request."""
    payload_bytes = len(json.dumps(point.payload, default=str))
    vector = point.vector
    vector_len = len(vector) if isinstance(vector, list) else 0
    return payload_bytes + (16 * vector_len) + 64


def _upsert_points(client: QdrantClient, collection: str, points: Sequence[qm.PointStruct]) -> None:
    batch: list[qm.PointStruct] = []
    size = 2
    for point in points:
        point_bytes = _point_request_bytes(point)
        if batch and size + point_bytes > _UPSERT_BYTE_LIMIT:
            client.upsert(collection_name=collection, points=batch)
            batch = []
            size = 2
        batch.append(point)
        size += point_bytes + 1
    if batch:
        client.upsert(collection_name=collection, points=batch)


def upsert_documents(
    documents: Sequence[Document],
    *,
    client: QdrantClient | None = None,
    collection: str = DEFAULT_COLLECTION,
    model_name: str | None = None,
    replace_document: bool = False,
) -> int:
    """Embed and upsert documents. Returns number of points written.

    `replace_document` is for a full re-ingest. New points are written first.
    Older points for those doc ids are removed only after that write succeeds.
    A partial upsert leaves the other chunks in place.
    """
    if not documents:
        return 0

    texts = [d.page_content for d in documents]
    vectors = embed_texts(texts, model_name=model_name)

    qdrant = client or get_qdrant_client()
    ensure_collection(qdrant, collection, vector_size=int(vectors.shape[1]))

    points: list[qm.PointStruct] = []
    for doc, vector in zip(documents, vectors):
        points.append(
            qm.PointStruct(
                id=point_id_for(doc),
                vector=vector.tolist(),
                payload=_payload_from_document(doc),
            )
        )

    _upsert_points(qdrant, collection, points)
    if replace_document:
        _delete_stale_doc_points(
            qdrant,
            collection,
            documents,
            [str(point.id) for point in points],
        )
    return len(points)


def similarity_search(
    query: str,
    *,
    k: int = 5,
    client: QdrantClient | None = None,
    collection: str = DEFAULT_COLLECTION,
    model_name: str | None = None,
    doc_id: str | None = None,
) -> list[dict[str, Any]]:
    qdrant = client or get_qdrant_client()
    vector = embed_texts([query], model_name=model_name)[0].tolist()

    query_filter = None
    if doc_id:
        query_filter = qm.Filter(
            must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))]
        )

    response = qdrant.query_points(
        collection_name=collection,
        query=vector,
        limit=k,
        query_filter=query_filter,
        with_payload=True,
    )
    results: list[dict[str, Any]] = []
    for hit in response.points:
        payload = hit.payload or {}
        results.append(
            {
                "score": hit.score,
                "page_content": payload.get("page_content"),
                "doc_id": payload.get("doc_id"),
                "page": payload.get("page"),
                "bbox": payload.get("bbox"),
                "section": payload.get("section"),
                "timestamp": payload.get("timestamp"),
                "label": payload.get("label"),
            }
        )
    return results


def warm_embedder() -> str:
    """Force-load the embedding model; returns model name."""
    model = get_embedder()
    return getattr(model, "model_name_or_path", str(model))
