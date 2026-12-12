"""ChronoHybridRetriever: Qdrant dense search + Neo4j traversal, fused with RRF."""

from __future__ import annotations

import asyncio
import concurrent.futures
import os
from typing import Any

from langchain_core.callbacks import (
    AsyncCallbackManagerForRetrieverRun,
    CallbackManagerForRetrieverRun,
)
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from pydantic import ConfigDict, Field, PrivateAttr, SecretStr
from qdrant_client import QdrantClient

from src.Ingestion.embeddings import embed_texts
from src.Retrieval.extract import (
    fact_keys_from_text,
    parse_query_window,
    policy_ids_in_text,
    schema_names_in_text,
    service_names_in_text,
)
from src.Retrieval.graph_store import Neo4jStore, neo4j_settings
from src.Retrieval.rrf import reciprocal_rank_fusion
from src.Retrieval.versions import DocumentVersion, parse_version_cues, resolve_targets, version_facts


def _file_name(source: object) -> str | None:
    """File name of the ingested PDF, so citations name the document instead of a hash."""
    if not source:
        return None
    return str(source).replace("\\", "/").rsplit("/", 1)[-1] or None


class ChronoHybridRetriever(BaseRetriever):
    """One call runs vector search and a temporal Cypher traversal together."""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    top_k: int = 5
    rrf_k: int = 60
    candidate_k: int = 50
    collection: str = "chronograph_chunks"
    qdrant_url: str = "http://localhost:6333"
    neo4j_uri: str = "bolt://localhost:7687"
    neo4j_user: str = "neo4j"
    neo4j_password: SecretStr = Field(default_factory=lambda: SecretStr(""), repr=False)

    _store: Neo4jStore | None = PrivateAttr(default=None)
    _store_loop_id: int | None = PrivateAttr(default=None)
    _qdrant: QdrantClient | None = PrivateAttr(default=None)
    _registry: list[DocumentVersion] | None = PrivateAttr(default=None)

    def model_post_init(self, __context: Any) -> None:
        settings = neo4j_settings()
        if "neo4j_password" not in self.model_fields_set or not self._password_text():
            if settings["password"]:
                self.neo4j_password = SecretStr(settings["password"])
        if "neo4j_uri" not in self.model_fields_set:
            self.neo4j_uri = settings["uri"]
        if "neo4j_user" not in self.model_fields_set:
            self.neo4j_user = settings["user"]
        if "collection" not in self.model_fields_set and os.getenv("QDRANT_COLLECTION"):
            self.collection = os.environ["QDRANT_COLLECTION"]
        if "qdrant_url" not in self.model_fields_set and os.getenv("QDRANT_URL"):
            self.qdrant_url = os.environ["QDRANT_URL"]

    def _password_text(self) -> str:
        secret = self.neo4j_password
        if isinstance(secret, SecretStr):
            return secret.get_secret_value()
        return str(secret or "")

    def _qdrant_client(self) -> QdrantClient:
        if self._qdrant is None:
            self._qdrant = QdrantClient(url=self.qdrant_url, prefer_grpc=False)
        return self._qdrant

    async def _graph_store(self) -> Neo4jStore:
        loop_id = id(asyncio.get_running_loop())
        if self._store is not None and self._store_loop_id != loop_id:
            await self._store.close()
            self._store = None
        if self._store is None:
            self._store = Neo4jStore(self.neo4j_uri, self.neo4j_user, self._password_text())
            self._store_loop_id = loop_id
        return self._store

    async def aclose(self) -> None:
        if self._store is not None:
            await self._store.close()
            self._store = None
            self._store_loop_id = None
        if self._qdrant is not None:
            self._qdrant.close()
            self._qdrant = None

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun, top_n: int | None = None
    ) -> list[Document]:
        try:
            asyncio.get_running_loop()
        except RuntimeError:
            return asyncio.run(self._search(query, top_n=top_n))
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            return pool.submit(lambda: asyncio.run(self._search(query, top_n=top_n))).result()

    async def _aget_relevant_documents(
        self, query: str, *, run_manager: AsyncCallbackManagerForRetrieverRun, top_n: int | None = None
    ) -> list[Document]:
        return await self._search(query, top_n=top_n)

    async def _versions(self) -> list[DocumentVersion]:
        """Release timeline from Neo4j, read once. Empty when none is stored."""
        if self._registry is None:
            try:
                store = await self._graph_store()
                self._registry = await store.document_versions()
            except Exception as exc:  # noqa: BLE001
                # Not cached: a brief Neo4j outage should not switch versions off for the whole run.
                print(f"version registry unavailable ({type(exc).__name__}: {exc})")
                return []
        return self._registry

    async def _search(self, query: str, top_n: int | None = None) -> list[Document]:
        """Vector + graph, plus one version-filtered vector search per release the question names.

        Releases of one document share most of their text, so plain dense search ranks
        them almost equally. A filtered search for each targeted release adds a second
        RRF vote to that release's passages; a comparison question gets one per release,
        so both sides of the change come back.
        """
        registry = await self._versions()
        cues = parse_version_cues(query)
        targets = resolve_targets(cues, registry)
        target_ids = [doc.doc_id for doc in targets]
        branches = [("qdrant", self._vector_branch(query)), ("neo4j", self._graph_branch(query))]
        branches += [(f"version {doc.version or doc.file}", self._vector_branch(query, doc_id=doc.doc_id)) for doc in targets]
        results = await asyncio.gather(*(task for _, task in branches), return_exceptions=True)
        rankings: list[list[Document]] = []
        failures: list[BaseException] = []
        for (name, _), result in zip(branches, results):
            if isinstance(result, BaseException):
                failures.append(result)
                print(f"{name} retrieval failed ({type(result).__name__}: {result})")
            else:
                rankings.append(result)
        if not rankings:
            raise failures[0]
        timeline = self._timeline_doc(registry, targets) if (targets or cues.any()) else None
        if timeline is not None:
            rankings.append([timeline])
        fused = reciprocal_rank_fusion(
            rankings,
            k=self.rrf_k,
            top_n=top_n or self.top_k,
        )
        return self._label_versions(fused, registry, target_ids)

    @staticmethod
    def _timeline_doc(registry: list[DocumentVersion], targets: list[DocumentVersion]) -> Document | None:
        series = {doc.series for doc in targets} or {doc.series for doc in registry}
        releases = [doc for doc in registry if doc.series in series]
        if len(releases) < 2:
            return None
        return Document(
            page_content=" ".join(version_facts(releases)),
            metadata={
                "source": "neo4j",
                "kind": "version_timeline",
                "fusion_keys": ["version-timeline"],
                "result_id": "version-timeline",
            },
        )

    @staticmethod
    def _label_versions(
        docs: list[Document], registry: list[DocumentVersion], target_ids: list[str]
    ) -> list[Document]:
        """Name each passage's release in its metadata, and flag passages from a targeted release."""
        by_id = {doc.doc_id: doc for doc in registry}
        labelled: list[Document] = []
        for doc in docs:
            meta = dict(doc.metadata or {})
            release = by_id.get(str(meta.get("doc_id") or ""))
            if release is not None:
                meta["version"] = release.label()
                meta["version_match"] = release.doc_id in target_ids
                meta["version_targets"] = len(target_ids)
            labelled.append(Document(page_content=doc.page_content, metadata=meta))
        return labelled

    async def _vector_branch(self, query: str, doc_id: str | None = None) -> list[Document]:
        return await asyncio.to_thread(self._vector_sync, query, doc_id)

    def _vector_sync(self, query: str, doc_id: str | None = None) -> list[Document]:
        client = self._qdrant_client()
        vector = embed_texts([query])[0].tolist()
        query_filter = None
        if doc_id:
            from qdrant_client import models as qm

            query_filter = qm.Filter(must=[qm.FieldCondition(key="doc_id", match=qm.MatchValue(value=doc_id))])
        response = client.query_points(
            collection_name=self.collection,
            query=vector,
            query_filter=query_filter,
            limit=self.candidate_k,
            with_payload=True,
        )
        docs: list[Document] = []
        for hit in response.points:
            payload = hit.payload or {}
            content = payload.get("page_content") or ""
            if not content:
                continue
            fact_keys = fact_keys_from_text(content)
            chunk_key = f"chunk:{payload.get('doc_id')}:{payload.get('chunk_index')}:{content[:80]}"
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "qdrant",
                        "score": hit.score,
                        "doc_id": payload.get("doc_id"),
                        "page": payload.get("page"),
                        "bbox": payload.get("bbox"),
                        "lines": payload.get("lines"),
                        "version": payload.get("version"),
                        "file": _file_name(payload.get("source")),
                        "timestamp": payload.get("timestamp"),
                        "section": payload.get("section"),
                        "fusion_keys": fact_keys or [chunk_key],
                        "result_id": chunk_key,
                    },
                )
            )
        return docs

    async def _graph_branch(self, query: str) -> list[Document]:
        named = policy_ids_in_text(query) or service_names_in_text(query) or schema_names_in_text(query)
        if not named and parse_query_window(query) == (None, None):
            # Nothing to anchor a traversal: without this, every edge in the graph comes back.
            return []
        store = await self._graph_store()
        rows = await store.traverse(query, limit=self.candidate_k)
        docs: list[Document] = []
        for row in rows:
            service = row.get("service") or ""
            policy = row.get("policy") or ""
            schema_names = [name for name in (row.get("schema_names") or []) if name]
            depends_on = [name for name in (row.get("depends_on_services") or []) if name]
            superseded_by = [name for name in (row.get("superseded_by_ids") or []) if name]
            supersedes = [name for name in (row.get("supersedes_ids") or []) if name]
            rel_type = row.get("rel_type") or "GOVERNED_BY"
            source_kind = row.get("source_kind") or ""
            target_kind = row.get("target_kind") or ""
            valid_from = row.get("valid_from") or ""
            valid_to = row.get("valid_to") or ""
            if rel_type == "GOVERNED_BY":
                bits = [f"{service} is governed by {policy}"]
            else:
                left = f"{source_kind} {service}".strip()
                right = f"{target_kind} {policy}".strip()
                bits = [f"{left} {rel_type.replace('_', ' ').lower()} {right}"]
            if valid_from or valid_to:
                bits.append(f"valid {valid_from} to {valid_to}")
            if schema_names:
                bits.append("and depends on schema " + ", ".join(schema_names))
            if depends_on:
                bits.append("and depends on service " + ", ".join(depends_on))
            if superseded_by:
                bits.append("superseded by " + ", ".join(superseded_by))
            elif supersedes:
                bits.append("which supersedes " + ", ".join(supersedes))
            content = " ".join(bits).strip()
            keys = [f"pair:{service}|{policy}"]
            keys.extend(f"pair:{service}|{schema}" for schema in schema_names)
            keys.extend(f"pair:{service}|{dependency}" for dependency in depends_on)
            docs.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": "neo4j",
                        "service": service,
                        "policy": policy,
                        "source_kind": source_kind,
                        "target_kind": target_kind,
                        "rel_type": rel_type,
                        "schema_names": schema_names,
                        "depends_on_services": depends_on,
                        "valid_from": valid_from,
                        "valid_to": valid_to,
                        "superseded_by": superseded_by,
                        "fusion_keys": keys,
                        "result_id": f"graph:{service}|{policy}|{valid_from}|{valid_to}",
                    },
                )
            )
        return docs
