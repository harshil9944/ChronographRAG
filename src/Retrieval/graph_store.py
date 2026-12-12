"""Async Neo4j driver: schema, writes, and temporal traversals."""

from __future__ import annotations

import os
from typing import Any

from neo4j import AsyncGraphDatabase

from src.Retrieval.models import GraphExtraction, GraphRelation
from src.Retrieval.schema import SCHEMA_STATEMENTS

MERGE_ENTITY = """
MERGE (n:Entity {kind: $kind, key: $key})
"""

MERGE_RELATION = """
MERGE (a:Entity {kind: $source_kind, key: $src})
MERGE (b:Entity {kind: $target_kind, key: $tgt})
MERGE (a)-[r:RELATED {rel_type: $rel_type, window_key: $window_key}]->(b)
"""


def relation_window_key(relation: GraphRelation) -> str:
    """Identity of one temporal edge. A second window is a second relationship."""
    return f"{relation.valid_from or ''}|{relation.valid_to or ''}|{relation.version or ''}"


def traverse_cypher(temporal: str) -> str:
    """Traversal over Entity nodes. Kinds and relationship names are properties."""
    return f"""
        MATCH (source:Entity)-[r:RELATED]->(target:Entity)
        WHERE (
            size($keys) = 0
            OR source.key IN $keys
            OR target.key IN $keys
        )
        {temporal}
        OPTIONAL MATCH supersede_path = (target)-[:RELATED*1..3]->(older:Entity)
        WHERE ALL(rel IN relationships(supersede_path) WHERE rel.rel_type = 'SUPERSEDES')
        OPTIONAL MATCH superseded_path = (newer:Entity)-[:RELATED*1..3]->(target)
        WHERE ALL(rel IN relationships(superseded_path) WHERE rel.rel_type = 'SUPERSEDES')
        OPTIONAL MATCH (source)-[dep:RELATED {{rel_type: 'DEPENDS_ON'}}]->(neighbor:Entity)
        WITH source, r, target,
             [id IN collect(DISTINCT older.key) WHERE id IS NOT NULL] AS supersedes_ids,
             [id IN collect(DISTINCT newer.key) WHERE id IS NOT NULL] AS superseded_by_ids,
             [item IN collect(DISTINCT CASE
                WHEN neighbor.key IS NULL THEN null
                ELSE {{kind: neighbor.kind, key: neighbor.key}}
             END) WHERE item IS NOT NULL] AS neighbors
        RETURN source.key AS service,
               source.kind AS source_kind,
               target.key AS policy,
               target.kind AS target_kind,
               r.rel_type AS rel_type,
               r.version AS version,
               toString(r.valid_from) AS valid_from,
               toString(r.valid_to) AS valid_to,
               supersedes_ids,
               superseded_by_ids,
               neighbors
        ORDER BY source.key, r.rel_type, target.key
        LIMIT $limit
        """


def _neighbor_lists(neighbors: Any) -> tuple[list[str], list[str]]:
    schemas: list[str] = []
    others: list[str] = []
    for item in neighbors or []:
        if not isinstance(item, dict) or not item.get("key"):
            continue
        key = str(item["key"])
        kind = str(item.get("kind") or "")
        if kind == "DatabaseSchema":
            schemas.append(key)
        elif kind in ("", "Microservice"):
            others.append(key)
        else:
            others.append(f"{kind} {key}")
    return schemas, others


def _date_assignments(alias: str, valid_from: str | None, valid_to: str | None) -> str:
    parts: list[str] = []
    if valid_from:
        parts.append(f"{alias}.valid_from = date($valid_from)")
    if valid_to:
        parts.append(f"{alias}.valid_to = date($valid_to)")
    return ", ".join(parts)


def neo4j_settings() -> dict[str, str]:
    return {
        "uri": os.getenv("NEO4J_URI", "bolt://localhost:7687"),
        "user": os.getenv("NEO4J_USER", "neo4j"),
        "password": os.getenv("NEO4J_PASSWORD", ""),
    }


class Neo4jStore:
    def __init__(self, uri: str, user: str, password: str) -> None:
        if not password:
            raise ValueError(
                "NEO4J_PASSWORD is empty. Set it in the environment or in .env."
            )
        self._driver = AsyncGraphDatabase.driver(uri, auth=(user, password))

    async def close(self) -> None:
        await self._driver.close()

    async def init_schema(self) -> None:
        async with self._driver.session() as session:
            for statement in SCHEMA_STATEMENTS:
                await (await session.run(statement)).consume()

    async def write_extraction(self, extraction: GraphExtraction) -> dict[str, int]:
        async with self._driver.session() as session:
            transaction = await session.begin_transaction()
            try:
                for entity in extraction.entities:
                    await self._merge_entity(transaction, entity)
                for relation in extraction.relations:
                    await self._merge_relation(transaction, relation)
                await transaction.commit()
            except Exception:
                await transaction.rollback()
                raise
            finally:
                await transaction.close()
        return await self.counts()

    async def _merge_entity(self, transaction: Any, entity: Any) -> None:
        assignments = _date_assignments("n", entity.valid_from, entity.valid_to)
        set_clause = f"SET {assignments}" if assignments else ""
        query = f"{MERGE_ENTITY} {set_clause}"
        await (
            await transaction.run(
                query,
                kind=entity.label,
                key=entity.key,
                valid_from=entity.valid_from,
                valid_to=entity.valid_to,
            )
        ).consume()

    async def _merge_relation(self, transaction: Any, relation: GraphRelation) -> None:
        dates = _date_assignments("r", relation.valid_from, relation.valid_to)
        assignments = ", ".join(
            ["r.version = $version"] + ([dates] if dates else [])
        )
        query = f"{MERGE_RELATION} SET {assignments}"
        await (
            await transaction.run(
                query,
                source_kind=relation.source_label,
                target_kind=relation.target_label,
                src=relation.source_key,
                tgt=relation.target_key,
                rel_type=relation.rel_type,
                version=relation.version,
                valid_from=relation.valid_from,
                valid_to=relation.valid_to,
                window_key=relation_window_key(relation),
            )
        ).consume()

    async def write_versions(self, versions: list) -> int:
        """Store each release as (:Document) and link (:Document)-[:SUPERSEDES]->(:Document)."""
        upsert = """
        MERGE (d:Document {doc_id: $doc_id})
        SET d.file = $file, d.series = $series, d.version = $version, d.status = $status,
            d.adopted = CASE WHEN $adopted IS NULL THEN null ELSE date($adopted) END,
            d.valid_from = CASE WHEN $valid_from IS NULL THEN null ELSE date($valid_from) END,
            d.valid_to = CASE WHEN $valid_to IS NULL THEN null ELSE date($valid_to) END
        """
        link = """
        MATCH (newer:Document {doc_id: $newer}), (older:Document {doc_id: $older})
        MERGE (newer)-[:SUPERSEDES]->(older)
        """
        async with self._driver.session() as session:
            for v in versions:
                await (await session.run(
                    upsert, doc_id=v.doc_id, file=v.file, series=v.series, version=v.version,
                    status=v.status, adopted=v.adopted, valid_from=v.valid_from, valid_to=v.valid_to,
                )).consume()
            for v in versions:
                if v.supersedes:
                    await (await session.run(link, newer=v.doc_id, older=v.supersedes)).consume()
        return len(versions)

    async def document_versions(self) -> list:
        """Every stored release, with the release it supersedes."""
        from src.Retrieval.versions import DocumentVersion

        query = """
        MATCH (d:Document)
        OPTIONAL MATCH (d)-[:SUPERSEDES]->(older:Document)
        RETURN d.doc_id AS doc_id, d.file AS file, d.series AS series, d.version AS version,
               d.status AS status, toString(d.adopted) AS adopted,
               toString(d.valid_from) AS valid_from, toString(d.valid_to) AS valid_to,
               older.doc_id AS supersedes
        ORDER BY d.adopted
        """
        async with self._driver.session() as session:
            result = await session.run(query)
            return [DocumentVersion(**dict(record)) async for record in result]

    async def counts(self) -> dict[str, int]:
        query = """
        RETURN count { MATCH (n) RETURN n } AS nodes,
               count { MATCH ()-[r]->() RETURN r } AS relationships
        """
        async with self._driver.session() as session:
            record = await (await session.run(query)).single()
        if record is None:
            return {"nodes": 0, "relationships": 0}
        return {"nodes": record["nodes"], "relationships": record["relationships"]}

    async def supersedes_edges(self) -> list[tuple[str, str]]:
        query = """
        MATCH (newer:Entity)-[r:RELATED {rel_type: 'SUPERSEDES'}]->(older:Entity)
        RETURN newer.key AS newer, older.key AS older
        """
        async with self._driver.session() as session:
            result = await session.run(query)
            return [(record["newer"], record["older"]) async for record in result]

    async def traverse(self, query: str, *, limit: int = 15) -> list[dict[str, Any]]:
        """Bindings for the named policy plus every policy it supersedes."""
        from src.Retrieval.extract import (
            edge_overlaps_window,
            parse_query_window,
            policies_in_scope,
            policy_ids_in_text,
            schema_names_in_text,
            service_names_in_text,
        )

        mentioned = policy_ids_in_text(query)
        scope = policies_in_scope(mentioned, await self.supersedes_edges())
        window_start, window_end = parse_query_window(query)
        keys = list(
            dict.fromkeys(
                [
                    *scope,
                    *service_names_in_text(query),
                    *schema_names_in_text(query),
                ]
            )
        )
        temporal = ""
        params: dict[str, Any] = {"keys": keys, "limit": limit}
        if window_start and window_end:
            temporal = """
            AND r.valid_from IS NOT NULL
            AND r.valid_to IS NOT NULL
            AND r.valid_from <= date($window_end)
            AND r.valid_to >= date($window_start)
            """
            params["window_start"] = window_start
            params["window_end"] = window_end

        cypher = traverse_cypher(temporal)
        async with self._driver.session() as session:
            result = await session.run(cypher, **params)
            rows = [record.data() async for record in result]
        prepared: list[dict[str, Any]] = []
        for row in rows:
            schemas, others = _neighbor_lists(row.pop("neighbors", None))
            row["schema_names"] = schemas
            row["depends_on_services"] = others
            prepared.append(row)
        return [
            row
            for row in prepared
            if edge_overlaps_window(
                row.get("valid_from"),
                row.get("valid_to"),
                window_start,
                window_end,
            )
        ]
