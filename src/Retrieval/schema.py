"""Neo4j constraints and temporal indexes for Phase 2."""

from __future__ import annotations

SCHEMA_STATEMENTS: tuple[str, ...] = (
    """
    CREATE CONSTRAINT entity_kind_key IF NOT EXISTS
    FOR (n:Entity) REQUIRE (n.kind, n.key) IS UNIQUE
    """,
    """
    CREATE CONSTRAINT document_doc_id IF NOT EXISTS
    FOR (d:Document) REQUIRE d.doc_id IS UNIQUE
    """,
    """
    CREATE INDEX related_type IF NOT EXISTS
    FOR ()-[r:RELATED]-() ON (r.rel_type)
    """,
    """
    CREATE INDEX related_valid_from IF NOT EXISTS
    FOR ()-[r:RELATED]-() ON (r.valid_from)
    """,
    """
    CREATE INDEX related_valid_to IF NOT EXISTS
    FOR ()-[r:RELATED]-() ON (r.valid_to)
    """,
)
