"""Phase 2 retrieval: policy scope, fusion, extraction, and branch isolation."""

from __future__ import annotations

import unittest

from langchain_core.documents import Document

from src.Retrieval.extract import (
    edge_overlaps_window,
    extract_graph_rules,
    fact_keys_from_text,
    line_binds_policy,
    parse_query_window,
    policies_in_scope,
    policy_ids_in_text,
    stamp_policy_windows,
)
from src.Retrieval.graph_store import MERGE_ENTITY, MERGE_RELATION, relation_window_key, traverse_cypher
from src.Retrieval.models import GraphEntity, GraphExtraction, GraphRelation
from src.Retrieval.schema import SCHEMA_STATEMENTS
from src.Retrieval.rrf import reciprocal_rank_fusion

BENCHMARK = (
    "Trace security policy changes for cross-border data transfer "
    "between Q1 2023 and Q3 2025. Which microservice and schema violate CBDT-2025?"
)

SUPERSEDES = [
    ("CBDT-2025", "CBDT-2024"),
    ("CBDT-2024", "CBDT-2023"),
    ("CBDT-2025", "CBDT-2023"),
]


class PolicyScopeTests(unittest.TestCase):
    def test_benchmark_query_includes_superseded_policies(self) -> None:
        mentioned = policy_ids_in_text(BENCHMARK)
        scope = policies_in_scope(mentioned, SUPERSEDES)
        self.assertEqual(mentioned, ["CBDT-2025"])
        self.assertIn("CBDT-2023", scope)
        self.assertIn("CBDT-2024", scope)
        self.assertIn("CBDT-2025", scope)

    def test_quarter_window_spans_q1_2023_through_q3_2025(self) -> None:
        self.assertEqual(parse_query_window(BENCHMARK), ("2023-01-01", "2025-09-30"))

    def test_policy_id_year_is_not_a_date_window(self) -> None:
        self.assertEqual(parse_query_window("who violates CBDT-2025?"), (None, None))
        self.assertEqual(
            parse_query_window("changes between 2023 and 2025"),
            ("2023-01-01", "2025-12-31"),
        )


class ExtractionTests(unittest.TestCase):
    def test_rules_bind_legacy_reporter_to_old_policy_and_schema(self) -> None:
        policy_text = "\n".join(
            [
                "CBDT-2023 2023-01-01 2024-06-30 SCC baseline",
                "CBDT-2024 2024-07-01 2025-06-30 Residency pins",
                "CBDT-2025 2025-07-01 2099-01-01 No non-EU DR fallback",
            ]
        )
        architecture_text = "\n".join(
            [
                "LegacyReporter still pins CBDT-2023 and is non-compliant after Q3 2025.",
                "AuthGateway depends on PolicyStore for cross-border data transfer checks.",
                "| LegacyReporter | EU | CBDT-2023 |",
                "| AuthGateway | EU | CBDT-2025 |",
            ]
        )
        schema_text = "Microservice LegacyReporter writes through transfers_v1 and must be migrated."
        combined = GraphExtraction()
        for text in (policy_text, architecture_text, schema_text):
            combined = combined.merge(extract_graph_rules(text))
        combined = stamp_policy_windows(combined)

        governed = {
            (rel.source_key, rel.target_key, rel.valid_from, rel.valid_to)
            for rel in combined.relations
            if rel.rel_type == "GOVERNED_BY"
        }
        self.assertIn(
            ("LegacyReporter", "CBDT-2023", "2023-01-01", "2024-06-30"),
            governed,
        )
        depends = {
            (rel.source_key, rel.target_key)
            for rel in combined.relations
            if rel.rel_type == "DEPENDS_ON"
        }
        self.assertIn(("LegacyReporter", "transfers_v1"), depends)
        supersedes = {
            (rel.source_key, rel.target_key)
            for rel in combined.relations
            if rel.rel_type == "SUPERSEDES"
        }
        self.assertIn(("CBDT-2025", "CBDT-2024"), supersedes)
        self.assertIn(("CBDT-2024", "CBDT-2023"), supersedes)
        version_tags = [entity.key for entity in combined.entities if entity.label == "VersionTag"]
        self.assertIn("CBDT-2023", version_tags)
        self.assertNotIn("2023", version_tags)

    def test_violation_sentence_is_not_a_binding(self) -> None:
        self.assertFalse(line_binds_policy("LegacyReporter violates CBDT-2025."))
        extracted = extract_graph_rules("LegacyReporter violates CBDT-2025.")
        governed = [rel for rel in extracted.relations if rel.rel_type == "GOVERNED_BY"]
        self.assertEqual(governed, [])

    def test_two_windows_are_different_edges(self) -> None:
        first = GraphRelation(
            source_key="LegacyReporter",
            source_label="Microservice",
            target_key="CBDT-2023",
            target_label="SecurityPolicy",
            rel_type="GOVERNED_BY",
            version="CBDT-2023",
            valid_from="2023-01-01",
            valid_to="2024-06-30",
        )
        second = first.model_copy(update={"valid_from": "2024-07-01", "valid_to": "2025-06-30"})
        self.assertNotEqual(relation_window_key(first), relation_window_key(second))

    def test_undated_edge_misses_a_dated_question(self) -> None:
        self.assertFalse(edge_overlaps_window(None, None, "2023-01-01", "2025-09-30"))
        self.assertTrue(
            edge_overlaps_window("2023-01-01", "2024-06-30", "2023-01-01", "2025-09-30")
        )

    def test_supersedes_walk_stops_at_three_hops(self) -> None:
        edges = [("P0", "P1"), ("P1", "P2"), ("P2", "P3"), ("P3", "P4")]
        scope = policies_in_scope(["P0"], edges)
        self.assertEqual(scope, {"P0", "P1", "P2", "P3"})
        self.assertNotIn("P4", scope)


class FusionTests(unittest.TestCase):
    def test_shared_fact_key_adds_ranks_from_both_lists(self) -> None:
        vector = Document(
            page_content="LegacyReporter still pins CBDT-2023.",
            metadata={
                "source": "qdrant",
                "fusion_keys": fact_keys_from_text("LegacyReporter still pins CBDT-2023."),
                "result_id": "chunk:legacy",
            },
        )
        other = Document(
            page_content="AuthGateway uses CBDT-2025.",
            metadata={
                "source": "qdrant",
                "fusion_keys": ["pair:AuthGateway|CBDT-2025"],
                "result_id": "chunk:auth",
            },
        )
        graph = Document(
            page_content="LegacyReporter is governed by CBDT-2023 and depends on schema transfers_v1",
            metadata={
                "source": "neo4j",
                "service": "LegacyReporter",
                "policy": "CBDT-2023",
                "fusion_keys": ["pair:LegacyReporter|CBDT-2023", "pair:LegacyReporter|transfers_v1"],
                "result_id": "graph:LegacyReporter|CBDT-2023",
            },
        )
        fused = reciprocal_rank_fusion([[vector, other], [graph]], k=60, top_n=3)
        top = fused[0]
        self.assertEqual(top.metadata["result_id"], "graph:LegacyReporter|CBDT-2023")
        self.assertEqual(top.metadata["sources"], ["neo4j", "qdrant"])
        # Rank 1 in both lists: 1/61 + 1/61. The other chunk is only rank 2 in one list.
        self.assertGreater(top.metadata["rrf_score"], fused[1].metadata["rrf_score"])
        self.assertAlmostEqual(top.metadata["rrf_score"], 2 / 61, places=5)

    def test_same_line_pairs_do_not_cross_services(self) -> None:
        table = "\n".join(
            [
                "| AuthGateway | EU | CBDT-2025 |",
                "| LegacyReporter | EU | CBDT-2023 |",
            ]
        )
        keys = fact_keys_from_text(table)
        self.assertIn("pair:AuthGateway|CBDT-2025", keys)
        self.assertIn("pair:LegacyReporter|CBDT-2023", keys)
        self.assertNotIn("pair:LegacyReporter|CBDT-2025", keys)
        self.assertNotIn("pair:AuthGateway|CBDT-2023", keys)


class RetrieverLifecycleTests(unittest.TestCase):
    def test_password_is_not_in_repr(self) -> None:
        from src.Retrieval.hybrid import ChronoHybridRetriever

        retriever = ChronoHybridRetriever(neo4j_password="s3cret-value")
        self.assertNotIn("s3cret-value", repr(retriever))

    def test_explicit_endpoint_is_not_replaced_by_env(self) -> None:
        import os
        from unittest.mock import patch

        from src.Retrieval.hybrid import ChronoHybridRetriever

        with patch.dict(
            os.environ,
            {"QDRANT_URL": "http://from-env:6333", "QDRANT_COLLECTION": "from-env"},
        ):
            retriever = ChronoHybridRetriever(
                qdrant_url="http://explicit:6333",
                collection="explicit",
                neo4j_uri="bolt://explicit:7687",
                neo4j_user="explicit-user",
                neo4j_password="x",
            )
        self.assertEqual(retriever.qdrant_url, "http://explicit:6333")
        self.assertEqual(retriever.collection, "explicit")
        self.assertEqual(retriever.neo4j_uri, "bolt://explicit:7687")
        self.assertEqual(retriever.neo4j_user, "explicit-user")

    def test_qdrant_client_is_reused(self) -> None:
        from src.Retrieval.hybrid import ChronoHybridRetriever

        retriever = ChronoHybridRetriever(neo4j_password="x", qdrant_url="http://localhost:6333")
        self.assertIs(retriever._qdrant_client(), retriever._qdrant_client())

    def test_invoke_works_inside_a_running_loop(self) -> None:
        import asyncio

        from src.Retrieval.hybrid import ChronoHybridRetriever

        class _Retriever(ChronoHybridRetriever):
            async def _vector_branch(self, query: str):
                return []

            async def _graph_branch(self, query: str):
                return [Document(page_content="from-graph", metadata={"source": "neo4j"})]

        async def _call_sync_invoke() -> list[Document]:
            return _Retriever(neo4j_password="x").invoke("who violates CBDT-2025")

        docs = asyncio.run(_call_sync_invoke())
        self.assertEqual(docs[0].page_content, "from-graph")


class BranchIsolationTests(unittest.TestCase):
    def test_search_returns_graph_hits_when_qdrant_fails(self) -> None:
        from src.Retrieval.hybrid import ChronoHybridRetriever

        graph_doc = Document(
            page_content="LegacyReporter is governed by CBDT-2023",
            metadata={"source": "neo4j", "fusion_keys": ["pair:LegacyReporter|CBDT-2023"]},
        )

        class _Retriever(ChronoHybridRetriever):
            async def _vector_branch(self, query: str):
                raise ConnectionError("qdrant down")

            async def _graph_branch(self, query: str):
                return [graph_doc]

        retriever = _Retriever(neo4j_password="unused")
        docs = retriever.invoke("who violates CBDT-2025")
        self.assertEqual(len(docs), 1)
        self.assertEqual(docs[0].metadata["source"], "neo4j")


class OpenEntityTypeTests(unittest.TestCase):
    def test_a_kind_outside_the_original_four_is_stored_as_an_entity(self) -> None:
        entity = GraphEntity(label="ConfigFile", key="edge-proxy.yaml")
        relation = GraphRelation(
            source_key="edge-proxy.yaml",
            source_label="ConfigFile",
            target_key="CBDT-2025",
            target_label="SecurityPolicy",
            rel_type="VIOLATES",
        )
        self.assertEqual(entity.label, "ConfigFile")
        self.assertEqual(relation.rel_type, "VIOLATES")
        with self.assertRaises(ValueError):
            GraphEntity(label="  ", key="missing")

    def test_writes_and_traversals_do_not_hardcode_node_labels(self) -> None:
        schema = "\n".join(SCHEMA_STATEMENTS)
        self.assertIn(":Entity", schema)
        self.assertNotIn(":Microservice", schema)
        self.assertNotIn(":SecurityPolicy", schema)
        self.assertIn(":Entity", MERGE_ENTITY)
        self.assertIn("$kind", MERGE_ENTITY)
        self.assertIn(":RELATED", MERGE_RELATION)
        self.assertIn("$rel_type", MERGE_RELATION)
        self.assertNotIn(":GOVERNED_BY", MERGE_RELATION)
        cypher = traverse_cypher("")
        self.assertIn(":Entity", cypher)
        self.assertIn(":RELATED", cypher)
        self.assertNotIn(":Microservice", cypher)
        self.assertNotIn(":SecurityPolicy", cypher)
        self.assertIn("{rel_type: 'DEPENDS_ON'}", cypher)


if __name__ == "__main__":
    unittest.main()
