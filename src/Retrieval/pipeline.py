"""
Phase 2 pipeline.

init    — constraints and temporal indexes
extract — PDF text -> entities/relations -> Neo4j
query   — ChronoHybridRetriever (Qdrant + Cypher + RRF)
build   — init, ingest sample PDFs into Qdrant, extract, query
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time
from pathlib import Path

from src.Ingestion.parser import parse_pdf
from src.Retrieval.extract import extract_graph, stamp_policy_windows
from src.Retrieval.graph_store import Neo4jStore, neo4j_settings
from src.Retrieval.hybrid import ChronoHybridRetriever
from src.Retrieval.models import GraphExtraction


def load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def _store() -> Neo4jStore:
    settings = neo4j_settings()
    return Neo4jStore(settings["uri"], settings["user"], settings["password"])


def text_from_pdf(path: Path) -> str:
    result = parse_pdf(path, include_images=False, enable_vlm=False)
    parts = []
    for block in result.blocks:
        content = block.to_page_content()
        if content:
            parts.append(content)
    return "\n".join(parts)


async def init_schema() -> None:
    store = _store()
    try:
        await store.init_schema()
        print("Neo4j schema ready:", await store.counts())
    finally:
        await store.close()


async def register_versions(paths: list[Path]) -> list:
    """Read each PDF's version identity and store the release timeline in Neo4j."""
    from src.Retrieval.versions import describe_pdfs, version_facts

    versions = describe_pdfs(paths)
    store = _store()
    try:
        await store.write_versions(versions)
    finally:
        await store.close()
    for fact in version_facts(versions):
        print("version:", fact)
    return versions


async def extract_paths(paths: list[Path], *, use_llm: bool) -> GraphExtraction:
    combined = GraphExtraction()
    for path in paths:
        text = text_from_pdf(path)
        extracted = extract_graph(text, use_llm=use_llm)
        print(
            f"{path.name}: {len(extracted.entities)} entities, {len(extracted.relations)} relations"
        )
        combined = combined.merge(extracted)
    combined = stamp_policy_windows(combined)
    store = _store()
    try:
        counts = await store.write_extraction(combined)
    finally:
        await store.close()
    print("graph:", counts)
    return combined


async def run_query(question: str) -> None:
    retriever = ChronoHybridRetriever(top_k=5)
    started = time.perf_counter()
    docs = await retriever.ainvoke(question)
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(f"query {elapsed_ms:.1f} ms, {len(docs)} hits")
    for doc in docs:
        source = doc.metadata.get("source")
        score = doc.metadata.get("rrf_score")
        preview = " ".join(doc.page_content.split())[:220]
        print(f"  [{source} rrf={score}] {preview}")


def ingest_samples(paths: list[Path]) -> None:
    """Push Phase 1 chunks into the Docker Qdrant on localhost:6333."""
    os.environ.pop("QDRANT_PATH", None)
    os.environ["QDRANT_URL"] = os.getenv("QDRANT_URL", "http://localhost:6333")
    from src.Ingestion.pipeline import ingest_pdf

    for path in paths:
        report = ingest_pdf(path, skip_qdrant=False, query=None)
        print(f"qdrant {path.name}: chunks={report['chunks']} upserted={report['upserted']}")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ChronoGraph-RAG Phase 2")
    parser.add_argument(
        "command",
        choices=["init", "extract", "query", "build"],
        help="init schema, extract a graph, query, or run the full sample build",
    )
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument(
        "--query",
        default=(
            "Trace security policy changes for cross-border data transfer "
            "between Q1 2023 and Q3 2025. Which microservice and schema violate CBDT-2025?"
        ),
    )
    parser.add_argument("--no-llm", action="store_true")
    args = parser.parse_args()

    samples = args.paths or [
        Path("data/samples/arch_europe_microservices.pdf"),
        Path("data/samples/policy_cross_border_2023_2025.pdf"),
        Path("data/samples/schema_compliance_audit.pdf"),
    ]

    if args.command == "init":
        asyncio.run(init_schema())
    elif args.command == "extract":
        asyncio.run(extract_paths(samples, use_llm=not args.no_llm))
    elif args.command == "query":
        asyncio.run(run_query(args.query))
    elif args.command == "build":
        asyncio.run(init_schema())
        asyncio.run(register_versions(samples))
        ingest_samples(samples)
        asyncio.run(extract_paths(samples, use_llm=not args.no_llm))
        asyncio.run(run_query(args.query))


if __name__ == "__main__":
    main()
