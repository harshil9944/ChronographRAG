"""
Phase 1 end-to-end pipeline:

PDF → layout parser → SemanticEntropyChunker → Qdrant upsert → optional query
"""

from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

from src.Ingestion.chunker import SemanticEntropyChunker
from src.Ingestion.parser import (
    blocks_to_section_documents,
    parse_pdf,
    result_to_json,
)
from src.Ingestion.qdrant_ingest import (
    get_qdrant_client,
    similarity_search,
    upsert_documents,
    warm_embedder,
)


def ingest_pdf(
    path: str | Path,
    *,
    collection: str = "chronograph_chunks",
    distance_threshold: float = 0.35,
    skip_qdrant: bool = False,
    dump_json: Path | None = None,
    query: str | None = None,
    enable_vlm: bool = False,
    vlm_model: str | None = None,
) -> dict:
    pdf_path = Path(path)
    result = parse_pdf(pdf_path, enable_vlm=enable_vlm, vlm_model=vlm_model)
    documents = blocks_to_section_documents(result)

    if dump_json:
        dump_json.write_text(result_to_json(result), encoding="utf-8")

    chunker = SemanticEntropyChunker(
        distance_threshold=distance_threshold,
        min_chars=int(os.getenv("CHUNK_MIN_CHARS", "800")),
        max_chars=int(os.getenv("CHUNK_MAX_CHARS", "1600")),
    )
    chunks = list(chunker.transform_documents(documents))

    report: dict = {
        "source": str(pdf_path.resolve()),
        "doc_id": result.doc_id,
        "layout_blocks": len(result.blocks),
        "documents": len(documents),
        "chunks": len(chunks),
        "upserted": 0,
        "query_ms": None,
        "hits": [],
    }

    if skip_qdrant:
        return report

    client = get_qdrant_client()
    report["upserted"] = upsert_documents(
        chunks, client=client, collection=collection, replace_document=True
    )

    if query:
        t0 = time.perf_counter()
        hits = similarity_search(
            query, k=5, client=client, collection=collection, doc_id=result.doc_id
        )
        report["query_ms"] = round((time.perf_counter() - t0) * 1000, 2)
        report["hits"] = hits

    return report


def ingest_many(paths: list[Path], **kwargs) -> list[dict]:
    return [ingest_pdf(p, **kwargs) for p in paths]


def _load_dotenv(path: Path = Path(".env")) -> None:
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            continue
        key, value = stripped.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


def main() -> None:
    _load_dotenv()
    parser = argparse.ArgumentParser(description="ChronoGraph-RAG Phase 1 ingestion")
    parser.add_argument("pdfs", nargs="+", type=Path, help="PDF files to ingest")
    parser.add_argument("--collection", default="chronograph_chunks")
    parser.add_argument("--threshold", type=float, default=0.35)
    parser.add_argument("--skip-qdrant", action="store_true")
    parser.add_argument("--dump-json-dir", type=Path, default=None)
    parser.add_argument("--query", type=str, default="security policy cross-border data transfer")
    parser.add_argument("--warm", action="store_true", help="Preload embedding model")
    parser.add_argument(
        "--enable-vlm",
        action="store_true",
        help="Describe diagrams with a local Ollama vision model",
    )
    parser.add_argument(
        "--vlm-model",
        default=None,
        help="Ollama vision model (default: VLM_MODEL env or moondream)",
    )
    args = parser.parse_args()

    if args.warm:
        print("embedding model:", warm_embedder())

    reports = []
    for pdf in args.pdfs:
        dump = None
        if args.dump_json_dir:
            args.dump_json_dir.mkdir(parents=True, exist_ok=True)
            dump = args.dump_json_dir / f"{pdf.stem}.layout.json"
        report = ingest_pdf(
            pdf,
            collection=args.collection,
            distance_threshold=args.threshold,
            skip_qdrant=args.skip_qdrant,
            dump_json=dump,
            query=None if args.skip_qdrant else args.query,
            enable_vlm=args.enable_vlm,
            vlm_model=args.vlm_model,
        )
        reports.append(report)
        print(json.dumps(report, indent=2)[:2000])

    print(f"\nIngested {len(reports)} PDF(s).")


if __name__ == "__main__":
    main()
