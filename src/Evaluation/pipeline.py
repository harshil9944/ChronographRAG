"""Phase 5 CLI: write 50 synthetic triples, or score answers with Ragas."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

from langchain_core.documents import Document

from src.Evaluation.ragas_eval import evaluate_responses, ollama_judge
from src.Evaluation.report import write_report
from src.Evaluation.synthetic import SYNTHETIC_SIZE, EvalTriplet, generate_triplets
from src.Evaluation.system import collect_system_rows
from src.Ingestion.parser import parse_pdf
from src.Retrieval.pipeline import load_dotenv


def documents_from_pdfs(paths: list[Path]) -> list[Document]:
    documents: list[Document] = []
    for path in paths:
        parsed = parse_pdf(path, include_images=False, enable_vlm=False)
        for block in parsed.blocks:
            content = block.to_page_content()
            if content:
                documents.append(
                    Document(page_content=content, metadata={"source": path.name, "page": block.page})
                )
    return documents


def load_triplets(path: Path) -> list[EvalTriplet]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    return [
        EvalTriplet(
            question=item["question"],
            reference=item["reference"],
            reference_contexts=tuple(item["reference_contexts"]),
            response=item.get("response") or None,
            retrieved_contexts=tuple(item["retrieved_contexts"]) if item.get("retrieved_contexts") else None,
        )
        for item in payload
    ]


def dump_triplets(triplets: list[EvalTriplet], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "question": item.question,
            "reference": item.reference,
            "reference_contexts": list(item.reference_contexts),
            "response": item.response,
            "retrieved_contexts": list(item.retrieved_contexts),
        }
        for item in triplets
    ]
    path.write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="ChronoGraph-RAG Phase 5 Ragas benchmark")
    parser.add_argument("command", choices=["generate", "evaluate"])
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--triplets", type=Path, default=Path("reports/synthetic_triplets.json"))
    parser.add_argument("--report", type=Path, default=Path("reports/phase5_ragas.json"))
    parser.add_argument("--count", type=int, default=SYNTHETIC_SIZE)
    args = parser.parse_args()
    samples = args.paths or [
        Path("data/samples/arch_europe_microservices.pdf"),
        Path("data/samples/policy_cross_border_2023_2025.pdf"),
        Path("data/samples/schema_compliance_audit.pdf"),
    ]

    if args.command == "generate":
        triplets = generate_triplets(documents_from_pdfs(samples), count=args.count)
        dump_triplets(triplets, args.triplets)
        print(f"wrote {len(triplets)} triples to {args.triplets}")
        return

    triplets = load_triplets(args.triplets) if args.triplets.exists() else generate_triplets(
        documents_from_pdfs(samples),
        count=args.count,
    )
    from src.Retrieval.hybrid import ChronoHybridRetriever

    retriever = ChronoHybridRetriever(top_k=5)
    rows, retrieval_ms = asyncio.run(collect_system_rows(triplets, retriever))
    print(f"slowest retrieval {retrieval_ms:.1f} ms")
    llm, embeddings = ollama_judge()
    report = evaluate_responses(
        rows,
        llm=llm,
        embeddings=embeddings,
        retrieval_ms=retrieval_ms,
    )
    write_report(report, args.report)
    print(report.to_json())


if __name__ == "__main__":
    main()
