"""ChronoGraph-RAG benchmark on two public versions of EDPB Recommendations 01/2020.

Steps: ingest both PDFs into Qdrant, build the Neo4j graph, run the agent on the
16 hand-written questions, score with Ragas (local Ollama judge), and measure
whether retrieval returns the right document version.

Uses the project's own modules unchanged. Results go to reports/edpb_*.json.
"""
from __future__ import annotations

import asyncio
import hashlib
import json
import math
import os
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
import site
site.addsitedir(str(ROOT / ".venv" / "Lib" / "site-packages"))  # also processes .pth files

# Settings for this run only (set before .env is read, so .env does not override them).
os.environ["QDRANT_URL"] = "http://localhost:6333"
os.environ["QDRANT_COLLECTION"] = "chronograph_chunks"  # ingest_pdf always writes here; the new Docker Qdrant is empty
os.environ["NEO4J_URI"] = "bolt://localhost:7687"
os.environ["NEO4J_USER"] = "neo4j"
os.environ["NEO4J_PASSWORD"] = "chronograph"
os.environ.setdefault("GRAPH_LLM", "llama3.2:3b")
USE_LLM = os.getenv("BENCH_USE_LLM", "1") == "1"  # agent plans and answers with Ollama
RERANKER = os.getenv("RERANKER", "lexical")  # "lexical" (word overlap) or "cross_encoder" (bge-reranker-large)
RESET_GRAPH = os.getenv("BENCH_RESET_GRAPH") == "1"  # wipe the benchmark Neo4j before building (deletes all nodes)

import logging
logging.getLogger("neo4j").setLevel(logging.ERROR)  # hide "property version does not exist" notices

PDFS = {
    "v1": ROOT / "data/public/edpb_rec_01_2020_v1_2020-11.pdf",
    "v2": ROOT / "data/public/edpb_rec_01_2020_v2_2021-06.pdf",
}
REPORTS = ROOT / "reports"
TAG = os.getenv("RUN_TAG", "main")


def stamp(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def doc_id(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


async def main() -> None:
    from src.Retrieval.pipeline import load_dotenv, init_schema, extract_paths, ingest_samples, register_versions
    load_dotenv()
    paths = list(PDFS.values())
    version_of = {doc_id(p): v for v, p in PDFS.items()}

    t0 = time.perf_counter()
    stamp("1/5 Ingest both PDFs into Qdrant (layout parsing + semantic chunking + embeddings)")
    ingest_samples(paths)
    ingest_s = time.perf_counter() - t0

    stamp("2/5 Build the Neo4j temporal graph (local LLM extraction, rule fallback)")
    if RESET_GRAPH:
        from src.Retrieval.pipeline import _store
        store = _store()
        try:
            async with store._driver.session() as session:
                before = await store.counts()
                await (await session.run("MATCH (n) DETACH DELETE n")).consume()
            stamp(f"   graph reset: deleted {before['nodes']} nodes and {before['relationships']} relationships")
        finally:
            await store.close()
    await init_schema()
    releases = await register_versions(paths)  # (:Document)-[:SUPERSEDES]->(:Document) timeline
    t1 = time.perf_counter()
    graph = await extract_paths(paths, use_llm=True)
    graph_s = time.perf_counter() - t1

    stamp("3/5 Load the hand-written temporal questions")
    from src.Evaluation.pipeline import load_triplets
    raw = json.loads((REPORTS / "edpb_triplets.json").read_text(encoding="utf-8"))
    triplets = load_triplets(REPORTS / "edpb_triplets.json")
    expected = [r["expected_version"] for r in raw]

    from src.Retrieval.hybrid import ChronoHybridRetriever
    retriever = ChronoHybridRetriever(top_k=5)

    stamp("4/5 Version check: does retrieval return the right document version?")
    await retriever.ainvoke(triplets[0].question)  # warm-up
    per_q = []
    for item, want in zip(triplets, expected):
        start = time.perf_counter()
        docs = await retriever.ainvoke(item.question)
        ms = (time.perf_counter() - start) * 1000
        versions = [version_of.get(str(d.metadata.get("doc_id")), d.metadata.get("source")) for d in docs]
        if want in ("v1", "v2"):
            hit1 = bool(versions) and versions[0] == want
            hit5 = want in versions
        elif want == "change":
            hit1 = None
            hit5 = "v1" in versions and "v2" in versions
        else:
            hit1 = hit5 = None
        per_q.append({"question": item.question, "expected_version": want, "retrieved_versions": versions,
                      "retrieval_ms": round(ms, 1), "top1_right_version": hit1, "both_or_right_in_top5": hit5})
        stamp(f"   {want:6s} {ms:7.1f} ms  top5={versions}")

    stamp(f"5/5 Run the agent (use_llm={USE_LLM}) and score with Ragas (local judge; slow part)")
    from dataclasses import replace
    from src.Agent.graph import run_agent
    from src.Evaluation.ragas_eval import (
        ollama_judge, ragas_metrics, report_from_result, to_evaluation_dataset,
    )
    from src.Evaluation.report import write_report
    from ragas import evaluate

    scorer = None  # None = the agent's default word-overlap scorer
    if RERANKER == "cross_encoder":
        from src.Compression.rerank import CrossEncoderScorer
        scorer = CrossEncoderScorer()
        stamp(f"   reranker: cross-encoder {scorer.model_name} (downloads on first use)")
    rows = []
    t_agent = time.perf_counter()
    for n, (item, q) in enumerate(zip(triplets, per_q), start=1):
        state = await run_agent(item.question, retriever, use_llm=USE_LLM, scorer=scorer)
        rows.append(replace(item, response=state["final_answer"],
                            retrieved_contexts=tuple(d.page_content for d in state["retrieved_docs"])))
        q["answer"] = state["final_answer"]
        stamp(f"   answered {n}/{len(triplets)}")
    agent_s = time.perf_counter() - t_agent
    slowest_ms = max(q["retrieval_ms"] for q in per_q)

    llm, embeddings = ollama_judge()
    t2 = time.perf_counter()
    from ragas.run_config import RunConfig
    # Ollama serves requests roughly one at a time; Ragas' default of 16 parallel jobs with a
    # 180 s limit makes queued jobs time out before they run.
    run_config = RunConfig(max_workers=int(os.getenv("JUDGE_WORKERS", "2")),
                           timeout=int(os.getenv("JUDGE_TIMEOUT", "900")))
    result = evaluate(to_evaluation_dataset(rows), metrics=ragas_metrics(), llm=llm,
                      embeddings=embeddings, show_progress=False, run_config=run_config)
    judge_s = time.perf_counter() - t2
    report = report_from_result(result, sample_count=len(rows), retrieval_ms=slowest_ms)
    write_report(report, REPORTS / f"edpb_ragas_{TAG}.json")
    frame = result.to_pandas()
    metric_cols = [c for c in ("faithfulness", "answer_relevancy",
                               "llm_context_precision_with_reference", "context_recall") if c in frame.columns]
    scored = {c: int(frame[c].notna().sum()) for c in metric_cols}
    for q, row in zip(per_q, rows):
        q["retrieved_contexts"] = list(row.retrieved_contexts or ())
    for q, (_, r) in zip(per_q, frame.iterrows()):
        q["ragas"] = {c: (None if r[c] != r[c] else round(float(r[c]), 3)) for c in metric_cols}

    def rate(key, kinds):
        vals = [q[key] for q in per_q if q["expected_version"] in kinds and q[key] is not None]
        return (sum(vals) / len(vals), len(vals)) if vals else (None, 0)

    lat = [q["retrieval_ms"] for q in per_q]
    summary = {
        "run": TAG,
        "settings": {
            "agent_llm": (os.getenv("AGENT_LLM") or os.environ["GRAPH_LLM"]) if USE_LLM else None,
            "judge_llm": os.getenv("JUDGE_LLM") or os.environ["GRAPH_LLM"],
            "graph_llm": os.environ["GRAPH_LLM"],
            "chunk_min_max_chars": [os.getenv("CHUNK_MIN_CHARS", "800"), os.getenv("CHUNK_MAX_CHARS", "1600")],
            "rerank_keep": os.getenv("RERANK_M", "8"),
            "reranker": RERANKER,
            "graph_reset": RESET_GRAPH,
        },
        "corpus": {v: p.name for v, p in PDFS.items()},
        "questions": len(per_q),
        "question_mix": {k: expected.count(k) for k in ("v1", "v2", "change", "both")},
        "graph": {"entities": len(graph.entities), "relations": len(graph.relations)},
        "releases": [f"{r.file}: {r.label()}" for r in releases],
        "version_accuracy_top1": rate("top1_right_version", ("v1", "v2")),
        "version_accuracy_top5": rate("both_or_right_in_top5", ("v1", "v2")),
        "change_questions_with_both_versions_in_top5": rate("both_or_right_in_top5", ("change",)),
        "retrieval_ms": {"median": round(statistics.median(lat), 1), "max": round(max(lat), 1),
                         "slowest": round(slowest_ms, 1)},
        "ragas": json.loads(report.to_json()),
        "timings_s": {"ingest": round(ingest_s, 1), "graph": round(graph_s, 1), "agent": round(agent_s, 1), "judge": round(judge_s, 1)},
        "ragas_questions_scored": scored,
        "answers_are": ("written by Ollama " + (os.getenv("AGENT_LLM") or os.environ["GRAPH_LLM"]) if USE_LLM else "extracted from retrieved passages (use_llm=False)") + "; judge = " + (os.getenv("JUDGE_LLM") or os.environ["GRAPH_LLM"]) + " with JSON mode",
        "per_question": per_q,
    }
    (REPORTS / f"edpb_summary_{TAG}.json").write_text(json.dumps(summary, indent=2, default=str) + "\n", encoding="utf-8")
    stamp("DONE")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_question"}, indent=2, default=str))
    await retriever.aclose()


if __name__ == "__main__":
    asyncio.run(main())
