# ChronoGraph-RAG

[![CI](https://github.com/harshil9944/ChronographRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/harshil9944/ChronographRAG/actions/workflows/ci.yml)

**Version-aware temporal RAG for compliance documents.** A local-first agentic retrieval system (LangGraph, Neo4j, Qdrant, Ollama) that answers questions about *which version* of a regulation or policy says what, and *what changed* between versions, with page-, line- and version-level citations.

## The problem

Compliance documents are revised, not replaced. Consecutive releases share most of their text: the two public versions of EDPB Recommendations 01/2020 used in the benchmark have an 87% identical "step 2" paragraph and 77% shared vocabulary. Plain vector search ranks both copies almost equally, so a question about the 2020 draft is often answered from the 2021 final, and questions about what changed see only one side.

ChronoGraph-RAG treats document releases as a **temporal graph** and routes retrieval to the release a question is about.

## How it works

```
question
  │
  ├─ 1. Decompose ─ LLM splits it into 2–4 sub-queries (keeps versions and dates)
  │
  ├─ 2. Retrieve (per sub-query, in parallel)
  │      ├─ read version/date cues ("version 1.0", "November 2020", "final") → target release(s)
  │      ├─ Qdrant dense search (all documents)
  │      ├─ Qdrant dense search filtered to each target release
  │      ├─ Neo4j traversal (named policies/entities, date windows)
  │      ├─ Neo4j release timeline: (:Document)-[:SUPERSEDES]->(:Document)
  │      └─ Reciprocal Rank Fusion → passages labelled with their release
  │
  ├─ 3. Compress ─ rerank, bonus for the targeted release, keep 8,
  │                prune to whole relevant sentences (line numbers kept for citations)
  │
  ├─ 4. Evaluate (Corrective RAG) ─ do the passages hold the main fact?
  │         no → rewrite sub-queries and retry (max 2) → else "insufficient"
  │
  └─ 5. Generate ─ cited answer: [file, page, line, version], says which version each claim is from
```

| Stage | Code |
|---|---|
| Layout-aware PDF parsing (blocks, lines, bounding boxes, tables) | `src/Ingestion/parser.py` |
| Semantic chunking merged to paragraph size | `src/Ingestion/chunker.py` |
| Release timeline: version, adoption date, validity window, supersedes | `src/Retrieval/versions.py`, `graph_store.py` |
| Hybrid retrieval and RRF | `src/Retrieval/hybrid.py`, `rrf.py` |
| LangGraph agent (decompose, retrieve, compress, evaluate, reformulate, generate) | `src/Agent/` |
| Reranking, pruning, citation chain | `src/Compression/` |
| Ragas evaluation | `src/Evaluation/`, `bench/` |

## Benchmark

Two public versions of the EDPB *Recommendations 01/2020 on supplementary measures for international transfers*: v1.0 (consultation draft, 10 Nov 2020, 38 pages) and v2.0 (final, 18 Jun 2021, 48 pages). 19 hand-written questions (`reports/edpb_triplets.json`) whose reference passages are copied verbatim from the PDFs: 4 about v1.0 only, 6 about v2.0 only, 3 about what changed, 6 about rules in both.

| Metric | Result |
|---|---|
| Correct release ranked first (10 version-specific questions) | **10 / 10** |
| Both releases retrieved for "what changed" questions | **3 / 3** |
| Ragas answer relevancy | **0.88** |
| Ragas context recall | **0.75** |
| Ragas faithfulness | **0.71** |
| Ragas context precision | 0.62 |
| Retrieval latency (median / max) | 48 ms / 81 ms |
| Questions answered "insufficient" | 1 / 19 |

Full per-question results: `reports/edpb_summary_run7.json`.

**Setup:** answers and Ragas judge `qwen3.5:4b`, graph extraction `llama3.2:3b` (all via Ollama), embeddings `BAAI/bge-small-en-v1.5`, 800–1,600-character chunks, word-overlap reranking keeping 8 passages.

**Caveats:** 19 questions is a small set, and the same model writes and judges the answers, which tends to flatter faithfulness and relevancy. Version accuracy and latency do not depend on the judge. A `bge-reranker-large` cross-encoder is supported (`RERANKER=cross_encoder`) but scored lower on this benchmark with the default pruning threshold and was about 6× slower on CPU.

## Quick start

**Requirements:** Python 3.12, Docker, [Ollama](https://ollama.com).

```bash
pip install -r requirements.txt pytest
ollama pull llama3.2:3b
ollama pull qwen3.5:4b
docker compose up -d          # Qdrant :6333, Neo4j :7687 (neo4j / chronograph)
cp .env.example .env          # defaults match docker-compose.yml
```

**Run the benchmark.** Download the two PDFs into `data/public/`:

| Save as | Source |
|---|---|
| `edpb_rec_01_2020_v1_2020-11.pdf` | https://www.edpb.europa.eu/system/files/consultation/edpb_recommendations_202001_supplementarymeasurestransferstools_en.pdf |
| `edpb_rec_01_2020_v2_2021-06.pdf` | https://www.edpb.europa.eu/system/files/documents/2021-06/edpb_recommendations_202001vo.2.0_supplementarymeasurestransferstools_en.pdf |

```bash
python bench/make_edpb_questions.py      # builds and checks reports/edpb_triplets.json
python bench/run_edpb_benchmark.py       # ingest, graph, version check, agent, Ragas
```
On Windows, `bench\RUN_BENCHMARK.bat` runs the same with the main settings. Set `BENCH_RESET_GRAPH=1` to clear the Neo4j graph first (deletes all nodes in that database).

**Ask a question:**
```bash
python -m src.Retrieval.pipeline build data/public/*.pdf
python -m src.Query.console --llm --query "What changed in the third step between version 1.0 and version 2.0?"
```

**Tests** (no Ollama, Qdrant or Neo4j needed):
```bash
python -m pytest
```

## Configuration

Settings come from `.env` (see `.env.example`):

| Variable | Default | Purpose |
|---|---|---|
| `AGENT_LLM` | `GRAPH_LLM` | Model for planning, relevance checks and answers |
| `GRAPH_LLM` | `llama3.2:3b` | Model for graph extraction |
| `CHUNK_MIN_CHARS` / `CHUNK_MAX_CHARS` | 800 / 1600 | Paragraph-size chunk merging (0 turns it off) |
| `RERANK_M` | 8 | Passages kept after reranking |
| `RERANKER` | `lexical` | `lexical` or `cross_encoder` (benchmark) |
| `VERSION_BONUS` | 0.2 | Rerank bonus for the release a question targets |
| `JUDGE_LLM` | `GRAPH_LLM` | Ragas judge model |

## Limitations

- Graph extraction reads the first 6,000 characters of each document with a small local model, so the entity graph is sparse. The release timeline does most of the temporal work.
- Version cues are parsed with rules (version numbers, dates, "draft"/"final"). Releases are linked when their cover pages share a title.
- Comparison answers depend on the small answer model: in the benchmark, one "what changed" question was still answered incorrectly.
