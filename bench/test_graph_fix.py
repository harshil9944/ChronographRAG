"""Try the fixed LLM graph extraction on both EDPB PDFs with your local Ollama model.

Prints time, entity/relation counts, and a sample per document. Writes nothing to Neo4j.
Result: reports/graph_fix_test.json
"""
from __future__ import annotations

import json
import os
import site
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
site.addsitedir(str(ROOT / ".venv" / "Lib" / "site-packages"))
os.environ.setdefault("GRAPH_LLM", "llama3.2:3b")

from src.Retrieval.pipeline import text_from_pdf  # noqa: E402
from src.Retrieval.extract import extract_graph_llm, text_windows  # noqa: E402

out = {"model": os.environ["GRAPH_LLM"], "documents": {}}
for pdf in sorted(Path("data/public").glob("*.pdf")):
    text = text_from_pdf(pdf)
    windows = text_windows(text, max_chars=int(os.getenv("GRAPH_MAX_CHARS", "6000")))
    print(f"{pdf.name}: {len(windows)} windows -> {out['model']}", flush=True)
    start = time.perf_counter()
    try:
        graph = extract_graph_llm(text)
        error = None
    except Exception as exc:  # noqa: BLE001
        graph, error = None, f"{type(exc).__name__}: {exc}"
    seconds = round(time.perf_counter() - start, 1)
    row = {"seconds": seconds, "windows": len(windows), "error": error}
    if graph is not None:
        row["entities"] = len(graph.entities)
        row["relations"] = len(graph.relations)
        row["sample_entities"] = [f"{e.label}: {e.key}" for e in graph.entities[:12]]
        row["sample_relations"] = [f"{r.source_key} -[{r.rel_type}]-> {r.target_key}" for r in graph.relations[:8]]
    out["documents"][pdf.name] = row
    print(json.dumps(row, indent=2), flush=True)

Path("reports").mkdir(exist_ok=True)
Path("reports/graph_fix_test.json").write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
print("Saved reports/graph_fix_test.json")
