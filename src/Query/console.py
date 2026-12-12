"""Terminal session for one question through the agent pipeline."""

from __future__ import annotations

import argparse
import asyncio
import time
from collections.abc import Callable, Iterable, Iterator

from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from src.Agent.graph import run_agent
from src.Agent.retrieve import SupportsAInvoke
from src.Agent.state import ChronoGraphState
from src.Query.view import hit_rows, status_line
from src.Retrieval.pipeline import load_dotenv

QUIT = frozenset({"quit", "exit", ":q"})


def read_questions(prompt: Callable[[str], str], *, once: str | None = None) -> Iterator[str]:
    """Yield questions until the user quits. ``once`` runs a single question and stops."""
    if once is not None:
        text = once.strip()
        if text:
            yield text
        return
    while True:
        try:
            text = prompt("query> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not text:
            continue
        if text.lower() in QUIT:
            return
        yield text


def paint(console: Console, state: ChronoGraphState, elapsed_ms: float) -> None:
    console.print(Text(status_line(state, elapsed_ms), style="bold"))
    if state["sub_queries"]:
        steps = Table(title="Sub-queries", show_header=False, pad_edge=False)
        steps.add_column("n", style="dim", width=3)
        steps.add_column("text")
        for index, sub_query in enumerate(state["sub_queries"], start=1):
            steps.add_row(str(index), escape(sub_query))
        console.print(steps)
    hits = Table(title="Evidence", show_lines=False)
    hits.add_column("Citation", overflow="fold", min_width=24)
    hits.add_column("Score", width=8)
    hits.add_column("Text", overflow="fold")
    for row in hit_rows(state["retrieved_docs"]):
        hits.add_row(escape(row.citation), escape(row.score), escape(row.preview))
    console.print(hits)
    console.print(Panel(escape(state["final_answer"] or ""), title="Answer"))


async def run_session(
    retriever: SupportsAInvoke,
    questions: Iterable[str],
    console: Console,
    *,
    use_llm: bool = False,
) -> list[ChronoGraphState]:
    answered: list[ChronoGraphState] = []
    for question in questions:
        console.print(Panel(escape(question), title="Question"))
        started = time.perf_counter()
        state = await run_agent(question, retriever, use_llm=use_llm)
        paint(console, state, (time.perf_counter() - started) * 1000)
        answered.append(state)
    return answered


def main() -> None:
    load_dotenv()
    parser = argparse.ArgumentParser(description="Ask ChronoGraph from the terminal")
    parser.add_argument("--query", default=None, help="Ask once and exit. Omit this for a prompt.")
    parser.add_argument("--llm", action="store_true", help="Use the local Ollama model for planning and the answer.")
    args = parser.parse_args()

    from src.Retrieval.hybrid import ChronoHybridRetriever

    console = Console()
    retriever = ChronoHybridRetriever(top_k=5)
    console.print("ChronoGraph query. Type a question, or quit.")
    questions = read_questions(console.input, once=args.query)
    asyncio.run(run_session(retriever, questions, console, use_llm=args.llm))


if __name__ == "__main__":
    main()
