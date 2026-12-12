"""LangGraph wiring: decompose, retrieve, check, then answer or stop."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from src.Agent.decompose import make_decomposer
from src.Agent.evaluate import make_evaluator
from src.Agent.generate import fallback_node, make_generator
from src.Agent.reformulate import make_reformulator
from src.Agent.retrieve import SupportsAInvoke, make_retriever
from src.Agent.state import ChronoGraphState, initial_state
from src.Compression.rerank import Scorer, lexical_score


def route_after_eval(state: ChronoGraphState) -> str:
    if state["is_context_valid"]:
        return "generate"
    if state["retry_count"] < 2:
        return "reformulate"
    return "fallback"


def build_agent(
    retriever: SupportsAInvoke,
    *,
    use_llm: bool = False,
    scorer: Scorer | None = None,
):
    """Compile the planner. Retrieval returns up to 50 hits, then compression keeps 5."""
    chosen = lexical_score if scorer is None else scorer
    graph = StateGraph(ChronoGraphState)
    graph.add_node("decompose", make_decomposer(use_llm))
    graph.add_node("retrieve", make_retriever(retriever))
    graph.add_node("compress", _compress_node(chosen))
    graph.add_node("evaluate", make_evaluator(use_llm))
    graph.add_node("reformulate", make_reformulator(use_llm))
    graph.add_node("generate", make_generator(use_llm))
    graph.add_node("fallback", fallback_node)
    graph.add_edge(START, "decompose")
    graph.add_edge("decompose", "retrieve")
    graph.add_edge("retrieve", "compress")
    graph.add_edge("compress", "evaluate")
    graph.add_conditional_edges(
        "evaluate",
        route_after_eval,
        {
            "generate": "generate",
            "reformulate": "reformulate",
            "fallback": "fallback",
        },
    )
    graph.add_edge("reformulate", "retrieve")
    graph.add_edge("generate", END)
    graph.add_edge("fallback", END)
    return graph.compile()


async def run_agent(
    question: str,
    retriever: SupportsAInvoke,
    *,
    use_llm: bool = False,
    scorer: Scorer | None = None,
) -> ChronoGraphState:
    app = build_agent(retriever, use_llm=use_llm, scorer=scorer)
    result: Any = await app.ainvoke(initial_state(question))
    return result


async def stream_agent(
    question: str,
    retriever: SupportsAInvoke,
    *,
    use_llm: bool = False,
    scorer: Scorer | None = None,
):
    """Yield answer tokens as the generator writes them, then the finished state."""
    app = build_agent(retriever, use_llm=use_llm, scorer=scorer)
    final: ChronoGraphState | None = None
    async for item in app.astream(
        initial_state(question),
        stream_mode=["custom", "values"],
    ):
        mode, chunk = item
        if mode == "custom" and isinstance(chunk, str) and chunk:
            yield {"token": chunk}
        elif mode == "values":
            final = chunk
    if final is not None:
        yield {"state": final}


def _compress_node(scorer: Scorer):
    from src.Compression.compress import compress_documents

    def compress(state: ChronoGraphState) -> dict[str, list]:
        return {"retrieved_docs": compress_documents(state["query"], state["retrieved_docs"], scorer)}

    return compress
