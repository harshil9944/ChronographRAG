"""Shared state for the Phase 3 LangGraph planner."""

from __future__ import annotations

import warnings
from typing import TypedDict

from langchain_core.documents import Document


class ChronoGraphState(TypedDict):
    query: str
    sub_queries: list[str]
    retrieved_docs: list[Document]
    is_context_valid: bool
    retry_count: int
    final_answer: str


def warn_rule_fallback(action: str, exc: BaseException) -> None:
    """Log the failure type only. The exception text can contain the prompt."""
    warnings.warn(
        f"{action} failed ({type(exc).__name__}).",
        RuntimeWarning,
        stacklevel=2,
    )


def initial_state(query: str) -> ChronoGraphState:
    return {
        "query": query,
        "sub_queries": [],
        "retrieved_docs": [],
        "is_context_valid": False,
        "retry_count": 0,
        "final_answer": "",
    }
