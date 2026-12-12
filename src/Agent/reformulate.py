"""Rewrite sub-queries after a failed relevance check."""

from __future__ import annotations

import os
import re
from typing import Any

from pydantic import BaseModel, Field

from src.Agent.decompose import deterministic_sub_queries, key_terms
from src.Retrieval.versions import parse_version_cues
from src.Agent.state import ChronoGraphState, warn_rule_fallback
from src.Retrieval.extract import parse_query_window, policy_ids_in_text, service_names_in_text

_REFORMULATE_SYSTEM = """The last search did not find what the original question needs.
Rewrite the retrieval sub-queries so the next search can answer it.
Return 2 to 4 standalone sub-queries that use different wording from the previous ones.
Keep every named entity, document version, date or time window from the question,
and do not add ones the question does not mention.
"""


class ReformulatedPlan(BaseModel):
    sub_queries: list[str] = Field(
        description="Two to four rewritten retrieval queries.",
        min_length=2,
        max_length=4,
    )


def rewrite_sub_queries(query: str, sub_queries: list[str], retry_count: int) -> list[str]:
    focus = _focus(query)
    attempt = retry_count + 1
    source = sub_queries or deterministic_sub_queries(query)
    rewritten = [f"{item} — attempt {attempt}: {focus}" for item in source]
    if len(rewritten) < 2:
        rewritten = [
            f"{item} — attempt {attempt}: {focus}" for item in deterministic_sub_queries(query)
        ]
    return rewritten[:4]


def reformulate_node(state: ChronoGraphState, *, use_llm: bool = False) -> dict[str, Any]:
    sub_queries = rewrite_sub_queries(state["query"], state["sub_queries"], state["retry_count"])
    if use_llm:
        try:
            planned = _llm_rewrite(state["query"], state["sub_queries"], state["retry_count"])
            if len(planned) >= 2:
                sub_queries = planned[:4]
        except Exception as exc:
            warn_rule_fallback("LLM reformulation", exc)
    return {
        "sub_queries": sub_queries,
        "retry_count": state["retry_count"] + 1,
        "retrieved_docs": [],
        "is_context_valid": False,
    }


def make_reformulator(use_llm: bool = False):
    def reformulate(state: ChronoGraphState) -> dict[str, Any]:
        return reformulate_node(state, use_llm=use_llm)

    return reformulate


def _focus(query: str) -> str:
    bits: list[str] = []
    policies = policy_ids_in_text(query)
    services = service_names_in_text(query)
    if policies:
        bits.append("policies " + ", ".join(policies))
    if services:
        bits.append("services " + ", ".join(services))
    elif re.search(r"\b(?:microservices?|services?)\b", query, re.IGNORECASE):
        bits.append("microservice")
    if re.search(r"\bschemas?\b", query, re.IGNORECASE):
        bits.append("schema")
    start, end = parse_query_window(query)
    if start and end:
        bits.append(f"valid from {start} to {end}")
    cues = parse_version_cues(query)
    if cues.versions:
        bits.append("version " + ", ".join(cues.versions))
    if not bits:
        # Nothing structured to name: repeat the question's key terms, not placeholder entities.
        return key_terms(query)
    return "; ".join(bits)


def _llm_rewrite(query: str, sub_queries: list[str], retry_count: int) -> list[str]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.Agent.llm import agent_chat

    llm = agent_chat()
    structured = llm.with_structured_output(ReformulatedPlan)
    listed = "\n".join(f"- {item}" for item in sub_queries)
    result = structured.invoke(
        [
            SystemMessage(content=_REFORMULATE_SYSTEM),
            HumanMessage(
                content=(
                    f"Question:\n{query}\n\n"
                    f"Failed attempt {retry_count + 1} queries:\n{listed}"
                )
            ),
        ]
    )
    plan = result if isinstance(result, ReformulatedPlan) else ReformulatedPlan.model_validate(result)
    cleaned = [" ".join(item.split()).strip() for item in plan.sub_queries if item.strip()]
    return cleaned
