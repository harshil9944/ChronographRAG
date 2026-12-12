"""Binary CRAG check against the original question."""

from __future__ import annotations

import os
import re

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from src.Agent.state import ChronoGraphState, warn_rule_fallback
from src.Retrieval.extract import (
    edge_overlaps_window,
    parse_query_window,
    policy_ids_in_text,
    schema_names_in_text,
    service_names_in_text,
)

_EVAL_SYSTEM = """Decide if the retrieved documents contain the information needed to answer the original question.
Return is_relevant true when the documents state the main fact the question asks for, even if
some detail is missing; the answer will say what is missing.
Return is_relevant false when the documents are about a different subject, or when they lack the
main fact, for example the named version, date, policy, service, schema or step the question asks about.
For a question that compares two versions or dates, return true when the documents cover at least
one side of the comparison.
"""

_ASKS_CHANGE = re.compile(
    r"\b(?:chang\w*|differ\w*|compar\w*|evolv\w*|revis\w*|versus|vs\.?)\b|\bbetween\b.+\band\b",
    re.IGNORECASE,
)
_ASKS_SERVICE = re.compile(r"\b(?:microservices?|services?)\b", re.IGNORECASE)
_ASKS_SCHEMA = re.compile(r"\bschemas?\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    """
    a an the of for and or to in on between which what who how is are was were
    do does did from that this with by into than then about
    """.split()
)


class RelevanceVerdict(BaseModel):
    is_relevant: bool = Field(description="True when the documents answer the original question.")


def context_is_valid(query: str, docs: list[Document]) -> bool:
    """Valid when the documents cover every part the original question asks for.

    A policy id on its own is not enough when the question also asks which
    microservice and schema are involved. A question that names neither a
    policy nor a service can still pass when the documents cover its date
    window or share its subject words.
    """
    if not docs:
        return False
    blob = _doc_blob(docs)
    structured = False
    policies = set(policy_ids_in_text(query))
    services = set(service_names_in_text(query))
    schemas = set(schema_names_in_text(query))
    if policies:
        structured = True
        if not policies & set(policy_ids_in_text(blob)):
            return False
    if services:
        structured = True
        if not services & set(service_names_in_text(blob)):
            return False
    if schemas:
        structured = True
        if not schemas & set(schema_names_in_text(blob)):
            return False
    if _ASKS_SERVICE.search(query) and not services:
        structured = True
        if not service_names_in_text(blob):
            return False
    if _ASKS_SCHEMA.search(query) and not schemas:
        structured = True
        if not schema_names_in_text(blob):
            return False
    start, end = parse_query_window(query)
    if start and end:
        structured = True
        if not _covers_window(docs, blob, start, end):
            return False
    if structured:
        return True
    return _shares_subject(query, blob)


def is_comparison_question(query: str) -> bool:
    """A question about what changed or differs between versions."""
    return bool(_ASKS_CHANGE.search(query))


def comparison_context_is_valid(query: str, docs: list[Document]) -> bool:
    """Looser check for comparison questions.

    No single passage holds both sides of a change, so the strict "every part is
    covered" check rejects them. Pass when the passages share the question's subject
    and come from at least two different source documents.
    """
    if not docs:
        return False
    sources = {
        str((doc.metadata or {}).get("doc_id") or "")
        for doc in docs
        if (doc.metadata or {}).get("doc_id")
    }
    return len(sources) >= 2 and _shares_subject(query, _doc_blob(docs))


def evaluate_context(state: ChronoGraphState, *, use_llm: bool = False) -> dict[str, bool]:
    query, docs = state["query"], state["retrieved_docs"]
    valid = context_is_valid(query, docs)
    if use_llm and docs:
        try:
            valid = _llm_is_relevant(query, docs)
        except Exception as exc:
            warn_rule_fallback("LLM relevance check", exc)
    if not valid and is_comparison_question(query):
        valid = comparison_context_is_valid(query, docs)
    return {"is_context_valid": valid}


def make_evaluator(use_llm: bool = False):
    def evaluate(state: ChronoGraphState) -> dict[str, bool]:
        return evaluate_context(state, use_llm=use_llm)

    return evaluate


def _covers_window(docs: list[Document], blob: str, start: str, end: str) -> bool:
    for doc in docs:
        meta = doc.metadata or {}
        valid_from = meta.get("valid_from") or None
        valid_to = meta.get("valid_to") or None
        if not valid_from and not valid_to:
            continue
        if edge_overlaps_window(
            str(valid_from) if valid_from else None,
            str(valid_to) if valid_to else None,
            start,
            end,
        ):
            return True
    covered_start, covered_end = parse_query_window(blob)
    if covered_start and covered_end:
        return covered_start <= end and covered_end >= start
    return False


def _shares_subject(query: str, blob: str) -> bool:
    tokens = _content_tokens(query)
    if not tokens:
        return True
    return bool(tokens & _content_tokens(blob))


def _content_tokens(text: str) -> set[str]:
    found = re.findall(r"[A-Za-z][A-Za-z0-9-]{2,}", text)
    return {token.lower() for token in found if token.lower() not in _STOPWORDS}


def _doc_blob(docs: list[Document]) -> str:
    parts: list[str] = []
    for doc in docs:
        parts.append(doc.page_content)
        meta = doc.metadata or {}
        for key in ("policy", "service"):
            value = meta.get(key)
            if isinstance(value, str) and value:
                parts.append(value)
        schemas = meta.get("schema_names")
        if isinstance(schemas, list):
            parts.extend(str(name) for name in schemas if name)
    return "\n".join(parts)


def _llm_is_relevant(query: str, docs: list[Document]) -> bool:
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.Agent.llm import agent_chat

    llm = agent_chat()
    structured = llm.with_structured_output(RelevanceVerdict)
    # Show each passage whole (up to RELEVANCE_PREVIEW_CHARS). A 500-character preview hid
    # the answer once chunks became paragraph-sized, and the check rejected good passages.
    limit = int(os.getenv("RELEVANCE_PREVIEW_CHARS", "2000"))
    preview = "\n\n".join(doc.page_content[:limit] for doc in docs)
    result = structured.invoke(
        [
            SystemMessage(content=_EVAL_SYSTEM),
            HumanMessage(content=f"Question:\n{query}\n\nDocuments:\n{preview}"),
        ]
    )
    verdict = result if isinstance(result, RelevanceVerdict) else RelevanceVerdict.model_validate(result)
    return bool(verdict.is_relevant)
