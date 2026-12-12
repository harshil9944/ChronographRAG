"""Answer from retrieved documents, or stop when context stays insufficient."""

from __future__ import annotations

import os
import re

from langchain_core.documents import Document

from src.Agent.state import ChronoGraphState, warn_rule_fallback
from src.Compression.chain import build_citation_chain, stream_cited_answer
from src.Retrieval.extract import policy_ids_in_text, schema_names_in_text, service_names_in_text

INSUFFICIENT = "The context was insufficient to answer the question."

_VIOLATION = re.compile(r"\b(?:violat\w*|breach\w*)\b", re.IGNORECASE)


def citation_for(doc: Document) -> str:
    meta = doc.metadata or {}
    if meta.get("line_number") is not None:
        from src.Compression.citations import citation_anchor

        return citation_anchor(doc)
    source = str(meta.get("source") or meta.get("doc_id") or "document")
    page = meta.get("page")
    if page is not None:
        return f"{source} p.{page}"
    bits: list[str] = []
    service = meta.get("service")
    policy = meta.get("policy")
    if isinstance(service, str) and service:
        bits.append(service)
    if isinstance(policy, str) and policy:
        bits.append(policy)
    schemas = meta.get("schema_names")
    if isinstance(schemas, list):
        bits.extend(str(name) for name in schemas if name)
    if bits:
        return f"{source} {' '.join(bits)}"
    return source


def answer_from_docs(query: str, docs: list[Document]) -> str:
    """State the service, schema, and policy the question asks for, with a citation."""
    lines: list[str] = []
    for doc in docs:
        fact = _fact_line(query, doc)
        if fact:
            lines.append(f"{fact} {_bracket(citation_for(doc))}")
    if lines:
        return "\n".join(lines)
    if not docs:
        return INSUFFICIENT
    doc = docs[0]
    text = " ".join(doc.page_content.split())
    return f"{text} {_bracket(citation_for(doc))}"


def _bracket(cite: str) -> str:
    if cite.startswith("["):
        return cite
    return f"[{cite}]"


def generate_node(state: ChronoGraphState) -> dict[str, str]:
    answer = answer_from_docs(state["query"], state["retrieved_docs"])
    _emit_text(answer)
    return {"final_answer": answer}


def fallback_node(state: ChronoGraphState) -> dict[str, str]:
    del state
    return {"final_answer": INSUFFICIENT}


def make_generator(use_llm: bool = False):
    if not use_llm:
        return generate_node

    async def generate(state: ChronoGraphState) -> dict[str, str]:
        docs = state["retrieved_docs"]
        fallback = answer_from_docs(state["query"], docs)
        if not docs:
            _emit_text(fallback)
            return {"final_answer": fallback}
        try:
            chain = build_citation_chain(citation_llm())
            pieces: list[str] = []
            async for token in stream_cited_answer(chain, state["query"], docs):
                pieces.append(token)
                _emit(token)
            answer = "".join(pieces).strip() or fallback
        except Exception as exc:
            warn_rule_fallback("LLM generation", exc)
            answer = fallback
            _emit_text(answer)
        return {"final_answer": answer}

    return generate


def citation_llm():
    from src.Agent.llm import agent_chat

    return agent_chat()


def _fact_line(query: str, doc: Document) -> str | None:
    meta = doc.metadata or {}
    blob_parts = [doc.page_content]
    if isinstance(meta.get("policy"), str):
        blob_parts.append(meta["policy"])
    if isinstance(meta.get("service"), str):
        blob_parts.append(meta["service"])
    schemas = meta.get("schema_names")
    if isinstance(schemas, list):
        blob_parts.extend(str(name) for name in schemas if name)
    blob = "\n".join(blob_parts)
    policies = policy_ids_in_text(blob)
    services = service_names_in_text(blob)
    schema_names = schema_names_in_text(blob)
    asked_policies = policy_ids_in_text(query)
    policy = next((name for name in policies if name in asked_policies), None)
    if policy is None and policies and not asked_policies:
        policy = policies[0]
    if asked_policies and policy is None:
        return None
    wants_violation = _VIOLATION.search(query) is not None
    if wants_violation and services and schema_names and policy:
        return f"{services[0]} violates {policy} via schema {schema_names[0]}"
    if wants_violation and services and policy:
        return f"{services[0]} violates {policy}"
    if services and schema_names and policy:
        return f"{services[0]} uses schema {schema_names[0]} under {policy}"
    return None


def _emit_text(text: str) -> None:
    for line in text.splitlines(keepends=True):
        _emit(line)


def _emit(text: str) -> None:
    if not text:
        return
    try:
        from langgraph.config import get_stream_writer

        get_stream_writer()(text)
    except Exception:
        return
