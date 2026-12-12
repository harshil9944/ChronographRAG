"""Split one question into 2–4 retrieval sub-queries."""

from __future__ import annotations

import os
import re
from typing import Any

from pydantic import BaseModel, Field

from src.Agent.state import ChronoGraphState, warn_rule_fallback
from src.Retrieval.extract import (
    parse_query_window,
    policy_ids_in_text,
    schema_names_in_text,
    service_names_in_text,
)
from src.Retrieval.versions import parse_version_cues

# A sentence ends at . ? ! followed by a space or the end, so "version 1.0",
# "Article 46(1)" and "01/2020" stay whole. Common abbreviations do not end a sentence.
_SENTENCE_END = re.compile(r"(?<=[.?!])\s+")
_ABBREVIATIONS = re.compile(r"\b(?:e\.g|i\.e|etc|vs|cf|no|art|para|p)\.(?=\s)", re.IGNORECASE)
_KEEP = "\u2219"
_VERSION_MENTION = re.compile(r"\b(?:version|v)\s*\d+(?:\.\d+)*|\(\d+\.\d+\)", re.IGNORECASE)
_ENTITY_WORDS = re.compile(r"\b(?:microservices?|services?|schemas?)\b", re.IGNORECASE)
_STOPWORDS = frozenset(
    """
    a an the of for and or to in on at by with from into about as is are was were be been
    do does did can could may might must shall should will would what which who whom whose
    when where why how that this these those it its there their they them than then
    say says said according under between version versions
    """.split()
)

_WHICH_AND = re.compile(
    r"^which\s+(.+?)\s+and\s+(.+?)\s+(violate\w*|breach\w*)\s+(.+)$",
    re.IGNORECASE,
)

_DECOMPOSE_SYSTEM = """Split the user question into 2 to 4 retrieval sub-queries.
Each sub-query must stand alone and keep the question's own key terms.
Keep every document version, date or time window the question names. When the question
compares two versions or dates, write one sub-query for each version.
Keep any named entity the question uses, such as a policy id, service, schema, article or step.
Do not add entities, versions or dates the question does not mention.
"""


class SubQueryPlan(BaseModel):
    sub_queries: list[str] = Field(
        description="Two to four standalone retrieval queries.",
        min_length=2,
        max_length=4,
    )


def deterministic_sub_queries(query: str) -> list[str]:
    """Rule split used when no LLM is called. Always returns 2–4 items."""
    text = " ".join(query.split()).strip()
    if not text:
        return [
            "security policy changes in the requested time window",
            "microservice and schema that violate the named policy",
        ]
    sentences = _sentences(text)
    pieces: list[str] = []
    for sentence in sentences:
        pieces.extend(_expand_which(sentence))
    if not pieces:
        pieces = [text]
    cues = parse_version_cues(text)
    if cues.comparison and len(cues.versions) >= 2:
        # One sub-query per version, so each release is searched for on its own.
        core = key_terms(_VERSION_MENTION.sub(" ", text))
        pieces.extend(f"{core} version {version}" for version in cues.versions)
    if len(pieces) < 2:
        pieces.append(_follow_up(text))
    unique: list[str] = []
    seen: set[str] = set()
    for piece in pieces:
        key = piece.lower()
        if key in seen:
            continue
        seen.add(key)
        unique.append(piece)
    if len(unique) < 2:
        unique.append(_follow_up(text) + " bindings")
    return unique[:4]


def plan_sub_queries(query: str, *, use_llm: bool = False) -> list[str]:
    if use_llm:
        try:
            planned = _clamp(_llm_sub_queries(query))
            if len(planned) >= 2:
                return planned
        except Exception as exc:
            warn_rule_fallback("LLM query decomposition", exc)
    return deterministic_sub_queries(query)


def decompose_node(state: ChronoGraphState, *, use_llm: bool = False) -> dict[str, list[str]]:
    return {"sub_queries": plan_sub_queries(state["query"], use_llm=use_llm)}


def make_decomposer(use_llm: bool = False):
    def decompose(state: ChronoGraphState) -> dict[str, list[str]]:
        return decompose_node(state, use_llm=use_llm)

    return decompose


def _expand_which(sentence: str) -> list[str]:
    match = _WHICH_AND.match(sentence.strip())
    if not match:
        return [sentence.strip()]
    left, right, verb, target = (
        match.group(1).strip(),
        match.group(2).strip(),
        match.group(3).strip(),
        match.group(4).strip(),
    )
    return [
        f"Which {_noun_verb(left, verb)} {target}",
        f"Which {_noun_verb(right, verb)} {target}",
    ]


def _noun_verb(noun: str, verb: str) -> str:
    return f"{noun} {_agree_verb(noun, verb)}"


def _is_plural(noun: str) -> bool:
    word = noun.split()[-1]
    return word.endswith("s") and not word.endswith("ss")


def _base_verb(verb: str) -> str:
    lower = verb.lower()
    if lower.endswith("es") and lower[:-2].endswith(("ch", "sh", "x", "z", "s")):
        return verb[:-2]
    if lower.endswith("s") and not lower.endswith("ss") and len(verb) > 2:
        return verb[:-1]
    return verb


def _singular_verb(base: str) -> str:
    lower = base.lower()
    if lower.endswith(("ch", "sh", "x", "z", "s")):
        return base + "es"
    if len(base) > 1 and lower.endswith("y") and lower[-2] not in "aeiou":
        return base[:-1] + "ies"
    return base + "s"


def _agree_verb(noun: str, verb: str) -> str:
    base = _base_verb(verb)
    if _is_plural(noun):
        return base
    return _singular_verb(base)


def _sentences(text: str) -> list[str]:
    protected = _ABBREVIATIONS.sub(lambda m: m.group(0).replace(".", _KEEP), text)
    parts = [part.replace(_KEEP, ".").strip(" ?.!") for part in _SENTENCE_END.split(protected)]
    return [part for part in parts if part]


def key_terms(text: str) -> str:
    """The question's content words, plus any version number or date, as a keyword query."""
    tokens = re.findall(r"\d+(?:[./]\d+)*|[A-Za-z][A-Za-z0-9\-]*", text)
    kept = [t for t in tokens if t.lower() not in _STOPWORDS]
    return " ".join(dict.fromkeys(kept))


def _mentions_entities(query: str) -> bool:
    return bool(
        policy_ids_in_text(query)
        or service_names_in_text(query)
        or schema_names_in_text(query)
        or _ENTITY_WORDS.search(query)
    )


def _follow_up(query: str) -> str:
    if not _mentions_entities(query):
        # No policy, service or schema to bind: search the question's key terms instead.
        return key_terms(query)
    policies = policy_ids_in_text(query)
    policy = policies[0] if policies else "the policy named in the question"
    start, end = parse_query_window(query)
    window = f" from {start} to {end}" if start and end else ""
    return f"Microservice and schema bindings for {policy}{window}"


def _clamp(queries: list[str]) -> list[str]:
    cleaned: list[str] = []
    seen: set[str] = set()
    for item in queries:
        text = " ".join(str(item).split()).strip()
        if not text:
            continue
        key = text.lower()
        if key in seen:
            continue
        seen.add(key)
        cleaned.append(text)
    return cleaned[:4]


def _llm_sub_queries(query: str) -> list[str]:
    from langchain_core.messages import HumanMessage, SystemMessage

    from src.Agent.llm import agent_chat

    llm = agent_chat()
    structured = llm.with_structured_output(SubQueryPlan)
    result = structured.invoke(
        [
            SystemMessage(content=_DECOMPOSE_SYSTEM),
            HumanMessage(content=query),
        ]
    )
    return _plan_queries(result)


def _plan_queries(result: Any) -> list[str]:
    if isinstance(result, SubQueryPlan):
        return list(result.sub_queries)
    return list(SubQueryPlan.model_validate(result).sub_queries)
