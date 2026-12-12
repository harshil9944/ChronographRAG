"""Build grounded multi-hop question / answer / context triples from a corpus."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace

from langchain_core.documents import Document

from src.Ingestion.chunker import split_sentences
from src.Retrieval.extract import (
    policy_ids_in_text,
    schema_names_in_text,
    service_names_in_text,
)

SYNTHETIC_SIZE = 50

_QUARTER = re.compile(r"\bQ[1-4]\s+20\d{2}\b", re.IGNORECASE)
_ISO = re.compile(r"\b20\d{2}-\d{2}-\d{2}\b")
_VIOLATION = re.compile(r"\b(?:violat\w*|non-compliant|breach\w*)\b", re.IGNORECASE)


@dataclass(frozen=True)
class EvalTriplet:
    """One Ragas row. ``reference_contexts`` are the passages the question was built from."""

    question: str
    reference: str
    reference_contexts: tuple[str, ...]
    response: str | None = None
    retrieved_contexts: tuple[str, ...] | None = None


@dataclass(frozen=True)
class _Passage:
    text: str
    policies: tuple[str, ...]
    services: tuple[str, ...]
    schemas: tuple[str, ...]


def generate_triplets(
    documents: list[Document],
    *,
    count: int = SYNTHETIC_SIZE,
) -> list[EvalTriplet]:
    """Return ``count`` triples whose entities all appear in the linked passages.

    A triple is multi-hop: two or three passages that share a policy, a service,
    or a schema. The question names those passages, and the reference uses only
    entities that appear in them.
    """
    passages = _passages(documents)
    found: list[EvalTriplet] = []
    seen_contexts: set[tuple[str, ...]] = set()
    seen_questions: set[str] = set()
    for group in _linked_groups(passages):
        triplet = _triplet_for(group)
        if triplet is None or triplet.reference_contexts in seen_contexts:
            continue
        question = triplet.question
        if question in seen_questions:
            question = _unique_question(question, triplet.reference_contexts, seen_questions)
            if question is None:
                continue
            triplet = replace(triplet, question=question)
        seen_contexts.add(triplet.reference_contexts)
        seen_questions.add(triplet.question)
        found.append(triplet)
        if len(found) == count:
            return found
    raise ValueError(
        f"Corpus supports {len(found)} grounded triples; {count} were requested."
    )


def triplet_is_grounded(triplet: EvalTriplet) -> bool:
    """Every named entity and date in the question and reference is in the contexts."""
    blob = "\n".join(triplet.reference_contexts)
    if len(triplet.reference_contexts) < 2:
        return False
    for text in (triplet.question, triplet.reference):
        for name in (
            *policy_ids_in_text(text),
            *service_names_in_text(text),
            *schema_names_in_text(text),
        ):
            if name not in blob:
                return False
        for match in (*_QUARTER.findall(text), *_ISO.findall(text)):
            if match.lower() not in blob.lower():
                return False
    if _VIOLATION.search(triplet.question) or _VIOLATION.search(triplet.reference):
        if _VIOLATION.search(blob) is None:
            return False
    return True


def _passages(documents: list[Document]) -> list[_Passage]:
    passages: list[_Passage] = []
    seen: set[str] = set()
    for document in documents:
        for raw in _chunks(document.page_content):
            key = " ".join(raw.split())
            if not key or key in seen:
                continue
            policies = tuple(policy_ids_in_text(key))
            services = tuple(service_names_in_text(key))
            schemas = tuple(schema_names_in_text(key))
            if not policies and not services and not schemas:
                continue
            seen.add(key)
            passages.append(_Passage(key, policies, services, schemas))
    return passages


def _chunks(text: str) -> list[str]:
    lines = text.splitlines()
    if any(line.strip().startswith("|") for line in lines):
        chunks: list[str] = []
        for line in lines:
            stripped = line.strip()
            if not stripped.startswith("|"):
                chunks.extend(split_sentences(stripped))
                continue
            cells = [cell.strip() for cell in stripped.strip("|").split("|")]
            if not cells or all(not cell or set(cell) <= set("-: ") for cell in cells):
                continue
            if cells[0].lower() in {"service", "version", "schema"}:
                continue
            chunks.append(" | ".join(cell for cell in cells if cell))
        return chunks
    return split_sentences(text)


def _linked_groups(passages: list[_Passage]) -> list[tuple[_Passage, ...]]:
    groups: list[tuple[_Passage, ...]] = []
    count = len(passages)
    for left in range(count):
        for right in range(left + 1, count):
            if _shares(passages[left], passages[right]):
                groups.append((passages[left], passages[right]))
    for left in range(count):
        for middle in range(left + 1, count):
            if not _shares(passages[left], passages[middle]):
                continue
            for right in range(middle + 1, count):
                if _shares(passages[right], passages[left]) or _shares(passages[right], passages[middle]):
                    groups.append((passages[left], passages[middle], passages[right]))
    groups.sort(key=lambda group: 0 if _VIOLATION.search("\n".join(p.text for p in group)) else 1)
    return groups


def _shares(left: _Passage, right: _Passage) -> bool:
    return bool(
        set(left.policies) & set(right.policies)
        or set(left.services) & set(right.services)
        or set(left.schemas) & set(right.schemas)
    )


def _triplet_for(group: tuple[_Passage, ...]) -> EvalTriplet | None:
    anchors = _anchors(group)
    if len(set(anchors)) < 2:
        return None
    blob = "\n".join(passage.text for passage in group)
    reference = _reference(group, blob)
    if not reference:
        return None
    window = _window_for(group, anchors)
    return EvalTriplet(
        question=_question(anchors, group, blob, window),
        reference=reference,
        reference_contexts=tuple(passage.text for passage in group),
    )


def _question(anchors: list[str], group: tuple[_Passage, ...], blob: str, window: str) -> str:
    policies = tuple(dict.fromkeys(name for passage in group for name in passage.policies))
    if _VIOLATION.search(blob) and policies:
        if len(anchors) == 2:
            named = f"{anchors[0]} and {anchors[1]}"
        else:
            named = f"{anchors[0]}, {anchors[1]}, and {anchors[2]}"
        return f"Which records show that {named} violate {policies[0]}{window}?"
    if len(anchors) == 2:
        return f"How does {anchors[0]} relate to {anchors[1]}{window}?"
    return f"How do {anchors[0]}, {anchors[1]}, and {anchors[2]} connect{window}?"


def _reference(group: tuple[_Passage, ...], blob: str) -> str:
    policies = tuple(dict.fromkeys(name for passage in group for name in passage.policies))
    services = tuple(dict.fromkeys(name for passage in group for name in passage.services))
    schemas = tuple(dict.fromkeys(name for passage in group for name in passage.schemas))
    violates = _VIOLATION.search(blob) is not None
    if violates and services and policies and schemas:
        return f"{services[0]} violates {policies[0]} via schema {schemas[0]}."
    if violates and services and policies:
        return f"{services[0]} violates {policies[0]}."
    if services and policies and schemas:
        return f"{services[0]} is bound to {policies[0]} through schema {schemas[0]}."
    if services and policies:
        return f"{services[0]} is bound to {policies[0]}."
    if schemas and policies:
        return f"{schemas[0]} is covered by {policies[0]}."
    if services and schemas:
        return f"{services[0]} uses schema {schemas[0]}."
    if len(services) >= 2:
        return f"{services[0]} depends on {services[1]}."
    return ""


def _window_for(group: tuple[_Passage, ...], anchors: list[str]) -> str:
    """Use a date window only when one passage states that window and names every anchor."""
    for passage in group:
        if not all(anchor in passage.text for anchor in anchors):
            continue
        phrase = _window_phrase(passage.text)
        if phrase:
            return phrase
    return ""


def _anchors(group: tuple[_Passage, ...]) -> list[str]:
    """One entity from each passage that the other passages do not already name."""
    anchors: list[str] = []
    for index, passage in enumerate(group):
        others = {
            name
            for other_index, other in enumerate(group)
            if other_index != index
            for name in _names(other)
        }
        unique = [name for name in _names(passage) if name not in others]
        chosen = unique[0] if unique else (_names(passage)[0] if _names(passage) else "")
        if chosen:
            anchors.append(chosen)
    return list(dict.fromkeys(anchors))


def _names(passage: _Passage) -> list[str]:
    return [*passage.services, *passage.schemas, *passage.policies]


def _unique_question(question: str, contexts: tuple[str, ...], seen: set[str]) -> str | None:
    """Add a word that this passage set contains so two different sets do not share a question."""
    blob = "\n".join(contexts)
    for token in re.findall(r"[A-Za-z][A-Za-z0-9-]{3,}", blob):
        if token.lower() in question.lower():
            continue
        if _ISO.fullmatch(token) or _QUARTER.fullmatch(token):
            continue
        candidate = question[:-1] + f" when the notes mention {token}?"
        if candidate not in seen and token in blob:
            return candidate
    return None


def _window_phrase(text: str) -> str:
    quarters = list(dict.fromkeys(match.group(0) for match in _QUARTER.finditer(text)))
    if len(quarters) >= 2:
        ordered = sorted(quarters, key=_quarter_key)
        return f" between {ordered[0]} and {ordered[-1]}"
    dates = list(dict.fromkeys(match.group(0) for match in _ISO.finditer(text)))
    if len(dates) >= 2:
        ordered = sorted(dates)
        return f" between {ordered[0]} and {ordered[-1]}"
    return ""


def _quarter_key(phrase: str) -> tuple[int, int]:
    quarter, year = phrase.split()
    return int(year), int(quarter[1])
