"""Turn document text into temporal graph entities and relationships."""

from __future__ import annotations

import os
import re
import warnings

from src.Retrieval.models import GraphEntity, GraphExtraction, GraphRelation

_POLICY = re.compile(r"\b([A-Z]{2,}-\d{4})\b")
_SCHEMA = re.compile(r"\b([A-Za-z][A-Za-z0-9]*_v\d+)\b")
_SERVICE = re.compile(r"\b([A-Z][a-z0-9]+(?:[A-Z][A-Za-z0-9]+)+)\b")
_BINDING = re.compile(r"\b(pins|pin|governed by|uses policy|bound to|bound by|applies)\b", re.IGNORECASE)
_VIOLATION = re.compile(r"\b(violat\w*|non-compliant|not compliant|breach\w*)\b", re.IGNORECASE)
_QUARTER = re.compile(r"\bQ([1-4])\s+(20\d{2})\b", re.IGNORECASE)
_ISO = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")

_QUARTER_BOUNDS = {
    1: ("01-01", "03-31"),
    2: ("04-01", "06-30"),
    3: ("07-01", "09-30"),
    4: ("10-01", "12-31"),
}

_PROMPT = """Extract a temporal graph from the document text.
Return entities and relationships only.
The kind of an entity is whatever the text names. It is not limited to a fixed list.
Examples of kinds: Microservice, SecurityPolicy, DatabaseSchema, VersionTag, ConfigFile, Team.
Examples of relationship types: GOVERNED_BY, DEPENDS_ON, MODIFIED_IN, SUPERSEDES, ROUTES_TO.
Use a new kind or relationship type when the text calls for one.
Dates must be YYYY-MM-DD.
Q1 is Jan 1-Mar 31, Q2 Apr 1-Jun 30, Q3 Jul 1-Sep 30, Q4 Oct 1-Dec 31.
If the text gives an explicit valid_from / valid_to, use those dates.
"""


def quarter_window(quarter: int, year: int) -> tuple[str, str]:
    start_md, end_md = _QUARTER_BOUNDS[quarter]
    return f"{year}-{start_md}", f"{year}-{end_md}"


def parse_query_window(query: str) -> tuple[str | None, str | None]:
    """Span from the earliest mentioned quarter or bare year to the latest.

    A year inside a policy id, such as CBDT-2025, is not a date range.
    """
    starts: list[str] = []
    ends: list[str] = []
    for match in _QUARTER.finditer(query):
        start, end = quarter_window(int(match.group(1)), int(match.group(2)))
        starts.append(start)
        ends.append(end)
    without_policy_ids = _POLICY.sub(" ", query)
    # "Recommendations 01/2020" is a document number, not a date.
    years = [int(year) for year in re.findall(r"(?<!/)\b(20\d{2})\b", without_policy_ids)]
    if years and not starts:
        starts.append(f"{min(years)}-01-01")
        ends.append(f"{max(years)}-12-31")
    if not starts:
        return None, None
    return min(starts), max(ends)


def policy_ids_in_text(text: str) -> list[str]:
    return list(dict.fromkeys(_POLICY.findall(text)))


def service_names_in_text(text: str) -> list[str]:
    return list(dict.fromkeys(_SERVICE.findall(text)))


def schema_names_in_text(text: str) -> list[str]:
    return list(dict.fromkeys(match.group(1) for match in _SCHEMA.finditer(text)))


def policies_in_scope(
    mentioned: list[str],
    supersedes: list[tuple[str, str]],
    *,
    max_hops: int = 3,
) -> set[str]:
    """Named policies plus older policies reached by SUPERSEDES, up to 3 hops."""
    older_of: dict[str, set[str]] = {}
    for newer, older in supersedes:
        older_of.setdefault(newer, set()).add(older)
    scope = set(mentioned)
    frontier = [(name, 0) for name in mentioned]
    while frontier:
        current, depth = frontier.pop(0)
        if depth >= max_hops:
            continue
        for older in older_of.get(current, ()):
            if older not in scope:
                scope.add(older)
                frontier.append((older, depth + 1))
    return scope


def edge_overlaps_window(
    valid_from: str | None,
    valid_to: str | None,
    window_start: str | None,
    window_end: str | None,
) -> bool:
    """Undated edges do not match a question that names a date range."""
    if not window_start or not window_end:
        return True
    if not valid_from or not valid_to:
        return False
    return valid_from <= window_end and valid_to >= window_start


def line_binds_policy(line: str) -> bool:
    """A table row or an explicit binding verb. A violation sentence is not a binding."""
    if "|" in line:
        return True
    if _VIOLATION.search(line) and not _BINDING.search(line):
        return False
    return _BINDING.search(line) is not None


def fact_keys_from_text(text: str) -> list[str]:
    """Pair a service with a policy or schema only when they appear on the same line."""
    keys: list[str] = []
    lines = text.splitlines() or [text]
    for line in lines:
        services = service_names_in_text(line)
        policies = policy_ids_in_text(line)
        schemas = schema_names_in_text(line)
        for service in services:
            for policy in policies:
                keys.append(f"pair:{service}|{policy}")
            for schema in schemas:
                keys.append(f"pair:{service}|{schema}")
    return list(dict.fromkeys(keys))


def query_tokens(query: str) -> list[str]:
    tokens = {m.group(1).lower() for m in _POLICY.finditer(query)}
    tokens.update(m.group(1).lower() for m in _SCHEMA.finditer(query))
    tokens.update(m.group(1).lower() for m in _SERVICE.finditer(query))
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_-]{3,}", query):
        lowered = word.lower()
        if lowered not in {"between", "across", "which", "their", "with", "from", "that", "this"}:
            tokens.add(lowered)
    return sorted(tokens)


def _add_entity(bucket: dict[tuple[str, str], GraphEntity], label: str, key: str) -> None:
    bucket[(label, key)] = GraphEntity(label=label, key=key)


def extract_graph_rules(text: str) -> GraphExtraction:
    """Deterministic extractor for policy ids, services, and schema names in the text."""
    entities: dict[tuple[str, str], GraphEntity] = {}
    relations: list[GraphRelation] = []

    policies = list(dict.fromkeys(_POLICY.findall(text)))
    services = list(dict.fromkeys(_SERVICE.findall(text)))
    schemas = list(dict.fromkeys(m.group(1) for m in _SCHEMA.finditer(text)))

    for policy in policies:
        _add_entity(entities, "SecurityPolicy", policy)
        _add_entity(entities, "VersionTag", policy)
        relations.append(
            GraphRelation(
                source_key=policy,
                source_label="SecurityPolicy",
                target_key=policy,
                target_label="VersionTag",
                rel_type="MODIFIED_IN",
            )
        )
    for service in services:
        _add_entity(entities, "Microservice", service)
    for schema in schemas:
        _add_entity(entities, "DatabaseSchema", schema)

    # Explicit table-style dates: CBDT-2023 | 2023-01-01 | 2024-06-30
    dated: dict[str, tuple[str, str]] = {}
    for line in text.splitlines():
        found = _POLICY.findall(line)
        dates = _ISO.findall(line)
        if found and len(dates) >= 2:
            valid_from = "-".join(dates[0])
            valid_to = "-".join(dates[1])
            dated[found[0]] = (valid_from, valid_to)

    ordered = sorted(policies, key=lambda p: p.split("-", 1)[1])
    for newer, older in zip(ordered[1:], ordered):
        relations.append(
            GraphRelation(
                source_key=newer,
                source_label="SecurityPolicy",
                target_key=older,
                target_label="SecurityPolicy",
                rel_type="SUPERSEDES",
            )
        )

    for line in text.splitlines():
        line_policies = _POLICY.findall(line)
        line_services = _SERVICE.findall(line)
        line_schemas = [m.group(1) for m in _SCHEMA.finditer(line)]
        window = dated.get(line_policies[0]) if line_policies else None
        if line_policies and line_services and not line_binds_policy(line):
            line_policies = []
        for service in line_services:
            for policy in line_policies:
                span = dated.get(policy) or window
                relations.append(
                    GraphRelation(
                        source_key=service,
                        source_label="Microservice",
                        target_key=policy,
                        target_label="SecurityPolicy",
                        rel_type="GOVERNED_BY",
                        version=policy,
                        valid_from=span[0] if span else None,
                        valid_to=span[1] if span else None,
                    )
                )
            for schema in line_schemas:
                relations.append(
                    GraphRelation(
                        source_key=service,
                        source_label="Microservice",
                        target_key=schema,
                        target_label="DatabaseSchema",
                        rel_type="DEPENDS_ON",
                    )
                )
        if "depends on" in line.lower() and len(line_services) >= 2:
            relations.append(
                GraphRelation(
                    source_key=line_services[0],
                    source_label="Microservice",
                    target_key=line_services[1],
                    target_label="Microservice",
                    rel_type="DEPENDS_ON",
                )
            )

    for policy, span in dated.items():
        entity = entities.get(("SecurityPolicy", policy))
        if entity is not None:
            entity.valid_from, entity.valid_to = span

    return GraphExtraction(entities=list(entities.values()), relations=_dedupe_relations(relations))


def stamp_policy_windows(extraction: GraphExtraction) -> GraphExtraction:
    """Copy policy validity windows onto GOVERNED_BY edges that have no dates yet."""
    windows = {
        entity.key: (entity.valid_from, entity.valid_to)
        for entity in extraction.entities
        if entity.label == "SecurityPolicy" and entity.valid_from and entity.valid_to
    }
    stamped: list[GraphRelation] = []
    for relation in extraction.relations:
        if (
            relation.rel_type == "GOVERNED_BY"
            and relation.valid_from is None
            and relation.target_key in windows
        ):
            valid_from, valid_to = windows[relation.target_key]
            relation = relation.model_copy(update={"valid_from": valid_from, "valid_to": valid_to})
        stamped.append(relation)
    return GraphExtraction(entities=extraction.entities, relations=stamped)


def _dedupe_relations(relations: list[GraphRelation]) -> list[GraphRelation]:
    seen: set[tuple] = set()
    out: list[GraphRelation] = []
    for relation in relations:
        ident = (
            relation.rel_type,
            relation.source_key,
            relation.target_key,
            relation.valid_from,
            relation.valid_to,
        )
        if ident in seen:
            continue
        seen.add(ident)
        out.append(relation)
    return out


_MAX_ENTITIES_PER_WINDOW = 15
_MAX_RELATIONS_PER_WINDOW = 10
_JSON_SHAPE = (
    "\nReturn one JSON object and nothing else, shaped as "
    '{"entities": [{"label": "...", "key": "...", "valid_from": null, "valid_to": null}], '
    '"relations": [{"source_key": "...", "source_label": "...", "target_key": "...", '
    '"target_label": "...", "rel_type": "...", "version": null, "valid_from": null, "valid_to": null}]}. '
    f"List each entity once. At most {_MAX_ENTITIES_PER_WINDOW} entities and "
    f"{_MAX_RELATIONS_PER_WINDOW} relations."
)


def text_windows(text: str, *, max_chars: int = 6000, window: int = 1500) -> list[str]:
    """Split the first max_chars of text into windows that end on a sentence or line break."""
    body = text[:max_chars]
    windows: list[str] = []
    start = 0
    while start < len(body):
        stop = min(start + window, len(body))
        if stop < len(body):
            cut = max(body.rfind("\n", start, stop), body.rfind(". ", start, stop))
            if cut > start + window // 2:
                stop = cut + 1
        piece = body[start:stop].strip()
        if piece:
            windows.append(piece)
        start = stop
    return windows


_DATE_FORMATS = (
    "%Y-%m-%d", "%Y/%m/%d", "%d %B %Y", "%d %b %Y", "%B %d, %Y", "%b %d, %Y",
    "%d/%m/%Y", "%d.%m.%Y", "%B %Y", "%b %Y", "%Y-%m", "%Y",
)


def iso_date(value: object) -> str | None:
    """Turn a date the model wrote ("18 June 2021", "Q1 2023", "2021-06") into YYYY-MM-DD.

    Neo4j's date() accepts only ISO dates, so anything that cannot be read is dropped.
    """
    from datetime import datetime

    if value is None:
        return None
    text = " ".join(str(value).replace(",", ", ").split()).strip().rstrip(".")
    if not text or text.lower() in {"null", "none", "n/a", "unknown"}:
        return None
    quarter = _QUARTER.search(text)
    if quarter:
        return f"{quarter.group(2)}-{_QUARTER_BOUNDS[int(quarter.group(1))][0]}"
    text = text.replace(" ,", ",").replace(",  ", ", ")
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return None


def sanitize_extraction(payload: object) -> GraphExtraction:
    """Keep valid, unique entities and relations from a model reply; drop the rest.

    Small models can repeat the same items until they run out of tokens, which leaves
    a half-written last item. Invalid items are skipped instead of failing the reply.
    """
    if not isinstance(payload, dict):
        return GraphExtraction()
    entities: list[GraphEntity] = []
    seen_entities: set[tuple[str, str]] = set()
    for item in payload.get("entities") or []:
        if len(entities) >= _MAX_ENTITIES_PER_WINDOW:
            break
        if not isinstance(item, dict):
            continue
        item = {**item, "valid_from": iso_date(item.get("valid_from")), "valid_to": iso_date(item.get("valid_to"))}
        try:
            entity = GraphEntity.model_validate(item)
        except Exception:
            continue
        ident = (entity.label.lower(), entity.key.lower())
        if ident in seen_entities:
            continue
        seen_entities.add(ident)
        entities.append(entity)
    relations: list[GraphRelation] = []
    seen_relations: set[tuple[str, str, str]] = set()
    for item in payload.get("relations") or []:
        if len(relations) >= _MAX_RELATIONS_PER_WINDOW:
            break
        if not isinstance(item, dict):
            continue
        item = {**item, "valid_from": iso_date(item.get("valid_from")), "valid_to": iso_date(item.get("valid_to"))}
        try:
            relation = GraphRelation.model_validate(item)
        except Exception:
            continue
        ident = (relation.rel_type.lower(), relation.source_key.lower(), relation.target_key.lower())
        if ident in seen_relations:
            continue
        seen_relations.add(ident)
        relations.append(relation)
    return GraphExtraction(entities=entities, relations=relations)


def _parse_reply(content: object) -> object:
    import json

    text = content if isinstance(content, str) else str(content or "")
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        text = text[text.find("{"):]
    try:
        return json.loads(text)
    except ValueError:
        first, last = text.find("{"), text.rfind("}")
        if first >= 0 and last > first:
            try:
                return json.loads(text[first:last + 1])
            except ValueError:
                return None
        return None


def extract_graph_llm(text: str, *, model: str | None = None, llm: object | None = None) -> GraphExtraction:
    """Extract a graph window by window with a capped, de-duplicated JSON reply per window.

    Raises RuntimeError when no window produced a usable reply, so extract_graph
    falls back to the rule extractor as before.
    """
    from langchain_core.messages import HumanMessage, SystemMessage

    if llm is None:
        from langchain_ollama import ChatOllama

        llm = ChatOllama(
            model=model or os.getenv("GRAPH_LLM", "llama3.2:3b"),
            temperature=0,
            format="json",
            num_predict=int(os.getenv("GRAPH_MAX_TOKENS", "1024")),
            num_ctx=int(os.getenv("GRAPH_NUM_CTX", "4096")),
            repeat_penalty=float(os.getenv("GRAPH_REPEAT_PENALTY", "1.15")),
        )
    max_chars = int(os.getenv("GRAPH_MAX_CHARS", "6000"))
    combined = GraphExtraction()
    usable = 0
    for piece in text_windows(text, max_chars=max_chars):
        try:
            reply = llm.invoke([SystemMessage(content=_PROMPT + _JSON_SHAPE), HumanMessage(content=piece)])
        except Exception as exc:
            warnings.warn(f"LLM window failed ({type(exc).__name__}: {exc}).", RuntimeWarning, stacklevel=2)
            continue
        payload = _parse_reply(getattr(reply, "content", reply))
        if payload is None:
            continue
        usable += 1
        combined = combined.merge(sanitize_extraction(payload))
    if usable == 0:
        raise RuntimeError("no window returned usable JSON")
    return combined


def extract_graph(text: str, *, model: str | None = None, use_llm: bool = True) -> GraphExtraction:
    """Prefer the local LLM. Fall back to the rule extractor if it fails."""
    if use_llm:
        try:
            extracted = extract_graph_llm(text, model=model)
            if extracted.entities or extracted.relations:
                return extracted.merge(extract_graph_rules(text))
        except Exception as exc:
            warnings.warn(
                f"LLM graph extraction failed ({type(exc).__name__}: {exc}). Using rules.",
                RuntimeWarning,
                stacklevel=2,
            )
    return extract_graph_rules(text)

