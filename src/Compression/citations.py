"""Inline citation anchors: source, version, page, and line."""

from __future__ import annotations

from langchain_core.documents import Document


def citation_anchor(doc: Document) -> str:
    """Strict anchor, for example `[neo4j, Page 4, Line 13, version v2.1]`."""
    meta = doc.metadata or {}
    source = str(meta.get("file") or meta.get("doc_id") or meta.get("source") or "document")
    parts = [source]
    page = meta.get("page")
    if page is not None:
        parts.append(f"Page {page}")
    line = meta.get("line_number")
    if line is not None:
        parts.append(f"Line {line}")
    version = _version(meta)
    parts.append(version if version.lower().startswith("version ") else f"version {version}")
    bbox = meta.get("bbox")
    if isinstance(bbox, list) and len(bbox) == 4:
        coords = ",".join(str(int(float(value))) for value in bbox)
        parts.append(f"bbox {coords}")
    return "[" + ", ".join(parts) + "]"


def _version(meta: dict) -> str:
    value = meta.get("version")
    if isinstance(value, str) and value.strip():
        return value.strip()
    dated = meta.get("timestamp")
    if isinstance(dated, str) and dated.strip() and dated.strip().lower() != "unversioned":
        return f"dated {dated.strip()}"
    return "unversioned"
