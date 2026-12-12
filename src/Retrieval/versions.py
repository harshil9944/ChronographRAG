"""Document versions as a temporal map, and version cues in questions.

Two releases of the same document share most of their text, so dense retrieval
cannot tell them apart. This module gives every ingested PDF an identity in time:

* ``DocumentVersion``: version label, adoption date, validity window, and which
  release it supersedes. Read from the document itself (cover page and version
  history), stored in Neo4j as (:Document)-[:SUPERSEDES]->(:Document).
* ``parse_version_cues``: what a question says about time ("version 1.0",
  "(2.0)", "November 2020", "18 June 2021", "final", "consultation draft").
* ``resolve_targets``: which documents those cues point to.
"""

from __future__ import annotations

import calendar
import hashlib
import re
from dataclasses import dataclass, field, replace
from pathlib import Path

from src.Retrieval.extract import iso_date

_VERSION_LABEL = re.compile(r"\bversion\s+(\d+(?:\.\d+){0,2})\b", re.IGNORECASE)
_ADOPTED_ON = re.compile(r"\badopted\s+on\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", re.IGNORECASE)
_HISTORY_ROW = re.compile(r"\bversion\s+(\d+(?:\.\d+){0,2})\s+(\d{1,2}\s+[A-Za-z]+\s+\d{4})", re.IGNORECASE)
_DRAFT = re.compile(r"\bversion\s+for\s+public\s+consultations?\b|\bconsultation\s+draft\b|\bdraft\s+version\b", re.IGNORECASE)

_Q_VERSION = re.compile(r"\b(?:version|v)\s*(\d+(?:\.\d+){0,2})\b", re.IGNORECASE)
_Q_PAREN_VERSION = re.compile(r"\((\d+\.\d+)\)")
_MONTHS = "|".join(calendar.month_name[1:])
_Q_DAY = re.compile(rf"\b(\d{{1,2}})\s+({_MONTHS})\s+(\d{{4}})\b", re.IGNORECASE)
_Q_MONTH = re.compile(rf"\b({_MONTHS})\s+(\d{{4}})\b", re.IGNORECASE)
_Q_YEAR = re.compile(r"(?<![/\-\d])\b(19\d{2}|20\d{2})\b(?![/\-]\d)")
_Q_LATEST = re.compile(r"\b(?:final|latest|current|newest|most\s+recent|updated|revised)\b", re.IGNORECASE)
_Q_EARLIEST = re.compile(
    r"\b(?:draft|consultation|original|initial|first\s+version|earlier|earliest|previous|older|oldest)\b",
    re.IGNORECASE,
)
_Q_COMPARE = re.compile(
    r"\b(?:chang\w*|differ\w*|compar\w*|evolv\w*|versus|vs\.?)\b|\bbetween\b.+\band\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class DocumentVersion:
    doc_id: str
    file: str
    series: str
    version: str | None = None
    adopted: str | None = None
    status: str | None = None
    valid_from: str | None = None
    valid_to: str | None = None
    supersedes: str | None = None

    def label(self) -> str:
        bits = [f"version {self.version}" if self.version else self.file]
        if self.adopted:
            bits.append(f"adopted {self.adopted}")
        if self.status:
            bits.append(self.status)
        return ", ".join(bits)


@dataclass(frozen=True)
class VersionCues:
    versions: tuple[str, ...] = ()
    windows: tuple[tuple[str, str], ...] = ()
    latest: bool = False
    earliest: bool = False
    comparison: bool = False

    def any(self) -> bool:
        return bool(self.versions or self.windows or self.latest or self.earliest)


def _norm_version(value: str) -> str:
    parts = value.split(".")
    while len(parts) > 1 and parts[-1] == "0":
        parts.pop()
    return ".".join(parts)


def doc_id_for(path: Path) -> str:
    """Same identity the layout parser gives a PDF: a hash of its bytes."""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:16]


# ---------------------------------------------------------------- documents


def describe_document(front_text: str, *, file: str, doc_id: str, pdf_date: str | None = None) -> DocumentVersion:
    """Version identity from a document's first pages.

    Looks for "Version 2.0", "Adopted on 18 June 2021" and draft wording such as
    "version for public consultations". Falls back to the PDF's own date.
    """
    head = " ".join(front_text.split())[:4000]
    version = _VERSION_LABEL.search(head)
    adopted = _ADOPTED_ON.search(head)
    return DocumentVersion(
        doc_id=doc_id,
        file=file,
        series=_series_key(head),
        version=version.group(1) if version else None,
        adopted=iso_date(adopted.group(1)) if adopted else iso_date(pdf_date),
        status="consultation draft" if _DRAFT.search(head[:1500]) else None,
    )


def _series_key(head: str) -> str:
    words = re.findall(r"[a-z]{4,}", head.lower()[:600])
    stop = {"adopted", "version", "public", "consultation", "consultations", "draft", "final"}
    return " ".join(w for w in words if w not in stop)[:200]


def _same_series(left: str, right: str) -> bool:
    a, b = set(left.split()), set(right.split())
    return bool(a and b) and len(a & b) / len(a | b) >= 0.5


def link_versions(docs: list[DocumentVersion], front_texts: dict[str, str] | None = None) -> list[DocumentVersion]:
    """Group releases of the same document, fill missing labels, set validity windows.

    A release without its own version number takes it from another release's
    version history ("Version 1.0 10 November 2020") when the dates match.
    Each release is valid from its adoption date until the next one's.
    """
    front_texts = front_texts or {}
    history: dict[str, str] = {}
    for text in front_texts.values():
        for label, day in _HISTORY_ROW.findall(" ".join(text.split())[:6000]):
            iso = iso_date(day)
            if iso:
                history[iso] = label

    groups: list[list[DocumentVersion]] = []
    for doc in docs:
        for group in groups:
            if _same_series(group[0].series, doc.series):
                group.append(doc)
                break
        else:
            groups.append([doc])

    linked: list[DocumentVersion] = []
    for group in groups:
        series = group[0].series
        filled = [
            replace(d, series=series, version=d.version or (history.get(d.adopted) if d.adopted else None))
            for d in group
        ]
        filled.sort(key=lambda d: (d.adopted or "9999-12-31", d.version or ""))
        for index, doc in enumerate(filled):
            newer = filled[index + 1] if index + 1 < len(filled) else None
            older = filled[index - 1] if index > 0 else None
            linked.append(
                replace(
                    doc,
                    valid_from=doc.adopted,
                    valid_to=newer.adopted if newer else None,
                    supersedes=older.doc_id if older else None,
                )
            )
    return linked


def describe_pdfs(paths: list[Path], *, pages: int = 3) -> list[DocumentVersion]:
    """Read the first pages of each PDF and return linked versions."""
    import pymupdf

    docs: list[DocumentVersion] = []
    fronts: dict[str, str] = {}
    for path in paths:
        pdf = pymupdf.open(path)
        text = "\n".join(pdf[i].get_text() for i in range(min(pages, pdf.page_count)))
        meta = pdf.metadata or {}
        raw = str(meta.get("modDate") or meta.get("creationDate") or "")
        found = re.search(r"(\d{4})(\d{2})(\d{2})", raw)
        pdf_date = f"{found.group(1)}-{found.group(2)}-{found.group(3)}" if found else None
        doc_id = doc_id_for(path)
        fronts[doc_id] = text
        docs.append(describe_document(text, file=Path(path).name, doc_id=doc_id, pdf_date=pdf_date))
    return link_versions(docs, fronts)


# ---------------------------------------------------------------- questions


def parse_version_cues(query: str) -> VersionCues:
    """What the question says about versions and time.

    Document numbers such as "Recommendations 01/2020" are not dates.
    """
    versions = [_norm_version(v) for v in _Q_VERSION.findall(query)]
    versions += [_norm_version(v) for v in _Q_PAREN_VERSION.findall(query)]
    windows: list[tuple[str, str]] = []
    spent: list[tuple[int, int]] = []
    for match in _Q_DAY.finditer(query):
        iso = iso_date(match.group(0))
        if iso:
            windows.append((iso, iso))
            spent.append(match.span())
    for match in _Q_MONTH.finditer(query):
        if any(a <= match.start() < b for a, b in spent):
            continue
        first = iso_date(match.group(0))
        if first:
            year, month = int(first[:4]), int(first[5:7])
            last = calendar.monthrange(year, month)[1]
            windows.append((first, f"{year:04d}-{month:02d}-{last:02d}"))
            spent.append(match.span())
    for match in _Q_YEAR.finditer(query):
        if any(a <= match.start() < b for a, b in spent):
            continue
        windows.append((f"{match.group(1)}-01-01", f"{match.group(1)}-12-31"))
    return VersionCues(
        versions=tuple(dict.fromkeys(versions)),
        windows=tuple(dict.fromkeys(windows)),
        latest=bool(_Q_LATEST.search(query)),
        earliest=bool(_Q_EARLIEST.search(query)),
        comparison=bool(_Q_COMPARE.search(query)),
    )


def resolve_targets(cues: VersionCues, registry: list[DocumentVersion]) -> list[DocumentVersion]:
    """Documents the question points to, oldest first. Empty means no preference.

    An explicit version number wins; then dates (a release adopted in, or valid
    during, the named period); then "final"/"draft" wording. A comparison question
    with fewer than two matches gets every release of the series.
    """
    if not registry or not cues.any() and not cues.comparison:
        return []
    matched: dict[str, DocumentVersion] = {}
    for doc in registry:
        if doc.version and _norm_version(doc.version) in cues.versions:
            matched[doc.doc_id] = doc
    for start, end in cues.windows:
        adopted_in = [d for d in registry if d.adopted and start <= d.adopted <= end]
        hits = adopted_in or [
            d for d in registry
            if d.valid_from and d.valid_from <= end and (d.valid_to is None or d.valid_to > start)
        ]
        if len(hits) < len(registry) or cues.comparison:
            for doc in hits:
                matched.setdefault(doc.doc_id, doc)
    if not matched and not cues.comparison and cues.latest != cues.earliest:
        # "final"/"draft" only mean something among releases of the same document.
        series: dict[str, list[DocumentVersion]] = {}
        for doc in registry:
            series.setdefault(doc.series, []).append(doc)
        for releases in series.values():
            if len(releases) < 2:
                continue
            ordered = sorted(releases, key=lambda d: d.adopted or "9999-12-31")
            pick = ordered[-1] if cues.latest else ordered[0]
            matched[pick.doc_id] = pick
    if cues.comparison and len(matched) < 2:
        counts: dict[str, int] = {}
        for doc in registry:
            counts[doc.series] = counts.get(doc.series, 0) + 1
        series = {d.series for d in matched.values()} or {name for name, n in counts.items() if n >= 2}
        for doc in registry:
            if doc.series in series:
                matched.setdefault(doc.doc_id, doc)
    targets = sorted(matched.values(), key=lambda d: d.adopted or "9999-12-31")
    if not cues.comparison and len(targets) == len(registry):
        return []
    return targets


def version_facts(registry: list[DocumentVersion]) -> list[str]:
    """One plain sentence per release, for the graph branch."""
    by_id = {d.doc_id: d for d in registry}
    facts: list[str] = []
    for doc in registry:
        text = f"{doc.file} is {doc.label()}"
        if doc.valid_from:
            text += f", current from {doc.valid_from}"
            text += f" until {doc.valid_to}" if doc.valid_to else " (latest release)"
        if doc.supersedes and doc.supersedes in by_id:
            older = by_id[doc.supersedes]
            text += f"; it supersedes {older.file} ({older.label()})"
        facts.append(text + ".")
    return facts
