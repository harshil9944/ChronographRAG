"""Reciprocal Rank Fusion for independent ranked lists.

score(d) = sum over methods of 1 / (k + rank(d))
k defaults to 60, which damps a single retriever's top hit.

Documents that share a fact key are one result: a chunk and a graph row about
LegacyReporter|CBDT-2023 add their ranks together instead of competing.
"""

from __future__ import annotations

from langchain_core.documents import Document


def fusion_keys(doc: Document) -> list[str]:
    raw = doc.metadata.get("fusion_keys")
    if isinstance(raw, list):
        keys = [str(key) for key in raw if key]
        if keys:
            return list(dict.fromkeys(keys))
    explicit = doc.metadata.get("fusion_key")
    if explicit:
        return [str(explicit)]
    return ["text:" + " ".join(doc.page_content.lower().split())[:180]]


def fusion_key(doc: Document) -> str:
    return fusion_keys(doc)[0]


def _find(parents: dict[int, int], index: int) -> int:
    while parents[index] != index:
        parents[index] = parents[parents[index]]
        index = parents[index]
    return index


def _union(parents: dict[int, int], left: int, right: int) -> None:
    root_left = _find(parents, left)
    root_right = _find(parents, right)
    if root_left != root_right:
        parents[root_right] = root_left


def reciprocal_rank_fusion(
    rankings: list[list[Document]],
    *,
    k: int = 60,
    top_n: int = 5,
) -> list[Document]:
    entries: list[dict] = []
    parents: dict[int, int] = {}
    key_owner: dict[str, int] = {}

    for list_index, docs in enumerate(rankings):
        for rank, doc in enumerate(docs, start=1):
            keys = fusion_keys(doc)
            # One entry per fact key so a chunk that cites two services does not
            # glue those services into a single result.
            for key in keys:
                index = len(entries)
                entries.append(
                    {"key": key, "doc": doc, "list": list_index, "rank": rank}
                )
                parents[index] = index
                if key in key_owner:
                    _union(parents, index, key_owner[key])
                else:
                    key_owner[key] = index

    clusters: dict[int, list[dict]] = {}
    for index, entry in enumerate(entries):
        clusters.setdefault(_find(parents, index), []).append(entry)

    scored: list[tuple[float, Document]] = []
    for members in clusters.values():
        best_rank: dict[int, int] = {}
        for member in members:
            list_index = member["list"]
            rank = member["rank"]
            best_rank[list_index] = min(rank, best_rank.get(list_index, rank))
        score = sum(1.0 / (k + rank) for rank in best_rank.values())
        representative = _representative(members)
        sources = sorted(
            {
                str(member["doc"].metadata.get("source"))
                for member in members
                if member["doc"].metadata.get("source")
            }
        )
        scored.append(
            (
                score,
                Document(
                    page_content=representative.page_content,
                    metadata={
                        **representative.metadata,
                        "rrf_score": round(score, 6),
                        "sources": sources,
                    },
                ),
            )
        )

    best_by_identity: dict[str, tuple[float, Document]] = {}
    for score, doc in scored:
        identity = str(doc.metadata.get("result_id") or doc.page_content)
        current = best_by_identity.get(identity)
        if current is None or score > current[0]:
            best_by_identity[identity] = (score, doc)

    ordered = sorted(best_by_identity.values(), key=lambda item: item[0], reverse=True)
    return [doc for _, doc in ordered[:top_n]]


def _representative(members: list[dict]) -> Document:
    """Prefer the graph row when a chunk and a graph fact fused."""
    for member in members:
        if member["doc"].metadata.get("source") == "neo4j":
            return member["doc"]
    return members[0]["doc"]
