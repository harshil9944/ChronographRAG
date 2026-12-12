"""
Layout-aware PDF parser (Phase 1 / Day 3).

Uses PyMuPDF to extract visual blocks with bounding boxes, layout labels,
table Markdown, and optional diagram descriptions (Pillow + optional Ollama VLM).
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any, Iterable

import pymupdf
from langchain_core.documents import Document
from PIL import Image

from src.Ingestion.models import LayoutBlock, LayoutLabel, ParseResult
from src.Ingestion.vision import describe_image_safe

# Local aliases so page typing stays readable
fitz = pymupdf

# Heuristic: short, high-on-page text tends to be a header
_HEADER_MAX_CHARS = 120


def _doc_id_for(path: Path) -> str:
    """Identity of the file bytes, so moving or renaming the PDF keeps the same id."""
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _pdf_timestamp(doc: fitz.Document) -> str | None:
    """Document date from PDF metadata. Missing metadata stays empty."""
    meta = doc.metadata or {}
    raw = str(meta.get("modDate") or meta.get("creationDate") or "")
    match = re.search(r"(\d{4})(\d{2})(\d{2})", raw)
    if not match:
        return None
    year, month, day = int(match.group(1)), int(match.group(2)), int(match.group(3))
    if not (1 <= month <= 12 and 1 <= day <= 31):
        return None
    return f"{match.group(1)}-{match.group(2)}-{match.group(3)}"


def _area(bbox: list[float]) -> float:
    if len(bbox) != 4:
        return 0.0
    return max(0.0, bbox[2] - bbox[0]) * max(0.0, bbox[3] - bbox[1])


def _intersection_area(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    x0, y0 = max(a[0], b[0]), max(a[1], b[1])
    x1, y1 = min(a[2], b[2]), min(a[3], b[3])
    if x1 <= x0 or y1 <= y0:
        return 0.0
    return (x1 - x0) * (y1 - y0)


def _mostly_inside(inner: list[float], outer: list[float], ratio: float = 0.5) -> bool:
    area = _area(inner)
    if area <= 0:
        return False
    return _intersection_area(inner, outer) / area >= ratio


def _center_inside(inner: list[float], outer: list[float]) -> bool:
    if len(inner) != 4 or len(outer) != 4:
        return False
    cx = (inner[0] + inner[2]) / 2
    cy = (inner[1] + inner[3]) / 2
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def _union_bbox(a: list[float], b: list[float]) -> list[float]:
    return [min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])]


def _bboxes_touch(a: list[float], b: list[float], gap: float) -> bool:
    """True when boxes meet, including horizontal and vertical strokes of zero area."""
    inflated = [b[0] - gap, b[1] - gap, b[2] + gap, b[3] + gap]
    x_overlap = min(a[2], inflated[2]) - max(a[0], inflated[0])
    y_overlap = min(a[3], inflated[3]) - max(a[1], inflated[1])
    return x_overlap >= 0 and y_overlap >= 0


def cluster_bboxes(bboxes: list[list[float]], *, gap: float = 16.0) -> list[list[float]]:
    """Group boxes that touch, expanded by `gap`."""
    clusters: list[list[float]] = []
    for bbox in bboxes:
        placed = False
        for index, cluster in enumerate(clusters):
            if _bboxes_touch(cluster, bbox, gap):
                clusters[index] = _union_bbox(cluster, bbox)
                placed = True
                break
        if not placed:
            clusters.append(list(bbox))
    changed = True
    while changed:
        changed = False
        merged: list[list[float]] = []
        for bbox in clusters:
            placed = False
            for index, cluster in enumerate(merged):
                if _bboxes_touch(cluster, bbox, gap):
                    merged[index] = _union_bbox(cluster, bbox)
                    placed = True
                    changed = True
                    break
            if not placed:
                merged.append(bbox)
        clusters = merged
    return clusters


def drawing_cluster_bboxes(
    drawings: list[dict[str, Any]],
    *,
    exclude: list[list[float]],
    gap: float = 16.0,
    min_size: float = 40.0,
) -> list[list[float]]:
    """Cluster vector strokes, leaving out strokes that sit on tables or images."""
    kept: list[list[float]] = []
    for drawing in drawings:
        rect = drawing.get("rect")
        if rect is None:
            continue
        bbox = [float(rect.x0), float(rect.y0), float(rect.x1), float(rect.y1)]
        if any(_center_inside(bbox, box) for box in exclude):
            continue
        kept.append(bbox)
    return [
        cluster
        for cluster in cluster_bboxes(kept, gap=gap)
        if (cluster[2] - cluster[0]) >= min_size and (cluster[3] - cluster[1]) >= min_size
    ]


def _block_sort_key(block: LayoutBlock) -> tuple[float, float]:
    bbox = block.bbox if len(block.bbox) == 4 else [0.0, 0.0, 0.0, 0.0]
    return (bbox[1], bbox[0])


def _x_overlap_fraction(a: list[float], b: list[float]) -> float:
    if len(a) != 4 or len(b) != 4:
        return 0.0
    overlap = min(a[2], b[2]) - max(a[0], b[0])
    if overlap <= 0:
        return 0.0
    width = min(a[2] - a[0], b[2] - b[0])
    if width <= 0:
        return 0.0
    return overlap / width


def _is_full_width(block: LayoutBlock, full_cut: float) -> bool:
    if len(block.bbox) != 4:
        return True
    return (block.bbox[2] - block.bbox[0]) >= full_cut


def reading_order(blocks: list[LayoutBlock], page_width: float) -> list[LayoutBlock]:
    """Read full-width bands in order, and each column top-to-bottom before the next."""
    if len(blocks) < 2 or page_width <= 0:
        return sorted(blocks, key=_block_sort_key)
    full_cut = page_width * 0.6
    ordered = sorted(blocks, key=_block_sort_key)
    bands: list[tuple[str, list[LayoutBlock]]] = []
    column_band: list[LayoutBlock] = []
    for block in ordered:
        if _is_full_width(block, full_cut):
            if column_band:
                bands.append(("columns", column_band))
                column_band = []
            bands.append(("full", [block]))
        else:
            column_band.append(block)
    if column_band:
        bands.append(("columns", column_band))

    result: list[LayoutBlock] = []
    for kind, group in bands:
        if kind == "full":
            result.extend(group)
            continue
        result.extend(_read_columns(group))
    return result


def _block_width(block: LayoutBlock) -> float:
    if len(block.bbox) != 4:
        return 0.0
    return max(0.0, block.bbox[2] - block.bbox[0])


def _cluster_overlapping_columns(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    """Group blocks that overlap in x. The union is only of blocks already in that column."""
    columns: list[list[LayoutBlock]] = []
    anchors: list[list[float]] = []
    for block in sorted(blocks, key=lambda item: item.bbox[0] if item.bbox else 0):
        placed = False
        for index, anchor in enumerate(anchors):
            if block.bbox and _x_overlap_fraction(block.bbox, anchor) >= 0.25:
                columns[index].append(block)
                anchors[index] = _union_bbox(anchor, block.bbox)
                placed = True
                break
        if not placed:
            columns.append([block])
            anchors.append(list(block.bbox) if block.bbox else [0.0, 0.0, 0.0, 0.0])
    order = sorted(
        range(len(columns)),
        key=lambda index: min((item.bbox[0] if item.bbox else 0) for item in columns[index]),
    )
    ordered: list[LayoutBlock] = []
    for index in order:
        column = sorted(columns[index], key=_block_sort_key)
        ordered.extend(column)
    return ordered


def _read_columns(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    """
    Read each column from top to bottom.

    A block that spans most of the group's width is a separator. It is not added
    to a column, so it cannot stretch that column across the gutter.
    """
    usable = [block for block in blocks if len(block.bbox) == 4]
    if len(usable) < 2:
        return sorted(blocks, key=_block_sort_key)
    min_x = min(block.bbox[0] for block in usable)
    max_x = max(block.bbox[2] for block in usable)
    span = max(max_x - min_x, 1.0)
    wide_ids = {id(block) for block in usable if _block_width(block) >= span * 0.6}
    ordered_stream = sorted(blocks, key=_block_sort_key)
    result: list[LayoutBlock] = []
    narrow_band: list[LayoutBlock] = []
    for block in ordered_stream:
        if id(block) in wide_ids:
            if narrow_band:
                result.extend(_cluster_overlapping_columns(narrow_band))
                narrow_band = []
            result.append(block)
            continue
        narrow_band.append(block)
    if narrow_band:
        result.extend(_cluster_overlapping_columns(narrow_band))
    return result


def _label_for_block(
    text: str,
    bbox: list[float],
    page_height: float,
    font_size: float = 0.0,
) -> LayoutLabel:
    cleaned = text.strip()
    if not cleaned:
        return LayoutLabel.OTHER
    y0 = bbox[1] if bbox else 0.0
    near_top = len(cleaned) <= _HEADER_MAX_CHARS and y0 < page_height * 0.18
    if near_top and (
        cleaned.isupper()
        or re.match(r"^\d+(\.\d+)*\s+\S+", cleaned)
        or font_size >= 14
    ):
        return LayoutLabel.HEADER
    if re.match(r"^(\s*[-*•]\s+|\s*\d+[.)]\s+)", cleaned, re.M):
        return LayoutLabel.LIST
    return LayoutLabel.PARAGRAPH


def _table_to_markdown(table: Any) -> str:
    """Convert a PyMuPDF table extract to Markdown."""
    try:
        rows = table.extract()
    except Exception:
        return ""
    if not rows:
        return ""
    normalized: list[list[str]] = []
    for row in rows:
        normalized.append([(c or "").strip().replace("\n", " ") for c in row])
    width = max(len(r) for r in normalized)
    for r in normalized:
        while len(r) < width:
            r.append("")
    header = normalized[0]
    lines = [
        "| " + " | ".join(header) + " |",
        "| " + " | ".join("---" for _ in header) + " |",
    ]
    for row in normalized[1:]:
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


def _iter_text_blocks(page: fitz.Page, page_index: int) -> Iterable[LayoutBlock]:
    page_dict = page.get_text("dict")
    page_height = float(page.rect.height)
    for block in page_dict.get("blocks", []):
        if block.get("type") != 0:  # 0 = text
            continue
        lines: list[str] = []
        records: list[dict[str, Any]] = []
        sizes: list[float] = []
        for line in block.get("lines", []):
            spans = line.get("spans", [])
            line_text = "".join(span.get("text", "") for span in spans).strip()
            if line_text:
                lines.append(line_text)
                raw_box = line.get("bbox") or block.get("bbox") or (0, 0, 0, 0)
                records.append(
                    {
                        "text": line_text,
                        "bbox": [float(value) for value in raw_box],
                    }
                )
            for span in spans:
                size = span.get("size")
                if size:
                    sizes.append(float(size))
        text = "\n".join(lines).strip()
        if not text:
            continue
        bbox = [float(x) for x in block.get("bbox", (0, 0, 0, 0))]
        font_size = max(sizes) if sizes else 0.0
        yield LayoutBlock(
            text=text,
            label=_label_for_block(text, bbox, page_height, font_size),
            bbox=bbox,
            page=page_index + 1,
            metadata={"lines": records},
        )


def _iter_tables(page: fitz.Page, page_index: int) -> Iterable[LayoutBlock]:
    try:
        finder = page.find_tables()
    except Exception:
        return
    tables = getattr(finder, "tables", []) or []
    for table in tables:
        md = _table_to_markdown(table)
        if not md.strip():
            continue
        bbox = [float(x) for x in table.bbox]
        yield LayoutBlock(
            text="",
            label=LayoutLabel.TABLE,
            bbox=bbox,
            page=page_index + 1,
            table_markdown=md,
            metadata={"section": "table"},
        )


def _pixmap_to_pil(pix: fitz.Pixmap) -> Image.Image:
    # n counts alpha. RGB has 3 color components; CMYK and gray do not.
    if pix.n - pix.alpha != 3:
        pix = fitz.Pixmap(fitz.csRGB, pix)
    mode = "RGBA" if pix.alpha else "RGB"
    return Image.frombytes(mode, (pix.width, pix.height), pix.samples).convert("RGB")


def _iter_images(
    doc: fitz.Document,
    page: fitz.Page,
    page_index: int,
    *,
    enable_vlm: bool,
    vlm_model: str | None,
) -> Iterable[LayoutBlock]:
    for img in page.get_images(full=True):
        xref = img[0]
        try:
            rects = page.get_image_rects(xref)
        except Exception:
            rects = []
        bbox = [float(x) for x in rects[0]] if rects else [0.0, 0.0, 0.0, 0.0]
        try:
            pix = fitz.Pixmap(doc, xref)
            image = _pixmap_to_pil(pix)
            description = describe_image_safe(
                image, enable_vlm=enable_vlm, model=vlm_model
            )
        except Exception:
            description = "Embedded diagram/image (decode failed)"
        yield LayoutBlock(
            text="",
            label=LayoutLabel.IMAGE,
            bbox=bbox,
            page=page_index + 1,
            image_description=description or None,
            metadata={"section": "diagram", "image_xref": xref, "vlm": enable_vlm},
        )


def _iter_drawing_regions(
    page: fitz.Page,
    page_index: int,
    *,
    enable_vlm: bool,
    vlm_model: str | None,
    exclude: list[list[float]],
) -> Iterable[LayoutBlock]:
    """Rasterize each drawing cluster that is not a table or an embedded image."""
    if not enable_vlm:
        return

    for bbox in drawing_cluster_bboxes(page.get_drawings(), exclude=exclude):
        clip = fitz.Rect(*bbox)
        pix = page.get_pixmap(matrix=fitz.Matrix(2, 2), clip=clip, alpha=False)
        image = _pixmap_to_pil(pix)
        description = describe_image_safe(image, enable_vlm=True, model=vlm_model)
        yield LayoutBlock(
            text="",
            label=LayoutLabel.IMAGE,
            bbox=bbox,
            page=page_index + 1,
            image_description=description,
            metadata={"section": "diagram", "source": "vector_drawings", "vlm": True},
        )


def _number_page_lines(blocks: list[LayoutBlock]) -> list[LayoutBlock]:
    """Number text lines in reading order. The number is the line on that page."""
    number = 1
    for block in blocks:
        records = block.metadata.get("lines")
        if not isinstance(records, list):
            continue
        numbered: list[dict[str, Any]] = []
        for record in records:
            if not isinstance(record, dict) or not record.get("text"):
                continue
            numbered.append({**record, "line": number})
            number += 1
        if numbered:
            block.metadata["lines"] = numbered
    return blocks


def parse_pdf(
    path: str | Path,
    *,
    doc_id: str | None = None,
    enable_vlm: bool = False,
    vlm_model: str | None = None,
    include_images: bool = True,
) -> ParseResult:
    """Extract layout blocks with bounding-box metadata from a PDF."""
    pdf_path = Path(path)
    if not pdf_path.exists():
        raise FileNotFoundError(pdf_path)

    resolved_id = doc_id or _doc_id_for(pdf_path)
    blocks: list[LayoutBlock] = []
    timestamp: str | None = None

    with fitz.open(pdf_path) as doc:
        timestamp = _pdf_timestamp(doc)
        for page_index, page in enumerate(doc):
            table_blocks = list(_iter_tables(page, page_index))
            table_boxes = [block.bbox for block in table_blocks if len(block.bbox) == 4]
            page_blocks: list[LayoutBlock] = []
            for block in _iter_text_blocks(page, page_index):
                if any(_mostly_inside(block.bbox, box) for box in table_boxes):
                    continue
                page_blocks.append(block)
            page_blocks.extend(table_blocks)
            image_blocks: list[LayoutBlock] = []
            if include_images:
                image_blocks = list(
                    _iter_images(
                        doc,
                        page,
                        page_index,
                        enable_vlm=enable_vlm,
                        vlm_model=vlm_model,
                    )
                )
                page_blocks.extend(image_blocks)
                exclude = table_boxes + [block.bbox for block in image_blocks if len(block.bbox) == 4]
                page_blocks.extend(
                    _iter_drawing_regions(
                        page,
                        page_index,
                        enable_vlm=enable_vlm,
                        vlm_model=vlm_model,
                        exclude=exclude,
                    )
                )
            blocks.extend(_number_page_lines(reading_order(page_blocks, float(page.rect.width))))

    return ParseResult(
        doc_id=resolved_id,
        source=str(pdf_path.resolve()),
        timestamp=timestamp,
        blocks=blocks,
    )


def blocks_to_documents(result: ParseResult) -> list[Document]:
    """One LangChain Document per layout block."""
    docs: list[Document] = []
    for i, block in enumerate(result.blocks):
        content = block.to_page_content()
        if not content:
            continue
        meta = block.to_metadata(result.doc_id, result.source, result.timestamp)
        meta["block_index"] = i
        meta["block_indices"] = [i]
        meta["labels"] = [block.label.value]
        docs.append(Document(page_content=content, metadata=meta))
    return docs


def blocks_to_section_documents(result: ParseResult) -> list[Document]:
    """
    Merge consecutive prose blocks on the same page so SemanticEntropyChunker
    can detect topic shifts. Tables and images stay as standalone documents.
    """
    docs: list[Document] = []
    buffer: list[LayoutBlock] = []
    buffer_indices: list[int] = []

    def flush() -> None:
        nonlocal buffer, buffer_indices
        if not buffer:
            return
        content = "\n\n".join(b.to_page_content() for b in buffer if b.to_page_content())
        if not content:
            buffer, buffer_indices = [], []
            return
        first = buffer[0]
        meta = first.to_metadata(result.doc_id, result.source, result.timestamp)
        labels = [block.label.value for block in buffer]
        meta["label"] = labels[0] if len(set(labels)) == 1 else "mixed"
        meta["labels"] = labels
        meta["section"] = meta.get("section") or "prose"
        meta["block_indices"] = buffer_indices
        lines: list[dict[str, Any]] = []
        for block in buffer:
            records = block.metadata.get("lines")
            if isinstance(records, list):
                lines.extend(record for record in records if isinstance(record, dict))
        if lines:
            meta["lines"] = lines
        boxes = [b.bbox for b in buffer if b.bbox and len(b.bbox) == 4]
        if boxes:
            meta["bbox"] = [
                min(b[0] for b in boxes),
                min(b[1] for b in boxes),
                max(b[2] for b in boxes),
                max(b[3] for b in boxes),
            ]
        docs.append(Document(page_content=content, metadata=meta))
        buffer, buffer_indices = [], []

    for i, block in enumerate(result.blocks):
        if block.label in {LayoutLabel.TABLE, LayoutLabel.IMAGE}:
            flush()
            content = block.to_page_content()
            if content:
                meta = block.to_metadata(result.doc_id, result.source, result.timestamp)
                meta["block_index"] = i
                meta["block_indices"] = [i]
                meta["labels"] = [block.label.value]
                docs.append(Document(page_content=content, metadata=meta))
            continue
        if buffer and buffer[-1].page != block.page:
            flush()
        buffer.append(block)
        buffer_indices.append(i)

    flush()
    return docs


def parse_pdf_to_documents(path: str | Path, **kwargs: Any) -> list[Document]:
    return blocks_to_documents(parse_pdf(path, **kwargs))


def result_to_json(result: ParseResult) -> str:
    """Structured JSON for one parse, including the timestamp taken from that parse."""
    return json.dumps(result.model_dump(mode="json"), indent=2)


def parse_pdf_to_json(path: str | Path, **kwargs: Any) -> str:
    """Day 3 deliverable: structured JSON of layout blocks + bboxes."""
    return result_to_json(parse_pdf(path, **kwargs))


if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python -m src.Ingestion.parser <file.pdf>")
        raise SystemExit(1)
    print(parse_pdf_to_json(sys.argv[1]))
