"""Phase 1 ingestion models — content vs structural metadata stay separate."""

from __future__ import annotations

from enum import Enum
from typing import Any

from pydantic import BaseModel, Field, field_validator


class LayoutLabel(str, Enum):
    HEADER = "header"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    IMAGE = "image"
    LIST = "list"
    OTHER = "other"


class LayoutBlock(BaseModel):
    """One visual layout unit extracted from a PDF page."""

    text: str = ""
    label: LayoutLabel = LayoutLabel.OTHER
    bbox: list[float] = Field(
        default_factory=list,
        description="[x0, y0, x1, y1] in page coordinates",
    )
    page: int = Field(ge=1)
    table_markdown: str | None = None
    image_description: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("bbox")
    @classmethod
    def bbox_must_be_quad(cls, v: list[float]) -> list[float]:
        if v and len(v) != 4:
            raise ValueError("bbox must be [x0, y0, x1, y1]")
        return v

    def to_page_content(self) -> str:
        """Text that belongs in Document.page_content."""
        parts: list[str] = []
        if self.text.strip():
            parts.append(self.text.strip())
        if self.table_markdown:
            parts.append(self.table_markdown.strip())
        if self.image_description:
            parts.append(f"[diagram] {self.image_description.strip()}")
        return "\n\n".join(parts)

    def to_metadata(
        self,
        doc_id: str,
        source: str,
        timestamp: str | None = None,
    ) -> dict[str, Any]:
        return {
            "doc_id": doc_id,
            "source": source,
            "page": self.page,
            "label": self.label.value,
            "bbox": self.bbox,
            "section": self.metadata.get("section"),
            "timestamp": timestamp,
            **{k: v for k, v in self.metadata.items() if k != "section"},
        }


class ParseResult(BaseModel):
    doc_id: str
    source: str
    timestamp: str | None = None
    blocks: list[LayoutBlock]
