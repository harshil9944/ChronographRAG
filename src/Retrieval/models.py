"""Pydantic contracts for temporal graph extraction (Phase 2)."""

from __future__ import annotations

from pydantic import BaseModel, Field, field_validator


def _required_text(value: str) -> str:
    text = str(value).strip()
    if not text:
        raise ValueError("a kind and a key are required")
    return text


class GraphEntity(BaseModel):
    """One graph node. `label` is whatever kind the text names, not a fixed enum."""

    label: str
    key: str = Field(description="Identifier for this entity, unique within its kind")
    valid_from: str | None = None
    valid_to: str | None = None

    @field_validator("label", "key")
    @classmethod
    def kind_and_key_are_present(cls, value: str) -> str:
        return _required_text(value)


class GraphRelation(BaseModel):
    source_key: str
    source_label: str
    target_key: str
    target_label: str
    rel_type: str
    version: str | None = None
    valid_from: str | None = Field(default=None, description="ISO date YYYY-MM-DD")
    valid_to: str | None = Field(default=None, description="ISO date YYYY-MM-DD")

    @field_validator("source_key", "source_label", "target_key", "target_label", "rel_type")
    @classmethod
    def endpoints_are_present(cls, value: str) -> str:
        return _required_text(value)


class GraphExtraction(BaseModel):
    entities: list[GraphEntity] = Field(default_factory=list)
    relations: list[GraphRelation] = Field(default_factory=list)

    def merge(self, other: GraphExtraction) -> GraphExtraction:
        seen_e = {(e.label, e.key) for e in self.entities}
        seen_r = {
            (r.rel_type, r.source_key, r.target_key, r.valid_from, r.valid_to)
            for r in self.relations
        }
        entities = list(self.entities)
        relations = list(self.relations)
        for entity in other.entities:
            ident = (entity.label, entity.key)
            if ident not in seen_e:
                seen_e.add(ident)
                entities.append(entity)
            else:
                current = next(item for item in entities if (item.label, item.key) == ident)
                if entity.valid_from and not current.valid_from:
                    current.valid_from = entity.valid_from
                    current.valid_to = entity.valid_to
        for relation in other.relations:
            ident = (
                relation.rel_type,
                relation.source_key,
                relation.target_key,
                relation.valid_from,
                relation.valid_to,
            )
            if ident not in seen_r:
                seen_r.add(ident)
                relations.append(relation)
        return GraphExtraction(entities=entities, relations=relations)
