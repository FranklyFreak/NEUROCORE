"""Domain models for normalized concepts and explicit knowledge relations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


CONCEPT_MEMORY_RELATIONS = frozenset({"mentions", "describes", "evidence_for", "contradicts"})
CONCEPT_RELATION_TYPES = frozenset({
    "is_a", "instance_of", "part_of", "related_to", "causes", "precedes", "supports", "contradicts",
})


@dataclass(frozen=True, slots=True)
class Concept:
    concept_id: str
    canonical_name: str
    normalized_name: str
    description: str
    source: str
    created_at: str
    aliases: tuple[str, ...]
    metadata: dict[str, Any]


@dataclass(frozen=True, slots=True)
class MemoryConceptLink:
    link_id: str
    memory_id: str
    concept_id: str
    relation_type: str
    rationale: str
    source: str
    created_at: str


@dataclass(frozen=True, slots=True)
class ConceptRelation:
    relation_id: str
    source_concept_id: str
    target_concept_id: str
    relation_type: str
    rationale: str
    source: str
    created_at: str
