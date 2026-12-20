"""Explicit, provenance-aware concept normalization and typed relations."""
from __future__ import annotations

import unicodedata
from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.knowledge_models import (
    CONCEPT_MEMORY_RELATIONS, CONCEPT_RELATION_TYPES, Concept,
    ConceptRelation, MemoryConceptLink,
)
from neurocore.storage.sqlite_store import SQLiteStore


class KnowledgeService:
    COMPONENT_ID = "knowledge.concept_service"

    def __init__(self, store: SQLiteStore, event_bus: EventBus) -> None:
        self.store = store
        self.event_bus = event_bus

    @staticmethod
    def normalize_name(value: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", value).split()).casefold()

    def create_concept(self, canonical_name: str, source: str,
                       description: str = "", metadata: dict[str, Any] | None = None) -> Concept:
        canonical_name = " ".join(canonical_name.split()).strip()
        source = source.strip()
        normalized = self.normalize_name(canonical_name)
        if not canonical_name or not normalized:
            raise ValueError("Concept name cannot be empty")
        if not source:
            raise ValueError("Concept provenance cannot be empty")
        concept = self.store.create_concept(
            str(uuid4()), canonical_name, normalized, description.strip(), source, metadata or {},
        )
        self._emit("concept.created", concept.concept_id, "Создано понятие", {
            "canonical_name": concept.canonical_name, "source": source,
        })
        return concept

    def get_concept(self, concept_id: str) -> Concept:
        return self.store.get_concept(concept_id)

    def find_concept(self, name_or_alias: str) -> Concept | None:
        normalized = self.normalize_name(name_or_alias)
        if not normalized:
            return None
        return self.store.find_concept(normalized)

    def list_concepts(self, query: str = "", limit: int = 500) -> list[Concept]:
        normalized = self.normalize_name(query) if query else ""
        return self.store.list_concepts(normalized, limit)

    def add_alias(self, concept_id: str, alias: str, rationale: str, source: str) -> Concept:
        alias = " ".join(alias.split()).strip()
        rationale, source = rationale.strip(), source.strip()
        normalized = self.normalize_name(alias)
        if not normalized or not rationale or not source:
            raise ValueError("Alias, rationale and provenance are required")
        self.store.add_concept_alias(str(uuid4()), concept_id, alias, normalized, rationale, source)
        concept = self.get_concept(concept_id)
        self._emit("concept.alias_added", concept_id, "Добавлен вариант названия понятия", {
            "alias": alias, "source": source,
        })
        return concept

    def link_memory(self, memory_id: str, concept_id: str, relation_type: str,
                    rationale: str, source: str) -> MemoryConceptLink:
        if relation_type not in CONCEPT_MEMORY_RELATIONS:
            raise ValueError(f"Unsupported memory-concept relation: {relation_type}")
        rationale, source = rationale.strip(), source.strip()
        if not rationale or not source:
            raise ValueError("Rationale and provenance are required")
        # Validate active memory and existing concept before persisting the link.
        self.store.get_memory(memory_id)
        self.store.get_concept(concept_id)
        link = self.store.create_memory_concept_link(
            str(uuid4()), memory_id, concept_id, relation_type, rationale, source,
        )
        self._emit("memory.concept_linked", link.link_id, "Воспоминание связано с понятием", {
            "memory_id": memory_id, "concept_id": concept_id,
            "relation_type": relation_type, "source": source,
        })
        return link

    def memory_links(
        self, concept_id: str | None = None, *, memory_ids: list[str] | None = None,
        limit: int = 1000,
    ) -> list[MemoryConceptLink]:
        return self.store.memory_concept_links(concept_id, memory_ids, limit)

    def relate(self, source_concept_id: str, target_concept_id: str, relation_type: str,
               rationale: str, source: str) -> ConceptRelation:
        if relation_type not in CONCEPT_RELATION_TYPES:
            raise ValueError(f"Unsupported concept relation: {relation_type}")
        if source_concept_id == target_concept_id:
            raise ValueError("A concept cannot be related to itself")
        rationale, source = rationale.strip(), source.strip()
        if not rationale or not source:
            raise ValueError("Rationale and provenance are required")
        self.store.get_concept(source_concept_id)
        self.store.get_concept(target_concept_id)
        relation = self.store.create_concept_relation(
            str(uuid4()), source_concept_id, target_concept_id, relation_type, rationale, source,
        )
        self._emit("concept.related", relation.relation_id, "Создано типизированное отношение понятий", {
            "source_concept_id": source_concept_id, "target_concept_id": target_concept_id,
            "relation_type": relation_type, "source": source,
        })
        return relation

    def relations(self, concept_id: str | None = None, limit: int = 1000) -> list[ConceptRelation]:
        return self.store.concept_relations(concept_id, limit)

    def _emit(self, event_type: str, source_id: str, message: str, data: dict[str, Any]) -> None:
        self.event_bus.publish(SystemEvent.create(event_type, source_id, message, data))
