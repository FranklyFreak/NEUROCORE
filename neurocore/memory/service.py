"""Memory operations. Associations are explicit and provenance is mandatory."""
from __future__ import annotations

from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.memory.models import MEMORY_TYPES, MemoryItem, MemoryLink
from neurocore.storage.sqlite_store import SQLiteStore


_UNSET = object()


class MemoryService:
    COMPONENT_ID = "memory.memory_service"

    def __init__(self, store: SQLiteStore, event_bus: EventBus) -> None:
        self.store = store
        self.event_bus = event_bus

    def create(self, memory_type: str, content: str, source: str,
               tags: tuple[str, ...] | list[str] = (),
               metadata: dict[str, Any] | None = None,
               event_date: str | None = None) -> MemoryItem:
        if memory_type not in MEMORY_TYPES:
            raise ValueError(f"Unsupported memory type: {memory_type}")
        content = content.strip()
        source = source.strip()
        if not content:
            raise ValueError("Memory content cannot be empty")
        if not source:
            raise ValueError("Memory source/provenance cannot be empty")
        normalized_tags = tuple(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))
        item = self.store.create_memory(
            memory_id=str(uuid4()), memory_type=memory_type, content=content,
            source=source, tags=normalized_tags, metadata=metadata or {}, event_date=event_date,
        )
        self._emit("memory.created", item.memory_id, "Создана запись памяти", {
            "memory_type": item.memory_type, "source": item.source,
        })
        return item

    def get(self, memory_id: str) -> MemoryItem:
        return self.store.get_memory(memory_id)

    def list(self, memory_type: str | None = None, limit: int = 500) -> list[MemoryItem]:
        return self.store.list_memories(memory_type=memory_type, limit=limit)

    def search(self, query: str, memory_type: str | None = None, limit: int = 100) -> list[MemoryItem]:
        query = query.strip()
        if not query:
            return []
        return self.store.search_memories(query, memory_type=memory_type, limit=limit)

    def update(self, memory_id: str, memory_type: str, content: str, source: str,
               tags: tuple[str, ...] | list[str] = (),
               metadata: dict[str, Any] | None = None,
               event_date: str | None | object = _UNSET,
               actor: str = "user:desktop_interface") -> MemoryItem:
        if memory_type not in MEMORY_TYPES:
            raise ValueError(f"Unsupported memory type: {memory_type}")
        content, source = content.strip(), source.strip()
        if not content or not source:
            raise ValueError("Memory content and provenance cannot be empty")
        normalized_tags = tuple(dict.fromkeys(tag.strip() for tag in tags if tag.strip()))
        current = self.get(memory_id)
        effective_event_date = current.event_date if event_date is _UNSET else event_date
        updated = self.store.update_memory(
            memory_id, memory_type, content, source, normalized_tags,
            metadata if metadata is not None else current.metadata,
            effective_event_date, actor, str(uuid4()),
        )
        self._emit("memory.updated", memory_id, "Запись памяти изменена", {
            "memory_type": updated.memory_type, "actor": actor,
        })
        return updated

    def archive(self, memory_id: str, actor: str = "user:desktop_interface") -> None:
        self.store.soft_delete_memory(memory_id, actor, str(uuid4()))
        self._emit("memory.archived", memory_id, "Запись памяти перемещена в архив", {
            "actor": actor, "links_preserved": True,
        })

    def audit(self, memory_id: str) -> list[dict[str, Any]]:
        return self.store.memory_audit(memory_id)

    def associate(self, source_id: str, target_id: str, relation_type: str,
                  rationale: str, source: str, strength: float = 1.0) -> MemoryLink:
        relation_type, rationale, source = relation_type.strip(), rationale.strip(), source.strip()
        if source_id == target_id:
            raise ValueError("A memory cannot be associated with itself")
        if not relation_type or not rationale or not source:
            raise ValueError("Relation type, rationale and provenance are required")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Strength must be between 0 and 1")
        link = self.store.create_memory_link(
            link_id=str(uuid4()), source_id=source_id, target_id=target_id,
            relation_type=relation_type, rationale=rationale, source=source, strength=strength,
        )
        self._emit("memory.associated", link.link_id, "Создана связь между воспоминаниями", {
            "source_id": source_id, "target_id": target_id,
            "relation_type": relation_type, "source": source,
        })
        return link

    def links(self, memory_id: str | None = None) -> list[MemoryLink]:
        return self.store.memory_links(memory_id)

    def _emit(self, event_type: str, source_id: str, message: str, data: dict[str, Any]) -> None:
        self.event_bus.publish(SystemEvent.create(event_type, source_id, message, data))
