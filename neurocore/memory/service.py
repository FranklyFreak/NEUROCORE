"""Memory operations. Associations are explicit and provenance is mandatory."""
from __future__ import annotations

from typing import Any
from uuid import UUID, uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.memory.models import MEMORY_TYPES, MemoryItem, MemoryLink
from neurocore.storage.sqlite_store import SQLiteStore
from neurocore.memory.errors import AssociationUsageIdempotencyConflictError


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

    ASSOCIATION_KINDS = frozenset({
        "related_to", "supports", "contradicts", "causes", "precedes", "derived_from",
    })
    ASSOCIATION_EXPECTED_KINDS = ASSOCIATION_KINDS | {"legacy_custom"}

    def associate(self, source_id: str, target_id: str, relation_kind: str,
                  rationale: str, source: str, strength: float = 1.0) -> MemoryLink:
        rationale, source = rationale.strip(), source.strip()
        if source_id == target_id:
            raise ValueError("A memory cannot be associated with itself")
        if not isinstance(relation_kind, str) or relation_kind not in self.ASSOCIATION_KINDS:
            raise ValueError(
                f"Unsupported association kind: {relation_kind!r}; "
                f"allowed: {', '.join(sorted(self.ASSOCIATION_KINDS))}"
            )
        if not rationale or not source:
            raise ValueError("Association rationale and provenance are required")
        if not 0.0 <= strength <= 1.0:
            raise ValueError("Strength must be between 0 and 1")
        # Archived rows still exist and retain their associations; only missing IDs fail.
        if not self.store.memory_exists(source_id):
            raise KeyError(source_id)
        if not self.store.memory_exists(target_id):
            raise KeyError(target_id)
        link = self.store.create_memory_link(
            link_id=str(uuid4()), source_id=source_id, target_id=target_id,
            relation_kind=relation_kind, rationale=rationale, source=source, strength=strength,
        )
        self._emit("memory.associated", link.link_id, "Создана типизированная связь между воспоминаниями", {
            "source_id": source_id, "target_id": target_id,
            "relation_kind": relation_kind, "source": source,
        })
        return link

    def reclassify_association(
        self, link_id: str, relation_kind: str, expected_relation_kind: str,
        rationale: str, source: str, operation_id: str, direction_confirmed: bool,
    ) -> MemoryLink:
        if not isinstance(relation_kind, str) or relation_kind not in self.ASSOCIATION_KINDS:
            raise ValueError(f"Unsupported association kind: {relation_kind!r}")
        if (not isinstance(expected_relation_kind, str)
                or expected_relation_kind not in self.ASSOCIATION_EXPECTED_KINDS):
            raise ValueError(f"Unsupported expected association kind: {expected_relation_kind!r}")
        rationale, source = rationale.strip(), source.strip()
        if not rationale or not source:
            raise ValueError("Reclassification rationale and source are required")
        if direction_confirmed is not True:
            raise ValueError("Direction must be explicitly confirmed")
        try:
            operation_id = str(UUID(operation_id))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("operation_id must be a UUID") from exc
        link, applied = self.store.reclassify_memory_link(
            link_id=link_id, relation_kind=relation_kind,
            expected_relation_kind=expected_relation_kind, rationale=rationale,
            actor=source, operation_id=operation_id, direction_confirmed=True,
            audit_id=str(uuid4()),
        )
        if applied:
            self._emit("memory.association_reclassified", link.link_id,
                       "Переклассифицирована связь памяти", {
                           "relation_kind": link.relation_kind,
                           "expected_relation_kind": expected_relation_kind,
                           "actor": source, "operation_id": operation_id,
                       })
        return link

    def confirm_association_use(
        self, link_id: str, actor: str, rationale: str, operation_id: str,
    ) -> MemoryLink:
        actor, rationale = actor.strip(), rationale.strip()
        if not actor or not rationale:
            raise ValueError("Actor and rationale are required for confirmed association use")
        try:
            operation_id = str(UUID(operation_id))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("operation_id must be a UUID") from exc
        event = SystemEvent.create(
            "memory.association_usage_confirmed", self.COMPONENT_ID,
            "Пользователь подтвердил использование ассоциации",
            {
                "link_id": link_id, "action": "user_confirmed",
                "actor": actor, "rationale": rationale, "operation_id": operation_id,
            },
        )
        link, applied, _audit = self.store.confirm_memory_link_usage(
            link_id=link_id, action="user_confirmed", actor=actor,
            rationale=rationale, operation_id=operation_id,
            event_id=event.event_id, occurred_at=event.occurred_at,
        )
        if applied:
            self.event_bus.publish(event)
        return link

    def association_usage(self, link_id: str, limit: int = 100) -> list[dict[str, Any]]:
        if not self.store.memory_link_exists(link_id):
            raise KeyError(link_id)
        return self.store.association_usage_events(link_id, limit)

    def links(self, memory_id: str | None = None) -> list[MemoryLink]:
        return self.store.memory_links(memory_id)

    def association_audit(self, link_id: str) -> list[dict[str, Any]]:
        return self.store.memory_link_reclassification_audit(link_id)

    def _emit(self, event_type: str, source_id: str, message: str, data: dict[str, Any]) -> None:
        self.event_bus.publish(SystemEvent.create(event_type, source_id, message, data))
