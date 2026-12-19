"""Bounded, provenance-aware working contexts and explicit routing requests."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.core.components import ComponentRegistry
from neurocore.storage.sqlite_store import SQLiteStore
from neurocore.memory.service import MemoryService


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class WorkingContext:
    context_id: str
    name: str
    status: str
    capacity: int
    source: str
    created_at: str
    updated_at: str
    task_id: str | None = None


@dataclass(frozen=True, slots=True)
class WorkingItem:
    item_id: str
    context_id: str
    item_type: str
    content: str
    source: str
    memory_id: str | None
    priority: float
    focused: bool
    status: str
    position: int
    created_at: str
    updated_at: str
    metadata: dict[str, Any]
    focus_source: str | None = None
    evicted_at: str | None = None
    eviction_reason: str | None = None
    eviction_source: str | None = None
    eviction_operation_id: str | None = None
    add_operation_id: str | None = None
    evicted_item_id: str | None = None
    capacity_decision: str | None = None


class WorkingMemoryCapacityError(ValueError):
    """Raised when a full context has no safe eviction candidate."""


class WorkingMemoryIdempotencyConflictError(ValueError):
    """Raised when an add operation ID is reused with a different payload."""


class WorkingMemoryService:
    """Stores temporary task context separately from long-term memories.

    Closed/removed entries remain as history; they are not silently deleted.
    Routing emits a factual event and records the request, but does not claim
    that the destination subsystem has processed the item.
    """

    CONTEXT_STATUSES = {"active", "paused", "closed"}
    ITEM_STATUSES = {"active", "removed", "evicted"}

    def __init__(self, store: SQLiteStore, event_bus: EventBus,
                 memory: MemoryService, registry: ComponentRegistry) -> None:
        self.store = store
        self.event_bus = event_bus
        self.memory = memory
        self.registry = registry

    def create_context(self, name: str, source: str, capacity: int = 12) -> WorkingContext:
        name, source = name.strip(), source.strip()
        if not name or not source:
            raise ValueError("Название контекста и источник обязательны")
        if not isinstance(capacity, int) or capacity < 1 or capacity > 500:
            raise ValueError("Вместимость должна быть целым числом от 1 до 500")
        context = WorkingContext(**self.store.create_working_context(str(uuid4()), name, capacity, source))
        self._emit("working_memory.context_created", "working_memory.service",
                   "Working-memory context created", {"context_id": context.context_id, "capacity": capacity})
        return context

    def list_contexts(self, status: str | None = None) -> list[WorkingContext]:
        return [WorkingContext(**row) for row in self.store.list_working_contexts(status)]

    def get_context(self, context_id: str) -> WorkingContext:
        return WorkingContext(**self.store.get_working_context(context_id))

    def get_current_context(self) -> WorkingContext | None:
        row = self.store.get_current_working_context()
        return WorkingContext(**row) if row is not None else None

    def select_current_context(self, context_id: str, source: str) -> WorkingContext:
        source = source.strip()
        if not source:
            raise ValueError("Источник выбора текущего контекста обязателен")
        row = self.store.select_current_working_context(context_id)
        if row is None:
            raise RuntimeError("Хранилище не вернуло выбранный контекст")
        self._emit(
            "working_memory.current_context_selected", "working_memory.service",
            "Current working-memory context selected",
            {"context_id": context_id, "source": source},
        )
        return WorkingContext(**row)

    def clear_current_context(self, source: str) -> None:
        source = source.strip()
        if not source:
            raise ValueError("Источник очистки текущего контекста обязателен")
        previous = self.get_current_context()
        self.store.select_current_working_context(None)
        self._emit(
            "working_memory.current_context_cleared", "working_memory.service",
            "Current working-memory context cleared",
            {"previous_context_id": previous.context_id if previous else None, "source": source},
        )

    def set_context_status(self, context_id: str, status: str) -> WorkingContext:
        if status not in self.CONTEXT_STATUSES:
            raise ValueError("Недопустимый статус контекста")
        current = self.get_context(context_id)
        if current.status == "closed" and status != "closed":
            raise ValueError("Закрытый контекст нельзя повторно активировать")
        selected = self.get_current_context()
        context = self.store.update_working_context_status(context_id, status)
        self._emit(f"working_memory.context_{status}", "working_memory.service",
                   f"Working-memory context {status}", {"context_id": context_id})
        if selected is not None and selected.context_id == context_id and status != "active":
            self.store.select_current_working_context(None)
            self._emit(
                "working_memory.current_context_cleared", "working_memory.service",
                "Current context cleared because its status changed",
                {"previous_context_id": context_id, "source": "context_status"},
            )
        return WorkingContext(**context)

    def add_text(
        self, context_id: str, content: str, source: str, priority: float = 0.5,
        metadata: dict[str, Any] | None = None, operation_id: str | None = None,
    ) -> WorkingItem:
        content, source = content.strip(), source.strip()
        if not content or not source:
            raise ValueError("Текст и источник обязательны")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Метаданные рабочего элемента должны быть словарём")
        self._validate_priority(priority)
        if operation_id is not None and not operation_id.strip():
            raise ValueError("ID операции добавления не может быть пустым")
        operation_id = operation_id or str(uuid4())
        item_id = str(uuid4())
        event = SystemEvent.create(
            "working_memory.item_added", "working_memory.service",
            "Text added to working memory",
            {"context_id": context_id, "item_id": item_id, "item_type": "text",
             "operation_id": operation_id},
        )
        try:
            row, applied, audit = self.store.create_working_item(
                item_id, context_id, "text", content, source, None,
                priority, metadata or {}, operation_id, event.event_id, event.occurred_at,
            )
        except ValueError as exc:
            if str(exc) == "working item add idempotency conflict":
                raise WorkingMemoryIdempotencyConflictError(str(exc)) from exc
            if "Рабочая память заполнена" in str(exc):
                raise WorkingMemoryCapacityError(str(exc)) from exc
            raise
        if applied:
            data = dict(event.data)
            data["evicted_item_id"] = audit["evicted_item_id"]
            data["capacity_decision"] = audit["decision"]
            self.event_bus.publish(SystemEvent(
                event.event_id, event.event_type, event.source_id, event.message,
                event.occurred_at, data,
            ))
        return WorkingItem(
            **row, add_operation_id=operation_id,
            evicted_item_id=audit["evicted_item_id"], capacity_decision=audit["decision"],
        )

    def add_memory_reference(
        self, context_id: str, memory_id: str, priority: float = 0.5,
        operation_id: str | None = None,
    ) -> WorkingItem:
        self._validate_priority(priority)
        memory = self.memory.get(memory_id)
        source = f"memory:{memory.source}"
        if operation_id is not None and not operation_id.strip():
            raise ValueError("ID операции добавления не может быть пустым")
        operation_id = operation_id or str(uuid4())
        item_id = str(uuid4())
        event = SystemEvent.create(
            "working_memory.memory_referenced", "working_memory.service",
            "Long-term memory referenced in working context",
            {"context_id": context_id, "item_id": item_id, "memory_id": memory_id,
             "operation_id": operation_id},
        )
        try:
            row, applied, audit = self.store.create_working_item(
                item_id, context_id, "memory_reference", memory.content, source, memory_id,
                priority,
                {"memory_type": memory.memory_type, "memory_created_at": memory.created_at},
                operation_id, event.event_id, event.occurred_at,
            )
        except ValueError as exc:
            if str(exc) == "working item add idempotency conflict":
                raise WorkingMemoryIdempotencyConflictError(str(exc)) from exc
            if "Рабочая память заполнена" in str(exc):
                raise WorkingMemoryCapacityError(str(exc)) from exc
            raise
        if applied:
            data = dict(event.data)
            data["evicted_item_id"] = audit["evicted_item_id"]
            data["capacity_decision"] = audit["decision"]
            self.event_bus.publish(SystemEvent(
                event.event_id, event.event_type, event.source_id, event.message,
                event.occurred_at, data,
            ))
        return WorkingItem(
            **row, add_operation_id=operation_id,
            evicted_item_id=audit["evicted_item_id"], capacity_decision=audit["decision"],
        )

    def add_operations(self, context_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        return self.store.list_working_item_add_audit(context_id, limit)

    def list_items(self, context_id: str, status: str | None = None) -> list[WorkingItem]:
        if status is not None and status not in self.ITEM_STATUSES:
            raise ValueError(f"Недопустимый статус рабочего элемента: {status}")
        return [WorkingItem(**row) for row in self.store.list_working_items(context_id, status)]

    def get_item(self, item_id: str) -> WorkingItem:
        return WorkingItem(**self.store.get_working_item(item_id))

    def routes(self, item_id: str | None = None) -> list[dict[str, Any]]:
        return self.store.working_routes(item_id)

    def focus(self, item_id: str) -> WorkingItem:
        row = self.store.focus_working_item(item_id)
        self._emit("working_memory.focus_changed", "working_memory.service",
                   "Manual working-memory focus changed",
                   {"context_id": row["context_id"], "item_id": item_id, "focus_source": "manual"})
        return WorkingItem(**row)

    def clear_focus(self, context_id: str, source: str) -> WorkingItem | None:
        source = source.strip()
        if not source:
            raise ValueError("Источник очистки фокуса обязателен")
        row = self.store.clear_working_item_focus(context_id)
        self._emit(
            "working_memory.focus_cleared", "working_memory.service",
            "Working-memory focus explicitly cleared",
            {"context_id": context_id, "item_id": row["item_id"] if row else None, "source": source},
        )
        return WorkingItem(**row) if row is not None else None

    def set_priority(self, item_id: str, priority: float) -> WorkingItem:
        self._validate_priority(priority)
        item = WorkingItem(**self.store.update_working_item_priority(item_id, priority))
        self._emit(
            "working_memory.item_priority_changed", "working_memory.service",
            "Working-memory item priority changed",
            {"context_id": item.context_id, "item_id": item_id, "priority": priority},
        )
        return item

    def remove_item(self, item_id: str) -> WorkingItem:
        row = self.store.remove_working_item(item_id)
        self._emit("working_memory.item_removed", "working_memory.service",
                   "Item removed from active working memory", {"context_id": row["context_id"], "item_id": item_id})
        return WorkingItem(**row)

    def route_item(self, item_id: str, destination_component_id: str, rationale: str) -> dict[str, Any]:
        rationale = rationale.strip()
        if not rationale:
            raise ValueError("Укажи основание маршрутизации")
        destination = self.registry.get(destination_component_id)
        row = self.store.get_working_item(item_id)
        context = self.get_context(row["context_id"])
        if context.status != "active" or row["status"] != "active":
            raise ValueError("Маршрутизировать можно только активный элемент активного контекста")
        event = SystemEvent.create(
            "working_memory.route_requested", "working_memory.service",
            f"Working-memory item routed to {destination.component_id}",
            {"route_id": str(uuid4()), "item_id": item_id, "context_id": context.context_id,
             "destination_component_id": destination.component_id, "rationale": rationale},
        )
        route = self.store.create_working_route(
            event.data["route_id"], item_id, destination.component_id, rationale, event.event_id,
        )
        failures = self.event_bus.publish(event)
        if failures:
            self.store.update_working_route_status(route["route_id"], "failed")
            details = "; ".join(
                f"{failure.handler_name}: {failure.exception_type}: {failure.message}"
                for failure in failures
            )
            raise RuntimeError(
                f"Запрос маршрутизации сохранён, но публикация завершилась с ошибкой: {details}"
            )
        return self.store.update_working_route_status(route["route_id"], "emitted")

    @staticmethod
    def _validate_priority(priority: float) -> None:
        if not isinstance(priority, (int, float)) or not 0.0 <= float(priority) <= 1.0:
            raise ValueError("Приоритет должен быть числом от 0 до 1")

    def _emit(self, event_type: str, source_id: str, message: str, data: dict[str, Any]) -> None:
        self.event_bus.publish(SystemEvent.create(event_type, source_id, message, data))
