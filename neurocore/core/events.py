"""Synchronous event bus. Events represent actions that actually occurred."""
from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from threading import RLock
from typing import Any, Callable
from uuid import uuid4


@dataclass(frozen=True, slots=True)
class SystemEvent:
    event_id: str
    event_type: str
    source_id: str
    message: str
    occurred_at: str
    data: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def create(
        cls,
        event_type: str,
        source_id: str,
        message: str,
        data: dict[str, Any] | None = None,
    ) -> "SystemEvent":
        return cls(
            event_id=str(uuid4()),
            event_type=event_type,
            source_id=source_id,
            message=message,
            occurred_at=datetime.now(timezone.utc).isoformat(),
            data=data or {},
        )


EventHandler = Callable[[SystemEvent], None]


class EventBus:
    """In-process event dispatcher; handlers run synchronously in registration order."""

    def __init__(self) -> None:
        self._handlers: list[EventHandler] = []
        self._lock = RLock()

    def subscribe(self, handler: EventHandler) -> None:
        with self._lock:
            if handler not in self._handlers:
                self._handlers.append(handler)

    def unsubscribe(self, handler: EventHandler) -> None:
        with self._lock:
            if handler in self._handlers:
                self._handlers.remove(handler)

    def publish(self, event: SystemEvent) -> None:
        with self._lock:
            handlers = tuple(self._handlers)
        for handler in handlers:
            handler(event)
