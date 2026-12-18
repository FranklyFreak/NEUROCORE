"""Synchronous event bus. Events represent actions that actually occurred."""
from __future__ import annotations

from dataclasses import dataclass, field
import logging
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


@dataclass(frozen=True, slots=True)
class EventHandlerFailure:
    event_id: str
    handler_name: str
    exception_type: str
    message: str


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

    def publish(self, event: SystemEvent) -> tuple[EventHandlerFailure, ...]:
        """Dispatch to every subscriber and report failures without aborting delivery.

        This isolates subscribers; it does not provide durable delivery or
        exactly-once semantics. Callers that need retry guarantees must use a
        transactional delivery mechanism.
        """
        with self._lock:
            handlers = tuple(self._handlers)
        failures: list[EventHandlerFailure] = []
        for handler in handlers:
            try:
                handler(event)
            except Exception as exc:
                name = getattr(handler, "__qualname__", repr(handler))
                failure = EventHandlerFailure(
                    event_id=event.event_id,
                    handler_name=name,
                    exception_type=type(exc).__name__,
                    message=str(exc),
                )
                failures.append(failure)
                logging.getLogger(__name__).exception(
                    "Event handler %s failed for event %s", name, event.event_id
                )
        return tuple(failures)
