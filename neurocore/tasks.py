"""Persistent task lifecycle and interruption tracking."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.storage.sqlite_store import SQLiteStore


@dataclass(frozen=True, slots=True)
class Task:
    task_id: str
    title: str
    description: str
    status: str
    priority: float
    source: str
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    metadata: dict[str, Any]
    goal_id: str | None = None
    goal_link_source: str | None = None
    goal_linked_at: str | None = None


@dataclass(frozen=True, slots=True)
class TaskInterruption:
    interruption_id: str
    task_id: str
    reason: str
    source: str
    status: str
    occurred_at: str
    resolved_at: str | None


class TaskService:
    """Stores explicitly declared user tasks separately from working memory.

    This is a persistent task ledger, not an autonomous goal planner or an
    attention mechanism. Tasks are never inferred from prompts or contexts;
    callers create them explicitly with provenance. Interruptions are durable
    records; resuming a task closes its latest open interruption rather than
    deleting its history.
    """

    COMPONENT_ID = "tasks.task_service"
    STATUSES = frozenset({"pending", "active", "paused", "completed", "cancelled"})

    def __init__(self, store: SQLiteStore, event_bus: EventBus) -> None:
        self.store = store
        self.event_bus = event_bus

    def create_task(self, title: str, source: str, description: str = "",
                    priority: float = 0.5,
                    metadata: dict[str, Any] | None = None) -> Task:
        title, source = title.strip(), source.strip()
        if not title or not source:
            raise ValueError("Название задачи и источник обязательны")
        self._validate_priority(priority)
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Метаданные задачи должны быть словарём")
        row = self.store.create_task(
            str(uuid4()), title, description.strip(), source, float(priority), metadata or {},
        )
        task = Task(**row)
        self._emit("task.created", task, "Создана задача")
        return task

    def get_task(self, task_id: str) -> Task:
        return Task(**self.store.get_task(task_id))

    def list_tasks(self, status: str | None = None, limit: int = 100) -> list[Task]:
        if status is not None and status not in self.STATUSES:
            raise ValueError("Недопустимый статус задачи")
        return [Task(**row) for row in self.store.list_tasks(status, limit)]

    def activate(self, task_id: str) -> Task:
        current = self.get_task(task_id)
        if current.status != "pending":
            raise ValueError("Активировать можно только ожидающую задачу; приостановленную нужно возобновить")
        task = Task(**self.store.update_task_status(task_id, "active"))
        self._emit("task.activated", task, "Задача активирована")
        return task

    def interrupt(self, task_id: str, reason: str, source: str) -> TaskInterruption:
        reason, source = reason.strip(), source.strip()
        if not reason or not source:
            raise ValueError("Причина прерывания и источник обязательны")
        task = self.get_task(task_id)
        if task.status != "active":
            raise ValueError("Прервать можно только активную задачу")
        row = self.store.create_task_interruption(str(uuid4()), task_id, reason, source)
        interruption = TaskInterruption(**row)
        task = self.get_task(task_id)
        self._emit("task.interrupted", task, "Задача приостановлена", {
            "interruption_id": interruption.interruption_id,
            "reason": interruption.reason,
            "source": interruption.source,
        })
        return interruption

    def resume(self, task_id: str) -> Task:
        task_row, interruption = self.store.resume_task(task_id)
        task = Task(**task_row)
        self._emit("task.resumed", task, "Задача возобновлена", {
            "interruption_id": interruption["interruption_id"],
            "interruption_status": interruption["status"],
        })
        return task

    def complete(self, task_id: str) -> Task:
        current = self.get_task(task_id)
        if current.status != "active":
            raise ValueError("Завершить можно только активную задачу")
        task = Task(**self.store.update_task_status(task_id, "completed"))
        self._emit("task.completed", task, "Задача завершена")
        return task

    def cancel(self, task_id: str) -> Task:
        current = self.get_task(task_id)
        if current.status in {"completed", "cancelled"}:
            raise ValueError("Задача уже завершена")
        task = Task(**self.store.cancel_task(task_id))
        self._emit("task.cancelled", task, "Задача отменена")
        return task

    def attach_context(self, task_id: str, context_id: str) -> dict[str, Any]:
        self.get_task(task_id)
        current_context = self.store.get_working_context(context_id)
        if current_context.get("task_id") not in {None, task_id}:
            raise ValueError("Рабочий контекст уже связан с другой задачей")
        context = self.store.assign_context_task(context_id, task_id)
        self._emit("task.context_attached", self.get_task(task_id), "Рабочий контекст связан с задачей", {
            "context_id": context_id,
        })
        return context

    def detach_context(self, context_id: str) -> dict[str, Any]:
        previous = self.store.get_working_context(context_id)
        context = self.store.assign_context_task(context_id, None)
        if previous.get("task_id"):
            task = self.get_task(previous["task_id"])
            self._emit("task.context_detached", task, "Рабочий контекст отвязан от задачи", {
                "context_id": context_id,
            })
        return context

    def assign_goal(self, task_id: str, goal_id: str, source: str) -> Task:
        source = source.strip()
        if not source:
            raise ValueError("Источник назначения цели обязателен")
        task = self.get_task(task_id)
        updated = Task(**self.store.assign_task_goal(task_id, goal_id, source))
        self._emit("task.goal_assigned", updated, "Задаче назначена цель", {
            "previous_goal_id": task.goal_id,
            "goal_id": goal_id,
            "source": source,
        })
        return updated

    def unassign_goal(self, task_id: str, source: str) -> Task:
        source = source.strip()
        if not source:
            raise ValueError("Источник снятия цели обязателен")
        task = self.get_task(task_id)
        if task.goal_id is None:
            raise ValueError("У задачи нет назначенной цели")
        updated = Task(**self.store.unassign_task_goal(task_id))
        self._emit("task.goal_unassigned", updated, "Цель снята с задачи", {
            "previous_goal_id": task.goal_id,
            "source": source,
        })
        return updated

    def interruptions(self, task_id: str) -> list[TaskInterruption]:
        return [TaskInterruption(**row) for row in self.store.task_interruptions(task_id)]

    @staticmethod
    def _validate_priority(priority: float) -> None:
        if isinstance(priority, bool) or not isinstance(priority, (int, float)):
            raise ValueError("Приоритет должен быть числом от 0 до 1")
        if not math.isfinite(float(priority)) or not 0.0 <= float(priority) <= 1.0:
            raise ValueError("Приоритет должен быть числом от 0 до 1")

    def _emit(self, event_type: str, task: Task, message: str,
              extra: dict[str, Any] | None = None) -> None:
        data = {"task_id": task.task_id, "status": task.status, "priority": task.priority}
        if extra:
            data.update(extra)
        self.event_bus.publish(SystemEvent.create(
            event_type, self.COMPONENT_ID, message, data,
        ))
