"""Explicit, persistent goal hierarchy separate from task execution."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any
from uuid import UUID, uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.storage.sqlite_store import SQLiteStore


@dataclass(frozen=True, slots=True)
class Goal:
    goal_id: str
    title: str
    description: str
    desired_outcome: str
    status: str
    parent_goal_id: str | None
    source: str
    created_at: str
    updated_at: str
    started_at: str | None
    finished_at: str | None
    metadata: dict[str, Any]


class StaleGoalTransitionError(ValueError):
    """Raised when a goal changed since the caller's expected status."""


class GoalIdempotencyConflictError(ValueError):
    """Raised when an operation ID is reused with a different payload."""


class GoalService:
    COMPONENT_ID = "goals.goal_service"
    STATUSES = frozenset({"pending", "active", "paused", "completed", "cancelled"})
    TERMINAL = frozenset({"completed", "cancelled"})
    TRANSITIONS = {
        ("pending", "activate"): "active",
        ("pending", "cancel"): "cancelled",
        ("active", "pause"): "paused",
        ("active", "complete"): "completed",
        ("active", "cancel"): "cancelled",
        ("paused", "resume"): "active",
        ("paused", "cancel"): "cancelled",
    }

    def __init__(self, store: SQLiteStore, event_bus: EventBus) -> None:
        self.store = store
        self.event_bus = event_bus

    def create_goal(self, title: str, source: str, description: str = "",
                    desired_outcome: str = "", parent_goal_id: str | None = None,
                    metadata: dict[str, Any] | None = None) -> Goal:
        title, source = title.strip(), source.strip()
        if not title or not source:
            raise ValueError("Название цели и источник обязательны")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Метаданные цели должны быть словарём")
        if parent_goal_id is not None:
            parent = self.get_goal(parent_goal_id)
            if parent.status in self.TERMINAL:
                raise ValueError("Нельзя добавить дочернюю цель к завершённой цели")
        row = self.store.create_goal(
            str(uuid4()), title, description.strip(), desired_outcome.strip(),
            parent_goal_id, source, metadata or {},
        )
        goal = Goal(**row)
        self._emit("goal.created", goal, "Создана цель", {
            "parent_goal_id": goal.parent_goal_id, "source": source,
        })
        return goal

    def get_goal(self, goal_id: str) -> Goal:
        return Goal(**self.store.get_goal(goal_id))

    def list_goals(self, status: str | None = None, parent_goal_id: str | None = None,
                   limit: int = 100) -> list[Goal]:
        if status is not None and status not in self.STATUSES:
            raise ValueError("Недопустимый статус цели")
        goals = self.store.list_goals(status, limit)
        if parent_goal_id is not None:
            goals = [goal for goal in goals if goal["parent_goal_id"] == parent_goal_id]
        return [Goal(**row) for row in goals]

    def children(self, goal_id: str) -> list[Goal]:
        return [Goal(**row) for row in self.store.goal_children(goal_id)]

    def update_goal(self, goal_id: str, source: str, title: str | None = None,
                    description: str | None = None, desired_outcome: str | None = None,
                    metadata: dict[str, Any] | None = None) -> Goal:
        source = source.strip()
        if not source:
            raise ValueError("Источник изменения цели обязателен")
        current = self.get_goal(goal_id)
        if current.status in self.TERMINAL:
            raise ValueError("Завершённую цель нельзя редактировать")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError("Метаданные цели должны быть словарём")
        new_title = current.title if title is None else title.strip()
        if not new_title:
            raise ValueError("Название цели обязательно")
        row = self.store.update_goal(
            goal_id, new_title,
            current.description if description is None else description.strip(),
            current.desired_outcome if desired_outcome is None else desired_outcome.strip(),
            current.metadata if metadata is None else metadata,
        )
        goal = Goal(**row)
        self._emit("goal.updated", goal, "Цель изменена", {"actor": source})
        return goal

    def activate(self, goal_id: str, source: str, rationale: str,
                 operation_id: str, expected_status: str = "pending") -> Goal:
        return self._transition(goal_id, "activate", source, rationale, operation_id, expected_status)

    def pause(self, goal_id: str, source: str, rationale: str,
              operation_id: str, expected_status: str = "active") -> Goal:
        return self._transition(goal_id, "pause", source, rationale, operation_id, expected_status)

    def resume(self, goal_id: str, source: str, rationale: str,
               operation_id: str, expected_status: str = "paused") -> Goal:
        return self._transition(goal_id, "resume", source, rationale, operation_id, expected_status)

    def complete(self, goal_id: str, source: str, rationale: str,
                 operation_id: str, expected_status: str = "active") -> Goal:
        return self._transition(goal_id, "complete", source, rationale, operation_id, expected_status)

    def cancel(self, goal_id: str, source: str, rationale: str,
                operation_id: str, expected_status: str) -> Goal:
        return self._transition(goal_id, "cancel", source, rationale, operation_id, expected_status)

    def status_audit(self, goal_id: str) -> list[dict[str, Any]]:
        return self.store.goal_status_audit(goal_id)

    def _transition(self, goal_id: str, action: str, source: str, rationale: str,
                    operation_id: str, expected_status: str) -> Goal:
        source, rationale = source.strip(), rationale.strip()
        if not source or not rationale:
            raise ValueError("Источник и обоснование перехода обязательны")
        try:
            operation_id = str(UUID(operation_id))
        except (TypeError, ValueError, AttributeError) as exc:
            raise ValueError("operation_id должен быть UUID") from exc
        new_status = self.TRANSITIONS.get((expected_status, action))
        if new_status is None:
            raise ValueError(f"Недопустимый переход цели: {expected_status} → {action}")
        if new_status in self.TERMINAL:
            nonterminal_children = [
                child for child in self.children(goal_id) if child.status not in self.TERMINAL
            ]
            if nonterminal_children:
                raise ValueError("Нельзя завершить цель, пока есть незавершённые дочерние цели")
        try:
            row, applied = self.store.transition_goal(
                goal_id, expected_status, new_status, source, rationale,
                operation_id, str(uuid4()),
            )
        except ValueError as exc:
            if str(exc) == "stale goal status":
                raise StaleGoalTransitionError(str(exc)) from exc
            if str(exc) == "goal transition idempotency conflict":
                raise GoalIdempotencyConflictError(str(exc)) from exc
            raise
        goal = Goal(**row)
        if applied:
            self._emit("goal.status_changed", goal, "Изменён статус цели", {
                "previous_status": expected_status, "new_status": new_status,
                "actor": source, "rationale": rationale, "operation_id": operation_id,
            })
        return goal

    def _emit(self, event_type: str, goal: Goal, message: str,
              extra: dict[str, Any] | None = None) -> None:
        data = {"goal_id": goal.goal_id, "status": goal.status}
        if extra:
            data.update(extra)
        self.event_bus.publish(SystemEvent.create(
            event_type, self.COMPONENT_ID, message, data,
        ))
