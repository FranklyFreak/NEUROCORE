"""Deterministic, explainable attention over the selected working context."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
import json
from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.storage.sqlite_store import SQLiteStore
from neurocore.working_memory import WorkingMemoryService, WorkingContext, WorkingItem
from neurocore.tasks import TaskService
from neurocore.goals import GoalService
from neurocore.salience import salience_sort_key


@dataclass(frozen=True, slots=True)
class AttentionEvaluation:
    context_id: str | None
    selected_item_id: str | None
    reason: str
    active_work_relevance: bool
    candidates: tuple[dict[str, Any], ...]


@dataclass(frozen=True, slots=True)
class AttentionDecision:
    decision_id: str
    context_id: str
    selected_item_id: str | None
    focus_source: str | None
    reason: str
    focus_changed: bool
    occurred_at: str


class AttentionService:
    """Ranks real active items and changes focus only inside the selected context.

    The service has no scheduler. It reacts synchronously to explicit state
    changes and can also be asked to recompute directly.
    """

    COMPONENT_ID = "attention.attention_service"
    _WORKING_MEMORY_EVENTS = frozenset({
        "working_memory.item_added",
        "working_memory.memory_referenced",
        "working_memory.item_removed",
        "working_memory.item_priority_changed",
        "working_memory.focus_changed",
        "working_memory.focus_cleared",
        "working_memory.current_context_selected",
        "working_memory.current_context_cleared",
    })

    def __init__(
        self, store: SQLiteStore, event_bus: EventBus,
        working_memory: WorkingMemoryService, tasks: TaskService, goals: GoalService,
    ) -> None:
        self.store = store
        self.event_bus = event_bus
        self.working_memory = working_memory
        self.tasks = tasks
        self.goals = goals
        self.enabled = self.store._connection.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memory_state'"
        ).fetchone() is not None
        if self.enabled:
            self.event_bus.subscribe(self._handle_event)

    def evaluate(self, context_id: str | None = None) -> AttentionEvaluation:
        if not self.enabled:
            raise RuntimeError("AttentionService требует schema 13")
        current = self.working_memory.get_current_context()
        if current is None:
            if context_id is not None:
                raise ValueError("Нет выбранного текущего рабочего контекста")
            return AttentionEvaluation(None, None, "no_current_context", False, ())
        if context_id is not None and context_id != current.context_id:
            raise ValueError("AttentionService работает только с выбранным текущим контекстом")
        context = current
        if context.status != "active":
            raise ValueError("Текущий рабочий контекст не активен")

        relevance = self._active_work_relevance(context)
        items = self.working_memory.list_items(context.context_id, "active")
        candidates = []
        for item in items:
            candidates.append({
                "item_id": item.item_id,
                "manual_override": item.focus_source == "manual",
                "legacy_focus": item.focus_source == "legacy",
                "active_work_relevance": relevance,
                "priority": float(item.priority),
                "updated_at": item.updated_at,
                "created_at": item.created_at,
                "focus_source": item.focus_source,
            })
        candidates.sort(key=self._sort_key)

        manual = next((item for item in candidates if item["manual_override"]), None)
        legacy = next((item for item in candidates if item["legacy_focus"]), None)
        if manual is not None:
            selected, reason = manual["item_id"], "manual_override_preserved"
        elif legacy is not None:
            selected, reason = legacy["item_id"], "legacy_focus_protected"
        elif candidates:
            selected, reason = candidates[0]["item_id"], "highest_salience"
        else:
            selected, reason = None, "no_active_candidates"
        return AttentionEvaluation(
            context.context_id, selected, reason, relevance, tuple(candidates),
        )

    def recompute(self, reason: str = "explicit_recompute") -> AttentionDecision | None:
        if not self.enabled:
            raise RuntimeError("AttentionService требует schema 13")
        current = self.working_memory.get_current_context()
        if current is None:
            return None
        evaluation = self.evaluate(current.context_id)
        decision_source = "explicit_recompute" if reason == "explicit_recompute" else "state_change"
        occurred_at = datetime.now(timezone.utc).isoformat()
        result = self.store.apply_attention_decision(
            str(uuid4()), current.context_id, evaluation.selected_item_id,
            decision_source, evaluation.reason,
            json.dumps(list(evaluation.candidates), ensure_ascii=False, sort_keys=True),
            occurred_at,
        )
        decision = AttentionDecision(**result)
        self.event_bus.publish(SystemEvent.create(
            "attention.decision_recorded", self.COMPONENT_ID,
            "Attention decision recorded",
            {
                "decision_id": decision.decision_id,
                "context_id": decision.context_id,
                "selected_item_id": decision.selected_item_id,
                "reason": decision.reason,
                "decision_source": decision_source,
            },
        ))
        if decision.focus_changed:
            self.event_bus.publish(SystemEvent.create(
                "attention.focus_changed", self.COMPONENT_ID,
                "Working-memory automatic focus changed",
                {
                    "decision_id": decision.decision_id,
                    "context_id": decision.context_id,
                    "item_id": decision.selected_item_id,
                    "focus_source": decision.focus_source,
                },
            ))
        return decision

    def decisions(self, context_id: str | None = None, limit: int = 100) -> list[dict[str, Any]]:
        if not self.enabled:
            raise RuntimeError("AttentionService требует schema 13")
        return self.store.list_attention_decisions(context_id, limit)

    def _active_work_relevance(self, context: WorkingContext) -> bool:
        if context.task_id is None:
            return False
        try:
            task = self.tasks.get_task(context.task_id)
        except KeyError:
            return False
        if task.status == "active":
            return True
        if task.goal_id is None:
            return False
        try:
            goal = self.goals.get_goal(task.goal_id)
        except KeyError:
            return False
        return goal.status == "active"

    @staticmethod
    def _sort_key(candidate: dict[str, Any]) -> tuple[Any, ...]:
        return salience_sort_key(
            manual_override=candidate["manual_override"],
            active_work_relevance=candidate["active_work_relevance"],
            priority=candidate["priority"],
            updated_at=candidate["updated_at"],
            created_at=candidate["created_at"],
            item_id=candidate["item_id"],
        )

    def _handle_event(self, event: SystemEvent) -> None:
        if event.source_id == self.COMPONENT_ID or event.event_type.startswith("attention."):
            return
        if not (
            event.event_type in self._WORKING_MEMORY_EVENTS
            or event.event_type.startswith("task.")
            or event.event_type.startswith("goal.")
        ):
            return
        current = self.working_memory.get_current_context()
        if current is None:
            return
        event_context_id = event.data.get("context_id")
        if event_context_id is not None and event_context_id != current.context_id:
            return
        if event.event_type.startswith("task.") and event_context_id is None:
            task_id = event.data.get("task_id")
            if task_id is not None and task_id != current.task_id:
                return
        if event.event_type.startswith("goal."):
            if current.task_id is None:
                return
            try:
                linked_task = self.tasks.get_task(current.task_id)
            except KeyError:
                return
            goal_id = event.data.get("goal_id")
            if goal_id is not None and goal_id != linked_task.goal_id:
                return
        self.recompute("state_change:" + event.event_type)
