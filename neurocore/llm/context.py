"""Read-only, bounded snapshots assembled only through public core services."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class ContextSnapshot:
    current_context: dict[str, Any] | None
    working_items: tuple[dict[str, Any], ...]
    task: dict[str, Any] | None
    goal: dict[str, Any] | None
    retrieved_memories: tuple[dict[str, Any], ...]
    associations: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "current_context": self.current_context,
            "working_items": list(self.working_items),
            "task": self.task,
            "goal": self.goal,
            "retrieved_memories": list(self.retrieved_memories),
            "associations": list(self.associations),
        }


class CognitiveContextBuilder:
    """Builds a read-only model input; it never creates or updates cognitive state."""

    def __init__(
        self, runtime, *, memory_limit: int = 5, item_limit: int = 50,
        association_limit: int = 20, text_limit: int = 4000,
    ) -> None:
        for name, value, maximum in (
            ("memory_limit", memory_limit, 20),
            ("item_limit", item_limit, 100),
            ("association_limit", association_limit, 100),
            ("text_limit", text_limit, 20000),
        ):
            if not isinstance(value, int) or value < 1 or value > maximum:
                raise ValueError(f"{name} must be between 1 and {maximum}")
        self.runtime = runtime
        self.memory_limit = memory_limit
        self.item_limit = item_limit
        self.association_limit = association_limit
        self.text_limit = text_limit

    def _clip(self, value: str) -> str:
        value = str(value)
        if len(value) <= self.text_limit:
            return value
        return value[: self.text_limit] + "…"

    def build(self, query: str) -> ContextSnapshot:
        query = query.strip()
        current = self.runtime.working_memory.get_current_context()
        context_data = None
        working_items: list[dict[str, Any]] = []
        task_data = None
        goal_data = None

        if current is not None:
            context_data = {
                "context_id": current.context_id,
                "name": self._clip(current.name),
                "status": current.status,
                "capacity": current.capacity,
                "task_id": current.task_id,
            }
            items = self.runtime.working_memory.list_items(current.context_id, "active")
            items.sort(key=lambda item: (item.position, item.item_id))
            for item in items[: self.item_limit]:
                working_items.append({
                    "item_id": item.item_id,
                    "item_type": item.item_type,
                    "content": self._clip(item.content),
                    "source": item.source,
                    "memory_id": item.memory_id,
                    "priority": item.priority,
                    "focused": item.focused,
                    "focus_source": item.focus_source,
                    "created_at": item.created_at,
                    "updated_at": item.updated_at,
                })
            if current.task_id:
                try:
                    task = self.runtime.tasks.get_task(current.task_id)
                except KeyError:
                    task = None
                if task is not None:
                    task_data = {
                        "task_id": task.task_id,
                        "title": self._clip(task.title),
                        "description": self._clip(task.description),
                        "status": task.status,
                        "priority": task.priority,
                        "goal_id": task.goal_id,
                    }
                    if task.goal_id:
                        try:
                            goal = self.runtime.goals.get_goal(task.goal_id)
                        except KeyError:
                            goal = None
                        if goal is not None:
                            goal_data = {
                                "goal_id": goal.goal_id,
                                "title": self._clip(goal.title),
                                "description": self._clip(goal.description),
                                "desired_outcome": self._clip(goal.desired_outcome),
                                "status": goal.status,
                            }

        memories = self.runtime.memory.search(query, limit=self.memory_limit) if query else []
        retrieved: list[dict[str, Any]] = []
        associations: list[dict[str, Any]] = []
        seen_links: set[str] = set()
        for memory in memories:
            retrieved.append({
                "memory_id": memory.memory_id,
                "memory_type": memory.memory_type,
                "content": self._clip(memory.content),
                "source": memory.source,
                "created_at": memory.created_at,
                "tags": list(memory.tags),
            })
            for link in self.runtime.memory.links(memory.memory_id):
                if link.link_id in seen_links or len(associations) >= self.association_limit:
                    continue
                seen_links.add(link.link_id)
                associations.append({
                    "link_id": link.link_id,
                    "source_id": link.source_id,
                    "target_id": link.target_id,
                    "relation_kind": link.relation_kind,
                    "rationale": self._clip(link.rationale),
                    "confirmed_use_count": link.confirmed_use_count,
                    "last_confirmed_use_at": link.last_confirmed_use_at,
                })

        return ContextSnapshot(
            current_context=context_data,
            working_items=tuple(working_items),
            task=task_data,
            goal=goal_data,
            retrieved_memories=tuple(retrieved),
            associations=tuple(associations),
        )
