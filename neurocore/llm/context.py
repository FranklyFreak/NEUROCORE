"""Read-only, bounded snapshots assembled only through public core services."""
from __future__ import annotations

from dataclasses import dataclass, replace
import json
from typing import Any


@dataclass(frozen=True)
class ContextSnapshot:
    system_identity: dict[str, Any]
    system_state: dict[str, Any]
    current_context: dict[str, Any] | None
    working_items: tuple[dict[str, Any], ...]
    task: dict[str, Any] | None
    goal: dict[str, Any] | None
    retrieved_memories: tuple[dict[str, Any], ...]
    associations: tuple[dict[str, Any], ...]
    concept_evidence: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "system_identity": self.system_identity,
            "system_state": self.system_state,
            "current_context": self.current_context,
            "working_items": list(self.working_items),
            "task": self.task,
            "goal": self.goal,
            "retrieved_memories": list(self.retrieved_memories),
            "associations": list(self.associations),
            "concept_evidence": list(self.concept_evidence),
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

    def build(self, query: str, *, max_chars: int | None = None) -> ContextSnapshot:
        query = query.strip()
        current = self.runtime.working_memory.get_current_context()
        from neurocore import __version__
        provider = getattr(self.runtime, "chronicle_provider", None)
        provider_config = getattr(provider, "config", None)
        model_tag = getattr(provider_config, "model", None) or None
        profile_facts = []
        try:
            for memory in self.runtime.memory.list(memory_type="semantic", limit=200):
                tags = set(getattr(memory, "tags", ()))
                metadata = getattr(memory, "metadata", {})
                claim = metadata.get("dialogue_claim", {}) if isinstance(metadata, dict) else {}
                if "user_confirmed" not in tags or not isinstance(claim, dict):
                    continue
                subject = str(claim.get("subject", "")).casefold().strip()
                predicate = str(claim.get("predicate", "")).casefold().strip()
                if subject in {"user", "пользователь", "я", "speaker", "пользователь системы"} or predicate in {
                    "user_name", "имя пользователя", "name", "роль пользователя", "creator_role",
                }:
                    profile_facts.append({
                        "memory_id": memory.memory_id,
                        "claim": claim,
                        "source": memory.source,
                        "content": self._clip(memory.content)[:500],
                    })
                    if len(profile_facts) >= 12:
                        break
        except Exception:
            profile_facts = []
        system_identity = {
            "platform": "NEUROCORE",
            "platform_version": __version__,
            "agent_name": "Хроника",
            "agent_role": "виртуальный когнитивный агент, работающий внутри NEUROCORE",
            "model_tag": model_tag,
            "user_profile": profile_facts,
            "identity_rules": [
                "Используй сведения о пользователе только из user_profile и только при наличии подтверждённой записи.",
                "Если профиль не содержит имени или роли, прямо скажи, что эти сведения пока неизвестны.",
                "Не выводи личность или роль пользователя из имени аккаунта, контекста разработки или догадок.",
                "Хроника — имя агента, а не название языковой модели.",
                "NEUROCORE — когнитивная платформа, а не имя агента.",
                "model_tag — технический идентификатор подключённой модели, а не имя агента.",
                "Версия платформы из system_identity является актуальной; старые записи памяти могут описывать прошлые версии.",
            ],
        }
        active_contexts = self.runtime.working_memory.list_contexts("active")[:10]
        active_goals = self.runtime.goals.list_goals(status="active", limit=10)
        recent_tasks = self.runtime.tasks.list_tasks(limit=20)
        open_tasks = [task for task in recent_tasks if task.status in {"pending", "active", "paused"}][:10]
        concepts = self.runtime.knowledge.list_concepts(limit=20)
        components = self.runtime.registry.all()
        pending_memory_candidates = self.runtime.memory_candidate_query.list_pending_records(limit=10)
        system_state = {
            "pending_dialogue_memory_candidates": [
                {
                    "candidate_id": item["candidate_id"],
                    "message_id": item["message_id"],
                    "source": item["source"],
                    "memory_type": item["memory_type"],
                    "content": self._clip(item["content"])[:600],
                    "status": item["status"],
                    "structured_claim": {
                        "subject": self._clip(item["structured_claim"].get("subject", ""))[:100],
                        "predicate": self._clip(item["structured_claim"].get("predicate", ""))[:100],
                        "object": self._clip(item["structured_claim"].get("object", ""))[:300],
                        "claim_type": item["structured_claim"].get("claim_type"),
                        "polarity": item["structured_claim"].get("polarity"),
                        "temporal_marker": item["structured_claim"].get("temporal_marker"),
                        "confidence": item["structured_claim"].get("confidence"),
                        "reported_at": item["structured_claim"].get("reported_at"),
                        "extraction_method": item["structured_claim"].get("extraction_method"),
                        "supersedes_memory_ids": list(item["structured_claim"].get("supersedes_memory_ids", []))[:10],
                    },
                    "duplicate_memory_ids": list(item["duplicate_memory_ids"][:10]),
                    "possible_conflict_memory_ids": list(item["possible_conflict_memory_ids"][:10]),
                    "created_at": item["created_at"],
                }
                for item in pending_memory_candidates
            ],
            "active_contexts": [
                {"context_id": item.context_id, "name": self._clip(item.name),
                 "capacity": item.capacity, "task_id": item.task_id}
                for item in active_contexts
            ],
            "active_goals": [
                {"goal_id": item.goal_id, "title": self._clip(item.title),
                 "status": item.status, "parent_goal_id": item.parent_goal_id}
                for item in active_goals
            ],
            "open_tasks": [
                {"task_id": item.task_id, "title": self._clip(item.title),
                 "status": item.status, "priority": item.priority, "goal_id": item.goal_id}
                for item in open_tasks
            ],
            "registered_concepts": [
                {"concept_id": item.concept_id, "canonical_name": self._clip(item.canonical_name),
                 "description": self._clip(item.description), "source": item.source}
                for item in concepts
            ],
            "registered_components": [
                {"component_id": item.component_id, "name": self._clip(item.name),
                 "area": item.area, "component_type": item.component_type}
                for item in components[:60]
            ],
        }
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

        lexical_memories = self.runtime.memory.search(
            query, limit=self.memory_limit
        ) if query else []
        ranked: dict[str, dict[str, Any]] = {}
        for memory in lexical_memories:
            ranked[memory.memory_id] = {
                "memory": memory,
                "methods": ["lexical"],
                "semantic_score": None,
            }

        retrieval_diagnostics = {
            "lexical": "completed" if query else "skipped_empty_query",
            "semantic": "not_loaded",
        }
        system_state["retrieval_diagnostics"] = retrieval_diagnostics
        semantic_provider = getattr(self.runtime.semantic_memory, "provider", None)
        if query and bool(getattr(semantic_provider, "is_loaded", False)):
            try:
                semantic_hits = self.runtime.semantic_memory.search(
                    query, limit=self.memory_limit, update_index=False,
                )
                retrieval_diagnostics["semantic"] = "completed"
                for hit in semantic_hits:
                    memory = hit.memory
                    entry = ranked.get(memory.memory_id)
                    if entry is None:
                        ranked[memory.memory_id] = {
                            "memory": memory,
                            "methods": ["semantic"],
                            "semantic_score": float(hit.score),
                        }
                    else:
                        entry["methods"].append("semantic")
                        entry["semantic_score"] = float(hit.score)
            except Exception as exc:
                # A stale/unavailable vector index must not take down ordinary chat.
                retrieval_diagnostics["semantic"] = (
                    f"unavailable: {type(exc).__name__}: {str(exc)[:240]}"
                )

        # Expand exactly one graph hop from direct lexical/semantic matches.
        base_ids = tuple(ranked.keys())[: self.memory_limit * 2]
        retrieved: list[dict[str, Any]] = []
        associations: list[dict[str, Any]] = []
        concept_evidence: list[dict[str, Any]] = []
        seen_links: set[str] = set()
        for memory_id in base_ids:
            try:
                links = self.runtime.memory.links(memory_id, limit=self.association_limit)
            except Exception as exc:
                retrieval_diagnostics["graph"] = f"unavailable: {type(exc).__name__}: {str(exc)[:200]}"
                links = []
            for link in links:
                if link.link_id in seen_links or len(associations) >= self.association_limit:
                    continue
                seen_links.add(link.link_id)
                associations.append({
                    "link_id": link.link_id, "source_id": link.source_id,
                    "target_id": link.target_id, "relation_kind": link.relation_kind,
                    "rationale": self._clip(link.rationale),
                    "confirmed_use_count": link.confirmed_use_count,
                    "last_confirmed_use_at": link.last_confirmed_use_at,
                })
                neighbour_id = link.target_id if link.source_id == memory_id else link.source_id
                if neighbour_id not in ranked and len(ranked) < self.memory_limit * 3:
                    try:
                        neighbour = self.runtime.memory.get(neighbour_id)
                    except Exception:
                        neighbour = None
                    if neighbour is not None:
                        ranked[neighbour_id] = {
                            "memory": neighbour, "methods": ["graph"],
                            "semantic_score": None, "graph_distance": 1,
                            "via_link_id": link.link_id,
                        }
        try:
            retrieved_ids = set(ranked)
            for item in self.runtime.knowledge.memory_links(memory_ids=list(retrieved_ids)[:100], limit=self.association_limit):
                if item.memory_id not in retrieved_ids or len(concept_evidence) >= self.association_limit:
                    continue
                concept = self.runtime.knowledge.get_concept(item.concept_id)
                relations = self.runtime.knowledge.relations(item.concept_id, limit=self.association_limit)
                concept_evidence.append({
                    "concept_id": concept.concept_id,
                    "canonical_name": self._clip(concept.canonical_name),
                    "memory_id": item.memory_id, "relation_type": item.relation_type,
                    "rationale": self._clip(item.rationale), "source": item.source,
                    "created_at": item.created_at,
                    "concept_relations": [
                        {"relation_id": rel.relation_id, "source_concept_id": rel.source_concept_id,
                         "target_concept_id": rel.target_concept_id, "relation_type": rel.relation_type,
                         "rationale": self._clip(rel.rationale)}
                        for rel in relations[: self.association_limit]
                    ],
                })
            retrieval_diagnostics["graph"] = "completed"
        except Exception as exc:
            retrieval_diagnostics["graph"] = f"unavailable: {type(exc).__name__}: {str(exc)[:200]}"
        memories = [entry["memory"] for entry in ranked.values()]
        for memory in memories[: self.memory_limit * 3]:
            entry = ranked[memory.memory_id]
            retrieved.append({
                "memory_id": memory.memory_id, "memory_type": memory.memory_type,
                "content": self._clip(memory.content), "source": memory.source,
                "created_at": memory.created_at, "tags": list(memory.tags),
                "retrieval_methods": entry["methods"],
                "semantic_score": entry["semantic_score"],
                "graph_distance": entry.get("graph_distance", 0),
                "via_link_id": entry.get("via_link_id"),
            })

        snapshot = ContextSnapshot(
            system_identity=system_identity,
            system_state=system_state,
            current_context=context_data,
            working_items=tuple(working_items),
            task=task_data,
            goal=goal_data,
            retrieved_memories=tuple(retrieved),
            associations=tuple(associations),
            concept_evidence=tuple(concept_evidence),
        )
        return self._fit_snapshot(snapshot, max_chars)

    @staticmethod
    def _fit_snapshot(snapshot: ContextSnapshot, max_chars: int | None) -> ContextSnapshot:
        """Fit optional evidence into a deterministic budget while preserving system identity."""
        if max_chars is None:
            return snapshot
        if not isinstance(max_chars, int) or max_chars < 512:
            raise ValueError("max_chars must be an integer >= 512")

        def serialized_size(value: ContextSnapshot) -> int:
            return len(json.dumps(value.to_dict(), ensure_ascii=False, separators=(",", ":")))

        current = snapshot
        while serialized_size(current) > max_chars:
            if current.concept_evidence:
                current = replace(current, concept_evidence=current.concept_evidence[:-1])
                continue
            if current.associations:
                current = replace(current, associations=current.associations[:-1])
                continue
            # Component topology and aggregate lists are descriptive metadata.
            # Trim them before discarding directly retrieved memory evidence.
            state = dict(current.system_state)
            for key in ("registered_components", "registered_concepts", "open_tasks",
                        "active_goals", "active_contexts", "pending_dialogue_memory_candidates"):
                values = state.get(key)
                if isinstance(values, list) and values:
                    state[key] = values[:-1]
                    current = replace(current, system_state=state)
                    break
            else:
                if current.retrieved_memories:
                    current = replace(current, retrieved_memories=current.retrieved_memories[:-1])
                elif current.working_items:
                    current = replace(current, working_items=current.working_items[:-1])
                elif current.system_identity.get("user_profile"):
                    identity = dict(current.system_identity)
                    identity["user_profile"] = identity["user_profile"][:-1]
                    current = replace(current, system_identity=identity)
                elif current.current_context is not None:
                    current = replace(current, current_context=None)
                elif current.task is not None:
                    current = replace(current, task=None)
                elif current.goal is not None:
                    current = replace(current, goal=None)
                else:
                    break
        return current
