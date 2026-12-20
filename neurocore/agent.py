"""Policy-gated, one-action-at-a-time Chronicle agent controller."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from dataclasses import dataclass
from threading import Event, RLock
from uuid import uuid4

from neurocore.llm.service import LLMService
from neurocore.core.tracing import component_call


class AgentPolicyError(RuntimeError):
    """Raised when an agent action violates the explicit capability policy."""


@dataclass(frozen=True, slots=True)
class ActionProposal:
    proposal_id: str
    action_type: str
    arguments: dict
    intent: str
    rationale: str
    expected_effect: str
    risk: str


class AgentController:
    """Converts model-proposed JSON into explicit, confirmed Runtime operations.

    The model has no callable tools or persistence handle. Only this allowlisted
    controller can dispatch approved proposals to existing Runtime services.
    """

    COMPONENT_ID = "agent.controller"
    SOURCE = "agent:chronicle"
    ACTIONS = {
        "goal.create", "goal.update", "goal.transition",
        "task.create", "task.transition", "task.assign_goal", "task.unassign_goal",
        "task.attach_context", "task.detach_context",
        "working_memory.create_context", "working_memory.add_text", "working_memory.add_memory_reference",
        "working_memory.select_context", "working_memory.set_priority",
        "working_memory.set_context_status", "working_memory.clear_focus",
        "working_memory.remove_item", "working_memory.route_item",
        "memory.create", "memory.update", "memory.archive", "memory.associate",
        "memory.reclassify_association",
        "concept.create", "concept.add_alias", "concept.link_memory", "concept.relate",
        "attention.recompute",
        "consolidation.extract_candidates", "consolidation.analyze_candidates",
        "consolidation.review_candidate", "memory_intake.review_candidate",
        "system.info", "system.time", "json.parse", "workspace.list", "workspace.read", "workspace.write",
        "file.list", "file.stat", "file.read", "file.write", "file.write_text", "file.mkdir", "file.delete", "file.copy", "file.move", "file.rename",
        "backup.list", "backup.verify", "backup.create", "sandbox.execute",
        "feedback.record", "memory.retention.preview", "memory.retention.archive",
    }
    ALWAYS_CONFIRM_ACTIONS = {
        "workspace.write", "file.write", "file.write_text", "file.mkdir", "file.delete", "file.copy", "file.move", "file.rename",
        "backup.create", "sandbox.execute", "feedback.record", "memory.retention.archive",
        "goal.update", "goal.transition",
        "task.transition", "task.assign_goal", "task.unassign_goal",
        "task.attach_context", "task.detach_context",
        "working_memory.set_context_status", "working_memory.clear_focus",
        "working_memory.remove_item", "working_memory.route_item",
        "memory.update", "memory.archive", "memory.associate", "memory.reclassify_association",
        "concept.link_memory", "concept.relate",
        "consolidation.extract_candidates", "consolidation.analyze_candidates",
        "consolidation.review_candidate", "memory_intake.review_candidate",
    }
    READ_ONLY_ACTIONS = frozenset({
        "system.info", "system.time", "json.parse",
        "workspace.list", "workspace.read",
        "file.list", "file.stat", "file.read",
        "backup.list", "backup.verify", "memory.retention.preview",
    })
    ACTION_GUIDE = {
        "goal.create": {"title": "string", "description": "string?", "desired_outcome": "string?", "parent_goal_id": "UUID?"},
        "goal.update": {"goal_id": "UUID", "title": "string?", "description": "string?", "desired_outcome": "string?"},
        "goal.transition": {"goal_id": "UUID", "transition": "activate|pause|resume|complete|cancel", "expected_status": "pending|active|paused", "rationale": "string"},
        "task.create": {"title": "string", "description": "string?", "priority": "0..1?"},
        "task.transition": {"task_id": "UUID", "transition": "activate|interrupt|resume|complete|cancel", "reason": "string for interrupt"},
        "task.assign_goal": {"task_id": "UUID", "goal_id": "UUID"},
        "task.unassign_goal": {"task_id": "UUID"},
        "task.attach_context": {"task_id": "UUID", "context_id": "UUID"},
        "task.detach_context": {"context_id": "UUID"},
        "working_memory.create_context": {"name": "string", "capacity": "1..100?"},
        "working_memory.add_text": {"context_id": "UUID", "content": "string", "priority": "0..1?"},
        "working_memory.add_memory_reference": {"context_id": "UUID", "memory_id": "UUID", "priority": "0..1?"},
        "working_memory.select_context": {"context_id": "UUID"},
        "working_memory.set_priority": {"item_id": "UUID", "priority": "0..1"},
        "working_memory.set_context_status": {"context_id": "UUID", "status": "active|paused|closed"},
        "working_memory.clear_focus": {"context_id": "current context UUID"},
        "working_memory.remove_item": {"item_id": "UUID in current context"},
        "working_memory.route_item": {"item_id": "UUID", "destination_component_id": "registered component ID", "rationale": "string"},
        "memory.create": {"memory_type": "semantic|episodic", "content": "confirmed fact/event", "tags": "string[]?"},
        "memory.update": {"memory_id": "UUID", "memory_type": "semantic|episodic", "content": "string", "tags": "string[]?", "event_date": "ISO-8601?"},
        "memory.archive": {"memory_id": "UUID"},
        "memory.associate": {"source_id": "memory UUID", "target_id": "memory UUID", "relation_kind": "related_to|supports|contradicts|causes|precedes|derived_from", "rationale": "string", "strength": "0..1?"},
        "memory.reclassify_association": {"link_id": "UUID", "relation_kind": "supported type", "expected_relation_kind": "current type", "rationale": "string"},
        "concept.create": {"canonical_name": "string", "description": "string?"},
        "concept.add_alias": {"concept_id": "UUID", "alias": "string", "rationale": "string"},
        "concept.link_memory": {"memory_id": "UUID", "concept_id": "UUID", "relation_type": "mentions|describes|evidence_for|contradicts", "rationale": "string"},
        "concept.relate": {"source_concept_id": "UUID", "target_concept_id": "UUID", "relation_type": "is_a|instance_of|part_of|related_to|causes|precedes|supports|contradicts", "rationale": "string"},
        "attention.recompute": {},
        "consolidation.extract_candidates": {},
        "consolidation.analyze_candidates": {},
        "consolidation.review_candidate": {"candidate_id": "UUID", "decision": "accepted|rejected|deferred"},
        "memory_intake.review_candidate": {"candidate_id": "UUID", "decision": "accepted|rejected|deferred"},
        "system.info": {},
        "system.time": {},
        "json.parse": {"text": "JSON text, maximum 1 MB"},
        "workspace.list": {"path": "relative directory in legacy text workspace; do not use for project sandbox?", "limit": "1..500?"},
        "workspace.read": {"path": "relative UTF-8 file in legacy text workspace; do not use for project sandbox"},
        "workspace.write": {"path": "relative UTF-8 file in legacy text workspace; do not use for project sandbox", "content": "UTF-8 text", "overwrite": "boolean?"},
        "file.list": {"path": "relative directory; omit or use empty string for sandbox root?", "limit": "1..500?", "recursive": "boolean?"},
        "file.stat": {"path": "relative sandbox path"},
        "file.read": {"path": "relative sandbox file", "offset_bytes": "non-negative integer?", "length_bytes": "1..2400 bytes?; UTF-8 text or base64 for binary; continue from next_offset_bytes"},
        "file.write": {"path": "relative sandbox path", "content_base64": "base64 bytes", "overwrite": "boolean?"},
        "file.write_text": {"path": "relative sandbox path", "content": "UTF-8 text", "overwrite": "boolean?"},
        "file.mkdir": {"path": "relative sandbox directory", "parents": "boolean?"},
        "file.delete": {"path": "relative sandbox path", "recursive": "boolean?"},
        "file.copy": {"source": "relative source path", "destination": "relative destination path", "overwrite": "boolean?"},
        "file.move": {"source": "relative source path", "destination": "relative destination path", "overwrite": "boolean?"},
        "file.rename": {"path": "relative source path", "new_name": "single path segment", "overwrite": "boolean?"},
        "backup.list": {"project": "registered project name?"},
        "backup.verify": {"backup_name": "backup ZIP file name"},
        "backup.create": {"project": "registered project name"},
        "sandbox.execute": {"source": "restricted Python subset; no imports, files, network, processes or reflection"},
        "feedback.record": {"message_id": "persisted conversation message UUID", "rating": "important|not_important|accurate|inaccurate", "note": "string?"},
        "memory.retention.preview": {"older_than_days": "1..36500?", "importance_below": "0..1?"},
        "memory.retention.archive": {"memory_ids": "explicit memory UUID list", "older_than_days": "1..36500?", "importance_below": "0..1?"},
    }
    ACTION_LABELS = {
        "goal.create": "Создавать цели",
        "goal.update": "Изменять существующие цели",
        "goal.transition": "Менять статус целей",
        "task.create": "Создавать задачи",
        "task.transition": "Менять статус задач",
        "task.assign_goal": "Назначать задаче цель",
        "task.unassign_goal": "Снимать цель с задачи",
        "task.attach_context": "Связывать задачу с рабочим контекстом",
        "task.detach_context": "Отвязывать рабочий контекст от задачи",
        "working_memory.create_context": "Создавать рабочие контексты",
        "working_memory.add_text": "Добавлять записи в рабочую память",
        "working_memory.add_memory_reference": "Добавлять ссылки на воспоминания",
        "working_memory.select_context": "Переключать рабочий контекст",
        "working_memory.set_priority": "Менять приоритет элементов",
        "working_memory.set_context_status": "Приостанавливать и закрывать контексты",
        "working_memory.clear_focus": "Снимать текущий фокус",
        "working_memory.remove_item": "Удалять элементы рабочей памяти",
        "working_memory.route_item": "Маршрутизировать элементы",
        "memory.create": "Создавать воспоминания",
        "memory.update": "Редактировать воспоминания",
        "memory.archive": "Архивировать воспоминания",
        "memory.associate": "Создавать ассоциации воспоминаний",
        "memory.reclassify_association": "Переклассифицировать ассоциации",
        "concept.create": "Создавать понятия",
        "concept.add_alias": "Добавлять псевдонимы понятий",
        "concept.link_memory": "Связывать воспоминания с понятиями",
        "concept.relate": "Создавать отношения между понятиями",
        "attention.recompute": "Пересчитывать внимание",
        "consolidation.extract_candidates": "Извлекать кандидатов в знания",
        "consolidation.analyze_candidates": "Анализировать кандидатов в знания",
        "consolidation.review_candidate": "Принимать решения по кандидатам",
        "memory_intake.review_candidate": "Подтверждать или отклонять предложения воспоминаний из диалога",
        "system.info": "Получать безопасную сводку характеристик системы",
        "system.time": "Получать фактическое локальное время и часовой пояс компьютера",
        "json.parse": "Разбирать ограниченный JSON без исполнения содержимого",
        "workspace.list": "Просматривать файлы в legacy UTF-8 рабочей зоне (не проектная песочница)",
        "workspace.read": "Читать UTF-8 файлы в legacy рабочей зоне (не проектная песочница)",
        "workspace.write": "Изменять UTF-8 файлы в legacy рабочей зоне (не проектная песочница)",
        "file.list": "Просматривать файлы и папки проекта в файловой песочнице",
        "file.stat": "Получать свойства файла или папки в файловой песочнице",
        "file.read": "Читать файлы любого типа из файловой песочницы",
        "file.write": "Создавать и изменять файлы любого типа в файловой песочнице",
        "file.write_text": "Создавать и изменять текстовые файлы в файловой песочнице",
        "file.mkdir": "Создавать папки в файловой песочнице",
        "file.delete": "Удалять файлы и папки в файловой песочнице",
        "file.copy": "Копировать файлы и папки внутри файловой песочницы",
        "file.move": "Перемещать файлы и папки внутри файловой песочницы",
        "file.rename": "Переименовывать файлы и папки в файловой песочнице",
        "backup.list": "Просматривать резервные копии зарегистрированных проектов",
        "backup.verify": "Проверять целостность резервной копии",
        "backup.create": "Создавать резервную копию зарегистрированного проекта",
        "sandbox.execute": "Выполнять ограниченный код в песочнице",
        "feedback.record": "Сохранять оценку пользователя",
        "memory.retention.preview": "Просматривать кандидатов на архивирование памяти",
        "memory.retention.archive": "Архивировать выбранные устаревшие воспоминания",
    }

    def __init__(self, runtime, llm_service: LLMService, *, max_proposal_chars: int = 12000):
        if not 1000 <= max_proposal_chars <= 30000:
            raise ValueError("max_proposal_chars must be between 1000 and 30000")
        self.runtime = runtime
        self.llm = llm_service
        self.max_proposal_chars = max_proposal_chars
        self._lock = RLock()
        self._pending: dict[str, ActionProposal] = {}
        self._auto_allowed: set[str] = set()
        if self.runtime.store.has_table("agent_action_permissions"):
            for permission in self.runtime.store.list_agent_action_permissions():
                action = permission["action_type"]
                if (
                    permission["enabled"]
                    and action in self.ACTIONS
                    and action not in self.ALWAYS_CONFIRM_ACTIONS
                    and action not in self.READ_ONLY_ACTIONS
                ):
                    self._auto_allowed.add(action)
        self._active = False
        self._active_request_id: str | None = None
        self._active_cancel: Event | None = None
        self._done = Event()
        self._done.set()
        self._closed = False

    def _component_for_action(self, action_type: str) -> str | None:
        if action_type.startswith("goal."):
            return "goals.goal_service"
        if action_type.startswith("task."):
            return "tasks.task_service"
        if action_type.startswith("working_memory."):
            return "working_memory.service"
        if action_type.startswith("memory.retention."):
            return "memory.retention"
        if action_type.startswith("memory_intake."):
            return "cognition.memory_intake"
        if action_type.startswith("memory."):
            return "memory.memory_service"
        if action_type.startswith("concept."):
            return "knowledge.concept_service"
        if action_type.startswith("consolidation."):
            return "knowledge.consolidation_service"
        if action_type.startswith("attention."):
            return "attention.attention_service"
        if action_type == "system.info":
            return "tools.system_info"
        if action_type == "system.time":
            return "tools.system_time"
        if action_type == "json.parse":
            return "tools.json_parser"
        if action_type.startswith("workspace."):
            return "tools.workspace"
        if action_type.startswith("file."):
            return "tools.file_sandbox"
        if action_type.startswith("backup."):
            return "tools.project_backup"
        if action_type == "sandbox.execute":
            return "tools.restricted_sandbox"
        if action_type == "feedback.record":
            return "cognition.feedback"
        return None

    def capability_catalog(self) -> list[dict[str, object]]:
        """Build the model-visible catalog from the live Runtime registry, not a truncated prompt snapshot."""
        registered = {item.component_id for item in self.runtime.registry.all()}
        catalog = []
        for action_type in sorted(self.ACTIONS):
            component_id = self._component_for_action(action_type)
            if component_id and component_id in registered:
                catalog.append({
                    "action_type": action_type,
                    "component_id": component_id,
                    "description": self.ACTION_LABELS.get(action_type, action_type),
                    "arguments": self.ACTION_GUIDE.get(action_type, {}),
                    "permission": (
                        "always_confirm" if action_type in self.ALWAYS_CONFIRM_ACTIONS
                        else "read_only" if action_type in self.READ_ONLY_ACTIONS
                        else "user_opt_in"
                    ),
                })
        return catalog

    def available_action_types(self) -> set[str]:
        return {item["action_type"] for item in self.capability_catalog()}

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._active

    def set_auto_allowed(self, action_type: str, enabled: bool) -> None:
        if action_type not in self.ACTIONS:
            raise AgentPolicyError(f"Unknown action permission: {action_type!r}")
        if action_type in self.READ_ONLY_ACTIONS:
            raise AgentPolicyError("Read-only capabilities are automatically available and are not user-configurable")
        if enabled and action_type in self.ALWAYS_CONFIRM_ACTIONS:
            raise AgentPolicyError("This action always requires an explicit confirmation")
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        with self._lock:
            if enabled:
                self._auto_allowed.add(action_type)
            else:
                self._auto_allowed.discard(action_type)
        self.runtime.store.set_agent_action_permission(
            action_type, enabled, "user:desktop_interface",
            datetime.now(timezone.utc).isoformat(),
        )
        self.runtime.emit(
            "agent.permission_changed", self.COMPONENT_ID,
            "Пользователь изменил автономное полномочие Хроники",
            {
                "action_type": action_type,
                "enabled": enabled,
                "actor": "user:desktop_interface",
                "scope": "persistent_user_setting",
            },
        )

    def auto_allowed(self, action_type: str) -> bool:
        if action_type in self.READ_ONLY_ACTIONS:
            return True
        if action_type in self.ALWAYS_CONFIRM_ACTIONS:
            return False
        with self._lock:
            return action_type in self._auto_allowed

    def permission_policy(self, action_type: str) -> dict[str, str | bool]:
        if action_type not in self.ACTIONS:
            return {
                "mode": "forbidden", "can_auto_enable": False,
                "enabled": False,
                "reason": "Действие отсутствует в allowlist NEUROCORE и не может быть разрешено через настройки.",
            }
        if action_type in self.READ_ONLY_ACTIONS:
            return {
                "mode": "read_only", "can_auto_enable": False,
                "enabled": True,
                "reason": "Read-only операция; разрешена автоматически и не меняет состояние.",
            }
        if action_type in self.ALWAYS_CONFIRM_ACTIONS:
            return {
                "mode": "always_confirm", "can_auto_enable": False,
                "enabled": False,
                "reason": "Изменяет существующие данные или выполняет операцию повышенного риска; отдельное подтверждение обязательно.",
            }
        return {
            "mode": "user_opt_in", "can_auto_enable": True,
            "enabled": self.auto_allowed(action_type),
            "reason": "Автоматизация разрешена только после явного включения пользователем; по умолчанию выключено.",
        }

    def requires_confirmation(self, action_type: str) -> bool:
        if action_type in self.READ_ONLY_ACTIONS:
            return False
        return action_type in self.ALWAYS_CONFIRM_ACTIONS or not self.auto_allowed(action_type)

    def close(self, timeout: float = 310.0) -> bool:
        with self._lock:
            self._closed = True
        self.cancel()
        return self._done.wait(max(0.0, timeout))

    def cancel(self) -> None:
        with self._lock:
            request_id = self._active_request_id
            cancel_event = self._active_cancel
            if cancel_event is not None:
                cancel_event.set()
        if request_id is not None:
            self.llm.cancel(request_id)

    def propose_if_needed(self, user_intent: str) -> ActionProposal | None:
        """Semantically route any user turn; return None when no tool is warranted."""
        with self._lock:
            if self._closed:
                raise AgentPolicyError("Agent controller is closed")
            if self._active:
                raise AgentPolicyError("An agent proposal is already being generated")
            if self.runtime.conversation.is_busy:
                raise AgentPolicyError("Finish or cancel the chat request before routing an action")
            if getattr(self.runtime, "autonomy_scheduler", None) is not None and self.runtime.autonomy_scheduler.is_active:
                raise AgentPolicyError("Stop autonomous execution before routing a separate chat action")
            self._active = True
            self._done.clear()
            self._active_request_id = str(uuid4())
            self._active_cancel = Event()
            request_id = self._active_request_id
            cancel_event = self._active_cancel
        try:
            return self._propose(user_intent, request_id, cancel_event, allow_none=True)
        finally:
            with self._lock:
                self._active = False
                self._active_request_id = None
                self._active_cancel = None
                self._done.set()

    def execute_read_only(self, proposal_id: str) -> object:
        """Execute only an explicitly allowlisted read-only proposal without a confirmation dialog."""
        with self._lock:
            proposal = self._pending.get(proposal_id)
            if proposal is None:
                raise AgentPolicyError("Proposal is missing, expired or already consumed")
            if proposal.action_type not in self.READ_ONLY_ACTIONS:
                raise AgentPolicyError("This capability is not classified as read-only")
        return self.execute(proposal_id, approved=True, automatic_read_only=True)

    def propose(self, user_intent: str) -> ActionProposal:
        with self._lock:
            if self._closed:
                raise AgentPolicyError("Agent controller is closed")
            if self._active:
                raise AgentPolicyError("An agent proposal is already being generated")
            if self.runtime.conversation.is_busy:
                raise AgentPolicyError("Finish or cancel the chat request before proposing an action")
            if getattr(self.runtime, "autonomy_scheduler", None) is not None and self.runtime.autonomy_scheduler.is_active:
                raise AgentPolicyError("Stop autonomous execution before starting a separate action proposal")
            self._active = True
            self._done.clear()
            self._active_request_id = str(uuid4())
            self._active_cancel = Event()
            request_id = self._active_request_id
            cancel_event = self._active_cancel
        try:
            return self._propose(user_intent, request_id, cancel_event)
        finally:
            with self._lock:
                self._active = False
                self._active_request_id = None
                self._active_cancel = None
                self._done.set()

    def _propose(
        self, user_intent: str, request_id: str, cancel_event: Event,
        *, allow_none: bool = False,
    ) -> ActionProposal | None:
        intent = user_intent.strip()
        if not intent or len(intent) > 12000:
            raise ValueError("Action intent must contain 1..12000 characters")
        if not self.runtime.chronicle_connected:
            raise AgentPolicyError("Chronicle must be connected before proposing an action")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise AgentPolicyError("Stop the cognitive cycle before requesting an agent action")
        catalog = self.capability_catalog()
        available_actions = [item["action_type"] for item in catalog]
        prompt = (
            "Подготовь ровно одно предложение действия для NEUROCORE. " 
            "Не выполняй действие и не утверждай, что оно уже выполнено. "
            "Верни только один JSON-объект без Markdown и без текста до/после. "
            "Схема: {"
            "\"action_type\": string, \"arguments\": object, "
            "\"intent\": string, \"rationale\": string, "
            "\"expected_effect\": string, \"risk\": \"low\"|\"medium\"|\"high\"}. "
            f"Реальный каталог зарегистрированных Runtime-возможностей (единственный источник полномочий): {json.dumps(catalog, ensure_ascii=False, sort_keys=True)}. "
            f"Доступные action_type: {', '.join(available_actions)}. "
            f"Схемы аргументов: {json.dumps({key: self.ACTION_GUIDE[key] for key in available_actions}, ensure_ascii=False, sort_keys=True)}. " 
            "Для файлов проекта используй только file.*: workspace.* — устаревшая отдельная UTF-8 рабочая зона, не проектная песочница. "
            "Создавай только одно действие за предложение. Для переходов статуса указывай ожидаемый текущий статус. "
            "Для связей всегда указывай основание. Маршрутизация означает только публикацию запроса, не подтверждение обработки. "
            "Если действие не требуется или фактов недостаточно, верни "
            "{\"action_type\":\"none\",\"arguments\":{},\"intent\":\"...\","
            "\"rationale\":\"...\",\"expected_effect\":\"no change\",\"risk\":\"low\"}. "
            "Используй только реальные ID из контекста. Не придумывай идентификаторы. "
            "Для новых знаний используй только содержание, явно предоставленное пользователем "
            "или уже подтверждённое в диалоге; не превращай предположения в факты.\n\n"
            f"Намерение пользователя: {intent}"
        )
        if not self.runtime.model_request_lock.acquire(blocking=False):
            raise AgentPolicyError("Another Chronicle model request is already active")
        try:
            with component_call(self.runtime, self.COMPONENT_ID, "llm.agent_proposal_service", "propose_action"):
                response = self.llm.generate(prompt, request_id=request_id, cancel_event=cancel_event)
        finally:
            self.runtime.model_request_lock.release()
        if len(response.text) > self.max_proposal_chars:
            raise AgentPolicyError("Model proposal exceeds configured response size")
        try:
            raw = json.loads(response.text.strip())
        except json.JSONDecodeError as exc:
            raise AgentPolicyError("Chronicle did not return a valid JSON action proposal") from exc
        proposal = self._validate_proposal(raw)
        if proposal.action_type == "none":
            if allow_none:
                self.runtime.emit(
                    "agent.routing_no_action", self.COMPONENT_ID,
                    "Для сообщения не требуется инструментальное действие",
                    {"intent": proposal.intent, "rationale": proposal.rationale},
                )
                return None
            self.runtime.emit(
                "agent.proposal_declined", self.COMPONENT_ID,
                "Хроника не предложила действие",
                {"intent": proposal.intent, "rationale": proposal.rationale},
            )
            raise AgentPolicyError(proposal.rationale or "No safe action was proposed")
        with self._lock:
            while len(self._pending) >= 20:
                self._pending.pop(next(iter(self._pending)))
            self._pending[proposal.proposal_id] = proposal
        self.runtime.emit(
            "agent.action_proposed", self.COMPONENT_ID,
            "Хроника предложила когнитивное действие",
            {
                "proposal_id": proposal.proposal_id,
                "action_type": proposal.action_type,
                "arguments": proposal.arguments,
                "intent": proposal.intent,
                "rationale": proposal.rationale,
                "expected_effect": proposal.expected_effect,
                "risk": proposal.risk,
            },
        )
        return proposal

    def _validate_proposal(self, raw: object) -> ActionProposal:
        if not isinstance(raw, dict):
            raise AgentPolicyError("Action proposal must be a JSON object")
        required = {"action_type", "arguments", "intent", "rationale", "expected_effect", "risk"}
        if set(raw) != required:
            raise AgentPolicyError("Action proposal has missing or unexpected fields")
        action_type = raw["action_type"]
        if not isinstance(action_type, str):
            raise AgentPolicyError("Action type must be a string")
        if action_type != "none" and action_type not in self.available_action_types():
            raise AgentPolicyError(f"Action type is not registered or allowed by Runtime: {action_type!r}")
        if not isinstance(raw["arguments"], dict):
            raise AgentPolicyError("Action arguments must be an object")
        text_fields = ("intent", "rationale", "expected_effect", "risk")
        if any(not isinstance(raw[key], str) or not raw[key].strip() for key in text_fields):
            raise AgentPolicyError("Intent, rationale, expected effect and risk are required")
        if any(len(raw[key]) > 2000 for key in text_fields):
            raise AgentPolicyError("Proposal explanation exceeds the configured limit")
        if not isinstance(raw["risk"], str) or raw["risk"] not in {"low", "medium", "high"}:
            raise AgentPolicyError("Risk must be low, medium or high")
        args = raw["arguments"]
        self._validate_arguments(action_type, args)
        effective_risk = "high" if action_type in self.ALWAYS_CONFIRM_ACTIONS else raw["risk"]
        return ActionProposal(
            str(uuid4()), action_type, dict(args), raw["intent"].strip(),
            raw["rationale"].strip(), raw["expected_effect"].strip(), effective_risk,
        )

    @staticmethod
    def _only_keys(args: dict, allowed: set[str], required: set[str]) -> None:
        if set(args) - allowed or not required.issubset(args):
            raise AgentPolicyError("Action arguments do not match the allowed schema")

    def _validate_arguments(self, action_type: str, args: dict) -> None:
        schemas = {
            "goal.create": ({"title", "description", "desired_outcome", "parent_goal_id"}, {"title"}),
            "goal.update": ({"goal_id", "title", "description", "desired_outcome"}, {"goal_id"}),
            "goal.transition": ({"goal_id", "transition", "expected_status", "rationale"}, {"goal_id", "transition", "expected_status", "rationale"}),
            "task.create": ({"title", "description", "priority"}, {"title"}),
            "task.transition": ({"task_id", "transition", "reason"}, {"task_id", "transition"}),
            "task.assign_goal": ({"task_id", "goal_id"}, {"task_id", "goal_id"}),
            "task.unassign_goal": ({"task_id"}, {"task_id"}),
            "task.attach_context": ({"task_id", "context_id"}, {"task_id", "context_id"}),
            "task.detach_context": ({"context_id"}, {"context_id"}),
            "working_memory.create_context": ({"name", "capacity"}, {"name"}),
            "working_memory.add_text": ({"context_id", "content", "priority"}, {"context_id", "content"}),
            "working_memory.add_memory_reference": ({"context_id", "memory_id", "priority"}, {"context_id", "memory_id"}),
            "working_memory.select_context": ({"context_id"}, {"context_id"}),
            "working_memory.set_priority": ({"item_id", "priority"}, {"item_id", "priority"}),
            "working_memory.set_context_status": ({"context_id", "status"}, {"context_id", "status"}),
            "working_memory.clear_focus": ({"context_id"}, {"context_id"}),
            "working_memory.remove_item": ({"item_id"}, {"item_id"}),
            "working_memory.route_item": ({"item_id", "destination_component_id", "rationale"}, {"item_id", "destination_component_id", "rationale"}),
            "memory.create": ({"memory_type", "content", "tags"}, {"memory_type", "content"}),
            "memory.update": ({"memory_id", "memory_type", "content", "tags", "event_date"}, {"memory_id", "memory_type", "content"}),
            "memory.archive": ({"memory_id"}, {"memory_id"}),
            "memory.associate": ({"source_id", "target_id", "relation_kind", "rationale", "strength"}, {"source_id", "target_id", "relation_kind", "rationale"}),
            "memory.reclassify_association": ({"link_id", "relation_kind", "expected_relation_kind", "rationale"}, {"link_id", "relation_kind", "expected_relation_kind", "rationale"}),
            "concept.create": ({"canonical_name", "description"}, {"canonical_name"}),
            "concept.add_alias": ({"concept_id", "alias", "rationale"}, {"concept_id", "alias", "rationale"}),
            "concept.link_memory": ({"memory_id", "concept_id", "relation_type", "rationale"}, {"memory_id", "concept_id", "relation_type", "rationale"}),
            "concept.relate": ({"source_concept_id", "target_concept_id", "relation_type", "rationale"}, {"source_concept_id", "target_concept_id", "relation_type", "rationale"}),
            "attention.recompute": (set(), set()),
            "consolidation.extract_candidates": (set(), set()),
            "consolidation.analyze_candidates": (set(), set()),
            "consolidation.review_candidate": ({"candidate_id", "decision"}, {"candidate_id", "decision"}),
            "memory_intake.review_candidate": ({"candidate_id", "decision"}, {"candidate_id", "decision"}),
            "system.info": (set(), set()),
            "system.time": (set(), set()),
            "json.parse": ({"text"}, {"text"}),
            "workspace.list": ({"path", "limit"}, set()),
            "workspace.read": ({"path"}, {"path"}),
            "workspace.write": ({"path", "content", "overwrite"}, {"path", "content"}),
            "file.list": ({"path", "limit", "recursive"}, set()),
            "file.stat": ({"path"}, {"path"}),
            "file.read": ({"path", "offset_bytes", "length_bytes"}, {"path"}),
            "file.write": ({"path", "content_base64", "overwrite"}, {"path", "content_base64"}),
            "file.write_text": ({"path", "content", "overwrite"}, {"path", "content"}),
            "file.mkdir": ({"path", "parents"}, {"path"}),
            "file.delete": ({"path", "recursive"}, {"path"}),
            "file.copy": ({"source", "destination", "overwrite"}, {"source", "destination"}),
            "file.move": ({"source", "destination", "overwrite"}, {"source", "destination"}),
            "file.rename": ({"path", "new_name", "overwrite"}, {"path", "new_name"}),
            "backup.list": ({"project"}, set()),
            "backup.verify": ({"backup_name"}, {"backup_name"}),
            "backup.create": ({"project"}, {"project"}),
            "sandbox.execute": ({"source"}, {"source"}),
            "feedback.record": ({"message_id", "rating", "note"}, {"message_id", "rating"}),
            "memory.retention.preview": ({"older_than_days", "importance_below"}, set()),
            "memory.retention.archive": ({"memory_ids", "older_than_days", "importance_below"}, {"memory_ids"}),
        }
        if action_type == "none":
            if args:
                raise AgentPolicyError("No-op proposal must not include arguments")
            return
        if action_type not in schemas:
            raise AgentPolicyError(f"Action type is not allowed: {action_type!r}")
        allowed, required = schemas[action_type]
        self._only_keys(args, allowed, required)

        string_fields = {
            "title", "description", "desired_outcome", "content", "canonical_name", "name",
            "context_id", "parent_goal_id", "goal_id", "task_id", "item_id", "memory_id",
            "memory_type", "source_id", "target_id", "relation_kind", "expected_relation_kind",
            "link_id", "concept_id", "alias", "relation_type", "source_concept_id",
            "target_concept_id", "transition", "expected_status", "rationale", "reason",
            "destination_component_id", "status", "event_date", "candidate_id", "decision",
            "text", "path", "content", "project", "backup_name", "source", "message_id", "rating", "note",
            "content_base64", "destination", "new_name",
        }
        for key, value in args.items():
            if key in string_fields:
                if key in required and (not isinstance(value, str) or not value.strip()):
                    raise AgentPolicyError(f"Required string argument is invalid: {key}")
                if value is not None and not isinstance(value, str):
                    raise AgentPolicyError(f"Invalid string argument: {key}")
                limit = (
                    20_000 if key == "source"
                    else 24_000_000 if key == "content_base64"
                    else 1_000_000 if key in {"text", "content"}
                    else 1024 if key in {"path", "destination", "new_name"}
                    else 256 if key.endswith("_id")
                    else 8000
                )
                if isinstance(value, str) and len(value.encode("utf-8")) > limit:
                    raise AgentPolicyError(f"String argument is too long: {key}")

        if "older_than_days" in args and (
            isinstance(args["older_than_days"], bool)
            or not isinstance(args["older_than_days"], int)
            or not 1 <= args["older_than_days"] <= 36500
        ):
            raise AgentPolicyError("older_than_days must be an integer between 1 and 36500")
        if "limit" in args:
            if isinstance(args["limit"], bool) or not isinstance(args["limit"], int) or not 1 <= args["limit"] <= 500:
                raise AgentPolicyError("Workspace list limit must be between 1 and 500")
        if "offset_bytes" in args and (
            isinstance(args["offset_bytes"], bool)
            or not isinstance(args["offset_bytes"], int)
            or args["offset_bytes"] < 0
        ):
            raise AgentPolicyError("offset_bytes must be a non-negative integer")
        if "length_bytes" in args and (
            isinstance(args["length_bytes"], bool)
            or not isinstance(args["length_bytes"], int)
            or not 1 <= args["length_bytes"] <= 2400
        ):
            raise AgentPolicyError("length_bytes must be between 1 and 2400")
        for flag in ("overwrite", "recursive", "parents"):
            if flag in args and not isinstance(args[flag], bool):
                raise AgentPolicyError(f"{flag} must be boolean")
        if "capacity" in args:
            capacity = args["capacity"]
            if isinstance(capacity, bool) or not isinstance(capacity, int) or not 1 <= capacity <= 100:
                raise AgentPolicyError("Working-context capacity must be an integer between 1 and 100")

        numeric_ranges = {
            "priority": (0.0, 1.0), "strength": (0.0, 1.0),
            "importance_below": (0.0, 1.0),
        }
        for key, (minimum, maximum) in numeric_ranges.items():
            if key in args:
                value = args[key]
                if isinstance(value, bool) or not isinstance(value, (int, float)):
                    raise AgentPolicyError(f"{key} must be a number")
                if not minimum <= float(value) <= maximum:
                    raise AgentPolicyError(f"{key} must be between {minimum} and {maximum}")

        if action_type in {"memory.create", "memory.update"}:
            if args["memory_type"] not in {"semantic", "episodic"}:
                raise AgentPolicyError("Memory type must be semantic or episodic")
        if "tags" in args:
            tags = args["tags"]
            if not isinstance(tags, list) or len(tags) > 20 or any(
                not isinstance(tag, str) or not tag.strip() or len(tag) > 80 for tag in tags
            ):
                raise AgentPolicyError("Tags must be a list of at most 20 short non-empty strings")
        if "memory_ids" in args:
            memory_ids = args["memory_ids"]
            if not isinstance(memory_ids, list) or not 1 <= len(memory_ids) <= 500 or len(set(memory_ids)) != len(memory_ids) or any(
                not isinstance(item, str) or not item.strip() for item in memory_ids
            ):
                raise AgentPolicyError("memory_ids must contain 1..500 unique non-empty strings")
        if "rating" in args and args["rating"] not in {"important", "not_important", "accurate", "inaccurate"}:
            raise AgentPolicyError("Unsupported feedback rating")
        if action_type == "goal.transition":
            if args["transition"] not in {"activate", "pause", "resume", "complete", "cancel"}:
                raise AgentPolicyError("Unsupported goal transition")
            if args["expected_status"] not in self.runtime.goals.STATUSES:
                raise AgentPolicyError("Unsupported expected goal status")
        if action_type == "task.transition":
            if args["transition"] not in {"activate", "interrupt", "resume", "complete", "cancel"}:
                raise AgentPolicyError("Unsupported task transition")
            if args["transition"] == "interrupt" and (
                not isinstance(args.get("reason"), str) or not args["reason"].strip()
            ):
                raise AgentPolicyError("Task interruption requires a reason")
        if action_type == "working_memory.set_context_status" and args["status"] not in {"active", "paused", "closed"}:
            raise AgentPolicyError("Unsupported working-context status")
        if action_type == "memory.associate":
            if args["relation_kind"] not in self.runtime.memory.ASSOCIATION_KINDS:
                raise AgentPolicyError("Unsupported memory association type")
        if action_type == "memory.reclassify_association":
            if args["relation_kind"] not in self.runtime.memory.ASSOCIATION_KINDS:
                raise AgentPolicyError("Unsupported new association type")
            if args["expected_relation_kind"] not in self.runtime.memory.ASSOCIATION_EXPECTED_KINDS:
                raise AgentPolicyError("Unsupported expected association type")
        if action_type == "concept.link_memory":
            from neurocore.knowledge_models import CONCEPT_MEMORY_RELATIONS
            if args["relation_type"] not in CONCEPT_MEMORY_RELATIONS:
                raise AgentPolicyError("Unsupported memory-concept relation type")
        if action_type == "concept.relate":
            from neurocore.knowledge_models import CONCEPT_RELATION_TYPES
            if args["relation_type"] not in CONCEPT_RELATION_TYPES:
                raise AgentPolicyError("Unsupported concept relation type")
        if action_type == "consolidation.review_candidate":
            if args["decision"] not in self.runtime.consolidation.STATUSES - {"pending"}:
                raise AgentPolicyError("Unsupported candidate review decision")
        if action_type == "memory_intake.review_candidate":
            if args["decision"] not in {"accepted", "rejected", "deferred"}:
                raise AgentPolicyError("Unsupported dialogue memory review decision")

    def execute(
        self, proposal_id: str, *, approved: bool, operation_id: str | None = None,
        automatic_read_only: bool = False,
    ) -> object:
        with self._lock:
            proposal = self._pending.get(proposal_id)
            if proposal is None:
                raise AgentPolicyError("Proposal is missing, expired or already consumed")
            if automatic_read_only and proposal.action_type not in self.READ_ONLY_ACTIONS:
                raise AgentPolicyError("Automatic execution is restricted to read-only capabilities")
            if not approved and self.requires_confirmation(proposal.action_type):
                raise AgentPolicyError("This action requires explicit user approval")
            self._pending.pop(proposal_id, None)
        if not self.runtime.chronicle_connected:
            raise AgentPolicyError("Chronicle was disconnected before action execution")
        if self.runtime.conversation.is_busy or self.is_busy:
            raise AgentPolicyError("Finish the active Chronicle request before executing an action")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise AgentPolicyError("Stop the cognitive cycle before executing an agent action")
        operation_id = operation_id or str(uuid4())
        self.runtime.emit(
            "agent.action_execution_started", self.COMPONENT_ID,
            (
                "Автоматически запущено read-only действие Хроники"
                if automatic_read_only else "Пользователь подтвердил действие Хроники"
            ),
            {
                "proposal_id": proposal_id, "operation_id": operation_id,
                "action_type": proposal.action_type, "source": self.SOURCE,
                "approval_mode": "read_only_auto" if automatic_read_only else "user_confirmation_or_opt_in",
            },
        )
        try:
            action_type = proposal.action_type
            target_component_id = (
                "goals.goal_service" if action_type.startswith("goal.")
                else "tasks.task_service" if action_type.startswith("task.")
                else "working_memory.service" if action_type.startswith("working_memory.")
                else "memory.memory_service" if action_type.startswith("memory.")
                else "knowledge.consolidation_service" if action_type.startswith("consolidation.")
                else "cognition.memory_intake" if action_type.startswith("memory_intake.")
                else "knowledge.concept_service" if action_type.startswith("concept.")
                else "attention.attention_service" if action_type.startswith("attention.")
                else "tools.system_info" if action_type == "system.info"
                else "tools.system_time" if action_type == "system.time"
                else "tools.json_parser" if action_type == "json.parse"
                else "tools.workspace" if action_type.startswith("workspace.")
                else "tools.file_sandbox" if action_type.startswith("file.")
                else "tools.project_backup" if action_type.startswith("backup.")
                else "tools.restricted_sandbox" if action_type == "sandbox.execute"
                else "cognition.feedback" if action_type == "feedback.record"
                else "memory.retention" if action_type.startswith("memory.retention.")
                else None
            )
            if target_component_id is None:
                raise AgentPolicyError("No Runtime component is registered for this action")
            with component_call(self.runtime, self.COMPONENT_ID, target_component_id, action_type):
                args = proposal.arguments
                if proposal.action_type == "goal.create":
                    result = self.runtime.goals.create_goal(
                        args["title"], self.SOURCE, args.get("description") or "",
                        args.get("desired_outcome") or "", args.get("parent_goal_id"),
                        {"agent_proposal_id": proposal_id, "operation_id": operation_id,
                         "rationale": proposal.rationale},
                    )
                elif proposal.action_type == "task.create":
                    result = self.runtime.tasks.create_task(
                        args["title"], self.SOURCE, args.get("description") or "",
                        float(args.get("priority", 0.5)),
                        {"agent_proposal_id": proposal_id, "operation_id": operation_id,
                         "rationale": proposal.rationale},
                    )
                elif proposal.action_type == "working_memory.add_text":
                    context = self.runtime.working_memory.get_context(args["context_id"])
                    if context.status != "active":
                        raise AgentPolicyError("Target working context is not active")
                    result = self.runtime.working_memory.add_text(
                        context.context_id, args["content"], self.SOURCE,
                        float(args.get("priority", 0.5)),
                        {"agent_proposal_id": proposal_id, "rationale": proposal.rationale},
                        operation_id,
                    )
                elif proposal.action_type == "working_memory.select_context":
                    context = self.runtime.working_memory.get_context(args["context_id"])
                    if context.status != "active":
                        raise AgentPolicyError("Only an active working context can be selected")
                    result = self.runtime.working_memory.select_current_context(context.context_id, self.SOURCE)
                elif proposal.action_type == "working_memory.set_priority":
                    current = self.runtime.working_memory.get_current_context()
                    item = self.runtime.working_memory.get_item(args["item_id"])
                    if current is None or item.context_id != current.context_id or item.status != "active":
                        raise AgentPolicyError("Priority can only be changed for an active item in the current context")
                    result = self.runtime.working_memory.set_priority(item.item_id, float(args["priority"]))
                elif proposal.action_type == "memory.create":
                    result = self.runtime.memory.create(
                        args["memory_type"], args["content"], self.SOURCE,
                        tags=args.get("tags", []),
                        metadata={"agent_proposal_id": proposal_id, "operation_id": operation_id,
                                  "rationale": proposal.rationale},
                    )
                elif proposal.action_type == "concept.create":
                    result = self.runtime.knowledge.create_concept(
                        args["canonical_name"], self.SOURCE,
                        args.get("description") or "",
                        {"agent_proposal_id": proposal_id, "operation_id": operation_id,
                         "rationale": proposal.rationale},
                    )
                elif proposal.action_type == "attention.recompute":
                    if self.runtime.working_memory.get_current_context() is None:
                        raise AgentPolicyError("A current working context is required to recompute attention")
                    result = self.runtime.attention.recompute(reason="agent_requested")
                elif proposal.action_type == "goal.update":
                    current = self.runtime.goals.get_goal(args["goal_id"])
                    metadata = dict(current.metadata)
                    metadata.update({"last_agent_proposal_id": proposal_id, "last_agent_operation_id": operation_id})
                    result = self.runtime.goals.update_goal(
                        args["goal_id"], self.SOURCE, args.get("title"),
                        args.get("description"), args.get("desired_outcome"), metadata,
                    )
                elif proposal.action_type == "goal.transition":
                    transition = args["transition"]
                    method = getattr(self.runtime.goals, transition)
                    result = method(
                        args["goal_id"], self.SOURCE, args["rationale"], operation_id,
                        expected_status=args["expected_status"],
                    )
                elif proposal.action_type == "task.transition":
                    transition = args["transition"]
                    if transition == "interrupt":
                        result = self.runtime.tasks.interrupt(args["task_id"], args["reason"], self.SOURCE)
                    else:
                        result = getattr(self.runtime.tasks, transition)(args["task_id"])
                elif proposal.action_type == "task.assign_goal":
                    result = self.runtime.tasks.assign_goal(args["task_id"], args["goal_id"], self.SOURCE)
                elif proposal.action_type == "task.unassign_goal":
                    result = self.runtime.tasks.unassign_goal(args["task_id"], self.SOURCE)
                elif proposal.action_type == "task.attach_context":
                    result = self.runtime.tasks.attach_context(args["task_id"], args["context_id"])
                elif proposal.action_type == "task.detach_context":
                    result = self.runtime.tasks.detach_context(args["context_id"])
                elif proposal.action_type == "working_memory.create_context":
                    result = self.runtime.working_memory.create_context(
                        args["name"], self.SOURCE, int(args.get("capacity", 12)),
                    )
                elif proposal.action_type == "working_memory.add_memory_reference":
                    context = self.runtime.working_memory.get_context(args["context_id"])
                    if context.status != "active":
                        raise AgentPolicyError("Target working context is not active")
                    result = self.runtime.working_memory.add_memory_reference(
                        context.context_id, args["memory_id"], float(args.get("priority", 0.5)), operation_id,
                    )
                elif proposal.action_type == "working_memory.set_context_status":
                    result = self.runtime.working_memory.set_context_status(args["context_id"], args["status"])
                elif proposal.action_type == "working_memory.clear_focus":
                    current = self.runtime.working_memory.get_current_context()
                    if current is None or current.context_id != args["context_id"]:
                        raise AgentPolicyError("Focus can only be cleared in the current context")
                    result = self.runtime.working_memory.clear_focus(args["context_id"], self.SOURCE)
                elif proposal.action_type == "working_memory.remove_item":
                    current = self.runtime.working_memory.get_current_context()
                    item = self.runtime.working_memory.get_item(args["item_id"])
                    if current is None or item.context_id != current.context_id or item.status != "active":
                        raise AgentPolicyError("Only an active item in the current context can be removed")
                    result = self.runtime.working_memory.remove_item(item.item_id)
                elif proposal.action_type == "working_memory.route_item":
                    result = self.runtime.working_memory.route_item(
                        args["item_id"], args["destination_component_id"], args["rationale"],
                    )
                elif proposal.action_type == "memory.update":
                    current = self.runtime.memory.get(args["memory_id"])
                    metadata = dict(current.metadata)
                    metadata.update({"last_agent_proposal_id": proposal_id, "last_agent_operation_id": operation_id,
                                     "last_agent_rationale": proposal.rationale})
                    result = self.runtime.memory.update(
                        args["memory_id"], args["memory_type"], args["content"], self.SOURCE,
                        tags=args.get("tags", list(current.tags)), metadata=metadata,
                        event_date=args.get("event_date", current.event_date), actor=self.SOURCE,
                    )
                elif proposal.action_type == "memory.archive":
                    self.runtime.memory.archive(args["memory_id"], actor=self.SOURCE)
                    result = {"memory_id": args["memory_id"], "archived": True}
                elif proposal.action_type == "memory.associate":
                    result = self.runtime.memory.associate(
                        args["source_id"], args["target_id"], args["relation_kind"],
                        args["rationale"], self.SOURCE, float(args.get("strength", 1.0)),
                    )
                elif proposal.action_type == "memory.reclassify_association":
                    result = self.runtime.memory.reclassify_association(
                        args["link_id"], args["relation_kind"], args["expected_relation_kind"],
                        args["rationale"], self.SOURCE, operation_id, direction_confirmed=True,
                    )
                elif proposal.action_type == "concept.add_alias":
                    result = self.runtime.knowledge.add_alias(
                        args["concept_id"], args["alias"], args["rationale"], self.SOURCE,
                    )
                elif proposal.action_type == "concept.link_memory":
                    result = self.runtime.knowledge.link_memory(
                        args["memory_id"], args["concept_id"], args["relation_type"],
                        args["rationale"], self.SOURCE,
                    )
                elif proposal.action_type == "concept.relate":
                    result = self.runtime.knowledge.relate(
                        args["source_concept_id"], args["target_concept_id"],
                        args["relation_type"], args["rationale"], self.SOURCE,
                    )
                elif proposal.action_type == "consolidation.extract_candidates":
                    result = self.runtime.consolidation.extract_candidates()
                elif proposal.action_type == "consolidation.analyze_candidates":
                    result = self.runtime.consolidation.analyze_candidates()
                elif proposal.action_type == "consolidation.review_candidate":
                    result = self.runtime.consolidation.review(args["candidate_id"], args["decision"])
                elif proposal.action_type == "memory_intake.review_candidate":
                    result = self.runtime.memory_intake.review(
                        args["candidate_id"], args["decision"], actor="user:desktop_interface",
                    )
                elif proposal.action_type == "system.info":
                    result = self.runtime.system_info.snapshot()
                elif proposal.action_type == "system.time":
                    result = self.runtime.system_time.snapshot()
                elif proposal.action_type == "json.parse":
                    result = self.runtime.json_parser.parse(args["text"])
                elif proposal.action_type == "workspace.list":
                    result = self.runtime.workspace.list_files(
                        args.get("path", ""), limit=args.get("limit", 100),
                    )
                elif proposal.action_type == "workspace.read":
                    result = {"path": args["path"], "content": self.runtime.workspace.read_text(args["path"])}
                elif proposal.action_type == "workspace.write":
                    result = self.runtime.workspace.write_text(
                        args["path"], args["content"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "file.list":
                    result = self.runtime.file_sandbox.list_entries(
                        args.get("path", ""), limit=args.get("limit", 100),
                        recursive=args.get("recursive", False),
                    )
                elif proposal.action_type == "file.stat":
                    result = self.runtime.file_sandbox.stat(args["path"])
                elif proposal.action_type == "file.read":
                    result = self.runtime.file_sandbox.read(
                        args["path"],
                        offset_bytes=args.get("offset_bytes", 0),
                        length_bytes=args.get("length_bytes", self.runtime.file_sandbox.MAX_READ_CHUNK_BYTES),
                    )
                elif proposal.action_type == "file.write":
                    result = self.runtime.file_sandbox.write(
                        args["path"], args["content_base64"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "file.write_text":
                    result = self.runtime.file_sandbox.write_text(
                        args["path"], args["content"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "file.mkdir":
                    result = self.runtime.file_sandbox.mkdir(
                        args["path"], parents=args.get("parents", False),
                    )
                elif proposal.action_type == "file.delete":
                    result = self.runtime.file_sandbox.delete(
                        args["path"], recursive=args.get("recursive", False),
                    )
                elif proposal.action_type == "file.copy":
                    result = self.runtime.file_sandbox.copy(
                        args["source"], args["destination"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "file.move":
                    result = self.runtime.file_sandbox.move(
                        args["source"], args["destination"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "file.rename":
                    result = self.runtime.file_sandbox.rename(
                        args["path"], args["new_name"], overwrite=args.get("overwrite", False),
                    )
                elif proposal.action_type == "backup.list":
                    result = self.runtime.project_backups.list_backups(
                        project=args.get("project"),
                    )
                elif proposal.action_type == "backup.verify":
                    result = self.runtime.project_backups.verify_backup(args["backup_name"])
                elif proposal.action_type == "backup.create":
                    result = self.runtime.project_backups.backup_project(args["project"])
                elif proposal.action_type == "sandbox.execute":
                    result = self.runtime.sandbox.execute(args["source"])
                elif proposal.action_type == "feedback.record":
                    source_message = self.runtime.store.get_conversation_message(args["message_id"])
                    if source_message is None or source_message.get("role") != "user":
                        raise AgentPolicyError("Feedback must reference a persisted user message")
                    result = self.runtime.feedback.record(
                        args["message_id"], args["rating"], note=args.get("note", ""),
                    )
                elif proposal.action_type == "memory.retention.preview":
                    result = self.runtime.memory_retention.preview(
                        older_than_days=args.get("older_than_days", 30),
                        importance_below=args.get("importance_below", 0.25),
                    )
                elif proposal.action_type == "memory.retention.archive":
                    result = self.runtime.memory_retention.archive_candidates(
                        args["memory_ids"],
                        older_than_days=args.get("older_than_days", 30),
                        importance_below=args.get("importance_below", 0.25),
                    )
                else:
                    raise AgentPolicyError("Action type is not implemented")
                result_id = next((
                    getattr(result, field) for field in
                    ("goal_id", "task_id", "item_id", "memory_id", "promoted_memory_id", "concept_id", "context_id",
                     "decision_id", "link_id", "relation_id", "candidate_id", "route_id", "interruption_id")
                    if getattr(result, field, None) is not None
                ), None)
                if result_id is None and isinstance(result, dict):
                    result_id = next((
                        result.get(field) for field in
                        ("goal_id", "task_id", "item_id", "memory_id", "promoted_memory_id", "concept_id", "context_id",
                         "decision_id", "link_id", "relation_id", "candidate_id", "route_id", "interruption_id")
                        if result.get(field) is not None
                    ), None)
                self.runtime.emit(
                    "agent.action_executed", self.COMPONENT_ID,
                    "Действие Хроники выполнено через Runtime Service",
                    {
                        "proposal_id": proposal_id, "operation_id": operation_id,
                        "action_type": proposal.action_type, "result_id": result_id,
                        "result_type": type(result).__name__,
                    },
                )
                return result

        except Exception as exc:
            self.runtime.emit(
                "agent.action_failed", self.COMPONENT_ID,
                "Действие Хроники не выполнено",
                {
                    "proposal_id": proposal_id, "operation_id": operation_id,
                    "action_type": proposal.action_type,
                    "error": f"{type(exc).__name__}: {str(exc)[:500]}",
                },
            )
            raise

    def _execute_planned_action(
        self, *, plan_id: str, step: dict, approved_by: str,
    ) -> object:
        """Internal bridge used only after the durable ledger records step approval."""
        if not isinstance(approved_by, str) or not approved_by.strip():
            raise AgentPolicyError("A recorded user approval is required")
        proposal = ActionProposal(
            proposal_id=step["step_id"],
            action_type=step["action_type"],
            arguments=dict(step["arguments"]),
            intent=step["intent"],
            rationale=step["rationale"],
            expected_effect=step["expected_effect"],
            risk=step["risk"],
        )
        # Revalidate at the execution boundary; persisted JSON is not trusted.
        validated = self._validate_proposal({
            "action_type": proposal.action_type,
            "arguments": proposal.arguments,
            "intent": proposal.intent,
            "rationale": proposal.rationale,
            "expected_effect": proposal.expected_effect,
            "risk": proposal.risk,
        })
        proposal = ActionProposal(
            proposal_id=step["step_id"],
            action_type=validated.action_type,
            arguments=validated.arguments,
            intent=validated.intent,
            rationale=validated.rationale,
            expected_effect=validated.expected_effect,
            risk=validated.risk,
        )
        with self._lock:
            if proposal.proposal_id in self._pending:
                raise AgentPolicyError("This plan step is already registered for execution")
            self._pending[proposal.proposal_id] = proposal
        try:
            return self.execute(
                proposal.proposal_id, approved=True,
                operation_id=step["operation_id"],
            )
        except Exception:
            with self._lock:
                self._pending.pop(proposal.proposal_id, None)
            raise

    def reject(self, proposal_id: str) -> bool:
        with self._lock:
            proposal = self._pending.pop(proposal_id, None)
            if proposal is None:
                return False
        self.runtime.emit(
            "agent.action_rejected", self.COMPONENT_ID,
            "Пользователь отклонил предложение Хроники",
            {"proposal_id": proposal_id, "action_type": proposal.action_type},
        )
        return True
