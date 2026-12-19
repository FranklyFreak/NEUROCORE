"""Policy-gated, one-action-at-a-time Chronicle agent controller."""
from __future__ import annotations

import json
from dataclasses import dataclass
from threading import Event, RLock
from uuid import uuid4

from neurocore.llm.service import LLMService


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
        "goal.create",
        "task.create",
        "working_memory.add_text",
        "working_memory.select_context",
        "working_memory.set_priority",
        "memory.create",
        "concept.create",
        "attention.recompute",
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
        self._active = False
        self._active_request_id: str | None = None
        self._active_cancel: Event | None = None
        self._done = Event()
        self._done.set()
        self._closed = False

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._active

    def set_auto_allowed(self, action_type: str, enabled: bool) -> None:
        if action_type not in self.ACTIONS:
            raise AgentPolicyError(f"Unknown action permission: {action_type!r}")
        if not isinstance(enabled, bool):
            raise ValueError("enabled must be boolean")
        with self._lock:
            if enabled:
                self._auto_allowed.add(action_type)
            else:
                self._auto_allowed.discard(action_type)
        self.runtime.emit(
            "agent.permission_changed", self.COMPONENT_ID,
            "Пользователь изменил автономное полномочие Хроники",
            {
                "action_type": action_type,
                "enabled": enabled,
                "actor": "user:desktop_interface",
                "scope": "current_runtime_session",
            },
        )

    def auto_allowed(self, action_type: str) -> bool:
        with self._lock:
            return action_type in self._auto_allowed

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

    def propose(self, user_intent: str) -> ActionProposal:
        with self._lock:
            if self._closed:
                raise AgentPolicyError("Agent controller is closed")
            if self._active:
                raise AgentPolicyError("An agent proposal is already being generated")
            if self.runtime.conversation.is_busy:
                raise AgentPolicyError("Finish or cancel the chat request before proposing an action")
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

    def _propose(self, user_intent: str, request_id: str, cancel_event: Event) -> ActionProposal:
        intent = user_intent.strip()
        if not intent or len(intent) > 12000:
            raise ValueError("Action intent must contain 1..12000 characters")
        if not self.runtime.chronicle_connected:
            raise AgentPolicyError("Chronicle must be connected before proposing an action")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise AgentPolicyError("Stop the cognitive cycle before requesting an agent action")
        prompt = (
            "Подготовь ровно одно предложение действия для NEUROCORE. "
            "Не выполняй действие и не утверждай, что оно уже выполнено. "
            "Верни только один JSON-объект без Markdown и без текста до/после. "
            "Схема: {"
            "\"action_type\": string, \"arguments\": object, "
            "\"intent\": string, \"rationale\": string, "
            "\"expected_effect\": string, \"risk\": \"low\"|\"medium\"|\"high\"}. "
            "Разрешённые action_type: goal.create, task.create, working_memory.add_text, "
            "working_memory.select_context, working_memory.set_priority, memory.create, concept.create, attention.recompute. "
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
        if action_type != "none" and action_type not in self.ACTIONS:
            raise AgentPolicyError(f"Action type is not allowed: {action_type!r}")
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
        return ActionProposal(
            str(uuid4()), action_type, dict(args), raw["intent"].strip(),
            raw["rationale"].strip(), raw["expected_effect"].strip(), raw["risk"],
        )

    @staticmethod
    def _only_keys(args: dict, allowed: set[str], required: set[str]) -> None:
        if set(args) - allowed or not required.issubset(args):
            raise AgentPolicyError("Action arguments do not match the allowed schema")

    def _validate_arguments(self, action_type: str, args: dict) -> None:
        schemas = {
            "goal.create": ({"title", "description", "desired_outcome", "parent_goal_id"}, {"title"}),
            "task.create": ({"title", "description", "priority"}, {"title"}),
            "working_memory.add_text": ({"context_id", "content", "priority"}, {"context_id", "content"}),
            "working_memory.select_context": ({"context_id"}, {"context_id"}),
            "working_memory.set_priority": ({"item_id", "priority"}, {"item_id", "priority"}),
            "memory.create": ({"memory_type", "content", "tags"}, {"memory_type", "content"}),
            "concept.create": ({"canonical_name", "description"}, {"canonical_name"}),
            "attention.recompute": (set(), set()),
        }
        if action_type == "none":
            if args:
                raise AgentPolicyError("No-op proposal must not include arguments")
            return
        allowed, required = schemas[action_type]
        self._only_keys(args, allowed, required)
        required_strings = {
            "goal.create": {"title"},
            "task.create": {"title"},
            "working_memory.add_text": {"context_id", "content"},
            "working_memory.select_context": {"context_id"},
            "working_memory.set_priority": {"item_id"},
            "memory.create": {"memory_type", "content"},
            "concept.create": {"canonical_name"},
            "attention.recompute": set(),
        }[action_type]
        string_fields = {
            "title", "description", "desired_outcome", "content",
            "canonical_name", "context_id", "parent_goal_id", "memory_type", "item_id",
        }
        for key, value in args.items():
            if key not in string_fields:
                continue
            if key in required_strings:
                if not isinstance(value, str) or not value.strip():
                    raise AgentPolicyError(f"Required string argument is invalid: {key}")
            elif value is not None and not isinstance(value, str):
                raise AgentPolicyError(f"Invalid string argument: {key}")
            if isinstance(value, str) and len(value) > (256 if key.endswith("_id") else 8000):
                raise AgentPolicyError(f"String argument is too long: {key}")
        if action_type == "working_memory.set_priority":
            priority = args["priority"]
            if isinstance(priority, bool) or not isinstance(priority, (int, float)) or not 0 <= priority <= 1:
                raise AgentPolicyError("Working-memory priority must be between 0 and 1")
        if action_type == "task.create":
            priority = args.get("priority", 0.5)
            if isinstance(priority, bool) or not isinstance(priority, (int, float)) or not 0 <= priority <= 1:
                raise AgentPolicyError("Task priority must be between 0 and 1")
        if action_type == "working_memory.add_text":
            priority = args.get("priority", 0.5)
            if isinstance(priority, bool) or not isinstance(priority, (int, float)) or not 0 <= priority <= 1:
                raise AgentPolicyError("Working-memory priority must be between 0 and 1")
        if action_type == "memory.create":
            if args["memory_type"] not in {"semantic", "episodic"}:
                raise AgentPolicyError("Memory type must be semantic or episodic")
            tags = args.get("tags", [])
            if not isinstance(tags, list) or len(tags) > 20 or any(not isinstance(tag, str) or len(tag) > 80 for tag in tags):
                raise AgentPolicyError("Memory tags must be a list of at most 20 short strings")

    def execute(self, proposal_id: str, *, approved: bool) -> object:
        with self._lock:
            proposal = self._pending.get(proposal_id)
            if proposal is None:
                raise AgentPolicyError("Proposal is missing, expired or already consumed")
            if not approved and proposal.action_type not in self._auto_allowed:
                raise AgentPolicyError("This action requires explicit user approval")
            self._pending.pop(proposal_id, None)
        if not self.runtime.chronicle_connected:
            raise AgentPolicyError("Chronicle was disconnected before action execution")
        if self.runtime.conversation.is_busy or self.is_busy:
            raise AgentPolicyError("Finish the active Chronicle request before executing an action")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise AgentPolicyError("Stop the cognitive cycle before executing an agent action")
        operation_id = str(uuid4())
        self.runtime.emit(
            "agent.action_execution_started", self.COMPONENT_ID,
            "Пользователь подтвердил действие Хроники",
            {
                "proposal_id": proposal_id, "operation_id": operation_id,
                "action_type": proposal.action_type, "source": self.SOURCE,
            },
        )
        try:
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
            else:
                raise AgentPolicyError("Action type is not implemented")
            result_id = next((
                getattr(result, field) for field in
                ("goal_id", "task_id", "item_id", "memory_id", "concept_id", "context_id", "decision_id")
                if getattr(result, field, None) is not None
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
