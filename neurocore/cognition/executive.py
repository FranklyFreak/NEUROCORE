"""Durable, approval-gated execution plans and operation ledger.

Plans are executed one step at a time. Every step requires a separate approval.
A process restart during an action leaves an interrupted/unknown outcome that
must be reconciled by a human; the service never retries it automatically.
"""
from __future__ import annotations

import json
from dataclasses import asdict, is_dataclass
from datetime import datetime, timezone
from typing import Any
from threading import Event, RLock
from uuid import uuid4, uuid5, NAMESPACE_URL

from neurocore.core.tracing import component_call


class PlanPolicyError(RuntimeError):
    """Raised when a plan violates execution policy."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


class OperationLedger:
    COMPONENT_ID = "cognition.operation_ledger"

    def __init__(self, runtime) -> None:
        self.runtime = runtime
        self.store = runtime.store
        self.available = (
            self.store.has_table("execution_plans")
            and self.store.has_table("execution_plan_steps")
        )
        recovered = (
            self.store.recover_running_execution_steps(_now())
            if self.available else []
        )
        for item in recovered:
            self.runtime.emit(
                "execution.step_interrupted", self.COMPONENT_ID,
                "После перезапуска обнаружен незавершённый шаг; результат неизвестен",
                item,
            )

    @property
    def has_running_steps(self) -> bool:
        return (
            self.available and self.store.has_table("execution_plan_steps")
            and self.store.has_running_execution_steps()
        )

    def _require_available(self) -> None:
        if not self.available:
            raise PlanPolicyError("Execution ledger schema is not available in this Runtime")

    def get_plan(self, plan_id: str) -> dict[str, Any]:
        self._require_available()
        return self.store.get_execution_plan(plan_id)

    def list_plans(self, limit: int = 100) -> list[dict[str, Any]]:
        self._require_available()
        return self.store.list_execution_plans(limit)

    def approve_step(self, plan_id: str, step_id: str, actor: str) -> dict[str, Any]:
        self._require_available()
        actor = actor.strip() if isinstance(actor, str) else ""
        if not actor:
            raise ValueError("An approving actor is required")
        plan = self.store.approve_execution_step(plan_id, step_id, actor, _now())
        self.runtime.emit(
            "execution.step_approved", self.COMPONENT_ID,
            "Пользователь отдельно подтвердил шаг плана",
            {"plan_id": plan_id, "step_id": step_id, "actor": actor},
        )
        return plan

    def start_step(self, plan_id: str, step_id: str) -> dict[str, Any]:
        self._require_available()
        plan = self.store.start_execution_step(plan_id, step_id, _now())
        step = next(item for item in plan["steps"] if item["step_id"] == step_id)
        self.runtime.emit(
            "execution.step_started", self.COMPONENT_ID,
            "Начато выполнение подтверждённого шага плана",
            {"plan_id": plan_id, "step_id": step_id, "operation_id": step["operation_id"],
             "action_type": step["action_type"]},
        )
        return plan

    def finish_step(
        self, plan_id: str, step_id: str, *, succeeded: bool,
        result: dict[str, Any] | None = None, result_id: str | None = None,
        error: str | None = None,
    ) -> dict[str, Any]:
        self._require_available()
        plan = self.store.finish_execution_step(
            plan_id, step_id, succeeded=succeeded, result=result,
            result_id=result_id, error=error, completed_at=_now(),
        )
        self.runtime.emit(
            "execution.step_succeeded" if succeeded else "execution.step_failed",
            self.COMPONENT_ID,
            "Шаг плана выполнен" if succeeded else "Шаг плана завершился ошибкой",
            {"plan_id": plan_id, "step_id": step_id, "result_id": result_id,
             "error": error, "plan_status": plan["status"]},
        )
        if plan["status"] == "completed":
            self.runtime.emit(
                "execution.plan_completed", self.COMPONENT_ID,
                "Все шаги плана успешно завершены", {"plan_id": plan_id},
            )
        return plan

    def request_stop(self, plan_id: str) -> dict[str, Any]:
        self._require_available()
        plan = self.store.request_execution_stop(plan_id, _now())
        self.runtime.emit(
            "execution.stop_requested", self.COMPONENT_ID,
            "Запрошена остановка плана после текущего шага",
            {"plan_id": plan_id, "status": plan["status"]},
        )
        return plan

    def resume(self, plan_id: str) -> dict[str, Any]:
        self._require_available()
        plan = self.store.resume_execution_plan(plan_id, _now())
        self.runtime.emit(
            "execution.plan_resumed", self.COMPONENT_ID,
            "План явно возобновлён пользователем", {"plan_id": plan_id},
        )
        return plan

    def cancel(self, plan_id: str) -> dict[str, Any]:
        self._require_available()
        plan = self.store.cancel_execution_plan(plan_id, _now())
        self.runtime.emit(
            "execution.plan_cancelled", self.COMPONENT_ID,
            "План отменён пользователем", {"plan_id": plan_id},
        )
        return plan

    def resolve_interrupted(
        self, plan_id: str, step_id: str, resolution: str, *,
        actor: str, observed_result_id: str | None = None, note: str,
    ) -> dict[str, Any]:
        self._require_available()
        plan = self.store.resolve_interrupted_execution_step(
            plan_id, step_id, resolution, actor, observed_result_id, note, _now(),
        )
        self.runtime.emit(
            "execution.interruption_reconciled", self.COMPONENT_ID,
            "Пользователь вручную разрешил неопределённый результат шага",
            {"plan_id": plan_id, "step_id": step_id, "resolution": resolution,
             "actor": actor, "observed_result_id": observed_result_id, "note": note[:1000]},
        )
        return plan


class OutcomeEvaluator:
    """Checks supported postconditions against actual Runtime state."""

    COMPONENT_ID = "cognition.outcome_evaluator"

    def __init__(self, runtime) -> None:
        self.runtime = runtime

    def verify(self, step: dict[str, Any], result: Any) -> dict[str, Any]:
        action = step["action_type"]
        args = step["arguments"]
        result_id = ExecutionPlanService._result_id(result)
        try:
            if action == "task.create" and result_id:
                observed = self.runtime.tasks.get_task(result_id)
                return {"status": "verified", "check": "task_exists", "observed_id": observed.task_id}
            if action == "goal.create" and result_id:
                observed = self.runtime.goals.get_goal(result_id)
                return {"status": "verified", "check": "goal_exists", "observed_id": observed.goal_id}
            if action == "working_memory.create_context" and result_id:
                observed = self.runtime.working_memory.get_context(result_id)
                return {"status": "verified", "check": "context_exists", "observed_id": observed.context_id}
            if action == "working_memory.add_text" and result_id:
                observed = self.runtime.working_memory.get_item(result_id)
                return {"status": "verified", "check": "working_item_exists", "observed_id": observed.item_id}
            if action == "working_memory.add_memory_reference" and result_id:
                observed = self.runtime.working_memory.get_item(result_id)
                valid = observed.memory_id == args["memory_id"]
                return {"status": "verified" if valid else "failed",
                        "check": "memory_reference_matches", "observed_memory_id": observed.memory_id}
            if action == "working_memory.set_context_status":
                observed = self.runtime.working_memory.get_context(args["context_id"])
                valid = observed.status == args["status"]
                return {"status": "verified" if valid else "failed",
                        "check": "context_status", "observed_status": observed.status}
            if action == "working_memory.select_context":
                observed = self.runtime.working_memory.get_current_context()
                valid = observed is not None and observed.context_id == args["context_id"]
                return {"status": "verified" if valid else "failed",
                        "check": "current_context", "observed_context_id": observed.context_id if observed else None}
            if action == "working_memory.set_priority":
                observed = self.runtime.working_memory.get_item(args["item_id"])
                valid = abs(observed.priority - float(args["priority"])) < 1e-9
                return {"status": "verified" if valid else "failed",
                        "check": "working_item_priority", "observed_priority": observed.priority}
            if action == "working_memory.remove_item":
                observed = self.runtime.working_memory.get_item(args["item_id"])
                valid = observed.status == "removed"
                return {"status": "verified" if valid else "failed",
                        "check": "working_item_removed", "observed_status": observed.status}
            if action == "memory.create" and result_id:
                observed = self.runtime.memory.get(result_id)
                return {"status": "verified", "check": "memory_exists", "observed_id": observed.memory_id}
            if action == "memory.update":
                observed = self.runtime.memory.get(args["memory_id"])
                valid = observed.content == args["content"]
                return {"status": "verified" if valid else "failed",
                        "check": "memory_content", "observed_id": observed.memory_id}
            if action == "concept.create" and result_id:
                observed = self.runtime.knowledge.get_concept(result_id)
                return {"status": "verified", "check": "concept_exists", "observed_id": observed.concept_id}
            if action == "memory_intake.review_candidate":
                observed = self.runtime.memory_intake.get(args["candidate_id"])
                valid = observed.status == args["decision"]
                return {"status": "verified" if valid else "failed",
                        "check": "memory_candidate_decision", "observed_status": observed.status,
                        "promoted_memory_id": observed.promoted_memory_id}
            if action == "system.info":
                observed = self.runtime.system_info.snapshot()
                valid = isinstance(result, dict) and result.get("os") == observed.get("os")
                return {"status": "verified" if valid else "failed", "check": "system_info_snapshot"}
            if action == "json.parse":
                observed = self.runtime.json_parser.parse(args["text"])
                valid = result == observed
                return {"status": "verified" if valid else "failed", "check": "json_parse_result"}
            if action == "workspace.list":
                observed = self.runtime.workspace.list_files(
                    args.get("path", ""), limit=args.get("limit", 100),
                )
                valid = result == observed
                return {"status": "verified" if valid else "failed", "check": "workspace_listing"}
            if action == "workspace.read":
                observed = self.runtime.workspace.read_text(args["path"])
                valid = isinstance(result, dict) and result.get("content") == observed
                return {"status": "verified" if valid else "failed", "check": "workspace_file_content"}
            if action == "workspace.write":
                observed = self.runtime.workspace.read_text(args["path"])
                valid = observed == args["content"]
                return {"status": "verified" if valid else "failed", "check": "workspace_file_written"}
            if action == "backup.list":
                observed = self.runtime.project_backups.list_backups(project=args.get("project"))
                valid = result == observed
                return {"status": "verified" if valid else "failed", "check": "backup_listing"}
            if action == "backup.verify":
                observed = self.runtime.project_backups.verify_backup(args["backup_name"])
                valid = observed.get("status") == "verified" and result == observed
                return {"status": "verified" if valid else "failed", "check": "backup_integrity"}
            if action == "backup.create":
                observed = self.runtime.project_backups.verify_backup(result["backup_name"])
                valid = observed.get("status") == "verified" and result.get("verification") == "verified"
                return {"status": "verified" if valid else "failed", "check": "backup_created_and_verified"}
        except Exception as exc:
            return {
                "status": "failed", "check": "runtime_postcondition",
                "error": f"{type(exc).__name__}: {str(exc)[:500]}",
            }
        return {
            "status": "unverified",
            "check": "no_deterministic_postcondition",
            "reason": f"No read-only postcondition verifier is registered for {action}.",
            "result_id": result_id,
        }


class ExecutionPlanService:
    COMPONENT_ID = "cognition.execution_planner"

    def __init__(self, runtime, ledger: OperationLedger) -> None:
        self.runtime = runtime
        self.ledger = ledger
        self._lock = RLock()
        self._active_request_id: str | None = None
        self._active_cancel: Event | None = None
        self._idle = Event()
        self._idle.set()
        self._closed = False

    def propose_with_chronicle(self, user_intent: str) -> dict[str, Any]:
        intent = user_intent.strip() if isinstance(user_intent, str) else ""
        if not intent or len(intent) > 12000:
            raise ValueError("Plan intent must contain 1..12000 characters")
        if not self.runtime.chronicle_connected:
            raise PlanPolicyError("Chronicle must be connected before proposing a plan")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise PlanPolicyError("Stop the cognitive cycle before proposing a plan")
        if self.runtime.agent.is_busy or self.runtime.conversation.is_busy:
            raise PlanPolicyError("Another Chronicle request is already active")
        request_id = str(uuid4())
        cancel_event = Event()
        with self._lock:
            if self._closed:
                raise PlanPolicyError("Execution planner is closed")
            if self._active_request_id is not None:
                raise PlanPolicyError("Another plan proposal is already being generated")
            self._active_request_id = request_id
            self._active_cancel = cancel_event
            self._idle.clear()
        try:
            prompt = (
                "Подготовь многошаговый план для NEUROCORE, но НЕ выполняй ни одного шага. "
                "Верни только JSON с полями intent, rationale, expected_outcome, steps. "
                "В steps должно быть от 1 до 10 объектов с полями action_type, arguments, intent, "
                "rationale, expected_effect, risk и необязательными depends_on (индексы предыдущих шагов) "
                "и compensation_for (индекс шага, который эта операция компенсирует). "
                "Каждый шаг должен быть одной операцией из allowlist. "
                "Для всех шагов потребуется отдельное подтверждение пользователя. "
                "Указывай зависимости явно; по умолчанию шаг зависит от предыдущего. "
                "Компенсационные шаги должны описывать безопасное обратное действие, если оно реально возможно. "
                "Не выдумывай ID и используй только реальные идентификаторы из контекста. "
                "Не включай shell, произвольный Python, unrestricted filesystem, HTTP или SQL. "
                "Для файлов допускаются только workspace.list/read/write внутри ограниченной рабочей зоны; "
                "workspace.write всегда требует отдельного подтверждения пользователя. "
                f"Разрешённые action_type: {', '.join(sorted(self.runtime.agent.ACTIONS))}. "
                f"Схемы аргументов: {json.dumps(self.runtime.agent.ACTION_GUIDE, ensure_ascii=False, sort_keys=True)}. "
                f"Намерение пользователя: {intent}"
            )
            if not self.runtime.model_request_lock.acquire(blocking=False):
                raise PlanPolicyError("Another Chronicle model request is already active")
            try:
                with component_call(self.runtime, self.COMPONENT_ID, "llm.agent_proposal_service", "propose_execution_plan"):
                    response = self.runtime.agent_llm.generate(
                        prompt, request_id=request_id, cancel_event=cancel_event,
                    )
            finally:
                self.runtime.model_request_lock.release()
            if len(response.text) > 100000:
                raise PlanPolicyError("Chronicle plan exceeds the configured response size")
            payload_text = response.text.strip()
            if payload_text.startswith("```"):
                payload_text = payload_text.split("\n", 1)[-1]
                if payload_text.endswith("```"):
                    payload_text = payload_text[:-3].strip()
            raw = json.loads(payload_text)
            if not isinstance(raw, dict) or set(raw) != {
                "intent", "rationale", "expected_outcome", "steps"
            }:
                raise PlanPolicyError("Plan response has missing or unexpected fields")
            if not isinstance(raw["steps"], list) or not 1 <= len(raw["steps"]) <= 10:
                raise PlanPolicyError("Chronicle plan must contain 1..10 steps")
            plan = self.create_plan(
                raw["intent"], raw["steps"], rationale=raw["rationale"],
                expected_outcome=raw["expected_outcome"],
                created_by="agent:chronicle", idempotency_key=request_id,
            )
            self.runtime.emit(
                "agent.plan_proposed", self.COMPONENT_ID,
                "Хроника предложила многошаговый план; исполнение не начиналось",
                {"plan_id": plan["plan_id"], "step_count": len(plan["steps"]),
                 "request_id": request_id},
            )
            return plan
        except Exception as exc:
            self.runtime.emit(
                "agent.plan_proposal_failed", self.COMPONENT_ID,
                "Хроника не смогла подготовить допустимый план",
                {"request_id": request_id, "error": f"{type(exc).__name__}: {str(exc)[:500]}"},
            )
            raise
        finally:
            with self._lock:
                if self._active_request_id == request_id:
                    self._active_request_id = None
                    self._active_cancel = None
                    self._idle.set()

    def cancel_proposal(self) -> None:
        with self._lock:
            request_id = self._active_request_id
            cancel_event = self._active_cancel
            if cancel_event is not None:
                cancel_event.set()
        if request_id is not None:
            self.runtime.agent_llm.cancel(request_id)

    def close(self, timeout: float = 310.0) -> bool:
        with self._lock:
            self._closed = True
        self.cancel_proposal()
        return self._idle.wait(max(0.0, timeout))

    def create_plan(
        self, intent: str, steps: list[dict[str, Any]], *,
        rationale: str = "", expected_outcome: str = "",
        created_by: str = "user:desktop_interface",
        idempotency_key: str | None = None,
    ) -> dict[str, Any]:
        if not self.ledger.available:
            raise PlanPolicyError("Execution ledger schema is not available in this Runtime")
        intent = intent.strip() if isinstance(intent, str) else ""
        if not intent or len(intent) > 12000:
            raise ValueError("Plan intent must contain 1..12000 characters")
        if not isinstance(steps, list) or not 1 <= len(steps) <= 10:
            raise ValueError("A plan must contain between 1 and 10 steps")
        if not isinstance(created_by, str) or not created_by.strip():
            raise ValueError("Plan creator is required")
        if not isinstance(rationale, str) or not isinstance(expected_outcome, str):
            raise ValueError("Plan rationale and expected outcome must be strings")
        request_key = idempotency_key or str(uuid4())
        if not isinstance(request_key, str) or not request_key.strip() or len(request_key) > 200:
            raise ValueError("Plan idempotency key must contain 1..200 characters")
        existing_plans = self.ledger.list_plans(limit=100)
        if any(plan["status"] in {"draft", "active", "paused"} and plan["idempotency_key"] != request_key for plan in existing_plans):
            raise PlanPolicyError("An unfinished execution plan already exists; resume or cancel it first")
        plan_id = str(uuid5(NAMESPACE_URL, f"neurocore-plan:{request_key}"))
        step_ids = [
            str(uuid5(NAMESPACE_URL, f"neurocore-plan:{request_key}:step:{index}"))
            for index in range(len(steps))
        ]
        prepared: list[dict[str, Any]] = []
        for index, raw in enumerate(steps):
            if not isinstance(raw, dict):
                raise PlanPolicyError("Every plan step must be an object")
            allowed_step_keys = {
                "action_type", "arguments", "intent", "rationale",
                "expected_effect", "risk", "depends_on", "compensation_for",
            }
            if set(raw) - allowed_step_keys:
                raise PlanPolicyError("Plan step contains unsupported fields")
            dependencies = raw.get("depends_on", [index - 1] if index else [])
            if (not isinstance(dependencies, list)
                    or any(not isinstance(dep, int) or isinstance(dep, bool) or dep < 0 or dep >= index
                           for dep in dependencies)
                    or len(set(dependencies)) != len(dependencies)):
                raise PlanPolicyError("Step dependencies must reference earlier step indexes")
            proposal_data = {
                "action_type": raw.get("action_type"),
                "arguments": raw.get("arguments", {}),
                "intent": raw.get("intent") or intent,
                "rationale": raw.get("rationale") or rationale or "Шаг утверждён в составе плана",
                "expected_effect": raw.get("expected_effect") or "Выполнить согласованный шаг плана",
                "risk": raw.get("risk") or "medium",
            }
            proposal = self.runtime.agent._validate_proposal(proposal_data)
            if proposal.action_type == "none":
                raise PlanPolicyError("A plan cannot contain a no-op step")
            compensation_index = raw.get("compensation_for")
            if compensation_index is not None:
                if not isinstance(compensation_index, int) or isinstance(compensation_index, bool) or not 0 <= compensation_index < index:
                    raise PlanPolicyError("Compensation must reference an earlier step")
                if "depends_on" not in raw:
                    dependencies = [compensation_index]
                elif compensation_index not in dependencies:
                    dependencies = [*dependencies, compensation_index]
            prepared.append({
                "step_id": step_ids[index],
                "position": index,
                "action_type": proposal.action_type,
                "arguments": proposal.arguments,
                "intent": proposal.intent,
                "rationale": proposal.rationale,
                "expected_effect": proposal.expected_effect,
                "risk": proposal.risk,
                "dependencies": [step_ids[item] for item in dependencies],
                "idempotency_key": str(uuid5(NAMESPACE_URL, f"neurocore-plan:{request_key}:idempotency:{index}")),
                "operation_id": str(uuid5(NAMESPACE_URL, f"neurocore-plan:{request_key}:operation:{index}")),
                "compensation_for_step_id": step_ids[compensation_index]
                    if compensation_index is not None else None,
            })
        created_at = _now()
        plan = self.runtime.store.create_execution_plan(
            {
                "plan_id": plan_id, "intent": intent,
                "rationale": rationale[:2000],
                "expected_outcome": expected_outcome[:2000],
                "created_at": created_at, "created_by": created_by,
                "idempotency_key": request_key,
            },
            prepared,
        )
        self.runtime.emit(
            "execution.plan_created", self.COMPONENT_ID,
            "Создан многошаговый план; каждый шаг ожидает отдельного подтверждения",
            {"plan_id": plan_id, "step_ids": step_ids, "step_count": len(prepared),
             "created_by": created_by},
        )
        return plan

    def approve_step(self, plan_id: str, step_id: str, actor: str = "user:desktop_interface"):
        return self.ledger.approve_step(plan_id, step_id, actor)

    @staticmethod
    def _result_id(result: Any) -> str | None:
        fields = (
            "goal_id", "task_id", "item_id", "memory_id", "promoted_memory_id",
            "concept_id", "context_id", "decision_id", "link_id", "relation_id",
            "candidate_id", "route_id", "interruption_id",
        )
        for field in fields:
            value = getattr(result, field, None)
            if value is not None:
                return str(value)
        if isinstance(result, dict):
            for field in fields:
                if result.get(field) is not None:
                    return str(result[field])
        return None

    @staticmethod
    def _safe_result(result: Any) -> dict[str, Any]:
        if is_dataclass(result):
            value = asdict(result)
        elif isinstance(result, dict):
            value = result
        else:
            value = {"type": type(result).__name__, "representation": str(result)[:1000]}
        encoded = json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)
        if len(encoded) > 8000:
            return {"type": type(result).__name__, "truncated": True, "preview": encoded[:7900]}
        return value

    def execute_step(self, plan_id: str, step_id: str) -> dict[str, Any]:
        plan = self.runtime.store.get_execution_plan(plan_id)
        step = next((item for item in plan["steps"] if item["step_id"] == step_id), None)
        if step is None:
            raise KeyError(step_id)
        if step["status"] != "approved" or not step.get("approved_by"):
            raise PlanPolicyError("Every plan step requires its own recorded user approval")
        self.ledger.start_step(plan_id, step_id)
        try:
            result = self.runtime.agent._execute_planned_action(
                plan_id=plan_id, step=step, approved_by=step["approved_by"],
            )
            verification = self.runtime.outcome_evaluator.verify(step, result)
            safe_result = self._safe_result(result)
            safe_result["outcome_verification"] = verification
            return self.ledger.finish_step(
                plan_id, step_id, succeeded=verification["status"] != "failed",
                result=safe_result, result_id=self._result_id(result),
                error=verification.get("error") if verification["status"] == "failed" else None,
            )
        except Exception as exc:
            self.ledger.finish_step(
                plan_id, step_id, succeeded=False,
                error=f"{type(exc).__name__}: {str(exc)[:1000]}",
            )
            raise
