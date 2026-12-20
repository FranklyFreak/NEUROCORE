"""Bounded autonomous execution over approved NEUROCORE Runtime actions.

The scheduler is opt-in per Runtime session. It never resumes after restart,
never grants permissions, and only auto-approves a small local safe-action set
that the user has explicitly enabled in AgentController.
"""
from __future__ import annotations

import threading
import time
from uuid import uuid4
from typing import Any


class AutonomyError(RuntimeError):
    """Raised when autonomous execution cannot safely start or continue."""


class AutonomyScheduler:
    COMPONENT_ID = "cognition.autonomy_scheduler"

    # This is a second, local safety boundary. Model-supplied risk labels are
    # never trusted to decide whether an operation can run unattended.
    AUTO_SAFE_ACTIONS = frozenset({
        "goal.create",
        "task.create",
        "working_memory.create_context",
        "working_memory.add_text",
        "working_memory.add_memory_reference",
        "working_memory.set_priority",
        "memory.create",
        "concept.create",
        "concept.add_alias",
        "attention.recompute",
        "system.info",
        "json.parse",
        "workspace.list",
        "workspace.read",
        "backup.list",
        "backup.verify",
        "memory.retention.preview",
    })

    def __init__(
        self,
        runtime,
        *,
        max_steps: int = 8,
        max_session_seconds: float = 900.0,
    ) -> None:
        if not isinstance(max_steps, int) or not 1 <= max_steps <= 10:
            raise ValueError("max_steps must be between 1 and 10")
        if not 30.0 <= max_session_seconds <= 3600.0:
            raise ValueError("max_session_seconds must be between 30 and 3600")
        self.runtime = runtime
        self.max_steps = max_steps
        self.max_session_seconds = float(max_session_seconds)
        self._lock = threading.RLock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._closed = False
        self._state = "stopped"
        self._session_id: str | None = None
        self._plan_id: str | None = None
        self._intent = ""
        self._steps_executed = 0
        self._started_at: float | None = None
        self._last_error: str | None = None
        self._pause_reason: str | None = None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            elapsed = (
                max(0.0, time.monotonic() - self._started_at)
                if self._started_at is not None else 0.0
            )
            return {
                "state": self._state,
                "session_id": self._session_id,
                "plan_id": self._plan_id,
                "intent": self._intent,
                "steps_executed": self._steps_executed,
                "max_steps": self.max_steps,
                "elapsed_seconds": round(elapsed, 2),
                "max_session_seconds": self.max_session_seconds,
                "pause_reason": self._pause_reason,
                "last_error": self._last_error,
                "thread_alive": self._thread is not None and self._thread.is_alive(),
            }

    @property
    def is_active(self) -> bool:
        with self._lock:
            return self._state in {"starting", "running", "stopping"}

    def start(self, intent: str, *, plan_id: str | None = None) -> str:
        intent = intent.strip() if isinstance(intent, str) else ""
        if plan_id is None and (not intent or len(intent) > 12000):
            raise ValueError("Autonomous intent must contain 1..12000 characters")
        if not self.runtime.chronicle_connected:
            raise AutonomyError("Chronicle must be connected before autonomous execution")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise AutonomyError("Stop the cognitive cycle before autonomous execution")
        if self.runtime.conversation.is_busy or self.runtime.agent.is_busy:
            raise AutonomyError("Finish the active Chronicle request before autonomous execution")
        with self._lock:
            if self._closed:
                raise AutonomyError("Autonomy scheduler is closed")
            if self._thread is not None and self._thread.is_alive():
                raise AutonomyError("An autonomous session is already active")
            self._stop_event.clear()
            self._session_id = str(uuid4())
            self._plan_id = plan_id
            self._intent = intent
            self._steps_executed = 0
            self._started_at = time.monotonic()
            self._last_error = None
            self._pause_reason = None
            self._state = "starting"
            session_id = self._session_id
            self._thread = threading.Thread(
                target=self._run,
                args=(session_id, intent, plan_id),
                name="neurocore-autonomy",
                daemon=False,
            )
            thread = self._thread
        self.runtime.emit(
            "autonomy.session_started", self.COMPONENT_ID,
            "Пользователь запустил ограниченную автономную сессию Хроники",
            {
                "session_id": session_id, "plan_id": plan_id,
                "intent": intent, "max_steps": self.max_steps,
                "max_session_seconds": self.max_session_seconds,
                "auto_safe_actions": sorted(self.AUTO_SAFE_ACTIONS),
            },
        )
        thread.start()
        return session_id

    def resume(self, plan_id: str) -> str:
        if not isinstance(plan_id, str) or not plan_id.strip():
            raise ValueError("A plan ID is required to resume autonomous execution")
        return self.start("", plan_id=plan_id)

    def request_stop(self) -> None:
        with self._lock:
            if self._state not in {"starting", "running"}:
                return
            self._state = "stopping"
            self._stop_event.set()
            session_id = self._session_id
            plan_id = self._plan_id
        if plan_id and self.runtime.operation_ledger.available:
            try:
                plan = self.runtime.operation_ledger.get_plan(plan_id)
                if plan["status"] in {"draft", "active"}:
                    self.runtime.operation_ledger.request_stop(plan_id)
            except Exception:
                # The stop event remains authoritative if the plan was
                # concurrently completed or already moved to a terminal state.
                pass
        elif plan_id is None:
            self.runtime.execution_plans.cancel_proposal()
        self.runtime.emit(
            "autonomy.stop_requested", self.COMPONENT_ID,
            "Запрошена остановка автономной сессии после текущего действия",
            {"session_id": session_id, "plan_id": plan_id},
        )

    def wait(self, timeout: float | None = None) -> bool:
        with self._lock:
            thread = self._thread
        if thread is None:
            return True
        thread.join(timeout)
        return not thread.is_alive()

    def close(self, timeout: float = 310.0) -> bool:
        with self._lock:
            self._closed = True
        self.request_stop()
        return self.wait(max(0.0, timeout))

    def _set_state(self, state: str, *, reason: str | None = None, error: str | None = None) -> None:
        with self._lock:
            self._state = state
            self._pause_reason = reason
            self._last_error = error

    def _run(self, session_id: str, intent: str, plan_id: str | None) -> None:
        started = time.monotonic()
        terminal_event = "autonomy.session_paused"
        terminal_message = "Автономная сессия приостановлена"
        terminal_data: dict[str, Any] = {"session_id": session_id}
        try:
            if self._stop_event.is_set():
                self._set_state("stopped", reason="user_stop")
                terminal_event = "autonomy.session_stopped"
                terminal_message = "Автономная сессия остановлена пользователем"
                terminal_data["reason"] = "user_stop"
                return
            self._set_state("running")
            if plan_id is None:
                plan = self.runtime.execution_plans.propose_with_chronicle(intent)
                plan_id = plan["plan_id"]
                with self._lock:
                    self._plan_id = plan_id
            else:
                plan = self.runtime.operation_ledger.get_plan(plan_id)
            terminal_data["plan_id"] = plan_id

            while not self._stop_event.is_set():
                elapsed = time.monotonic() - started
                if elapsed >= self.max_session_seconds:
                    self._set_state("paused", reason="session_time_budget_exhausted")
                    terminal_data["reason"] = "session_time_budget_exhausted"
                    break
                with self._lock:
                    executed = self._steps_executed
                if executed >= self.max_steps:
                    self._set_state("paused", reason="step_budget_exhausted")
                    terminal_data["reason"] = "step_budget_exhausted"
                    break

                plan = self.runtime.operation_ledger.get_plan(plan_id)
                if plan["status"] == "completed":
                    self._set_state("completed")
                    terminal_event = "autonomy.session_completed"
                    terminal_message = "Автономная сессия завершена: все шаги плана выполнены"
                    terminal_data["reason"] = "plan_completed"
                    break
                if plan["status"] in {"cancelled", "failed"}:
                    self._set_state("paused", reason=f"plan_{plan['status']}")
                    terminal_data["reason"] = f"plan_{plan['status']}"
                    break
                if plan["status"] == "paused":
                    self._set_state("paused", reason="plan_paused")
                    terminal_data["reason"] = "plan_paused"
                    break

                step = self._next_ready_step(plan)
                if step is None:
                    unresolved = [
                        item for item in plan["steps"]
                        if item["status"] not in {"succeeded", "skipped", "cancelled"}
                    ]
                    reason = "unresolved_plan_step" if unresolved else "plan_has_no_runnable_step"
                    self._set_state("paused", reason=reason)
                    terminal_data["reason"] = reason
                    break

                if step["status"] == "awaiting_approval":
                    action = step["action_type"]
                    policy = self.runtime.agent.permission_policy(action)
                    auto_safe = (
                        action in self.AUTO_SAFE_ACTIONS
                        and action not in self.runtime.agent.ALWAYS_CONFIRM_ACTIONS
                        and policy["mode"] == "user_opt_in"
                        and bool(policy["enabled"])
                    )
                    if not auto_safe:
                        reason = f"approval_required:{action}"
                        self._set_state("paused", reason=reason)
                        terminal_data["reason"] = reason
                        terminal_data["step_id"] = step["step_id"]
                        self.runtime.emit(
                            "autonomy.approval_required", self.COMPONENT_ID,
                            "Автономность остановлена: шаг требует подтверждения пользователя",
                            {
                                "session_id": session_id, "plan_id": plan_id,
                                "step_id": step["step_id"], "action_type": action,
                                "policy": policy, "reason": reason,
                            },
                        )
                        break
                    self.runtime.execution_plans.approve_step(
                        plan_id, step["step_id"], actor="autonomy:session_policy",
                    )
                    plan = self.runtime.operation_ledger.get_plan(plan_id)
                    step = next(item for item in plan["steps"] if item["step_id"] == step["step_id"])

                if step["status"] != "approved":
                    self._set_state("paused", reason=f"step_status:{step['status']}")
                    terminal_data["reason"] = f"step_status:{step['status']}"
                    terminal_data["step_id"] = step["step_id"]
                    break

                if self._stop_event.is_set():
                    break
                result_plan = self.runtime.execution_plans.execute_step(plan_id, step["step_id"])
                with self._lock:
                    self._steps_executed += 1
                completed = next(item for item in result_plan["steps"] if item["step_id"] == step["step_id"])
                verification = (completed.get("result") or {}).get("outcome_verification", {})
                if completed["status"] != "succeeded" or verification.get("status") != "verified":
                    reason = (
                        "action_failed" if completed["status"] != "succeeded"
                        else "postcondition_unverified"
                    )
                    self._set_state("paused", reason=reason)
                    terminal_data.update({
                        "reason": reason, "step_id": step["step_id"],
                        "verification": verification,
                    })
                    break

            if self._stop_event.is_set():
                self._set_state("stopped", reason="user_stop")
                terminal_event = "autonomy.session_stopped"
                terminal_message = "Автономная сессия остановлена пользователем"
                terminal_data["reason"] = "user_stop"
        except Exception as exc:
            if self._stop_event.is_set():
                self._set_state("stopped", reason="user_stop")
                terminal_event = "autonomy.session_stopped"
                terminal_message = "Автономная сессия остановлена пользователем"
                terminal_data["reason"] = "user_stop"
            else:
                error = f"{type(exc).__name__}: {str(exc)[:800]}"
                self._set_state("failed", error=error)
                terminal_event = "autonomy.session_failed"
                terminal_message = "Автономная сессия завершилась ошибкой"
                terminal_data.update({"error": error, "plan_id": plan_id})
        finally:
            if self._stop_event.is_set() and plan_id and self.runtime.operation_ledger.available:
                try:
                    pending_plan = self.runtime.operation_ledger.get_plan(plan_id)
                    if pending_plan["status"] in {"draft", "active"}:
                        self.runtime.operation_ledger.request_stop(plan_id)
                except Exception:
                    pass
            terminal_data.update(self.snapshot())
            self.runtime.emit(terminal_event, self.COMPONENT_ID, terminal_message, terminal_data)
            with self._lock:
                self._thread = None

    @staticmethod
    def _next_ready_step(plan: dict[str, Any]) -> dict[str, Any] | None:
        steps = plan.get("steps", [])
        for step in steps:
            if step["status"] in {"succeeded", "skipped", "cancelled", "failed", "interrupted", "running"}:
                continue
            dependencies = step.get("dependencies", [])
            states = {item["step_id"]: item["status"] for item in steps}
            if all(states.get(dep) == "succeeded" for dep in dependencies):
                return step
        return None
