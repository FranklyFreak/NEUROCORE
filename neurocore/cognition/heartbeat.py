"""Idle-triggered heartbeat for already-approved, durable execution plans.

The heartbeat does not invent goals, create plans, or grant permissions. It can
start at most one eligible plan per user-idle period, and only the existing
AutonomyScheduler may execute its independently approved safe actions.
"""
from __future__ import annotations

import threading
import time
from typing import Any


class HeartbeatError(RuntimeError):
    """Raised when heartbeat configuration or lifecycle is invalid."""


class HeartbeatService:
    COMPONENT_ID = "cognition.heartbeat"

    def __init__(self, runtime, *, poll_interval_seconds: float = 1.0) -> None:
        if not 0.1 <= float(poll_interval_seconds) <= 60.0:
            raise ValueError("poll_interval_seconds must be between 0.1 and 60")
        self.runtime = runtime
        self.poll_interval_seconds = float(poll_interval_seconds)
        self._lock = threading.RLock()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._enabled = False
        self._closed = False
        self._idle_threshold_seconds = 300.0
        self._last_activity = time.monotonic()
        self._idle_cycle_consumed = False
        self._last_plan_id: str | None = None
        self._last_error: str | None = None
        self._last_activity_event_at = 0.0

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            idle_for = max(0.0, time.monotonic() - self._last_activity)
            thread_alive = self._thread is not None and self._thread.is_alive()
            return {
                "enabled": self._enabled,
                "state": "running" if thread_alive and self._enabled else (
                    "armed" if self._enabled else "stopped"
                ),
                "idle_threshold_seconds": self._idle_threshold_seconds,
                "idle_seconds": round(idle_for, 2),
                "idle_cycle_consumed": self._idle_cycle_consumed,
                "last_plan_id": self._last_plan_id,
                "last_error": self._last_error,
                "thread_alive": thread_alive,
            }

    @property
    def enabled(self) -> bool:
        with self._lock:
            return self._enabled

    def enable(self, *, idle_threshold_seconds: float = 300.0) -> None:
        threshold = float(idle_threshold_seconds)
        if not 5.0 <= threshold <= 86400.0:
            raise ValueError("idle_threshold_seconds must be between 5 and 86400")
        with self._lock:
            if self._closed:
                raise HeartbeatError("Heartbeat service is closed")
            if self._enabled:
                raise HeartbeatError("Heartbeat is already enabled")
            self._idle_threshold_seconds = threshold
            self._last_activity = time.monotonic()
            self._idle_cycle_consumed = False
            self._last_plan_id = None
            self._last_error = None
            self._enabled = True
            self._wake.clear()
            self._thread = threading.Thread(
                target=self._run, name="neurocore-heartbeat", daemon=True,
            )
            thread = self._thread
        self.runtime.emit(
            "heartbeat.enabled", self.COMPONENT_ID,
            "Heartbeat включён пользователем; автозапуск после рестарта не предусмотрен",
            {"idle_threshold_seconds": threshold},
        )
        thread.start()

    def disable(self, *, reason: str = "user_disabled") -> None:
        with self._lock:
            was_enabled = self._enabled
            self._enabled = False
            self._wake.set()
        if was_enabled:
            self.runtime.emit(
                "heartbeat.disabled", self.COMPONENT_ID,
                "Heartbeat отключён; уже начатая операция не отменяется автоматически",
                {"reason": reason},
            )

    def notify_activity(self) -> None:
        """Call on real user interaction; activity preempts unattended execution."""
        active = self.runtime.autonomy_scheduler.is_active
        with self._lock:
            if not self._enabled and not active:
                return
            now = time.monotonic()
            self._last_activity = now
            self._idle_cycle_consumed = False
            should_log = now - self._last_activity_event_at >= 30.0
            if should_log:
                self._last_activity_event_at = now
            self._wake.set()
        if active:
            self.runtime.autonomy_scheduler.request_stop()
        if should_log:
            self.runtime.emit(
                "heartbeat.user_activity", self.COMPONENT_ID,
                "Обнаружена активность пользователя; автономный запуск отложен",
            )

    def close(self, timeout: float = 5.0) -> bool:
        with self._lock:
            self._closed = True
        self.disable(reason="runtime_shutdown")
        with self._lock:
            thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(max(0.0, timeout))
        return thread is None or not thread.is_alive()

    def poll_once(self) -> bool:
        """Evaluate one heartbeat tick. Returns True only when a plan was started."""
        with self._lock:
            if not self._enabled or self._closed or self._idle_cycle_consumed:
                return False
            idle_for = time.monotonic() - self._last_activity
            threshold = self._idle_threshold_seconds
        if idle_for < threshold:
            return False
        if self.runtime.autonomy_scheduler.is_active:
            return False
        if (self.runtime.conversation.is_busy or self.runtime.agent.is_busy
                or self.runtime.cognitive_cycle.snapshot()["state"] != "stopped"):
            return False
        if not self.runtime.chronicle_connected or not self.runtime.operation_ledger.available:
            return False

        candidate = self._next_approved_plan()
        if candidate is None:
            return False
        plan_id = candidate["plan_id"]
        with self._lock:
            # Recheck under lock so concurrent polling cannot claim two plans.
            if not self._enabled or self._idle_cycle_consumed:
                return False
            self._idle_cycle_consumed = True
            self._last_plan_id = plan_id
        try:
            session_id = self.runtime.autonomy_scheduler.start("", plan_id=plan_id)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
            with self._lock:
                self._last_error = error
            self.runtime.emit(
                "heartbeat.plan_start_failed", self.COMPONENT_ID,
                "Heartbeat не смог запустить подготовленный план",
                {"plan_id": plan_id, "error": error},
            )
            return False
        self.runtime.emit(
            "heartbeat.plan_started", self.COMPONENT_ID,
            "Heartbeat запустил один заранее подготовленный план после периода бездействия",
            {"plan_id": plan_id, "session_id": session_id},
        )
        return True

    def _next_approved_plan(self) -> dict[str, Any] | None:
        for plan in self.runtime.operation_ledger.list_plans(limit=100):
            if plan.get("status") not in {"draft", "active"} or plan.get("stop_requested"):
                continue
            steps = plan.get("steps", [])
            states = {item["step_id"]: item["status"] for item in steps}
            for step in steps:
                if step.get("status") != "approved":
                    continue
                if all(states.get(dep) == "succeeded" for dep in step.get("dependencies", [])):
                    return plan
        return None

    def _run(self) -> None:
        while True:
            with self._lock:
                if not self._enabled or self._closed:
                    return
            try:
                self.poll_once()
            except Exception as exc:
                error = f"{type(exc).__name__}: {str(exc)[:500]}"
                with self._lock:
                    self._last_error = error
                self.runtime.emit(
                    "heartbeat.tick_failed", self.COMPONENT_ID,
                    "Heartbeat tick завершился ошибкой",
                    {"error": error},
                )
            self._wake.wait(self.poll_interval_seconds)
            self._wake.clear()
