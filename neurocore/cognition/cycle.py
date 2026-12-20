"""Bounded, observable cognitive reflection cycle; no tools or cognitive writes."""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Any
from uuid import uuid4

from neurocore.core.events import EventBus, SystemEvent
from neurocore.llm.ollama import LLMRequestCancelled
from neurocore.llm.service import LLMServiceCancelled
from neurocore.core.tracing import component_call


@dataclass(frozen=True)
class CycleResult:
    cycle_id: str
    status: str
    context_id: str | None = None
    response_text: str = ""
    provider: str = ""
    model: str = ""
    duration_ms: int = 0
    ttft_ms: int = 0
    generation_duration_ms: int = 0
    error: str = ""


class CognitiveCycleError(RuntimeError):
    pass


class CycleBusyError(CognitiveCycleError):
    pass


class CycleJournalError(CognitiveCycleError):
    pass


class CognitiveCycleService:
    """Runs bounded model reflections over real selected context only.

    The scheduler is opt-in, single-flight and never resumes after process restart.
    Model output is journaled as a system event, not written to cognitive memory.
    """

    COMPONENT_ID = "cognition.cycle_service"
    DEFAULT_PROMPT = (
        "Проанализируй текущий активный контекст NEUROCORE. "
        "Опирайся только на предоставленные данные, явно отделяй факты от выводов, "
        "отмечай неопределённость. Не выдумывай воспоминания, цели, задачи или события. "
        "Не предлагай выполнять команды и не утверждай, что изменил состояние системы. "
        "Дай краткое текстовое наблюдение и возможные вопросы для пользователя."
    )

    def __init__(
        self,
        runtime,
        llm_service,
        event_bus: EventBus,
        *,
        interval_seconds: float = 60.0,
        max_cycles: int = 10,
        max_session_seconds: float = 3600.0,
        max_output_chars: int = 4000,
        stop_timeout_seconds: float = 70.0,
    ) -> None:
        if not 1.0 <= interval_seconds <= 3600.0:
            raise ValueError("interval_seconds must be between 1 and 3600")
        if not isinstance(max_cycles, int) or not 1 <= max_cycles <= 1000:
            raise ValueError("max_cycles must be between 1 and 1000")
        if not 1.0 <= max_session_seconds <= 86400.0:
            raise ValueError("max_session_seconds must be between 1 and 86400")
        if not isinstance(max_output_chars, int) or not 100 <= max_output_chars <= 20000:
            raise ValueError("max_output_chars must be between 100 and 20000")
        if not 1.0 <= stop_timeout_seconds <= 610.0:
            raise ValueError("stop_timeout_seconds must be between 1 and 610")
        self.runtime = runtime
        self.llm_service = llm_service
        self.event_bus = event_bus
        self.interval_seconds = float(interval_seconds)
        self.max_cycles = max_cycles
        self.max_session_seconds = float(max_session_seconds)
        self.max_output_chars = max_output_chars
        self.stop_timeout_seconds = float(stop_timeout_seconds)
        self._condition = threading.Condition(threading.RLock())
        self._state = "stopped"
        self._stop_requested = False
        self._paused = False
        self._in_flight = False
        self._active_request_id: str | None = None
        self._active_cancel_event: threading.Event | None = None
        self._scheduler_thread: threading.Thread | None = None
        self._session_started: float | None = None
        self._session_cycles = 0
        self._last_result: CycleResult | None = None
        self._stream_text = ""
        self._active_ttft_ms: int | None = None
        self._consecutive_failures = 0
        self._closed = False

    def snapshot(self) -> dict[str, Any]:
        with self._condition:
            return {
                "state": self._state,
                "in_flight": self._in_flight,
                "active_request_id": self._active_request_id,
                "session_cycles": self._session_cycles,
                "max_cycles": self.max_cycles,
                "interval_seconds": self.interval_seconds,
                "last_result": self._last_result,
                "streaming_text": self._stream_text,
                "active_ttft_ms": self._active_ttft_ms,
                "consecutive_failures": self._consecutive_failures,
            }

    def history(self, limit: int = 50) -> list[dict[str, Any]]:
        if not isinstance(limit, int) or not 1 <= limit <= 500:
            raise ValueError("limit must be between 1 and 500")
        events = self.runtime.store.recent_events(min(1000, limit * 8))
        cycle_events = [
            event for event in events
            if event["event_type"].startswith("cognition.cycle.")
        ]
        return cycle_events[:limit]

    def clear_history(self) -> int:
        """Clear only persisted cycle journal entries while the cycle is stopped."""
        with self._condition:
            if self._closed:
                raise CognitiveCycleError("Cognitive cycle service is closed")
            scheduler_alive = (
                self._scheduler_thread is not None
                and self._scheduler_thread.is_alive()
            )
            if self._state != "stopped" or self._in_flight or scheduler_alive:
                raise CycleBusyError("Stop the cognitive cycle before clearing its journal")
            return self.runtime.store.delete_cognitive_cycle_events()

    def _record(self, event_type: str, message: str, data: dict[str, Any]) -> bool:
        event = SystemEvent.create(event_type, self.COMPONENT_ID, message, data)
        failures = self.event_bus.publish(event)
        return not failures

    def _provider_identity(self) -> tuple[str, str]:
        provider = self.llm_service.provider
        config = getattr(provider, "config", None)
        return (
            str(getattr(provider, "NAME", getattr(provider, "name", "unknown"))),
            str(getattr(config, "model", getattr(provider, "model", ""))),
        )

    def run_once(self) -> CycleResult:
        conversation = getattr(self.runtime, "conversation", None)
        agent = getattr(self.runtime, "agent", None)
        autonomy = getattr(self.runtime, "autonomy_scheduler", None)
        if ((conversation is not None and conversation.is_busy)
                or (agent is not None and agent.is_busy)
                or (autonomy is not None and autonomy.is_active)):
            raise CycleBusyError("Finish or cancel the active Chronicle interaction before running a cognitive cycle")
        with self._condition:
            if self._closed:
                raise CognitiveCycleError("Cognitive cycle service is closed")
            if self._in_flight or (
                self._scheduler_thread is not None and self._scheduler_thread.is_alive()
            ):
                raise CycleBusyError("A cognitive cycle session is already active")
            self._stop_requested = False
            self._state = "running_once"
        try:
            return self._execute_cycle()
        finally:
            with self._condition:
                scheduler_alive = (
                    self._scheduler_thread is not None
                    and self._scheduler_thread.is_alive()
                )
                if (
                    not self._in_flight
                    and not scheduler_alive
                    and self._state in {"running_once", "stopping"}
                ):
                    self._state = "stopped"
                    self._stop_requested = False
                    self._paused = False
                self._condition.notify_all()

    def _execute_cycle(self) -> CycleResult:
        cycle_id = str(uuid4())
        request_id = str(uuid4())
        started = time.monotonic()
        context = self.runtime.working_memory.get_current_context()
        context_id = (
            context.context_id
            if context is not None and context.status == "active"
            else None
        )
        provider_name, model_name = self._provider_identity()
        think_mode = getattr(getattr(self.llm_service.provider, "config", None), "think", None)
        with self._condition:
            if self._stop_requested:
                return CycleResult(cycle_id, "cancelled", context_id, provider=provider_name, model=model_name)
            if self._in_flight:
                raise CycleBusyError("A cognitive cycle is already in flight")
            self._in_flight = True
            self._active_request_id = request_id
            cancel_event = threading.Event()
            self._active_cancel_event = cancel_event
            self._stream_text = ""
            self._active_ttft_ms = None

        def on_delta(fragment: str, first_token_ms: int | None = None) -> None:
            with self._condition:
                if self._stop_requested:
                    return
                self._stream_text = (self._stream_text + fragment)[:self.max_output_chars]
                if self._active_ttft_ms is None and first_token_ms is not None:
                    self._active_ttft_ms = first_token_ms

        try:
            if context_id is None:
                result = CycleResult(
                    cycle_id, "skipped_no_context", provider=provider_name, model=model_name,
                )
                if not self._record(
                    "cognition.cycle.skipped",
                    "Когнитивный цикл пропущен: нет активного выбранного контекста",
                    {"cycle_id": cycle_id, "reason": "no_active_current_context"},
                ):
                    return CycleResult(
                        cycle_id, "journal_failed", error="Could not persist cycle skip event",
                    )
                self._last_result = result
                return result

            if not self._record(
                "cognition.cycle.started",
                "Начат когнитивный цикл",
                {
                    "cycle_id": cycle_id,
                    "request_id": request_id,
                    "context_id": context_id,
                    "provider": provider_name,
                    "model": model_name,
                    "think": think_mode,
                },
            ):
                return CycleResult(
                    cycle_id, "journal_failed", context_id,
                    provider=provider_name, model=model_name,
                    error="Could not persist cycle start event",
                )

            if not self.runtime.model_request_lock.acquire(blocking=False):
                raise CycleBusyError("Another Chronicle model request is already active")
            try:
                with component_call(self.runtime, self.COMPONENT_ID, "llm.llm_service", "run_reflection"):
                    response = self.llm_service.generate(
                        self.DEFAULT_PROMPT, request_id=request_id, cancel_event=cancel_event,
                        on_delta=on_delta,
                    )
            finally:
                self.runtime.model_request_lock.release()
            with self._condition:
                cancelled = self._stop_requested
            if cancelled:
                self._record(
                    "cognition.cycle.cancelled",
                    "Результат когнитивного цикла отброшен после остановки",
                    {"cycle_id": cycle_id, "request_id": request_id, "context_id": context_id},
                )
                result = CycleResult(
                    cycle_id, "cancelled", context_id,
                    provider=provider_name, model=model_name,
                    duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                )
                self._last_result = result
                return result

            response_text = response.text[: self.max_output_chars]
            if len(response.text) > self.max_output_chars:
                response_text = response_text.rstrip() + "…"
            duration_ms = max(0, int((time.monotonic() - started) * 1000))
            journaled = self._record(
                "cognition.cycle.completed",
                "Когнитивный цикл завершён",
                {
                    "cycle_id": cycle_id,
                    "request_id": request_id,
                    "context_id": context_id,
                    "provider": response.provider,
                    "model": response.model,
                    "duration_ms": duration_ms,
                    "ttft_ms": response.ttft_ms,
                    "generation_duration_ms": response.duration_ms,
                    "think": think_mode,
                    "response_text": response_text,
                },
            )
            result = CycleResult(
                cycle_id,
                "completed" if journaled else "journal_failed",
                context_id,
                response_text=response_text,
                provider=response.provider,
                model=response.model,
                duration_ms=duration_ms,
                ttft_ms=response.ttft_ms,
                generation_duration_ms=response.duration_ms,
                error="" if journaled else "Could not persist cycle completion event",
            )
            self._last_result = result
            return result
        except (LLMRequestCancelled, LLMServiceCancelled):
            result = CycleResult(
                cycle_id, "cancelled", context_id,
                provider=provider_name, model=model_name,
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
            )
            self._record(
                "cognition.cycle.cancelled",
                "Когнитивный цикл отменён",
                {"cycle_id": cycle_id, "request_id": request_id, "context_id": context_id},
            )
            self._last_result = result
            return result
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
            result = CycleResult(
                cycle_id, "failed", context_id,
                provider=provider_name, model=model_name,
                duration_ms=max(0, int((time.monotonic() - started) * 1000)),
                error=error,
            )
            self._record(
                "cognition.cycle.failed",
                "Когнитивный цикл завершился ошибкой",
                {
                    "cycle_id": cycle_id,
                    "request_id": request_id,
                    "context_id": context_id,
                    "provider": provider_name,
                    "model": model_name,
                    "error": error,
                    "think": think_mode,
                    "duration_ms": max(0, int((time.monotonic() - started) * 1000)),
                    "ttft_ms": self._active_ttft_ms,
                },
            )
            self._last_result = result
            return result
        finally:
            with self._condition:
                self._in_flight = False
                self._active_request_id = None
                self._active_cancel_event = None
                self._session_cycles += 1
                self._condition.notify_all()

    def start(self) -> None:
        conversation = getattr(self.runtime, "conversation", None)
        agent = getattr(self.runtime, "agent", None)
        autonomy = getattr(self.runtime, "autonomy_scheduler", None)
        if ((conversation is not None and conversation.is_busy)
                or (agent is not None and agent.is_busy)
                or (autonomy is not None and autonomy.is_active)):
            raise CycleBusyError("Finish or cancel the active Chronicle interaction before starting the scheduler")
        config = getattr(self.llm_service.provider, "config", None)
        if config is not None and not config.enabled:
            raise CognitiveCycleError("Chronicle provider is disabled")
        with self._condition:
            if self._closed:
                raise CognitiveCycleError("Cognitive cycle service is closed")
            if self._scheduler_thread is not None and self._scheduler_thread.is_alive():
                raise CycleBusyError("Cognitive cycle scheduler is already active")
            self._stop_requested = False
            self._paused = False
            self._session_started = time.monotonic()
            self._session_cycles = 0
            self._consecutive_failures = 0
            self._state = "running"
            self._scheduler_thread = threading.Thread(
                target=self._run_loop,
                name="neurocore-cognitive-cycle",
                daemon=False,
            )
            thread = self._scheduler_thread
        if not self._record(
            "cognition.cycle.scheduler_started",
            "Планировщик когнитивного цикла запущен",
            {
                "interval_seconds": self.interval_seconds,
                "max_cycles": self.max_cycles,
                "max_session_seconds": self.max_session_seconds,
            },
        ):
            with self._condition:
                self._state = "stopped"
                self._scheduler_thread = None
            raise CycleJournalError("Could not persist scheduler start event")
        try:
            thread.start()
        except Exception:
            with self._condition:
                self._state = "stopped"
                self._scheduler_thread = None
            self._record(
                "cognition.cycle.scheduler_start_failed",
                "Не удалось запустить планировщик когнитивного цикла",
                {},
            )
            raise

    def _run_loop(self) -> None:
        try:
            while True:
                with self._condition:
                    while self._paused and not self._stop_requested:
                        self._state = "paused"
                        self._condition.wait()
                    if self._stop_requested:
                        break
                    elapsed = (
                        time.monotonic() - self._session_started
                        if self._session_started is not None else 0.0
                    )
                    if (
                        self._session_cycles >= self.max_cycles
                        or elapsed >= self.max_session_seconds
                    ):
                        self._state = "stopped"
                        self._record(
                            "cognition.cycle.budget_exhausted",
                            "Бюджет когнитивного цикла исчерпан",
                            {"cycles": self._session_cycles, "elapsed_seconds": elapsed},
                        )
                        break
                result = self._execute_cycle()
                with self._condition:
                    if result.status == "failed":
                        self._consecutive_failures += 1
                        delay = min(
                            self.interval_seconds * (2 ** min(self._consecutive_failures, 4)),
                            300.0,
                        )
                        self._record(
                            "cognition.cycle.retry_backoff",
                            "После ошибки увеличена пауза перед повторным циклом",
                            {"consecutive_failures": self._consecutive_failures, "retry_in_seconds": delay},
                        )
                    else:
                        self._consecutive_failures = 0
                        delay = self.interval_seconds
                    if self._stop_requested:
                        break
                    if self._session_cycles >= self.max_cycles:
                        continue
                    self._condition.wait(timeout=delay)
        except Exception as exc:
            self._record(
                "cognition.cycle.scheduler_failed",
                "Планировщик когнитивного цикла защищённо завершился после внутренней ошибки",
                {"error": f"{type(exc).__name__}: {str(exc)[:500]}"},
            )
        finally:
            with self._condition:
                self._state = "stopped"
                self._paused = False
                self._stop_requested = False
                self._condition.notify_all()

    def pause(self) -> None:
        with self._condition:
            if self._state != "running":
                raise CognitiveCycleError("Only a running cycle can be paused")
            self._paused = True
            self._state = "pausing" if self._in_flight else "paused"
            self._condition.notify_all()
        self._record("cognition.cycle.paused", "Когнитивный цикл приостановлен", {})

    def resume(self) -> None:
        with self._condition:
            if not self._paused or self._state not in {"paused", "pausing"}:
                raise CognitiveCycleError("Only a paused cycle can be resumed")
            self._paused = False
            self._state = "running"
            self._condition.notify_all()
        self._record("cognition.cycle.resumed", "Когнитивный цикл продолжен", {})

    def request_stop(self) -> None:
        with self._condition:
            self._stop_requested = True
            self._state = "stopping" if self._in_flight else "stopped"
            request_id = self._active_request_id
            cancel_event = self._active_cancel_event
            if cancel_event is not None:
                cancel_event.set()
            thread_alive = (
                self._scheduler_thread is not None
                and self._scheduler_thread.is_alive()
            )
            if self._in_flight or thread_alive:
                self._state = "stopping"
            self._condition.notify_all()
        if request_id:
            self.llm_service.cancel(request_id)

    def stop(self, *, wait: bool = True, timeout: float | None = None) -> bool:
        self.request_stop()
        timeout = self.stop_timeout_seconds if timeout is None else timeout
        thread = self._scheduler_thread
        if wait and thread is not None and thread is not threading.current_thread():
            thread.join(timeout=max(0.0, timeout))
        if wait:
            deadline = time.monotonic() + max(0.0, timeout)
            with self._condition:
                while self._in_flight and time.monotonic() < deadline:
                    self._condition.wait(timeout=max(0.0, deadline - time.monotonic()))
                if self._in_flight or (thread is not None and thread.is_alive()):
                    self._state = "stopping"
                    return False
                self._state = "stopped"
        return True

    def close(self) -> None:
        if not self.stop(wait=True):
            raise RuntimeError("Cognitive cycle did not stop before Runtime shutdown")
        with self._condition:
            self._closed = True
            self._state = "stopped"
