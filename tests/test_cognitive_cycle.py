"""Tests for the controlled, read-only cognitive cycle."""
from __future__ import annotations

import threading
import time
import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from neurocore.core.runtime import NeuroCore
from neurocore.llm.context import CognitiveContextBuilder
from neurocore.llm.contracts import LLMResponse, ProviderHealth
from neurocore.llm.service import LLMService
from neurocore.cognition.cycle import (
    CognitiveCycleService, CycleBusyError,
)


class FakeProvider:
    NAME = "test-provider"

    def __init__(self, *, block: bool = False):
        self.model = "test-model"
        self.config = type("Config", (), {"model": self.model, "enabled": True})()
        self.block = block
        self.started = threading.Event()
        self.cancelled = threading.Event()
        self.calls = 0
        self.last_request = None

    def health(self):
        return ProviderHealth(True, self.NAME, self.model, "available")

    def generate(self, request):
        if self.cancelled.is_set():
            from neurocore.llm.ollama import LLMRequestCancelled
            raise LLMRequestCancelled("cancelled before provider execution")
        self.calls += 1
        self.last_request = request
        self.started.set()
        if self.block:
            while not self.cancelled.wait(0.01):
                pass
            from neurocore.llm.ollama import LLMRequestCancelled
            raise LLMRequestCancelled("cancelled by test")
        return LLMResponse(
            request_id=request.request_id,
            text="Наблюдение по реальному контексту",
            provider=self.NAME,
            model=self.model,
            created_at="2026-12-19T00:00:00Z",
            duration_ms=3,
        )

    def cancel(self, request_id):
        self.cancelled.set()


class CognitiveCycleTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))
        self.provider = FakeProvider()
        self.llm = LLMService(
            self.provider,
            CognitiveContextBuilder(self.runtime),
            system_prompt="Ты пассивный языковой слой; не изменяй состояние.",
        )
        self.cycle = CognitiveCycleService(
            self.runtime, self.llm, self.runtime.event_bus,
            interval_seconds=1.0, max_cycles=2, max_session_seconds=3,
        )

    def tearDown(self):
        self.cycle.close()
        self.runtime.close()
        self.temp_dir.cleanup()

    def _select_real_context(self):
        context = self.runtime.working_memory.create_context(
            "Реальный тестовый контекст", "test:user", capacity=4,
        )
        self.runtime.working_memory.add_text(
            context.context_id, "Реальный элемент рабочего контекста", "test:user",
        )
        self.runtime.working_memory.select_current_context(
            context.context_id, "test:user",
        )
        return context

    def test_run_once_skips_without_selected_context(self):
        result = self.cycle.run_once()
        self.assertEqual(result.status, "skipped_no_context")
        self.assertEqual(self.provider.calls, 0)
        history = self.cycle.history()
        self.assertTrue(any(
            event["event_type"] == "cognition.cycle.skipped" for event in history
        ))

    def test_run_once_uses_real_context_and_does_not_write_memory(self):
        context = self._select_real_context()
        before = len(self.runtime.memory.list(limit=100))
        result = self.cycle.run_once()
        after = len(self.runtime.memory.list(limit=100))
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.context_id, context.context_id)
        self.assertEqual(result.response_text, "Наблюдение по реальному контексту")
        self.assertEqual(before, after)
        self.assertEqual(self.provider.calls, 1)
        self.assertIn(context.context_id, str(self.provider.last_request.context_snapshot))
        self.assertTrue(any(
            event["event_type"] == "cognition.cycle.completed"
            for event in self.cycle.history()
        ))

    def test_clear_history_deletes_only_cycle_events_and_preserves_cognitive_data(self):
        context = self._select_real_context()
        memory = self.runtime.memory.create(
            memory_type="semantic", content="Сохранённое знание", source="test:user",
        )
        self.runtime.emit("test.unrelated_event", "test.component", "Оставить это событие", {})
        result = self.cycle.run_once()
        self.assertEqual(result.status, "completed")
        self.assertGreater(len(self.cycle.history()), 0)

        deleted = self.cycle.clear_history()

        self.assertGreater(deleted, 0)
        self.assertEqual(self.cycle.history(), [])
        remaining = self.runtime.store.recent_events(1000)
        self.assertTrue(any(event["event_type"] == "test.unrelated_event" for event in remaining))
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, "Сохранённое знание")
        self.assertEqual(self.runtime.working_memory.get_current_context().context_id, context.context_id)

    def test_clear_history_is_rejected_while_cycle_is_running(self):
        self._select_real_context()
        blocking = FakeProvider(block=True)
        llm = LLMService(
            blocking, CognitiveContextBuilder(self.runtime),
            system_prompt="Пассивный тестовый слой.",
        )
        cycle = CognitiveCycleService(self.runtime, llm, self.runtime.event_bus)
        worker = threading.Thread(target=cycle.run_once)
        worker.start()
        try:
            self.assertTrue(blocking.started.wait(timeout=2))
            with self.assertRaises(CycleBusyError):
                cycle.clear_history()
            self.assertTrue(cycle.stop(wait=True, timeout=2))
        finally:
            worker.join(timeout=2)
            cycle.close()

    def test_scheduler_stops_at_cycle_budget(self):
        self._select_real_context()
        self.cycle.start()
        deadline = time.monotonic() + 4
        while time.monotonic() < deadline:
            if self.cycle.snapshot()["state"] == "stopped" and self.provider.calls >= 2:
                break
            time.sleep(0.01)
        self.assertEqual(self.provider.calls, 2)
        self.assertEqual(self.cycle.snapshot()["state"], "stopped")

    def test_scheduler_survives_provider_error_and_retries_with_backoff(self):
        self._select_real_context()

        class FailsOnceProvider(FakeProvider):
            def generate(inner_self, request):
                inner_self.calls += 1
                inner_self.last_request = request
                inner_self.started.set()
                if inner_self.calls == 1:
                    raise RuntimeError("temporary provider failure")
                return LLMResponse(
                    request_id=request.request_id,
                    text="Восстановленный ответ",
                    provider=inner_self.NAME,
                    model=inner_self.model,
                    created_at="2026-12-19T00:00:00Z",
                    duration_ms=5,
                    ttft_ms=2,
                )

        provider = FailsOnceProvider()
        llm = LLMService(
            provider, CognitiveContextBuilder(self.runtime),
            system_prompt="Пассивный тестовый слой.",
        )
        cycle = CognitiveCycleService(
            self.runtime, llm, self.runtime.event_bus,
            interval_seconds=1.0, max_cycles=2, max_session_seconds=6,
        )
        try:
            cycle.start()
            deadline = time.monotonic() + 5.5
            while time.monotonic() < deadline:
                if cycle.snapshot()["state"] == "stopped" and provider.calls >= 2:
                    break
                time.sleep(0.02)
            self.assertEqual(provider.calls, 2)
            self.assertEqual(cycle.snapshot()["last_result"].status, "completed")
            event_types = [event["event_type"] for event in cycle.history()]
            self.assertIn("cognition.cycle.failed", event_types)
            self.assertIn("cognition.cycle.retry_backoff", event_types)
        finally:
            cycle.close()

    def test_pause_and_resume_control_new_ticks(self):
        self._select_real_context()
        self.cycle.start()
        self.cycle.pause()
        self.assertIn(self.cycle.snapshot()["state"], {"paused", "pausing"})
        self.cycle.resume()
        self.assertEqual(self.cycle.snapshot()["state"], "running")
        self.assertTrue(self.cycle.stop(wait=True, timeout=2))
        self.assertEqual(self.cycle.snapshot()["state"], "stopped")

    def test_stop_cancels_in_flight_provider_request(self):
        self._select_real_context()
        blocking = FakeProvider(block=True)
        llm = LLMService(
            blocking, CognitiveContextBuilder(self.runtime),
            system_prompt="Пассивный тестовый слой.",
        )
        cycle = CognitiveCycleService(
            self.runtime, llm, self.runtime.event_bus,
            interval_seconds=1.0, max_cycles=5, max_session_seconds=3,
        )
        try:
            cycle.start()
            self.assertTrue(blocking.started.wait(timeout=2))
            self.assertTrue(cycle.stop(wait=True, timeout=2))
            self.assertEqual(cycle.snapshot()["state"], "stopped")
            self.assertTrue(blocking.cancelled.is_set())
            self.assertTrue(any(
                event["event_type"] == "cognition.cycle.cancelled"
                for event in cycle.history()
            ))
        finally:
            cycle.close()

    def test_cycle_is_single_flight(self):
        self._select_real_context()
        blocking = FakeProvider(block=True)
        llm = LLMService(
            blocking, CognitiveContextBuilder(self.runtime),
            system_prompt="Пассивный тестовый слой.",
        )
        cycle = CognitiveCycleService(
            self.runtime, llm, self.runtime.event_bus,
        )
        worker = threading.Thread(target=cycle.run_once)
        worker.start()
        try:
            self.assertTrue(blocking.started.wait(timeout=2))
            with self.assertRaises(CycleBusyError):
                cycle.run_once()
            self.assertTrue(cycle.stop(wait=True, timeout=2))
        finally:
            worker.join(timeout=2)
            cycle.close()



    def test_stop_during_context_build_prevents_provider_dispatch(self):
        self._select_real_context()
        base_builder = CognitiveContextBuilder(self.runtime)
        started = threading.Event()
        release = threading.Event()

        class BlockingBuilder:
            def build(inner_self, prompt):
                started.set()
                release.wait(timeout=2)
                return base_builder.build(prompt)

        provider = FakeProvider()
        llm = LLMService(
            provider, BlockingBuilder(),
            system_prompt="Пассивный тестовый слой.",
        )
        cycle = CognitiveCycleService(
            self.runtime, llm, self.runtime.event_bus,
        )
        worker = threading.Thread(target=cycle.run_once)
        worker.start()
        try:
            self.assertTrue(started.wait(timeout=2))
            cycle.request_stop()
            release.set()
            worker.join(timeout=2)
            self.assertFalse(worker.is_alive())
            self.assertEqual(provider.calls, 0)
            self.assertEqual(cycle.snapshot()["state"], "stopped")
        finally:
            release.set()
            cycle.close()

if __name__ == "__main__":
    unittest.main()
