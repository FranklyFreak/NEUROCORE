"""Persistent task lifecycle and interruption-history tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore


class TaskServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.data_dir = Path(self.temp.name)
        self.runtime = NeuroCore(self.data_dir)

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_task_is_persisted_with_provenance_and_priority(self):
        task = self.runtime.tasks.create_task(
            "Подготовить отчёт", "test:user", "Собрать результаты проверки", priority=0.8,
            metadata={"project": "NEUROCORE"},
        )
        self.assertEqual(task.status, "pending")
        self.assertEqual(task.source, "test:user")
        self.assertEqual(task.priority, 0.8)
        self.assertEqual(task.metadata["project"], "NEUROCORE")
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        restored = self.runtime.tasks.get_task(task.task_id)
        self.assertEqual(restored.title, "Подготовить отчёт")
        self.assertEqual(restored.metadata["project"], "NEUROCORE")

    def test_interrupt_and_resume_preserve_interruption_history(self):
        task = self.runtime.tasks.create_task("Основная задача", "test:user")
        self.runtime.tasks.activate(task.task_id)
        interruption = self.runtime.tasks.interrupt(
            task.task_id, "Поступил срочный запрос", "test:external",
        )
        self.assertEqual(self.runtime.tasks.get_task(task.task_id).status, "paused")
        self.assertEqual(interruption.status, "open")
        resumed = self.runtime.tasks.resume(task.task_id)
        self.assertEqual(resumed.status, "active")
        history = self.runtime.tasks.interruptions(task.task_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].status, "resumed")
        self.assertIsNotNone(history[0].resolved_at)

    def test_working_context_can_be_attached_and_detached_from_task(self):
        task = self.runtime.tasks.create_task("Работа с памятью", "test:user")
        context = self.runtime.working_memory.create_context("Контекст задачи", "test:user")
        attached = self.runtime.tasks.attach_context(task.task_id, context.context_id)
        self.assertEqual(attached["task_id"], task.task_id)
        self.assertEqual(
            self.runtime.working_memory.get_context(context.context_id).task_id,
            task.task_id,
        )
        detached = self.runtime.tasks.detach_context(context.context_id)
        self.assertIsNone(detached["task_id"])
        self.assertIsNone(self.runtime.working_memory.get_context(context.context_id).task_id)

    def test_context_cannot_be_silently_reassigned_to_another_task(self):
        first = self.runtime.tasks.create_task("Первая задача", "test:user")
        second = self.runtime.tasks.create_task("Вторая задача", "test:user")
        context = self.runtime.working_memory.create_context("Закреплённый контекст", "test:user")
        self.runtime.tasks.attach_context(first.task_id, context.context_id)
        with self.assertRaisesRegex(ValueError, "уже связан"):
            self.runtime.tasks.attach_context(second.task_id, context.context_id)
        self.assertEqual(
            self.runtime.working_memory.get_context(context.context_id).task_id,
            first.task_id,
        )

    def test_cancel_dismisses_open_interruption_without_erasing_it(self):
        task = self.runtime.tasks.create_task("Отменяемая задача", "test:user")
        self.runtime.tasks.activate(task.task_id)
        self.runtime.tasks.interrupt(task.task_id, "Задача больше не нужна", "test:user")
        cancelled = self.runtime.tasks.cancel(task.task_id)
        self.assertEqual(cancelled.status, "cancelled")
        history = self.runtime.tasks.interruptions(task.task_id)
        self.assertEqual(len(history), 1)
        self.assertEqual(history[0].status, "dismissed")
        self.assertIsNotNone(history[0].resolved_at)

    def test_invalid_transitions_and_inputs_are_rejected(self):
        with self.assertRaises(ValueError):
            self.runtime.tasks.create_task(" ", "test:user")
        with self.assertRaises(ValueError):
            self.runtime.tasks.create_task("Задача", "test:user", priority=float("nan"))
        task = self.runtime.tasks.create_task("Ожидающая задача", "test:user")
        with self.assertRaises(ValueError):
            self.runtime.tasks.interrupt(task.task_id, "Причина", "test")
        with self.assertRaises(ValueError):
            self.runtime.tasks.complete(task.task_id)
        self.runtime.tasks.activate(task.task_id)
        with self.assertRaises(ValueError):
            self.runtime.tasks.activate(task.task_id)
        self.runtime.tasks.complete(task.task_id)
        with self.assertRaises(ValueError):
            self.runtime.tasks.cancel(task.task_id)


if __name__ == "__main__":
    unittest.main()
