"""Opt-in idle heartbeat tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import time
import unittest

from neurocore.core.runtime import NeuroCore


class HeartbeatServiceTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def _approved_task_plan(self):
        plan = self.runtime.execution_plans.create_plan(
            "Создать задачу после периода бездействия",
            [{
                "action_type": "task.create",
                "arguments": {"title": "Heartbeat task"},
                "intent": "Создать задачу",
                "rationale": "Проверка heartbeat",
                "expected_effect": "Задача существует",
                "risk": "low",
            }],
            created_by="user:test",
            idempotency_key="heartbeat-approved-task",
        )
        self.runtime.execution_plans.approve_step(
            plan["plan_id"], plan["steps"][0]["step_id"], actor="user:test",
        )
        return plan

    def test_heartbeat_is_disabled_by_default_and_does_not_resume_after_restart(self):
        self.assertFalse(self.runtime.heartbeat.snapshot()["enabled"])
        self.runtime.heartbeat.enable(idle_threshold_seconds=60)
        self.assertTrue(self.runtime.heartbeat.snapshot()["enabled"])
        self.runtime.close()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.assertFalse(self.runtime.heartbeat.snapshot()["enabled"])

    def test_heartbeat_starts_only_preapproved_plan_after_idle_threshold(self):
        plan = self._approved_task_plan()
        self.runtime.agent.set_auto_allowed("task.create", True)
        self.runtime.heartbeat.enable(idle_threshold_seconds=5)
        self.runtime.heartbeat._last_activity = time.monotonic() - 6

        self.assertTrue(self.runtime.heartbeat.poll_once())
        self.assertTrue(self.runtime.autonomy_scheduler.wait(5))
        self.assertEqual(self.runtime.autonomy_scheduler.snapshot()["state"], "completed")
        self.assertEqual(len(self.runtime.tasks.list_tasks()), 1)
        self.assertEqual(
            self.runtime.operation_ledger.get_plan(plan["plan_id"])["status"],
            "completed",
        )
        self.assertFalse(self.runtime.heartbeat.poll_once())

    def test_heartbeat_never_starts_plan_that_has_not_been_approved(self):
        self.runtime.execution_plans.create_plan(
            "Не запускать неподтверждённую задачу",
            [{
                "action_type": "task.create",
                "arguments": {"title": "Must remain pending"},
                "intent": "Создать задачу",
                "rationale": "Проверка подтверждения",
                "expected_effect": "Задача существует",
                "risk": "low",
            }],
            created_by="user:test",
            idempotency_key="heartbeat-unapproved-task",
        )
        self.runtime.heartbeat.enable(idle_threshold_seconds=5)
        self.runtime.heartbeat._last_activity = time.monotonic() - 6
        self.assertFalse(self.runtime.heartbeat.poll_once())
        self.assertEqual(self.runtime.tasks.list_tasks(), [])

    def test_user_activity_resets_idle_window_and_global_stop_disables_heartbeat(self):
        self.runtime.heartbeat.enable(idle_threshold_seconds=5)
        self.runtime.heartbeat._last_activity = time.monotonic() - 6
        self.runtime.heartbeat.notify_activity()
        self.assertLess(self.runtime.heartbeat.snapshot()["idle_seconds"], 1.0)
        self.runtime.request_global_stop()
        self.assertFalse(self.runtime.heartbeat.snapshot()["enabled"])


if __name__ == "__main__":
    unittest.main()
