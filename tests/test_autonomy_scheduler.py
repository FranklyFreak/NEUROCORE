"""Bounded autonomous execution tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore
from neurocore.agent import AgentPolicyError
from neurocore.conversation import ConversationBusyError
from neurocore.cognition.cycle import CycleBusyError
from neurocore.cognition.understanding import InputUnderstandingService


class AutonomySchedulerTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def _task_plan(self):
        return self.runtime.execution_plans.create_plan(
            "Создать задачу в рамках автономной сессии",
            [{
                "action_type": "task.create",
                "arguments": {"title": "Автономно созданная задача"},
                "intent": "Создать задачу",
                "rationale": "Проверка безопасного автономного исполнения",
                "expected_effect": "Задача появится в Runtime",
                "risk": "low",
            }],
            created_by="user:test",
            idempotency_key="autonomy-task-plan",
        )

    def test_explicit_chat_action_detection_does_not_promote_questions_or_speculation(self):
        understanding = InputUnderstandingService()
        self.assertTrue(understanding.is_explicit_action_request("Да, это нужно зафиксировать"))
        self.assertTrue(understanding.is_explicit_action_request("Сохрани это воспоминание"))
        self.assertFalse(understanding.is_explicit_action_request("Привет"))
        self.assertFalse(understanding.is_explicit_action_request("Нужно ли это зафиксировать?"))
        self.assertFalse(understanding.is_explicit_action_request("Думаю, это надо сохранить"))

    def test_autonomy_requires_explicit_action_opt_in(self):
        plan = self._task_plan()
        self.runtime.autonomy_scheduler.start("", plan_id=plan["plan_id"])
        self.assertTrue(self.runtime.autonomy_scheduler.wait(5))
        state = self.runtime.autonomy_scheduler.snapshot()
        self.assertEqual(state["state"], "paused")
        self.assertEqual(state["pause_reason"], "approval_required:task.create")
        self.assertEqual(self.runtime.tasks.list_tasks(), [])

    def test_autonomy_executes_only_opted_in_safe_action_and_verifies_result(self):
        plan = self._task_plan()
        self.runtime.agent.set_auto_allowed("task.create", True)
        session_id = self.runtime.autonomy_scheduler.start("", plan_id=plan["plan_id"])
        self.assertTrue(self.runtime.autonomy_scheduler.wait(5))
        state = self.runtime.autonomy_scheduler.snapshot()
        self.assertEqual(state["session_id"], session_id)
        self.assertEqual(state["state"], "completed")
        self.assertEqual(state["steps_executed"], 1)
        tasks = self.runtime.tasks.list_tasks()
        self.assertEqual(len(tasks), 1)
        self.assertEqual(tasks[0].title, "Автономно созданная задача")
        completed = self.runtime.operation_ledger.get_plan(plan["plan_id"])
        self.assertEqual(completed["steps"][0]["approved_by"], "autonomy:session_policy")
        self.assertEqual(
            completed["steps"][0]["result"]["outcome_verification"]["status"],
            "verified",
        )

    def test_explicit_action_permissions_persist_across_runtime_restart(self):
        self.runtime.agent.set_auto_allowed("task.create", True)
        self.runtime.close()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.assertTrue(self.runtime.agent.auto_allowed("task.create"))
        self.assertFalse(self.runtime.agent.auto_allowed("memory.archive"))
        self.runtime.agent.set_auto_allowed("task.create", False)
        self.runtime.close()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.assertFalse(self.runtime.agent.auto_allowed("task.create"))

    def test_active_autonomy_excludes_other_chronicle_work_and_provider_changes(self):
        self.runtime.autonomy_scheduler._state = "running"
        with self.assertRaises(RuntimeError):
            self.runtime.disconnect_chronicle()
        with self.assertRaises(ConversationBusyError):
            self.runtime.conversation.send("Привет")
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Создай задачу")
        with self.assertRaises(CycleBusyError):
            self.runtime.cognitive_cycle.start()
        self.runtime.autonomy_scheduler._state = "stopped"

    def test_autonomy_component_is_registered_and_global_stop_is_safe(self):
        component_ids = {item.component_id for item in self.runtime.registry.all()}
        self.assertIn("cognition.autonomy_scheduler", component_ids)
        self.runtime.registry.validate_dependencies()
        plan = self._task_plan()
        self.runtime.request_global_stop()
        self.assertEqual(
            self.runtime.operation_ledger.get_plan(plan["plan_id"])["status"],
            "paused",
        )
        self.assertEqual(self.runtime.tasks.list_tasks(), [])


if __name__ == "__main__":
    unittest.main()
