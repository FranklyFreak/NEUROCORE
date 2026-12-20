"""Durable executive planning and operation-ledger tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import json
from datetime import datetime, timezone

from neurocore.llm.contracts import LLMResponse

from neurocore.core.runtime import NeuroCore
from neurocore.cognition.executive import PlanPolicyError


class ExecutionPlanTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.data_dir = Path(self.temp.name)
        self.runtime = NeuroCore(self.data_dir)
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_plan_requires_per_step_approval_and_executes_one_step_at_a_time(self):
        plan = self.runtime.execution_plans.create_plan(
            "Создать задачу и рабочий контекст",
            [
                {"action_type": "task.create", "arguments": {"title": "Подготовить архитектуру"}},
                {"action_type": "working_memory.create_context", "arguments": {"name": "Архитектура"}},
            ],
            expected_outcome="Созданы реальные задача и контекст",
            idempotency_key="test-plan-linear",
        )
        self.assertEqual(plan["status"], "draft")
        first, second = plan["steps"]
        self.assertEqual(first["status"], "awaiting_approval")
        self.assertEqual(second["status"], "awaiting_approval")
        with self.assertRaises(PlanPolicyError):
            self.runtime.execution_plans.execute_step(plan["plan_id"], first["step_id"])
        with self.assertRaises(ValueError):
            self.runtime.execution_plans.approve_step(plan["plan_id"], second["step_id"])

        approved = self.runtime.execution_plans.approve_step(plan["plan_id"], first["step_id"])
        self.assertEqual(approved["steps"][0]["approved_by"], "user:desktop_interface")
        after_first = self.runtime.execution_plans.execute_step(plan["plan_id"], first["step_id"])
        self.assertEqual(after_first["steps"][0]["status"], "succeeded")
        self.assertEqual(after_first["steps"][1]["status"], "awaiting_approval")
        self.assertIsNotNone(after_first["steps"][0]["result_id"])
        self.assertEqual(after_first["steps"][0]["result"]["outcome_verification"]["status"], "verified")

        self.runtime.execution_plans.approve_step(plan["plan_id"], second["step_id"])
        finished = self.runtime.execution_plans.execute_step(plan["plan_id"], second["step_id"])
        self.assertEqual(finished["status"], "completed")
        self.assertTrue(all(step["status"] == "succeeded" for step in finished["steps"]))
        events = [item["event_type"] for item in self.runtime.store.recent_events(100)]
        self.assertIn("execution.step_approved", events)
        self.assertIn("execution.step_started", events)
        self.assertIn("execution.plan_completed", events)

    def test_plan_creation_is_idempotent_and_rejects_key_reuse_with_different_payload(self):
        steps = [{"action_type": "task.create", "arguments": {"title": "Одна задача"}}]
        first = self.runtime.execution_plans.create_plan(
            "Создать задачу", steps, idempotency_key="stable-plan-key",
        )
        replay = self.runtime.execution_plans.create_plan(
            "Создать задачу", steps, idempotency_key="stable-plan-key",
        )
        self.assertEqual(first["plan_id"], replay["plan_id"])
        self.assertEqual(first["steps"][0]["step_id"], replay["steps"][0]["step_id"])
        with self.assertRaisesRegex(ValueError, "idempotency key"):
            self.runtime.execution_plans.create_plan(
                "Создать задачу", [{"action_type": "task.create", "arguments": {"title": "Другая задача"}}],
                idempotency_key="stable-plan-key",
            )

    def test_stop_and_resume_are_explicit_and_do_not_auto_execute(self):
        plan = self.runtime.execution_plans.create_plan(
            "Остановить перед выполнением",
            [{"action_type": "task.create", "arguments": {"title": "Задача"}}],
        )
        step = plan["steps"][0]
        self.runtime.execution_plans.approve_step(plan["plan_id"], step["step_id"])
        paused = self.runtime.operation_ledger.request_stop(plan["plan_id"])
        self.assertEqual(paused["status"], "paused")
        with self.assertRaises((ValueError, PlanPolicyError)):
            self.runtime.execution_plans.execute_step(plan["plan_id"], step["step_id"])
        resumed = self.runtime.operation_ledger.resume(plan["plan_id"])
        self.assertEqual(resumed["status"], "active")
        finished = self.runtime.execution_plans.execute_step(plan["plan_id"], step["step_id"])
        self.assertEqual(finished["status"], "completed")

    def test_restart_marks_running_step_interrupted_and_never_retries_automatically(self):
        plan = self.runtime.execution_plans.create_plan(
            "Проверка восстановления",
            [{"action_type": "task.create", "arguments": {"title": "Не повторять автоматически"}}],
        )
        step = plan["steps"][0]
        self.runtime.execution_plans.approve_step(plan["plan_id"], step["step_id"])
        self.runtime.operation_ledger.start_step(plan["plan_id"], step["step_id"])
        # Simulate abrupt process loss: close the database handle without a graceful Runtime shutdown.
        self.runtime.store.close()
        self.runtime._closed = True
        self.runtime = NeuroCore(self.data_dir)
        recovered = self.runtime.operation_ledger.get_plan(plan["plan_id"])
        self.assertEqual(recovered["status"], "paused")
        self.assertEqual(recovered["steps"][0]["status"], "interrupted")
        self.assertEqual(self.runtime.tasks.list_tasks(), [])
        with self.assertRaises((ValueError, PlanPolicyError)):
            self.runtime.execution_plans.execute_step(plan["plan_id"], step["step_id"])
        resolved = self.runtime.operation_ledger.resolve_interrupted(
            plan["plan_id"], step["step_id"], "confirm_failed",
            actor="user:test", note="Проверил состояние: задача не создана.",
        )
        self.assertEqual(resolved["steps"][0]["status"], "failed")
        self.assertEqual(resolved["steps"][0]["result"]["outcome_verification"]["status"], "human_confirmed_failed")
        self.assertEqual(self.runtime.tasks.list_tasks(), [])

    def test_explicit_compensation_step_can_reverse_a_successful_reversible_change(self):
        context = self.runtime.working_memory.create_context("Контекст для компенсации", "test:plan")
        plan = self.runtime.execution_plans.create_plan(
            "Пауза контекста и компенсация",
            [
                {
                    "action_type": "working_memory.set_context_status",
                    "arguments": {"context_id": context.context_id, "status": "paused"},
                },
                {
                    "action_type": "working_memory.set_context_status",
                    "arguments": {"context_id": context.context_id, "status": "active"},
                    "compensation_for": 0,
                },
            ],
        )
        first, compensation = plan["steps"]
        self.assertEqual(compensation["dependencies"], [first["step_id"]])
        self.runtime.execution_plans.approve_step(plan["plan_id"], first["step_id"])
        self.runtime.execution_plans.execute_step(plan["plan_id"], first["step_id"])
        self.assertEqual(self.runtime.working_memory.get_context(context.context_id).status, "paused")
        self.runtime.execution_plans.approve_step(plan["plan_id"], compensation["step_id"])
        finished = self.runtime.execution_plans.execute_step(plan["plan_id"], compensation["step_id"])
        self.assertEqual(self.runtime.working_memory.get_context(context.context_id).status, "active")
        self.assertEqual(finished["status"], "completed")

    def test_plan_and_ledger_are_registered_real_runtime_components(self):
        ids = {item.component_id for item in self.runtime.registry.all()}
        self.assertIn("cognition.operation_ledger", ids)
        self.assertIn("cognition.execution_planner", ids)
        self.assertIn("cognition.outcome_evaluator", ids)
        self.runtime.registry.validate_dependencies()



    def test_chronicle_can_propose_a_plan_but_cannot_execute_it(self):
        class PlanProvider:
            def generate(self, request):
                payload = {
                    "intent": "Создать задачу",
                    "rationale": "Пользователь явно попросил подготовить задачу.",
                    "expected_outcome": "Появится одна задача.",
                    "steps": [{
                        "action_type": "task.create",
                        "arguments": {"title": "Подготовить отчёт"},
                        "intent": "Создать задачу",
                        "rationale": "Это прямое действие из запроса.",
                        "expected_effect": "В списке появится задача.",
                        "risk": "low",
                    }],
                }
                return LLMResponse(
                    request.request_id, json.dumps(payload, ensure_ascii=False),
                    "test-provider", "test-model",
                    datetime.now(timezone.utc).isoformat(), 1, 0,
                )

            def health(self):
                from neurocore.llm.contracts import ProviderHealth
                return ProviderHealth(True, "test-provider", "test-model")

            def cancel(self, request_id):
                return None

        self.runtime.agent_llm.provider = PlanProvider()
        plan = self.runtime.execution_plans.propose_with_chronicle("Подготовь план создания задачи")
        self.assertEqual(plan["status"], "draft")
        self.assertEqual(plan["steps"][0]["status"], "awaiting_approval")
        self.assertEqual(self.runtime.tasks.list_tasks(), [])
        self.assertEqual(self.runtime.operation_ledger.get_plan(plan["plan_id"])["plan_id"], plan["plan_id"])


    def test_runtime_global_stop_pauses_unstarted_plan_without_execution(self):
        plan = self.runtime.execution_plans.create_plan(
            "План для глобальной остановки",
            [{"action_type": "task.create", "arguments": {"title": "Не создавать автоматически"}}],
        )
        self.runtime.request_global_stop()
        stopped = self.runtime.operation_ledger.get_plan(plan["plan_id"])
        self.assertEqual(stopped["status"], "paused")
        self.assertTrue(stopped["stop_requested"])
        self.assertEqual(self.runtime.tasks.list_tasks(), [])

if __name__ == "__main__":
    unittest.main()
