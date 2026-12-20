"""Expanded Chronicle capabilities, risk gates and identity context for 0.9.5.1."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from neurocore.agent import AgentPolicyError
from neurocore.core.runtime import NeuroCore
from neurocore.llm.context import CognitiveContextBuilder
from neurocore.llm.contracts import LLMRequest, LLMResponse, ProviderHealth


class FakeAgentProvider:
    NAME = "fake-agent"

    def __init__(self, payload):
        self.payload = payload

    def generate(self, request: LLMRequest) -> LLMResponse:
        return LLMResponse(
            request.request_id, json.dumps(self.payload, ensure_ascii=False),
            self.NAME, "fake-model", datetime.now(timezone.utc).isoformat(), 10, 2,
        )

    def health(self):
        return ProviderHealth(True, self.NAME, "fake-model")

    def cancel(self, request_id):
        return None


def proposal(action_type, arguments, risk="low"):
    return {
        "action_type": action_type,
        "arguments": arguments,
        "intent": "Выполнить подтверждённое действие",
        "rationale": "Основание из явного запроса пользователя",
        "expected_effect": "Изменится одна реальная запись",
        "risk": risk,
    }


class ChronicleCapabilities0951Tests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def set_payload(self, value):
        self.runtime.agent_llm.provider = FakeAgentProvider(value)

    def test_goal_transition_uses_expected_status_and_audit(self):
        goal = self.runtime.goals.create_goal("Подготовить релиз", "test:user")
        self.set_payload(proposal("goal.transition", {
            "goal_id": goal.goal_id,
            "transition": "activate",
            "expected_status": "pending",
            "rationale": "Пользователь поручил начать работу",
        }))
        action = self.runtime.agent.propose("Активируй цель")
        self.assertEqual(action.risk, "high")
        changed = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(changed.status, "active")
        self.assertEqual(changed.goal_id, goal.goal_id)

    def test_task_transition_uses_real_task_service(self):
        task = self.runtime.tasks.create_task("Проверить интеграцию", "test:user")
        self.set_payload(proposal("task.transition", {
            "task_id": task.task_id,
            "transition": "activate",
        }))
        action = self.runtime.agent.propose("Активируй задачу")
        changed = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(changed.status, "active")

    def test_memory_association_uses_real_typed_service(self):
        left = self.runtime.memory.create("semantic", "Факт A", "test:user")
        right = self.runtime.memory.create("semantic", "Факт B", "test:user")
        self.set_payload(proposal("memory.associate", {
            "source_id": left.memory_id,
            "target_id": right.memory_id,
            "relation_kind": "supports",
            "rationale": "Факт A подтверждает факт B",
            "strength": 0.8,
        }))
        action = self.runtime.agent.propose("Свяжи эти воспоминания")
        link = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(link.source, "agent:chronicle")
        self.assertEqual(link.relation_kind, "supports")
        self.assertEqual(link.strength, 0.8)

    def test_concept_relation_uses_real_typed_knowledge_service(self):
        source = self.runtime.knowledge.create_concept("Qwen", "test:user")
        target = self.runtime.knowledge.create_concept("Языковая модель", "test:user")
        self.set_payload(proposal("concept.relate", {
            "source_concept_id": source.concept_id,
            "target_concept_id": target.concept_id,
            "relation_type": "is_a",
            "rationale": "Qwen является разновидностью языковой модели",
        }))
        action = self.runtime.agent.propose("Свяжи понятия")
        relation = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(relation.source, "agent:chronicle")
        self.assertEqual(relation.relation_type, "is_a")

    def test_agent_can_create_real_working_context(self):
        self.set_payload(proposal("working_memory.create_context", {
            "name": "План Хроники",
            "capacity": 8,
        }))
        action = self.runtime.agent.propose("Создай рабочий контекст")
        context = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(context.name, "План Хроники")
        self.assertEqual(context.capacity, 8)
        self.assertEqual(context.source, "agent:chronicle")
        self.assertEqual(context.status, "active")

    def test_agent_can_add_real_memory_reference_to_working_context(self):
        context = self.runtime.working_memory.create_context("Рабочий контекст", "test:user")
        memory = self.runtime.memory.create("semantic", "Подтверждённое знание", "test:user")
        self.set_payload(proposal("working_memory.add_memory_reference", {
            "context_id": context.context_id,
            "memory_id": memory.memory_id,
            "priority": 0.75,
        }))
        action = self.runtime.agent.propose("Добавь воспоминание в рабочий контекст")
        item = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(item.memory_id, memory.memory_id)
        self.assertEqual(item.source, "memory:test:user")
        self.assertEqual(item.priority, 0.75)

    def test_high_risk_actions_always_require_confirmation(self):
        memory = self.runtime.memory.create("semantic", "Сохраняемый факт", "test:user")
        self.set_payload(proposal("memory.archive", {"memory_id": memory.memory_id}, risk="low"))
        action = self.runtime.agent.propose("Архивируй это воспоминание")
        self.assertEqual(action.risk, "high")
        self.assertFalse(self.runtime.agent.auto_allowed("memory.archive"))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.set_auto_allowed("memory.archive", True)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(self.runtime.memory.list(), [])

    def test_consolidation_actions_cannot_be_granted_auto_execution(self):
        for action_type in (
            "consolidation.extract_candidates",
            "consolidation.analyze_candidates",
            "consolidation.review_candidate",
            "memory_intake.review_candidate",
        ):
            with self.subTest(action_type=action_type):
                with self.assertRaises(AgentPolicyError):
                    self.runtime.agent.set_auto_allowed(action_type, True)

    def test_runtime_context_explains_agent_platform_and_model_identity(self):
        snapshot = CognitiveContextBuilder(self.runtime).build("проверка")
        data = snapshot.to_dict()
        self.assertEqual(data["system_identity"]["platform"], "NEUROCORE")
        self.assertEqual(data["system_identity"]["agent_name"], "Хроника")
        self.assertEqual(data["system_identity"]["platform_version"], "0.9.5.1")
        self.assertIn("registered_components", data["system_state"])
        component_ids = {
            item["component_id"] for item in data["system_state"]["registered_components"]
        }
        self.assertIn("agent.controller", component_ids)


if __name__ == "__main__":
    unittest.main()
