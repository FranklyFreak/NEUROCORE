"""Regression coverage for 0.9.5.2 context budgets, profile provenance and live component calls."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from neurocore.agent import ActionProposal, AgentPolicyError
from neurocore.core.runtime import NeuroCore
from neurocore.core.tracing import component_call
from neurocore.cognition.understanding import InputUnderstandingService
from neurocore.llm.context import CognitiveContextBuilder, ContextSnapshot
from neurocore.llm.contracts import LLMRequest, LLMResponse
from neurocore.llm.service import LLMService


class _CaptureProvider:
    NAME = "capture"

    def __init__(self, num_ctx: int = 2048):
        self.config = SimpleNamespace(num_ctx=num_ctx)
        self.request = None

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.request = request
        return LLMResponse(
            request.request_id, "ok", self.NAME, "capture-model",
            datetime.now(timezone.utc).isoformat(), 5, 1,
        )

    def cancel(self, request_id: str) -> None:
        return None


class _EmptyContext:
    runtime = None

    def __init__(self):
        self.budget = None

    def build(self, query: str, *, max_chars: int | None = None) -> ContextSnapshot:
        self.budget = max_chars
        return ContextSnapshot(
            system_identity={"platform": "NEUROCORE"},
            system_state={}, current_context=None, working_items=(),
            task=None, goal=None, retrieved_memories=(), associations=(),
            concept_evidence=(),
        )


class NeuroCore0952RegressionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_component_call_emits_real_paired_trace_events(self):
        with component_call(
            self.runtime, "conversation.service", "cognition.memory_intake", "test_call"
        ):
            pass
        events = self.runtime.store.recent_events(10)
        pair = [
            event for event in events
            if event["event_type"] in {"component.call_started", "component.call_finished"}
            and event["source_id"] == "conversation.service"
        ]
        self.assertEqual(len(pair), 2)
        started = next(item for item in pair if item["event_type"] == "component.call_started")
        finished = next(item for item in pair if item["event_type"] == "component.call_finished")
        self.assertEqual(started["data"]["call_id"], finished["data"]["call_id"])
        self.assertEqual(started["data"]["target_component_id"], "cognition.memory_intake")
        self.assertEqual(finished["data"]["status"], "completed")
        self.assertGreaterEqual(finished["data"]["duration_ms"], 0)

    def test_context_budget_keeps_identity_and_prunes_optional_evidence(self):
        for index in range(12):
            self.runtime.memory.create(
                "semantic", f"Длинное воспоминание {index}: " + ("важные подробности " * 120),
                "test:budget",
            )
        snapshot = CognitiveContextBuilder(self.runtime).build("важные подробности", max_chars=1800)
        encoded = json.dumps(snapshot.to_dict(), ensure_ascii=False, separators=(",", ":"))
        self.assertLessEqual(len(encoded), 1800)
        self.assertEqual(snapshot.system_identity["platform"], "NEUROCORE")
        self.assertEqual(snapshot.system_identity["agent_name"], "Хроника")

    def test_confirmed_user_profile_is_passed_with_memory_provenance(self):
        memory = self.runtime.memory.create(
            "semantic", "Меня зовут Валера", "conversation:name-message",
            tags=("dialogue_intake", "user_confirmed"),
            metadata={"dialogue_claim": {
                "subject": "user", "predicate": "name", "object": "Валера",
                "evidence_quote": "Меня зовут Валера",
            }},
        )
        creator_memory = self.runtime.memory.create(
            "semantic", "Я тебя создал", "conversation:creator-message",
            tags=("dialogue_intake", "user_confirmed"),
            metadata={"dialogue_claim": {
                "subject": "user", "predicate": "created", "object": "тебя",
                "evidence_quote": "Я тебя создал",
            }},
        )
        snapshot = CognitiveContextBuilder(self.runtime).build("Кто меня создал?")
        profile = snapshot.system_identity["user_profile"]
        profile_ids = {item["memory_id"] for item in profile}
        self.assertIn(memory.memory_id, profile_ids)
        self.assertIn(creator_memory.memory_id, profile_ids)
        self.assertEqual(
            {item["claim"]["predicate"] for item in profile},
            {"name", "created"},
        )

    def test_multi_sentence_identity_and_creator_claims_are_both_extracted(self):
        result = InputUnderstandingService().understand(
            "Меня зовут Валера. Я тебя создал.", "creator-message"
        )
        self.assertEqual(len(result.claims), 2)
        self.assertEqual(
            [(claim.subject, claim.predicate, claim.object, claim.claim_type) for claim in result.claims],
            [
                ("user", "name", "Валера", "semantic"),
                ("user", "created", "тебя", "semantic"),
            ],
        )
        self.assertEqual(
            [claim.evidence_quote for claim in result.claims],
            ["Меня зовут Валера.", "Я тебя создал."],
        )

    def test_alias_permission_can_be_explicitly_enabled(self):
        self.assertIn("concept.add_alias", self.runtime.agent.ACTIONS)
        self.assertNotIn("concept.add_alias", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        self.runtime.agent.set_auto_allowed("concept.add_alias", True)
        policy = self.runtime.agent.permission_policy("concept.add_alias")
        self.assertEqual(policy["mode"], "user_opt_in")
        self.assertTrue(policy["enabled"])

    def test_agent_action_traces_the_real_runtime_target(self):
        self.runtime.chronicle_connected = True
        concept = self.runtime.knowledge.create_concept("Хроника", "test:user")
        self.runtime.agent.set_auto_allowed("concept.add_alias", True)
        proposal = ActionProposal(
            proposal_id="proposal-trace-alias",
            action_type="concept.add_alias",
            arguments={"concept_id": concept.concept_id, "alias": "Chronicle", "rationale": "Тест трассировки"},
            intent="Добавить вариант названия",
            rationale="Проверка реального вызова",
            expected_effect="У понятия появится псевдоним",
            risk="low",
        )
        self.runtime.agent._pending[proposal.proposal_id] = proposal
        self.runtime.agent.execute(proposal.proposal_id, approved=False)
        events = self.runtime.store.recent_events(30)
        starts = [
            event for event in events
            if event["event_type"] == "component.call_started"
            and event["source_id"] == "agent.controller"
            and event["data"].get("target_component_id") == "knowledge.concept_service"
        ]
        finishes = [
            event for event in events
            if event["event_type"] == "component.call_finished"
            and event["source_id"] == "agent.controller"
            and event["data"].get("target_component_id") == "knowledge.concept_service"
        ]
        self.assertEqual(len(starts), 1)
        self.assertEqual(len(finishes), 1)
        self.assertEqual(starts[0]["data"]["call_id"], finishes[0]["data"]["call_id"])
        self.assertEqual(finishes[0]["data"]["status"], "completed")

    def test_actions_outside_allowlist_are_forbidden(self):
        policy = self.runtime.agent.permission_policy("shell.exec")
        self.assertEqual(policy["mode"], "forbidden")
        self.assertFalse(policy["can_auto_enable"])
        self.assertFalse(policy["enabled"])

    def test_high_risk_permission_explains_confirmation_requirement(self):
        policy = self.runtime.agent.permission_policy("memory.archive")
        self.assertEqual(policy["mode"], "always_confirm")
        self.assertFalse(policy["can_auto_enable"])
        self.assertIn("подтверждение", policy["reason"])

    def test_llm_service_reduces_prompt_and_context_to_model_budget(self):
        provider = _CaptureProvider(num_ctx=2048)
        context = _EmptyContext()
        service = LLMService(provider, context, system_prompt="system identity")
        prompt = "ПРЕФИКС " + ("история беседы " * 500) + " ПОСЛЕДНЕЕ СООБЩЕНИЕ ПОЛЬЗОВАТЕЛЯ"
        service.generate(prompt)
        self.assertIsNotNone(provider.request)
        self.assertLess(len(provider.request.user_prompt), len(prompt))
        self.assertIn("ПОСЛЕДНЕЕ СООБЩЕНИЕ ПОЛЬЗОВАТЕЛЯ", provider.request.user_prompt)
        self.assertIsNotNone(context.budget)
        self.assertGreaterEqual(context.budget, 512)


if __name__ == "__main__":
    unittest.main()
