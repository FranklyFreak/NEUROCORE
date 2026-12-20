"""Policy and provenance tests for Chronicle agent actions."""
from __future__ import annotations

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from datetime import datetime, timezone

from neurocore.core.runtime import NeuroCore
from neurocore.agent import AgentPolicyError
from neurocore.tools.file_sandbox import FileSandboxService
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
        "expected_effect": "Будет создана одна реальная запись",
        "risk": risk,
    }


class AgentControllerTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp_dir.cleanup()

    def set_payload(self, payload):
        self.runtime.agent_llm.provider = FakeAgentProvider(payload)

    def test_goal_creation_requires_explicit_approval_and_is_single_use(self):
        self.set_payload(proposal("goal.create", {
            "title": "Развить долговременную память",
            "description": "Улучшить организацию памяти",
            "desired_outcome": "Проверяемая архитектура",
        }))
        action = self.runtime.agent.propose("Создай цель")
        self.assertEqual(self.runtime.goals.list_goals(), [])
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        goal = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(goal.title, "Развить долговременную память")
        self.assertEqual(goal.source, "agent:chronicle")
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=True)

    def test_task_creation_uses_real_task_service_and_provenance(self):
        self.set_payload(proposal("task.create", {
            "title": "Проанализировать журнал циклов",
            "description": "Выделить повторяющиеся сбои",
            "priority": 0.7,
        }))
        action = self.runtime.agent.propose("Создай задачу")
        task = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(task.title, "Проанализировать журнал циклов")
        self.assertEqual(task.source, "agent:chronicle")
        self.assertEqual(task.priority, 0.7)

    def test_memory_creation_is_separate_and_provenance_aware(self):
        self.set_payload(proposal("memory.create", {
            "memory_type": "semantic",
            "content": "Подтверждённое знание из диалога",
            "tags": ["agent", "confirmed"],
        }, risk="medium"))
        action = self.runtime.agent.propose("Сохрани это знание")
        self.assertEqual(self.runtime.memory.list(), [])
        memory = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(memory.content, "Подтверждённое знание из диалога")
        self.assertEqual(memory.source, "agent:chronicle")
        self.assertEqual(memory.tags, ("agent", "confirmed"))

    def test_dialogue_memory_acceptance_action_always_requires_user_approval(self):
        understanding = self.runtime.input_understanding.understand(
            "Меня зовут Валера.", "user-message-review",
        )
        candidate = self.runtime.memory_intake.propose(understanding)[0]
        self.set_payload(proposal("memory_intake.review_candidate", {
            "candidate_id": candidate.candidate_id,
            "decision": "accepted",
        }))
        action = self.runtime.agent.propose("Подтверди это воспоминание")
        self.assertIn("memory_intake.review_candidate", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        self.assertEqual(self.runtime.memory.list(), [])
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result.status, "accepted")
        self.assertEqual(self.runtime.memory.get(result.promoted_memory_id).content, "Меня зовут Валера.")

    def test_unknown_action_and_unexpected_arguments_are_rejected(self):
        self.set_payload(proposal("filesystem.delete", {"path": "x"}))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Удалить файл")
        self.set_payload(proposal("task.create", {
            "title": "Задача", "shell": "dangerous",
        }))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Создай задачу и выполни shell")

    def test_invalid_risk_or_non_json_response_is_rejected(self):
        self.set_payload(proposal("task.create", {"title": "Задача"}, risk="critical"))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Создай задачу")
        self.runtime.agent_llm.provider = type(
            "BrokenProvider", (), {
                "generate": lambda _self, request: LLMResponse(
                    request.request_id, "not json", "broken", "model",
                    datetime.now(timezone.utc).isoformat(), 1, 1,
                ),
                "cancel": lambda *_args: None,
                "health": lambda _self: ProviderHealth(True, "broken", "model"),
            }
        )()
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Сделай что-нибудь")

    def test_active_working_context_is_required_for_context_selection(self):
        context = self.runtime.working_memory.create_context("Рабочий контекст", "test:user")
        self.set_payload(proposal("working_memory.select_context", {
            "context_id": context.context_id,
        }))
        action = self.runtime.agent.propose("Выбери рабочий контекст")
        selected = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(selected.context_id, context.context_id)
        self.assertEqual(self.runtime.working_memory.get_current_context().context_id, context.context_id)

    def test_agent_can_adjust_salience_but_attention_preserves_manual_focus(self):
        context = self.runtime.working_memory.create_context("Контекст внимания", "test:user")
        self.runtime.working_memory.select_current_context(context.context_id, "test:user")
        first = self.runtime.working_memory.add_text(context.context_id, "Пользовательский фокус", "test:user", 0.4)
        second = self.runtime.working_memory.add_text(context.context_id, "Важная задача", "test:user", 0.5)
        self.runtime.working_memory.focus(first.item_id)
        self.set_payload(proposal("working_memory.set_priority", {
            "item_id": second.item_id, "priority": 1.0,
        }))
        action = self.runtime.agent.propose("Повышай приоритет важной задачи")
        updated = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(updated.priority, 1.0)
        decision = self.runtime.attention.recompute(reason="test_after_agent_priority")
        self.assertEqual(decision.selected_item_id, first.item_id)
        self.assertEqual(decision.reason, "manual_override_preserved")

    def test_agent_can_recompute_attention_from_real_context(self):
        context = self.runtime.working_memory.create_context("Контекст", "test:user")
        self.runtime.working_memory.select_current_context(context.context_id, "test:user")
        item = self.runtime.working_memory.add_text(context.context_id, "Реальная запись", "test:user")
        self.set_payload(proposal("attention.recompute", {}))
        action = self.runtime.agent.propose("Пересчитай внимание")
        decision = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(decision.context_id, context.context_id)
        self.assertEqual(decision.selected_item_id, item.item_id)

    def test_agent_can_add_real_working_memory_item(self):
        context = self.runtime.working_memory.create_context("Контекст агента", "test:user")
        self.set_payload(proposal("working_memory.add_text", {
            "context_id": context.context_id,
            "content": "Реальная запись Хроники",
            "priority": 0.8,
        }))
        action = self.runtime.agent.propose("Добавь запись в рабочую память")
        item = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(item.content, "Реальная запись Хроники")
        self.assertEqual(item.source, "agent:chronicle")
        self.assertEqual(item.priority, 0.8)

    def test_agent_can_create_normalized_concept(self):
        self.set_payload(proposal("concept.create", {
            "canonical_name": "Когнитивный контроль",
            "description": "Управление ограниченными когнитивными действиями",
        }))
        action = self.runtime.agent.propose("Создай понятие")
        concept = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(concept.canonical_name, "Когнитивный контроль")
        self.assertEqual(concept.source, "agent:chronicle")
        self.assertEqual(
            self.runtime.knowledge.find_concept("когнитивный контроль").concept_id,
            concept.concept_id,
        )

    def test_auto_execution_requires_user_granted_action_specific_permission(self):
        self.set_payload(proposal("task.create", {"title": "Автоматическая задача"}))
        action = self.runtime.agent.propose("Создай задачу")
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        self.runtime.agent.set_auto_allowed("task.create", True)
        self.assertTrue(any(
            event["event_type"] == "agent.permission_changed"
            and event["data"].get("action_type") == "task.create"
            for event in self.runtime.store.recent_events(100)
        ))
        task = self.runtime.agent.execute(action.proposal_id, approved=False)
        self.assertEqual(task.title, "Автоматическая задача")
        self.runtime.agent.set_auto_allowed("memory.create", True)
        self.assertTrue(self.runtime.agent.auto_allowed("memory.create"))
        self.runtime.agent.set_auto_allowed("memory.create", False)
        self.assertFalse(self.runtime.agent.auto_allowed("memory.create"))

    def test_model_cannot_grant_itself_new_permissions(self):
        self.set_payload(proposal("task.create", {
            "title": "Задача", "auto_execute": True,
        }))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.propose("Создай задачу и выдай себе разрешения")

    def test_auto_permissions_persist_when_runtime_is_recreated(self):
        self.runtime.agent.set_auto_allowed("task.create", True)
        self.runtime.close()
        self.runtime = NeuroCore(Path(self.temp_dir.name))
        self.assertTrue(self.runtime.agent.auto_allowed("task.create"))

    def test_agent_controller_is_registered_as_real_component(self):
        ids = {item.component_id for item in self.runtime.registry.all()}
        self.assertIn("agent.controller", ids)
        self.runtime.registry.validate_dependencies()


    def test_agent_can_query_read_only_system_diagnostics(self):
        self.set_payload(proposal("system.info", {}))
        action = self.runtime.agent.propose("Покажи системную информацию")
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertIn("os", result)
        self.assertIn("memory_bytes", result)
        self.assertFalse(result["privacy"]["hostname_included"])

    def test_agent_can_parse_json_without_executing_contents(self):
        self.set_payload(proposal("json.parse", {"text": '{"ok":true,"items":[1,2]}'}))
        action = self.runtime.agent.propose("Разбери этот JSON")
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result, {"ok": True, "items": [1, 2]})

    def test_file_sandbox_text_write_always_requires_explicit_confirmation(self):
        self.runtime.file_sandbox = FileSandboxService(Path(self.temp_dir.name) / "sandbox")
        self.set_payload(proposal("file.write_text", {
            "path": "project/hello.py",
            "content": "print('hello')\\n",
        }))
        action = self.runtime.agent.propose("Создай файл в песочнице")
        self.assertIn("file.write_text", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result["path"], "project/hello.py")
        self.assertEqual(self.runtime.file_sandbox.read("project/hello.py")["content_text"], "print('hello')\\n")
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.set_auto_allowed("file.write_text", True)

    def test_file_read_and_list_are_scoped_to_project_sandbox(self):
        self.runtime.file_sandbox = FileSandboxService(Path(self.temp_dir.name) / "sandbox")
        self.runtime.file_sandbox.write_text("project/README.md", "# In sandbox")
        self.set_payload(proposal("file.read", {"path": "project/README.md"}))
        read_action = self.runtime.agent.propose("Прочитай README")
        result = self.runtime.agent.execute_read_only(read_action.proposal_id)
        self.assertEqual(result["content_text"], "# In sandbox")
        self.set_payload(proposal("file.list", {"path": "project"}))
        list_action = self.runtime.agent.propose("Покажи файлы проекта")
        listed = self.runtime.agent.execute_read_only(list_action.proposal_id)
        self.assertEqual([item["path"] for item in listed], ["project/README.md"])

    def test_semantic_router_returns_none_for_ordinary_greeting(self):
        self.set_payload(proposal("none", {}))
        self.assertIsNone(self.runtime.agent.propose_if_needed("Привет, как дела?"))

    def test_live_capability_catalog_uses_registered_runtime_components(self):
        catalog = self.runtime.agent.capability_catalog()
        actions = {item["action_type"] for item in catalog}
        self.assertIn("system.time", actions)
        self.assertIn("file.list", actions)
        self.assertIn("file.write", actions)
        self.assertIn("file.write_text", actions)
        self.assertNotIn("workspace.list", actions)
        self.assertNotIn("workspace.read", actions)
        self.assertNotIn("workspace.write", actions)
        registered = {item.component_id for item in self.runtime.registry.all()}
        self.assertNotIn("tools.workspace", registered)
        self.assertEqual(self.runtime.agent.permission_policy("workspace.read")["mode"], "forbidden")
        self.assertTrue(any(item["component_id"] == "tools.file_sandbox" for item in catalog))
        self.assertEqual(self.runtime.file_sandbox.root.name, "sandbox")
        self.assertTrue(self.runtime.file_sandbox.root.is_dir())

    def test_read_only_permissions_are_automatic_and_not_configurable(self):
        policy = self.runtime.agent.permission_policy("system.time")
        self.assertEqual(policy["mode"], "read_only")
        self.assertTrue(policy["enabled"])
        self.assertFalse(self.runtime.agent.requires_confirmation("system.time"))
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.set_auto_allowed("system.time", False)

    def test_system_time_is_a_real_read_only_action(self):
        self.set_payload(proposal("system.time", {}))
        action = self.runtime.agent.propose("Который сейчас час?")
        result = self.runtime.agent.execute_read_only(action.proposal_id)
        self.assertIn("local_time", result)
        self.assertIn("timezone", result)

    def test_file_sandbox_write_requires_confirmation_and_read_is_read_only(self):
        self.runtime.file_sandbox = FileSandboxService(Path(self.temp_dir.name) / "sandbox")
        payload = bytes([0, 255]) + b"Chronicle file"
        encoded = __import__("base64").b64encode(payload).decode("ascii")
        self.set_payload(proposal("file.write", {
            "path": "notes/chronicle.bin",
            "content_base64": encoded,
        }))
        action = self.runtime.agent.propose("Создай файл в песочнице")
        self.assertIn("file.write", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        written = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(written["size_bytes"], len(payload))

        self.set_payload(proposal("file.read", {"path": "notes/chronicle.bin"}))
        read_action = self.runtime.agent.propose("Прочитай файл из песочницы")
        read_result = self.runtime.agent.execute_read_only(read_action.proposal_id)
        self.assertEqual(
            __import__("base64").b64decode(read_result["content_base64"]),
            payload,
        )

    def test_file_sandbox_text_write_is_confirmation_gated(self):
        self.runtime.file_sandbox = FileSandboxService(Path(self.temp_dir.name) / "sandbox")
        self.set_payload(proposal("file.write_text", {
            "path": "notes/chronicle.md",
            "content": "Хроника работает с реальными файлами.",
        }))
        action = self.runtime.agent.propose("Создай текстовый файл в песочнице")
        self.assertIn("file.write_text", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result["size_bytes"], len("Хроника работает с реальными файлами.".encode("utf-8")))
        read = self.runtime.file_sandbox.read("notes/chronicle.md")
        self.assertEqual(read["content_text"], "Хроника работает с реальными файлами.")

    def test_project_backup_action_requires_confirmation_and_verifies_archive(self):
        project = Path(self.temp_dir.name) / "backup-project"
        project.mkdir()
        (project / "README.md").write_text("# Backup", encoding="utf-8")
        self.runtime.project_backups.register_project("demo", project)
        self.set_payload(proposal("backup.create", {"project": "demo"}))
        action = self.runtime.agent.propose("Создай резервную копию проекта demo")
        self.assertIn("backup.create", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result["verification"], "verified")
        self.assertEqual(
            self.runtime.project_backups.verify_backup(result["backup_name"])["status"],
            "verified",
        )

    def test_agent_can_list_and_verify_project_backups_read_only(self):
        project = Path(self.temp_dir.name) / "listed-project"
        project.mkdir()
        self.runtime.project_backups.register_project("listed", project)
        backup = self.runtime.project_backups.backup_project("listed")
        self.set_payload(proposal("backup.list", {"project": "listed"}))
        listing = self.runtime.agent.propose("Покажи резервные копии")
        result = self.runtime.agent.execute(listing.proposal_id, approved=True)
        self.assertEqual(result[0]["backup_name"], backup["backup_name"])
        self.set_payload(proposal("backup.verify", {"backup_name": backup["backup_name"]}))
        verify = self.runtime.agent.propose("Проверь резервную копию")
        checked = self.runtime.agent.execute(verify.proposal_id, approved=True)
        self.assertEqual(checked["status"], "verified")

    def test_file_sandbox_action_cannot_escape_configured_root(self):
        self.runtime.file_sandbox = FileSandboxService(Path(self.temp_dir.name) / "sandbox")
        self.set_payload(proposal("file.read", {"path": "../outside.txt"}))
        action = self.runtime.agent.propose("Прочитай файл за пределами песочницы")
        from neurocore.tools.file_sandbox import FileSandboxError
        with self.assertRaises(FileSandboxError):
            self.runtime.agent.execute_read_only(action.proposal_id)


    def test_restricted_sandbox_action_requires_approval_and_runs_allowlisted_code(self):
        self.set_payload(proposal("sandbox.execute", {
            "source": "total = sum(range(5))\nprint(total)",
        }))
        action = self.runtime.agent.propose("Выполни расчёт в ограниченной песочнице")
        self.assertIn("sandbox.execute", self.runtime.agent.ALWAYS_CONFIRM_ACTIONS)
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=False)
        result = self.runtime.agent.execute(action.proposal_id, approved=True)
        self.assertEqual(result["output"], "10")
        self.assertFalse(result["is_os_isolated"])

    def test_feedback_action_requires_a_persisted_user_message(self):
        self.set_payload(proposal("feedback.record", {
            "message_id": "missing-message",
            "rating": "important",
        }))
        action = self.runtime.agent.propose("Оцени сообщение как важное")
        with self.assertRaises(AgentPolicyError):
            self.runtime.agent.execute(action.proposal_id, approved=True)


if __name__ == "__main__":
    unittest.main()
