"""The context builder is read-only and uses only actual Runtime records."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from uuid import uuid4

from neurocore.core.runtime import NeuroCore
from neurocore.llm.context import CognitiveContextBuilder
from neurocore.llm.contracts import LLMResponse
from neurocore.llm.service import LLMService
from neurocore.llm.ollama import OllamaConfig, OllamaProvider, ProviderDisabledError


class RecordingProvider:
    def __init__(self):
        self.request = None

    def generate(self, request):
        self.request = request
        return LLMResponse(
            request_id=request.request_id, text="Ответ без записи в память",
            provider="test-provider", model="test-model",
            created_at="2026-12-19T00:00:00+00:00", duration_ms=1,
        )

    def health(self):
        from neurocore.llm.contracts import ProviderHealth
        return ProviderHealth(True, "test-provider", "test-model", "test only")

    def cancel(self, request_id):
        return None


class CognitiveContextBuilderTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.data_dir = Path(self.temp.name)
        self.runtime = NeuroCore(self.data_dir)

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_snapshot_contains_only_real_current_context_items_and_retrieval(self):
        memory = self.runtime.memory.create(
            "episodic", "Реальное воспоминание о важном событии", "test:context",
        )
        other = self.runtime.memory.create(
            "semantic", "Связанное понятие для retrieval", "test:context",
        )
        self.runtime.memory.associate(
            memory.memory_id, other.memory_id, "related_to",
            "Реальная связь в базе", "test:context",
        )
        goal = self.runtime.goals.create_goal("Реальная цель", "test:context")
        self.runtime.goals.activate(goal.goal_id, "test:context", "Запуск", str(uuid4()))
        task = self.runtime.tasks.create_task("Реальная задача", "test:context")
        self.runtime.tasks.assign_goal(task.task_id, goal.goal_id, "test:context")
        self.runtime.tasks.activate(task.task_id)
        context = self.runtime.working_memory.create_context(
            "Реальный контекст", "test:context", capacity=4,
        )
        self.runtime.tasks.attach_context(task.task_id, context.context_id)
        active = self.runtime.working_memory.add_text(
            context.context_id, "Реальный активный элемент", "test:context",
        )
        removed = self.runtime.working_memory.add_text(
            context.context_id, "Элемент, который будет удалён", "test:context",
        )
        self.runtime.working_memory.remove_item(removed.item_id)
        self.runtime.working_memory.select_current_context(context.context_id, "user:test")

        builder = CognitiveContextBuilder(self.runtime)
        snapshot = builder.build("важном событии")
        data = snapshot.to_dict()
        self.assertEqual(data["current_context"]["context_id"], context.context_id)
        self.assertEqual([item["item_id"] for item in data["working_items"]], [active.item_id])
        self.assertEqual(data["task"]["task_id"], task.task_id)
        self.assertEqual(data["goal"]["goal_id"], goal.goal_id)
        self.assertIn(memory.memory_id, [item["memory_id"] for item in data["retrieved_memories"]])
        self.assertIn(other.memory_id, [item["target_id"] for item in data["associations"]]
                      + [item["source_id"] for item in data["associations"]])
        graph_item = next(item for item in data["retrieved_memories"] if item["memory_id"] == other.memory_id)
        self.assertIn("graph", graph_item["retrieval_methods"])
        self.assertEqual(graph_item["graph_distance"], 1)

    def test_no_current_context_produces_no_synthetic_working_items(self):
        self.runtime.memory.create("semantic", "Реальная память без контекста", "test:empty")
        snapshot = CognitiveContextBuilder(self.runtime).build("Реальная память")
        self.assertIsNone(snapshot.current_context)
        self.assertEqual(snapshot.working_items, ())
        self.assertEqual(snapshot.task, None)
        self.assertEqual(snapshot.goal, None)

    def test_llm_service_returns_text_without_writing_cognitive_state(self):
        memory = self.runtime.memory.create("episodic", "Факт для read-only контекста", "test:llm")
        context = self.runtime.working_memory.create_context("LLM context", "test:llm", capacity=2)
        item = self.runtime.working_memory.add_text(context.context_id, "Активный факт", "test:llm")
        self.runtime.working_memory.select_current_context(context.context_id, "user:test")
        provider = RecordingProvider()
        service = LLMService(
            provider, CognitiveContextBuilder(self.runtime),
            system_prompt="Ты пассивный помощник. Не выполняй действия.",
        )
        before = {
            "memories": self.runtime.store._connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
            "links": self.runtime.store._connection.execute("SELECT COUNT(*) FROM memory_links").fetchone()[0],
            "items": self.runtime.store._connection.execute("SELECT COUNT(*) FROM working_items").fetchone()[0],
            "goals": self.runtime.store._connection.execute("SELECT COUNT(*) FROM goals").fetchone()[0],
            "tasks": self.runtime.store._connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
            "usage": self.runtime.store._connection.execute("SELECT COUNT(*) FROM association_usage_events").fetchone()[0],
        }
        response = service.generate("контекста")
        after = {
            "memories": self.runtime.store._connection.execute("SELECT COUNT(*) FROM memories").fetchone()[0],
            "links": self.runtime.store._connection.execute("SELECT COUNT(*) FROM memory_links").fetchone()[0],
            "items": self.runtime.store._connection.execute("SELECT COUNT(*) FROM working_items").fetchone()[0],
            "goals": self.runtime.store._connection.execute("SELECT COUNT(*) FROM goals").fetchone()[0],
            "tasks": self.runtime.store._connection.execute("SELECT COUNT(*) FROM tasks").fetchone()[0],
            "usage": self.runtime.store._connection.execute("SELECT COUNT(*) FROM association_usage_events").fetchone()[0],
        }
        self.assertEqual(response.text, "Ответ без записи в память")
        self.assertEqual(before, after)
        self.assertEqual(provider.request.context_snapshot["current_context"]["context_id"], context.context_id)
        self.assertEqual(provider.request.context_snapshot["working_items"][0]["item_id"], item.item_id)
        self.assertEqual(provider.request.context_snapshot["retrieved_memories"][0]["memory_id"], memory.memory_id)



    def test_context_uses_loaded_semantic_index_and_labels_evidence(self):
        memory = self.runtime.memory.create(
            "episodic", "Редкое событие, найденное только семантически", "test:semantic",
        )

        class LoadedEmbeddingProvider:
            is_loaded = True

        class SemanticHit:
            def __init__(self, item, score):
                self.memory = item
                self.score = score

        self.runtime.semantic_memory.provider = LoadedEmbeddingProvider()
        self.runtime.semantic_memory.search = lambda query, limit, update_index: [
            SemanticHit(memory, 0.93)
        ]

        snapshot = CognitiveContextBuilder(self.runtime).build(
            "совершенно другой запрос без совпадающих слов"
        )
        evidence = snapshot.to_dict()["retrieved_memories"]
        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0]["memory_id"], memory.memory_id)
        self.assertEqual(evidence[0]["retrieval_methods"], ["semantic"])
        self.assertAlmostEqual(evidence[0]["semantic_score"], 0.93)
        self.assertEqual(
            snapshot.to_dict()["system_state"]["retrieval_diagnostics"]["semantic"],
            "completed",
        )

    def test_semantic_retrieval_failure_keeps_lexical_chat_available(self):
        memory = self.runtime.memory.create(
            "semantic", "Точный лексический факт для резервного поиска", "test:lexical",
        )

        class LoadedEmbeddingProvider:
            is_loaded = True

        self.runtime.semantic_memory.provider = LoadedEmbeddingProvider()

        def fail_search(*args, **kwargs):
            raise RuntimeError("index unavailable")

        self.runtime.semantic_memory.search = fail_search
        snapshot = CognitiveContextBuilder(self.runtime).build("лексический факт")
        evidence = snapshot.to_dict()["retrieved_memories"]
        self.assertTrue(any(item["memory_id"] == memory.memory_id for item in evidence))
        self.assertTrue(
            snapshot.to_dict()["system_state"]["retrieval_diagnostics"]["semantic"].startswith(
                "unavailable: RuntimeError"
            )
        )

    def test_disabled_provider_does_not_leak_prepared_request(self):
        provider = OllamaProvider(OllamaConfig(model="chronicle:latest"))
        service = LLMService(
            provider,
            CognitiveContextBuilder(self.runtime),
            system_prompt="Пассивный тестовый слой.",
        )
        with self.assertRaises(ProviderDisabledError):
            service.generate("Проверь контекст", request_id="disabled-request")
        self.assertNotIn("disabled-request", provider._cancel_events)
        self.assertNotIn("disabled-request", provider._in_flight_ids)


    def test_snapshot_includes_real_concept_provenance_and_relations(self):
        memory = self.runtime.memory.create("semantic", "Факт о когнитивной архитектуре", "test:concept-evidence")
        concept = self.runtime.knowledge.create_concept("Когнитивная архитектура", "test:concept-evidence")
        related = self.runtime.knowledge.create_concept("Память", "test:concept-evidence")
        self.runtime.knowledge.link_memory(
            memory.memory_id, concept.concept_id, "describes",
            "Факт описывает понятие", "test:concept-evidence",
        )
        self.runtime.knowledge.relate(
            concept.concept_id, related.concept_id, "part_of",
            "Память является частью архитектуры", "test:concept-evidence",
        )
        snapshot = CognitiveContextBuilder(self.runtime).build("Факт о когнитивной архитектуре")
        data = snapshot.to_dict()
        self.assertEqual(len(data["concept_evidence"]), 1)
        evidence = data["concept_evidence"][0]
        self.assertEqual(evidence["concept_id"], concept.concept_id)
        self.assertEqual(evidence["memory_id"], memory.memory_id)
        self.assertEqual(evidence["source"], "test:concept-evidence")
        self.assertEqual(evidence["concept_relations"][0]["target_concept_id"], related.concept_id)

if __name__ == "__main__":
    unittest.main()
