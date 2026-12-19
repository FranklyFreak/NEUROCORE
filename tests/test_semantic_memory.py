"""Semantic index persistence tests; no generated vectors are shown as user data."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore
from neurocore.memory.semantic import SemanticMemoryService


class SemanticMemoryIndexTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_vector_index_is_separate_and_persists_model_identity(self) -> None:
        memory = self.runtime.memory.create("semantic", "Видеокарта имеет 8 ГБ памяти", "test:user")
        digest = SemanticMemoryService._content_hash(memory)
        vector = [0.6, 0.8]
        model_name = "test:vector-model"
        self.runtime.store.save_embedding(memory.memory_id, model_name, digest, vector)
        rows = self.runtime.store.list_embeddings(model_name)
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["memory_id"], memory.memory_id)
        self.assertEqual(rows[0]["dimensions"], 2)
        self.assertEqual(rows[0]["vector"], vector)
        self.assertTrue(self.runtime.store.has_current_embedding(memory.memory_id, model_name, digest))
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT COUNT(*) FROM memories"
        ).fetchone()[0], 1)
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT COUNT(*) FROM memory_embeddings"
        ).fetchone()[0], 1)

    def test_memory_edit_marks_existing_vector_stale_without_overwriting_source(self) -> None:
        memory = self.runtime.memory.create("episodic", "Первоначальная запись", "test:user")
        model_name = "test:vector-model"
        old_digest = SemanticMemoryService._content_hash(memory)
        self.runtime.store.save_embedding(memory.memory_id, model_name, old_digest, [1.0, 0.0])
        self.runtime.memory.update(memory.memory_id, "episodic", "Исправленная запись", "test:user")
        updated = self.runtime.memory.get(memory.memory_id)
        new_digest = SemanticMemoryService._content_hash(updated)
        self.assertNotEqual(old_digest, new_digest)
        self.assertFalse(self.runtime.store.has_current_embedding(memory.memory_id, model_name, new_digest))
        self.assertEqual(updated.content, "Исправленная запись")
        self.assertEqual(self.runtime.store.count_embeddings(model_name), 1)

    def test_archived_memory_vector_is_preserved_but_not_active(self) -> None:
        memory = self.runtime.memory.create("semantic", "Архивируемая запись", "test:user")
        model_name = "test:vector-model"
        digest = SemanticMemoryService._content_hash(memory)
        self.runtime.store.save_embedding(memory.memory_id, model_name, digest, [1.0, 0.0])
        self.runtime.memory.archive(memory.memory_id)
        self.assertEqual(self.runtime.store.count_embeddings(model_name), 1)
        self.assertEqual(self.runtime.memory.list(), [])


    def test_search_does_not_index_as_a_hidden_side_effect(self):
        class Provider:
            model_name = "test:no-hidden-index"
            is_loaded = False
            def embed_documents(self, texts):
                raise AssertionError("search must not index documents")
            def embed_query(self, text):
                return [1.0, 0.0]

        memory = self.runtime.memory.create("semantic", "Тестовый смысловой текст", "test:user")
        self.runtime.store.save_embedding(
            memory.memory_id, Provider.model_name,
            SemanticMemoryService._content_hash(memory), [1.0, 0.0],
        )
        service = SemanticMemoryService(self.runtime.store, self.runtime.event_bus, provider=Provider())
        result = service.search("смысловой")
        self.assertEqual([item.memory.memory_id for item in result], [memory.memory_id])

    def test_search_can_explicitly_request_index_update(self):
        class Provider:
            model_name = "test:explicit-index"
            is_loaded = False
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]
            def embed_query(self, text):
                return [1.0, 0.0]

        memory = self.runtime.memory.create("semantic", "Новая запись для индекса", "test:user")
        service = SemanticMemoryService(self.runtime.store, self.runtime.event_bus, provider=Provider())
        result = service.search("новая", update_index=True)
        self.assertEqual([item.memory.memory_id for item in result], [memory.memory_id])



    def test_status_uses_bounded_pages_and_counts_stale_vectors(self):
        class Provider:
            model_name = "test:paged-status"
            is_loaded = False
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]
            def embed_query(self, text):
                return [1.0, 0.0]

        memories = [
            self.runtime.memory.create("semantic", f"Постраничная запись {i}", "test:user")
            for i in range(5)
        ]
        for memory in memories[:3]:
            self.runtime.store.save_embedding(
                memory.memory_id, Provider.model_name,
                SemanticMemoryService._content_hash(memory), [1.0, 0.0],
            )
        service = SemanticMemoryService(
            self.runtime.store, self.runtime.event_bus, provider=Provider()
        )
        service.SCAN_BATCH_SIZE = 2
        status = service.status()
        self.assertEqual(status["active_memories"], 5)
        self.assertEqual(status["current_vectors"], 3)
        self.assertEqual(status["pending_vectors"], 2)

    def test_index_pending_scans_pages_and_saves_batches(self):
        class Provider:
            model_name = "test:paged-index"
            is_loaded = False
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]
            def embed_query(self, text):
                return [1.0, 0.0]

        memories = [
            self.runtime.memory.create("semantic", f"Индексируемая запись {i}", "test:user")
            for i in range(5)
        ]
        service = SemanticMemoryService(
            self.runtime.store, self.runtime.event_bus, provider=Provider()
        )
        service.SCAN_BATCH_SIZE = 2
        self.assertEqual(service.index_pending(batch_size=2), 5)
        self.assertEqual(
            self.runtime.store.count_embeddings(Provider.model_name), len(memories)
        )
        self.assertEqual(service.status()["pending_vectors"], 0)

    def test_search_pages_active_vectors_and_preserves_top_k_order(self):
        class Provider:
            model_name = "test:paged-search"
            is_loaded = False
            def embed_documents(self, texts):
                return [[1.0, 0.0] for _ in texts]
            def embed_query(self, text):
                return [1.0, 0.0]

        memories = [
            self.runtime.memory.create("semantic", f"Результат {i}", "test:user")
            for i in range(5)
        ]
        vectors = ([1.0, 0.0], [0.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, 0.0])
        for memory, vector in zip(memories, vectors):
            self.runtime.store.save_embedding(
                memory.memory_id, Provider.model_name,
                SemanticMemoryService._content_hash(memory), list(vector),
            )
        service = SemanticMemoryService(
            self.runtime.store, self.runtime.event_bus, provider=Provider()
        )
        service.SCAN_BATCH_SIZE = 2
        results = service.search("query", limit=2)
        expected = sorted(
            [memory for memory, vector in zip(memories, vectors) if vector == [1.0, 0.0]],
            key=lambda item: (item.created_at, item.memory_id),
        )[:2]
        self.assertEqual(
            [item.memory.memory_id for item in results],
            [item.memory_id for item in expected],
        )

if __name__ == "__main__":
    unittest.main()
