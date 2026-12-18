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


if __name__ == "__main__":
    unittest.main()
