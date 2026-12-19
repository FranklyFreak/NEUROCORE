"""Memory tests use isolated SQLite files and only create records through real APIs."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore


class MemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_memory_is_persisted_and_retrievable(self) -> None:
        item = self.runtime.memory.create("episodic", "Установил новую видеокарту", "test:user", ["ПК", "железо"])
        loaded = self.runtime.memory.get(item.memory_id)
        self.assertEqual(loaded.content, "Установил новую видеокарту")
        self.assertEqual(loaded.tags, ("ПК", "железо"))
        self.assertEqual(loaded.source, "test:user")

    def test_search_returns_only_matching_real_records(self) -> None:
        match = self.runtime.memory.create("semantic", "RTX 5060 имеет 8 ГБ видеопамяти", "test:fact")
        self.runtime.memory.create("episodic", "Сегодня гулял в парке", "test:event")
        found = self.runtime.memory.search("RTX")
        self.assertEqual([item.memory_id for item in found], [match.memory_id])

    def test_association_requires_existing_records_and_explicit_rationale(self) -> None:
        first = self.runtime.memory.create("episodic", "Первое событие", "test")
        second = self.runtime.memory.create("semantic", "Связанный факт", "test")
        link = self.runtime.memory.associate(first.memory_id, second.memory_id,
                                            "related_to", "Оба относятся к одной теме", "test:user")
        self.assertEqual(link.source_id, first.memory_id)
        self.assertEqual(len(self.runtime.memory.links(first.memory_id)), 1)
        with self.assertRaises(ValueError):
            self.runtime.memory.associate(first.memory_id, second.memory_id, "", "", "")

    def test_memory_graph_contains_only_persisted_records_and_links(self) -> None:
        first = self.runtime.memory.create("episodic", "Событие А", "test")
        second = self.runtime.memory.create("semantic", "Понятие Б", "test")
        self.runtime.memory.associate(first.memory_id, second.memory_id, "supports", "Явная связь", "test:user")
        snapshot = self.runtime.memory_graph.snapshot()
        self.assertEqual({node.memory_id for node in snapshot.nodes}, {first.memory_id, second.memory_id})
        self.assertEqual(len(snapshot.edges), 1)
        self.assertEqual(snapshot.edges[0].relation_type, "supports")
        self.assertEqual(snapshot.edges[0].relation_kind, "supports")

    def test_records_survive_runtime_restart(self) -> None:
        item = self.runtime.memory.create("episodic", "Сохраняемое событие", "test")
        data_dir = Path(self.temp_dir.name)
        self.runtime.close()
        self.runtime = NeuroCore(data_dir)
        self.assertEqual(self.runtime.memory.get(item.memory_id).content, "Сохраняемое событие")

    def test_edit_updates_existing_record_and_writes_before_after_audit(self) -> None:
        item = self.runtime.memory.create("episodic", "Исходный текст", "test:user", ["старое"])
        revised_date = "2026-12-01T10:30:00+00:00"
        updated = self.runtime.memory.update(
            item.memory_id, "semantic", "Исправленный текст", item.source,
            tags=["новое", "дата"], event_date=revised_date,
        )
        self.assertEqual(updated.memory_id, item.memory_id)
        self.assertEqual(updated.content, "Исправленный текст")
        self.assertEqual(updated.event_date, revised_date)
        self.assertEqual(updated.created_at, item.created_at)
        audit = self.runtime.memory.audit(item.memory_id)
        self.assertEqual(len(audit), 1)
        self.assertEqual(audit[0]["action"], "updated")
        self.assertEqual(audit[0]["before"]["content"], "Исходный текст")
        self.assertEqual(audit[0]["after"]["content"], "Исправленный текст")
        cleared = self.runtime.memory.update(
            item.memory_id, "semantic", "Исправленный текст", item.source,
            tags=["новое", "дата"], event_date=None,
        )
        self.assertIsNone(cleared.event_date)

    def test_archive_hides_record_but_preserves_associations_and_audit(self) -> None:
        first = self.runtime.memory.create("episodic", "Запись для архива", "test")
        second = self.runtime.memory.create("semantic", "Связанное понятие", "test")
        self.runtime.memory.associate(first.memory_id, second.memory_id, "related_to", "Проверка", "test")
        self.runtime.memory.archive(first.memory_id)
        self.assertEqual([item.memory_id for item in self.runtime.memory.list()], [second.memory_id])
        self.assertEqual(len(self.runtime.memory.links(first.memory_id)), 1)
        self.assertEqual(self.runtime.memory.audit(first.memory_id)[0]["action"], "archived")
        with self.assertRaises(KeyError):
            self.runtime.memory.get(first.memory_id)

    def test_empty_content_and_unsupported_type_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.runtime.memory.create("episodic", "   ", "test")
        with self.assertRaises(ValueError):
            self.runtime.memory.create("imaginary", "Текст", "test")


if __name__ == "__main__":
    unittest.main()
