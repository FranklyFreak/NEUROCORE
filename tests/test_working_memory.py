"""Working-memory tests use isolated SQLite databases and real runtime services."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore


class WorkingMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.runtime = NeuroCore(self.data_dir)
        self.context = self.runtime.working_memory.create_context("Тестовая задача", "test:unit", capacity=2)

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_context_is_persisted_and_capacity_is_enforced(self) -> None:
        first = self.runtime.working_memory.add_text(self.context.context_id, "Первый элемент", "test:user")
        second = self.runtime.working_memory.add_text(self.context.context_id, "Второй элемент", "test:user")
        self.assertEqual(len(self.runtime.working_memory.list_items(self.context.context_id, "active")), 2)
        with self.assertRaisesRegex(ValueError, "Рабочая память заполнена"):
            self.runtime.working_memory.add_text(self.context.context_id, "Третий элемент", "test:user")
        self.assertNotEqual(first.item_id, second.item_id)

    def test_focus_is_unique_within_context(self) -> None:
        first = self.runtime.working_memory.add_text(self.context.context_id, "Фокус A", "test")
        second = self.runtime.working_memory.add_text(self.context.context_id, "Фокус B", "test")
        self.runtime.working_memory.focus(first.item_id)
        self.assertTrue(self.runtime.working_memory.store.get_working_item(first.item_id)["focused"])
        self.runtime.working_memory.focus(second.item_id)
        self.assertFalse(self.runtime.working_memory.store.get_working_item(first.item_id)["focused"])
        self.assertTrue(self.runtime.working_memory.store.get_working_item(second.item_id)["focused"])

    def test_memory_reference_keeps_provenance_without_changing_long_term_memory(self) -> None:
        memory = self.runtime.memory.create("episodic", "Реальное сохранённое событие", "test:source")
        reference = self.runtime.working_memory.add_memory_reference(self.context.context_id, memory.memory_id)
        self.assertEqual(reference.item_type, "memory_reference")
        self.assertEqual(reference.memory_id, memory.memory_id)
        self.assertEqual(reference.content, memory.content)
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, "Реальное сохранённое событие")

    def test_removed_item_releases_capacity_but_is_not_deleted(self) -> None:
        item = self.runtime.working_memory.add_text(self.context.context_id, "Освобождаемый элемент", "test")
        self.runtime.working_memory.remove_item(item.item_id)
        self.assertEqual(self.runtime.working_memory.store.get_working_item(item.item_id)["status"], "removed")
        replacement = self.runtime.working_memory.add_text(self.context.context_id, "Новый элемент", "test")
        self.assertIsNotNone(self.runtime.working_memory.store.get_working_item(replacement.item_id))

    def test_paused_or_closed_context_rejects_new_items(self) -> None:
        self.runtime.working_memory.set_context_status(self.context.context_id, "paused")
        with self.assertRaisesRegex(ValueError, "не активен"):
            self.runtime.working_memory.add_text(self.context.context_id, "Не добавится", "test")
        self.runtime.working_memory.set_context_status(self.context.context_id, "closed")
        with self.assertRaisesRegex(ValueError, "не активен"):
            self.runtime.working_memory.add_text(self.context.context_id, "Тоже не добавится", "test")

    def test_routing_records_and_publishes_real_event_to_registered_component(self) -> None:
        item = self.runtime.working_memory.add_text(self.context.context_id, "Материал для подсистемы", "test")
        route = self.runtime.working_memory.route_item(
            item.item_id, "knowledge.concept_service", "Текст относится к структуре знаний"
        )
        self.assertEqual(route["destination_component_id"], "knowledge.concept_service")
        self.assertEqual(route["status"], "emitted")
        event = next(e for e in self.runtime.store.recent_events(100)
                     if e["event_id"] == route["event_id"])
        self.assertEqual(event["event_type"], "working_memory.route_requested")
        self.assertEqual(event["data"]["item_id"], item.item_id)

    def test_route_handler_failure_is_visible_and_persisted_as_failed(self) -> None:
        item = self.runtime.working_memory.add_text(
            self.context.context_id, "Материал для отказоустойчивой маршрутизации", "test",
        )
        original_saver = self.runtime.store.save_event
        self.runtime.event_bus.unsubscribe(original_saver)
        observed = []

        def failing_saver(event):
            if event.event_type == "working_memory.route_requested":
                raise OSError("simulated event journal failure")
            original_saver(event)

        self.runtime.event_bus.subscribe(failing_saver)
        self.runtime.event_bus.subscribe(observed.append)

        with self.assertRaisesRegex(RuntimeError, "публикация завершилась с ошибкой"):
            self.runtime.working_memory.route_item(
                item.item_id, "knowledge.concept_service", "Проверка сбоя критического обработчика",
            )

        route = self.runtime.working_memory.routes(item.item_id)[0]
        self.assertEqual(route["status"], "failed")
        self.assertEqual(len(observed), 1)
        self.assertEqual(observed[0].event_type, "working_memory.route_requested")
        self.assertEqual(
            self.runtime.store._connection.execute(
                "SELECT COUNT(*) FROM events WHERE event_id=?", (route["event_id"],)
            ).fetchone()[0],
            0,
        )

    def test_closed_context_cannot_be_reactivated(self) -> None:
        self.runtime.working_memory.set_context_status(self.context.context_id, "closed")
        with self.assertRaisesRegex(ValueError, "нельзя повторно активировать"):
            self.runtime.working_memory.set_context_status(self.context.context_id, "active")

    def test_invalid_priority_and_capacity_are_rejected(self) -> None:
        with self.assertRaises(ValueError):
            self.runtime.working_memory.create_context("Неверная вместимость", "test", capacity=0)
        with self.assertRaises(ValueError):
            self.runtime.working_memory.add_text(self.context.context_id, "Текст", "test", priority=1.5)

    def test_unknown_destination_and_empty_rationale_are_rejected(self) -> None:
        item = self.runtime.working_memory.add_text(self.context.context_id, "Маршрутизация", "test")
        with self.assertRaises(KeyError):
            self.runtime.working_memory.route_item(item.item_id, "imaginary.component", "Основание")
        with self.assertRaises(ValueError):
            self.runtime.working_memory.route_item(item.item_id, "knowledge.concept_service", " ")

    def test_working_context_and_items_survive_restart(self) -> None:
        item = self.runtime.working_memory.add_text(self.context.context_id, "Сохраняемый рабочий элемент", "test")
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        context = self.runtime.working_memory.get_context(self.context.context_id)
        loaded = self.runtime.working_memory.list_items(context.context_id, "active")
        self.assertEqual(context.name, "Тестовая задача")
        self.assertEqual([x.item_id for x in loaded], [item.item_id])
        self.assertEqual(loaded[0].content, "Сохраняемый рабочий элемент")

    def test_schema_six_database_gets_working_memory_tables_without_losing_memory(self) -> None:
        memory = self.runtime.memory.create("semantic", "Существующая долговременная запись", "test")
        connection = self.runtime.store._connection
        for trigger in (
            "trg_working_items_focus_source_insert",
            "trg_working_items_focus_source_update",
            "trg_working_memory_state_active_context",
            "trg_working_context_selected_must_remain_active",
            "trg_attention_decisions_immutable_update",
            "trg_attention_decisions_immutable_delete",
        ):
            connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        connection.execute("DROP INDEX IF EXISTS idx_attention_decisions_context")
        connection.execute("DROP TABLE IF EXISTS attention_decisions")
        connection.execute("DROP TABLE IF EXISTS working_memory_state")
        columns = {row[1] for row in connection.execute("PRAGMA table_info(working_items)")}
        if "focus_source" in columns:
            connection.execute("ALTER TABLE working_items DROP COLUMN focus_source")
        for trigger in (
            "trg_goals_parent_immutable", "trg_goals_no_terminal_parent_insert",
            "trg_goals_no_terminal_with_active_children", "trg_goals_terminal_is_final",
            "trg_tasks_goal_nonterminal_insert", "trg_tasks_goal_nonterminal_update",
        "trg_tasks_goal_provenance_insert", "trg_tasks_goal_provenance_update",
        ):
            connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
        connection.execute("DROP INDEX IF EXISTS idx_tasks_goal_id")
        connection.execute("DROP TABLE IF EXISTS goal_status_audit")
        task_columns = {row[1] for row in connection.execute("PRAGMA table_info(tasks)")}
        for column in ("goal_linked_at", "goal_link_source", "goal_id"):
            if column in task_columns:
                connection.execute(f"ALTER TABLE tasks DROP COLUMN {column}")
        connection.execute("DROP TABLE IF EXISTS goals")
        self.runtime.store._connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_legacy_insert")
        self.runtime.store._connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_typed_to_legacy")
        self.runtime.store._connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_directed")
        self.runtime.store._connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_symmetric")
        self.runtime.store._connection.execute("DROP INDEX IF EXISTS idx_memory_link_reclassification_audit_link")
        self.runtime.store._connection.execute("DROP TABLE IF EXISTS memory_link_reclassification_audit")
        self.runtime.store._connection.execute("ALTER TABLE memory_links DROP COLUMN relation_kind")
        self.runtime.store._connection.execute("DROP TABLE IF EXISTS schema_migrations")
        self.runtime.store._connection.execute("UPDATE metadata SET value='6' WHERE key='schema_version'")
        self.runtime.store._connection.commit()
        self.runtime.store._connection.execute("DROP TABLE working_routes")
        self.runtime.store._connection.execute("DROP TABLE working_items")
        self.runtime.store._connection.execute("DROP TABLE working_contexts")
        self.runtime.store._connection.commit()
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, "Существующая долговременная запись")
        self.assertEqual(self.runtime.store._connection.execute(
            "SELECT value FROM metadata WHERE key='schema_version'"
        ).fetchone()[0], "13")
        self.assertEqual(self.runtime.working_memory.list_contexts(), [])


if __name__ == "__main__":
    unittest.main()
