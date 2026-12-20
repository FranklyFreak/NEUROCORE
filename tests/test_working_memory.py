"""Working-memory tests use isolated SQLite databases and real runtime services."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sqlite3

from neurocore.core.runtime import NeuroCore


def _downgrade_association_usage_to_pre_b4(connection):
    for trigger in (
        "trg_association_usage_updates_summary",
        "trg_association_usage_immutable_update",
        "trg_association_usage_immutable_delete",
    ):
        connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    connection.execute("DROP INDEX IF EXISTS idx_association_usage_link")
    connection.execute("DROP TABLE IF EXISTS association_usage_events")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(memory_links)")}
    for column in ("last_confirmed_use_at", "confirmed_use_count"):
        if column in columns:
            connection.execute(f"ALTER TABLE memory_links DROP COLUMN {column}")


def _downgrade_eviction_to_pre_b3(connection):
    for trigger in (
        "trg_working_items_eviction_insert", "trg_working_items_eviction_terminal",
        "trg_working_item_add_audit_immutable_update", "trg_working_item_add_audit_immutable_delete",
    ):
        connection.execute(f"DROP TRIGGER IF EXISTS {trigger}")
    connection.execute("DROP INDEX IF EXISTS uq_working_items_eviction_operation")
    connection.execute("DROP INDEX IF EXISTS idx_working_item_add_audit_context")
    connection.execute("DROP TABLE IF EXISTS working_item_add_audit")
    connection.execute(
        """CREATE TABLE working_items_pre_b3 (
            item_id TEXT PRIMARY KEY,
            context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE CASCADE,
            item_type TEXT NOT NULL CHECK(item_type IN ('text','memory_reference')),
            content TEXT NOT NULL,
            source TEXT NOT NULL,
            memory_id TEXT REFERENCES memories(memory_id),
            priority REAL NOT NULL CHECK(priority >= 0.0 AND priority <= 1.0),
            focused INTEGER NOT NULL DEFAULT 0 CHECK(focused IN (0,1)),
            status TEXT NOT NULL CHECK(status IN ('active','removed')),
            position INTEGER NOT NULL,
            created_at TEXT NOT NULL,
            updated_at TEXT NOT NULL,
            metadata_json TEXT NOT NULL,
            focus_source TEXT CHECK(focus_source IS NULL OR focus_source IN ('manual','automatic','legacy')),
            CHECK((item_type='memory_reference' AND memory_id IS NOT NULL) OR
                  (item_type='text' AND memory_id IS NULL))
        )"""
    )
    connection.execute(
        """INSERT INTO working_items_pre_b3(
            item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
            position,created_at,updated_at,metadata_json,focus_source
        )
        SELECT item_id,context_id,item_type,content,source,memory_id,priority,
               CASE WHEN status='evicted' THEN 0 ELSE focused END,
               CASE WHEN status='evicted' THEN 'removed' ELSE status END,
               position,created_at,updated_at,metadata_json,
               CASE WHEN status='evicted' THEN NULL ELSE focus_source END
        FROM working_items"""
    )
    connection.execute(
        """CREATE TABLE working_routes_pre_b3 (
            route_id TEXT PRIMARY KEY,
            item_id TEXT NOT NULL REFERENCES working_items_pre_b3(item_id),
            destination_component_id TEXT NOT NULL REFERENCES components(component_id),
            rationale TEXT NOT NULL,
            event_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('pending','emitted','failed')),
            created_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """INSERT INTO working_routes_pre_b3
           SELECT route_id,item_id,destination_component_id,rationale,event_id,status,created_at
           FROM working_routes"""
    )
    connection.execute(
        """CREATE TABLE attention_decisions_pre_b3 (
            decision_id TEXT PRIMARY KEY,
            context_id TEXT NOT NULL REFERENCES working_contexts(context_id) ON DELETE RESTRICT,
            selected_item_id TEXT REFERENCES working_items_pre_b3(item_id) ON DELETE RESTRICT,
            decision_source TEXT NOT NULL CHECK(decision_source IN ('explicit_recompute','state_change')),
            reason TEXT NOT NULL,
            candidates_json TEXT NOT NULL,
            occurred_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """INSERT INTO attention_decisions_pre_b3
           SELECT decision_id,context_id,selected_item_id,decision_source,reason,candidates_json,occurred_at
           FROM attention_decisions"""
    )
    connection.execute("DROP TABLE working_routes")
    connection.execute("DROP TABLE attention_decisions")
    connection.execute("DROP TABLE working_items")
    connection.execute("ALTER TABLE working_items_pre_b3 RENAME TO working_items")
    connection.execute("ALTER TABLE working_routes_pre_b3 RENAME TO working_routes")
    connection.execute("ALTER TABLE attention_decisions_pre_b3 RENAME TO attention_decisions")
    connection.execute(
        "CREATE INDEX idx_working_items_context ON working_items(context_id,status,position)"
    )
    connection.execute(
        "CREATE UNIQUE INDEX idx_working_items_one_focus ON working_items(context_id) "
        "WHERE focused=1 AND status='active'"
    )
    connection.execute(
        "CREATE INDEX idx_working_routes_item ON working_routes(item_id,created_at DESC)"
    )
    connection.execute(
        "CREATE INDEX idx_attention_decisions_context ON attention_decisions(context_id,occurred_at DESC)"
    )
    connection.execute(
        """CREATE TRIGGER trg_working_items_focus_source_insert
           BEFORE INSERT ON working_items
           WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
           BEGIN SELECT RAISE(ABORT, 'working item focus source mismatch'); END"""
    )
    connection.execute(
        """CREATE TRIGGER trg_working_items_focus_source_update
           BEFORE UPDATE OF focused,focus_source ON working_items
           WHEN (NEW.focused=1 AND NEW.focus_source IS NULL)
                OR (NEW.focused=0 AND NEW.focus_source IS NOT NULL)
           BEGIN SELECT RAISE(ABORT, 'working item focus source mismatch'); END"""
    )
    connection.execute(
        """CREATE TRIGGER trg_attention_decisions_immutable_update
           BEFORE UPDATE ON attention_decisions
           BEGIN SELECT RAISE(ABORT, 'attention decisions are append-only'); END"""
    )
    connection.execute(
        """CREATE TRIGGER trg_attention_decisions_immutable_delete
           BEFORE DELETE ON attention_decisions
           BEGIN SELECT RAISE(ABORT, 'attention decisions are append-only'); END"""
    )


class WorkingMemoryTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.runtime = NeuroCore(self.data_dir)
        self.context = self.runtime.working_memory.create_context("Тестовая задача", "test:unit", capacity=2)

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_context_capacity_evicts_only_a_strictly_less_salient_item(self) -> None:
        first = self.runtime.working_memory.add_text(
            self.context.context_id, "Первый элемент", "test:user", priority=0.2,
        )
        second = self.runtime.working_memory.add_text(
            self.context.context_id, "Второй элемент", "test:user", priority=0.9,
        )
        incoming = self.runtime.working_memory.add_text(
            self.context.context_id, "Третий элемент", "test:user", priority=0.8,
            operation_id="capacity-op-3",
        )
        self.assertEqual(len(self.runtime.working_memory.list_items(self.context.context_id, "active")), 2)
        evicted = self.runtime.working_memory.get_item(first.item_id)
        self.assertEqual(evicted.status, "evicted")
        self.assertEqual(evicted.content, "Первый элемент")
        self.assertEqual(incoming.status, "active")
        self.assertEqual(incoming.evicted_item_id, first.item_id)
        self.assertEqual(incoming.capacity_decision, "capacity_eviction")
        self.assertEqual(self.runtime.working_memory.get_item(second.item_id).status, "active")
        audit = next(
            row for row in self.runtime.working_memory.add_operations(self.context.context_id)
            if row["operation_id"] == "capacity-op-3"
        )
        self.assertEqual(audit["decision"], "capacity_eviction")
        self.assertEqual(audit["evicted_item_id"], first.item_id)
        with self.assertRaisesRegex(ValueError, "не значимее"):
            self.runtime.working_memory.add_text(
                self.context.context_id, "Слабый входящий элемент", "test:user", priority=0.1,
            )
        self.assertEqual(len(self.runtime.working_memory.list_items(self.context.context_id, "active")), 2)
        self.assertEqual(self.runtime.working_memory.get_item(incoming.item_id).status, "active")
        self.assertNotEqual(first.item_id, second.item_id)

    def test_current_context_selection_is_explicit_and_persistent(self) -> None:
        second = self.runtime.working_memory.create_context("Вторая задача", "test:unit", capacity=3)
        self.assertIsNone(self.runtime.working_memory.get_current_context())

        selected = self.runtime.working_memory.select_current_context(
            self.context.context_id, "user:desktop_interface",
        )
        self.assertEqual(selected.context_id, self.context.context_id)
        self.assertEqual(
            self.runtime.working_memory.get_current_context().context_id,
            self.context.context_id,
        )

        self.runtime.working_memory.select_current_context(
            second.context_id, "user:desktop_interface",
        )
        self.assertEqual(
            self.runtime.working_memory.get_current_context().context_id,
            second.context_id,
        )

        self.runtime.working_memory.set_context_status(second.context_id, "paused")
        self.assertIsNone(self.runtime.working_memory.get_current_context())

    def test_automatic_focus_can_be_evicted_and_attention_moves_to_incoming_item(self) -> None:
        context = self.runtime.working_memory.create_context("Автофокус", "test", capacity=1)
        first = self.runtime.working_memory.add_text(
            context.context_id, "Старый автоматический фокус", "test", priority=0.1,
        )
        self.runtime.working_memory.select_current_context(context.context_id, "user:test")
        self.assertEqual(self.runtime.working_memory.get_item(first.item_id).focus_source, "automatic")
        incoming = self.runtime.working_memory.add_text(
            context.context_id, "Новый важный элемент", "test", priority=0.9,
        )
        self.assertEqual(self.runtime.working_memory.get_item(first.item_id).status, "evicted")
        self.assertEqual(self.runtime.working_memory.get_item(incoming.item_id).focus_source, "automatic")

    def test_victim_update_failure_rolls_back_insert_and_audit(self) -> None:
        context = self.runtime.working_memory.create_context("Сбой обновления victim", "test", capacity=1)
        existing = self.runtime.working_memory.add_text(
            context.context_id, "Неизменяемый victim", "test", priority=0.1,
        )
        self.runtime.store._connection.execute(
            """CREATE TRIGGER test_fail_victim_eviction BEFORE UPDATE OF status ON working_items
               WHEN OLD.item_id=? AND NEW.status='evicted'
               BEGIN SELECT RAISE(ABORT, 'injected victim update failure'); END""".replace("OLD.item_id=?", "OLD.item_id='" + existing.item_id + "'")
        )
        self.runtime.store._connection.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected victim update failure"):
            self.runtime.working_memory.add_text(
                context.context_id, "Не должен сохраниться", "test",
                priority=0.9, operation_id="victim-update-failure",
            )
        self.assertEqual(self.runtime.working_memory.get_item(existing.item_id).status, "active")
        self.assertEqual(
            len(self.runtime.working_memory.list_items(context.context_id, "active")), 1,
        )
        self.assertEqual(
            self.runtime.store._connection.execute(
                "SELECT COUNT(*) FROM working_item_add_audit WHERE operation_id='victim-update-failure'"
            ).fetchone()[0],
            0,
        )

    def test_manual_focus_is_protected_from_capacity_eviction(self) -> None:
        context = self.runtime.working_memory.create_context("Защищённый", "test", capacity=1)
        focused = self.runtime.working_memory.add_text(context.context_id, "Ручной фокус", "test")
        self.runtime.working_memory.focus(focused.item_id)
        with self.assertRaisesRegex(ValueError, "нет допустимого элемента"):
            self.runtime.working_memory.add_text(context.context_id, "Новый", "test", priority=1.0)
        self.assertEqual(self.runtime.working_memory.get_item(focused.item_id).focus_source, "manual")
        self.assertEqual(self.runtime.working_memory.get_item(focused.item_id).status, "active")

    def test_legacy_focus_is_also_protected_from_eviction(self) -> None:
        context = self.runtime.working_memory.create_context("Legacy защищённый", "test", capacity=1)
        focused = self.runtime.working_memory.add_text(context.context_id, "Legacy", "test")
        self.runtime.store._connection.execute(
            "UPDATE working_items SET focused=1,focus_source='legacy' WHERE item_id=?",
            (focused.item_id,),
        )
        self.runtime.store._connection.commit()
        with self.assertRaisesRegex(ValueError, "нет допустимого элемента"):
            self.runtime.working_memory.add_text(context.context_id, "Новый", "test", priority=1.0)
        self.assertEqual(self.runtime.working_memory.get_item(focused.item_id).focus_source, "legacy")

    def test_add_operation_is_idempotent_even_after_eviction_and_payload_conflicts_are_rejected(self) -> None:
        context = self.runtime.working_memory.create_context("Идемпотентность", "test", capacity=1)
        first = self.runtime.working_memory.add_text(
            context.context_id, "Идемпотентная запись", "test:user",
            priority=0.1, operation_id="stable-op",
        )
        self.runtime.working_memory.add_text(
            context.context_id, "Более важная запись", "test:user",
            priority=0.9, operation_id="second-op",
        )
        replay = self.runtime.working_memory.add_text(
            context.context_id, "Идемпотентная запись", "test:user",
            priority=0.1, operation_id="stable-op",
        )
        self.assertEqual(replay.item_id, first.item_id)
        self.assertEqual(replay.status, "evicted")
        self.assertEqual(
            self.runtime.store._connection.execute(
                "SELECT COUNT(*) FROM working_item_add_audit WHERE operation_id='stable-op'"
            ).fetchone()[0],
            1,
        )
        self.assertEqual(
            sum(1 for event in self.runtime.store.recent_events(100)
                if event["event_type"] == "working_memory.item_added"
                and event["data"].get("operation_id") == "stable-op"),
            1,
        )
        with self.assertRaisesRegex(ValueError, "idempotency conflict"):
            self.runtime.working_memory.add_text(
                self.context.context_id, "Другой payload", "test:user", operation_id="stable-op",
            )

    def test_audit_failure_rolls_back_incoming_item_and_eviction(self) -> None:
        context = self.runtime.working_memory.create_context("Атомарное вытеснение", "test", capacity=1)
        existing = self.runtime.working_memory.add_text(
            context.context_id, "Существующий", "test", priority=0.1,
        )
        self.runtime.store._connection.execute(
            """CREATE TRIGGER test_fail_add_audit BEFORE INSERT ON working_item_add_audit
               BEGIN SELECT RAISE(ABORT, 'injected add audit failure'); END"""
        )
        self.runtime.store._connection.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected add audit failure"):
            self.runtime.working_memory.add_text(
                context.context_id, "Входящий", "test", priority=0.9, operation_id="rollback-op",
            )
        self.assertEqual(self.runtime.working_memory.get_item(existing.item_id).status, "active")
        self.assertEqual(
            len(self.runtime.working_memory.list_items(context.context_id, "active")), 1,
        )
        self.assertEqual(
            self.runtime.store._connection.execute(
                "SELECT COUNT(*) FROM working_item_add_audit WHERE operation_id='rollback-op'"
            ).fetchone()[0],
            0,
        )

    def test_evicted_memory_reference_retains_original_memory_and_is_terminal(self) -> None:
        context = self.runtime.working_memory.create_context("Ссылка", "test", capacity=1)
        memory = self.runtime.memory.create("episodic", "Сохраняемое воспоминание", "test:memory")
        reference = self.runtime.working_memory.add_memory_reference(
            context.context_id, memory.memory_id, priority=0.1,
        )
        self.runtime.working_memory.add_text(context.context_id, "Более важное", "test", priority=0.9)
        evicted = self.runtime.working_memory.get_item(reference.item_id)
        self.assertEqual(evicted.status, "evicted")
        self.assertEqual(evicted.memory_id, memory.memory_id)
        self.assertEqual(evicted.content, memory.content)
        with self.assertRaisesRegex(sqlite3.IntegrityError, "terminal"):
            self.runtime.store._connection.execute(
                "UPDATE working_items SET status='active' WHERE item_id=?", (reference.item_id,)
            )
        self.runtime.store._connection.rollback()
        self.assertEqual(self.runtime.memory.get(memory.memory_id).content, memory.content)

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
        _downgrade_association_usage_to_pre_b4(connection)
        _downgrade_eviction_to_pre_b3(connection)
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
        self.runtime.store._connection.execute("DROP TABLE IF EXISTS conversation_messages")
        self.runtime.store._self.runtime.store._connection.execute("DROP TABLE IF EXISTS execution_plan_steps")
        self.runtime.store._self.runtime.store._connection.execute("DROP TABLE IF EXISTS execution_plans")
        self.runtime.store._connection.execute("DROP TABLE IF EXISTS dialogue_memory_candidates")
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
        ).fetchone()[0], "17")
        self.assertEqual(self.runtime.working_memory.list_contexts(), [])


if __name__ == "__main__":
    unittest.main()
