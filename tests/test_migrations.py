"""Forward migration, backup integrity and rollback tests using isolated SQLite files."""
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from neurocore.core.runtime import NeuroCore
from neurocore.storage.sqlite_store import SQLiteStore


def _downgrade_route_table_to_v9(connection):
    connection.execute("ALTER TABLE working_routes RENAME TO working_routes_v10")
    connection.execute(
        """CREATE TABLE working_routes (
            route_id TEXT PRIMARY KEY,
            item_id TEXT NOT NULL REFERENCES working_items(item_id),
            destination_component_id TEXT NOT NULL REFERENCES components(component_id),
            rationale TEXT NOT NULL,
            event_id TEXT NOT NULL UNIQUE,
            status TEXT NOT NULL CHECK(status IN ('emitted')),
            created_at TEXT NOT NULL
        )"""
    )
    connection.execute(
        """INSERT INTO working_routes
           SELECT route_id,item_id,destination_component_id,rationale,event_id,status,created_at
           FROM working_routes_v10 WHERE status='emitted'"""
    )
    connection.execute("DROP TABLE working_routes_v10")
    connection.execute(
        "CREATE INDEX idx_working_routes_item ON working_routes(item_id, created_at DESC)"
    )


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


def _downgrade_attention_to_pre_b2(connection):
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


def _downgrade_goals_to_pre_b1(connection):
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


def _downgrade_memory_links_to_v10(connection):
    connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_legacy_insert")
    connection.execute("DROP TRIGGER IF EXISTS trg_memory_links_no_typed_to_legacy")
    connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_directed")
    connection.execute("DROP INDEX IF EXISTS uq_memory_links_typed_symmetric")
    connection.execute("DROP INDEX IF EXISTS idx_memory_link_reclassification_audit_link")
    connection.execute("DROP TABLE IF EXISTS memory_link_reclassification_audit")
    columns = {row[1] for row in connection.execute("PRAGMA table_info(memory_links)")}
    if "relation_kind" in columns:
        connection.execute("ALTER TABLE memory_links DROP COLUMN relation_kind")


class MigrationTests(unittest.TestCase):
    def _make_realistic_v7_database(self, data_dir):
        runtime = NeuroCore(data_dir)
        memory = runtime.memory.create("semantic", "Сохраняемая запись", "test")
        context = runtime.working_memory.create_context("Старый контекст", "test")
        item = runtime.working_memory.add_text(context.context_id, "Старый рабочий элемент", "test")
        runtime.close()

        path = data_dir / "neurocore.sqlite3"
        # The runtime's initial empty-database bootstrap already created its
        # own schema-10 checkpoint; remove it from this deliberately downgraded fixture.
        for backup in data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"):
            backup.unlink()
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA foreign_keys=OFF")
            _downgrade_attention_to_pre_b2(connection)
            _downgrade_goals_to_pre_b1(connection)
            connection.execute("DROP INDEX IF EXISTS idx_working_contexts_task")
            connection.execute("ALTER TABLE working_contexts DROP COLUMN task_id")
            connection.execute("DROP TABLE task_interruptions")
            connection.execute("DROP TABLE tasks")
            connection.execute("DROP TABLE schema_migrations")
            connection.execute("DROP TABLE IF EXISTS conversation_messages")
            connection.execute("DROP TABLE IF EXISTS execution_plan_steps")
            connection.execute("DROP TABLE IF EXISTS execution_plans")
            connection.execute("DROP TABLE IF EXISTS dialogue_memory_candidates")
            _downgrade_route_table_to_v9(connection)
            _downgrade_memory_links_to_v10(connection)
            connection.execute("UPDATE metadata SET value='7' WHERE key='schema_version'")
            connection.commit()
        finally:
            connection.close()
        return path, memory.memory_id, context.context_id, item.item_id

    def test_realistic_v7_database_is_backed_up_and_migrated_without_data_loss(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, memory_id, context_id, item_id = self._make_realistic_v7_database(data_dir)

            old = sqlite3.connect(path)
            try:
                self.assertEqual(old.execute(
                    "SELECT value FROM metadata WHERE key='schema_version'"
                ).fetchone()[0], "7")
                self.assertIsNone(old.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks'"
                ).fetchone())
                self.assertNotIn("task_id", {
                    row[1] for row in old.execute("PRAGMA table_info(working_contexts)")
                })
            finally:
                old.close()

            store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "19",
                )
                self.assertEqual(store.get_memory(memory_id).content, "Сохраняемая запись")
                self.assertEqual(store.get_working_context(context_id)["name"], "Старый контекст")
                self.assertEqual(store.get_working_item(item_id)["content"], "Старый рабочий элемент")
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version IN (8,9,10,11,12,13,14,15,16,17,18,19)"
                    ).fetchone()[0],
                    12,
                )
                self.assertIn("task_id", {
                    row[1] for row in store._connection.execute("PRAGMA table_info(working_contexts)")
                })
            finally:
                store.close()

            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"))
            legacy_backups = [item for item in backups if ".pre-migration-v" not in item.name]
            self.assertEqual(len(legacy_backups), 1)
            backup = sqlite3.connect(legacy_backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "7",
                )
                self.assertIsNone(backup.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='tasks'"
                ).fetchone())
                self.assertEqual(
                    backup.execute("SELECT content FROM memories WHERE memory_id=?", (memory_id,)).fetchone()[0],
                    "Сохраняемая запись",
                )
            finally:
                backup.close()

            # Each sequential migration has its own verified pre-step checkpoint.
            for version in (10, 11, 12, 13, 14, 15):
                step_backups = list(data_dir.glob(
                    f"neurocore.sqlite3.pre-migration-v{version}-*.bak"
                ))
                self.assertEqual(len(step_backups), 1)
                step = sqlite3.connect(step_backups[0])
                try:
                    self.assertEqual(step.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                    self.assertEqual(step.execute("PRAGMA foreign_key_check").fetchall(), [])
                    self.assertEqual(
                        step.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                        str(version),
                    )
                finally:
                    step.close()

            # Reopening an already upgraded database is idempotent and creates no new backup.
            reopened = SQLiteStore(path)
            reopened.close()
            self.assertEqual(
                len(list(data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"))), 10
            )

    def test_failed_migration_rolls_back_schema_and_version(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            runtime = NeuroCore(data_dir)
            runtime.close()
            path = data_dir / "neurocore.sqlite3"
            connection = sqlite3.connect(path)
            try:
                _downgrade_route_table_to_v9(connection)
                _downgrade_memory_links_to_v10(connection)
                connection.execute("DROP TABLE IF EXISTS conversation_messages")
                connection.execute("DROP TABLE IF EXISTS execution_plan_steps")
                connection.execute("DROP TABLE IF EXISTS execution_plans")
                connection.execute("DROP TABLE IF EXISTS dialogue_memory_candidates")
                connection.execute("DELETE FROM schema_migrations WHERE version>=10")
                connection.execute("UPDATE metadata SET value='9' WHERE key='schema_version'")
                connection.commit()
            finally:
                connection.close()

            original = SQLiteStore._migrate_9_to_10
            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected migration failure")

            with patch.object(SQLiteStore, "_migrate_9_to_10", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected migration failure"):
                    SQLiteStore(path)

            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "9",
                )
                route_sql = check.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='working_routes'"
                ).fetchone()[0]
                self.assertIn("('emitted')", route_sql)
                self.assertEqual(
                    check.execute("SELECT COUNT(*) FROM schema_migrations WHERE version=10").fetchone()[0],
                    0,
                )
            finally:
                check.close()

    def _create_schema10_database_with_legacy_link(self, data_dir):
        from unittest.mock import patch
        from uuid import uuid4
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 10):
            runtime = NeuroCore(data_dir)
            first = runtime.memory.create("episodic", "Legacy event", "legacy:test")
            second = runtime.memory.create("semantic", "Legacy fact", "legacy:test")
            link_id = str(uuid4())
            runtime.store._connection.execute(
                """INSERT INTO memory_links(
                    link_id,source_id,target_id,relation_type,rationale,created_at,source,strength
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (link_id, first.memory_id, second.memory_id, "  Custom / Raw  ",
                 "Legacy rationale", "2026-12-19T00:00:00+00:00", "legacy:source", 0.42),
            )
            runtime.store._connection.commit()
            runtime.close()
        return data_dir / "neurocore.sqlite3", link_id

    def test_schema10_to11_preserves_legacy_rows_and_creates_verified_step_backup(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, link_id = self._create_schema10_database_with_legacy_link(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 11):
                store = SQLiteStore(path)
            try:
                link = next(item for item in store.memory_links() if item.link_id == link_id)
                self.assertEqual(link.relation_kind, "legacy_custom")
                self.assertEqual(link.relation_type, "  Custom / Raw  ")
                self.assertEqual(link.strength, 0.42)
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "11",
                )
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version=11"
                    ).fetchone()[0],
                    1,
                )
            finally:
                store.close()

            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v10-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "10",
                )
                self.assertNotIn(
                    "relation_kind",
                    {row[1] for row in backup.execute("PRAGMA table_info(memory_links)")},
                )
            finally:
                backup.close()

    def test_schema10_to11_failure_rolls_back_every_schema_change(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _link_id = self._create_schema10_database_with_legacy_link(data_dir)
            original = SQLiteStore._migrate_10_to_11

            def fail_after_migration(store):
                original(store)
                raise RuntimeError("injected B0 migration failure")

            with (
                patch.object(SQLiteStore, "SCHEMA_VERSION", 11),
                patch.object(SQLiteStore, "_migrate_10_to_11", fail_after_migration),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected B0 migration failure"):
                    SQLiteStore(path)

            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "10",
                )
                self.assertNotIn(
                    "relation_kind",
                    {row[1] for row in check.execute("PRAGMA table_info(memory_links)")},
                )
                self.assertEqual(
                    check.execute(
                        "SELECT COUNT(*) FROM sqlite_master WHERE name IN "
                        "('uq_memory_links_typed_directed','uq_memory_links_typed_symmetric',"
                        "'trg_memory_links_no_legacy_insert','memory_link_reclassification_audit')"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(
                    check.execute("SELECT COUNT(*) FROM schema_migrations WHERE version=11").fetchone()[0],
                    0,
                )
            finally:
                check.close()

            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v10-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "10",
                )
            finally:
                backup.close()

    def test_schema10_to11_is_blocked_when_step_backup_fails(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _link_id = self._create_schema10_database_with_legacy_link(data_dir)
            with (
                patch.object(SQLiteStore, "SCHEMA_VERSION", 11),
                patch.object(SQLiteStore, "_create_migration_backup",
                             side_effect=RuntimeError("backup verification failed")),
            ):
                with self.assertRaisesRegex(RuntimeError, "backup verification failed"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "10",
                )
                self.assertNotIn(
                    "relation_kind",
                    {row[1] for row in check.execute("PRAGMA table_info(memory_links)")},
                )
            finally:
                check.close()

    def _create_schema11_database_with_task(self, data_dir):
        from unittest.mock import patch
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 11):
            runtime = NeuroCore(data_dir)
            task = runtime.tasks.create_task("Persist through B1", "test:migration")
            runtime.tasks.activate(task.task_id)
            runtime.tasks.interrupt(task.task_id, "Preserve interruption", "test:migration")
            runtime.close()
        return data_dir / "neurocore.sqlite3", task.task_id

    def test_schema11_to12_preserves_tasks_and_creates_verified_checkpoint(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, task_id = self._create_schema11_database_with_task(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 12):
                store = SQLiteStore(path)
            try:
                task = store.get_task(task_id)
                self.assertEqual(task["status"], "paused")
                self.assertIsNone(task["goal_id"])
                self.assertIsNone(task["goal_link_source"])
                self.assertIsNone(task["goal_linked_at"])
                self.assertEqual(len(store.task_interruptions(task_id)), 1)
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "12",
                )
                self.assertIsNotNone(store._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goals'"
                ).fetchone())
                self.assertIsNotNone(store._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goal_status_audit'"
                ).fetchone())
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v11-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "11",
                )
                self.assertNotIn(
                    "goal_id", {row[1] for row in backup.execute("PRAGMA table_info(tasks)")}
                )
            finally:
                backup.close()

    def test_schema11_to12_failure_rolls_back_and_keeps_schema11_checkpoint(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, task_id = self._create_schema11_database_with_task(data_dir)
            original = SQLiteStore._migrate_11_to_12

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected B1 migration failure")

            with (
                patch.object(SQLiteStore, "SCHEMA_VERSION", 12),
                patch.object(SQLiteStore, "_migrate_11_to_12", fail_after_schema_change),
            ):
                with self.assertRaisesRegex(RuntimeError, "injected B1 migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "11",
                )
                self.assertNotIn(
                    "goal_id", {row[1] for row in check.execute("PRAGMA table_info(tasks)")}
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goals'"
                ).fetchone())
                self.assertEqual(
                    check.execute("SELECT COUNT(*) FROM schema_migrations WHERE version=12").fetchone()[0],
                    0,
                )
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(check.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    check.execute("SELECT status FROM tasks WHERE task_id=?", (task_id,)).fetchone()[0],
                    "paused",
                )
            finally:
                check.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v11-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "11",
                )
            finally:
                backup.close()

    def test_schema11_to12_is_blocked_when_step_backup_fails(self):
        from unittest.mock import patch
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _task_id = self._create_schema11_database_with_task(data_dir)
            with (
                patch.object(SQLiteStore, "SCHEMA_VERSION", 12),
                patch.object(SQLiteStore, "_create_migration_backup",
                             side_effect=RuntimeError("schema 11 backup verification failed")),
            ):
                with self.assertRaisesRegex(RuntimeError, "schema 11 backup verification failed"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "11",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='goals'"
                ).fetchone())
                self.assertNotIn(
                    "goal_id", {row[1] for row in check.execute("PRAGMA table_info(tasks)")}
                )
            finally:
                check.close()

    def _create_schema12_database_with_legacy_focus(self, data_dir):
        from unittest.mock import patch
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 12):
            runtime = NeuroCore(data_dir)
            context = runtime.working_memory.create_context("Legacy focus context", "test:migration")
            item_id = "schema12-legacy-focus-item"
            runtime.store._connection.execute(
                """INSERT INTO working_items(
                    item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
                    position,created_at,updated_at,metadata_json
                ) VALUES(?,?,'text','Previously focused item','test:migration',NULL,0.5,1,
                         'active',1,'2026-12-19T00:00:00+00:00',
                         '2026-12-19T00:00:00+00:00','{}')""",
                (item_id, context.context_id),
            )
            runtime.store._connection.commit()
            runtime.close()
        return data_dir / "neurocore.sqlite3", context.context_id, item_id

    def test_schema12_to13_preserves_legacy_focus_and_creates_verified_checkpoint(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, context_id, item_id = self._create_schema12_database_with_legacy_focus(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 13):
                store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "13",
                )
                state = store._connection.execute(
                    "SELECT current_context_id FROM working_memory_state WHERE singleton_id=1"
                ).fetchone()
                self.assertIsNone(state[0])
                item = store.get_working_item(item_id)
                self.assertTrue(item["focused"])
                self.assertEqual(item["focus_source"], "legacy")
                self.assertEqual(store.get_working_context(context_id)["status"], "active")
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v12-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "12",
                )
                self.assertNotIn(
                    "focus_source", {row[1] for row in backup.execute("PRAGMA table_info(working_items)")}
                )
            finally:
                backup.close()

    def test_schema12_to13_failure_rolls_back_all_attention_schema(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _context_id, item_id = self._create_schema12_database_with_legacy_focus(data_dir)
            original = SQLiteStore._migrate_12_to_13

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected B2 migration failure")

            with patch.object(SQLiteStore, "_migrate_12_to_13", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected B2 migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "12",
                )
                self.assertNotIn(
                    "focus_source", {row[1] for row in check.execute("PRAGMA table_info(working_items)")}
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memory_state'"
                ).fetchone())
                self.assertEqual(
                    check.execute("SELECT focused FROM working_items WHERE item_id=?", (item_id,)).fetchone()[0],
                    1,
                )
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(check.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                check.close()

    def test_schema12_to13_is_blocked_when_step_backup_fails(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _context_id, _item_id = self._create_schema12_database_with_legacy_focus(data_dir)
            with patch.object(
                SQLiteStore, "_create_migration_backup",
                side_effect=RuntimeError("schema 12 backup verification failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "schema 12 backup verification failed"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "12",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_memory_state'"
                ).fetchone())
            finally:
                check.close()

    def _create_schema13_database_with_working_memory_history(self, data_dir):
        from unittest.mock import patch
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 13):
            runtime = NeuroCore(data_dir)
            context = runtime.working_memory.create_context("B3 migration context", "test:migration")
            item_id = "schema13-preserved-item"
            runtime.store._connection.execute(
                """INSERT INTO working_items(
                    item_id,context_id,item_type,content,source,memory_id,priority,focused,status,
                    position,created_at,updated_at,metadata_json,focus_source
                ) VALUES(?,?,'text','Persisted item','test:migration',NULL,0.5,1,'active',1,
                         '2026-12-19T00:00:00+00:00','2026-12-19T00:00:00+00:00','{}','manual')""",
                (item_id, context.context_id),
            )
            runtime.store._connection.commit()
            runtime.working_memory.route_item(
                item_id, "knowledge.concept_service", "Preserve route during B3 migration",
            )
            runtime.store._connection.execute(
                """INSERT INTO attention_decisions(
                    decision_id,context_id,selected_item_id,decision_source,reason,candidates_json,occurred_at
                ) VALUES(?,?,?,?,?,?,?)""",
                ("b3-migration-decision", context.context_id, item_id,
                 "explicit_recompute", "migration_fixture", "[]", "2026-12-19T00:00:00+00:00"),
            )
            runtime.store._connection.commit()
            runtime.close()
        return data_dir / "neurocore.sqlite3", context.context_id, item_id

    def test_schema13_to14_preserves_working_memory_children_and_checkpoint(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, context_id, item_id = self._create_schema13_database_with_working_memory_history(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 14):
                store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "14",
                )
                item = store.get_working_item(item_id)
                self.assertEqual(item["status"], "active")
                self.assertEqual(item["focus_source"], "manual")
                self.assertEqual(store.working_routes(item_id)[0]["status"], "emitted")
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM attention_decisions WHERE decision_id='b3-migration-decision'"
                    ).fetchone()[0],
                    1,
                )
                sql = store._connection.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='working_items'"
                ).fetchone()[0]
                self.assertIn("'evicted'", sql)
                self.assertIsNotNone(store._connection.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_item_add_audit'"
                ).fetchone())
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(store.get_working_context(context_id)["status"], "active")
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v13-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "13",
                )
            finally:
                backup.close()

    def test_schema13_to14_failure_rolls_back_rebuilt_tables(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _context_id, item_id = self._create_schema13_database_with_working_memory_history(data_dir)
            original = SQLiteStore._migrate_13_to_14

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected B3 migration failure")

            with patch.object(SQLiteStore, "_migrate_13_to_14", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected B3 migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "13",
                )
                sql = check.execute(
                    "SELECT sql FROM sqlite_master WHERE type='table' AND name='working_items'"
                ).fetchone()[0]
                self.assertNotIn("'evicted'", sql)
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_item_add_audit'"
                ).fetchone())
                self.assertEqual(
                    check.execute("SELECT status FROM working_items WHERE item_id=?", (item_id,)).fetchone()[0],
                    "active",
                )
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(check.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                check.close()

    def test_schema13_to14_is_blocked_when_step_backup_fails(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _context_id, _item_id = self._create_schema13_database_with_working_memory_history(data_dir)
            with patch.object(
                SQLiteStore, "_create_migration_backup",
                side_effect=RuntimeError("schema 13 backup verification failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "schema 13 backup verification failed"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "13",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='working_item_add_audit'"
                ).fetchone())
            finally:
                check.close()

    def _create_schema14_database_with_association(self, data_dir):
        from unittest.mock import patch
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 14):
            runtime = NeuroCore(data_dir)
            first = runtime.memory.create("episodic", "B4 source memory", "test:migration")
            second = runtime.memory.create("semantic", "B4 target memory", "test:migration")
            link = runtime.memory.associate(
                first.memory_id, second.memory_id, "related_to",
                "Existing association before B4", "test:migration", strength=0.61,
            )
            runtime.close()
        return data_dir / "neurocore.sqlite3", link.link_id

    def test_schema14_to15_adds_zeroed_usage_summary_and_verified_checkpoint(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, link_id = self._create_schema14_database_with_association(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 15):
                store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "15",
                )
                link = next(item for item in store.memory_links() if item.link_id == link_id)
                self.assertEqual(link.confirmed_use_count, 0)
                self.assertIsNone(link.last_confirmed_use_at)
                self.assertEqual(link.strength, 0.61)
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM association_usage_events"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v14-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "14",
                )
                self.assertNotIn(
                    "confirmed_use_count",
                    {row[1] for row in backup.execute("PRAGMA table_info(memory_links)")},
                )
            finally:
                backup.close()

    def test_schema14_to15_failure_rolls_back_usage_schema(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, link_id = self._create_schema14_database_with_association(data_dir)
            original = SQLiteStore._migrate_14_to_15

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected B4 migration failure")

            with patch.object(SQLiteStore, "_migrate_14_to_15", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected B4 migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "14",
                )
                self.assertNotIn(
                    "confirmed_use_count", {row[1] for row in check.execute("PRAGMA table_info(memory_links)")}
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='association_usage_events'"
                ).fetchone())
                self.assertEqual(
                    check.execute("SELECT strength FROM memory_links WHERE link_id=?", (link_id,)).fetchone()[0],
                    0.61,
                )
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(check.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                check.close()

    def test_schema14_to15_is_blocked_when_step_backup_fails(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _link_id = self._create_schema14_database_with_association(data_dir)
            with patch.object(
                SQLiteStore, "_create_migration_backup",
                side_effect=RuntimeError("schema 14 backup verification failed"),
            ):
                with self.assertRaisesRegex(RuntimeError, "schema 14 backup verification failed"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "14",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='association_usage_events'"
                ).fetchone())
            finally:
                check.close()

    def test_database_from_newer_schema_is_rejected_without_modification(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.sqlite3"
            connection = sqlite3.connect(path)
            connection.execute("CREATE TABLE metadata(key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            connection.execute("INSERT INTO metadata(key,value) VALUES('schema_version','999')")
            connection.commit()
            connection.close()
            with self.assertRaisesRegex(RuntimeError, "более новой версией"):
                SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "999",
                )
                self.assertEqual(
                    check.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table' AND name='components'").fetchone()[0],
                    0,
                )
            finally:
                check.close()


    def _create_schema15_database(self, data_dir):
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 15):
            runtime = NeuroCore(data_dir)
            memory = runtime.memory.create("semantic", "Существующая память до миграции", "test:migration")
            runtime.close()
        return data_dir / "neurocore.sqlite3", memory.memory_id

    def test_schema15_to16_adds_dialogue_candidate_storage_and_verified_backup(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, memory_id = self._create_schema15_database(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 16):
                store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "16",
                )
                self.assertEqual(store.get_memory(memory_id).content, "Существующая память до миграции")
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM dialogue_memory_candidates"
                    ).fetchone()[0],
                    0,
                )
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v15-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(backup.execute("PRAGMA foreign_key_check").fetchall(), [])
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "15",
                )
                self.assertIsNone(backup.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dialogue_memory_candidates'"
                ).fetchone())
            finally:
                backup.close()

    def test_schema15_to16_failure_rolls_back_candidate_table_and_version(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _memory_id = self._create_schema15_database(data_dir)
            original = SQLiteStore._migrate_15_to_16

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected dialogue candidate migration failure")

            with patch.object(SQLiteStore, "_migrate_15_to_16", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected dialogue candidate migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "15",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='dialogue_memory_candidates'"
                ).fetchone())
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(check.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                check.close()


    def _create_schema16_database(self, data_dir):
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 16):
            runtime = NeuroCore(data_dir)
            memory = runtime.memory.create("semantic", "Память до миграции истории", "test:migration")
            runtime.close()
        return data_dir / "neurocore.sqlite3", memory.memory_id

    def test_schema16_to17_adds_persistent_conversation_storage_and_verified_backup(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, memory_id = self._create_schema16_database(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 17):
                store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "17",
                )
                self.assertEqual(store.get_memory(memory_id).content, "Память до миграции истории")
                self.assertEqual(store._connection.execute(
                    "SELECT COUNT(*) FROM conversation_messages"
                ).fetchone()[0], 0)
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v16-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "16")
                self.assertIsNone(backup.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_messages'"
                ).fetchone())
                self.assertEqual(backup.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                backup.close()

    def test_schema16_to17_failure_rolls_back_history_table_and_version(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _memory_id = self._create_schema16_database(data_dir)
            original = SQLiteStore._migrate_16_to_17

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected conversation history migration failure")

            with patch.object(SQLiteStore, "_migrate_16_to_17", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected conversation history migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "16")
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='conversation_messages'"
                ).fetchone())
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                check.close()


    def _create_schema17_database(self, data_dir):
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 17):
            runtime = NeuroCore(data_dir)
            memory = runtime.memory.create("semantic", "Память до миграции исполнительного контура", "test:migration")
            runtime.close()
        return data_dir / "neurocore.sqlite3", memory.memory_id

    def test_schema17_to18_adds_execution_ledger_and_verified_backup(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, memory_id = self._create_schema17_database(data_dir)
            with patch.object(SQLiteStore, "SCHEMA_VERSION", 18):
                store = SQLiteStore(path)
            try:
                self.assertEqual(store._connection.execute(
                    "SELECT value FROM metadata WHERE key='schema_version'"
                ).fetchone()[0], "18")
                self.assertEqual(store.get_memory(memory_id).content, "Память до миграции исполнительного контура")
                self.assertEqual(store._connection.execute("SELECT COUNT(*) FROM execution_plans").fetchone()[0], 0)
                self.assertEqual(store._connection.execute("SELECT COUNT(*) FROM execution_plan_steps").fetchone()[0], 0)
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v17-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "17")
                self.assertIsNone(backup.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_plans'"
                ).fetchone())
            finally:
                backup.close()

    def test_schema17_to18_failure_rolls_back_execution_ledger(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path, _memory_id = self._create_schema17_database(data_dir)
            original = SQLiteStore._migrate_17_to_18

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected execution ledger migration failure")

            with patch.object(SQLiteStore, "_migrate_17_to_18", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected execution ledger migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0], "17")
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='execution_plans'"
                ).fetchone())
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                check.close()

    def _create_schema18_database(self, data_dir):
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 18):
            runtime = NeuroCore(data_dir)
            runtime.close()
        return data_dir / "neurocore.sqlite3"

    def test_schema18_to19_adds_persistent_agent_permissions_and_verified_backup(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path = self._create_schema18_database(data_dir)
            store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "19",
                )
                self.assertEqual(
                    store._connection.execute("SELECT COUNT(*) FROM agent_action_permissions").fetchone()[0],
                    0,
                )
                self.assertEqual(store._connection.execute("PRAGMA integrity_check").fetchone()[0], "ok")
                self.assertEqual(store._connection.execute("PRAGMA foreign_key_check").fetchall(), [])
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-v18-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(
                    backup.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "18",
                )
                self.assertIsNone(backup.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_action_permissions'"
                ).fetchone())
            finally:
                backup.close()

    def test_schema18_to19_failure_rolls_back_agent_permissions_table_and_version(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            path = self._create_schema18_database(data_dir)
            original = SQLiteStore._migrate_18_to_19

            def fail_after_schema_change(store):
                original(store)
                raise RuntimeError("injected agent permissions migration failure")

            with patch.object(SQLiteStore, "_migrate_18_to_19", fail_after_schema_change):
                with self.assertRaisesRegex(RuntimeError, "injected agent permissions migration failure"):
                    SQLiteStore(path)
            check = sqlite3.connect(path)
            try:
                self.assertEqual(
                    check.execute("SELECT value FROM metadata WHERE key='schema_version'").fetchone()[0],
                    "18",
                )
                self.assertIsNone(check.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' AND name='agent_action_permissions'"
                ).fetchone())
                self.assertEqual(check.execute("PRAGMA integrity_check").fetchone()[0], "ok")
            finally:
                check.close()


if __name__ == "__main__":
    unittest.main()
