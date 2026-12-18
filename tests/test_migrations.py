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


class MigrationTests(unittest.TestCase):
    def _make_realistic_v7_database(self, data_dir):
        runtime = NeuroCore(data_dir)
        memory = runtime.memory.create("semantic", "Сохраняемая запись", "test")
        context = runtime.working_memory.create_context("Старый контекст", "test")
        item = runtime.working_memory.add_text(context.context_id, "Старый рабочий элемент", "test")
        runtime.close()

        path = data_dir / "neurocore.sqlite3"
        connection = sqlite3.connect(path)
        try:
            connection.execute("PRAGMA foreign_keys=OFF")
            connection.execute("DROP INDEX IF EXISTS idx_working_contexts_task")
            connection.execute("ALTER TABLE working_contexts DROP COLUMN task_id")
            connection.execute("DROP TABLE task_interruptions")
            connection.execute("DROP TABLE tasks")
            connection.execute("DROP TABLE schema_migrations")
            _downgrade_route_table_to_v9(connection)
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
                    "10",
                )
                self.assertEqual(store.get_memory(memory_id).content, "Сохраняемая запись")
                self.assertEqual(store.get_working_context(context_id)["name"], "Старый контекст")
                self.assertEqual(store.get_working_item(item_id)["content"], "Старый рабочий элемент")
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version IN (8,9,10)"
                    ).fetchone()[0],
                    3,
                )
                self.assertIn("task_id", {
                    row[1] for row in store._connection.execute("PRAGMA table_info(working_contexts)")
                })
            finally:
                store.close()

            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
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

            # Reopening an already upgraded database is idempotent and does not
            # create another pre-migration backup.
            reopened = SQLiteStore(path)
            reopened.close()
            self.assertEqual(len(list(data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"))), 1)

    def test_failed_migration_rolls_back_schema_and_version(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            runtime = NeuroCore(data_dir)
            runtime.close()
            path = data_dir / "neurocore.sqlite3"
            connection = sqlite3.connect(path)
            try:
                _downgrade_route_table_to_v9(connection)
                connection.execute("DELETE FROM schema_migrations WHERE version=10")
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


if __name__ == "__main__":
    unittest.main()
