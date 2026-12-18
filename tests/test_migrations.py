"""SQLite schema migration and data-preservation tests."""
import sqlite3
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from neurocore.storage.sqlite_store import SQLiteStore
from neurocore.core.runtime import NeuroCore


class MigrationTests(unittest.TestCase):
    def test_legacy_database_is_backed_up_and_migrated_to_v9(self):
        with TemporaryDirectory() as temp:
            data_dir = Path(temp)
            runtime = NeuroCore(data_dir)
            memory = runtime.memory.create("semantic", "Сохраняемая запись", "test")
            runtime.close()

            path = data_dir / "neurocore.sqlite3"
            legacy = sqlite3.connect(path)
            legacy.execute("UPDATE metadata SET value='7' WHERE key='schema_version'")
            legacy.commit()
            legacy.close()

            store = SQLiteStore(path)
            try:
                self.assertEqual(
                    store._connection.execute(
                        "SELECT value FROM metadata WHERE key='schema_version'"
                    ).fetchone()[0],
                    "9",
                )
                self.assertEqual(store.get_memory(memory.memory_id).content, "Сохраняемая запись")
                self.assertEqual(
                    store._connection.execute(
                        "SELECT COUNT(*) FROM schema_migrations WHERE version IN (8,9)"
                    ).fetchone()[0],
                    2,
                )
            finally:
                store.close()
            backups = list(data_dir.glob("neurocore.sqlite3.pre-migration-*.bak"))
            self.assertEqual(len(backups), 1)
            backup = sqlite3.connect(backups[0])
            try:
                self.assertEqual(
                    backup.execute("SELECT content FROM memories WHERE memory_id=?", (memory.memory_id,)).fetchone()[0],
                    "Сохраняемая запись",
                )
            finally:
                backup.close()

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
