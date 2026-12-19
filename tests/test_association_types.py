"""Typed memory association contracts and reclassification safety tests."""
from pathlib import Path
from tempfile import TemporaryDirectory
from uuid import uuid4
import sqlite3
import unittest

from neurocore.core.runtime import NeuroCore
from neurocore.memory.errors import (
    AssociationDuplicateError, IdempotencyConflictError, StaleAssociationError,
)


class TypedAssociationTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))
        self.first = self.runtime.memory.create("episodic", "Событие А", "test:first")
        self.second = self.runtime.memory.create("semantic", "Факт Б", "test:second")

    def tearDown(self):
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_symmetric_reverse_pairs_are_rejected_with_existing_link_id(self):
        for kind in ("related_to", "contradicts"):
            with self.subTest(kind=kind):
                link = self.runtime.memory.associate(
                    self.first.memory_id, self.second.memory_id, kind,
                    "Явное основание", "test:user",
                )
                with self.assertRaises(AssociationDuplicateError) as caught:
                    self.runtime.memory.associate(
                        self.second.memory_id, self.first.memory_id, kind,
                        "Обратная запись той же симметричной пары", "test:user",
                    )
                self.assertEqual(caught.exception.existing_link_id, link.link_id)
                self.assertEqual(
                    len([item for item in self.runtime.memory.links()
                         if item.relation_kind == kind]), 1,
                )

    def test_reverse_pairs_are_allowed_for_every_asymmetric_kind(self):
        for kind in ("supports", "causes", "precedes", "derived_from"):
            with self.subTest(kind=kind):
                forward = self.runtime.memory.associate(
                    self.first.memory_id, self.second.memory_id, kind,
                    "A к B", "test:user",
                )
                reverse = self.runtime.memory.associate(
                    self.second.memory_id, self.first.memory_id, kind,
                    "B к A — отдельное утверждение", "test:user",
                )
                self.assertNotEqual(forward.link_id, reverse.link_id)
                self.assertEqual((forward.source_id, forward.target_id),
                                 (self.first.memory_id, self.second.memory_id))
                self.assertEqual((reverse.source_id, reverse.target_id),
                                 (self.second.memory_id, self.first.memory_id))

    def test_typed_associations_survive_runtime_restart(self):
        link = self.runtime.memory.associate(
            self.first.memory_id, self.second.memory_id, "supports",
            "Persistent explicit association", "test:user",
        )
        data_dir = Path(self.temp_dir.name)
        self.runtime.close()
        self.runtime = NeuroCore(data_dir)
        restored = next(item for item in self.runtime.memory.links() if item.link_id == link.link_id)
        self.assertEqual(restored.relation_kind, "supports")
        self.assertEqual(restored.relation_type, "supports")
        self.assertEqual(restored.source_id, self.first.memory_id)
        self.assertEqual(restored.target_id, self.second.memory_id)

    def test_association_can_reference_archived_but_existing_memory(self):
        self.runtime.memory.archive(self.first.memory_id)
        link = self.runtime.memory.associate(
            self.first.memory_id, self.second.memory_id, "supports",
            "Архивная запись остаётся существующим источником", "test:user",
        )
        self.assertEqual(link.source_id, self.first.memory_id)
        self.assertEqual(link.relation_kind, "supports")

    def test_new_api_rejects_legacy_and_unknown_values(self):
        for kind in ("legacy_custom", "mentions", "", None):
            with self.subTest(kind=kind):
                with self.assertRaises(ValueError):
                    self.runtime.memory.associate(
                        self.first.memory_id, self.second.memory_id, kind,
                        "Основание", "test:user",
                    )

    def test_sql_trigger_blocks_legacy_insert_and_typed_to_legacy(self):
        link = self.runtime.memory.associate(
            self.first.memory_id, self.second.memory_id, "supports",
            "Основание", "test:user",
        )
        with self.assertRaises(sqlite3.IntegrityError):
            self.runtime.store._connection.execute(
                """INSERT INTO memory_links(
                    link_id,source_id,target_id,relation_type,relation_kind,rationale,
                    created_at,source,strength
                ) VALUES(?,?,?,?,?,?,?,?,?)""",
                (str(uuid4()), self.first.memory_id, self.second.memory_id,
                 "legacy_custom", "legacy_custom", "raw SQL", "2026-12-19T00:00:00+00:00",
                 "test:sql", 1.0),
            )
        with self.assertRaises(sqlite3.IntegrityError):
            self.runtime.store._connection.execute(
                "UPDATE memory_links SET relation_kind='legacy_custom' WHERE link_id=?",
                (link.link_id,),
            )

    def test_reclassification_is_atomic_audited_and_idempotent(self):
        self.runtime.close()
        legacy_dir = Path(self.temp_dir.name) / "legacy-db"
        from unittest.mock import patch
        from neurocore.storage.sqlite_store import SQLiteStore
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 10):
            old_runtime = NeuroCore(legacy_dir)
            first = old_runtime.memory.create("episodic", "Legacy A", "legacy:test")
            second = old_runtime.memory.create("semantic", "Legacy B", "legacy:test")
            old_runtime.store._connection.execute(
                """INSERT INTO memory_links(
                    link_id,source_id,target_id,relation_type,rationale,created_at,source,strength
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (str(uuid4()), first.memory_id, second.memory_id,
                 "Raw Legacy / Keep Exactly", "Initial rationale",
                 "2026-12-19T00:00:00+00:00", "legacy:source", 0.37),
            )
            link_id = old_runtime.store._connection.execute(
                "SELECT link_id FROM memory_links"
            ).fetchone()[0]
            old_runtime.store._connection.commit()
            old_runtime.close()
        self.runtime = NeuroCore(legacy_dir)
        legacy = next(item for item in self.runtime.memory.links() if item.link_id == link_id)
        self.assertEqual(legacy.relation_kind, "legacy_custom")
        self.assertEqual(legacy.relation_type, "Raw Legacy / Keep Exactly")

        operation_id = str(uuid4())
        updated = self.runtime.memory.reclassify_association(
            link_id, "supports", "legacy_custom", "Direction checked",
            "user:review", operation_id, True,
        )
        self.assertEqual(updated.relation_kind, "supports")
        self.assertEqual(updated.relation_type, "Raw Legacy / Keep Exactly")
        self.assertEqual(updated.strength, 0.37)
        events_after_apply = self.runtime.store._connection.execute(
            "SELECT COUNT(*) FROM events WHERE event_type='memory.association_reclassified'"
        ).fetchone()[0]
        self.assertEqual(events_after_apply, 1)
        replay = self.runtime.memory.reclassify_association(
            link_id, "supports", "legacy_custom", "Direction checked",
            "user:review", operation_id, True,
        )
        self.assertEqual(replay.relation_kind, "supports")
        self.assertEqual(
            self.runtime.store._connection.execute(
                "SELECT COUNT(*) FROM events WHERE event_type='memory.association_reclassified'"
            ).fetchone()[0],
            events_after_apply,
        )
        self.assertEqual(len(self.runtime.memory.association_audit(link_id)), 1)
        with self.assertRaises(IdempotencyConflictError):
            self.runtime.memory.reclassify_association(
                link_id, "supports", "legacy_custom", "Different rationale",
                "user:review", operation_id, True,
            )

    def test_reclassification_requires_direction_confirmation_and_expected_kind(self):
        self.runtime.close()
        legacy_dir = Path(self.temp_dir.name) / "legacy-db-stale"
        from unittest.mock import patch
        from neurocore.storage.sqlite_store import SQLiteStore
        with patch.object(SQLiteStore, "SCHEMA_VERSION", 10):
            old_runtime = NeuroCore(legacy_dir)
            first = old_runtime.memory.create("episodic", "Legacy A", "legacy:test")
            second = old_runtime.memory.create("semantic", "Legacy B", "legacy:test")
            old_runtime.store._connection.execute(
                """INSERT INTO memory_links(
                    link_id,source_id,target_id,relation_type,rationale,created_at,source,strength
                ) VALUES(?,?,?,?,?,?,?,?)""",
                (str(uuid4()), first.memory_id, second.memory_id,
                 "legacy", "Initial", "2026-12-19T00:00:00+00:00", "legacy", 1.0),
            )
            link_id = old_runtime.store._connection.execute(
                "SELECT link_id FROM memory_links"
            ).fetchone()[0]
            old_runtime.store._connection.commit()
            old_runtime.close()
        self.runtime = NeuroCore(legacy_dir)
        with self.assertRaises(ValueError):
            self.runtime.memory.reclassify_association(
                link_id, "causes", "legacy_custom", "No direction confirmation",
                "user", str(uuid4()), False,
            )
        with self.assertRaises(StaleAssociationError):
            self.runtime.memory.reclassify_association(
                link_id, "causes", "supports", "Stale expectation",
                "user", str(uuid4()), True,
            )
        self.assertEqual(self.runtime.memory.association_audit(link_id), [])


if __name__ == "__main__":
    unittest.main()
