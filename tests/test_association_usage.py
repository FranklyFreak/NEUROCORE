"""Association usage is explicit, idempotent evidence—not inferred activity."""
from pathlib import Path
from tempfile import TemporaryDirectory
import sqlite3
import unittest
from uuid import uuid4

from neurocore.core.runtime import NeuroCore
from neurocore.memory.errors import AssociationUsageIdempotencyConflictError


class AssociationUsageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.data_dir = Path(self.temp_dir.name)
        self.runtime = NeuroCore(self.data_dir)
        self.first = self.runtime.memory.create("episodic", "Первое воспоминание", "test:user")
        self.second = self.runtime.memory.create("semantic", "Второе воспоминание", "test:user")
        self.link = self.runtime.memory.associate(
            self.first.memory_id, self.second.memory_id,
            "related_to", "Проверяем явную ассоциацию", "test:user", strength=0.73,
        )

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_new_association_starts_without_usage_evidence(self):
        link = self.runtime.memory.links(self.first.memory_id)[0]
        self.assertEqual(link.confirmed_use_count, 0)
        self.assertIsNone(link.last_confirmed_use_at)
        self.assertEqual(link.strength, 0.73)
        self.assertEqual(self.runtime.memory.association_usage(link.link_id), [])

    def test_explicit_confirmation_updates_count_and_append_only_ledger(self):
        operation_id = str(uuid4())
        updated = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Подтвердил реальное применение связи", operation_id,
        )
        self.assertEqual(updated.confirmed_use_count, 1)
        self.assertIsNotNone(updated.last_confirmed_use_at)
        self.assertEqual(updated.strength, 0.73)
        events = self.runtime.memory.association_usage(self.link.link_id)
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["operation_id"], operation_id)
        self.assertEqual(events[0]["action"], "user_confirmed")
        self.assertEqual(events[0]["actor"], "user:desktop")
        self.assertEqual(events[0]["rationale"], "Подтвердил реальное применение связи")

    def test_two_independent_confirmations_increment_twice(self):
        first = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Первое подтверждение", str(uuid4()),
        )
        second = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Второе подтверждение", str(uuid4()),
        )
        self.assertEqual(first.confirmed_use_count, 1)
        self.assertEqual(second.confirmed_use_count, 2)
        self.assertEqual(len(self.runtime.memory.association_usage(self.link.link_id)), 2)
        self.assertEqual(second.strength, 0.73)

    def test_same_operation_id_replays_without_duplicate_event_or_count(self):
        operation_id = str(uuid4())
        first = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Один логический факт", operation_id,
        )
        replay = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Один логический факт", operation_id,
        )
        self.assertEqual(first.confirmed_use_count, 1)
        self.assertEqual(replay.confirmed_use_count, 1)
        self.assertEqual(len(self.runtime.memory.association_usage(self.link.link_id)), 1)
        matching_events = [
            event for event in self.runtime.store.recent_events(100)
            if event["event_type"] == "memory.association_usage_confirmed"
            and event["data"].get("operation_id") == operation_id
        ]
        self.assertEqual(len(matching_events), 1)

    def test_same_operation_id_with_different_payload_is_rejected(self):
        operation_id = str(uuid4())
        self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Первое основание", operation_id,
        )
        with self.assertRaises(AssociationUsageIdempotencyConflictError):
            self.runtime.memory.confirm_association_use(
                self.link.link_id, "user:desktop", "Другое основание", operation_id,
            )
        self.assertEqual(len(self.runtime.memory.association_usage(self.link.link_id)), 1)
        self.assertEqual(self.runtime.memory.links(self.first.memory_id)[0].confirmed_use_count, 1)

    def test_read_and_search_operations_do_not_count_as_usage(self):
        self.runtime.memory.get(self.first.memory_id)
        self.runtime.memory.list()
        self.runtime.memory.search("воспоминание")
        self.runtime.memory.links(self.first.memory_id)
        self.runtime.memory.association_audit(self.link.link_id)
        self.runtime.memory.association_usage(self.link.link_id)
        self.runtime.memory_graph.snapshot()
        context = self.runtime.working_memory.create_context("Reference-only context", "test:read")
        self.runtime.working_memory.add_memory_reference(context.context_id, self.first.memory_id)
        self.assertEqual(self.runtime.memory.links(self.first.memory_id)[0].confirmed_use_count, 0)
        self.assertEqual(self.runtime.memory.association_usage(self.link.link_id), [])

    def test_reclassification_preserves_usage_summary_and_ledger(self):
        used = self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Связь реально применена", str(uuid4()),
        )
        self.runtime.memory.reclassify_association(
            link_id=self.link.link_id,
            relation_kind="supports",
            expected_relation_kind="related_to",
            rationale="Уточнение семантики",
            source="user:desktop",
            operation_id=str(uuid4()),
            direction_confirmed=True,
        )
        updated = self.runtime.memory.links(self.first.memory_id)[0]
        self.assertEqual(updated.relation_kind, "supports")
        self.assertEqual(updated.confirmed_use_count, 1)
        self.assertEqual(updated.last_confirmed_use_at, used.last_confirmed_use_at)
        self.assertEqual(len(self.runtime.memory.association_usage(self.link.link_id)), 1)

    def test_ledger_insert_failure_rolls_back_summary_counter(self):
        self.runtime.store._connection.execute(
            """CREATE TRIGGER test_fail_usage_insert BEFORE INSERT ON association_usage_events
               BEGIN SELECT RAISE(ABORT, 'injected usage ledger failure'); END"""
        )
        self.runtime.store._connection.commit()
        with self.assertRaisesRegex(sqlite3.IntegrityError, "injected usage ledger failure"):
            self.runtime.memory.confirm_association_use(
                self.link.link_id, "user:desktop", "Must roll back", str(uuid4()),
            )
        self.assertEqual(self.runtime.memory.links(self.first.memory_id)[0].confirmed_use_count, 0)
        self.assertEqual(self.runtime.memory.association_usage(self.link.link_id), [])

    def test_unknown_link_and_invalid_provenance_are_rejected(self):
        with self.assertRaises(KeyError):
            self.runtime.memory.confirm_association_use(
                "missing-link", "user:desktop", "Unknown link", str(uuid4()),
            )
        with self.assertRaisesRegex(ValueError, "Actor and rationale"):
            self.runtime.memory.confirm_association_use(
                self.link.link_id, "", "No actor", str(uuid4()),
            )
        with self.assertRaisesRegex(ValueError, "operation_id must be a UUID"):
            self.runtime.memory.confirm_association_use(
                self.link.link_id, "user:desktop", "Bad ID", "not-a-uuid",
            )
        self.assertEqual(self.runtime.memory.links(self.first.memory_id)[0].confirmed_use_count, 0)

    def test_usage_summary_survives_runtime_restart(self):
        operation_id = str(uuid4())
        self.runtime.memory.confirm_association_use(
            self.link.link_id, "user:desktop", "Persistent confirmation", operation_id,
        )
        self.runtime.close()
        self.runtime = NeuroCore(self.data_dir)
        link = next(item for item in self.runtime.memory.links() if item.link_id == self.link.link_id)
        self.assertEqual(link.confirmed_use_count, 1)
        self.assertEqual(len(self.runtime.memory.association_usage(self.link.link_id)), 1)


if __name__ == "__main__":
    unittest.main()
