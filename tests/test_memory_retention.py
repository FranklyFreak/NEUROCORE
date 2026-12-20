import unittest
from datetime import datetime, timedelta, timezone
from types import SimpleNamespace
from unittest.mock import Mock

from neurocore.memory.retention import MemoryRetentionService


class MemoryRetentionServiceTests(unittest.TestCase):
    def setUp(self):
        old = (datetime.now(timezone.utc) - timedelta(days=60)).isoformat()
        self.low = SimpleNamespace(
            memory_id="low", memory_type="semantic", created_at=old,
            metadata={"importance_score": 0.1}, tags=(), content="old low priority",
        )
        self.protected = SimpleNamespace(
            memory_id="protected", memory_type="episodic", created_at=old,
            metadata={"importance_score": 0.1}, tags=("user_confirmed",), content="confirmed fact",
        )
        self.unknown = SimpleNamespace(
            memory_id="unknown", memory_type="semantic", created_at=old,
            metadata={}, tags=(), content="no score",
        )
        self.runtime = SimpleNamespace(
            store=SimpleNamespace(list_memories_page=lambda after_memory_id=None, limit=500: [
                item for item in (self.low, self.protected, self.unknown)
                if after_memory_id is None or item.memory_id > after_memory_id
            ][:limit])
        )
        self.runtime.emit = Mock()
        self.memory = Mock()
        self.service = MemoryRetentionService(self.memory, self.runtime)

    def test_preview_selects_only_old_low_scored_unprotected_records(self):
        result = self.service.preview(older_than_days=30, importance_below=0.25)
        self.assertEqual([item["memory_id"] for item in result["candidates"]], ["low"])

    def test_archive_requires_currently_eligible_ids_and_is_explicit(self):
        result = self.service.archive_candidates(["low"])
        self.assertEqual(result["status"], "archived")
        self.memory.archive.assert_called_once_with("low", actor="user:desktop_interface")
        with self.assertRaises(ValueError):
            self.service.archive_candidates(["protected"])


if __name__ == "__main__":
    unittest.main()
