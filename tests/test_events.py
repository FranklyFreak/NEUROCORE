"""Event dispatch isolation tests."""
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from neurocore.core.events import EventBus, SystemEvent
from neurocore.storage.sqlite_store import SQLiteStore


class EventBusTests(unittest.TestCase):
    def test_one_failing_handler_does_not_block_later_handlers(self):
        bus = EventBus()
        called = []
        def failing(event):
            called.append("first")
            raise ValueError("subscriber failed")
        def succeeding(event):
            called.append("second")
        bus.subscribe(failing)
        bus.subscribe(succeeding)
        event = SystemEvent.create("test.event", "test", "test")
        failures = bus.publish(event)
        self.assertEqual(called, ["first", "second"])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0].event_id, event.event_id)
        self.assertEqual(failures[0].exception_type, "ValueError")
        self.assertEqual(failures[0].message, "subscriber failed")

    def test_publish_returns_empty_failures_when_all_handlers_succeed(self):
        bus = EventBus()
        received = []
        bus.subscribe(received.append)
        event = SystemEvent.create("test.event", "test", "test")
        self.assertEqual(bus.publish(event), ())
        self.assertEqual(received, [event])

    def test_event_log_stats_report_growth_without_deleting_events(self):
        with TemporaryDirectory() as temp:
            path = Path(temp) / "neurocore.sqlite3"
            store = SQLiteStore(path)
            try:
                first = SystemEvent.create("test.first", "test", "first")
                second = SystemEvent.create("test.second", "test", "second")
                store.save_event(first)
                store.save_event(second)
                stats = store.event_log_stats()
                self.assertEqual(stats["event_count"], 2)
                self.assertEqual(stats["oldest_event"], min(first.occurred_at, second.occurred_at))
                self.assertEqual(stats["newest_event"], max(first.occurred_at, second.occurred_at))
                self.assertGreater(stats["database_bytes"], 0)
                self.assertEqual(len(store.recent_events(10)), 2)
            finally:
                store.close()


if __name__ == "__main__":
    unittest.main()
