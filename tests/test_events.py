"""Event dispatch isolation tests."""
import unittest
from neurocore.core.events import EventBus, SystemEvent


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


if __name__ == "__main__":
    unittest.main()
