import unittest
from tempfile import TemporaryDirectory
from pathlib import Path

from neurocore.cognition.feedback import FeedbackService


class FeedbackServiceTests(unittest.TestCase):
    def test_feedback_persists_and_calibrates_bounded_salience(self):
        with TemporaryDirectory() as temp:
            service = FeedbackService(Path(temp))
            service.record("message-1", "important")
            service.record("message-2", "important")
            self.assertGreater(service.calibration_offset(), 0)
            self.assertLessEqual(service.calibration_offset(), 0.15)
            restored = FeedbackService(Path(temp))
            self.assertEqual(restored.summary()["important"], 2)
            self.assertEqual(restored.for_message("message-1")[0]["rating"], "important")

    def test_not_important_feedback_reduces_calibration(self):
        with TemporaryDirectory() as temp:
            service = FeedbackService(Path(temp))
            service.record("message-1", "not_important")
            self.assertLess(service.calibration_offset(), 0)

    def test_rejects_unknown_rating(self):
        with TemporaryDirectory() as temp:
            service = FeedbackService(Path(temp))
            with self.assertRaises(ValueError):
                service.record("message-1", "maybe")


if __name__ == "__main__":
    unittest.main()
