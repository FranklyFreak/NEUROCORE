"""Tests for conservative dialogue cue extraction."""
import unittest

from neurocore.cognition.understanding import InputUnderstandingService


class InputUnderstandingServiceTests(unittest.TestCase):
    def setUp(self):
        self.service = InputUnderstandingService()

    def test_question_is_not_asserted_as_fact(self):
        result = self.service.understand("Меня зовут Валера?", "message-1")
        self.assertIn("question", result.categories)
        self.assertNotIn("fact_assertion", result.categories)
        self.assertTrue(result.contains_question)

    def test_explicit_self_fact_gets_fact_cue(self):
        result = self.service.understand("Меня зовут Валера.", "message-2")
        self.assertIn("fact_assertion", result.categories)
        self.assertEqual(result.policy, "heuristic_cues_not_verified_facts")

    def test_past_event_and_time_marker_are_detected(self):
        result = self.service.understand("Вчера мы впервые запустили Хронику.", "message-3")
        self.assertIn("episodic_memory", result.categories)
        self.assertIn("вчера", result.temporal_markers)

    def test_correction_and_negation_are_detected(self):
        result = self.service.understand("Нет, это не так. Я имел в виду другое.", "message-4")
        self.assertIn("correction", result.categories)
        self.assertTrue(result.contains_negation)

    def test_multiple_signals_are_preserved(self):
        result = self.service.understand("Я думаю, что вчера было здорово!?", "message-5")
        self.assertIn("hypothesis_or_opinion", result.categories)
        self.assertIn("episodic_memory", result.categories)
        self.assertIn("question", result.categories)
        self.assertLess(result.confidence, 0.72)

    def test_ambiguous_message_is_not_forced_into_fact(self):
        result = self.service.understand("Хроника.", "message-6")
        self.assertEqual(result.categories, ("ambiguous_or_unclassified",))
        self.assertNotIn("fact_assertion", result.categories)

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.understand(" ", "message-7")
        with self.assertRaises(ValueError):
            self.service.understand("Сообщение", "")


if __name__ == "__main__":
    unittest.main()
