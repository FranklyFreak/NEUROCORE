"""Appraisal is an explainable attention signal, not memory promotion."""
import unittest

from neurocore.cognition.appraisal import AppraisalService
from neurocore.cognition.understanding import InputUnderstandingService


class AppraisalServiceTests(unittest.TestCase):
    def setUp(self):
        self.understanding = InputUnderstandingService()
        self.appraisal = AppraisalService()

    def evaluate(self, text):
        parsed = self.understanding.understand(text, "message:test")
        return self.appraisal.evaluate(text, parsed)

    def test_emotional_and_episodic_language_increases_salience(self):
        result = self.evaluate("Помню, как мы впервые запустили Эльму. Я горжусь этим.")
        self.assertGreater(result.salience, 0.25)
        self.assertIn("episodic_memory", result.labels)
        self.assertIn("emotion", result.labels)
        self.assertTrue(result.reasons)

    def test_explicit_feedback_calibration_is_bounded_and_applied(self):
        understanding = self.understanding.understand("Это важное событие.", "message-feedback")
        baseline = self.appraisal.evaluate("Это важное событие.", understanding)
        calibrated = self.appraisal.evaluate(
            "Это важное событие.", understanding, calibration_offset=0.15,
        )
        self.assertAlmostEqual(calibrated.salience - baseline.salience, 0.15)
        self.assertIn("user_feedback_calibration", calibrated.reasons)
        capped = self.appraisal.evaluate("Текст", understanding, calibration_offset=1.0)
        self.assertLessEqual(capped.salience, 0.95)
        self.assertIn("user_feedback_calibration", capped.reasons)

    def test_question_and_hypothesis_are_not_promoted_to_facts(self):
        question = self.evaluate("Нужно ли это сохранить?")
        hypothesis = self.evaluate("Полагаю, это очень важное событие.")
        self.assertLess(question.salience, 0.1)
        self.assertIn("question", question.labels)
        self.assertLess(hypothesis.salience, 0.1)
        self.assertIn("hypothesis", hypothesis.labels)
        self.assertEqual(question.policy, "heuristic_attention_signal_not_verified_importance")

    def test_result_is_bounded_and_deterministic(self):
        text = "Мне нравится этот проект, и я хочу продолжать работу."
        first = self.evaluate(text)
        second = self.evaluate(text)
        self.assertEqual(first, second)
        self.assertGreaterEqual(first.salience, 0.0)
        self.assertLessEqual(first.salience, 0.95)
        self.assertGreaterEqual(first.confidence, 0.0)
        self.assertLessEqual(first.confidence, 1.0)

    def test_empty_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.appraisal.evaluate(" ", None)


if __name__ == "__main__":
    unittest.main()
