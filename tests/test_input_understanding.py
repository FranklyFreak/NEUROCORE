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

    def test_explicit_self_description_extracts_structured_claim(self):
        result = self.service.understand("Меня зовут Валера.", "message-8")
        self.assertEqual(len(result.claims), 1)
        claim = result.claims[0]
        self.assertEqual((claim.subject, claim.predicate, claim.object), ("user", "name", "Валера"))
        self.assertEqual(claim.claim_type, "semantic")
        self.assertEqual(claim.evidence_quote, "Меня зовут Валера.")

    def test_question_hypothesis_negation_and_quote_never_create_claims(self):
        for text in (
            "Меня зовут Валера?",
            "Думаю, меня зовут Валера",
            "Меня зовут не Валера",
            "Он сказал: «Меня зовут Валера»",
        ):
            with self.subTest(text=text):
                self.assertEqual(self.service.understand(text, "safe-check").claims, ())

    def test_temporal_event_claim_keeps_event_marker_and_verbatim_evidence(self):
        result = self.service.understand("Вчера мы запустили Хронику.", "message-9")
        self.assertEqual(len(result.claims), 1)
        claim = result.claims[0]
        self.assertEqual(claim.claim_type, "episodic")
        self.assertEqual(claim.temporal_marker, "вчера")
        self.assertEqual(claim.evidence_quote, "Вчера мы запустили Хронику.")

    def test_invalid_input_is_rejected(self):
        with self.assertRaises(ValueError):
            self.service.understand(" ", "message-7")
        with self.assertRaises(ValueError):
            self.service.understand("Сообщение", "")


    def test_explicit_correction_is_extracted_as_current_claim(self):
        result = self.service.understand("Нет, меня зовут Валера.", "message-correction")
        self.assertIn("correction", result.categories)
        self.assertFalse(result.contains_negation)
        self.assertEqual(len(result.claims), 1)
        claim = result.claims[0]
        self.assertTrue(claim.correction_intent)
        self.assertEqual(claim.temporal_relation, "unspecified")
        self.assertEqual(claim.object, "Валера")

    def test_temporal_change_is_distinguished_from_past_history(self):
        current = self.service.understand("Теперь я живу в Риге.", "message-current")
        past = self.service.understand("Раньше я жил в Таллине.", "message-past")
        self.assertEqual(current.claims[0].temporal_relation, "current")
        self.assertEqual(past.claims[0].temporal_relation, "past")


    def test_explicit_positive_and_negative_preferences_are_typed_claims(self):
        positive = self.service.understand("Я люблю кофе.", "preference-positive")
        negative = self.service.understand("Я не люблю кофе.", "preference-negative")
        self.assertEqual(positive.claims[0].predicate, "likes")
        self.assertEqual(positive.claims[0].polarity, "positive")
        self.assertEqual(negative.claims[0].predicate, "likes")
        self.assertEqual(negative.claims[0].polarity, "negative")
        self.assertTrue(negative.contains_negation)

    def test_unmatched_negated_statement_is_not_promoted_to_a_claim(self):
        result = self.service.understand("Я не живу в Риге.", "negative-unmatched")
        self.assertTrue(result.contains_negation)
        self.assertEqual(result.claims, ())

if __name__ == "__main__":
    unittest.main()
