"""Tests for source-grounded Chronicle claim extraction."""
from __future__ import annotations

import json
import unittest
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory

from neurocore.core.runtime import NeuroCore
from neurocore.llm.contracts import LLMRequest, LLMResponse, ProviderHealth


class ExtractionProvider:
    NAME = "claim-extraction-test"

    def __init__(self, payload):
        self.payload = payload
        self.requests = []

    def generate(self, request: LLMRequest) -> LLMResponse:
        self.requests.append(request)
        return LLMResponse(
            request.request_id, json.dumps(self.payload, ensure_ascii=False),
            self.NAME, "test-model", datetime.now(timezone.utc).isoformat(), 10, 4,
        )

    def generate_stream(self, request: LLMRequest, on_delta=None) -> LLMResponse:
        response = self.generate(request)
        if on_delta:
            on_delta(response.text)
        return response

    def health(self):
        return ProviderHealth(True, self.NAME, "test-model")

    def cancel(self, request_id):
        return None


class MemoryIntakeExtractionTests(unittest.TestCase):
    def setUp(self):
        self.temp = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))
        self.runtime.chronicle_connected = True

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    @staticmethod
    def claim(quote, object_value, predicate="name"):
        return {
            "subject": "user",
            "predicate": predicate,
            "object": object_value,
            "claim_type": "semantic",
            "polarity": "positive",
            "temporal_marker": None,
            "temporal_relation": "unspecified",
            "correction_intent": False,
            "evidence_quote": quote,
            "confidence": 0.91,
        }

    def test_chronicle_extraction_creates_review_candidates_not_memories(self):
        source = "Меня зовут Валера, я живу в Риге."
        provider = ExtractionProvider({
            "claims": [
                self.claim(source, "Валера", "name"),
                self.claim(source, "Риге", "lives_in"),
            ]
        })
        self.runtime.agent_llm.provider = provider
        before = self.runtime.memory.list(memory_type="semantic", limit=100)
        candidates = self.runtime.memory_intake.extract_with_chronicle(source, message_id="stable-source-message")
        replay = self.runtime.memory_intake.extract_with_chronicle(source, message_id="stable-source-message")
        after = self.runtime.memory.list(memory_type="semantic", limit=100)
        self.assertEqual(len(candidates), 2)
        self.assertEqual(replay, ())
        self.assertEqual(len(after), len(before))
        self.assertTrue(all(item.status == "pending_review" for item in candidates))
        self.assertEqual(candidates[0].structured_claim["extraction_method"], "chronicle_structured_parse")
        self.assertEqual(candidates[0].structured_claim["confidence"], 0.91)
        self.assertEqual(candidates[0].structured_claim["evidence_quote"], source)
        self.assertEqual(candidates[0].source, f"conversation:{candidates[0].message_id}")

    def test_hallucinated_source_quote_or_object_is_discarded(self):
        source = "Меня зовут Валера."
        provider = ExtractionProvider({
            "claims": [self.claim("Меня зовут Александр.", "Александр")]
        })
        self.runtime.agent_llm.provider = provider
        candidates = self.runtime.memory_intake.extract_with_chronicle(source)
        self.assertEqual(candidates, ())
        self.assertEqual(self.runtime.memory.list(memory_type="semantic", limit=100), [])

    def test_questions_are_not_converted_to_memory_candidates_even_if_model_suggests_one(self):
        source = "Меня зовут Валера?"
        provider = ExtractionProvider({
            "claims": [self.claim(source, "Валера")]
        })
        self.runtime.agent_llm.provider = provider
        candidates = self.runtime.memory_intake.extract_with_chronicle(source)
        self.assertEqual(candidates, ())

    def test_negative_preference_requires_negative_model_polarity(self):
        source = "Я не люблю кофе."
        negative = self.claim(source, "кофе", "likes")
        negative["polarity"] = "negative"
        provider = ExtractionProvider({"claims": [negative]})
        self.runtime.agent_llm.provider = provider
        candidates = self.runtime.memory_intake.extract_with_chronicle(source)
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0].structured_claim["polarity"], "negative")

        self.runtime.memory_intake.review(candidates[0].candidate_id, "rejected")
        positive = self.claim(source, "кофе", "likes")
        provider.payload = {"claims": [positive]}
        self.runtime.agent_llm.provider = provider
        self.assertEqual(self.runtime.memory_intake.extract_with_chronicle(source), ())

    def test_invalid_structured_response_fails_without_memory_write(self):
        class InvalidProvider(ExtractionProvider):
            def generate(self, request):
                return LLMResponse(
                    request.request_id, "not json", self.NAME, "test-model",
                    datetime.now(timezone.utc).isoformat(), 10, 4,
                )
        self.runtime.agent_llm.provider = InvalidProvider({})
        with self.assertRaises(json.JSONDecodeError):
            self.runtime.memory_intake.extract_with_chronicle("Меня зовут Валера.")
        self.assertEqual(self.runtime.memory.list(memory_type="semantic", limit=100), [])


if __name__ == "__main__":
    unittest.main()
