from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from neurocore.core.runtime import NeuroCore


class ConsolidationTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp.name))

    def tearDown(self):
        self.runtime.close()
        self.temp.cleanup()

    def test_extracts_only_real_semantic_memories_verbatim(self):
        episodic = self.runtime.memory.create("episodic", "Вчера собрал компьютер", "test:episodic")
        semantic = self.runtime.memory.create("semantic", "RTX 5060 имеет 8 ГБ видеопамяти", "test:manual")
        result = self.runtime.consolidation.extract_candidates()
        self.assertEqual(result["created"], 1)
        candidates = self.runtime.consolidation.list_candidates()
        self.assertEqual(len(candidates), 1)
        self.assertEqual(candidates[0]["candidate_text"], semantic.content)
        self.assertEqual(candidates[0]["status"], "pending")
        self.assertEqual(candidates[0]["evidence"][0]["memory_id"], semantic.memory_id)
        self.assertNotEqual(candidates[0]["evidence"][0]["memory_id"], episodic.memory_id)

    def test_repeated_extraction_is_idempotent_and_adds_evidence(self):
        self.runtime.memory.create("semantic", "NEUROCORE использует SQLite", "test:first")
        self.runtime.memory.create("semantic", "  neurocore   использует sqlite  ", "test:second")
        result = self.runtime.consolidation.extract_candidates()
        self.assertEqual(result["created"], 1)
        self.assertEqual(result["evidence_added"], 1)
        candidate = self.runtime.consolidation.list_candidates()[0]
        self.assertEqual(len(candidate["evidence"]), 2)
        self.assertEqual(self.runtime.consolidation.extract_candidates(), {"created": 0, "evidence_added": 0})

    def test_review_status_persists_after_restart(self):
        self.runtime.memory.create("semantic", "Исходный текст", "test:manual")
        self.runtime.consolidation.extract_candidates()
        candidate = self.runtime.consolidation.list_candidates()[0]
        self.runtime.consolidation.review(candidate["candidate_id"], "deferred")
        self.assertEqual(self.runtime.consolidation.list_candidates("deferred")[0]["status"], "deferred")

    def test_review_rejects_unknown_decision_and_missing_candidate(self):
        with self.assertRaises(ValueError):
            self.runtime.consolidation.review("x", "made_up")
        with self.assertRaises(KeyError):
            self.runtime.consolidation.review("missing", "accepted")

    def test_analysis_flags_possible_duplicate_without_merging_candidates(self):
        self.runtime.memory.create("semantic", "RTX 5060 имеет 8 ГБ видеопамяти", "test:first")
        self.runtime.memory.create("semantic", "RTX 5060 имеет 8 ГБ видеопамяти.", "test:second")
        self.runtime.consolidation.extract_candidates()
        result = self.runtime.consolidation.analyze_candidates()
        self.assertEqual(result["possible_duplicates"], 1)
        self.assertEqual(len(self.runtime.consolidation.list_candidates()), 2)
        self.assertEqual(self.runtime.consolidation.relations()[0]["relation_type"], "possible_duplicate")

    def test_analysis_flags_possible_negation_conflict_as_unverified(self):
        self.runtime.memory.create("semantic", "GPU has 8 GB VRAM", "test:first")
        self.runtime.memory.create("semantic", "GPU does not have 8 GB VRAM", "test:second")
        self.runtime.consolidation.extract_candidates()
        result = self.runtime.consolidation.analyze_candidates()
        self.assertEqual(result["possible_conflicts"], 1)
        relation = self.runtime.consolidation.relations()[0]
        self.assertEqual(relation["relation_type"], "possible_conflict")
        self.assertIn("ручная проверка", relation["rationale"])

    def test_archived_source_is_preserved_as_provenance(self):
        item = self.runtime.memory.create("semantic", "Факт из памяти", "test:manual")
        self.runtime.consolidation.extract_candidates()
        candidate = self.runtime.consolidation.list_candidates()[0]
        self.runtime.memory.archive(item.memory_id)
        evidence = self.runtime.consolidation.evidence(candidate["candidate_id"])
        self.assertEqual(evidence[0]["source_snapshot"], "Факт из памяти")
        self.assertIsNotNone(evidence[0]["deleted_at"])


if __name__ == "__main__":
    unittest.main()
