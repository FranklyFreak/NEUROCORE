"""Evidence-preserving candidate extraction and human review workflow."""
from __future__ import annotations

import re
import unicodedata
from uuid import uuid4
from itertools import combinations
from typing import Any

from neurocore.core.events import EventBus, SystemEvent
from neurocore.storage.sqlite_store import SQLiteStore


class ConsolidationService:
    COMPONENT_ID = "knowledge.consolidation_service"
    STATUSES = {"pending", "accepted", "rejected", "deferred"}

    def __init__(self, store: SQLiteStore, event_bus: EventBus) -> None:
        self.store = store
        self.event_bus = event_bus

    @staticmethod
    def _normalize(text: str) -> str:
        return " ".join(unicodedata.normalize("NFKC", text).split()).casefold()

    def extract_candidates(self) -> dict[str, int]:
        """Copy semantic-memory statements into a review queue without asserting them."""
        created = evidence_added = 0
        for memory in self.store.list_memories(limit=1_000_000):
            if memory.memory_type != "semantic":
                continue
            text = memory.content.strip()
            normalized = self._normalize(text)
            if not normalized:
                continue
            was_created = self.store.create_knowledge_candidate(
                str(uuid4()), text, normalized, "semantic_statement",
                "Текст дословно перенесён из семантического воспоминания; истинность не проверялась.",
                memory.memory_id, memory.content, memory.source,
            )
            if was_created == "created":
                created += 1
            elif was_created == "evidence_added":
                evidence_added += 1
        if created or evidence_added:
            self.event_bus.publish(SystemEvent.create(
                "knowledge.candidates_extracted", self.COMPONENT_ID,
                "Кандидаты в знания извлечены из семантической памяти",
                {"created": created, "evidence_added": evidence_added},
            ))
        return {"created": created, "evidence_added": evidence_added}

    def list_candidates(self, status: str | None = None) -> list[dict[str, Any]]:
        if status is not None and status not in self.STATUSES:
            raise ValueError("Unsupported candidate status")
        return self.store.list_knowledge_candidates(status)

    @staticmethod
    def _tokens(text: str) -> set[str]:
        return {token for token in re.findall(r"[\w]+", ConsolidationService._normalize(text))
                if len(token) > 1}

    @staticmethod
    def _polarity(text: str) -> bool:
        tokens = set(re.findall(r"[\w]+", ConsolidationService._normalize(text)))
        return bool(tokens.intersection({"не", "нет", "без", "никогда", "ни", "not", "no", "never", "without"}))

    @staticmethod
    def _content_tokens(text: str) -> set[str]:
        stop = {"не", "нет", "без", "никогда", "ни", "not", "no", "never", "without",
                "has", "have", "does", "do", "is", "are", "the", "a", "an", "и", "в", "на", "это"}
        return ConsolidationService._tokens(text) - stop

    def analyze_candidates(self) -> dict[str, int]:
        """Find lexical near-duplicates and possible polarity conflicts; never assert truth."""
        candidates = self.store.list_knowledge_candidates()
        relations = []
        for left, right in combinations(candidates, 2):
            left_tokens, right_tokens = self._content_tokens(left["candidate_text"]), self._content_tokens(right["candidate_text"])
            if not left_tokens or not right_tokens:
                continue
            union = left_tokens | right_tokens
            similarity = len(left_tokens & right_tokens) / len(union)
            if similarity < 0.55:
                continue
            opposite = self._polarity(left["candidate_text"]) != self._polarity(right["candidate_text"])
            if opposite and similarity >= 0.55:
                relation_type = "possible_conflict"
                rationale = "Высокое лексическое пересечение при различии маркеров отрицания; требуется ручная проверка."
            elif similarity >= 0.72:
                relation_type = "possible_duplicate"
                rationale = "Высокое лексическое пересечение; возможно, записи повторяют одну мысль."
            else:
                continue
            relations.append({
                "relation_id": str(uuid4()), "source_candidate_id": left["candidate_id"],
                "target_candidate_id": right["candidate_id"], "relation_type": relation_type,
                "similarity": similarity, "rationale": rationale,
            })
        self.store.replace_candidate_relations(relations)
        if relations:
            self.event_bus.publish(SystemEvent.create(
                "knowledge.candidates_analyzed", self.COMPONENT_ID,
                "Проверены возможные повторы и противоречия кандидатов",
                {"possible_duplicates": sum(r["relation_type"] == "possible_duplicate" for r in relations),
                 "possible_conflicts": sum(r["relation_type"] == "possible_conflict" for r in relations)},
            ))
        return {
            "possible_duplicates": sum(r["relation_type"] == "possible_duplicate" for r in relations),
            "possible_conflicts": sum(r["relation_type"] == "possible_conflict" for r in relations),
        }

    def relations(self, candidate_id: str | None = None) -> list[dict[str, Any]]:
        return self.store.candidate_relations(candidate_id)

    def review(self, candidate_id: str, decision: str) -> dict[str, Any]:
        if decision not in self.STATUSES - {"pending"}:
            raise ValueError("Decision must be accepted, rejected or deferred")
        result = self.store.update_candidate_status(candidate_id, decision)
        self.event_bus.publish(SystemEvent.create(
            "knowledge.candidate_reviewed", self.COMPONENT_ID,
            "Проверен кандидат в знания",
            {"candidate_id": candidate_id, "decision": decision},
        ))
        return result

    def evidence(self, candidate_id: str) -> list[dict[str, Any]]:
        for candidate in self.list_candidates():
            if candidate["candidate_id"] == candidate_id:
                return candidate["evidence"]
        raise KeyError(candidate_id)
