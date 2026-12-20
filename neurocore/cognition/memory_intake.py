"""Conservative dialogue memory-intake proposals.

Candidates are durable review records, not accepted memories. This service only
promotes a candidate to memory through an explicit, audited review decision.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4
from datetime import datetime, timezone

from neurocore.cognition.understanding import MessageUnderstanding
from neurocore.memory.service import MemoryService


@dataclass(frozen=True, slots=True)
class MemoryCandidate:
    candidate_id: str
    message_id: str
    memory_type: str
    content: str
    source: str
    structured_claim: dict[str, Any]
    status: str
    duplicate_memory_ids: tuple[str, ...]
    possible_conflict_memory_ids: tuple[str, ...]
    review_required: bool = True
    created_at: str | None = None
    updated_at: str | None = None
    decision_actor: str | None = None
    decision: str | None = None
    promoted_memory_id: str | None = None

    @property
    def supersedes_memory_ids(self) -> tuple[str, ...]:
        values = self.structured_claim.get("supersedes_memory_ids", ())
        return tuple(values) if isinstance(values, (list, tuple)) else ()

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result["supersedes_memory_ids"] = list(self.supersedes_memory_ids)
        return result


class MemoryIntakeService:
    """Turns only explicit, safely extracted claims into review proposals."""

    COMPONENT_ID = "cognition.memory_intake"

    def __init__(self, memory: MemoryService, runtime, *, comparison_limit: int = 200) -> None:
        if not 1 <= comparison_limit <= 1000:
            raise ValueError("comparison_limit must be between 1 and 1000")
        self.memory = memory
        self.runtime = runtime
        self.comparison_limit = comparison_limit

    @staticmethod
    def _normalize(value: str) -> str:
        return " ".join(re.findall(r"\w+", value.casefold(), flags=re.UNICODE))

    @staticmethod
    def _from_record(record: dict[str, Any]) -> MemoryCandidate:
        return MemoryCandidate(
            candidate_id=record["candidate_id"],
            message_id=record["message_id"],
            memory_type=record["memory_type"],
            content=record["content"],
            source=record["source"],
            structured_claim=record["structured_claim"],
            status=record["status"],
            duplicate_memory_ids=tuple(record["duplicate_memory_ids"]),
            possible_conflict_memory_ids=tuple(record["possible_conflict_memory_ids"]),
            review_required=bool(record["review_required"]),
            created_at=record["created_at"],
            updated_at=record["updated_at"],
            decision_actor=record.get("decision_actor"),
            decision=record.get("decision"),
            promoted_memory_id=record.get("promoted_memory_id"),
        )

    def propose(self, understanding: MessageUnderstanding) -> tuple[MemoryCandidate, ...]:
        proposed: list[MemoryCandidate] = []
        for claim in understanding.claims:
            memory_type = claim.claim_type
            content = claim.evidence_quote
            normalized = self._normalize(content)
            duplicate_ids: list[str] = []
            conflict_ids: list[str] = []
            supersedes_ids: list[str] = []
            existing = self.memory.list(memory_type=memory_type, limit=self.comparison_limit)
            for item in existing:
                existing_claim = item.metadata.get("dialogue_claim", {})
                if self._normalize(item.content) == normalized:
                    duplicate_ids.append(item.memory_id)
                    continue
                same_slot = (
                    isinstance(existing_claim, dict)
                    and existing_claim.get("subject") == claim.subject
                    and existing_claim.get("predicate") == claim.predicate
                    and (
                        existing_claim.get("object") != claim.object
                        or existing_claim.get("polarity", "positive") != claim.polarity
                    )
                )
                if not same_slot:
                    continue
                if claim.temporal_relation == "past":
                    # A past-tense value is historical evidence, not a replacement.
                    continue
                if claim.correction_intent or claim.temporal_relation == "current":
                    supersedes_ids.append(item.memory_id)
                else:
                    conflict_ids.append(item.memory_id)
            claim_data = claim.to_dict()
            claim_data.update({
                "reported_at": datetime.now(timezone.utc).isoformat(),
                "event_time": None,
                "temporal_precision": (
                    "relative" if claim.temporal_marker else "unspecified"
                ),
                "supersedes_memory_ids": supersedes_ids,
                "temporal_policy": "preserve_history_no_automatic_overwrite",
            })
            candidate_id = str(uuid4())
            created_at = datetime.now(timezone.utc).isoformat()
            record = self.runtime.store.create_dialogue_memory_candidate(
                candidate_id=candidate_id,
                message_id=understanding.message_id,
                memory_type=memory_type,
                content=content,
                source=f"conversation:{understanding.message_id}",
                claim=claim_data,
                duplicate_ids=duplicate_ids,
                conflict_ids=conflict_ids,
                created_at=created_at,
            )
            candidate = self._from_record(record)
            proposed.append(candidate)
            self.runtime.emit(
                "memory.candidate_proposed",
                self.COMPONENT_ID,
                "Хроника предложила воспоминание для проверки",
                candidate.to_dict(),
            )
        return tuple(proposed)

    def get(self, candidate_id: str) -> MemoryCandidate:
        return self._from_record(self.runtime.store.get_dialogue_memory_candidate(candidate_id))

    def list_pending(self, limit: int = 100) -> tuple[MemoryCandidate, ...]:
        records = self.runtime.store.list_dialogue_memory_candidates(limit=limit)
        return tuple(self._from_record(record) for record in records)

    def review(
        self, candidate_id: str, decision: str, *, actor: str = "user:desktop_interface",
    ) -> MemoryCandidate:
        candidate, memory, applied = self.runtime.store.review_dialogue_memory_candidate(
            candidate_id=candidate_id,
            decision=decision,
            actor=actor,
            memory_id=str(uuid4()),
        )
        if applied:
            if memory is not None:
                self.memory._emit(
                    "memory.created",
                    memory.memory_id,
                    "Создано подтверждённое воспоминание из диалогового кандидата",
                    {
                        "memory_type": memory.memory_type,
                        "source": memory.source,
                        "dialogue_candidate_id": candidate_id,
                    },
                )
            self.runtime.emit(
                "memory.candidate_reviewed",
                self.COMPONENT_ID,
                "Пользователь рассмотрел предложение воспоминания",
                {
                    "candidate_id": candidate_id,
                    "decision": decision,
                    "actor": actor,
                    "promoted_memory_id": candidate.get("promoted_memory_id"),
                },
            )
        return self._from_record(candidate)
