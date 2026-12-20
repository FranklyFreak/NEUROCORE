"""Conservative dialogue memory-intake proposals.

Candidates are durable audit events, not accepted memories. This service never
writes to the memory table; promotion requires a later explicit review action.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4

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

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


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

    def propose(self, understanding: MessageUnderstanding) -> tuple[MemoryCandidate, ...]:
        proposed: list[MemoryCandidate] = []
        for claim in understanding.claims:
            memory_type = claim.claim_type
            content = claim.evidence_quote
            normalized = self._normalize(content)
            duplicate_ids: list[str] = []
            conflict_ids: list[str] = []
            existing = self.memory.list(memory_type=memory_type, limit=self.comparison_limit)
            for item in existing:
                existing_claim = item.metadata.get("dialogue_claim", {})
                if self._normalize(item.content) == normalized:
                    duplicate_ids.append(item.memory_id)
                    continue
                if (
                    isinstance(existing_claim, dict)
                    and existing_claim.get("subject") == claim.subject
                    and existing_claim.get("predicate") == claim.predicate
                    and existing_claim.get("object") != claim.object
                ):
                    conflict_ids.append(item.memory_id)
            candidate = MemoryCandidate(
                candidate_id=str(uuid4()),
                message_id=understanding.message_id,
                memory_type=memory_type,
                content=content,
                source=f"conversation:{understanding.message_id}",
                structured_claim=claim.to_dict(),
                status="pending_review",
                duplicate_memory_ids=tuple(duplicate_ids),
                possible_conflict_memory_ids=tuple(conflict_ids),
            )
            proposed.append(candidate)
            self.runtime.emit(
                "memory.candidate_proposed",
                self.COMPONENT_ID,
                "Хроника предложила воспоминание для проверки",
                candidate.to_dict(),
            )
        return tuple(proposed)
