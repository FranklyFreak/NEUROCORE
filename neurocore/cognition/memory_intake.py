"""Conservative dialogue memory-intake proposals.

Candidates are durable review records, not accepted memories. This service only
promotes a candidate to memory through an explicit, audited review decision.
"""
from __future__ import annotations

import re
import json
from threading import Event, RLock
from dataclasses import asdict, dataclass
from typing import Any
from uuid import uuid4
from datetime import datetime, timezone

from neurocore.cognition.understanding import ExtractedClaim, MessageUnderstanding, InputUnderstandingService
from neurocore.memory.service import MemoryService
from neurocore.core.tracing import component_call


class MemoryCandidateQueryService:
    """Read-only bounded access to persisted dialogue memory candidates."""

    COMPONENT_ID = "cognition.memory_candidate_query"

    def __init__(self, store) -> None:
        self.store = store
        self.available = store.has_table("dialogue_memory_candidates")

    def get(self, candidate_id: str) -> dict[str, Any]:
        if not self.available:
            raise RuntimeError("Dialogue memory candidate schema is unavailable")
        return self.store.get_dialogue_memory_candidate(candidate_id)

    def list_pending_records(self, limit: int = 100) -> list[dict[str, Any]]:
        if not self.available:
            return []
        return self.store.list_dialogue_memory_candidates(limit=limit)

    def list_records(
        self, statuses: tuple[str, ...], limit: int = 1000,
    ) -> list[dict[str, Any]]:
        if not self.available:
            return []
        return self.store.list_dialogue_memory_candidates(statuses=statuses, limit=limit)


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

    def __init__(self, memory: MemoryService, runtime, candidate_query: MemoryCandidateQueryService, *, comparison_limit: int = 200) -> None:
        if not 1 <= comparison_limit <= 1000:
            raise ValueError("comparison_limit must be between 1 and 1000")
        self.memory = memory
        self.runtime = runtime
        self.candidate_query = candidate_query
        self.comparison_limit = comparison_limit
        self._lock = RLock()
        self._active_request_id: str | None = None
        self._active_cancel: Event | None = None
        self._idle = Event()
        self._idle.set()
        self._closed = False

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

    def extract_with_chronicle(
        self, text: str, *, message_id: str | None = None,
    ) -> tuple[MemoryCandidate, ...]:
        """Explicitly ask Chronicle to extract source-grounded candidate claims.

        This creates review candidates only. It never accepts or promotes memory.
        """
        source_text = " ".join(text.split()) if isinstance(text, str) else ""
        if not source_text or len(source_text) > 8000:
            raise ValueError("Source text must contain 1..8000 characters")
        if not self.runtime.chronicle_connected:
            raise RuntimeError("Chronicle must be connected before semantic extraction")
        if self.runtime.cognitive_cycle.snapshot()["state"] != "stopped":
            raise RuntimeError("Stop the cognitive cycle before semantic extraction")
        if self.runtime.agent.is_busy:
            raise RuntimeError("Finish or cancel the agent proposal before semantic extraction")
        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("A persisted source conversation message ID is required")
        source_message = self.runtime.store.get_conversation_message(message_id)
        if (
            source_message is None
            or source_message["role"] != "user"
            or " ".join(source_message["content"].split()) != source_text
        ):
            raise ValueError("Extraction source must match an existing persisted user message")
        request_id = str(uuid4())
        source_message_id = message_id
        heuristic = InputUnderstandingService().understand(source_text, source_message_id)
        unsafe_source = (
            heuristic.contains_question
            or "hypothesis_or_opinion" in heuristic.categories
            or "intention_or_command" in heuristic.categories
            or "emotion" in heuristic.categories
            or "quotation" in heuristic.categories
            or (
                heuristic.contains_negation
                and "preference_or_rule" not in heuristic.categories
            )
        )
        if unsafe_source:
            self.runtime.emit(
                "memory.candidate_extraction_skipped", self.COMPONENT_ID,
                "Сообщение не подходит для извлечения фактических воспоминаний",
                {"message_id": source_message_id, "categories": list(heuristic.categories)},
            )
            return ()
        cancel_event = Event()
        with self._lock:
            if self._closed:
                raise RuntimeError("Memory intake service is closed")
            if self._active_request_id is not None:
                raise RuntimeError("A semantic memory extraction is already running")
            self._active_request_id = request_id
            self._active_cancel = cancel_event
            self._idle.clear()
        try:
            prompt = (
                "Извлеки только явно выраженные утверждения из исходного сообщения пользователя. "
                "Не делай выводов о фактах, которых нет в тексте. Вопросы, гипотезы, цитаты, "
                "ролевые реплики и неоднозначные фразы не превращай в факты. "
                "Верни только JSON объект с единственным полем claims (массив до 10 элементов). "
                "Каждый элемент обязан содержать ровно поля: subject, predicate, object, claim_type, "
                "polarity, temporal_marker, temporal_relation, correction_intent, evidence_quote, confidence. "
                "claim_type: semantic или episodic; polarity: positive или negative; "
                "temporal_relation: current, past, future или unspecified. "
                "evidence_quote должен быть дословным непрерывным фрагментом исходного сообщения, "
                "object должен сохранять точную словоформу из evidence_quote, иначе утверждение будет отброшено. "
                "confidence — уверенность только в точности извлечения, "
                "а не вероятность истинности утверждения. Не включай ID памяти, источники или действия.\n\n"
                f"Исходное сообщение пользователя:\n{source_text}"
            )
            if not self.runtime.model_request_lock.acquire(blocking=False):
                raise RuntimeError("Another Chronicle model request is already active")
            try:
                with component_call(self.runtime, self.COMPONENT_ID, "llm.agent_proposal_service", "extract_memory_claims"):
                    response = self.runtime.agent_llm.generate(
                        prompt, request_id=request_id, cancel_event=cancel_event,
                    )
            finally:
                self.runtime.model_request_lock.release()
            if not isinstance(response.text, str) or len(response.text) > 30000:
                raise ValueError("Chronicle extraction response exceeds the configured size limit")
            payload_text = response.text.strip()
            if payload_text.startswith("```"):
                payload_text = payload_text.split("\n", 1)[-1]
                if payload_text.endswith("```"):
                    payload_text = payload_text[:-3].strip()
            payload = json.loads(payload_text)
            if not isinstance(payload, dict) or set(payload) != {"claims"}:
                raise ValueError("Chronicle extraction response must contain only claims")
            raw_claims = payload["claims"]
            if not isinstance(raw_claims, list) or len(raw_claims) > 10:
                raise ValueError("Chronicle returned an invalid claims list")
            claims: list[ExtractedClaim] = []
            allowed_temporal = {"current", "past", "future", "unspecified"}
            for raw in ([] if unsafe_source else raw_claims):
                required = {
                    "subject", "predicate", "object", "claim_type", "polarity",
                    "temporal_marker", "temporal_relation", "correction_intent",
                    "evidence_quote", "confidence",
                }
                if not isinstance(raw, dict) or set(raw) != required:
                    continue
                strings = ("subject", "predicate", "object", "evidence_quote")
                if any(not isinstance(raw[key], str) or not raw[key].strip() for key in strings):
                    continue
                if any(len(raw[key]) > limit for key, limit in (
                    ("subject", 128), ("predicate", 128), ("object", 1000), ("evidence_quote", 2000),
                )):
                    continue
                quote = " ".join(raw["evidence_quote"].split())
                if quote not in source_text:
                    continue
                if " ".join(raw["object"].split()).casefold() not in quote.casefold():
                    continue
                if raw["claim_type"] not in {"semantic", "episodic"}:
                    continue
                if raw["polarity"] not in {"positive", "negative"}:
                    continue
                if heuristic.contains_negation and raw["polarity"] != "negative":
                    continue
                if raw["temporal_relation"] not in allowed_temporal:
                    continue
                if not isinstance(raw["correction_intent"], bool):
                    continue
                confidence = raw["confidence"]
                if isinstance(confidence, bool) or not isinstance(confidence, (int, float)) or not 0 <= confidence <= 1:
                    continue
                temporal_marker = raw["temporal_marker"]
                if temporal_marker is not None and (
                    not isinstance(temporal_marker, str) or len(temporal_marker) > 80
                ):
                    continue
                claims.append(ExtractedClaim(
                    subject=raw["subject"].strip(),
                    predicate=raw["predicate"].strip(),
                    object=raw["object"].strip(),
                    claim_type=raw["claim_type"],
                    polarity=raw["polarity"],
                    temporal_marker=temporal_marker,
                    evidence_quote=quote,
                    confidence=round(float(confidence), 3),
                    temporal_relation=raw["temporal_relation"],
                    correction_intent=(raw["correction_intent"] or "correction" in heuristic.categories),
                    extraction_method="chronicle_structured_parse",
                ))
            understanding = MessageUnderstanding(
                message_id=source_message_id,
                categories=tuple(dict.fromkeys((*heuristic.categories, "llm_structured_claims"))) if claims else heuristic.categories,
                cues=("llm_structured_claims",) if claims else (),
                temporal_markers=tuple(dict.fromkeys(
                    claim.temporal_marker for claim in claims if claim.temporal_marker
                )),
                contains_negation=heuristic.contains_negation or any(claim.polarity == "negative" for claim in claims),
                contains_question=heuristic.contains_question,
                confidence=round(sum(item.confidence for item in claims) / len(claims), 3) if claims else 0.0,
                claims=tuple(claims),
                policy="chronicle_structured_claims_not_verified_facts",
            )
            candidates = self.propose(understanding)
            self.runtime.emit(
                "memory.candidate_extraction_completed", self.COMPONENT_ID,
                "Хроника извлекла предложения воспоминаний; требуется отдельное рассмотрение",
                {"message_id": understanding.message_id,
                 "candidate_ids": [item.candidate_id for item in candidates],
                 "claim_count": len(claims), "provider": response.provider, "model": response.model},
            )
            return candidates
        except Exception as exc:
            self.runtime.emit(
                "memory.candidate_extraction_failed", self.COMPONENT_ID,
                "Семантическое извлечение кандидатов завершилось ошибкой",
                {"request_id": request_id, "error": f"{type(exc).__name__}: {str(exc)[:500]}"},
            )
            raise
        finally:
            with self._lock:
                if self._active_request_id == request_id:
                    self._active_request_id = None
                    self._active_cancel = None
                    self._idle.set()

    @property
    def is_busy(self) -> bool:
        with self._lock:
            return self._active_request_id is not None

    def close(self, timeout: float = 310.0) -> bool:
        with self._lock:
            self._closed = True
        self.cancel_extraction()
        return self._idle.wait(max(0.0, timeout))

    def cancel_extraction(self) -> None:
        with self._lock:
            request_id = self._active_request_id
            cancel_event = self._active_cancel
            if cancel_event is not None:
                cancel_event.set()
        if request_id is not None:
            self.runtime.agent_llm.cancel(request_id)

    def propose(self, understanding: MessageUnderstanding) -> tuple[MemoryCandidate, ...]:
        proposed: list[MemoryCandidate] = []
        prior_candidates = self.candidate_query.list_records(
            statuses=("pending_review", "deferred", "accepted", "rejected"), limit=1000,
        )
        for claim in understanding.claims:
            memory_type = claim.claim_type
            content = claim.evidence_quote
            duplicate_candidate = any(
                item["message_id"] == understanding.message_id
                and item["memory_type"] == memory_type
                and item["structured_claim"].get("subject") == claim.subject
                and item["structured_claim"].get("predicate") == claim.predicate
                and item["structured_claim"].get("object") == claim.object
                and item["structured_claim"].get("polarity", "positive") == claim.polarity
                for item in prior_candidates
            )
            if duplicate_candidate:
                continue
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
        return self._from_record(self.candidate_query.get(candidate_id))

    def list_pending(self, limit: int = 100) -> tuple[MemoryCandidate, ...]:
        records = self.candidate_query.list_pending_records(limit=limit)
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
