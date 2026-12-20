"""Conservative, auditable dialogue-cue extraction.

This is not an LLM and does not claim semantic certainty. It detects explicit
linguistic signals and exposes ambiguity so the conversational model can reason
with the original utterance rather than silently treating a guess as fact.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class ExtractedClaim:
    subject: str
    predicate: str
    object: str
    claim_type: str
    polarity: str
    temporal_marker: str | None
    evidence_quote: str
    confidence: float
    temporal_relation: str = "unspecified"
    correction_intent: bool = False
    extraction_method: str = "explicit_pattern"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True, slots=True)
class MessageUnderstanding:
    message_id: str
    categories: tuple[str, ...]
    cues: tuple[str, ...]
    temporal_markers: tuple[str, ...]
    contains_negation: bool
    contains_question: bool
    confidence: float
    claims: tuple[ExtractedClaim, ...] = ()
    policy: str = "heuristic_cues_not_verified_facts"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class InputUnderstandingService:
    """Extracts conservative dialogue cues without writing cognitive state."""

    COMPONENT_ID = "cognition.input_understanding"
    _PATTERNS = {
        "question": (r"\?", r"\b(кто|что|где|когда|почему|зачем|как|какой|сколько|ли|можно ли|правда ли)\b"),
        "correction": (r"^нет[, ]", r"\b(не так|ошибка|исправ(ь|ляю)|на самом деле|я имел в виду|точнее|теперь|больше не|раньше было)\b"),
        "preference_or_rule": (r"\b(предпочитаю|мне нравится|мне не нравится|люблю|не люблю|всегда|никогда|запомни|правило)\b",),
        "intention_or_command": (r"\b(хочу|планирую|собираюсь|давай|сделай|создай|удали|запусти|останови|приступай)\b",),
        "emotion": (r"\b(рад|рада|грустно|злюсь|боюсь|страшно|счастлив|счастлива|горжусь|скучаю|чувствую)\b",),
        "hypothesis_or_opinion": (r"\b(думаю|кажется|возможно|наверное|полагаю|предполагаю|по-моему|мне кажется)\b",),
        "episodic_memory": (r"\b(помню|вчера|позавчера|раньше|когда-то|в прошлом году|тогда|однажды|в первый раз)\b",),
        "quotation": (r"[«»“”]", r"(^|\s)[\"'][^\n]{2,}[\"']"),
        "fact_assertion": (r"\b(меня зовут|я работаю|я живу|у меня есть|это произошло|мы сделали|я создал|я создала|я родился|я родилась|теперь меня зовут|теперь я живу|теперь я работаю)\b",),
    }
    _ACTION_REQUEST = (
        re.compile(
            r"\b(сделай|создай|удали|запусти|останови|зафиксируй|сохрани|запиши|добавь|измени|перенеси|поставь|выполни|прими|отклони|подтверди)\b",
            re.I,
        ),
        re.compile(
            r"\b(нужно|надо|пора)\s+(?:это\s+)?(зафиксировать|сохранить|записать|создать|добавить|изменить|выполнить|принять|отклонить)\b",
            re.I,
        ),
    )
    _TEMPORAL = (
        "сегодня", "вчера", "позавчера", "завтра", "раньше", "теперь",
        "сейчас", "потом", "однажды", "недавно", "давно", "в прошлом году",
        "на прошлой неделе", "в следующий раз",
    )
    _NEGATION = re.compile(r"\b(не|нет|ни|никогда|без|нельзя|not|never|no|without)\b", re.I)
    _CORRECTION_PREFIX = re.compile(r"^(?:нет[, ]+|исправление[, ]+|точнее[, ]+)", re.I)
    _CLAIM_PATTERNS = (
        (re.compile(r"^(?:теперь\s+)?меня зовут\s+(.+?)\s*[.!]*$", re.I), "user", "name", "semantic", "positive"),
        (re.compile(r"^(?:теперь\s+)?я живу в\s+(.+?)\s*[.!]*$", re.I), "user", "lives_in", "semantic", "positive"),
        (re.compile(r"^раньше я жил в\s+(.+?)\s*[.!]*$", re.I), "user", "lives_in", "semantic", "positive"),
        (re.compile(r"^(?:теперь\s+)?я работаю в\s+(.+?)\s*[.!]*$", re.I), "user", "works_at", "semantic", "positive"),
        (re.compile(r"^(?:теперь\s+)?я работаю\s+(.+?)\s*[.!]*$", re.I), "user", "works_as", "semantic", "positive"),
        (re.compile(r"^у меня есть\s+(.+?)\s*[.!]*$", re.I), "user", "has", "semantic", "positive"),
        (re.compile(r"^мне не нравится\s+(.+?)\s*[.!]*$", re.I), "user", "likes", "semantic", "negative"),
        (re.compile(r"^я не люблю\s+(.+?)\s*[.!]*$", re.I), "user", "likes", "semantic", "negative"),
        (re.compile(r"^мне нравится\s+(.+?)\s*[.!]*$", re.I), "user", "likes", "semantic", "positive"),
        (re.compile(r"^я люблю\s+(.+?)\s*[.!]*$", re.I), "user", "likes", "semantic", "positive"),
        (re.compile(r"^я предпочитаю\s+(.+?)\s*[.!]*$", re.I), "user", "prefers", "semantic", "positive"),
        (re.compile(r"^я никогда не\s+(.+?)\s*[.!]*$", re.I), "user", "habit", "semantic", "negative"),
        (re.compile(r"^я всегда\s+(.+?)\s*[.!]*$", re.I), "user", "habit", "semantic", "positive"),
        (re.compile(r"^(?:вчера|позавчера|сегодня|недавно)\s+мы\s+(.+?)\s*[.!]*$", re.I), "we", "did", "episodic", "positive"),
        (re.compile(r"^я (тебя) создал(?:а)?\s*[.!]*$", re.I), "user", "created", "semantic", "positive"),
        (re.compile(r"^я создал(?:а)?\s+(.+?)\s*[.!]*$", re.I), "user", "created", "semantic", "positive"),
    )

    @staticmethod
    def _matches(text: str, patterns: tuple[str, ...]) -> bool:
        return any(re.search(pattern, text, re.I | re.UNICODE) for pattern in patterns)

    def is_explicit_action_request(self, text: str) -> bool:
        """Return true only for direct action language, not questions or speculation."""
        if not isinstance(text, str) or not text.strip():
            return False
        normalized = " ".join(text.split())
        if "?" in normalized or self._matches(normalized, self._PATTERNS["question"]):
            return False
        if self._matches(normalized, self._PATTERNS["quotation"]):
            return False
        if self._matches(normalized, self._PATTERNS["hypothesis_or_opinion"]):
            return False
        return any(pattern.search(normalized) for pattern in self._ACTION_REQUEST)

    def understand(self, text: str, message_id: str) -> MessageUnderstanding:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("A non-empty message is required")
        if not isinstance(message_id, str) or not message_id.strip():
            raise ValueError("message_id is required")
        normalized = " ".join(text.split())
        detected = [
            name for name, patterns in self._PATTERNS.items()
            if self._matches(normalized, patterns)
        ]
        if "question" in detected:
            detected = [name for name in detected if name != "fact_assertion"]
        categories = tuple(detected)
        cues = tuple(name for name in categories)
        folded = normalized.casefold()
        temporal = tuple(marker for marker in self._TEMPORAL if marker in folded)
        question = "question" in categories
        correction_prefix = "correction" in detected
        negation_text = self._CORRECTION_PREFIX.sub("", normalized, count=1) if correction_prefix else normalized
        negation = bool(self._NEGATION.search(negation_text))
        if not categories:
            confidence = 0.2
        elif len(categories) == 1:
            confidence = 0.72
        else:
            confidence = max(0.35, 0.72 - 0.08 * (len(categories) - 1))

        # Parse independently bounded sentences: one question or hypothesis must
        # not suppress a separate explicit factual statement in the same message.
        segments = [
            part.strip() for part in re.split(r"(?<=[.!?])\s+", normalized)
            if part.strip()
        ] or [normalized]
        claims: list[ExtractedClaim] = []
        for segment in segments:
            segment_categories = [
                name for name, patterns in self._PATTERNS.items()
                if self._matches(segment, patterns)
            ]
            segment_correction = "correction" in segment_categories
            claim_text = self._CORRECTION_PREFIX.sub("", segment, count=1)
            segment_negation_text = claim_text if segment_correction else segment
            segment_negation = bool(self._NEGATION.search(segment_negation_text))
            matched_claim = next(
                ((pattern, subject, predicate, claim_type, polarity, pattern.match(claim_text))
                 for pattern, subject, predicate, claim_type, polarity in self._CLAIM_PATTERNS
                 if pattern.match(claim_text)),
                None,
            )
            explicit_negative_claim = bool(
                matched_claim and matched_claim[4] == "negative"
                and matched_claim[3] == "semantic"
                and "preference_or_rule" in segment_categories
            )
            unsafe_for_claim = (
                "question" in segment_categories
                or (segment_negation and not explicit_negative_claim)
                or "hypothesis_or_opinion" in segment_categories
                or "quotation" in segment_categories
            )
            if unsafe_for_claim or matched_claim is None:
                continue
            _pattern, subject, predicate, claim_type, polarity, match = matched_claim
            value = match.group(1).strip(" .,!?:;")
            if not value:
                continue
            segment_folded = segment.casefold()
            segment_temporal = tuple(
                marker for marker in self._TEMPORAL if marker in segment_folded
            )
            temporal_marker = segment_temporal[0] if segment_temporal else None
            relation = (
                "past" if temporal_marker in {"вчера", "позавчера", "раньше", "давно", "в прошлом году", "на прошлой неделе"}
                else "future" if temporal_marker in {"завтра", "потом", "в следующий раз"}
                else "current" if temporal_marker in {"теперь", "сейчас", "сегодня"}
                else "unspecified"
            )
            claims.append(ExtractedClaim(
                subject=subject, predicate=predicate, object=value,
                claim_type=claim_type, polarity=polarity,
                temporal_marker=temporal_marker,
                evidence_quote=segment, confidence=0.68,
                temporal_relation=relation,
                correction_intent=segment_correction,
            ))
        return MessageUnderstanding(
            message_id=message_id,
            categories=categories or ("ambiguous_or_unclassified",),
            cues=cues,
            temporal_markers=temporal,
            contains_negation=negation,
            contains_question=question,
            confidence=round(confidence, 2),
            claims=tuple(claims),
        )
