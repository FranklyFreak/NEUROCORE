"""Explainable heuristic salience appraisal; never writes or promotes memory."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any


@dataclass(frozen=True, slots=True)
class AppraisalResult:
    salience: float
    labels: tuple[str, ...]
    cues: tuple[str, ...]
    reasons: tuple[str, ...]
    confidence: float
    policy: str = "heuristic_attention_signal_with_bounded_user_feedback_calibration_not_verified_importance"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class AppraisalService:
    """Ranks conversational attention signals without asserting objective importance."""

    COMPONENT_ID = "cognition.appraisal"
    _EMOTION_TERMS = {
        "positive": ("рад", "рада", "счастлив", "счастлива", "горжусь", "нравится", "люблю"),
        "negative": ("грустно", "злюсь", "боюсь", "страшно", "тревожно", "устал", "скучаю"),
    }

    def evaluate(
        self, text: str, understanding: Any, *, calibration_offset: float = 0.0,
    ) -> AppraisalResult:
        if not isinstance(text, str) or not text.strip():
            raise ValueError("Appraisal requires a non-empty message")
        categories = set(getattr(understanding, "categories", ()) or ())
        folded = text.casefold()
        score = 0.08
        reasons: list[str] = []
        labels: list[str] = []

        weights = {
            "correction": (0.18, "correction_signal"),
            "emotion": (0.14, "emotion_language"),
            "episodic_memory": (0.13, "episodic_reference"),
            "preference_or_rule": (0.12, "preference_or_rule"),
            "intention_or_command": (0.09, "action_intent"),
            "fact_assertion": (0.07, "factual_assertion_signal"),
        }
        for category, (weight, reason) in weights.items():
            if category in categories:
                score += weight
                reasons.append(reason)
                labels.append(category)

        length_bonus = min(0.08, len(text.strip()) / 1500.0)
        if length_bonus >= 0.02:
            score += length_bonus
            reasons.append("message_detail")

        if "question" in categories:
            score -= 0.04
            labels.append("question")
            reasons.append("question_not_automatically_a_memory")
        if "quotation" in categories:
            score -= 0.08
            labels.append("quotation")
            reasons.append("quoted_text_requires_source_context")
        if "hypothesis_or_opinion" in categories:
            score -= 0.05
            labels.append("hypothesis")
            reasons.append("hypothesis_is_not_a_verified_fact")

        for sentiment, terms in self._EMOTION_TERMS.items():
            if any(term in folded for term in terms):
                labels.append(f"emotion_language:{sentiment}")
                break

        if isinstance(calibration_offset, bool) or not isinstance(calibration_offset, (int, float)):
            raise ValueError("calibration_offset must be numeric")
        calibration_offset = max(-0.15, min(0.15, float(calibration_offset)))
        score += calibration_offset
        if calibration_offset:
            reasons.append("user_feedback_calibration")
        confidence = float(getattr(understanding, "confidence", 0.35) or 0.35)
        confidence = max(0.0, min(1.0, confidence))
        salience = max(0.0, min(0.95, score))
        return AppraisalResult(
            salience=round(salience, 3),
            labels=tuple(dict.fromkeys(labels)),
            cues=tuple(sorted(categories)),
            reasons=tuple(reasons),
            confidence=round(confidence, 2),
        )
