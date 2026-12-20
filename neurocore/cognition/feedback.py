"""Durable, explicit user feedback for memory salience and extraction quality."""
from __future__ import annotations

import json
import os
from datetime import datetime, timezone
from pathlib import Path
from threading import RLock
from typing import Any
from uuid import uuid4


class FeedbackService:
    COMPONENT_ID = "cognition.feedback"
    MAX_RECORDS = 10000

    def __init__(self, data_dir: Path) -> None:
        self.path = Path(data_dir) / "feedback.json"
        self._lock = RLock()
        self._records = self._load()

    def _load(self) -> list[dict[str, Any]]:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
            if not isinstance(payload, list):
                return []
            return [
                item for item in payload[-self.MAX_RECORDS:]
                if isinstance(item, dict)
                and isinstance(item.get("feedback_id"), str)
                and isinstance(item.get("message_id"), str)
                and isinstance(item.get("rating"), str)
                and item.get("rating") in {"important", "not_important", "accurate", "inaccurate"}
            ]
        except (OSError, UnicodeError, json.JSONDecodeError):
            return []

    def _persist(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary = self.path.with_name(self.path.name + ".tmp")
        try:
            temporary.write_text(
                json.dumps(self._records[-self.MAX_RECORDS:], ensure_ascii=False, indent=2) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, self.path)
        except OSError:
            temporary.unlink(missing_ok=True)
            raise

    def record(
        self, message_id: str, rating: str, *,
        actor: str = "user:desktop_interface", note: str = "",
    ) -> dict[str, Any]:
        if not isinstance(message_id, str) or not message_id.strip() or len(message_id) > 256:
            raise ValueError("A persisted source message ID is required")
        if not isinstance(rating, str) or rating not in {"important", "not_important", "accurate", "inaccurate"}:
            raise ValueError("Unsupported feedback rating")
        if not isinstance(actor, str) or not actor.strip():
            raise ValueError("Feedback actor is required")
        if not isinstance(note, str) or len(note) > 1000:
            raise ValueError("Feedback note must be at most 1000 characters")
        record = {
            "feedback_id": str(uuid4()),
            "message_id": message_id,
            "rating": rating,
            "actor": actor.strip(),
            "note": note.strip(),
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        with self._lock:
            self._records.append(record)
            self._records = self._records[-self.MAX_RECORDS:]
            self._persist()
        return dict(record)

    def for_message(self, message_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(item) for item in self._records if item["message_id"] == message_id]

    def calibration_offset(self) -> float:
        """Small bounded global salience correction learned from explicit ratings."""
        with self._lock:
            ratings = [
                1.0 if item["rating"] == "important" else -1.0
                for item in self._records
                if item["rating"] in {"important", "not_important"}
            ]
        if not ratings:
            return 0.0
        # Shrink early feedback toward zero; cap influence so feedback cannot dominate cues.
        return round(max(-0.15, min(0.15, (sum(ratings) / (len(ratings) + 5)) * 0.15)), 3)

    def summary(self) -> dict[str, int | float]:
        with self._lock:
            counts = {key: 0 for key in ("important", "not_important", "accurate", "inaccurate")}
            for item in self._records:
                counts[item["rating"]] += 1
            counts["total"] = len(self._records)
            counts["salience_calibration_offset"] = self.calibration_offset()
            return counts
