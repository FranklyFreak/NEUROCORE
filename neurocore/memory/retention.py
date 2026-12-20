"""Conservative age-based memory retention; preview first, archive only explicitly."""
from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any


class MemoryRetentionService:
    COMPONENT_ID = "memory.retention"
    PROTECTED_TAGS = frozenset({"user_confirmed", "dialogue_intake", "pinned", "protected"})

    def __init__(self, memory, runtime) -> None:
        self.memory = memory
        self.runtime = runtime

    def preview(
        self, *, older_than_days: int = 30, importance_below: float = 0.25,
        limit: int = 5000,
    ) -> dict[str, Any]:
        if not isinstance(older_than_days, int) or not 1 <= older_than_days <= 36500:
            raise ValueError("older_than_days must be between 1 and 36500")
        if isinstance(importance_below, bool) or not isinstance(importance_below, (int, float)) or not 0 <= importance_below <= 1:
            raise ValueError("importance_below must be between 0 and 1")
        if not isinstance(limit, int) or not 1 <= limit <= 10000:
            raise ValueError("limit must be between 1 and 10000")
        cutoff = datetime.now(timezone.utc) - timedelta(days=older_than_days)
        candidates = []
        cursor = None
        examined = 0
        while examined < limit:
            page = self.runtime.store.list_memories_page(
                after_memory_id=cursor, limit=min(500, limit - examined),
            )
            if not page:
                break
            for item in page:
                examined += 1
                cursor = item.memory_id
                try:
                    created = datetime.fromisoformat(item.created_at.replace("Z", "+00:00"))
                    if created.tzinfo is None:
                        created = created.replace(tzinfo=timezone.utc)
                except (ValueError, AttributeError):
                    continue
                metadata = item.metadata if isinstance(item.metadata, dict) else {}
                score = metadata.get("importance_score", metadata.get("importance"))
                if (
                    created < cutoff
                    and isinstance(score, (int, float)) and not isinstance(score, bool)
                    and 0 <= score < importance_below
                    and not (self.PROTECTED_TAGS.intersection(item.tags))
                    and not metadata.get("retention_protected", False)
                ):
                    candidates.append({
                        "memory_id": item.memory_id,
                        "memory_type": item.memory_type,
                        "created_at": item.created_at,
                        "importance_score": float(score),
                        "content_preview": item.content[:160],
                    })
            if len(page) < min(500, limit - (examined - len(page))):
                break
        return {
            "cutoff": cutoff.isoformat(),
            "older_than_days": older_than_days,
            "importance_below": float(importance_below),
            "examined": examined,
            "candidate_count": len(candidates),
            "candidates": candidates,
            "policy": "preview_only_no_automatic_deletion",
        }

    def archive_candidates(
        self, memory_ids: list[str], *, actor: str = "user:desktop_interface",
        older_than_days: int = 30, importance_below: float = 0.25,
    ) -> dict[str, Any]:
        if not isinstance(memory_ids, list) or not 1 <= len(memory_ids) <= 500:
            raise ValueError("Provide 1..500 explicit memory IDs")
        if any(not isinstance(x, str) or not x.strip() for x in memory_ids):
            raise ValueError("Memory IDs must be non-empty strings")
        if len(set(memory_ids)) != len(memory_ids):
            raise ValueError("Memory IDs must be unique")
        preview = self.preview(
            older_than_days=older_than_days,
            importance_below=importance_below,
            limit=10000,
        )
        eligible = {item["memory_id"] for item in preview["candidates"]}
        if not set(memory_ids).issubset(eligible):
            raise ValueError("Every selected memory must still satisfy the current retention preview")
        archived = []
        for memory_id in memory_ids:
            self.memory.archive(memory_id, actor=actor)
            archived.append(memory_id)
        self.runtime.emit(
            "memory.retention_archived", self.COMPONENT_ID,
            "Пользователь подтвердил архивирование устаревших воспоминаний",
            {"memory_ids": archived, "actor": actor},
        )
        return {"status": "archived", "memory_ids": archived, "count": len(archived)}
