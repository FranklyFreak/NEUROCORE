"""Domain models for real memory records and explicit associations."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any


MEMORY_TYPES = frozenset({"episodic", "semantic"})


@dataclass(frozen=True, slots=True)
class MemoryItem:
    memory_id: str
    memory_type: str
    content: str
    source: str
    created_at: str
    tags: tuple[str, ...]
    metadata: dict[str, Any]
    event_date: str | None = None


@dataclass(frozen=True, slots=True)
class MemoryLink:
    link_id: str
    source_id: str
    target_id: str
    relation_type: str
    rationale: str
    created_at: str
    source: str
    strength: float
    relation_kind: str
    confirmed_use_count: int = 0
    last_confirmed_use_at: str | None = None
