"""Shared pure salience ordering used by attention and capacity eviction."""
from __future__ import annotations

from datetime import datetime
from typing import Any


def salience_sort_key(
    *, manual_override: bool, active_work_relevance: bool, priority: float,
    updated_at: str, created_at: str, item_id: str,
) -> tuple[Any, ...]:
    """Return a stable ascending key; a smaller key means higher salience."""
    updated_timestamp = datetime.fromisoformat(updated_at).timestamp()
    return (
        -int(manual_override),
        -int(active_work_relevance),
        -float(priority),
        -updated_timestamp,
        created_at,
        item_id,
    )
