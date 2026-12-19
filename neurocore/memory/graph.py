"""Graph projection of persisted memory items and explicitly stored links."""
from __future__ import annotations

import math
from dataclasses import dataclass

from neurocore.memory.models import MemoryItem, MemoryLink
from neurocore.memory.service import MemoryService


@dataclass(frozen=True, slots=True)
class MemoryGraphNode:
    memory_id: str
    memory_type: str
    content: str
    created_at: str
    tags: tuple[str, ...]
    position: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class MemoryGraphEdge:
    link_id: str
    source_id: str
    target_id: str
    relation_type: str
    relation_kind: str
    strength: float


@dataclass(frozen=True, slots=True)
class MemoryGraphSnapshot:
    nodes: tuple[MemoryGraphNode, ...]
    edges: tuple[MemoryGraphEdge, ...]


class MemoryGraphService:
    COMPONENT_ID = "memory.memory_graph_service"

    def __init__(self, memory: MemoryService) -> None:
        self.memory = memory

    def snapshot(self, memory_type: str | None = None) -> MemoryGraphSnapshot:
        items = self.memory.list(memory_type=memory_type, limit=10000)
        ids = {item.memory_id for item in items}
        count = len(items)
        nodes = tuple(
            MemoryGraphNode(
                memory_id=item.memory_id,
                memory_type=item.memory_type,
                content=item.content,
                created_at=item.created_at,
                tags=item.tags,
                position=self._position(index, count),
            )
            for index, item in enumerate(items)
        )
        links = self.memory.links()
        edges = tuple(
            MemoryGraphEdge(link.link_id, link.source_id, link.target_id,
                            link.relation_type, link.relation_kind, link.strength)
            for link in links if link.source_id in ids and link.target_id in ids
        )
        return MemoryGraphSnapshot(nodes, edges)

    @staticmethod
    def _position(index: int, count: int) -> tuple[float, float, float]:
        # Layout coordinates are derived solely from the current real record count/order.
        # They do not create or imply additional memory relationships.
        if count <= 1:
            return (0.0, 0.0, 0.0)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        y = 1.0 - (2.0 * index / (count - 1))
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        angle = golden_angle * index
        return (radius * math.cos(angle) * 4.0, y * 4.0, radius * math.sin(angle) * 4.0)
