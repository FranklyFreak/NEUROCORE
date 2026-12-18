"""Read model for the live component graph; no synthetic nodes are generated."""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

from neurocore.core.components import ComponentRegistry
from neurocore.storage.sqlite_store import SQLiteStore


@dataclass(frozen=True, slots=True)
class GraphNode:
    component_id: str
    name: str
    area: str
    component_type: str
    description: str
    status: str
    position: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class GraphEdge:
    source_id: str
    target_id: str
    relation_type: str


@dataclass(frozen=True, slots=True)
class GraphSnapshot:
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    areas: tuple[str, ...]


class GraphService:
    """Builds a stable spatial projection from registered components and dependencies."""

    def __init__(self, registry: ComponentRegistry, store: SQLiteStore) -> None:
        self.registry = registry
        self.store = store

    def snapshot(self, area: str | None = None) -> GraphSnapshot:
        components = self.registry.all()
        if area:
            components = tuple(item for item in components if item.area == area)
        components = tuple(sorted(components, key=lambda item: (item.area, item.name, item.component_id)))
        areas = tuple(sorted({item.area for item in self.registry.all()}))
        grouped: dict[str, list[Any]] = {}
        for component in components:
            grouped.setdefault(component.area, []).append(component)

        positions: dict[str, tuple[float, float, float]] = {}
        area_count = max(1, len(areas))
        for area_index, area_name in enumerate(areas):
            group = grouped.get(area_name, [])
            if not group:
                continue
            area_angle = 2.0 * math.pi * area_index / area_count
            center_x = 3.2 * math.cos(area_angle)
            center_y = 3.2 * math.sin(area_angle)
            for index, component in enumerate(group):
                angle = 2.0 * math.pi * index / max(1, len(group))
                radius = 0.65 + 0.12 * len(group)
                positions[component.component_id] = (
                    center_x + radius * math.cos(angle),
                    center_y + radius * math.sin(angle),
                    (area_index - (area_count - 1) / 2) * 0.35,
                )

        nodes = tuple(
            GraphNode(item.component_id, item.name, item.area, item.component_type,
                      item.description, item.status, positions[item.component_id])
            for item in components
        )
        visible_ids = {item.component_id for item in components}
        edges = tuple(
            GraphEdge(item.component_id, dependency, "depends_on")
            for item in components
            for dependency in item.dependencies
            if dependency in visible_ids
        )
        return GraphSnapshot(nodes=nodes, edges=edges, areas=areas)
