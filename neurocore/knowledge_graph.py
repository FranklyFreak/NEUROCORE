"""Graph projection of persisted concepts and explicitly stored concept relations."""
from __future__ import annotations

import math
from dataclasses import dataclass

from neurocore.knowledge_service import KnowledgeService


@dataclass(frozen=True, slots=True)
class ConceptGraphNode:
    concept_id: str
    canonical_name: str
    description: str
    position: tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class ConceptGraphEdge:
    relation_id: str
    source_concept_id: str
    target_concept_id: str
    relation_type: str


@dataclass(frozen=True, slots=True)
class ConceptGraphSnapshot:
    nodes: tuple[ConceptGraphNode, ...]
    edges: tuple[ConceptGraphEdge, ...]


class ConceptGraphService:
    COMPONENT_ID = "knowledge.concept_graph_service"

    def __init__(self, knowledge: KnowledgeService) -> None:
        self.knowledge = knowledge

    def snapshot(self) -> ConceptGraphSnapshot:
        concepts = self.knowledge.list_concepts(limit=10000)
        ids = {concept.concept_id for concept in concepts}
        count = len(concepts)
        nodes = tuple(
            ConceptGraphNode(concept.concept_id, concept.canonical_name, concept.description,
                             self._position(index, count))
            for index, concept in enumerate(concepts)
        )
        edges = tuple(
            ConceptGraphEdge(item.relation_id, item.source_concept_id,
                             item.target_concept_id, item.relation_type)
            for item in self.knowledge.relations()
            if item.source_concept_id in ids and item.target_concept_id in ids
        )
        return ConceptGraphSnapshot(nodes, edges)

    @staticmethod
    def _position(index: int, count: int) -> tuple[float, float, float]:
        # Layout coordinates only; they do not imply conceptual relationships.
        if count <= 1:
            return (0.0, 0.0, 0.0)
        golden_angle = math.pi * (3.0 - math.sqrt(5.0))
        y = 1.0 - (2.0 * index / (count - 1))
        radius = math.sqrt(max(0.0, 1.0 - y * y))
        angle = golden_angle * index
        return (radius * math.cos(angle) * 4.0, y * 4.0, radius * math.sin(angle) * 4.0)
