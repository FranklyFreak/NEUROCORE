"""Tests exercise real runtime services against isolated temporary SQLite files."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from neurocore.core.runtime import NeuroCore


class RuntimeTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = TemporaryDirectory()
        self.runtime = NeuroCore(Path(self.temp_dir.name))

    def tearDown(self) -> None:
        self.runtime.close()
        self.temp_dir.cleanup()

    def test_initial_graph_contains_registered_components_only(self) -> None:
        snapshot = self.runtime.graph.snapshot()
        registered_ids = {item.component_id for item in self.runtime.registry.all()}
        graph_ids = {item.component_id for item in snapshot.nodes}
        self.assertEqual(graph_ids, registered_ids)
        self.assertEqual(len(snapshot.nodes), len(NeuroCore.COMPONENTS))

    def test_dependencies_are_real_registered_edges(self) -> None:
        snapshot = self.runtime.graph.snapshot()
        expected = {
            (component.component_id, dependency)
            for component in NeuroCore.COMPONENTS
            for dependency in component.dependencies
        }
        actual = {(edge.source_id, edge.target_id) for edge in snapshot.edges}
        self.assertEqual(actual, expected)

    def test_real_component_selection_event_is_persisted(self) -> None:
        component_id = "core.graph_service"
        self.runtime.record_selection(component_id)
        events = self.runtime.store.recent_events(10)
        self.assertTrue(any(
            event["event_type"] == "component.selected"
            and event["source_id"] == component_id
            for event in events
        ))

    def test_semantic_memory_components_are_real_and_registered(self) -> None:
        component_ids = {item.component_id for item in self.runtime.registry.all()}
        self.assertIn("memory.embedding_provider", component_ids)
        self.assertIn("memory.vector_index", component_ids)
        self.assertIn("memory.semantic_memory_service", component_ids)
        snapshot = self.runtime.graph.snapshot("Semantic Memory")
        self.assertEqual({item.component_id for item in snapshot.nodes}, {
            "memory.embedding_provider", "memory.vector_index", "memory.semantic_memory_service",
        })

    def test_area_filter_contains_only_matching_nodes(self) -> None:
        snapshot = self.runtime.graph.snapshot("Persistence")
        self.assertTrue(snapshot.nodes)
        self.assertTrue(all(node.area == "Persistence" for node in snapshot.nodes))


if __name__ == "__main__":
    unittest.main()
