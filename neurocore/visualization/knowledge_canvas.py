"""3D visualization of persisted concepts and explicitly stored typed relations."""
from __future__ import annotations

import numpy as np
from vispy import scene
from vispy.color import Color

from neurocore.knowledge_graph import ConceptGraphSnapshot


class ConceptGraphCanvas:
    def __init__(self) -> None:
        self.canvas = scene.SceneCanvas(keys="interactive", bgcolor="#0b1020", show=False,
                                        size=(900, 520), title="Граф понятий NEUROCORE")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.TurntableCamera(fov=45, azimuth=35, elevation=25, distance=12)
        self._edges = scene.visuals.Line(parent=self.view.scene, method="gl", width=1.8,
                                         color=(0.65, 0.55, 0.85, 0.75), connect="segments")
        self._nodes = scene.visuals.Markers(parent=self.view.scene)
        self._labels = scene.visuals.Text("", parent=self.view.scene, color="#dce8ff",
                                          font_size=10, anchor_x="center", anchor_y="bottom")

    @property
    def widget(self):
        return self.canvas.native

    def set_graph(self, snapshot: ConceptGraphSnapshot, selected_id: str | None = None) -> None:
        positions = {node.concept_id: node.position for node in snapshot.nodes}
        edge_positions = []
        for edge in snapshot.edges:
            if edge.source_concept_id in positions and edge.target_concept_id in positions:
                edge_positions.extend((positions[edge.source_concept_id], positions[edge.target_concept_id]))
        if edge_positions:
            self._edges.set_data(pos=np.asarray(edge_positions, dtype=np.float32),
                                 color=(0.65, 0.55, 0.85, 0.75), width=1.8)
        else:
            self._edges.set_data(pos=np.empty((0, 3), dtype=np.float32))
        if snapshot.nodes:
            coords = np.asarray([node.position for node in snapshot.nodes], dtype=np.float32)
            colors, sizes = [], []
            for node in snapshot.nodes:
                colors.append(Color("#ffffff") if node.concept_id == selected_id else Color("#b58be8"))
                sizes.append(19 if node.concept_id == selected_id else 13)
            self._nodes.set_data(pos=coords, face_color=colors, edge_color="#e4d8ff",
                                 edge_width=1, size=np.asarray(sizes))
            self._labels.text = [node.canonical_name for node in snapshot.nodes]
            self._labels.pos = coords + np.asarray([0, 0, 0.16], dtype=np.float32)
        else:
            self._nodes.set_data(pos=np.empty((0, 3), dtype=np.float32))
            self._labels.text = ""
        self.canvas.update()
