"""3D view of persisted memory records and explicitly persisted associations."""
from __future__ import annotations

import numpy as np
from vispy import scene
from vispy.color import Color

from neurocore.memory.graph import MemoryGraphSnapshot
from neurocore.visualization import ru


class MemoryGraphCanvas:
    def __init__(self) -> None:
        self.canvas = scene.SceneCanvas(keys="interactive", bgcolor="#0b1020", show=False,
                                        size=(900, 600), title="Граф воспоминаний NEUROCORE")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = scene.TurntableCamera(fov=45, azimuth=35, elevation=25, distance=12)
        self._edges = scene.visuals.Line(parent=self.view.scene, method="gl", width=1.7,
                                         color=(0.45, 0.62, 0.82, 0.7), connect="segments")
        self._nodes = scene.visuals.Markers(parent=self.view.scene)
        self._labels = scene.visuals.Text("", parent=self.view.scene, color="#dce8ff",
                                          font_size=9, anchor_x="center", anchor_y="bottom")
        self._edge_labels = scene.visuals.Text("", parent=self.view.scene, color="#aabbd4",
                                               font_size=8, anchor_x="center", anchor_y="center")

    @property
    def widget(self):
        return self.canvas.native

    def set_graph(self, snapshot: MemoryGraphSnapshot, selected_ids: set[str] | None = None) -> None:
        selected_ids = selected_ids or set()
        positions = {node.memory_id: node.position for node in snapshot.nodes}
        edge_positions = []
        edge_label_positions = []
        edge_label_text = []
        for edge in snapshot.edges:
            if edge.source_id in positions and edge.target_id in positions:
                source = np.asarray(positions[edge.source_id], dtype=np.float32)
                target = np.asarray(positions[edge.target_id], dtype=np.float32)
                edge_positions.extend((source, target))
                edge_label_positions.append((source + target) / 2.0)
                edge_label_text.append(ru.association_kind(edge.relation_kind))
        if edge_positions:
            self._edges.set_data(pos=np.asarray(edge_positions, dtype=np.float32),
                                 color=(0.45, 0.62, 0.82, 0.7), width=1.7)
        else:
            self._edges.set_data(pos=np.empty((0, 3), dtype=np.float32))
        if edge_label_text:
            self._edge_labels.text = edge_label_text
            self._edge_labels.pos = np.asarray(edge_label_positions, dtype=np.float32)
        else:
            self._edge_labels.text = ""
        if snapshot.nodes:
            coords = np.asarray([node.position for node in snapshot.nodes], dtype=np.float32)
            colors, sizes = [], []
            for node in snapshot.nodes:
                if node.memory_id in selected_ids:
                    colors.append(Color("#ffffff")); sizes.append(18)
                elif node.memory_type == "episodic":
                    colors.append(Color("#55b7e8")); sizes.append(12)
                else:
                    colors.append(Color("#b58be8")); sizes.append(12)
            self._nodes.set_data(pos=coords, face_color=colors, edge_color="#d7e9ff",
                                 edge_width=1, size=np.asarray(sizes))
            self._labels.text = [f"{ru.memory_type(n.memory_type)}\n{n.memory_id[:8]}" for n in snapshot.nodes]
            self._labels.pos = coords + np.asarray([0, 0, 0.14], dtype=np.float32)
        else:
            self._nodes.set_data(pos=np.empty((0, 3), dtype=np.float32))
            self._labels.text = ""
        self.canvas.update()
