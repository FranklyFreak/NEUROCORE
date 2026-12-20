"""VisPy 3D projection of the real runtime graph."""
from __future__ import annotations

import numpy as np
from vispy import scene
from vispy.color import Color

from neurocore.core.graph import GraphSnapshot
from neurocore.visualization import ru
from neurocore.visualization.camera_controls import (
    CAMERA_KEY_ROTATION_STEP,
    CAMERA_MOUSE_SENSITIVITY,
    CAMERA_MOVE_STEP,
    movement_delta,
)


class _ResponsiveTurntableCamera(scene.TurntableCamera):
    """Turntable camera with doubled mouse-drag rotation sensitivity."""

    def _update_rotation(self, event) -> None:
        mouse_event = event.mouse_event
        p1 = mouse_event.press_event.pos
        p2 = mouse_event.pos
        if self._event_value is None:
            self._event_value = self.azimuth, self.elevation
        self.azimuth = self._event_value[0] - (p2 - p1)[0] * CAMERA_MOUSE_SENSITIVITY
        self.elevation = self._event_value[1] + (p2 - p1)[1] * CAMERA_MOUSE_SENSITIVITY


class GraphCanvas:
    def __init__(self) -> None:
        self.canvas = scene.SceneCanvas(keys="interactive", bgcolor="#0b1020", show=False,
                                        size=(1000, 700), title="Граф NEUROCORE")
        self.view = self.canvas.central_widget.add_view()
        self.view.camera = _ResponsiveTurntableCamera(
            fov=45, azimuth=35, elevation=25, distance=12
        )
        self._camera = self.view.camera
        self.canvas.events.key_press.connect(self._on_key_press)
        try:
            from PySide6.QtCore import Qt
            self.canvas.native.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
            self.canvas.native.setFocus()
        except (ImportError, AttributeError):
            pass
        self._edge_visual = scene.visuals.Line(parent=self.view.scene, method="gl", width=1.5,
                                               color=(0.32, 0.48, 0.68, 0.55), connect="segments")
        self._active_edge_visual = scene.visuals.Line(
            parent=self.view.scene, method="gl", width=3.0,
            color=(0.18, 0.88, 1.0, 0.95), connect="segments",
        )
        self._pulse_visual = scene.visuals.Markers(parent=self.view.scene)
        self._node_visual = scene.visuals.Markers(parent=self.view.scene)
        self._label_visual = scene.visuals.Text("", parent=self.view.scene, color="#dce8ff",
                                                font_size=9, anchor_x="center", anchor_y="bottom")
        self._snapshot: GraphSnapshot | None = None
        self._selected_id: str | None = None

    @property
    def widget(self):
        return self.canvas.native

    def _on_key_press(self, event) -> None:
        key = getattr(event.key, "name", str(event.key)).upper()
        camera = self._camera
        center = np.asarray(camera.center, dtype=float)
        moved = False

        if key in {"W", "A", "S", "D", "Q", "E"}:
            center += np.asarray(movement_delta(key, camera.azimuth, CAMERA_MOVE_STEP))
            moved = True
        elif key in {"LEFT", "ARROWLEFT"}:
            camera.azimuth -= CAMERA_KEY_ROTATION_STEP
            moved = True
        elif key in {"RIGHT", "ARROWRIGHT"}:
            camera.azimuth += CAMERA_KEY_ROTATION_STEP
            moved = True
        elif key in {"UP", "ARROWUP"}:
            camera.elevation = min(89, camera.elevation + CAMERA_KEY_ROTATION_STEP)
            moved = True
        elif key in {"DOWN", "ARROWDOWN"}:
            camera.elevation = max(-89, camera.elevation - CAMERA_KEY_ROTATION_STEP)
            moved = True

        if moved:
            camera.center = tuple(float(value) for value in center)
            self.canvas.update()
        event.handled = True

    def set_graph(self, snapshot: GraphSnapshot, selected_id: str | None = None,
                  active_ids: set[str] | None = None,
                  active_calls: list[dict] | None = None) -> None:
        self._snapshot = snapshot
        self._selected_id = selected_id
        active_ids = active_ids or set()
        positions = {node.component_id: node.position for node in snapshot.nodes}

        edge_positions: list[tuple[float, float, float]] = []
        for edge in snapshot.edges:
            if edge.source_id in positions and edge.target_id in positions:
                edge_positions.extend((positions[edge.source_id], positions[edge.target_id]))
        if edge_positions:
            self._edge_visual.set_data(pos=np.asarray(edge_positions, dtype=np.float32),
                                       color=(0.32, 0.48, 0.68, 0.55), width=1.5)
        else:
            self._edge_visual.set_data(pos=np.empty((0, 3), dtype=np.float32))

        active_calls = active_calls or []
        edge_lookup = {(edge.source_id, edge.target_id) for edge in snapshot.edges}
        pulse_positions = []
        pulse_colors = []
        highlighted_edges = []
        for call in active_calls:
            source_id = call.get("source_id")
            target_id = call.get("target_component_id")
            if (source_id, target_id) not in edge_lookup:
                continue
            start = np.asarray(positions[source_id], dtype=float)
            end = np.asarray(positions[target_id], dtype=float)
            phase = min(1.0, max(0.0, float(call.get("phase", 0.0))))
            pulse_positions.append(start + (end - start) * phase)
            failed = call.get("status") == "failed"
            pulse_colors.append(Color("#ff5c70" if failed else "#8cf7ff"))
            highlighted_edges.extend((start, end))
        if highlighted_edges:
            self._active_edge_visual.set_data(
                pos=np.asarray(highlighted_edges, dtype=np.float32),
                color=(0.18, 0.88, 1.0, 0.95), width=3.0,
            )
        else:
            self._active_edge_visual.set_data(pos=np.empty((0, 3), dtype=np.float32))
        if pulse_positions:
            self._pulse_visual.set_data(
                pos=np.asarray(pulse_positions, dtype=np.float32),
                face_color=pulse_colors, edge_color="#ffffff", edge_width=1.5, size=13,
            )
        else:
            self._pulse_visual.set_data(pos=np.empty((0, 3), dtype=np.float32))

        if snapshot.nodes:
            node_positions = np.asarray([node.position for node in snapshot.nodes], dtype=np.float32)
            face_colors = []
            sizes = []
            for node in snapshot.nodes:
                if node.component_id == selected_id:
                    face_colors.append(Color("#ffffff"))
                    sizes.append(19)
                elif node.component_id in active_ids:
                    face_colors.append(Color("#ffbf69"))
                    sizes.append(16)
                else:
                    face_colors.append(Color("#55b7e8"))
                    sizes.append(11)
            self._node_visual.set_data(pos=node_positions, face_color=face_colors,
                                       edge_color="#d7e9ff", edge_width=1, size=np.asarray(sizes))
            self._label_visual.text = [f"{ru.component_name(node.name)}\n{node.component_id}" for node in snapshot.nodes]
            self._label_visual.pos = node_positions + np.asarray([0, 0, 0.12], dtype=np.float32)
        else:
            self._node_visual.set_data(pos=np.empty((0, 3), dtype=np.float32))
            self._label_visual.text = ""
        self.canvas.update()
