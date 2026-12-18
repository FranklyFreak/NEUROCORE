"""Camera movement math independent from the rendering backend."""
from __future__ import annotations

import math

CAMERA_MOVE_STEP = 0.15
CAMERA_KEY_ROTATION_STEP = 10.0
CAMERA_MOUSE_SENSITIVITY = 1.0


def movement_delta(key: str, azimuth_degrees: float,
                   step: float = CAMERA_MOVE_STEP) -> tuple[float, float, float]:
    """Return a world-space movement vector relative to the camera heading.

    The horizontal forward direction follows the TurntableCamera convention:
    at azimuth 0 the camera looks along +Y. Left/right remain perpendicular
    to forward, including after a half-turn.
    """
    normalized_key = key.upper()
    angle = math.radians(azimuth_degrees)
    forward_x = -math.sin(angle)
    forward_y = math.cos(angle)
    right_x = math.cos(angle)
    right_y = math.sin(angle)

    if normalized_key == "W":
        return forward_x * step, forward_y * step, 0.0
    if normalized_key == "S":
        return -forward_x * step, -forward_y * step, 0.0
    if normalized_key == "A":
        return -right_x * step, -right_y * step, 0.0
    if normalized_key == "D":
        return right_x * step, right_y * step, 0.0
    if normalized_key == "Q":
        return 0.0, 0.0, -step
    if normalized_key == "E":
        return 0.0, 0.0, step
    return 0.0, 0.0, 0.0
