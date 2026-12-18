"""Tests for camera-relative navigation vectors (no rendering or fake graph data)."""
import unittest

from neurocore.visualization.camera_controls import (
    CAMERA_KEY_ROTATION_STEP,
    CAMERA_MOUSE_SENSITIVITY,
    CAMERA_MOVE_STEP,
    movement_delta,
)


class CameraControlTests(unittest.TestCase):
    def assertVectorAlmostEqual(self, actual, expected):
        for actual_value, expected_value in zip(actual, expected):
            self.assertAlmostEqual(actual_value, expected_value, places=7)

    def test_forward_follows_camera_heading_after_half_turn(self):
        self.assertVectorAlmostEqual(movement_delta("W", 0), (0.0, CAMERA_MOVE_STEP, 0.0))
        self.assertVectorAlmostEqual(movement_delta("W", 180), (0.0, -CAMERA_MOVE_STEP, 0.0))

    def test_strafe_follows_camera_heading_after_half_turn(self):
        self.assertVectorAlmostEqual(movement_delta("D", 0), (CAMERA_MOVE_STEP, 0.0, 0.0))
        self.assertVectorAlmostEqual(movement_delta("D", 180), (-CAMERA_MOVE_STEP, 0.0, 0.0))

    def test_forward_and_strafe_are_perpendicular(self):
        for azimuth in (0, 35, 90, 180, 270, 359):
            forward = movement_delta("W", azimuth)
            right = movement_delta("D", azimuth)
            dot = sum(a * b for a, b in zip(forward, right))
            self.assertAlmostEqual(dot, 0.0, places=9)

    def test_move_step_and_rotation_sensitivity(self):
        self.assertAlmostEqual(CAMERA_MOVE_STEP, 0.15)
        self.assertAlmostEqual(CAMERA_KEY_ROTATION_STEP, 10.0)
        self.assertAlmostEqual(CAMERA_MOUSE_SENSITIVITY, 1.0)

    def test_vertical_movement_is_world_vertical(self):
        self.assertVectorAlmostEqual(movement_delta("Q", 137), (0.0, 0.0, -CAMERA_MOVE_STEP))
        self.assertVectorAlmostEqual(movement_delta("E", 137), (0.0, 0.0, CAMERA_MOVE_STEP))


if __name__ == "__main__":
    unittest.main()
