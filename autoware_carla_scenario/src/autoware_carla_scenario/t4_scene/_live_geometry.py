"""The array maths of a live T4Scene: the level rig's rotations from the ego's
poses, and a LiDAR sweep in T4's ``[N, 5]`` layout.

t4_scene.live re-exports every name here under the name it has always had
there.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from ..t4_settings import t4_lidar_points

__all__ = ["_t4_points", "_yaw_rotations"]


def _yaw_rotations(
    poses: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """(N, 3, 3) rotations about z by the yaw of each of (N, 4, 4) *poses*:
    the level rig's axes in the scene's, the pitch and roll left out."""
    yaw = np.arctan2(poses[:, 1, 0], poses[:, 0, 0])
    cos, sin = np.cos(yaw), np.sin(yaw)
    rotations = np.zeros((len(poses), 3, 3))
    rotations[:, 0, 0] = cos
    rotations[:, 0, 1] = -sin
    rotations[:, 1, 0] = sin
    rotations[:, 1, 1] = cos
    rotations[:, 2, 2] = 1.0
    return rotations


def _t4_points(
    points: npt.NDArray[np.float32],
) -> npt.NDArray[np.float32]:
    """``[N, 4]`` ``base_link``-frame x, y, z, intensity in ``[0, 1]`` as T4's ``[N, 5]``:
    intensity on the 0-255 scale, as the T4 dataset's sweeps
    (:func:`~autoware_carla_scenario.t4_settings.t4_lidar_points`), the fifth
    (source-defined) column zero."""
    scaled = t4_lidar_points(points)
    out = np.zeros((len(scaled), 5), dtype=np.float32)
    out[:, :4] = scaled
    return out
