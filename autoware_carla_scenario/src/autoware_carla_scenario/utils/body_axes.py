"""The axes of a turned body, as Unreal turns one."""

from __future__ import annotations

import math

__all__ = ["Vector", "body_axes"]

Vector = tuple[float, float, float]


def body_axes(
    pitch_deg: float, yaw_deg: float, roll_deg: float
) -> tuple[Vector, Vector, Vector]:
    """Unreal's ``FRotationMatrix`` rows: the body's forward, right and up
    axes in CARLA's world.  A positive pitch lifts the nose whatever the
    client: the ``ue5-dev`` one's ``Transform.get_forward_vector()`` and the
    like turn it the other way."""
    p, y, r = math.radians(pitch_deg), math.radians(yaw_deg), math.radians(roll_deg)
    sp, cp = math.sin(p), math.cos(p)
    sy, cy = math.sin(y), math.cos(y)
    sr, cr = math.sin(r), math.cos(r)
    forward = (cp * cy, cp * sy, sp)
    right = (sr * sp * cy - cr * sy, sr * sp * sy + cr * cy, -sr * cp)
    up = (-(cr * sp * cy + sr * sy), cy * sr - cr * sp * sy, cr * cp)
    return forward, right, up
