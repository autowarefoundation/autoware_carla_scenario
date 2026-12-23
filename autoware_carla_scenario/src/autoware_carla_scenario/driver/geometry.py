"""Rigid-body primitives for the ``egodriver`` contract.

Re-exported from :mod:`carla_driver_interface.geometry`, which owns them now that
both ends of the contract live in that package; this path stays for existing code.
"""

import math

from carla_driver_interface.geometry import Pose, Trajectory, waypoints_to_proto

__all__ = [
    "POSITION_LIMIT_M",
    "Pose",
    "Trajectory",
    "position_within_limit",
    "waypoints_to_proto",
]

#: The largest magnitude (m) each coordinate of a planned position may have: a
#: plan (a ROS 2 trajectory command, a driver policy's plan) with a point
#: further out is refused, as one with a NaN.  No map comes near it -- CARLA's
#: and Lanelet2's local frames span kilometres, and a UTM northing is below
#: 1e7 m -- and it is commonroad_metrics' bound on a road user's position
#: (``_ACTOR_BOUNDS``, #4075).  It is what keeps the arithmetic from
#: overflowing: a squared distance is at most about 1.6e17 m^2, a segment timed
#: at the slowest timing speed (0.1 m/s) about 2.8e15 us, where a finite
#: position of ``1e303`` used to overflow both (#4088).  It does not bound what
#: a long path costs: without the TSO, Autoware's lateral chain resamples the
#: whole path every 0.1 m, so a point 1e6 m out takes tens of seconds and one
#: 1e7 m out gigabytes of memory (#4089).
POSITION_LIMIT_M: float = 1e8


def position_within_limit(pose: Pose) -> bool:
    """Whether each coordinate of *pose*'s position is finite and at most
    :data:`POSITION_LIMIT_M` in magnitude (a NaN is not)."""
    position = pose.position
    for index in range(3):
        value = float(position[index])
        if not (math.isfinite(value) and abs(value) <= POSITION_LIMIT_M):
            return False
    return True
