"""The smart pedestrian's motion on the generator's frames: a keyframes
file's poses, the walk to its waypoints and the frame number each falls on.

:class:`~autoware_carla_scenario.actions.smart_pedestrian.SmartPedestrianControllerAction`
hands these to the motion generator once it knows the generator's joint order
and frame rate.  Plain arithmetic on the contract's values
(:mod:`~autoware_carla_scenario.pedestrian.contract`), with no grpc, so this
module is checked by Codon; the action, which imports grpc, re-exports every
name.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

from ..pedestrian.contract import PoseKeyframe, RootWaypoint, to_contract
from ..pedestrian.skeleton import Vector


class _Keyframe:
    """One full-body pose of a keyframes file, before the generator's joint
    order and rate are known."""

    time_s: float
    joints: dict[str, Vector]
    root: Optional[tuple[float, float]]
    yaw_deg: Optional[float]

    def __init__(
        self,
        time_s: float,
        joints: dict[str, Vector],
        root: Optional[tuple[float, float]],
        yaw_deg: Optional[float],
    ) -> None:
        self.time_s = time_s
        self.joints = joints
        self.root = root
        self.yaw_deg = yaw_deg

    def contract(
        self, names: Sequence[str], fps: float, start: tuple[float, float, float]
    ) -> PoseKeyframe:
        """The pose in the contract frame, its joints in *names*' order, placed
        at its root (the motion's start pose where it gives none)."""
        missing = [name for name in names if name not in self.joints]
        if missing:
            raise ValueError(
                f"a keyframe at {self.time_s} s lacks joints the generator "
                f"places: {missing}"
            )
        if self.root is None:
            x, y = start[0], start[1]
        else:
            x, y, _ = to_contract(self.root[0], self.root[1], 0.0)
        heading = (
            start[2] if self.yaw_deg is None else to_contract(0.0, 0.0, self.yaw_deg)[2]
        )
        cos, sin = math.cos(heading), math.sin(heading)
        joints = []
        for name in names:
            forward, left, up = self.joints[name]
            joints.append(
                (x + forward * cos - left * sin, y + forward * sin + left * cos, up)
            )
        frame = _frame_at(self.time_s * fps, f"the keyframe at {self.time_s!r} s")
        return PoseKeyframe(frame=frame, joints=tuple(joints))


def _timed_waypoints(
    start: tuple[float, float],
    points: Sequence[tuple[float, float]],
    speed_ms: float,
    fps: float,
) -> list[RootWaypoint]:
    """*points* (CARLA) in the contract frame, each at the frame a walk at
    *speed_ms* from *start* (contract) reaches it."""
    timed: list[RootWaypoint] = []
    x, y = start
    distance = 0.0
    for index, (px, py) in enumerate(points):
        cx, cy, _ = to_contract(px, py, 0.0)
        distance += math.hypot(cx - x, cy - y)
        x, y = cx, cy
        frame = _frame_at(
            distance / speed_ms * fps,
            f"the walk to waypoint {index} ({distance!r} m at speed_ms={speed_ms!r})",
        )
        timed.append(RootWaypoint(frame=frame, x=cx, y=cy))
    return timed


_MAX_FRAME = 2**63 - 1  # the contract's frame numbers are int64


def _frame_at(frames: float, what: str) -> int:
    """*frames* rounded to the generator's frame number *what* falls on.

    A finite time and speed can still make an infinite frame (a subnormal
    speed, points far apart, a time near the largest float) or one past
    int64: int() would raise an OverflowError, protobuf a ValueError of its
    own, when the action starts (#3005).

    Raises:
        ValueError: If *frames* is not finite or rounds past ``2**63 - 1``.
            The error names *what*.
    """
    frame = round(frames) if math.isfinite(frames) else None
    if frame is None or frame > _MAX_FRAME:
        raise ValueError(
            f"smart pedestrian: {what} takes too many frames ({frames!r}: "
            f"not finite or more than {_MAX_FRAME})"
        )
    return int(frame)
