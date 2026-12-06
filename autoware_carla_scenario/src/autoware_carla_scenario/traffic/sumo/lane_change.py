"""A lane change the SUMO backend was asked for, as it carries it out.

:class:`_LaneChangeRequest` is what :meth:`.backend.SumoTrafficBackend.
change_lane` keeps of a lane change asked for at a given place or over a
given length, and the lateral limits a stretched crossing is given while it
lasts (:data:`_CROSSING_MAX_LATERAL_SPEED_MPS`,
:data:`_CROSSING_LATERAL_ACCEL_MPS2`).  A plain record that imports neither
simulator, so that the library check compiles it; :mod:`.backend`
re-exports each name.
"""

from __future__ import annotations

from ..base import LaneChangeDirection

#: Lateral limits of a stretched crossing, m/s and m/s²: high enough that its
#: length is what sets how fast it crosses (a vehicle's own default to 1 m/s).
_CROSSING_MAX_LATERAL_SPEED_MPS = 10.0
_CROSSING_LATERAL_ACCEL_MPS2 = 100.0


class _LaneChangeRequest:
    """A lane change asked for at a given place or over a given length, carried
    out a step at a time by :meth:`SumoTrafficBackend.tick`."""

    sumo_id: str
    direction: LaneChangeDirection
    start_after_m: float
    length_m: float
    from_m: float
    lane_change_mode: int
    started: bool
    target_lane: int
    across_m: float
    start_offset_m: float
    max_lateral_speed: float
    lateral_accel: str
    slowed: bool

    def __init__(
        self,
        sumo_id: str,
        direction: LaneChangeDirection,
        start_after_m: float,
        length_m: float,
        from_m: float,
        lane_change_mode: int,
    ) -> None:
        self.sumo_id = sumo_id
        self.direction = direction
        self.start_after_m = start_after_m
        self.length_m = length_m
        #: The vehicle's odometer when asked; when crossing started, once it has.
        self.from_m = from_m
        #: Its own lane-change mode, to be given back.
        self.lane_change_mode = lane_change_mode
        self.started = False
        self.target_lane = -1
        #: From the centre of the lane it leaves to that of the one it goes to,
        #: positive towards the higher lane index (to the left; to the right
        #: in a left-hand-traffic network), as SUMO's lateral position, m.
        self.across_m = 0.0
        #: Where it started, from the centre of the lane it goes to, the same
        #: way positive, m.
        self.start_offset_m = 0.0
        #: Its own lateral limits, to be given back; negative, empty: none kept.
        self.max_lateral_speed = -1.0
        self.lateral_accel = ""
        #: Slowed for something in the way, so to be given its speed back.
        self.slowed = False
