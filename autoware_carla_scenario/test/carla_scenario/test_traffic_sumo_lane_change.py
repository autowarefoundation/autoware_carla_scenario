"""The SUMO backend's lane-change record (``traffic.sumo.lane_change``).

``_OldLaneChangeRequest`` and the ``_OLD_*`` constants below are
``traffic/sumo/backend.py``'s ``_LaneChangeRequest``,
``_CROSSING_MAX_LATERAL_SPEED_MPS`` and ``_CROSSING_LATERAL_ACCEL_MPS2`` as
they were before they moved into the library check, copied verbatim but for
their names (and a comment's non-ASCII superscript).  What
``traffic.sumo.lane_change`` has now must do the same: hold the same values,
and build a record with the same attributes, of the same types, from the same
arguments.  The new class also declares its attributes at class level: bare
annotations, which assign nothing.
"""

from __future__ import annotations

import inspect
import math
import random
from typing import Any

from autoware_carla_scenario.traffic.base import LaneChangeDirection
from autoware_carla_scenario.traffic.sumo import backend, lane_change

# -- the oracle: traffic/sumo/backend.py as it was -----------------------------

#: Lateral limits of a stretched crossing, m/s and m/s^2: high enough that its
#: length is what sets how fast it crosses (a vehicle's own default to 1 m/s).
_OLD_CROSSING_MAX_LATERAL_SPEED_MPS = 10.0
_OLD_CROSSING_LATERAL_ACCEL_MPS2 = 100.0


class _OldLaneChangeRequest:
    """A lane change asked for at a given place or over a given length, carried
    out a step at a time by :meth:`SumoTrafficBackend.tick`."""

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


# -- helpers -------------------------------------------------------------------


def _typed(value: Any) -> Any:
    """*value* with its type, NaN made comparable."""
    if isinstance(value, float) and math.isnan(value):
        return (float, "nan")
    return (type(value), value)


def _state(request: object) -> dict[str, Any]:
    return {name: _typed(value) for name, value in vars(request).items()}


def _number(rng: random.Random) -> Any:
    return rng.choice(
        [
            0.0,
            -0.0,
            1.0,
            -1.0,
            rng.uniform(-1e3, 1e3),
            rng.uniform(-1e-6, 1e-6),
            float("inf"),
            float("-inf"),
            float("nan"),
            rng.randint(-5, 500),
        ]
    )


def _arguments(rng: random.Random) -> tuple[Any, ...]:
    sumo_id = rng.choice(["veh0", "", "ego#1", "carla#42", "x" * rng.randint(1, 20)])
    return (
        sumo_id,
        rng.choice(list(LaneChangeDirection)),
        _number(rng),
        _number(rng),
        _number(rng),
        rng.choice([0, 1, 256, 0b011001010101, 1621, rng.randint(-1, 4095)]),
    )


# -- examples ------------------------------------------------------------------


def test_backend_re_exports_the_checked_names() -> None:
    assert backend._LaneChangeRequest is lane_change._LaneChangeRequest
    assert (
        backend._CROSSING_MAX_LATERAL_SPEED_MPS
        is lane_change._CROSSING_MAX_LATERAL_SPEED_MPS
    )
    assert (
        backend._CROSSING_LATERAL_ACCEL_MPS2 is lane_change._CROSSING_LATERAL_ACCEL_MPS2
    )


def test_constants_are_unchanged() -> None:
    assert _typed(lane_change._CROSSING_MAX_LATERAL_SPEED_MPS) == _typed(
        _OLD_CROSSING_MAX_LATERAL_SPEED_MPS
    )
    assert _typed(lane_change._CROSSING_LATERAL_ACCEL_MPS2) == _typed(
        _OLD_CROSSING_LATERAL_ACCEL_MPS2
    )


def test_signature_and_docstring_are_unchanged() -> None:
    new, old = lane_change._LaneChangeRequest, _OldLaneChangeRequest
    assert str(inspect.signature(new.__init__)) == str(inspect.signature(old.__init__))
    assert new.__doc__ == old.__doc__


def test_a_new_request_has_not_started() -> None:
    request = lane_change._LaneChangeRequest(
        "veh0", LaneChangeDirection.LEFT, 10.0, 30.0, 5.0, 1621
    )
    assert request.sumo_id == "veh0"
    assert request.direction is LaneChangeDirection.LEFT
    assert request.started is False
    assert request.target_lane == -1
    assert request.max_lateral_speed == -1.0
    assert request.lateral_accel == ""
    assert request.slowed is False


def test_class_annotations_assign_nothing() -> None:
    cls = lane_change._LaneChangeRequest
    for name in cls.__annotations__:
        assert name not in vars(cls), name
    request = cls("veh0", LaneChangeDirection.RIGHT, 0.0, 0.0, 0.0, 0)
    assert set(cls.__annotations__) == set(vars(request))


# -- the differential test -----------------------------------------------------


def test_matches_the_old_record_on_seeded_arguments() -> None:
    rng = random.Random(20261206)
    for _ in range(5000):
        args = _arguments(rng)
        new = lane_change._LaneChangeRequest(*args)
        old = _OldLaneChangeRequest(*args)
        assert list(vars(new)) == list(vars(old)), args
        assert _state(new) == _state(old), args
        assert new.direction is old.direction


def test_matches_the_old_record_through_keywords() -> None:
    rng = random.Random(7)
    names = [
        "sumo_id",
        "direction",
        "start_after_m",
        "length_m",
        "from_m",
        "lane_change_mode",
    ]
    for _ in range(1000):
        kwargs = dict(zip(names, _arguments(rng)))
        assert _state(lane_change._LaneChangeRequest(**kwargs)) == _state(
            _OldLaneChangeRequest(**kwargs)
        )


def test_refuses_the_same_wrong_calls() -> None:
    calls: list[tuple[tuple[Any, ...], dict[str, Any]]] = [
        ((), {}),
        (("veh0",), {}),
        (("veh0", LaneChangeDirection.LEFT, 1.0, 2.0, 3.0), {}),
        (("veh0", LaneChangeDirection.LEFT, 1.0, 2.0, 3.0, 4, 5), {}),
        (("veh0", LaneChangeDirection.LEFT, 1.0, 2.0, 3.0, 4), {"sumo_id": "x"}),
        (("veh0", LaneChangeDirection.LEFT, 1.0, 2.0, 3.0, 4), {"other": 1}),
    ]
    for args, kwargs in calls:
        errors: list[str | None] = []
        for cls in (lane_change._LaneChangeRequest, _OldLaneChangeRequest):
            try:
                cls(*args, **kwargs)
            except TypeError as exc:
                errors.append(str(exc).replace(cls.__qualname__, "<cls>"))
            else:  # pragma: no cover - a call both refuse
                errors.append(None)
        assert errors[0] is not None
        assert errors[0] == errors[1], (args, kwargs)
