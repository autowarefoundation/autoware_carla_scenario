"""The smart pedestrian's motion on the generator's frames
(``actions._smart_pedestrian_frames``).

``_OldKeyframe``, ``_old_timed_waypoints``, ``_old_frame_at`` and
``_OLD_MAX_FRAME`` below are ``actions/smart_pedestrian.py``'s ``_Keyframe``,
``_timed_waypoints``, ``_frame_at`` and ``_MAX_FRAME`` as they were before
they moved into the library check, copied verbatim but for their names.  What
``actions._smart_pedestrian_frames`` has now, and ``actions.smart_pedestrian``
re-exports, must behave the same on every input: the same values, and the
same errors with the same messages.
"""

from __future__ import annotations

import math
import random
from typing import Any, Callable, Optional, Sequence

import pytest

from autoware_carla_scenario.actions import _smart_pedestrian_frames as frames
from autoware_carla_scenario.actions import smart_pedestrian
from autoware_carla_scenario.pedestrian.contract import (
    PoseKeyframe,
    RootWaypoint,
    to_contract,
)
from autoware_carla_scenario.pedestrian.skeleton import Vector

# -- the oracles: actions/smart_pedestrian.py as it was ------------------------


class _OldKeyframe:
    """One full-body pose of a keyframes file, before the generator's joint
    order and rate are known."""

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
        frame = _old_frame_at(self.time_s * fps, f"the keyframe at {self.time_s!r} s")
        return PoseKeyframe(frame=frame, joints=tuple(joints))


def _old_timed_waypoints(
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
        frame = _old_frame_at(
            distance / speed_ms * fps,
            f"the walk to waypoint {index} ({distance!r} m at speed_ms={speed_ms!r})",
        )
        timed.append(RootWaypoint(frame=frame, x=cx, y=cy))
    return timed


_OLD_MAX_FRAME = 2**63 - 1  # the contract's frame numbers are int64


def _old_frame_at(frames: float, what: str) -> int:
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
    if frame is None or frame > _OLD_MAX_FRAME:
        raise ValueError(
            f"smart pedestrian: {what} takes too many frames ({frames!r}: "
            f"not finite or more than {_OLD_MAX_FRAME})"
        )
    return int(frame)


# -- the comparison ------------------------------------------------------------


def test_smart_pedestrian_re_exports_the_checked_helpers() -> None:
    assert smart_pedestrian._Keyframe is frames._Keyframe
    assert smart_pedestrian._timed_waypoints is frames._timed_waypoints
    assert smart_pedestrian._frame_at is frames._frame_at
    assert smart_pedestrian._MAX_FRAME == frames._MAX_FRAME == _OLD_MAX_FRAME


def test_the_docstrings_are_the_old_ones() -> None:
    assert frames._Keyframe.__doc__ == _OldKeyframe.__doc__
    assert frames._Keyframe.contract.__doc__ == _OldKeyframe.contract.__doc__
    assert frames._timed_waypoints.__doc__ == _old_timed_waypoints.__doc__
    assert frames._frame_at.__doc__ == _old_frame_at.__doc__


def _outcome(call: Callable[[], Any]) -> tuple[str, str]:
    """What *call* returns, or the error it raises, as text (a NaN is not
    equal to itself, its repr is)."""
    try:
        return ("value", repr(call()))
    except Exception as error:  # noqa: BLE001 - the error is the outcome
        return (type(error).__name__, str(error))


_SPECIAL = (
    0.0,
    -0.0,
    0.5,
    1.5,
    2.5,
    -2.5,
    1e-320,
    5e-324,
    1e300,
    -1e300,
    1.7976931348623157e308,
    float(2**63),
    float(2**63 - 1024),
    float(2**62),
    -float(2**63),
    math.inf,
    -math.inf,
    math.nan,
)


def _float(rng: random.Random) -> float:
    pick = rng.random()
    if pick < 0.25:
        return rng.choice(_SPECIAL)
    if pick < 0.35:
        return float(rng.randint(-50, 50))
    if pick < 0.45:
        return rng.uniform(-1e20, 1e20)
    return rng.uniform(-50.0, 50.0)


def _number(rng: random.Random) -> Any:
    """Mostly a float, sometimes an int (a keyframes file's JSON can hold
    either)."""
    return rng.randint(-30, 30) if rng.random() < 0.15 else _float(rng)


_NAMES = ("hips", "spine", "head", "l_hand", "r_hand", "l_foot", "r_foot")


def _keyframe_args(rng: random.Random) -> tuple[Any, ...]:
    joints = {
        name: (_number(rng), _number(rng), _number(rng))
        for name in rng.sample(_NAMES, rng.randint(0, len(_NAMES)))
    }
    root = None if rng.random() < 0.4 else (_number(rng), _number(rng))
    yaw = None if rng.random() < 0.4 else _number(rng)
    return (_number(rng), joints, root, yaw)


def _contract_args(rng: random.Random, joints: dict[str, Vector]) -> tuple[Any, ...]:
    if joints and rng.random() < 0.7:
        names = rng.sample(sorted(joints), rng.randint(0, len(joints)))
    else:
        names = rng.sample(_NAMES, rng.randint(0, len(_NAMES)))
    fps = rng.choice((10.0, 20.0, 30.0, 1.0, _float(rng)))
    start = (_number(rng), _number(rng), _number(rng))
    return (tuple(names) if rng.random() < 0.5 else names, fps, start)


@pytest.mark.parametrize("seed", range(8))
def test_keyframe_matches_the_old_code(seed: int) -> None:
    rng = random.Random(20261206 + seed)
    for _ in range(1500):
        args = _keyframe_args(rng)
        old = _OldKeyframe(*args)
        new = frames._Keyframe(*args)
        assert vars(new) == vars(old) or repr(vars(new)) == repr(vars(old))
        for _ in range(3):
            call = _contract_args(rng, args[1])
            assert _outcome(lambda: new.contract(*call)) == _outcome(
                lambda: old.contract(*call)
            ), (args, call)


@pytest.mark.parametrize("seed", range(8))
def test_timed_waypoints_match_the_old_code(seed: int) -> None:
    rng = random.Random(3005 + seed)
    for _ in range(2000):
        start = (_number(rng), _number(rng))
        points = [(_number(rng), _number(rng)) for _ in range(rng.randint(0, 6))]
        speed = rng.choice((1.3, 0.5, 2.0, 1e-320, 5e-324, _float(rng)))
        fps = rng.choice((10.0, 20.0, 30.0, _float(rng)))
        call = (start, tuple(points) if rng.random() < 0.5 else points, speed, fps)
        assert _outcome(lambda: frames._timed_waypoints(*call)) == _outcome(
            lambda: _old_timed_waypoints(*call)
        ), call


@pytest.mark.parametrize("seed", range(4))
def test_frame_at_matches_the_old_code(seed: int) -> None:
    rng = random.Random(2**31 + seed)
    for _ in range(5000):
        value = _number(rng)
        what = rng.choice(("the prompt at 2.0 s", "x", ""))
        assert _outcome(lambda: frames._frame_at(value, what)) == _outcome(
            lambda: _old_frame_at(value, what)
        ), value


@pytest.mark.parametrize(
    "value",
    [*_SPECIAL, float(2**63 - 512), 9.223372036854775e18, 0.49999999999999994],
)
def test_frame_at_matches_the_old_code_at_the_edges(value: float) -> None:
    assert _outcome(lambda: frames._frame_at(value, "w")) == _outcome(
        lambda: _old_frame_at(value, "w")
    )


def test_frame_at_refuses_what_int64_cannot_carry() -> None:
    assert frames._frame_at(2.5, "w") == 2
    assert frames._frame_at(float(2**62), "w") == 2**62
    for value in (math.inf, -math.inf, math.nan, float(2**63)):
        with pytest.raises(ValueError, match="takes too many frames"):
            frames._frame_at(value, "w")
