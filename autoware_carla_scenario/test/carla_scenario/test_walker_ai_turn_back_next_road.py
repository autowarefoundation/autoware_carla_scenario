"""A routed walker that turned back at one road waits and turns back at the next (#4409).

Each way :func:`~autoware_carla_scenario.entity._walker_ai._turns_back` gives
up on a kerb -- the walker has crossed the road, it is too far out to turn
back, or it has turned back for ``KERB_WAIT_MAX_S`` -- left the turn-back's
place behind the kerb (``back_to``) set.  Behind the next road stretch,
``_stepped`` kept a walker with a ``back_to`` stepped, as if it were still on
its way back to that stretch's kerb: it was never handed back to its
controller between the roads, so it skipped the kerb wait at the next road
and, its kerb given up, did not turn back on it either.  Now giving up on a
kerb clears the turn-back, and the walker goes on as on a walk with no
turn-back.

The fakes of ``test_walker_ai_turn_back_arrival.py`` (no CARLA): a 60 m walk
along x, over two roads 26 m apart, mapped as walkway in between.
"""

from __future__ import annotations

import logging
import math
from typing import Any, Iterator, Optional

import pytest

from autoware_carla_scenario.entity import _walker_ai, pedestrian_entity
from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

from .test_walker_ai_turn_back_arrival import _DT_S, _WALKER_ID, _Walker

_ROAD_1 = (9.5, 13.5)
_ROAD_2 = (39.5, 43.5)
#: Where the walk stands between the roads, on the walkway.
_BETWEEN_X = 25.0
#: How long (s) a vehicle threatens the walker at the second road.
_THREAT_2_S = 60.0


@pytest.fixture(autouse=True)
def _forget() -> Iterator[None]:
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()
    yield
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()


def _kind(x: float, y: float) -> str:
    for start, end in (_ROAD_1, _ROAD_2):
        if start < x < end:
            return "road"
    return "walk"


class _Run:
    """How the walk over the two roads went."""

    def __init__(self) -> None:
        #: How many times it turned back at each road.
        self.turn_backs = [0, 0]
        #: Whether it was on its controller, between the roads.
        self.on_controller_between = False
        #: The longest (s) it waited at the second road's kerb.
        self.waited_2 = 0.0
        #: When (s) it first stood on the second road, if ever.
        self.on_road_2_s: Optional[float] = None


def _walk(
    monkeypatch: pytest.MonkeyPatch,
    within_m: float,
    threat_1_s: float,
    seconds: float,
    standing_2: bool = True,
    threat_2_s: float = _THREAT_2_S,
) -> _Run:
    """Walk 60 m along x (cross factor 1) for *seconds*: a vehicle threatens
    the walker as it walks at the first road for the first *threat_1_s*, and
    at the second road for the first *threat_2_s* (and, *standing_2*, at its
    kerb too)."""
    monkeypatch.setattr(_walker_ai, "_kind_at", _kind)
    clock = {"t": 0.0}

    def threat(walker: Any, location: Any, turn_back: Any, standing: bool) -> str:
        x = float(location.x)
        if x < _BETWEEN_X:
            on = not standing and clock["t"] < threat_1_s
        else:
            on = (standing_2 or not standing) and clock["t"] < threat_2_s
        return "vehicle 9 3 m away" if on else ""

    monkeypatch.setattr(_walker_ai, "_threat", threat)
    path = ResolvedTrajectory([0.0, 60.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    walker = _Walker()
    run = _Run()
    here = 0.0
    back_to: Any = None
    for tick in range(int(seconds / _DT_S)):
        clock["t"] = tick * _DT_S
        location = walker.get_location()
        here = path.project(location.x, location.y, near=here)
        driven = _walker_ai.drive(
            walker,  # type: ignore[arg-type]
            path,
            here,
            1.4,
            location,
            1.0,
            (10.0, None, within_m),
        )
        state = _walker_ai._DRIVEN[_WALKER_ID]
        if state.back_to is not None and state.back_to is not back_to:
            run.turn_backs[0 if walker.x < _BETWEEN_X else 1] += 1
        back_to = state.back_to
        if _ROAD_1[1] + 2.0 < walker.x < _ROAD_2[0] - 2.0:
            if state.running and not state.stepping:
                run.on_controller_between = True
        if walker.x > _BETWEEN_X:
            run.waited_2 = max(run.waited_2, state.kerb_waited)
        if run.on_road_2_s is None and walker.x > _ROAD_2[0]:
            run.on_road_2_s = clock["t"]
        if not driven:
            pedestrian_entity.steer_walker(
                walker,  # type: ignore[arg-type]
                location,
                path,
                here,
                1.4,
            )
        walker.tick()
    return run


def test_a_walker_not_turned_back_at_the_first_road_waits_at_the_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fixture's own check: no threat at the first road.
    run = _walk(monkeypatch, 1.0, 0.0, 75.0)
    assert run.turn_backs == [0, 0]
    assert run.on_controller_between
    assert run.waited_2 > 20.0
    assert run.on_road_2_s is not None and run.on_road_2_s >= _THREAT_2_S


@pytest.mark.parametrize(
    ("within_m", "threat_1_s", "seconds", "gives_up", "gives_up_late"),
    [
        # Out of turn_back_within_m on the road, as it crosses.
        (1.0, 12.0, 75.0, "", False),
        # Past the road, turn_back_within_m reaching beyond it.
        (10.0, 12.0, 75.0, "has crossed the road", False),
        # Turned back for KERB_WAIT_MAX_S, the threat lasting: it crosses.
        (1.0, math.inf, 140.0, "crosses after", True),
    ],
    ids=["too-far-out", "crossed", "timeout"],
)
def test_a_walker_turned_back_at_the_first_road_waits_at_the_second(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
    within_m: float,
    threat_1_s: float,
    seconds: float,
    gives_up: str,
    gives_up_late: bool,
) -> None:
    caplog.set_level(logging.INFO, logger=_walker_ai.__name__)
    # Held a minute at the first road, it reaches the second a minute later.
    threat_2_s = _THREAT_2_S + (_walker_ai.KERB_WAIT_MAX_S if gives_up_late else 0.0)
    run = _walk(monkeypatch, within_m, threat_1_s, seconds, threat_2_s=threat_2_s)
    said = caplog.text
    assert run.turn_backs[0] >= 1
    if gives_up:
        assert gives_up in said
    else:
        assert "has crossed the road" not in said and "crosses after" not in said
    # Back on its controller between the roads, as with no turn-back; at the
    # second kerb it waits while the threat lasts and steps off after it.
    assert run.on_controller_between
    assert run.waited_2 > 20.0
    assert run.on_road_2_s is not None and run.on_road_2_s >= threat_2_s
    driven = _walker_ai._DRIVEN[_WALKER_ID]
    assert not driven.turning_back and not driven.waiting_back


def test_a_walker_turned_back_at_the_first_road_turns_back_at_the_second(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Clear as it stands at the second kerb, a threat whenever it walks:
    # it steps off and turns back there, as at the first road.
    run = _walk(monkeypatch, 1.0, 12.0, 50.0, standing_2=False)
    assert run.turn_backs[0] >= 1
    assert run.turn_backs[1] >= 1
    driven = _walker_ai._DRIVEN[_WALKER_ID]
    assert driven.turning_back or driven.waiting_back
    assert driven.back_to is not None and driven.back_to.x < _ROAD_2[0]
