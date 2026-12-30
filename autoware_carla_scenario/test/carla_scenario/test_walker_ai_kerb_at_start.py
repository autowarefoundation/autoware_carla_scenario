"""A routed walker that starts next to the road waits at its kerb (#4454).

A road stretch is stepped from half a sample before it, so a walker whose
walk starts less than about a metre from the road is stepped from its first
tick -- before its controller has started.  The kerb wait was gated, and the
kerb set, on the controller running: such a walker skipped the wait and,
with no kerb behind it, never turned back either -- it walked straight
across against the light and through a threat.  Now the kerb is decided from
where the walker stands: off the road, it waits and turns back as one that
starts further back does; one that sets off on the road still has no kerb.

The fakes of ``test_walker_ai_turn_back_arrival.py`` (no CARLA): a 30 m walk
along x, over a 4 m road starting *start* m ahead.
"""

from __future__ import annotations

from typing import Any, Callable, Iterator, Optional

import pytest
import typesafe_carla.carla as carla

from autoware_carla_scenario.entity import _walker_ai, pedestrian_entity
from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

from .test_walker_ai_turn_back_arrival import _DT_S, _WALKER_ID, _Walker

_ROAD_WIDTH_M = 4.0


@pytest.fixture(autouse=True)
def _forget() -> Iterator[None]:
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()
    yield
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()


class _Light:
    """A traffic light green for the vehicles."""

    id = 7

    def get_state(self) -> int:
        return int(carla.TrafficLightState.Green)


class _Run:
    """How the walk went."""

    def __init__(self) -> None:
        #: The longest (s) it waited at the kerb.
        self.waited = 0.0
        #: When (s) it first stood on the road, if ever.
        self.on_road_s: Optional[float] = None
        #: How many times it turned back.
        self.turn_backs = 0
        #: Its kerb as it first stepped off (``None``: it never did).
        self.kerb_here: Optional[float] = None
        self.x = 0.0


#: A threat by the time (s) and whether it is asked of the walker standing.
_ThreatOf = Callable[[float, bool], bool]


def _walk(
    monkeypatch: pytest.MonkeyPatch,
    start: float,
    seconds: float,
    threat_of: _ThreatOf,
    green: bool = False,
) -> _Run:
    """Walk 30 m along x (cross factor 1, turning back within 3 m) for
    *seconds*, the road from *start* m ahead, a vehicle threatening it by
    *threat_of* and (*green*) the light green for the vehicles."""
    road = (start, start + _ROAD_WIDTH_M)
    monkeypatch.setattr(
        _walker_ai,
        "_kind_at",
        lambda x, y: "road" if road[0] <= x <= road[1] else "walk",
    )
    clock = {"t": 0.0}

    def threat(walker: Any, location: Any, turn_back: Any, standing: bool) -> str:
        return "vehicle 9 3 m away" if threat_of(clock["t"], standing) else ""

    monkeypatch.setattr(_walker_ai, "_threat", threat)
    if green:
        monkeypatch.setattr(_walker_ai, "_nearest_light", lambda world, at: _Light())
    path = ResolvedTrajectory([0.0, 30.0], [0.0, 0.0], [0.0, 0.0], [None, None])
    walker = _Walker()
    run = _Run()
    here = 0.0
    turning = False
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
            (10.0, None, 3.0),
        )
        state = _walker_ai._DRIVEN[_WALKER_ID]
        run.waited = max(run.waited, state.kerb_waited)
        if state.stepping and run.kerb_here is None:
            run.kerb_here = state.kerb_here
        if state.turning_back and not turning:
            run.turn_backs += 1
        turning = state.turning_back
        if not driven:
            pedestrian_entity.steer_walker(
                walker,  # type: ignore[arg-type]
                location,
                path,
                here,
                1.4,
            )
        walker.tick()
        if run.on_road_s is None and walker.x > road[0]:
            run.on_road_s = clock["t"]
    run.x = walker.x
    return run


def _always(since_s: float, standing: bool) -> bool:
    return True


def _never(since_s: float, standing: bool) -> bool:
    return False


@pytest.mark.parametrize("start", [0.8, 0.3, 1.2, 3.0])
def test_a_walker_next_to_the_road_waits_at_the_kerb_for_a_threat(
    monkeypatch: pytest.MonkeyPatch, start: float
) -> None:
    run = _walk(monkeypatch, start, 20.0, _always)
    assert run.waited > 15.0
    assert run.on_road_s is None
    assert run.x <= start


def test_a_walker_next_to_the_road_waits_at_the_kerb_for_the_light(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    run = _walk(monkeypatch, 0.3, 20.0, _never, green=True)
    assert run.waited > 15.0
    assert run.on_road_s is None
    assert run.x <= 0.3


def test_a_walker_next_to_the_road_steps_off_once_the_way_is_clear(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A threat as it stands for 5 s: it waits, steps off after it from the
    # kerb where it stands, and crosses.
    run = _walk(monkeypatch, 0.8, 30.0, lambda t, standing: t < 5.0)
    assert 4.0 < run.waited < 6.0
    assert run.kerb_here is not None and run.kerb_here >= 0.0
    assert run.on_road_s is not None and run.on_road_s >= 5.0
    assert run.x > 0.8 + _ROAD_WIDTH_M


def test_a_walker_next_to_the_road_turns_back_from_a_threat(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Clear as it stands at the kerb, a threat whenever it walks: off the
    # kerb it turns back, as one starting further back does.
    run = _walk(monkeypatch, 0.8, 20.0, lambda t, standing: not standing)
    assert run.kerb_here is not None and run.kerb_here >= 0.0
    assert run.turn_backs >= 1
    assert run.x < 0.8 + 3.0  # held within turn_back_within_m of the kerb


def test_a_walker_set_off_on_the_road_has_no_kerb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Standing on the road from the start (the road from 1 m behind it): it
    # sets off at once, with no kerb behind it to wait at or turn back to.
    run = _walk(monkeypatch, -1.0, 20.0, _always)
    assert run.waited == 0.0
    assert run.kerb_here == -1.0
    assert run.turn_backs == 0
    assert run.x > -1.0 + _ROAD_WIDTH_M
