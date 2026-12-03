"""A routed walker past the road it stepped onto turns back no more, or to a median (#2852).

The routed twin of #2847 (``test_walk_straight_turn_back.py``): a walker on
CARLA's walker controller, stepped over a road narrower than
``turn_back_within_m``, decided to turn back by its distance from the near
kerb alone.  Standing on the far side, it walked back over the whole road it
had just crossed when a threat came.  Now, past the stretch it stepped onto,
it carries on -- unless another stretch starts within ``turn_back_within_m``
ahead (and at most ``TURN_BACK_AHEAD_MAX_M``): on a median, it turns back to
the median, as to a kerb, and no further back than where it came onto it.

The fakes of ``test_walker_ai_turn_back_arrival.py`` (no CARLA).  Its road
stretches are sampled every metre, so the roads here have their edges on the
half metre, where the samples put them.
"""

from __future__ import annotations

import math
from typing import Any, Callable, Iterator

import pytest

from autoware_carla_scenario.actions import _road_threat
from autoware_carla_scenario.entity import _walker_ai, pedestrian_entity
from autoware_carla_scenario.trajectory.model import ResolvedTrajectory

from .test_walker_ai_turn_back_arrival import _DT_S, _WALKER_ID, _Walker

#: The near carriageway, and the far one across a 2 m median.
_NEAR = (9.5, 13.5)
_FAR = (15.5, 19.5)


@pytest.fixture(autouse=True)
def _forget() -> Iterator[None]:
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()
    yield
    _walker_ai.forget_all()
    _walker_ai._NAVMESH.clear()


def _kinds(
    roads: list[tuple[float, float]], beside: str = "walk", between: str = ""
) -> Callable[[float, float], str]:
    """The map along x: *roads* (open intervals), a walkway before the first,
    *between* (``""``: unmapped, grass) between two and *beside* after the
    last."""

    def kind(x: float, y: float) -> str:
        for start, end in roads:
            if start < x < end:
                return "road"
        if x <= roads[0][0]:
            return "walk"
        if x >= roads[-1][1]:
            return beside
        return between

    return kind


class _Run:
    """How a walk went."""

    def __init__(self) -> None:
        self.turn_backs = 0
        #: Where it was walking back to, at each turn back (x).
        self.back_to: list[float] = []
        #: Where it stood as it turned back (x).
        self.turned_at: list[float] = []
        #: How far back along its walk it might step back then (m).
        self.back_from: list[float] = []
        self.max_x = 0.0
        self.final_x = 0.0


def _walk(
    monkeypatch: pytest.MonkeyPatch,
    kind: Callable[[float, float], str],
    within_m: float,
    threat_from_x: float,
    seconds: float = 30.0,
    length: float = 30.0,
    threat_for_s: float = math.inf,
    standing_too: bool = True,
) -> _Run:
    """Walk a walker *length* m straight along x (cross factor 1) for
    *seconds*, a vehicle threatening it, walking (and *standing_too*:
    standing), from when it is first past *threat_from_x* for
    *threat_for_s*."""
    monkeypatch.setattr(_walker_ai, "_kind_at", kind)
    clock = {"t": 0.0, "from": math.inf}

    def threat(walker: Any, location: Any, turn_back: Any, standing: bool) -> str:
        if float(location.x) > threat_from_x:
            clock["from"] = min(clock["from"], clock["t"])
        since = clock["t"] - clock["from"]
        if standing and not standing_too:
            return ""
        return "vehicle 9 3 m away" if 0.0 <= since <= threat_for_s else ""

    monkeypatch.setattr(_walker_ai, "_threat", threat)
    path = ResolvedTrajectory([0.0, length], [0.0, 0.0], [0.0, 0.0], [None, None])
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
            # Turned back (and, already standing there, maybe back the same
            # tick).
            run.turn_backs += 1
            run.turned_at.append(walker.x)
            run.back_to.append(float(state.back_to.x))
            run.back_from.append(state.back_from)
        back_to = state.back_to
        if not driven:
            pedestrian_entity.steer_walker(
                walker,  # type: ignore[arg-type]
                location,
                path,
                here,
                1.4,
            )
        walker.tick()
        run.max_x = max(run.max_x, walker.x)
    run.final_x = walker.x
    return run


def test_a_threat_before_the_far_kerb_still_turns_the_walker_back(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The fixture's own check: on the road, within turn_back_within_m, it
    # turns back behind the near kerb.
    run = _walk(monkeypatch, _kinds([_NEAR]), 10.0, 12.0, seconds=15.0)
    assert run.turn_backs == 1
    assert run.back_to[0] < _NEAR[0]
    assert run.final_x < _NEAR[0]


@pytest.mark.parametrize(
    ("beside", "threat_from_x"),
    [("walk", _NEAR[1] + 0.3), ("", _NEAR[1] + 0.3), ("", _NEAR[1] + 2.5)],
)
def test_a_walker_across_a_narrow_road_keeps_going(
    monkeypatch: pytest.MonkeyPatch, beside: str, threat_from_x: float
) -> None:
    # A 4 m road, turn_back_within_m 10: on the far side -- a walkway, or
    # unmapped (where it stays stepped) -- a threat does not send it back
    # over the road it has crossed.
    run = _walk(monkeypatch, _kinds([_NEAR], beside=beside), 10.0, threat_from_x)
    assert run.turn_backs == 0
    assert run.final_x > 25.0
    assert _walker_ai._DRIVEN[_WALKER_ID].kerb_here < 0.0


@pytest.mark.parametrize("depth_m", [0.05, 0.2, 0.5, 1.0, 1.9])
def test_a_walker_on_a_median_turns_back_onto_the_median(
    monkeypatch: pytest.MonkeyPatch, depth_m: float
) -> None:
    # The near carriageway crossed, the far one 2 m on: the median is a kerb
    # to turn back to, and it steps back no further than onto it -- not into
    # the carriageway behind.
    roads = [_NEAR, _FAR]
    run = _walk(monkeypatch, _kinds(roads), 10.0, _NEAR[1] + depth_m, seconds=15.0)
    assert run.turn_backs == 1
    turned_at = run.turned_at[0]
    back_to = run.back_to[0]
    assert _NEAR[1] <= back_to <= turned_at
    assert turned_at - back_to <= _road_threat.STEP_BACK_M + 1e-6
    # Waiting there, on the median, the threat lasting.
    driven = _walker_ai._DRIVEN[_WALKER_ID]
    assert driven.waiting_back
    assert _NEAR[1] - 0.1 <= run.final_x < _FAR[0]


def test_a_walker_turned_back_on_a_median_crosses_the_far_carriageway(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The threat gone, it sets off from the median and crosses.
    roads = [_NEAR, _FAR]
    run = _walk(
        monkeypatch,
        _kinds(roads),
        10.0,
        _NEAR[1] + 0.5,
        threat_for_s=5.0,
        seconds=40.0,
    )
    assert run.turn_backs >= 1
    assert all(_NEAR[1] <= back_to for back_to in run.back_to)
    assert run.final_x > 25.0


@pytest.mark.parametrize("beside", ["walk", ""])
def test_a_walker_across_both_carriageways_keeps_going(
    monkeypatch: pytest.MonkeyPatch, beside: str
) -> None:
    # turn_back_within_m 12 reaches from the near kerb to past the far
    # carriageway: across both, it carries on.
    roads = [_NEAR, _FAR]
    run = _walk(monkeypatch, _kinds(roads, beside=beside), 12.0, _FAR[1] + 0.3)
    assert run.turn_backs == 0
    assert run.final_x > 25.0


def test_a_threat_on_the_far_carriageway_turns_back_to_the_median(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    roads = [_NEAR, _FAR]
    run = _walk(monkeypatch, _kinds(roads), 10.0, _FAR[0] + 1.0, seconds=15.0)
    assert run.turn_backs == 1
    assert _NEAR[1] <= run.back_to[0] < _FAR[0]
    assert _NEAR[1] - 0.1 <= run.final_x < _FAR[0]


def test_a_threat_that_comes_back_turns_it_back_onto_the_median_each_time(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Clear as it stands on the median, a threat whenever it walks onto the
    # far carriageway: it turns back again and again, never behind where it
    # came onto the median.
    roads = [_NEAR, _FAR]
    run = _walk(
        monkeypatch,
        _kinds(roads),
        10.0,
        _FAR[0] + 0.5,
        seconds=20.0,
        standing_too=False,
    )
    assert run.turn_backs >= 2
    for back_to, back_from in zip(run.back_to, run.back_from):
        assert back_from >= _NEAR[1]
        assert back_to >= back_from - 1e-6
        assert back_to < _FAR[0]


@pytest.mark.parametrize("kerb", [13.2, 13.8])
@pytest.mark.parametrize("depth_m", [0.05, 0.3])
@pytest.mark.parametrize("beside", ["walk", ""])
def test_a_crossed_road_off_the_sampled_kerb_is_crossed_where_the_map_says(
    monkeypatch: pytest.MonkeyPatch, kerb: float, depth_m: float, beside: str
) -> None:
    # The far kerb off the half metre its samples put it on (13.5): crossed
    # once the map has it off the road -- not while still on it (13.8), nor
    # only later (13.2), turning it back over the whole road.
    kind = _kinds([(_NEAR[0], kerb)], beside=beside)
    run = _walk(monkeypatch, kind, 10.0, kerb + depth_m)
    assert run.turn_backs == 0
    assert run.final_x > 25.0


@pytest.mark.parametrize("kerb", [13.2, 13.8])
@pytest.mark.parametrize("depth_m", [0.05, 0.3])
def test_a_median_off_the_sampled_kerb_is_turned_back_to_off_the_road(
    monkeypatch: pytest.MonkeyPatch, kerb: float, depth_m: float
) -> None:
    # The near carriageway ending off the half metre: on the median, it
    # turns back onto the median -- never behind the near kerb, never left
    # standing in the carriageway behind it.
    kind = _kinds([(_NEAR[0], kerb), _FAR])
    run = _walk(monkeypatch, kind, 10.0, kerb + depth_m, seconds=15.0)
    assert run.turn_backs >= 1
    assert all(back_to >= kerb for back_to in run.back_to)
    assert _walker_ai._DRIVEN[_WALKER_ID].waiting_back
    assert kerb <= run.final_x < _FAR[0]
    assert kind(run.final_x, 0.0) != "road"


@pytest.mark.parametrize("kerb", [13.2, 13.8])
def test_a_threat_on_the_road_short_of_an_off_sample_kerb_still_turns_it_back(
    monkeypatch: pytest.MonkeyPatch, kerb: float
) -> None:
    # Still on the road it stepped onto, though past (13.8) or near (13.2)
    # its sampled end: it turns back behind the near kerb, as before.
    kind = _kinds([(_NEAR[0], kerb), _FAR])
    run = _walk(monkeypatch, kind, 10.0, kerb - 0.25, seconds=20.0)
    assert run.turn_backs == 1
    assert run.back_to[0] < _NEAR[0]
    assert run.final_x < _NEAR[0]


def test_a_road_beyond_the_probe_cap_is_another_street(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # turn_back_within_m 40, the next road 32 m past the first: further than
    # TURN_BACK_AHEAD_MAX_M (30 m), so not a median -- across the first road
    # it keeps going.
    assert _road_threat.TURN_BACK_AHEAD_MAX_M == 30.0
    roads = [_NEAR, (_NEAR[1] + 32.0, _NEAR[1] + 36.0)]
    run = _walk(
        monkeypatch,
        _kinds(roads),
        40.0,
        _NEAR[1] + 0.3,
        length=60.0,
        seconds=20.0,
    )
    assert run.turn_backs == 0
    assert run.final_x > _NEAR[1] + 10.0


def test_a_median_mapped_as_a_walkway_starts_a_fresh_kerb(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A median wide enough to be handed back to the controller: stepped
    # again at the far carriageway, from a kerb of its own, it turns back
    # half a metre behind that kerb (the median reset of the near stretch
    # gone with it).
    roads = [_NEAR, (17.5, 21.5)]
    run = _walk(monkeypatch, _kinds(roads, between="walk"), 10.0, 17.8, seconds=20.0)
    assert run.turn_backs == 1
    assert _NEAR[1] < run.back_to[0] < 17.5


def test_crossed_to_reads_the_stretch_stepped_onto() -> None:
    stretches = [(9.5, 13.5), (15.5, 19.5)]
    assert _walker_ai._crossed_to(stretches, 9.0, 12.0) is None
    assert _walker_ai._crossed_to(stretches, 9.0, 13.6) == (13.5, 15.5)
    assert _walker_ai._crossed_to(stretches, 15.5, 17.0) is None
    assert _walker_ai._crossed_to(stretches, 15.5, 19.6) == (19.5, -1.0)
    assert _walker_ai._crossed_to([], 9.0, 12.0) is None


@pytest.mark.parametrize("far_start", [15.05, 15.2])
@pytest.mark.parametrize("threat_from_x", [15.3, 15.6, 17.0])
def test_a_walker_turned_back_from_the_far_carriageway_stands_on_the_median(
    monkeypatch: pytest.MonkeyPatch, far_start: float, threat_from_x: float
) -> None:
    # The far carriageway starting short of where its samples put it
    # (15.5): turned back from it, the walker stops short of the place it
    # walks back to (by _BACK_REACHED_M) -- still on the median, not just
    # inside the far lane.
    kind = _kinds([_NEAR, (far_start, _FAR[1])])
    run = _walk(monkeypatch, kind, 10.0, threat_from_x, seconds=15.0)
    assert run.turn_backs >= 1
    assert _walker_ai._DRIVEN[_WALKER_ID].waiting_back
    assert run.final_x >= _NEAR[1]
    assert kind(run.final_x, 0.0) != "road"
