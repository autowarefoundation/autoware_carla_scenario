"""Which way out of a junction a turn takes."""

from __future__ import annotations

import logging
import math
from types import SimpleNamespace

import pytest

from autoware_carla_scenario.traffic import TurnDirection
from autoware_carla_scenario.traffic.traffic_manager import (
    TrafficManagerBackend,
    _clear_of_other_branches,
    _pick_branch,
    compute_turn_route,
)


def _wp(yaw: float) -> SimpleNamespace:
    return SimpleNamespace(transform=SimpleNamespace(rotation=SimpleNamespace(yaw=yaw)))


# Heading east (yaw 0); CARLA's yaw grows clockwise seen from above, so a
# left turn ends at -90 and a right turn at +90.
_BRANCHES = {
    "left": [_wp(0.0), _wp(-88.0)],
    "straight": [_wp(0.0), _wp(3.0)],
    "right": [_wp(0.0), _wp(91.0)],
}


# A U-turn is no backend's to pick: TurnAction lays its path itself (#3608).
@pytest.mark.parametrize(
    "direction", [d for d in TurnDirection if d is not TurnDirection.U_TURN]
)
def test_each_direction_takes_its_own_way_out(direction: TurnDirection) -> None:
    picked = _pick_branch(_wp(0.0), list(_BRANCHES.values()), direction)
    assert picked is _BRANCHES[direction.value]


def test_a_slanted_junctions_turn_is_still_a_turn() -> None:
    # A junction meeting the road at an angle: its left turn is 65 deg, its
    # straight way bends 20 deg right (#3866).
    left = [_wp(0.0), _wp(-65.0)]
    straight = [_wp(0.0), _wp(20.0)]
    branches = [straight, left]
    assert _pick_branch(_wp(0.0), branches, TurnDirection.LEFT) is left
    assert _pick_branch(_wp(0.0), branches, TurnDirection.STRAIGHT) is straight
    assert _pick_branch(_wp(0.0), branches, TurnDirection.RIGHT) is None


@pytest.mark.parametrize(
    ("direction", "offered"),
    [
        # A lane that goes straight on and right only.
        (TurnDirection.LEFT, (2.0, 89.0)),
        # A T-junction's stem: left and right, nothing straight on.
        (TurnDirection.STRAIGHT, (-90.0, 90.0)),
        # Straight on and a U-turn.
        (TurnDirection.LEFT, (0.0, 180.0)),
    ],
)
def test_a_direction_the_junction_does_not_offer_is_refused(
    direction: TurnDirection, offered: tuple[float, ...]
) -> None:
    branches = [[_wp(0.0), _wp(yaw)] for yaw in offered]
    assert _pick_branch(_wp(0.0), branches, direction) is None


def test_the_entry_heading_is_what_the_turn_is_measured_from() -> None:
    # Heading south-west (yaw 170): left ends near 80, across the wrap.
    left = [_wp(170.0), _wp(82.0)]
    straight = [_wp(170.0), _wp(-178.0)]
    branches = [left, straight]
    assert _pick_branch(_wp(170.0), branches, TurnDirection.LEFT) is left
    assert _pick_branch(_wp(170.0), branches, TurnDirection.STRAIGHT) is straight
    assert _pick_branch(_wp(170.0), branches, TurnDirection.RIGHT) is None


@pytest.mark.parametrize(
    ("offered", "direction", "taken"),
    [
        # A highway off-ramp bearing 25 deg right: SUMO's ``R``.
        ((0.0, 25.0), TurnDirection.RIGHT, 25.0),
        ((0.0, 25.0), TurnDirection.STRAIGHT, 0.0),
        ((0.0, 25.0), TurnDirection.LEFT, None),
        # A turn pocket splitting off 12 deg left: SUMO's ``L``.
        ((-12.0, 0.0, 90.0), TurnDirection.LEFT, -12.0),
        ((-12.0, 0.0, 90.0), TurnDirection.STRAIGHT, 0.0),
        ((-12.0, 0.0, 90.0), TurnDirection.RIGHT, 90.0),
        # An acute left of 140 deg: SUMO's ``l``, short of a turnaround.
        ((0.0, -140.0), TurnDirection.LEFT, -140.0),
        # A symmetric Y-fork: the left leg is straight on (SUMO's ``s``), the
        # right one a partial right (``R``).
        ((30.0, -30.0), TurnDirection.STRAIGHT, -30.0),
        ((30.0, -30.0), TurnDirection.RIGHT, 30.0),
        ((30.0, -30.0), TurnDirection.LEFT, None),
        # A near-symmetric one likewise, within 5 deg ...
        ((-20.0, 18.0), TurnDirection.STRAIGHT, -20.0),
        ((-20.0, 18.0), TurnDirection.RIGHT, 18.0),
        # ... but beyond it the straighter leg is straight on.
        ((-25.0, 20.0), TurnDirection.STRAIGHT, 20.0),
        ((-25.0, 20.0), TurnDirection.LEFT, -25.0),
        # Of legs within a few degrees of each other, the left one is
        # straight on.
        ((-2.0, 3.0, 88.0), TurnDirection.STRAIGHT, -2.0),
        ((-2.0, 3.0, 88.0), TurnDirection.LEFT, None),
        ((-2.0, 3.0, 88.0), TurnDirection.RIGHT, 88.0),
        # Of two lefts, the one nearer a 90 deg turn.
        ((0.0, -50.0, -100.0), TurnDirection.LEFT, -100.0),
        # A turnaround is no turn.
        ((0.0, -170.0), TurnDirection.LEFT, None),
        # Legs going the straight one's way -- another lane through the
        # junction beside it -- are straight on, not turns.
        ((0.0, 0.0), TurnDirection.RIGHT, None),
        ((0.0, 0.0), TurnDirection.LEFT, None),
        ((0.0, 0.0), TurnDirection.STRAIGHT, 0.0),
        ((-0.0, -0.0), TurnDirection.RIGHT, None),
        ((-0.0, -0.0), TurnDirection.LEFT, None),
        ((0.0, -3.0, -90.0), TurnDirection.RIGHT, None),
        ((0.0, -3.0, -90.0), TurnDirection.LEFT, -90.0),
        ((0.0, -3.0, -90.0), TurnDirection.STRAIGHT, -3.0),
        ((-4.0, 0.0), TurnDirection.RIGHT, None),
        ((0.0, -2.0), TurnDirection.RIGHT, None),
        ((0.0, 3.0), TurnDirection.RIGHT, None),
        ((-1.6, -1.6, 90.0), TurnDirection.LEFT, None),
        ((-1.6, -1.6, 90.0), TurnDirection.RIGHT, 90.0),
    ],
)
def test_ways_out_are_classed_about_as_netconvert_labels_them(
    offered: tuple[float, ...], direction: TurnDirection, taken: float | None
) -> None:
    branches = [[_wp(0.0), _wp(yaw)] for yaw in offered]
    picked = _pick_branch(_wp(0.0), branches, direction)
    if taken is None:
        assert picked is None
    else:
        assert picked is not None and picked[-1].transform.rotation.yaw == taken


class _Loc:
    def __init__(self, x: float, y: float) -> None:
        self.x, self.y, self.z = x, y, 0.0

    def distance(self, other: "_Loc") -> float:
        return math.hypot(self.x - other.x, self.y - other.y)


class _Road:
    """A waypoint on a road east (yaw 0) to x = 50, then a junction that
    leaves it straight on (road 10) and, curving round, right (road 11, yaw
    +90 in CARLA's clockwise yaw): no left turn from this lane."""

    def __init__(self, x: float, y: float, yaw: float, kind: str, road: int) -> None:
        self.kind = kind
        self.road_id = road
        self.lane_id = -1
        self.is_junction = kind in ("straight", "right")
        self.transform = SimpleNamespace(
            location=_Loc(x, y), rotation=SimpleNamespace(yaw=yaw)
        )

    def next(self, d: float) -> list["_Road"]:
        x = self.transform.location.x
        y = self.transform.location.y
        if self.kind == "road":
            if x + d >= 50.0:
                return [
                    _Road(50.0, 0.0, 0.0, "straight", 10),
                    _Road(50.0, 0.0, 0.0, "right", 11),
                ]
            return [_Road(x + d, 0.0, 0.0, "road", 1)]
        if self.kind in ("straight", "out_straight"):
            kind = "straight" if x + d < 60.0 else "out_straight"
            return [_Road(x + d, 0.0, 0.0, kind, 10 if kind == "straight" else 20)]
        kind = "right" if y + d < 10.0 else "out_right"
        return [_Road(55.0, y + d, 90.0, kind, 11 if kind == "right" else 21)]


def test_no_left_turn_route_where_the_junction_has_none() -> None:
    start = _Road(0.0, 0.0, 0.0, "road", 1)
    assert compute_turn_route(start, TurnDirection.LEFT) == []  # type: ignore[arg-type]
    right = compute_turn_route(start, TurnDirection.RIGHT)  # type: ignore[arg-type]
    assert right and right[-1].y > 10.0
    straight = compute_turn_route(start, TurnDirection.STRAIGHT)  # type: ignore[arg-type]
    assert straight and straight[-1].y == 0.0 and straight[-1].x > 60.0


def test_a_turn_the_junction_does_not_offer_sets_no_path(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    from autoware_carla_scenario.traffic import traffic_manager as tm_module

    start = _Road(0.0, 0.0, 0.0, "road", 1)
    carla_map = SimpleNamespace(get_waypoint=lambda location: start)
    monkeypatch.setattr(tm_module, "run_carla_map", lambda world: carla_map)
    tm = SimpleNamespace(paths=[])
    tm.set_path = lambda vehicle, path: tm.paths.append(path)
    backend = TrafficManagerBackend(client=SimpleNamespace())
    monkeypatch.setattr(backend, "_require_tm", lambda name: tm)
    actor = SimpleNamespace(id=7, get_location=lambda: start.transform.location)
    entity = SimpleNamespace(actor=actor, role_name="npc")
    with caplog.at_level(logging.WARNING):
        backend.turn_at_junction(entity, SimpleNamespace(), TurnDirection.LEFT)  # type: ignore[arg-type]
    assert tm.paths == []
    assert "no left turn route found" in caplog.text


def _point(road: int, x: float, y: float, junction: bool = True) -> SimpleNamespace:
    return SimpleNamespace(
        road_id=road,
        lane_id=1,
        is_junction=junction,
        transform=SimpleNamespace(location=SimpleNamespace(x=x, y=y, z=0.0)),
    )


def test_a_turn_route_starts_where_it_has_left_the_other_branches() -> None:
    # Both ways leave the lane end at the origin heading east: straight on
    # along y = 0, left curving away towards negative y.  The TrafficManager
    # takes a point as its nearest waypoint, so the points still on top of
    # the straight branch would send the vehicle straight on.
    straight = [_point(2, float(x), 0.0) for x in range(0, 20, 2)]
    left = [_point(1, float(x), -0.05 * x * x) for x in range(0, 12, 2)]
    left.append(_point(3, 10.0, -8.0, junction=False))
    path = _clear_of_other_branches(left, [straight, left], 1.5)
    assert [p.transform.location.x for p in path] == [6.0, 8.0, 10.0, 10.0]


def test_a_turn_route_keeps_the_road_out_of_the_junction() -> None:
    # Branches that never part inside the junction: the route still keeps
    # its points past the exit.
    straight = [_point(2, float(x), 0.0) for x in range(0, 10, 2)]
    other = [_point(1, float(x), 0.0) for x in range(0, 10, 2)]
    other.append(_point(3, 10.0, 0.0, junction=False))
    path = _clear_of_other_branches(other, [straight, other], 1.5)
    assert len(path) == 1 and not path[0].is_junction
