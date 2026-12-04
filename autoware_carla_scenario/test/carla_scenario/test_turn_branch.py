"""Which way out of a junction a turn takes."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from autoware_carla_scenario.traffic import TurnDirection
from autoware_carla_scenario.traffic.traffic_manager import (
    _clear_of_other_branches,
    _pick_branch,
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


@pytest.mark.parametrize("direction", list(TurnDirection))
def test_each_direction_takes_its_own_way_out(direction: TurnDirection) -> None:
    picked = _pick_branch(_wp(0.0), list(_BRANCHES.values()), direction)
    assert picked is _BRANCHES[direction.value]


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
