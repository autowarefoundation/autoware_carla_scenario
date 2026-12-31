"""A lane change that keeps the lane, or crosses lanelets ahead (#4523).

``KEEP`` takes the lateral domain over without a lane change: overriding, it
stops one under way.  ``lanelets_ahead`` counts the lanelets on, straight on
at each fork, to the one whose lane the vehicle crosses beside, and
``start_after_m`` from that lanelet's start.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import pytest

from autoware_carla_scenario import LaneChangeAction, LaneChoice
from autoware_carla_scenario.actions import lane_change as lane_change_module
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.traffic import LaneChangeDirection

#: The nishishinjuku fixture map, kept at the repository root.
_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _single_successor_chain(lanelet_map: Any, graph: Any) -> list[Any]:
    """Three lanelets, each the one lanelet following the one before."""
    for lanelet in lanelet_map.laneletLayer:
        chain = [lanelet]
        while len(chain) < 3:
            following = list(graph.following(chain[-1], False))
            if len(following) != 1:
                break
            chain.append(following[0])
        if len(chain) == 3:
            return chain
    raise AssertionError("no such chain on the fixture")


def test_0_lanelets_ahead_is_the_one_it_is_on(nishishinjuku: Any) -> None:
    from autoware_carla_scenario.trajectory.relative_lane import lanelet_ahead

    lanelet_map, graph = nishishinjuku
    at = Lanelet2Pose(lanelet_id=183, s=12.0)
    assert lanelet_ahead(lanelet_map, graph, at, 0) == (183, 0.0)


def test_n_lanelets_ahead_is_as_far_as_the_lanelets_before_it(
    nishishinjuku: Any,
) -> None:
    import lanelet2.geometry

    from autoware_carla_scenario.trajectory.relative_lane import lanelet_ahead

    lanelet_map, graph = nishishinjuku
    first, second, third = _single_successor_chain(lanelet_map, graph)
    at = Lanelet2Pose(lanelet_id=int(first.id), s=1.0)
    lengths = [float(lanelet2.geometry.length2d(ll)) for ll in (first, second)]
    found = lanelet_ahead(lanelet_map, graph, at, 2)
    assert found is not None
    assert found[0] == int(third.id)
    assert found[1] == pytest.approx(sum(lengths) - 1.0, abs=1e-6)


def test_past_the_end_of_the_lane_is_none(nishishinjuku: Any) -> None:
    from autoware_carla_scenario.trajectory.relative_lane import lanelet_ahead

    lanelet_map, graph = nishishinjuku
    dead_end = next(
        ll for ll in lanelet_map.laneletLayer if not list(graph.following(ll, False))
    )
    at = Lanelet2Pose(lanelet_id=int(dead_end.id), s=0.0)
    assert lanelet_ahead(lanelet_map, graph, at, 1) is None


class _Vehicle:
    def __init__(self) -> None:
        self.asked: list[tuple[Any, float, float]] = []

    def change_lane(
        self, world: Any, direction: Any, start_after_m: float, length_m: float
    ) -> None:
        self.asked.append((direction, start_after_m, length_m))


def _action(
    monkeypatch: pytest.MonkeyPatch,
    direction: Any,
    ahead_m: Optional[float] = None,
    **kwargs: Any,
) -> tuple[LaneChangeAction, _Vehicle]:
    vehicle = _Vehicle()
    monkeypatch.setattr(lane_change_module, "find_vehicle_entity", lambda _: vehicle)
    action = LaneChangeAction("npc", direction, **kwargs)
    monkeypatch.setattr(action, "_ahead_m", lambda world: ahead_m)
    return action, vehicle


def test_keep_is_no_lane_change_and_no_wait(monkeypatch: pytest.MonkeyPatch) -> None:
    action, vehicle = _action(monkeypatch, LaneChoice.KEEP)
    action.execute(object())  # type: ignore[arg-type]
    assert vehicle.asked == []
    # Nothing to settle: the run ends, its lateral domain held for the
    # trigger's tick, which is what stops a lane change it takes over.
    assert action._until is None


def test_keep_is_read_from_its_name() -> None:
    action = LaneChangeAction("npc", "keep")  # type: ignore[arg-type]
    assert action._direction is None


@pytest.mark.parametrize(
    ("choice", "side"),
    [
        (LaneChoice.LEFT, LaneChangeDirection.LEFT),
        (LaneChoice.RIGHT, LaneChangeDirection.RIGHT),
        (LaneChangeDirection.RIGHT, LaneChangeDirection.RIGHT),
    ],
)
def test_a_side_is_asked_for_as_before(
    monkeypatch: pytest.MonkeyPatch, choice: Any, side: LaneChangeDirection
) -> None:
    action, vehicle = _action(monkeypatch, choice, start_after_m=4.0)
    action.execute(object())  # type: ignore[arg-type]
    assert vehicle.asked == [(side, 4.0, 0.0)]


def test_lanelets_ahead_starts_from_that_lanelet(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action, vehicle = _action(
        monkeypatch, LaneChoice.LEFT, 37.5, lanelets_ahead=2, start_after_m=5.0
    )
    action.execute(object())  # type: ignore[arg-type]
    assert vehicle.asked == [(LaneChangeDirection.LEFT, 42.5, 0.0)]


def test_a_lane_ending_first_is_no_lane_change(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    action, vehicle = _action(monkeypatch, LaneChoice.LEFT, None, lanelets_ahead=3)
    action.execute(object())  # type: ignore[arg-type]
    assert vehicle.asked == []
    assert action._until is None


@pytest.mark.parametrize("bad", [True, -1, 1.5])
def test_lanelets_ahead_must_be_a_count(bad: Any) -> None:
    with pytest.raises(ValueError, match="lanelets_ahead"):
        LaneChangeAction("npc", LaneChoice.LEFT, lanelets_ahead=bad)


def test_keep_has_no_lanelets_ahead() -> None:
    with pytest.raises(ValueError, match="lanelets_ahead"):
        LaneChangeAction("npc", LaneChoice.KEEP, lanelets_ahead=1)
