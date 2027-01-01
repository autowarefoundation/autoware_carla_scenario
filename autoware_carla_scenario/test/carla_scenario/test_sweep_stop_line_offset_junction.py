"""``stop_line_offset``'s ``through_junction: false`` keeps its walk back off
junction lanelets: a case whose approach is clear of junctions for less than
the offset is dropped, rather than started before another junction."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from lanelet2.core import (
    AttributeMap,
    Lanelet,
    LaneletMap,
    LineString3d,
    Point3d,
    TrafficLight,
    getId,
)

from autoware_carla_scenario.sweeper.bindings import (
    StopLineApproachBinding,
    StopLineOffsetBinding,
    parse_binding,
)
from autoware_carla_scenario.lanelet_junction import is_junction_lanelet
from autoware_carla_scenario.sweeper.constraints import create_routing_graph
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map


def _road() -> tuple[Any, Any, dict[str, Any]]:
    """One straight lane along x: a 30 m road, a 20 m junction lanelet (going
    straight), a 20 m approach, then the turn, whose light's stop line is
    0.5 m in.  The approach is clear of junctions for 20.5 m."""
    points: dict[float, tuple[Any, Any]] = {}

    def edge(x: float) -> tuple[Any, Any]:
        if x not in points:
            points[x] = (Point3d(getId(), x, 1.5, 0.0), Point3d(getId(), x, -1.5, 0.0))
        return points[x]

    def lanelet(x0: float, x1: float, turn: str | None = None) -> Any:
        attributes = {
            "type": "lanelet",
            "subtype": "road",
            "location": "urban",
            "one_way": "yes",
        }
        if turn is not None:
            attributes["turn_direction"] = turn
        (l0, r0), (l1, r1) = edge(x0), edge(x1)
        kind = AttributeMap({"type": "line_thin"})
        return Lanelet(
            getId(),
            LineString3d(getId(), [l0, l1], kind),
            LineString3d(getId(), [r0, r1], kind),
            AttributeMap(attributes),
        )

    lanes = {
        "road": lanelet(0.0, 30.0),
        "junction": lanelet(30.0, 50.0, "straight"),
        "approach": lanelet(50.0, 70.0),
        "turn": lanelet(70.0, 90.0, "right"),
    }
    stop_line = LineString3d(
        getId(),
        [Point3d(getId(), 70.5, 1.5, 0.0), Point3d(getId(), 70.5, -1.5, 0.0)],
        AttributeMap({"type": "stop_line"}),
    )
    light = LineString3d(
        getId(),
        [Point3d(getId(), 72.0, 3.0, 5.0), Point3d(getId(), 73.0, 3.0, 5.0)],
        AttributeMap({"type": "traffic_light"}),
    )
    lanes["turn"].addRegulatoryElement(
        TrafficLight(getId(), AttributeMap(), [light], stop_line)
    )
    lanelet_map = LaneletMap()
    for each in lanes.values():
        lanelet_map.add(each)
    return lanelet_map, create_routing_graph(lanelet_map), lanes


def test_by_default_the_walk_back_crosses_the_junction_before() -> None:
    lanelet_map, graph, lanes = _road()
    result = StopLineOffsetBinding("ego.spawn_s", 30.0).resolve(
        lanes["turn"].id, lanelet_map, graph
    )
    # 20.5 m of approach, then 9.5 m into the 20 m junction lanelet.
    assert result.lanelet_id_override == lanes["junction"].id
    assert result.value == pytest.approx(10.5, abs=0.01)


def test_kept_off_junctions_the_walk_back_is_refused_at_the_junction() -> None:
    lanelet_map, graph, lanes = _road()
    binding = StopLineOffsetBinding("ego.spawn_s", 30.0, through_junction=False)
    with pytest.raises(
        ValueError, match="clear of junctions for 20.50 m, short of the 30 m"
    ):
        binding.resolve(lanes["turn"].id, lanelet_map, graph)


def test_kept_off_junctions_an_offset_the_approach_holds_resolves() -> None:
    lanelet_map, graph, lanes = _road()
    result = StopLineOffsetBinding("ego.spawn_s", 15.0, through_junction=False).resolve(
        lanes["turn"].id, lanelet_map, graph
    )
    assert result.lanelet_id_override == lanes["approach"].id
    assert result.value == pytest.approx(5.5, abs=0.01)


def test_stop_line_approach_lands_where_stop_line_offset_does() -> None:
    lanelet_map, graph, lanes = _road()
    landed = StopLineApproachBinding("p.lanelet_id", 30.0).resolve(
        lanes["turn"].id, lanelet_map, graph
    )
    assert landed.value == lanes["junction"].id
    with pytest.raises(ValueError, match="through_junction: false"):
        StopLineApproachBinding("p.lanelet_id", 30.0, through_junction=False).resolve(
            lanes["turn"].id, lanelet_map, graph
        )


def test_through_junction_is_read_from_yaml() -> None:
    binding = parse_binding(
        "ego.spawn_s",
        {"type": "stop_line_offset", "offset": 50.0, "through_junction": False},
    )
    assert binding == StopLineOffsetBinding("ego.spawn_s", 50.0, through_junction=False)


@pytest.mark.parametrize("kind", ["stop_line_offset", "stop_line_approach"])
def test_through_junction_is_a_bool_not_its_text(kind: str) -> None:
    with pytest.raises(ValueError, match="through_junction must be true or false"):
        parse_binding("ego.spawn_s", {"type": kind, "through_junction": "false"})


# ---------------------------------------------------------------------------
# The walk back takes the straightest predecessor (#3398)
# ---------------------------------------------------------------------------

_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _predecessors(nishishinjuku: tuple[Any, Any], lanelet_id: int) -> dict[int, bool]:
    """The predecessors of *lanelet_id*, by id: whether each is a junction lanelet."""
    lanelet_map, graph = nishishinjuku
    return {
        int(p.id): is_junction_lanelet(p, graph)
        for p in graph.previous(lanelet_map.laneletLayer[lanelet_id])
    }


def test_the_walk_back_takes_the_straight_road_not_a_turn(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Lanelet 2 is entered both by 124322, a left turn of the junction
    before, and by 124461, the road straight behind it."""
    assert _predecessors(nishishinjuku, 2) == {124322: True, 124461: False}
    lanelet_map, graph = nishishinjuku
    for through_junction in (True, False):
        result = StopLineOffsetBinding("ego.spawn_s", 30.0, through_junction).resolve(
            2, lanelet_map, graph
        )
        assert result.lanelet_id_override == 124461
    landed = StopLineApproachBinding("p.lanelet_id", 30.0).resolve(
        2, lanelet_map, graph
    )
    assert landed.value == 124461


def test_kept_off_junctions_the_walk_back_takes_the_road_beside_a_junction(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Lanelet 3013180 is entered by 301034, a right turn, and by 3001072.
    Before #3398 the walk was refused at 76.32 m; along 3001072 the road is
    clear of junctions for over 80 m."""
    assert _predecessors(nishishinjuku, 3013180) == {301034: True, 3001072: False}
    lanelet_map, graph = nishishinjuku
    result = StopLineOffsetBinding("ego.spawn_s", 80.0, through_junction=False).resolve(
        3013180, lanelet_map, graph
    )
    assert result.lanelet_id_override == 3001072
    assert result.value == pytest.approx(4.47, abs=0.01)


def test_at_a_junction_s_exit_the_walk_back_takes_the_straight_lanelet(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Every lanelet of a junction ends aligned with the road it leads onto,
    so at its exit the turns end as straight as the straight lanelet: the
    walk takes the one tagged ``straight`` (#3398)."""
    assert _predecessors(nishishinjuku, 19) == {394: True, 395: True}
    lanelet_map, graph = nishishinjuku
    result = StopLineOffsetBinding("ego.spawn_s", 160.0).resolve(19, lanelet_map, graph)
    assert result.lanelet_id_override == 395


def test_the_walk_back_through_a_junction_goes_straight_on_to_the_road_before(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Lanelet 50 is entered by 523 (straight) and 532 (a right turn that
    nothing precedes): 140 m back is on lanelet 43, through 523."""
    assert _predecessors(nishishinjuku, 50) == {523: True, 532: True}
    lanelet_map, graph = nishishinjuku
    result = StopLineOffsetBinding("ego.spawn_s", 140.0).resolve(50, lanelet_map, graph)
    assert result.lanelet_id_override == 43
