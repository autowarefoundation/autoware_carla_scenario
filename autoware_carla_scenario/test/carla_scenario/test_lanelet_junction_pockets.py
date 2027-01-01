"""Turn pockets on the nishishinjuku fixture map are before the junction (#3083).

Autoware tags a turn pocket before an intersection with ``turn_direction``
for the blinker, as it tags the lanelets inside it.  A tagged lanelet abreast
of an untagged one is such an approach lane
(:func:`~autoware_carla_scenario.lanelet_junction.is_junction_lanelet`):
the ODD reads it outside the junction, with the lane count of the lanes
beside it, and route search reads it as road.  The fixture map has 11; every
other tagged lanelet is read as before.

Read through the probes' ``on_lanelet`` readers and route search, whose
signatures the fix kept.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional, cast

import pytest

from autoware_carla_scenario.lanelet_junction import TURN_DIRECTION_TAG
from autoware_carla_scenario.odd import probes
from autoware_carla_scenario.route.model import parse_route_search
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.constraints import create_routing_graph
from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

_DATA = Path(__file__).resolve().parents[3] / "data"


def _in_junction(lanelet: Any, lanelet_map: Any, graph: Any) -> Optional[bool]:
    """The ODD's ``in_junction``, read off the map as a planned route reads it."""
    return cast(
        "Optional[bool]",
        getattr(probes.in_junction, "on_lanelet")(lanelet, lanelet_map, graph),
    )


def _junction_type(lanelet: Any, lanelet_map: Any, graph: Any) -> Optional[str]:
    return cast(
        "Optional[str]",
        getattr(probes.junction_type, "on_lanelet")(lanelet, lanelet_map, graph),
    )


def _lane_count(lanelet: Any, lanelet_map: Any, graph: Any) -> Optional[int]:
    return cast(
        "Optional[int]",
        getattr(probes.lane_count, "on_lanelet")(lanelet, lanelet_map, graph),
    )


def _tagged(lanelet_map: Any) -> set[int]:
    return {
        int(each.id)
        for each in lanelet_map.laneletLayer
        if TURN_DIRECTION_TAG in each.attributes
    }


#: The fixture map's turn pockets: tagged ``turn_direction``, abreast of an
#: untagged lane.  3002108 is the issue's: a 30 m right-turn lane beside
#: 3002107, before the junction lanelet 3002061.
POCKETS = frozenset(
    {
        554,
        124229,
        3002095,
        3002108,
        3002114,
        3002116,
        3002118,
        3002131,
        3002133,
        3002137,
        3002161,
    }
)


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def test_the_issue_s_turn_pocket_is_before_the_junction(
    nishishinjuku: tuple[Any, Any],
) -> None:
    lanelet_map, graph = nishishinjuku
    layer = lanelet_map.laneletLayer
    pocket, lane, junction = layer[3002108], layer[3002107], layer[3002061]
    assert str(pocket.attributes[TURN_DIRECTION_TAG]) == "right"
    # The lane beside it, lane-changeable or not.
    beside = graph.right(lane) or graph.adjacentRight(lane)
    assert int(beside.id) == 3002108
    assert _in_junction(pocket, lanelet_map, graph) is False
    assert _junction_type(pocket, lanelet_map, graph) is None
    # Two lanes side by side read the same lane count.
    assert _lane_count(pocket, lanelet_map, graph) == 3
    assert _lane_count(lane, lanelet_map, graph) == 3
    # Its successor is the junction lanelet.
    assert [int(ll.id) for ll in graph.following(pocket)] == [3002061]
    assert _in_junction(junction, lanelet_map, graph) is True
    assert _junction_type(junction, lanelet_map, graph) == "intersection"
    assert _lane_count(junction, lanelet_map, graph) is None


def test_only_the_turn_pockets_leave_the_junction(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Of the 387 tagged lanelets, the 11 pockets are approach lanes, with a
    lane count; every other one is a junction lanelet, with none."""
    lanelet_map, graph = nishishinjuku
    tagged = _tagged(lanelet_map)
    assert len(tagged) == 387 and POCKETS <= tagged
    outside = set()
    for lanelet_id in sorted(tagged):
        lanelet = lanelet_map.laneletLayer[lanelet_id]
        if not _in_junction(lanelet, lanelet_map, graph):
            outside.add(lanelet_id)
            assert _lane_count(lanelet, lanelet_map, graph) in (2, 3)
    assert outside == POCKETS


def test_ordinary_junction_lanelets_are_read_as_before(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Every tagged lanelet but the pockets -- every one with no untagged
    lane beside it -- is in the junction, and every untagged one is not, as
    the tag alone had it."""
    lanelet_map, graph = nishishinjuku
    tagged = _tagged(lanelet_map)
    for each in lanelet_map.laneletLayer:
        lanelet_id = int(each.id)
        if lanelet_id in POCKETS:
            continue
        inside = _in_junction(each, lanelet_map, graph)
        assert inside is (lanelet_id in tagged)
        assert _junction_type(each, lanelet_map, graph) == (
            "intersection" if inside else None
        )
        if inside:
            assert _lane_count(each, lanelet_map, graph) is None


def test_a_route_s_junction_segment_starts_past_the_pocket(
    nishishinjuku: tuple[Any, Any],
) -> None:
    """Route search reads the pockets as road: no junction segment holds
    one, and the lane out of a right turn runs on into 3002108."""
    lanelet_map, graph = nishishinjuku
    lanes: set[tuple[int, ...]] = set()
    for turn in ("left", "right", "straight"):
        search = {
            "segments": [
                {"kind": "lane", "length": {"min": 10, "max": 80}},
                {"kind": "junction", "turn": turn},
                {"kind": "lane", "length": {"min": 10, "max": 60}},
            ],
            "max_matches": 1000,
        }
        matches = find_route_matches(parse_route_search(search), lanelet_map, graph)
        assert 0 < len(matches) < 1000
        for match in matches:
            for segment in match.segments:
                if segment.kind == "junction":
                    assert not POCKETS & set(segment.lanelet_ids)
                else:
                    lanes.add(tuple(segment.lanelet_ids))
    assert (3002105, 3002108) in lanes
