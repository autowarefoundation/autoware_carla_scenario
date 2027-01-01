"""One judgment of whether a lanelet is in a junction, for every reader.

Where a sweep places a scenario (its ``is_junction`` constraint) and what a
run measures (the ODD's junction) must never disagree, so both -- and the
route search and the bindings -- ask :func:`is_junction_lanelet`.  On the
synthetic crossroads of :mod:`._route_maps`, every reader gives its answer
for every lanelet, and no module but :mod:`lanelet_junction` reads the tag
for itself.

A ``turn_direction``-tagged lanelet abreast of an untagged one is a turn
pocket before the junction, not a lanelet in it, and the ODD's
``lane_count`` counts it with the lanes beside it (#3083): on the crossroads
with its outer W lane tagged (and on the nishishinjuku fixture map:
:mod:`.test_lanelet_junction_pockets`).
"""

from __future__ import annotations

import re
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, cast

import pytest

from autoware_carla_scenario.adversity.location import _junction_ahead
from autoware_carla_scenario.conditions.map_area import (
    AreaGround,
    MapArea,
    area_lanelet_ids,
)
from autoware_carla_scenario import lanelet_junction
from autoware_carla_scenario.lanelet_junction import (
    TURN_DIRECTION_TAG,
    is_approach_lanelet,
    is_junction_lanelet,
    neighbour,
)
from autoware_carla_scenario.odd import probes
from autoware_carla_scenario.route.geometry import LaneSpan, MapFeatures
from autoware_carla_scenario.sweeper.constraints import (
    IsJunctionConstraint,
    TurnDirectionConstraint,
    find_matching_lanelets,
)

from . import _route_maps as rm

if TYPE_CHECKING:
    from lanelet2.core import ConstLanelet

PACKAGE = Path(__file__).resolve().parents[2] / "src" / "autoware_carla_scenario"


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


def _every_reader_agrees(lanelet_map: Any, graph: Any) -> set[int]:
    """Assert every reader's answer on every lanelet; the junction lanelets."""
    features = MapFeatures(lanelet_map, graph)
    constraint = IsJunctionConstraint()
    constraint._bind_set_level(lanelet_map, graph)
    areas = set(area_lanelet_ids(lanelet_map, MapArea(AreaGround.JUNCTION), graph))
    inside_ids: set[int] = set()
    for each in lanelet_map.laneletLayer:
        lanelet = cast("ConstLanelet", each)
        inside = is_junction_lanelet(lanelet, graph)
        if inside:
            inside_ids.add(int(lanelet.id))
        assert constraint.evaluate(lanelet) == inside
        assert probes.lanelet_in_junction(lanelet, graph) == inside
        assert features.is_junction(lanelet) == inside
        assert (int(lanelet.id) in areas) == inside
        span = LaneSpan(lanelet, 0.0, 0.0)
        assert _junction_ahead(features, {int(lanelet.id): span}) == inside
        assert _junction_type(lanelet, lanelet_map, graph) == (
            "intersection" if inside else None
        )
        assert _in_junction(lanelet, lanelet_map, graph) == inside
    return inside_ids


def test_every_reader_gives_the_same_answer() -> None:
    lanelet_map = rm.crossroads()
    graph = rm.routing_graph(lanelet_map)
    inside = _every_reader_agrees(lanelet_map, graph)
    # The crossroads has lanelets both in its junction and on its roads.
    assert rm.J[("W", "E")] in inside
    assert rm.W_IN2 not in inside


def _pocket_crossroads(*tagged: int) -> tuple[Any, Any]:
    """The crossroads with *tagged* W lanes tagged ``turn_direction=right``."""
    lanelet_map = rm.crossroads()
    for lanelet_id in tagged:
        lanelet_map.laneletLayer[lanelet_id].attributes[TURN_DIRECTION_TAG] = "right"
    return lanelet_map, rm.routing_graph(lanelet_map)


def test_a_turn_pocket_beside_an_untagged_lane_is_no_junction_lanelet() -> None:
    """The outer W lane, tagged as a right-turn lane, runs abreast of the
    untagged inner one into the junction: an approach lane (#3083)."""
    lanelet_map, graph = _pocket_crossroads(rm.W_OUT_LANE2)
    pocket = lanelet_map.laneletLayer[rm.W_OUT_LANE2]
    lane = lanelet_map.laneletLayer[rm.W_IN2]
    beside = neighbour(graph, pocket, True)
    assert beside is not None and int(beside.id) == rm.W_IN2
    inside = _every_reader_agrees(lanelet_map, graph)
    assert rm.W_OUT_LANE2 not in inside
    # The crossroads' own junction lanelets are as they were.
    assert inside == _every_reader_agrees(*_pocket_crossroads())
    # The two lanes count each other, as a run on either reads it.
    assert _lane_count(pocket, lanelet_map, graph) == 2
    assert _lane_count(lane, lanelet_map, graph) == 2
    assert find_matching_lanelets(
        [TurnDirectionConstraint(value="right")], lanelet_map, graph
    ) == sorted(i for i in inside if i in _tagged(lanelet_map, "right"))


def test_tagged_lanes_abreast_with_no_untagged_one_stay_junction_lanelets() -> None:
    """One lane to either side, no further: two tagged lanes side by side,
    with no untagged lane beside them, are both junction lanelets, and a
    lane count is read on neither."""
    lanelet_map, graph = _pocket_crossroads(rm.W_OUT_LANE2, rm.W_IN2)
    inside = _every_reader_agrees(lanelet_map, graph)
    assert {rm.W_OUT_LANE2, rm.W_IN2} <= inside
    for lanelet_id in (rm.W_OUT_LANE2, rm.W_IN2):
        lanelet = lanelet_map.laneletLayer[lanelet_id]
        assert _lane_count(lanelet, lanelet_map, graph) is None
    # The untagged lanes behind them are road, two of them.
    behind = lanelet_map.laneletLayer[rm.W_IN1]
    assert _lane_count(behind, lanelet_map, graph) == 2


class _Row:
    """A routing graph of lanes side by side, left to right, each a stand-in
    lanelet (an id and a tag map) beside the next."""

    def __init__(self, *tags: Optional[str]) -> None:
        self.lanes: list[Any] = [
            SimpleNamespace(
                id=index + 1,
                attributes={} if tag is None else {TURN_DIRECTION_TAG: tag},
            )
            for index, tag in enumerate(tags)
        ]

    def _at(self, lanelet: Any, step: int) -> Any:
        index = self.lanes.index(lanelet) + step
        return self.lanes[index] if 0 <= index < len(self.lanes) else None

    def left(self, lanelet: Any) -> Any:
        return self._at(lanelet, -1)

    def right(self, lanelet: Any) -> Any:
        return self._at(lanelet, 1)

    def adjacentLeft(self, lanelet: Any) -> Any:  # noqa: N802 -- Lanelet2's name
        return None

    def adjacentRight(self, lanelet: Any) -> Any:  # noqa: N802 -- Lanelet2's name
        return None

    def following(self, lanelet: Any) -> list[Any]:
        return []

    def previous(self, lanelet: Any) -> list[Any]:
        return []


def test_the_lane_count_stops_at_a_lane_in_the_junction() -> None:
    """An ordinary lane, a pocket beside it, a second pocket beyond: the
    first pocket is an approach lane, the second -- beside no untagged lane
    -- a junction lanelet, which the lanes of the road do not count."""
    row = _Row(None, "right", "right")
    lane, pocket, second = row.lanes
    graph: Any = row
    assert [is_junction_lanelet(ll, graph) for ll in row.lanes] == [
        False,
        False,
        True,
    ]
    assert _lane_count(lane, None, graph) == 2
    assert _lane_count(pocket, None, graph) == 2
    assert _lane_count(second, None, graph) is None


class _Lanes:
    """A routing graph of stand-in lanelets: each an id and a tag map, its
    neighbours (``beside``: id -> (left id, right id)) and its following
    lanelets (``ahead``: id -> ids)."""

    def __init__(
        self,
        tags: dict[int, Optional[str]],
        ahead: dict[int, list[int]],
        beside: Optional[Mapping[int, tuple[Optional[int], Optional[int]]]] = None,
    ) -> None:
        self.lanes: dict[int, Any] = {
            i: SimpleNamespace(
                id=i, attributes={} if tag is None else {TURN_DIRECTION_TAG: tag}
            )
            for i, tag in tags.items()
        }
        self._ahead = ahead
        self._beside: Mapping[int, tuple[Optional[int], Optional[int]]] = beside or {}

    def _side(self, lanelet: Any, index: int) -> Any:
        there = self._beside.get(lanelet.id, (None, None))[index]
        return None if there is None else self.lanes[there]

    def left(self, lanelet: Any) -> Any:
        return self._side(lanelet, 0)

    def right(self, lanelet: Any) -> Any:
        return self._side(lanelet, 1)

    def adjacentLeft(self, lanelet: Any) -> Any:  # noqa: N802 -- Lanelet2's name
        return None

    def adjacentRight(self, lanelet: Any) -> Any:  # noqa: N802 -- Lanelet2's name
        return None

    def following(self, lanelet: Any) -> list[Any]:
        return [self.lanes[i] for i in self._ahead.get(lanelet.id, [])]

    def previous(self, lanelet: Any) -> list[Any]:
        return [
            self.lanes[i]
            for i, ahead in sorted(self._ahead.items())
            if lanelet.id in ahead
        ]

    def junction(self, *order: int) -> dict[int, bool]:
        """Each lanelet's junction status, asked in *order* (default: by id)."""
        ids = order or tuple(sorted(self.lanes))
        graph: Any = self
        return {i: is_junction_lanelet(self.lanes[i], graph) for i in ids}


def _flared_pocket() -> _Lanes:
    """Road 1 forks into lane 2 and flare 3; the flare leads into pocket 4,
    which runs beside lane 5 (2's successor); the pocket and lane 5 lead into
    junction lanelets 6 and 7."""
    return _Lanes(
        tags={1: None, 2: None, 3: "right", 4: "right", 5: None, 6: "right", 7: None},
        ahead={1: [2, 3], 2: [5], 3: [4], 4: [6], 5: [7]},
        beside={4: (5, None), 5: (None, 4)},
    )


def test_a_flare_leading_only_into_a_pocket_is_an_approach_lane() -> None:
    """The tagged flare a pocket forks off its lane through has no neighbour,
    but comes off the lane and leads only into the pocket: it is before the
    junction too, so the junction starts where the pocket ends, not at the
    fork."""
    lanes = _flared_pocket()
    assert lanes.junction() == {
        1: False,
        2: False,
        3: False,
        4: False,
        5: False,
        6: True,
        7: False,
    }
    graph: Any = lanes
    assert is_approach_lanelet(lanes.lanes[3], graph)
    assert not is_approach_lanelet(lanes.lanes[6], graph)
    # The flare has no lane beside it: one lane.
    assert _lane_count(lanes.lanes[3], None, graph) == 1


def test_a_lanelet_leading_into_a_junction_lanelet_too_is_in_the_junction() -> None:
    """Every lanelet it leads into must be an approach lane: one that also
    leads into a junction lanelet is in the junction."""
    lanes = _Lanes(
        tags={1: "right", 2: "right", 3: "left", 4: None},
        ahead={1: [2, 3]},
        beside={2: (4, None), 4: (None, 2)},
    )
    assert lanes.junction(1, 2, 3) == {1: True, 2: False, 3: True}


def test_a_loop_of_tagged_lanelets_stays_in_the_junction() -> None:
    """The least fixed point: lanelets leading only into each other never
    reach a lane of the road, so none is an approach lane."""
    lanes = _Lanes(tags={1: "left", 2: "left"}, ahead={1: [2], 2: [1]})
    assert lanes.junction() == {1: True, 2: True}
    # ... and one of them leading into a pocket as well still does not.
    lanes = _Lanes(
        tags={1: "left", 2: "left", 3: "left", 4: None},
        ahead={1: [2, 3], 2: [1]},
        beside={3: (4, None)},
    )
    assert lanes.junction() == {1: True, 2: True, 3: False, 4: False}


def _flare_chain(length: int) -> _Lanes:
    """Road 0 forks into lane -1 and a chain of *length* flares 1, 2, ...,
    the last a pocket beside lane -2."""
    tags: dict[int, Optional[str]] = {i: "right" for i in range(1, length + 1)}
    tags.update({0: None, -1: None, -2: None})
    ahead = {i: [i + 1] for i in range(1, length)}
    ahead[0] = [-1, 1]
    return _Lanes(tags, ahead, {length: (-2, None)})


@pytest.mark.parametrize("length", [5, lanelet_junction.MAX_APPROACH_LANELETS + 10])
def test_the_answer_does_not_depend_on_the_order_it_is_asked_in(length: int) -> None:
    """Each answer is its own, whichever lanelet is asked first: a chain of
    flares the rule reads whole is before the junction, one longer than it
    reads is in it."""
    ids = range(-2, length + 1)
    forwards = _flare_chain(length).junction(*ids)
    backwards = _flare_chain(length).junction(*reversed(ids))
    assert forwards == backwards
    chain = [forwards[i] for i in range(1, length)]
    short = length < lanelet_junction.MAX_APPROACH_LANELETS
    assert chain == [not short] * (length - 1)
    assert not forwards[length]


def test_a_junction_lanelet_a_pocket_follows_stays_in_the_junction() -> None:
    """Road 1, junction lanelet 2, pocket 3 beside lane 4, junction lanelet
    5: the pocket leads out of a junction, not off a lane, so the junction
    lanelet before it is no flare.  The road turns into it alone; a road
    that also went on untagged beside it would make it one."""
    tags: dict[int, Optional[str]] = {1: None, 2: "left", 3: "left", 4: None, 5: "left"}
    beside = {3: (None, 4), 4: (3, None)}
    lanes = _Lanes(tags, {1: [2], 2: [3], 3: [5]}, beside)
    assert lanes.junction(2, 3, 5) == {2: True, 3: False, 5: True}
    assert lanes.junction(5, 3, 2) == {5: True, 3: False, 2: True}
    tags[6] = None
    forked = _Lanes(tags, {1: [2, 6], 2: [3], 3: [5]}, beside)
    assert forked.junction(2, 3, 5) == {2: False, 3: False, 5: True}


def test_unbound_readers_read_the_loaded_map(monkeypatch: pytest.MonkeyPatch) -> None:
    """Without a routing graph, the junction is the loaded map's
    (``MapManager``), and a junction constraint not bound to a map is bound
    to it when it is first asked."""
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    lanelet_map, graph = _pocket_crossroads(rm.W_OUT_LANE2)
    loaded = SimpleNamespace(lanelet_map=lanelet_map, routing_graph=graph)
    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: loaded))
    pocket = lanelet_map.laneletLayer[rm.W_OUT_LANE2]
    junction = lanelet_map.laneletLayer[rm.J[("W", "E")]]
    assert not is_junction_lanelet(pocket)
    assert is_junction_lanelet(junction)
    assert not probes.lanelet_in_junction(pocket)
    assert IsJunctionConstraint().evaluate(junction)
    assert not IsJunctionConstraint().evaluate(pocket)
    tagged = str(junction.attributes[TURN_DIRECTION_TAG])
    assert TurnDirectionConstraint(value=tagged).evaluate(junction)
    assert not TurnDirectionConstraint(value="right").evaluate(pocket)
    # Read on the class, the map's features judge by the loaded map, as the
    # static methods they were did.
    assert MapFeatures.is_junction(junction) and not MapFeatures.is_junction(pocket)
    assert MapFeatures.turn(junction) == tagged and MapFeatures.turn(pocket) == ""


def _tagged(lanelet_map: Any, value: Optional[str] = None) -> set[int]:
    return {
        int(each.id)
        for each in lanelet_map.laneletLayer
        if TURN_DIRECTION_TAG in each.attributes
        and (value is None or str(each.attributes[TURN_DIRECTION_TAG]) == value)
    }


def test_no_module_reads_the_tag_for_itself() -> None:
    """A second copy of the judgment would drift: every module asks
    :func:`is_junction_lanelet` (or names :data:`TURN_DIRECTION_TAG`)."""
    pattern = re.compile(
        r"""["']turn_direction["']\s+(not\s+)?in\b|\[\s*["']turn_direction["']\s*\]"""
    )
    found = [
        f"{path.relative_to(PACKAGE)}:{n}"
        for path in PACKAGE.rglob("*.py")
        if path.name != "lanelet_junction.py"
        for n, line in enumerate(path.read_text().splitlines(), 1)
        if pattern.search(line)
    ]
    assert found == []
    assert TURN_DIRECTION_TAG == "turn_direction"


def test_an_untagged_lanelet_matches_no_junction_constraint_without_a_map(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """No map can make an untagged lanelet a junction lanelet, or one tagged
    ``left`` a right turn: the constraints answer those without one."""
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    def no_map(cls: Any) -> Any:
        raise AssertionError("no map is asked for")

    monkeypatch.setattr(MapManager, "get_instance", classmethod(no_map))
    untagged = SimpleNamespace(id=1, attributes={})
    left = SimpleNamespace(id=2, attributes={TURN_DIRECTION_TAG: "left"})
    assert not IsJunctionConstraint().evaluate(cast(Any, untagged))
    assert not TurnDirectionConstraint(value="left").evaluate(cast(Any, untagged))
    assert not TurnDirectionConstraint(value="right").evaluate(cast(Any, left))


@pytest.fixture
def no_map_loaded() -> Iterator[None]:
    """No map in the MapManager (the one there before is put back)."""
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    saved = MapManager._instance
    MapManager.reset()
    yield
    MapManager._instance = saved


def test_without_a_graph_or_a_loaded_map_the_tag_alone_says(
    no_map_loaded: None,
) -> None:
    """The pocket rule reads a lanelet's neighbours, which only a routing
    graph has: with none given and no map loaded, every reader answers from
    the tag, as before #3083, rather than raise."""
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    data = Path(__file__).resolve().parents[3] / "data"
    lanelet_map = load_lanelet2_map(
        data / "nishishinjuku.osm", data / "nishishinjuku_carla.xodr"
    )
    layer = lanelet_map.laneletLayer
    junction, pocket, road = layer[3002061], layer[3002108], layer[3002107]
    for lanelet, tagged in ((junction, True), (pocket, True), (road, False)):
        assert is_junction_lanelet(lanelet) is tagged
        assert probes.lanelet_in_junction(lanelet) is tagged
        assert MapFeatures.is_junction(lanelet) is tagged
        assert IsJunctionConstraint().evaluate(lanelet) is tagged
        assert not is_approach_lanelet(lanelet)
    assert MapFeatures.turn(pocket) == "right"
    assert TurnDirectionConstraint(value="right").evaluate(pocket)
    # Given the graph, the pocket is before the junction.
    graph = rm.routing_graph(lanelet_map)
    assert not is_junction_lanelet(pocket, graph)
    assert is_junction_lanelet(junction, graph)


def test_an_unbound_constraint_reads_the_map_loaded_at_each_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unbound, a junction constraint keeps nothing from the map loaded when
    it was first asked: it asks the one loaded at the call."""
    from autoware_carla_scenario.coordinate.map_manager import MapManager

    # Two tagged lanes side by side: both junction lanelets; then the outer
    # one alone tagged: a pocket.
    both_map, both_graph = _pocket_crossroads(rm.W_OUT_LANE2, rm.W_IN2)
    pocket_map, pocket_graph = _pocket_crossroads(rm.W_OUT_LANE2)
    loaded = SimpleNamespace(lanelet_map=both_map, routing_graph=both_graph)
    monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: loaded))
    constraint = IsJunctionConstraint()
    right = TurnDirectionConstraint(value="right")
    outer = both_map.laneletLayer[rm.W_OUT_LANE2]
    assert constraint.evaluate(outer) and right.evaluate(outer)
    loaded.lanelet_map, loaded.routing_graph = pocket_map, pocket_graph
    pocket = pocket_map.laneletLayer[rm.W_OUT_LANE2]
    assert not constraint.evaluate(pocket) and not right.evaluate(pocket)
    junction = pocket_map.laneletLayer[rm.J[("W", "E")]]
    assert constraint.evaluate(junction)
    assert not hasattr(constraint, "_cached_ids")
