"""Picking a map's right turns, and reading each one's route off the graph.

What a logical right-turn scenario needs that a fixed one does not: a
constraint that says which way a junction lanelet turns, and a binding that
turns the pick into the lanelets the case drives.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.sweeper.bindings import RouteThroughBinding
from autoware_carla_scenario.sweeper.constraints import (
    TurnDirectionConstraint,
    find_matching_lanelets,
    parse_constraint,
)
from autoware_carla_scenario.sweeper.expand import _override_value

from . import _route_maps as rm


def _lanelet(lanelet_id: int, **attributes: str) -> Any:
    """A stand-in for a lanelet2 lanelet: an ID and a tag map (typed ``Any``,
    as it goes where a lanelet2 lanelet is taken)."""
    return SimpleNamespace(id=lanelet_id, attributes=dict(attributes))


class _Graph:
    """A routing graph over a fixed ``id -> following ids`` mapping."""

    def __init__(self, layer: dict[int, SimpleNamespace], edges: dict[int, list[int]]):
        self._layer = layer
        self._edges = edges

    def following(self, lanelet: SimpleNamespace) -> list[SimpleNamespace]:
        return [self._layer[i] for i in self._edges.get(lanelet.id, [])]

    def previous(self, lanelet: SimpleNamespace) -> list[SimpleNamespace]:
        return [
            self._layer[i]
            for i, following in sorted(self._edges.items())
            if lanelet.id in following
        ]

    # One lane wide: no lanelet has a neighbour, so a tagged one is a junction
    # lanelet (lanelet_junction.is_junction_lanelet).
    def left(self, lanelet: SimpleNamespace) -> None:
        return None

    right = adjacentLeft = adjacentRight = left


def _map(edges: dict[int, list[int]], junction: frozenset[int] = frozenset()) -> Any:
    ids = set(edges) | {i for following in edges.values() for i in following}
    layer = {
        i: _lanelet(i, **({"turn_direction": "right"} if i in junction else {}))
        for i in ids
    }
    return SimpleNamespace(laneletLayer=layer, _edges=edges)


def _tagged(lanelet_map: Any, value: str) -> list[int]:
    return sorted(
        int(ll.id)
        for ll in lanelet_map.laneletLayer
        if "turn_direction" in ll.attributes
        and str(ll.attributes["turn_direction"]) == value
    )


class TestTurnDirectionConstraint:
    def test_it_matches_only_the_direction_it_names(self) -> None:
        lanelet_map = rm.crossroads()
        graph = rm.routing_graph(lanelet_map)
        for value in ("left", "right", "straight"):
            assert _tagged(lanelet_map, value)
            assert find_matching_lanelets(
                [TurnDirectionConstraint(value=value)], lanelet_map, graph
            ) == _tagged(lanelet_map, value)

    def test_a_lanelet_outside_a_junction_never_matches(self) -> None:
        # No turn_direction tag at all: an ordinary lane, not a manoeuvre;
        # nor a turn pocket tagged beside one, before the junction (#3083).
        lanelet_map = rm.crossroads()
        lanelet_map.laneletLayer[rm.W_OUT_LANE2].attributes["turn_direction"] = "right"
        graph = rm.routing_graph(lanelet_map)
        right = find_matching_lanelets(
            [TurnDirectionConstraint(value="right")], lanelet_map, graph
        )
        assert rm.W_IN2 not in right and rm.W_OUT_LANE2 not in right
        assert right == [
            i for i in _tagged(lanelet_map, "right") if i != rm.W_OUT_LANE2
        ]

    def test_unbound_it_reads_the_loaded_map(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from autoware_carla_scenario.coordinate.map_manager import MapManager

        lanelet_map = rm.crossroads()
        loaded = SimpleNamespace(
            lanelet_map=lanelet_map, routing_graph=rm.routing_graph(lanelet_map)
        )
        monkeypatch.setattr(MapManager, "get_instance", classmethod(lambda cls: loaded))
        right = TurnDirectionConstraint(value="right")
        for lanelet_id in _tagged(lanelet_map, "right"):
            assert right.evaluate(lanelet_map.laneletLayer[lanelet_id])
        assert not right.evaluate(lanelet_map.laneletLayer[rm.W_IN2])

    def test_an_unknown_direction_is_refused_when_it_is_written(self) -> None:
        # Caught at parse time, not silently matching nothing on every lanelet.
        with pytest.raises(ValueError, match="Unknown turn_direction"):
            TurnDirectionConstraint(value="sharp_right")

    def test_it_is_reachable_from_the_yaml_form(self) -> None:
        parsed = parse_constraint({"type": "turn_direction", "value": "right"})
        assert parsed == TurnDirectionConstraint(value="right")


class TestRouteThroughBinding:
    def test_it_returns_the_pick_and_what_follows_it(self) -> None:
        lanelet_map = _map({10: [20], 20: [30]})
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        result = RouteThroughBinding(
            target_key="scenario.expected_route_lanelet_ids"
        ).resolve(10, lanelet_map, graph)

        assert result.value == [10, 20]
        # It describes the route, not where the ego starts.
        assert result.lanelet_id_override is None

    def test_depth_walks_further_down_the_graph(self) -> None:
        lanelet_map = _map({10: [20], 20: [30], 30: [40]})
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        result = RouteThroughBinding(target_key="k", depth=3).resolve(
            10, lanelet_map, graph
        )

        assert result.value == [10, 20, 30, 40]

    def test_a_fork_resolves_the_same_way_every_time(self) -> None:
        lanelet_map = _map({10: [31, 22], 22: [], 31: []})
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        result = RouteThroughBinding(target_key="k").resolve(10, lanelet_map, graph)

        # Lowest ID, whatever order the graph hands them back in -- the same
        # map has to expand to the same cases.
        assert result.value == [10, 22]

    def test_a_dead_end_raises_so_the_case_is_dropped(self) -> None:
        lanelet_map = _map({10: []})
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        with pytest.raises(ValueError, match="no following"):
            RouteThroughBinding(target_key="k").resolve(10, lanelet_map, graph)

    def test_depth_below_one_is_refused(self) -> None:
        with pytest.raises(ValueError, match="depth must be >= 1"):
            RouteThroughBinding(target_key="k", depth=0)

    def test_last_only_gives_the_end_of_the_route_as_an_id(self) -> None:
        lanelet_map = _map({10: [20], 20: [30]})
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        result = RouteThroughBinding(
            target_key="ego.goal_lanelet_id", depth=2, last_only=True
        ).resolve(10, lanelet_map, graph)

        assert result.value == 30

    def test_through_junction_goes_on_to_the_first_lanelet_out_of_it(self) -> None:
        # Town10's first right turn: 4821 and 3343 are both junction lanelets,
        # so depth 1 alone ends the route inside the junction.
        lanelet_map = _map(
            {4821: [3343], 3343: [3392], 3392: [3400]}, junction=frozenset({4821, 3343})
        )
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        def route(**kwargs: Any) -> Any:
            return (
                RouteThroughBinding(target_key="k", **kwargs)
                .resolve(4821, lanelet_map, graph)
                .value
            )

        assert route() == [4821, 3343]
        assert route(through_junction=True) == [4821, 3343, 3392]
        # Out of the junction already: depth alone decides.
        assert route(depth=3, through_junction=True) == [4821, 3343, 3392, 3400]

    def test_through_junction_refuses_a_junction_that_loops(self) -> None:
        lanelet_map = _map({1: [2], 2: [1]}, junction=frozenset({1, 2}))
        graph: Any = _Graph(lanelet_map.laneletLayer, lanelet_map._edges)

        with pytest.raises(ValueError, match="without leaving the junction"):
            RouteThroughBinding(target_key="k", through_junction=True).resolve(
                1, lanelet_map, graph
            )


class TestOverrideValue:
    def test_a_list_renders_as_a_hydra_list_without_spaces(self) -> None:
        assert _override_value([502, 193]) == "[502,193]"

    def test_an_int_keeps_its_type(self) -> None:
        # ego.goal_lanelet_id does not take 1234.0.
        assert _override_value(1234) == "1234"

    def test_a_float_is_left_alone(self) -> None:
        assert _override_value(18.6) == "18.6"

    def test_a_bool_renders_the_way_hydra_reads_it(self) -> None:
        assert _override_value(True) == "true"
