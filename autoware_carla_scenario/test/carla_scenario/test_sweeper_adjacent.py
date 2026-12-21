"""The lanelet beside a pick, for a vehicle that drives alongside the ego."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest

from autoware_carla_scenario.sweeper.bindings import AdjacentBinding, parse_binding

from . import _route_maps as rm


class _Graph:
    """A routing graph that knows only who is beside whom."""

    def __init__(self, left: dict[int, int], right: dict[int, int]) -> None:
        self._left, self._right = left, right

    def left(self, lanelet: SimpleNamespace) -> SimpleNamespace | None:
        found = self._left.get(lanelet.id)
        return None if found is None else SimpleNamespace(id=found)

    def right(self, lanelet: SimpleNamespace) -> SimpleNamespace | None:
        found = self._right.get(lanelet.id)
        return None if found is None else SimpleNamespace(id=found)


# Stand-ins for lanelet2's map and routing graph, so typed `Any`.
_MAP: Any = SimpleNamespace(laneletLayer={i: SimpleNamespace(id=i) for i in (1, 2, 3)})
_GRAPH: Any = _Graph(left={2: 1}, right={2: 3})


@pytest.mark.parametrize(("side", "beside"), [("left", 1), ("right", 3)])
def test_it_returns_the_lanelet_on_that_side(side: str, beside: int) -> None:
    result = AdjacentBinding(target_key="scenario.npc_lanelet_id", side=side).resolve(
        2, _MAP, _GRAPH
    )
    assert result.value == beside
    # It names another vehicle's lanelet, not where the ego starts.
    assert result.lanelet_id_override is None


def test_no_lane_on_that_side_raises_so_the_case_is_dropped() -> None:
    with pytest.raises(ValueError, match="no lane to change into on its left"):
        AdjacentBinding(target_key="k", side="left").resolve(1, _MAP, _GRAPH)


def test_it_is_reachable_from_the_yaml_form() -> None:
    binding = parse_binding(
        "scenario.npc_lanelet_id", {"type": "adjacent", "side": "right"}
    )
    assert binding == AdjacentBinding(
        target_key="scenario.npc_lanelet_id", side="right"
    )


def test_an_unknown_side_is_refused() -> None:
    with pytest.raises(
        ValueError,
        match=r"adjacent side must be one of \[.left., .right., .kerb., .opposite.\], got .up.",
    ):
        AdjacentBinding(target_key="k", side="up")
    # As a route search names it: offside is opposite.
    assert AdjacentBinding(target_key="k", side="offside").side == "opposite"


@pytest.mark.parametrize("traffic", ["right_hand", "left_hand"])
def test_the_kerb_side_is_read_off_the_map(traffic: str) -> None:
    """On the crossroads' W approach (two lanes, the opposite road beside the
    inner one) the kerb is the outer lane's side: the right in right-hand
    traffic, the left on the mirror image, left-hand traffic.  Either way
    ``side: kerb`` binds the outer lane, and ``opposite`` has none."""
    lanelet_map = rm.crossroads()
    if traffic == "left_hand":
        lanelet_map = rm.mirrored(lanelet_map)
    graph = rm.routing_graph(lanelet_map)
    kerb = AdjacentBinding(target_key="k", side="kerb")
    assert kerb.resolve(rm.W_IN2, lanelet_map, graph).value == rm.W_OUT_LANE2
    named = "right" if traffic == "right_hand" else "left"
    by_name = AdjacentBinding(target_key="k", side=named)
    assert by_name.resolve(rm.W_IN2, lanelet_map, graph).value == rm.W_OUT_LANE2
    other = "left" if named == "right" else "right"
    with pytest.raises(
        ValueError, match=rf"no lane to change into on its opposite side \({other}\)"
    ):
        AdjacentBinding(target_key="k", side="opposite").resolve(
            rm.W_IN2, lanelet_map, graph
        )


def test_the_kerb_side_is_reachable_from_the_yaml_form() -> None:
    binding = parse_binding(
        "scenario.npc_lanelet_id", {"type": "adjacent", "side": "kerb"}
    )
    assert binding == AdjacentBinding(target_key="scenario.npc_lanelet_id", side="kerb")
