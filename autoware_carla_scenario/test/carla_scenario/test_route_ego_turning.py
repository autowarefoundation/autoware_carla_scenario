"""A route that bends tighter than the ego turns cannot place it.

No driver follows a route tighter than its ego's wheels let it turn: with
the route search's ``ego_minimum_turning_radius_m`` (and, to turn it into the
rear axle's circle, ``ego_wheelbase_m`` and ``ego_wheel_tread_m``), a match
whose reference line bends tighter between the ego's spawn and its goal,
junctions included, is skipped -- by an expansion and by a run that was not
expanded alike, as both place the ego with the same search
(``find_placed_route_matches``).  The bend is the radius of the circle
through the line 2 m either side of each point, not a vertex's own angle.

The roads here run 40 m east, bend 40 degrees to the left -- at a kink, or
on a 20 m arc -- and run on 40 m.
"""

from __future__ import annotations

import math
from typing import Any

import pytest

from autoware_carla_scenario.authoring.models import RouteSearch
from autoware_carla_scenario.route.frame import RouteFrame, ego_placement
from autoware_carla_scenario.route.model import (
    parse_route_search,
    rear_axle_radius_m,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import find_placed_route_matches

from . import _route_maps as rm

_TURN = math.radians(40.0)
#: The arc road's radius (m).
ARC_R = 20.0
_ROAD = {"segments": [{"kind": "lane", "length": {"min": 60}}]}


def _road(kind: str) -> tuple[Any, Any]:
    """A one-way road, east then 40 degrees to the left: a kink at x = 43
    (*kind* ``kink``) or a 20 m arc (``arc``)."""
    builder = rm._Builder()
    builder.lanelet(1, rm._line((0.0, 0.0), (40.0, 0.0), 2.0), ends=(0.0, 0.0))
    c, s = math.cos(_TURN), math.sin(_TURN)
    if kind == "kink":
        kink = (43.0, 0.0)
        end = (kink[0] + 7.0 * c, 7.0 * s)
        centre = [(40.0, 0.0), (41.5, 0.0), kink, (kink[0] + 1.5 * c, 1.5 * s), end]
    else:
        centre = rm._arc((40.0, ARC_R), ARC_R, -math.pi / 2, -math.pi / 2 + _TURN, 40)
        end = centre[-1]
    builder.lanelet(2, centre, ends=(0.0, _TURN))
    builder.lanelet(
        3, rm._line(end, (end[0] + 40.0 * c, end[1] + 40.0 * s), 2.0), ends=(_TURN,) * 2
    )
    return builder.map, rm.routing_graph(builder.map)


@pytest.fixture(scope="module")
def kink() -> tuple[Any, Any]:
    return _road("kink")


@pytest.fixture(scope="module")
def arc() -> tuple[Any, Any]:
    return _road("arc")


def _frame(road: tuple[Any, Any]) -> RouteFrame:
    (match,) = find_route_matches(parse_route_search(_ROAD), *road)
    assert match.lanelet_ids == (1, 2, 3)
    return RouteFrame(match, *road)


def _place(frame: RouteFrame, radius: float | None, spawn_s: float = 5.0) -> Any:
    return ego_placement(frame, spawn_s, True, 5.0, ego_path_radius_m=radius)


class TestTheBend:
    def test_a_kink_reads_as_the_circle_over_the_window(
        self, kink: tuple[Any, Any]
    ) -> None:
        """40 degrees at a vertex, read through points 2 m either side:
        ``2 / (2 sin 20deg)`` (on the centreline the bounds give), not the
        vertex's own (zero) radius."""
        tightest = _frame(kink).tightest_bend(0.0, 1000.0)
        assert tightest is not None
        radius, lanelet_id, s = tightest
        assert radius == pytest.approx(2.0 / (2.0 * math.sin(_TURN / 2)), rel=1e-2)
        assert (lanelet_id, s) == (2, pytest.approx(43.0))

    def test_an_arc_reads_as_its_radius(self, arc: tuple[Any, Any]) -> None:
        tightest = _frame(arc).tightest_bend(0.0, 1000.0)
        assert tightest is not None
        assert tightest[0] == pytest.approx(ARC_R, rel=0.01)
        assert tightest[1] == 2

    def test_a_straight_stretch_has_no_bend(self, kink: tuple[Any, Any]) -> None:
        assert _frame(kink).tightest_bend(0.0, 35.0) is None


class TestPlacing:
    def test_a_tight_kink_is_refused(self, kink: tuple[Any, Any]) -> None:
        with pytest.raises(ValueError, match="tighter than the ego turns"):
            _place(_frame(kink), 6.0)

    def test_a_smooth_bend_is_kept(self, arc: tuple[Any, Any]) -> None:
        frame = _frame(arc)
        assert _place(frame, 6.0) == _place(frame, None)

    def test_a_bend_on_the_ego_s_own_circle_is_kept(self, arc: tuple[Any, Any]) -> None:
        frame = _frame(arc)
        tightest = frame.tightest_bend(5.0, frame.length)
        assert tightest is not None
        _place(frame, tightest[0])
        with pytest.raises(ValueError, match="tighter than the ego turns"):
            _place(frame, tightest[0] + 1e-6)

    def test_a_bend_behind_the_spawn_is_not_the_ego_s(
        self, kink: tuple[Any, Any]
    ) -> None:
        _place(_frame(kink), 6.0, spawn_s=50.0)

    def test_without_a_goal_the_route_s_end_is_read(
        self, kink: tuple[Any, Any]
    ) -> None:
        with pytest.raises(ValueError, match="tighter than the ego turns"):
            ego_placement(_frame(kink), 5.0, False, 0.0, ego_path_radius_m=6.0)


class TestTheSearch:
    def test_the_rear_axle_s_circle(self) -> None:
        """The outer front wheel's 6 m circle, a 4 m wheelbase and a 2 m
        track: ``sqrt(36 - 16) - 1``; without both, the 6 m itself."""
        spec = parse_route_search(
            {
                **_ROAD,
                "ego_minimum_turning_radius_m": 6.0,
                "ego_wheelbase_m": 4.0,
                "ego_wheel_tread_m": 2.0,
            }
        )
        assert spec.ego_path_radius_m == pytest.approx(math.sqrt(20.0) - 1.0)
        bare = parse_route_search({**_ROAD, "ego_minimum_turning_radius_m": 6.0})
        assert bare.ego_path_radius_m == 6.0
        assert rear_axle_radius_m(6.0) == 6.0

    def test_none_checks_no_bend(self) -> None:
        assert parse_route_search(_ROAD).ego_path_radius_m is None

    @pytest.mark.parametrize(
        "raw, expected",
        [
            ({"ego_wheelbase_m": 4.0}, "go together"),
            ({"ego_wheel_tread_m": 2.0}, "go together"),
            (
                {"ego_wheelbase_m": 4.0, "ego_wheel_tread_m": 2.0},
                "need ego_minimum_turning_radius_m",
            ),
            (
                {
                    "ego_minimum_turning_radius_m": 4.0,
                    "ego_wheelbase_m": 4.0,
                    "ego_wheel_tread_m": 2.0,
                },
                "longer than ego_wheelbase_m",
            ),
            (
                {
                    "ego_minimum_turning_radius_m": 4.1,
                    "ego_wheelbase_m": 4.0,
                    "ego_wheel_tread_m": 2.0,
                },
                "turns no circle",
            ),
        ],
    )
    def test_what_does_not_say_how_it_turns_is_refused(
        self, raw: dict[str, Any], expected: str
    ) -> None:
        with pytest.raises(ValueError, match=expected):
            parse_route_search({**_ROAD, **raw})

    @pytest.mark.parametrize(
        "key",
        ["ego_minimum_turning_radius_m", "ego_wheelbase_m", "ego_wheel_tread_m"],
    )
    @pytest.mark.parametrize("bad", [0, -1.0, float("nan"), float("inf"), True, ""])
    def test_anything_but_a_length_is_refused(self, key: str, bad: Any) -> None:
        with pytest.raises(ValueError, match=key):
            parse_route_search({**_ROAD, key: bad})

    def test_the_document_hands_it_to_the_search(self) -> None:
        raw = {
            **_ROAD,
            "ego_minimum_turning_radius_m": 6.0,
            "ego_wheelbase_m": 4.0,
            "ego_wheel_tread_m": 2.0,
        }
        spec = parse_route_search(RouteSearch.model_validate(raw).to_sweep_dict())
        assert (
            spec.ego_minimum_turning_radius_m,
            spec.ego_wheelbase_m,
            spec.ego_wheel_tread_m,
        ) == (6.0, 4.0, 2.0)
        plain = RouteSearch.model_validate(_ROAD).to_sweep_dict()
        assert not {k for k in plain if k.startswith("ego_w") or "turning" in k}

    def test_the_document_refuses_a_boolean(self) -> None:
        with pytest.raises(ValueError):
            RouteSearch.model_validate({**_ROAD, "ego_wheelbase_m": True})


class TestTheMatchesCounted:
    def test_a_kink_is_skipped(self, kink: tuple[Any, Any]) -> None:
        plain = find_placed_route_matches(parse_route_search(_ROAD), *kink)
        tight = find_placed_route_matches(
            parse_route_search({**_ROAD, "ego_minimum_turning_radius_m": 6.0}), *kink
        )
        assert plain.placed
        assert tight.placed == []
        assert tight.skipped == plain.skipped + len(plain.placed)

    def test_the_track_and_wheelbase_keep_what_the_radius_alone_skips(
        self, arc: tuple[Any, Any]
    ) -> None:
        """A 21 m outer circle is wider than the 20 m arc; the rear axle's,
        ``sqrt(21^2 - 4^2) - 1`` (19.6 m), is not."""
        alone = {**_ROAD, "ego_minimum_turning_radius_m": 21.0}
        assert find_placed_route_matches(parse_route_search(alone), *arc).placed == []
        axles = {**alone, "ego_wheelbase_m": 4.0, "ego_wheel_tread_m": 2.0}
        placed = find_placed_route_matches(parse_route_search(axles), *arc).placed
        plain = find_placed_route_matches(parse_route_search(_ROAD), *arc).placed
        assert [p.match for p in placed] == [p.match for p in plain]
