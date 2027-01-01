"""The route search: a drive as a pattern of road, found on a Lanelet2 map.

Most tests run on the synthetic crossroads of :mod:`._route_maps` -- a
signalised approach from the west with a lane beside it, crosswalks on the W
and E legs, an E road that bends 45 degrees to the left, and a one-way road
elsewhere -- and a few on the nishishinjuku fixture map, to show a realistic
pattern is found on a real one.
"""

from __future__ import annotations

import math
import re
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
from pathlib import Path
from typing import Any

import pytest

from autoware_carla_scenario.authoring.models import RouteSearch
from autoware_carla_scenario.route.model import (
    DEFAULT_MAX_MATCHES,
    JunctionSegmentSpec,
    LaneSegmentSpec,
    Range,
    RouteMatch,
    RouteSegmentMatch,
    anchor_needs_map,
    anchor_problem,
    parse_anchor,
    parse_cross,
    parse_route_search,
)
from autoware_carla_scenario.route.geometry import map_features
from autoware_carla_scenario.route.search import find_route_matches, lane_shape
from autoware_carla_scenario.route.stop_index import light_clearance_m
from autoware_carla_scenario.authoring.hydra_config import ROUTE_EXCLUDED_KEYS
from autoware_carla_scenario.sweeper import expand as expand_module
from autoware_carla_scenario.sweeper.expand import expand_route, expand_sweep

from . import _route_maps as rm

_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    return lanelet_map, rm.routing_graph(lanelet_map)


def _find(road: tuple[Any, Any], **search: Any) -> list[RouteMatch]:
    lanelet_map, graph = road
    return find_route_matches(parse_route_search(search), lanelet_map, graph)


def _lane(**kw: Any) -> dict[str, Any]:
    return {"kind": "lane", **kw}


def _junction(**kw: Any) -> dict[str, Any]:
    return {"kind": "junction", **kw}


def _ends(
    road: tuple[Any, Any], length_max: float, **lane: Any
) -> list[tuple[Any, float]]:
    """``(lanelet ids, end_s)`` of each match of a lone lane segment at most
    *length_max* m long, with *lane*'s other attributes."""
    matches = _find(road, segments=[_lane(length={"max": length_max}, **lane)])
    return [(m.lanelet_ids, round(m.end_s, 6)) for m in matches]


# ---------------------------------------------------------------------------
# The search, read
# ---------------------------------------------------------------------------


class TestParsing:
    def test_a_full_search_is_read(self) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    _lane(length={"min": 30, "max": 60}, lanes_left={"min": 1}),
                    _junction(turn="left", traffic_light=True, crosswalk_exit="no"),
                    _lane(shape="curved_left"),
                ],
                "ego_spawn_s": 5,
                "ego_goal_margin": 2,
                "max_matches": 3,
                "seed": 7,
            }
        )
        assert spec.junction_count == 1
        first, junction, _last = spec.segments
        assert isinstance(first, LaneSegmentSpec)
        assert isinstance(junction, JunctionSegmentSpec)
        assert first.length.min == 30 and first.length.max == 60
        assert first.lanes_left.min == 1 and first.lanes_left.max is None
        # YAML 1.1's bare yes/no arrive as booleans.
        assert junction.traffic_light == "yes"
        assert junction.crosswalk_exit == "no"
        assert (spec.ego_spawn_s, spec.ego_goal_margin, spec.seed) == (5.0, 2.0, 7)

    def test_a_timeout_is_read(self) -> None:
        spec = parse_route_search(
            {
                "segments": [_lane()],
                "timeout": {
                    "lane_speed_mps": 5,
                    "junction_speed_mps": 1.5,
                    "margin_s": 30,
                },
            }
        )
        assert spec.timeout is not None
        assert (
            spec.timeout.lane_speed_mps,
            spec.timeout.junction_speed_mps,
            spec.timeout.margin_s,
        ) == (5.0, 1.5, 30.0)
        assert parse_route_search({"segments": [_lane()]}).timeout is None

    @pytest.mark.parametrize(
        ("timeout", "message"),
        [
            (30, r"^timeout must be a mapping"),
            ({"lane_speed_mps": 5}, r"^timeout\.junction_speed_mps is required"),
            (
                {"lane_speed_mps": 0, "junction_speed_mps": 1},
                r"^timeout\.lane_speed_mps must be positive",
            ),
            (
                {"lane_speed_mps": 5, "junction_speed_mps": float("nan")},
                r"^timeout\.junction_speed_mps must be finite",
            ),
            (
                {"lane_speed_mps": 5, "junction_speed_mps": 1, "margin_s": -1},
                r"^timeout\.margin_s must not be negative",
            ),
            (
                {"lane_speed_mps": 5, "junction_speed_mps": 1, "speed": 1},
                r"^timeout does not take \['speed'\]",
            ),
        ],
    )
    def test_a_malformed_timeout_is_refused(self, timeout: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search({"segments": [_lane()], "timeout": timeout})

    def test_the_timeout_is_the_drive_from_the_spawn_to_the_goal(self) -> None:
        # 40 m of lane, a 30 m junction and 20 m of lane: from the spawn at
        # 10 m to the goal 5 m before the end, 30 m and 15 m of lane at 5 m/s
        # (9 s), the junction at 1.5 m/s (20 s), a stop's 8 s and 30 s more.
        match = RouteMatch(
            (1, 2, 3),
            0.0,
            20.0,
            (
                RouteSegmentMatch("lane", 0.0, 40.0, (1,)),
                RouteSegmentMatch("junction", 40.0, 70.0, (2,), "left"),
                RouteSegmentMatch("lane", 70.0, 90.0, (3,)),
            ),
        )
        spec = parse_route_search(
            {
                "segments": [_lane(), _junction(), _lane()],
                "ego_spawn_s": 10,
                "ego_goal_margin": 5,
                "ego_stops": [{"ds": 20, "dwell_s": 8}],
                "timeout": {
                    "lane_speed_mps": 5,
                    "junction_speed_mps": 1.5,
                    "margin_s": 30,
                },
            }
        )
        assert spec.timeout_seconds(match) == pytest.approx(30 + 9 + 20 + 8)
        # Without a goal the ego drives to the route's end.
        assert replace(spec, ego_goal=False).timeout_seconds(match) == pytest.approx(68)
        assert replace(spec, timeout=None).timeout_seconds(match) is None

    # ego_goal is read strictly, not by truthiness: "false" hands over no
    # goal, as the docs say, and a typo is refused, named (#1756).
    @pytest.mark.parametrize(
        ("value", "goal"),
        [
            (False, False),
            ("false", False),
            ("off", False),
            (0, False),
            (True, True),
            ("yes", True),
            (1, True),
            (None, True),
        ],
    )
    def test_ego_goal_is_read_strictly(self, value: Any, goal: bool) -> None:
        spec = parse_route_search({"segments": [_lane()], "ego_goal": value})
        assert spec.ego_goal is goal

    def test_ego_goal_defaults_to_true(self) -> None:
        assert parse_route_search({"segments": [_lane()]}).ego_goal is True

    @pytest.mark.parametrize(("value", "shown"), [("ture", "'ture'"), (2, "2")])
    def test_a_bad_ego_goal_is_refused_naming_it(self, value: Any, shown: str) -> None:
        with pytest.raises(
            ValueError, match=f"^ego_goal must be true or false, got {shown}$"
        ):
            parse_route_search({"segments": [_lane()], "ego_goal": value})

    @pytest.mark.parametrize(
        ("search", "message"),
        [
            ({"segments": []}, "at least one segment"),
            ({"segments": [{"kind": "road"}]}, "'lane' or 'junction'"),
            ({"segments": [_lane(turn="left")]}, "does not take"),
            ({"segments": [_junction(lanes_left={"max": 3})]}, "does not take"),
            ({"segments": [_lane(length={"min": 9, "max": 3})]}, "above its max"),
            ({"segments": [_lane(shape="wiggly")]}, "shape must be one of"),
            ({"segments": [_junction(traffic_light="maybe")]}, "traffic_light"),
            ({"segments": [_lane(private="maybe")]}, "private"),
            ({"segments": [_junction(private="maybe")]}, "private"),
            (
                {
                    "segments": [
                        _junction(
                            paths=[{"approach": "left", "turn": "left", "private": 1}]
                        )
                    ]
                },
                "private",
            ),
            ({"segments": [_lane(lanes_left={"min": 1.5})]}, "a count"),
            ({"segments": [_lane(lanes_left=1.5)]}, "lanes_left is a count"),
            ({"segments": [_lane(lanes_right=2.5)]}, "lanes_right is a count"),
            (
                {"segments": [_lane(length=float("inf"))]},
                r"segments\[0\]\.length: a range bound must be finite",
            ),
            ({"segments": [_lane()], "max_matches": 0}, "max_matches"),
            ({"segments": [_lane()], "ego_stops": {"ds": 1}}, "ego_stops must be"),
            ({"segments": [_lane()], "ego_stops": [{"at": 1}]}, "does not take"),
            (
                {"segments": [_lane()], "ego_stops": [{"dwell_s": 0}]},
                r"ego_stops\[0\]\.dwell_s must be positive",
            ),
            (
                {"segments": [_lane()], "ego_stops": [{"ds": float("nan")}]},
                r"ego_stops\[0\]\.ds must be finite",
            ),
            (
                {"segments": [_lane()], "ego_stops": [{"anchor": "kerb"}]},
                "not a route anchor",
            ),
            ({"segments": [_lane()], "colour": 1}, "does not take"),
        ],
    )
    def test_a_malformed_search_says_what_is_wrong(
        self, search: dict[str, Any], message: str
    ) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search(search)

    @pytest.mark.parametrize("position", [0, 2])
    def test_a_lane_min_beyond_the_default_max_needs_a_max(self, position: int) -> None:
        """#2551: with no max a lane segment is grown to 300 m at most, so a
        longer min could never be met -- a first or middle segment never
        matched, and a last one ended at 300 m, short of its min."""
        segments: list[dict[str, Any]] = [_lane(), _junction(), _lane()]
        segments[position] = _lane(length={"min": 400})
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": segments})
        assert str(error.value) == (
            f"segments[{position}].length.min 400 m is above the 300 m a lane "
            "segment with no max is grown to; set length.max too"
        )

    def test_a_junction_min_beyond_300_m_is_taken(self) -> None:
        # A junction segment is not grown to a default max: its min stands.
        spec = parse_route_search({"segments": [_junction(length={"min": 400})]})
        assert spec.segments[0].length.min == 400.0

    @pytest.mark.parametrize("key", ["sight_left", "sight_offside"])
    @pytest.mark.parametrize("sight", [{"min": 150}, {"min": 150, "max": 200}, 150])
    def test_a_sight_min_beyond_the_measured_reach_is_refused(
        self, key: str, sight: Any
    ) -> None:
        """#3730: a sight distance is measured 100 m down an approach at
        most, so a longer min could never be met -- the search measured
        every junction's point cloud and matched none.  A bare number is
        that min too."""
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [_lane(), _junction(**{key: sight})]})
        assert str(error.value) == (
            f"segments[1].{key}.min 150 m is above the 100 m a sight distance "
            "is measured to"
        )

    def test_a_negative_sight_max_is_refused(self) -> None:
        # #3730: a sight distance is never below 0.
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [_junction(sight_right={"max": -5})]})
        assert str(error.value) == "segments[0].sight_right.max must not be negative"

    @pytest.mark.parametrize(
        ("sight", "asked"),
        [
            ({"min": 100}, True),
            (100, True),
            ({"max": 0}, True),
            (0, True),
            # Holds every sight distance: taken, and parsed as asking nothing.
            ({"min": 0, "max": 150}, False),
        ],
    )
    def test_a_sight_the_search_can_meet_is_taken(
        self, sight: Any, asked: bool
    ) -> None:
        # A lane seen all the way measures exactly 100 m, a corner blind
        # from the start 0 m (lane_sight).
        (junction,) = parse_route_search(
            {"segments": [_junction(sight_left=sight)]}
        ).segments
        assert isinstance(junction, JunctionSegmentSpec)
        assert junction.sight_left.is_set is asked

    @pytest.mark.parametrize(
        "length", [{"min": 300}, {"min": 400, "max": 500}, {"min": 0}, {}]
    )
    def test_a_lane_min_the_search_can_meet_is_taken(
        self, length: dict[str, float]
    ) -> None:
        (lane,) = parse_route_search({"segments": [_lane(length=length)]}).segments
        assert isinstance(lane, LaneSegmentSpec)
        assert lane.length.min == length.get("min")
        assert lane.max_length >= (lane.length.min or 0.0)

    @pytest.mark.parametrize("key", ["shape", "turn"])
    @pytest.mark.parametrize("value", [False, 0, "", " ", True, ["left"]])
    def test_a_shape_or_turn_that_is_no_text_is_refused_showing_it(
        self, key: str, value: Any
    ) -> None:
        """#2161: false, 0 or '' read as any, so a mistyped constraint
        matched every segment."""
        segment = _lane(shape=value) if key == "shape" else _junction(turn=value)
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [segment]})
        assert str(error.value).startswith(f"segments[0].{key} must be one of [")
        assert str(error.value).endswith(f"], got {value!r}")

    def test_a_null_shape_or_turn_is_any(self) -> None:
        spec = parse_route_search(
            {"segments": [_lane(shape=None), _junction(turn=None)]}
        )
        lane, junction = spec.segments
        assert isinstance(lane, LaneSegmentSpec) and lane.shape == "any"
        assert isinstance(junction, JunctionSegmentSpec) and junction.turn == "any"

    @pytest.mark.parametrize(("value", "shown"), [(None, "None"), (False, "False")])
    def test_a_kind_that_names_none_is_refused_showing_it(
        self, value: Any, shown: str
    ) -> None:
        """#2161: null was shown as the text 'None'."""
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [{"kind": value}]})
        assert str(error.value) == (
            f"segments[0].kind must be 'lane' or 'junction', got {shown}"
        )

    @pytest.mark.parametrize("value", [0, False, "", 0.0, 5, "lane", {}])
    def test_segments_that_are_not_a_list_are_refused(self, value: Any) -> None:
        """A falsy ``segments`` is not read as no segments (#2134)."""
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": value})
        assert str(error.value) == "route segments must be a list"

    @pytest.mark.parametrize("search", [{}, {"segments": None}, {"segments": []}])
    def test_missing_null_or_empty_segments_are_none(
        self, search: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError) as error:
            parse_route_search(search)
        assert str(error.value) == "a route search needs at least one segment"

    @pytest.mark.parametrize(
        ("field", "value", "message"),
        [
            ("ego_spawn_s", float("nan"), r"^ego_spawn_s must be finite"),
            ("ego_spawn_s", float("inf"), r"^ego_spawn_s must be finite"),
            ("ego_spawn_s", "nan", r"^ego_spawn_s must be finite"),
            ("ego_spawn_s", -1.0, r"^ego_spawn_s must not be negative"),
            ("ego_spawn_s", "far", r"^ego_spawn_s must be a number"),
            ("ego_spawn_s", True, r"^ego_spawn_s must be a number, got True$"),
            ("ego_spawn_s", "", r"^ego_spawn_s must be a number, got ''$"),
            ("ego_goal_margin", False, r"^ego_goal_margin must be a number"),
            ("ego_goal_margin", " ", r"^ego_goal_margin must be a number"),
            ("ego_goal_margin", float("nan"), r"^ego_goal_margin must be finite"),
            ("ego_goal_margin", float("inf"), r"^ego_goal_margin must be finite"),
            ("ego_goal_margin", -0.5, r"^ego_goal_margin must not be negative"),
            ("match_index", 2.7, r"^match_index must be a whole number"),
            ("match_index", True, r"^match_index must be a whole number"),
            ("match_index", float("nan"), r"^match_index must be a whole number"),
            ("match_index", "1.5", r"^match_index must be a whole number"),
            ("max_matches", 2.5, r"^max_matches must be a whole number"),
            ("max_matches", False, r"^max_matches must be a whole number"),
            ("seed", 7.5, r"^seed must be a whole number"),
            ("ego_spawn_d_lane", 0.5, r"^ego_spawn_d_lane must be a whole number"),
            ("ego_spawn_d_lane", True, r"^ego_spawn_d_lane must be a whole number"),
        ],
    )
    def test_a_malformed_ego_or_count_names_its_field(
        self, field: str, value: Any, message: str
    ) -> None:
        """NaN, infinities and fractional counts are refused by name (#1114)."""
        search = {"segments": [_lane()], field: value}
        with pytest.raises(ValueError, match=message):
            parse_route_search(search)
        # The authoring model refuses what the run would.
        with pytest.raises(ValueError, match=field):
            RouteSearch.model_validate(search)

    def test_the_ego_may_stop_on_the_way(self) -> None:
        """#3528: a bus stop, as a place along the route and a dwell."""
        search = {
            "segments": [_lane()],
            "ego_stops": [{"anchor": "end", "ds": -30, "offset": -1, "dwell_s": 15}],
        }
        (stop,) = parse_route_search(search).ego_stops
        assert (stop.anchor, stop.ds, stop.offset, stop.dwell_s) == (
            "end",
            -30.0,
            -1.0,
            15.0,
        )
        (default,) = parse_route_search(
            {"segments": [_lane()], "ego_stops": [{}]}
        ).ego_stops
        assert (default.anchor, default.ds, default.dwell_s) == (None, 0.0, 10.0)
        # The document keeps them, and hands them to the search.
        sweep = RouteSearch.model_validate(search).to_sweep_dict()
        assert sweep["ego_stops"] == [
            {
                "anchor": "end",
                "ds": -30.0,
                "offset": -1.0,
                "dwell_s": 15.0,
            }
        ]
        # A side other than the default is written.
        search["ego_stops"][0]["side"] = "kerb"
        assert (
            RouteSearch.model_validate(search).to_sweep_dict()["ego_stops"][0]["side"]
            == "kerb"
        )
        # None: the search is written as it was.
        assert (
            "ego_stops"
            not in RouteSearch.model_validate({"segments": [_lane()]}).to_sweep_dict()
        )
        for bad in ({"dwell_s": 0}, {"ds": True}, {"anchor": "kerb"}):
            with pytest.raises(ValueError):
                RouteSearch.model_validate({"segments": [_lane()], "ego_stops": [bad]})

    def test_the_ego_may_spawn_lanes_across_from_the_route(self) -> None:
        """#3515: an ego that must change lanes to follow the route."""
        assert parse_route_search({"segments": [_lane()]}).ego_spawn_d_lane == 0
        for d_lane in (1, -2):
            search = {"segments": [_lane()], "ego_spawn_d_lane": d_lane}
            assert parse_route_search(search).ego_spawn_d_lane == d_lane
            # The document keeps it, and hands it to the search.
            sweep = RouteSearch.model_validate(search).to_sweep_dict()
            assert sweep["ego_spawn_d_lane"] == d_lane
        # On the route (the default), the search is written as it was.
        assert (
            "ego_spawn_d_lane"
            not in RouteSearch.model_validate(
                {"segments": [_lane()], "ego_spawn_d_lane": 0}
            ).to_sweep_dict()
        )

    @pytest.mark.parametrize("field", ["match_index", "max_matches", "seed"])
    @pytest.mark.parametrize("blank", ["", "  "])
    def test_a_blank_count_is_refused_not_read_as_the_default(
        self, field: str, blank: str
    ) -> None:
        """#2266: a blank was read as the default, so a Hydra override such as
        ``sweep.route.max_matches=`` silently did nothing; only null is."""
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [_lane()], field: blank})
        assert str(error.value) == f"{field} must be a whole number, got {blank!r}"
        with pytest.raises(ValueError, match=field):
            RouteSearch.model_validate({"segments": [_lane()], field: blank})
        spec = parse_route_search({"segments": [_lane()], field: None})
        assert (spec.match_index, spec.max_matches, spec.seed) == (
            0,
            DEFAULT_MAX_MATCHES,
            None,
        )

    def test_whole_floats_are_counts(self) -> None:
        """YAML or Hydra may hand a count over as ``2.0``; both readers take it."""
        search = {
            "segments": [_lane()],
            "match_index": 2.0,
            "max_matches": "5",
            "seed": 7.0,
        }
        spec = parse_route_search(search)
        assert (spec.match_index, spec.max_matches, spec.seed) == (2, 5, 7)
        assert isinstance(spec.match_index, int) and isinstance(spec.seed, int)
        model = RouteSearch.model_validate(search)
        assert (model.match_index, model.max_matches, model.seed) == (2, 5, 7)

    @pytest.mark.parametrize("kind", ["lane", "junction"])
    @pytest.mark.parametrize("bound", [0, -5])
    def test_a_segments_length_max_must_be_positive(
        self, kind: str, bound: int
    ) -> None:
        """A junction segment holds length.max to what a lane segment does."""
        search = {"segments": [{"kind": kind, "length": {"max": bound}}]}
        with pytest.raises(ValueError, match=r"segments\[0\]\.length\.max must be"):
            parse_route_search(search)
        with pytest.raises(ValueError, match="length.max"):
            RouteSearch.model_validate(search)

    def test_a_bare_number_is_a_count_only_when_whole(self) -> None:
        """A bare number is held to ``whole`` as a mapping is (#796)."""
        name = "segments[0].lanes_left"
        assert Range.parse(name, 2, whole=True) == Range(2.0, 2.0)
        assert Range.parse(name, 2.0, whole=True) == Range(2.0, 2.0)
        assert Range.parse("segments[0].length", 1.5) == Range(1.5, 1.5)
        with pytest.raises(ValueError, match=r"lanes_left is a count, a whole number"):
            Range.parse(name, 1.5, whole=True)
        with pytest.raises(ValueError, match=r"lanes_left\.min is a count"):
            Range.parse(name, {"min": 1.5, "max": 1.5}, whole=True)

    @pytest.mark.parametrize("bound", ["min", "max"])
    @pytest.mark.parametrize("raw", [True, False, "", "  "])
    def test_a_boolean_or_blank_bound_is_refused_with_its_name(
        self, bound: str, raw: Any
    ) -> None:
        """#2143: ``float(True)`` read ``{min: true}`` as 1, and a blank as
        an open bound; only null leaves a bound open."""
        for name, whole in (
            ("segments[0].length", False),
            ("segments[0].lanes_left", True),
        ):
            with pytest.raises(ValueError) as error:
                Range.parse(name, {bound: raw}, whole=whole)
            assert str(error.value) == f"{name}.{bound} must be a number, got {raw!r}"
        assert Range.parse("segments[0].length", {bound: None}) == Range()
        if not isinstance(raw, str):
            search = {"segments": [{"kind": "lane", "length": {bound: raw}}]}
            with pytest.raises(ValueError, match=rf"length\.{bound}"):
                RouteSearch.model_validate(search)

    def test_an_infinite_bare_number_is_refused_with_its_name(self) -> None:
        for whole in (False, True):
            with pytest.raises(
                ValueError, match=r"^segments\[0\]\.lanes_left: a range bound"
            ):
                Range.parse("segments[0].lanes_left", float("inf"), whole=whole)
            with pytest.raises(ValueError, match=r"^segments\[0\]\.length: a range"):
                Range.parse("segments[0].length", float("-inf"), whole=whole)

    def test_a_whole_number_too_big_for_a_float_is_refused_with_its_name(
        self,
    ) -> None:
        """#1652: ``float()`` raises OverflowError on ``10**400``."""
        for value in (10**400, {"min": 10**400}, {"max": -(10**400)}):
            with pytest.raises(
                ValueError,
                match=r"^segments\[0\]\.length: a range bound must be finite",
            ):
                Range.parse("segments[0].length", value)
        for field in ("ego_spawn_s", "ego_goal_margin"):
            with pytest.raises(
                ValueError, match=rf"^{field} must be finite, got 1000+$"
            ):
                parse_route_search({"segments": [_lane()], field: 10**400})
        # A number no int whose float() overflows (an int is taken as it is).
        with pytest.raises(ValueError, match=r"^match_index must be a whole number"):
            parse_route_search(
                {"segments": [_lane()], "match_index": Fraction(10**400)}
            )

    def test_anchors(self) -> None:
        assert parse_anchor("start") == ("start", -1, "")
        assert parse_anchor("junction:1:exit") == ("junction", 1, "exit")
        assert parse_anchor("segment:0:end") == ("segment", 0, "end")
        with pytest.raises(ValueError, match="not a route anchor"):
            parse_anchor("junction:1:start")
        assert anchor_problem("junction:1:entry", 3, 1) is not None
        assert anchor_problem("segment:2:end", 3, 1) is None
        assert anchor_problem(None, 0, 0) is None

    def test_anchors_placed_on_the_map(self) -> None:
        assert parse_anchor("junction:0:centre") == ("junction", 0, "centre")
        assert parse_anchor("cross:1:left") == ("cross", 1, "left")
        assert parse_anchor("cross:0:opposite:straight:2") == (
            "cross",
            0,
            "opposite:straight:2",
        )
        assert parse_cross("opposite:straight:2") == ("opposite", "straight", 2)
        assert parse_cross("left:any") == ("left", None, None)
        assert parse_cross("same") == ("same", None, None)
        for bad in ("cross:0:behind", "cross:0:left:uturn", "cross:0:left:left:0"):
            with pytest.raises(ValueError, match="not a route anchor"):
                parse_anchor(bad)
        assert anchor_needs_map("cross:0:left") and anchor_needs_map(
            "junction:0:centre"
        )
        assert not anchor_needs_map("junction:0:entry") and not anchor_needs_map(None)
        assert anchor_problem("cross:1:left", 3, 1) is not None
        assert anchor_problem("junction:0:centre", 3, 1) is None
        # A path is counted within a turn, as RouteCrossingPose refuses a path
        # without one: any:<path> could never resolve on a run.
        problem = anchor_problem("cross:0:left:any:2", 3, 1)
        assert problem is not None and "counted within a turn" in problem
        with pytest.raises(ValueError, match="counted within a turn"):
            parse_anchor("cross:0:left:any:1")
        with pytest.raises(ValueError, match="counted within a turn"):
            parse_cross("left:any:1")
        assert anchor_problem("cross:0:left:straight:2", 3, 1) is None
        # A segment's crosswalk is a lane segment's (#4292); without the
        # kinds only the index is checked.
        kinds = ["lane", "junction", "lane"]
        problem = anchor_problem("segment:1:crosswalk", 3, 1, kinds)
        assert problem is not None and "segment 1 is no lane segment" in problem
        assert anchor_problem("segment:2:crosswalk", 3, 1, kinds) is None
        assert anchor_problem("segment:1:end", 3, 1, kinds) is None
        assert anchor_problem("segment:1:crosswalk", 3, 1) is None
        match = RouteMatch(
            (1, 2), 0.0, 10.0, (RouteSegmentMatch("lane", 0.0, 20.0, (1, 2)),)
        )
        with pytest.raises(ValueError, match="placed on the map"):
            match.anchor_s("cross:0:left")

    def test_shape_thresholds(self) -> None:
        import math

        assert lane_shape(math.radians(14.9)) == "straight"
        assert lane_shape(math.radians(-15.0)) == "straight"
        assert lane_shape(math.radians(15.1)) == "curved_left"
        assert lane_shape(math.radians(-40)) == "curved_right"


# ---------------------------------------------------------------------------
# Junctions
# ---------------------------------------------------------------------------


class TestJunctions:
    @pytest.mark.parametrize(
        ("turn", "junction", "exit_"),
        [
            ("left", rm.J[("W", "N")], rm.N_OUT),
            ("right", rm.J[("W", "S")], rm.S_OUT),
            ("straight", rm.J[("W", "E")], rm.E_OUT1),
        ],
    )
    def test_each_turn_is_found_from_the_signalised_approach(
        self, road: tuple[Any, Any], turn: str, junction: int, exit_: int
    ) -> None:
        matches = _find(
            road,
            segments=[
                _lane(length={"min": 30, "max": 60}),
                _junction(turn=turn, traffic_light="yes"),
                _lane(length={"max": 20}),
            ],
        )
        # Only the W approach is signalised.
        assert [m.lanelet_ids for m in matches] == [
            (rm.W_IN1, rm.W_IN2, junction, exit_)
        ]
        match = matches[0]
        lane, way, out = match.segments
        # The approach is grown back 60 m from the junction: 10 m into W_IN1.
        assert match.start_s == pytest.approx(40.0)
        assert (lane.start, lane.end) == pytest.approx((0.0, 60.0))
        assert way.kind == "junction" and way.turn == turn
        assert way.lanelet_ids == (junction,)
        assert out.length == pytest.approx(20.0)
        assert match.end_s == pytest.approx(20.0)
        assert match.length == pytest.approx(out.end)

    @pytest.mark.parametrize(
        ("arrow", "has_arrow", "no_arrow"),
        [
            # A right-turn arrow: only the right turn from W has an arrow for it.
            ("right", {rm.J[("W", "S")]}, {rm.J[("W", "N")], rm.J[("W", "E")]}),
            # Straight on is "up"; a joined value names each way it shows.
            ("up_left", {rm.J[("W", "N")], rm.J[("W", "E")]}, {rm.J[("W", "S")]}),
            # No arrow bulb at all: every signalised way is one without.
            (None, set(), {rm.J[("W", "N")], rm.J[("W", "E")], rm.J[("W", "S")]}),
        ],
    )
    def test_a_traffic_light_with_an_arrow_for_the_turn(
        self, arrow: str | None, has_arrow: set[int], no_arrow: set[int]
    ) -> None:
        lanelet_map = rm.crossroads(arrow=arrow)
        road = (lanelet_map, rm.routing_graph(lanelet_map))

        def ways(value: str) -> set[int]:
            matches = _find(
                road,
                segments=[
                    _lane(length={"min": 30, "max": 60}),
                    _junction(traffic_light="yes", traffic_light_arrow=value),
                    _lane(length={"max": 20}),
                ],
            )
            return {m.segments[1].lanelet_ids[0] for m in matches}

        assert ways("yes") == has_arrow
        assert ways("no") == no_arrow

    @pytest.mark.parametrize("value", ["yes", "no"])
    def test_an_arrow_or_none_asks_for_a_signal(self, value: str) -> None:
        # Only the W approach is signalised: neither answer about an arrow
        # matches the unsignalised ways in from N, E and S (#3541).  The
        # "yes" case is a regression guard: it passed before the fix too.
        lanelet_map = rm.crossroads(arrow="right")
        road = (lanelet_map, rm.routing_graph(lanelet_map))

        def ways(**junction: str) -> set[int]:
            matches = _find(
                road,
                segments=[
                    _lane(length={"min": 30, "max": 60}),
                    _junction(**junction),
                    _lane(length={"max": 20}),
                ],
            )
            return {m.segments[1].lanelet_ids[0] for m in matches}

        signalised = {rm.J[("W", "N")], rm.J[("W", "E")], rm.J[("W", "S")]}
        assert ways(traffic_light="no")  # The map has unsignalised ways.
        found = ways(traffic_light_arrow=value)
        assert found and found <= signalised
        assert found == ways(traffic_light="yes", traffic_light_arrow=value)
        assert not ways(traffic_light="no", traffic_light_arrow=value)

    def test_an_arrow_for_the_turn_is_read(self) -> None:
        spec = parse_route_search({"segments": [_junction(traffic_light_arrow="yes")]})
        junction = spec.segments[0]
        assert isinstance(junction, JunctionSegmentSpec)
        assert junction.traffic_light_arrow == "yes"
        with pytest.raises(ValueError, match="traffic_light_arrow"):
            parse_route_search({"segments": [_junction(traffic_light_arrow="maybe")]})

    def test_unsignalised_left_turns_are_all_found(self, road: tuple[Any, Any]) -> None:
        matches = _find(
            road,
            segments=[
                _lane(length={"min": 30, "max": 60}),
                _junction(turn="left", traffic_light="no"),
                _lane(length={"max": 20}),
            ],
        )
        junctions = {m.segments[1].lanelet_ids[0] for m in matches}
        assert junctions == {rm.J[("E", "S")], rm.J[("N", "E")], rm.J[("S", "W")]}

    @pytest.mark.parametrize("stop_x", [None, -14.5, -10.0])
    def test_a_twin_of_the_lanelet_holding_the_light_is_signalised(
        self, stop_x: float | None
    ) -> None:
        """``TWIN_LEFT`` leaves W_IN2 turning left as ``J[("W", "N")]`` does,
        and no element names it: the W approach's light, held by W_IN2 (no
        *stop_x*) or by the junction lanelets leaving it alone, its line
        4.5 m before the junction (-14.5, further back than a line
        counts by its distance alone) or at its entry (-10), governs a route
        taking the twin too -- and the lane leading in ends at its line."""
        lanelet_map = rm.crossroads(junction_stop_x=stop_x, twin_left=True)
        road = (lanelet_map, rm.routing_graph(lanelet_map))

        def lefts(light: str, line: str = "any") -> set[int]:
            matches = _find(
                road,
                segments=[
                    _lane(length={"max": 20}, traffic_light_stop_line=line),
                    _junction(turn="left", traffic_light=light),
                ],
            )
            return {m.segments[1].lanelet_ids[0] for m in matches}

        left = rm.J[("W", "N")]
        assert {left, rm.TWIN_LEFT} <= lefts("yes")
        assert {left, rm.TWIN_LEFT} <= lefts("yes", line="yes")
        assert not {left, rm.TWIN_LEFT} & lefts("no")
        assert not {left, rm.TWIN_LEFT} & lefts("any", line="no")

    def test_a_twin_turns_the_same_way(self) -> None:
        """The twins of a junction lanelet are the others leaving its entry
        that turn as it does: W_IN2's straight and right turns are none."""
        lanelet_map = rm.crossroads(twin_left=True)
        features = map_features(lanelet_map, rm.routing_graph(lanelet_map))
        index = features.stop_lines
        lanelet = lanelet_map.laneletLayer
        twins = index.twins(lanelet[rm.W_IN2], lanelet[rm.J[("W", "N")]])
        assert [int(ll.id) for ll in twins] == [rm.TWIN_LEFT]
        twins = index.twins(lanelet[rm.W_IN2], lanelet[rm.TWIN_LEFT])
        assert [int(ll.id) for ll in twins] == [rm.J[("W", "N")]]
        for turn in ("E", "S"):
            assert index.twins(lanelet[rm.W_IN2], lanelet[rm.J[("W", turn)]]) == []

    @pytest.mark.parametrize(
        ("crossing", "expected"),
        [
            # Every approach crosses the W straight-through way...
            ({"crossing_from_left": "yes", "crossing_from_right": "yes"}, True),
            # ...the E left turn among them, from the opposite approach.
            ({"crossing_from_opposite": "yes"}, True),
            ({"crossing_from_left": "no"}, False),
        ],
    )
    def test_crossing_traffic(
        self, road: tuple[Any, Any], crossing: dict[str, str], expected: bool
    ) -> None:
        matches = _find(
            road,
            segments=[
                _lane(length={"max": 50}),
                _junction(turn="straight", traffic_light="yes", **crossing),
            ],
        )
        assert bool(matches) is expected

    def test_crossing_is_conflict_not_presence(self, road: tuple[Any, Any]) -> None:
        # Turning right from W, nothing from the opposite approach crosses the
        # ego's way (the E road's own right turn goes elsewhere), though the
        # opposite approach has lanelets in the junction.
        found = _find(
            road,
            segments=[
                _lane(length={"max": 50}),
                _junction(
                    turn="right", traffic_light="yes", crossing_from_opposite="yes"
                ),
            ],
        )
        lanes = [m.segments[1].lanelet_ids for m in found]
        assert (rm.J[("W", "S")],) in lanes

    @pytest.mark.parametrize(
        ("mid_x", "length", "found"),
        [
            # 30 m along the 60 m approach: a mid-block crosswalk.
            (-40.0, 60.0, "yes"),
            # 9 m before the junction: across its W leg, not the lane's.
            (-19.0, 60.0, "no"),
            # Before where a 25 m approach starts (x = -35).
            (-40.0, 25.0, "no"),
            (None, 60.0, "no"),
        ],
    )
    def test_a_crosswalk_across_a_lane_segment(
        self, mid_x: float | None, length: float, found: str
    ) -> None:
        lanelet_map = rm.crossroads(mid_crosswalk_x=mid_x)
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        into_w = (rm.W_IN1, rm.W_IN2, rm.J[("W", "E")])

        def matched(crosswalk: str) -> bool:
            matches = _find(
                road,
                segments=[
                    _lane(
                        length={"max": length},
                        lanes_left={"max": 0},
                        crosswalk=crosswalk,
                    ),
                    _junction(turn="straight"),
                ],
            )
            return any(m.lanelet_ids[-1] == into_w[-1] for m in matches)

        assert matched("yes") is (found == "yes")
        assert matched("no") is (found == "no")
        assert matched("any")

    def test_crosswalks_on_the_legs(self, road: tuple[Any, Any]) -> None:
        def ways(**crosswalks: str) -> set[int]:
            found = _find(
                road,
                segments=[
                    _lane(length={"max": 50}),
                    _junction(traffic_light="yes", **crosswalks),
                    _lane(length={"max": 20}),
                ],
            )
            return {m.segments[1].lanelet_ids[0] for m in found}

        # The W leg's crosswalk is on every W way's entry; only going straight
        # leaves by the E leg, which has the other one.
        assert ways(crosswalk_entry="yes") == {
            rm.J[("W", "E")],
            rm.J[("W", "N")],
            rm.J[("W", "S")],
        }
        assert ways(crosswalk_exit="yes") == {rm.J[("W", "E")]}
        assert ways(crosswalk_exit="no") == {rm.J[("W", "N")], rm.J[("W", "S")]}

    def test_a_route_may_start_and_end_with_a_junction(
        self, road: tuple[Any, Any]
    ) -> None:
        matches = _find(road, segments=[_junction(turn="right")])
        assert len(matches) == 4
        assert all(len(m.lanelet_ids) == 1 for m in matches)
        assert all(m.start_s == 0.0 for m in matches)


# ---------------------------------------------------------------------------
# Lanes
# ---------------------------------------------------------------------------


class TestLanes:
    @pytest.fixture(scope="class")
    def junction_stops(self) -> tuple[Any, Any]:
        """The crossroads with its stop lines on the junction lanelets."""
        lanelet_map = rm.crossroads(junction_stop_x=-10.0)
        return lanelet_map, rm.routing_graph(lanelet_map)

    def test_lanes_beside_and_stop_lines(self, road: tuple[Any, Any]) -> None:
        matches = _find(
            road,
            segments=[
                _lane(
                    length={"max": 100},
                    lanes_right={"min": 1},
                    lanes_left={"max": 0},
                    stop_line="no",
                    traffic_light_stop_line="yes",
                ),
                _junction(turn="straight"),
            ],
        )
        assert [m.lanelet_ids for m in matches] == [
            (rm.W_IN1, rm.W_IN2, rm.J[("W", "E")])
        ]
        assert matches[0].start_s == 0.0  # 100 m: the whole road

    def test_a_last_segment_ends_at_a_stop_line_short_of_its_end(
        self, road: tuple[Any, Any]
    ) -> None:
        """W_IN2's light has its stop line 48 m along it, and W_IN2 holds the
        light.  A segment from the start of the road, W_IN1, that ends 30 m
        into W_IN2 is 18 m short of it and has none; one that would end 45 m
        in is still 3 m short of it, and no line past a segment's end counts
        unless it is the line of the way in -- it has none, and is ended
        light_clearance_m() short of the line, 44.65 m in (#3776).  One
        ending 49 m in has passed it by 1 m, within light_clearance_m()
        (#2807), and one ending at W_IN2's end, where it leads into the
        junction, ends at the line W_IN2 holds however far back it lies."""
        road_in = (rm.W_IN1, rm.W_IN2)
        assert _ends(road, 80.0, traffic_light_stop_line="yes") == []
        assert (road_in, 30.0) in _ends(road, 80.0, traffic_light_stop_line="no")
        assert _ends(road, 95.0, traffic_light_stop_line="yes") == []
        assert (road_in, round(48.0 - light_clearance_m(), 6)) in _ends(
            road, 95.0, traffic_light_stop_line="no"
        )
        assert _ends(road, 99.0, traffic_light_stop_line="yes") == [(road_in, 49.0)]
        assert (road_in, 49.0) not in _ends(road, 99.0, traffic_light_stop_line="no")
        assert _ends(road, 100.0, traffic_light_stop_line="yes") == [(road_in, 50.0)]
        # A traffic light's stop line is no stop line no light governs.
        assert _ends(road, 99.0, stop_line="yes") == []

    def test_a_long_ego_s_route_is_ended_further_short_and_still_at_the_line(
        self,
    ) -> None:
        """The W approach's light has its stop line 1.5 m into the junction,
        the line of the way in: a segment ending at W_IN2's end ends at it,
        read at the junction's entry.  An 8.184 m vehicle.fuso.mitsubishi's
        origin rests 5.092 m short of the line (half its length, and the 1 m
        the driver may settle short of its stop): its route is ended that far
        short of the entry the line is read at, 44.908 m into W_IN2, the
        nominal car's 3.35 m short, and either still ends at the light's
        line.  A segment ending 1 m short of W_IN2's end does not: it is not
        at the way in, and the line is past it."""
        lanelet_map = rm.crossroads(junction_stop_x=-8.5)
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        road_in = (rm.W_IN1, rm.W_IN2)
        clearance = light_clearance_m(8.184)
        assert clearance == pytest.approx(5.092)

        def ends(length_max: float, **search: Any) -> list[tuple[Any, float]]:
            matches = _find(
                road,
                segments=[
                    _lane(length={"max": length_max}, traffic_light_stop_line="yes")
                ],
                **search,
            )
            return [
                (m.lanelet_ids, round(m.end_s, 6))
                for m in matches
                if m.lanelet_ids == road_in
            ]

        assert ends(100.0, ego_length_m=8.184) == [
            (road_in, round(50.0 - clearance, 6))
        ]
        assert ends(100.0) == [(road_in, round(50.0 - light_clearance_m(), 6))]
        assert ends(99.0) == []

    @pytest.mark.parametrize(
        ("stop_x", "reached"),
        [(-12.0, True), (-10.0, True), (-8.5, True), (-5.0, True), (-1.0, False)],
    )
    def test_a_stop_line_at_the_entry_of_the_junction_it_leads_into(
        self, stop_x: float, reached: bool
    ) -> None:
        """Autoware maps put the stop line on the junction lanelet: the lane
        leading into the junction ends at it when it lies before the junction
        lanelet's start or before the way through the junction first meets a
        conflicting lanelet (the N-S lane, at x = -1.75), however far in
        (#3776).  Past that it is the junction's own line."""
        lanelet_map = rm.crossroads(junction_stop_x=stop_x)
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        into_w = (rm.W_IN1, rm.W_IN2, rm.J[("W", "E")])

        def found(**stops: str) -> bool:
            matches = _find(
                road,
                segments=[
                    _lane(length={"max": 100}, lanes_left={"max": 0}, **stops),
                    _junction(turn="straight"),
                ],
            )
            return into_w in [m.lanelet_ids for m in matches]

        assert found(traffic_light_stop_line="yes") is reached
        assert found(traffic_light_stop_line="no") is not reached
        # The light's line is never a stop line no light governs.
        assert found(stop_line="no")

    def test_a_stop_sign_s_line_at_the_junction_entry(
        self, junction_stops: tuple[Any, Any]
    ) -> None:
        matches = _find(
            junction_stops,
            segments=[
                _lane(stop_line="yes", traffic_light_stop_line="no"),
                _junction(turn="straight"),
            ],
        )
        assert [m.lanelet_ids for m in matches] == [(rm.S_IN, rm.J[("S", "N")])]

    def test_a_last_lane_run_to_a_junction_ends_at_its_entry_stop_line(
        self, junction_stops: tuple[Any, Any]
    ) -> None:
        """A last segment run to its last lanelet's end stops where the
        junction after it starts: at a stop line a junction lanelet owns at
        its entry.  Its light's, it ends light_clearance_m() short of that
        entry, where the ego stopping for the light still reaches it.  Cut
        short part-way, it reads its last lanelet only:
        :meth:`test_a_last_segment_cut_short_reaches_no_stop_line_past_its_end`."""
        # W_IN2's end, 50 m in, is the lit junction's entry.
        into_w = ((rm.W_IN1, rm.W_IN2), round(50.0 - light_clearance_m(), 6))
        assert into_w in _ends(junction_stops, 100.0, traffic_light_stop_line="yes")
        assert into_w not in _ends(junction_stops, 100.0, traffic_light_stop_line="no")
        # S_IN runs to the stop sign's line, 0.5 m into the junction.
        into_s = ((rm.S_IN,), 100.0)
        assert into_s in _ends(junction_stops, 100.0, stop_line="yes")
        assert into_s not in _ends(junction_stops, 100.0, stop_line="no")
        assert into_s in _ends(junction_stops, 100.0, traffic_light_stop_line="no")

    def test_no_lane_beside(self, road: tuple[Any, Any]) -> None:
        matches = _find(road, segments=[_lane(lanes_right={"max": 0}, stop_line="yes")])
        assert matches == []

    def test_opposite_lane(self, road: tuple[Any, Any]) -> None:
        two_way = _find(road, segments=[_lane(length={"min": 50}, opposite_lane="yes")])
        one_way = _find(road, segments=[_lane(length={"min": 50}, opposite_lane="no")])
        assert rm.ONE_WAY1 not in {m.lanelet_ids[0] for m in two_way}
        assert [m.lanelet_ids for m in one_way] == [(rm.ONE_WAY1, rm.ONE_WAY2)]

    def test_a_lone_lane_segment_starts_where_its_road_does(
        self, road: tuple[Any, Any]
    ) -> None:
        matches = _find(road, segments=[_lane(length={"min": 50, "max": 80})])
        starts = {m.lanelet_ids[0] for m in matches}
        # Never part-way along a road: W_IN2, which W_IN1 precedes, starts none.
        assert rm.W_IN2 not in starts and rm.W_IN1 in starts
        one_way = next(m for m in matches if m.lanelet_ids[0] == rm.ONE_WAY1)
        assert one_way.length == pytest.approx(80.0)
        assert one_way.end_s == pytest.approx(20.0)

    def test_shape(self, road: tuple[Any, Any]) -> None:
        bend = _find(
            road,
            segments=[_junction(turn="straight"), _lane(shape="curved_left")],
        )
        assert [m.lanelet_ids for m in bend] == [
            (rm.J[("W", "E")], rm.E_OUT1, rm.E_OUT2)
        ]
        straight = _find(
            road,
            segments=[
                _junction(turn="straight"),
                _lane(shape="straight", length={"max": 50}),
            ],
        )
        assert (rm.J[("W", "E")], rm.E_OUT1) in [m.lanelet_ids for m in straight]

    def test_length_bounds_an_interior_lane_segment(
        self, road: tuple[Any, Any]
    ) -> None:
        # E_OUT1 + E_OUT2 is about 80.6 m and E_IN2 + E_IN1 about 80 m: an
        # interior segment covers whole lanelets, so a range that excludes both
        # finds no route through two junctions.
        assert (
            _find(
                road,
                segments=[
                    _junction(),
                    _lane(length={"max": 50}),
                    _junction(),
                ],
            )
            == []
        )


class TestNoMatchAndMany:
    def test_no_match(self, road: tuple[Any, Any]) -> None:
        assert (
            _find(
                road,
                segments=[
                    _junction(turn="left", traffic_light="yes", crosswalk_exit="yes")
                ],
            )
            == []
        )

    def test_matches_are_sorted_and_indexed(self, road: tuple[Any, Any]) -> None:
        matches = _find(road, segments=[_junction(turn="straight")])
        assert [m.lanelet_ids for m in matches] == sorted(
            m.lanelet_ids for m in matches
        )
        assert [m.index for m in matches] == list(range(len(matches)))

    def test_max_matches_and_seed(self, road: tuple[Any, Any]) -> None:
        every = _find(road, segments=[_junction()])
        first = _find(road, segments=[_junction()], max_matches=3)
        assert [m.lanelet_ids for m in first] == [m.lanelet_ids for m in every[:3]]
        shuffled = _find(road, segments=[_junction()], max_matches=5, seed=1)
        again = _find(road, segments=[_junction()], max_matches=5, seed=1)
        assert [m.lanelet_ids for m in shuffled] == [m.lanelet_ids for m in again]
        assert {m.lanelet_ids for m in shuffled} <= {m.lanelet_ids for m in every}


# ---------------------------------------------------------------------------
# A match, carried through Hydra
# ---------------------------------------------------------------------------


class TestTheMatchAsConfig:
    def test_round_trip(self, road: tuple[Any, Any]) -> None:
        (match,) = _find(
            road,
            segments=[
                _lane(length={"min": 30, "max": 60}),
                _junction(turn="left", traffic_light="yes"),
                _lane(length={"max": 20}),
            ],
        )
        config = match.to_config()
        assert config["junction_turns"] == ["left"]
        assert config["segment_kinds"] == ["lane", "junction", "lane"]
        back = RouteMatch.from_config(config)
        assert back is not None
        assert back.lanelet_ids == match.lanelet_ids
        assert [s.lanelet_ids for s in back.segments] == [
            s.lanelet_ids for s in match.segments
        ]
        assert back.anchor_s("junction:0:entry") == pytest.approx(60.0)
        assert back.anchor_s("junction:0:exit") == pytest.approx(
            match.segments[1].end, abs=1e-3
        )
        assert back.anchor_s("end") == pytest.approx(match.length, abs=1e-3)

    def test_empty_config_is_no_match(self) -> None:
        assert RouteMatch.from_config({}) is None
        assert RouteMatch.from_config({"lanelet_ids": []}) is None

    def test_inconsistent_config_is_refused(self) -> None:
        with pytest.raises(ValueError, match="add up"):
            RouteMatch.from_config(
                {
                    "lanelet_ids": [1, 2],
                    "segment_kinds": ["lane"],
                    "segment_ends": [10.0],
                    "segment_lanelet_counts": [1],
                    "junction_turns": [],
                }
            )

    @staticmethod
    def _config(**overrides: Any) -> dict[str, Any]:
        config: dict[str, Any] = {
            "lanelet_ids": [1, 2],
            "segment_kinds": ["lane"],
            "segment_ends": [10.0],
            "segment_lanelet_counts": [2],
            "junction_turns": [],
            "start_s": 1.0,
            "end_s": 9.0,
        }
        config.update(overrides)
        return config

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("lanelet_ids", ["abc", 2], "'abc' is not a whole number"),
            ("lanelet_ids", [1.0, math.inf], "inf is not a whole number"),
            ("segment_lanelet_counts", ["two"], "'two' is not a whole number"),
            ("segment_ends", ["far"], "'far' is not a number"),
            ("segment_ends", [10**400], "1000+ is not finite"),
            (
                "segment_ends",
                [-(10**5000)],
                "an integer of about -10\\*\\*\\d+ is not finite",
            ),
            ("start_s", "abc", "'abc' is not a number"),
            ("start_s", 10**400, "1000+ is not finite"),
            ("end_s", [1.0], "\\[1\\.0\\] is not a number"),
            ("end_s", -(10**400), "-1000+ is not finite"),
            ("index", "first", "'first' is not a whole number"),
        ],
    )
    def test_a_value_float_or_int_cannot_read_is_refused_by_its_key(
        self, key: str, value: Any, message: str
    ) -> None:
        """#1660: refused naming the key, not with an unkeyed ``ValueError``,
        ``TypeError`` or ``OverflowError``."""
        with pytest.raises(ValueError, match=rf"^scenario\.route\.{key}: {message}$"):
            RouteMatch.from_config(self._config(**{key: value}))

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            ("start_s", float("nan"), "nan is not finite"),
            ("start_s", "nan", "'nan' is not finite"),
            ("start_s", float("inf"), "inf is not finite"),
            ("end_s", "-inf", "'-inf' is not finite"),
            ("end_s", float("nan"), "nan is not finite"),
            ("segment_ends", [float("nan")], "nan is not finite"),
            ("segment_ends", [5.0, float("inf")], "inf is not finite"),
            ("start_s", -1.0, "-1\\.0 is negative; it is metres along the lanelet"),
            ("end_s", "-0.5", "-0\\.5 is negative; it is metres along the lanelet"),
        ],
    )
    def test_a_distance_that_is_no_place_is_refused_by_its_key(
        self, key: str, value: Any, message: str
    ) -> None:
        """#2551: float() read nan and inf, and nan passed the check that a
        segment does not end before it starts; a negative start_s or end_s
        is no place on its lanelet."""
        overrides: dict[str, Any] = {key: value}
        if key == "segment_ends" and len(value) == 2:
            overrides.update(
                segment_kinds=["lane", "lane"], segment_lanelet_counts=[1, 1]
            )
        with pytest.raises(ValueError, match=rf"^scenario\.route\.{key}: {message}$"):
            RouteMatch.from_config(self._config(**overrides))

    def test_a_zero_start_and_end_are_taken(self) -> None:
        match = RouteMatch.from_config(self._config(start_s=0.0, end_s=-0.0))
        assert match is not None
        assert (match.start_s, match.end_s) == (0.0, 0.0)

    def test_what_float_and_int_read_is_read_as_before(self) -> None:
        match = RouteMatch.from_config(
            self._config(
                lanelet_ids=["1", 2.0],
                segment_kinds=["lane", "lane"],
                segment_ends=["5", 10],
                segment_lanelet_counts=[1.0, " 1 "],
                start_s="1.5",
                end_s=1,
                index="3",
            )
        )
        assert match is not None
        assert match.lanelet_ids == (1, 2)
        assert [(m.start, m.end) for m in match.segments] == [(0.0, 5.0), (5.0, 10.0)]
        assert (match.start_s, match.end_s, match.index) == (1.5, 1.0, 3)

    @pytest.mark.parametrize(
        ("key", "value", "message"),
        [
            # int() truncated these to another lanelet, count or match.
            ("lanelet_ids", [1, 242.7], "242\\.7 is not a whole number"),
            ("lanelet_ids", [True, 2], "True is not a whole number"),
            ("lanelet_ids", [1, None], "None is not a whole number"),
            ("lanelet_ids", [1, ""], "'' is not a whole number"),
            ("segment_lanelet_counts", [True, 1], "True is not a whole number"),
            ("segment_lanelet_counts", [1.5], "1\\.5 is not a whole number"),
            ("index", 2.5, "2\\.5 is not a whole number"),
            ("index", True, "True is not a whole number"),
            # `x or 0` read these as 0.
            ("index", False, "False is not a whole number"),
            ("index", "", "'' is not a whole number"),
            ("index", [], "\\[\\] is not a whole number"),
            ("start_s", False, "False is not a number"),
            ("start_s", "", "'' is not a number"),
            ("start_s", [], "\\[\\] is not a number"),
            ("end_s", True, "True is not a number"),
            ("end_s", False, "False is not a number"),
            ("segment_ends", [True], "True is not a number"),
            # A string was iterated a character at a time: '12' is [1, 2].
            ("lanelet_ids", "12", "'12' is not a list"),
            ("lanelet_ids", {"a": 1}, "\\{'a': 1\\} is not a list"),
            ("lanelet_ids", 12, "12 is not a list"),
            ("lanelet_ids", False, "False is not a list"),
            ("lanelet_ids", "", "'' is not a list"),
            ("segment_kinds", "lane", "'lane' is not a list"),
            ("segment_ends", "10", "'10' is not a list"),
            ("segment_lanelet_counts", "2", "'2' is not a list"),
            ("junction_turns", "left", "'left' is not a list"),
            ("junction_turns", False, "False is not a list"),
        ],
    )
    def test_a_value_of_the_wrong_kind_is_refused_by_its_key(
        self, key: str, value: Any, message: str
    ) -> None:
        """#2143: only an absent or null key is its default; a fraction, a
        boolean, a blank or a string for a list is refused, not truncated,
        read as 0 or iterated."""
        with pytest.raises(ValueError, match=rf"^scenario\.route\.{key}: {message}$"):
            RouteMatch.from_config(self._config(**{key: value}))

    @pytest.mark.parametrize(
        ("overrides", "message"),
        [
            (
                {"segment_kinds": ["lane", "Junction"]},
                r"segment_kinds\[1\]: 'Junction' is not 'lane' or 'junction'",
            ),
            (
                {"segment_kinds": ["", "lane"]},
                r"segment_kinds\[0\]: '' is not 'lane' or 'junction'",
            ),
            (
                {"segment_kinds": ["lane", 1]},
                r"segment_kinds\[1\]: 1 is not 'lane' or 'junction'",
            ),
            (
                {"segment_ends": [30.0, 20.0]},
                r"segment_ends\[1\]: 20\.0 is below the segment's start, 30\.0",
            ),
            (
                {"segment_ends": [-1.0, 10.0]},
                r"segment_ends\[0\]: -1\.0 is below the segment's start, 0\.0",
            ),
        ],
    )
    def test_an_unknown_kind_or_a_decreasing_end_is_refused_by_its_key(
        self, overrides: dict[str, Any], message: str
    ) -> None:
        """#2266: ``Junction`` left the route with no junctions, and
        ``[30, 20]`` made a segment of -10 m."""
        config = self._config(
            segment_kinds=["lane", "lane"],
            segment_ends=[5.0, 10.0],
            segment_lanelet_counts=[1, 1],
        )
        config.update(overrides)
        with pytest.raises(ValueError, match=rf"^scenario\.route\.{message}$"):
            RouteMatch.from_config(config)

    def test_a_segment_of_no_length_is_taken(self) -> None:
        match = RouteMatch.from_config(
            self._config(
                segment_kinds=["lane", "junction"],
                segment_ends=[5.0, 5.0],
                segment_lanelet_counts=[1, 1],
                junction_turns=["straight"],
            )
        )
        assert match is not None
        assert [(m.kind, m.start, m.end) for m in match.segments] == [
            ("lane", 0.0, 5.0),
            ("junction", 5.0, 5.0),
        ]

    def test_only_an_absent_or_null_key_is_its_default(self) -> None:
        absent = self._config()
        del absent["start_s"], absent["end_s"]
        null = self._config(start_s=None, end_s=None, index=None)
        for config in (absent, null):
            match = RouteMatch.from_config(config)
            assert match is not None
            assert (match.start_s, match.end_s, match.index) == (0.0, 0.0, 0)
        # A null list is no route, as an absent or empty one is.
        assert RouteMatch.from_config({"lanelet_ids": None}) is None
        match = RouteMatch.from_config(self._config(junction_turns=None))
        assert match is not None and match.segments[0].turn == ""

    def test_omegaconf_lists_and_whole_floats_are_read_as_before(self) -> None:
        from omegaconf import OmegaConf

        config = OmegaConf.create(
            self._config(lanelet_ids=[1, 2.0], index=2.0, start_s=0, end_s="9")
        )
        match = RouteMatch.from_config(config)
        assert match is not None
        assert (match.lanelet_ids, match.index) == ((1, 2), 2)
        assert (match.start_s, match.end_s) == (0.0, 9.0)

    def test_an_anchor_the_route_lacks(self) -> None:
        match = RouteMatch(
            (1,), 0.0, 10.0, (RouteSegmentMatch("lane", 0.0, 10.0, (1,)),)
        )
        with pytest.raises(ValueError, match="no junction 0"):
            match.anchor_s("junction:0:entry")


class TestExpansion:
    def test_one_case_per_match(self, road: tuple[Any, Any]) -> None:
        lanelet_map, _graph = road
        cases = expand_sweep(
            {
                "route": {
                    "segments": [
                        _lane(length={"min": 30, "max": 60}),
                        _junction(turn="left"),
                        _lane(length={"max": 20}),
                    ],
                    "ego_spawn_s": 5.0,
                    "ego_goal_margin": 2.0,
                }
            },
            lanelet_map,
            ["extra=1"],
        )
        assert len(cases) == 4
        first = cases[0]
        assert first[:4] == [
            f"ego.spawn_lanelet_id={rm.W_IN1}",
            "ego.spawn_s=45.0",
            f"ego.goal_lanelet_id={rm.N_OUT}",
            "ego.goal_s=18.0",
        ]
        assert (
            f"scenario.route.lanelet_ids=[{rm.W_IN1},{rm.W_IN2},602,{rm.N_OUT}]"
            in first
        )
        assert "scenario.route.segment_kinds=[lane,junction,lane]" in first
        assert "scenario.route.junction_turns=[left]" in first
        # Every case says how many there are: a gate's case coverage
        # (docs/gate.md) is counted against it.
        assert all("scenario.route.case_count=4" in case for case in cases)
        assert first[-1] == "extra=1"

    def test_a_timeout_is_each_case_s_own(self, road: tuple[Any, Any]) -> None:
        lanelet_map, _graph = road
        route = {
            "segments": [
                _lane(length={"min": 30, "max": 60}),
                _junction(turn="left"),
                _lane(length={"max": 20}),
            ],
            "ego_spawn_s": 5.0,
            "ego_goal_margin": 2.0,
        }
        timeout = {"lane_speed_mps": 4.0, "junction_speed_mps": 1.0, "margin_s": 10}
        cases = expand_sweep({"route": {**route, "timeout": timeout}}, lanelet_map)
        assert len(cases) == 4
        for case in cases:
            values = dict(o.split("=", 1) for o in case)
            ends = [
                float(v) for v in values["scenario.route.segment_ends"][1:-1].split(",")
            ]
            lane = (ends[0] - 5.0) + (ends[2] - 2.0 - ends[1])
            want = 10 + lane / 4.0 + (ends[1] - ends[0]) / 1.0
            assert float(values["scenario.timeout_seconds"]) == pytest.approx(
                want, abs=0.1
            )
        # Without one, the cases leave the document's timeout as it is.
        assert not any(
            o.startswith("scenario.timeout_seconds=")
            for case in expand_sweep({"route": route}, lanelet_map)
            for o in case
        )

    # A finite margin_s or speed could still give a match an infinite
    # timeout, which math.ceil refused with a bare OverflowError (#4608):
    # a huge margin_s overflows the tenths the timeout is rounded to, a tiny
    # speed the seconds themselves.
    @pytest.mark.parametrize(
        "setting",
        [{"margin_s": 1e308}, {"lane_speed_mps": 1e-320}],
        ids=["margin_s", "lane_speed_mps"],
    )
    def test_a_timeout_that_is_not_finite_is_refused(
        self, road: tuple[Any, Any], setting: dict[str, float]
    ) -> None:
        lanelet_map, _graph = road
        timeout = {"lane_speed_mps": 4.0, "junction_speed_mps": 1.0, **setting}
        route = {
            "segments": [
                _lane(length={"min": 30, "max": 60}),
                _junction(turn="left"),
                _lane(length={"max": 20}),
            ],
            "ego_spawn_s": 5.0,
            "ego_goal_margin": 2.0,
            "timeout": timeout,
        }
        with pytest.raises(ValueError, match=r"sweep\.route\.timeout gives a match"):
            expand_sweep({"route": route}, lanelet_map)

    def test_a_timeout_override_is_refused_over_a_route_timeout(
        self, road: tuple[Any, Any]
    ) -> None:
        lanelet_map, _graph = road
        route = {
            "segments": [_lane(length={"max": 20})],
            "timeout": {"lane_speed_mps": 4.0, "junction_speed_mps": 1.0},
        }
        with pytest.raises(ValueError, match="scenario.timeout_seconds"):
            expand_sweep({"route": route}, lanelet_map, ["scenario.timeout_seconds=5"])

    # A route match's keys were never checked against the overrides, which
    # come after each case: every case ran the override's value (#4107).
    @pytest.mark.parametrize(
        "override",
        [
            "ego.spawn_lanelet_id=999",
            "ego.spawn_s=1",
            "++ego.goal_s=1",
            "scenario.route.lanelet_ids=[1]",
            "scenario.route.case_count=1",
            "scenario.route=null",
        ],
    )
    def test_an_override_may_not_set_a_key_a_match_sets(
        self, road: tuple[Any, Any], override: str
    ) -> None:
        search = {"segments": [_junction(turn="left")], "ego_spawn_s": 5.0}
        key = override.lstrip("+").split("=", 1)[0]
        with pytest.raises(
            ValueError,
            match=rf"route's matches \(sweep\.route\) set .*{key}.*an override may not",
        ):
            expand_sweep({"route": search}, road[0], [override])
        with pytest.raises(ValueError, match=r"route's matches \(sweep\.route\)"):
            expand_sweep({"route": search}, road[0], composed=[override])

    def test_an_override_of_no_key_a_match_sets_is_still_taken(
        self, road: tuple[Any, Any]
    ) -> None:
        search = {"segments": [_junction(turn="left")], "ego_spawn_s": 5.0}
        every = expand_sweep({"route": search}, road[0])
        unrelated = ["server.host=x", "ego.initial_speed_kmh=20", "scenario=a/b"]
        cases = expand_sweep({"route": search}, road[0], unrelated)
        assert cases == [[*case, *unrelated] for case in every]

    def test_no_goal_when_the_search_says_so(self, road: tuple[Any, Any]) -> None:
        lanelet_map, _graph = road
        (case, *_rest) = expand_sweep(
            {"route": {"segments": [_junction(turn="right")], "ego_goal": False}},
            lanelet_map,
        )
        assert not any(o.startswith("ego.goal") for o in case)

    def test_route_and_constraints_together_are_refused(
        self, road: tuple[Any, Any]
    ) -> None:
        with pytest.raises(ValueError, match="one of them"):
            expand_sweep(
                {
                    "route": {"segments": [_junction()]},
                    "constraints": {"ego.spawn_lanelet_id": [{"type": "is_junction"}]},
                },
                road[0],
            )

    def test_route_and_bindings_together_are_refused(
        self, road: tuple[Any, Any]
    ) -> None:
        # A route search derives nothing from a pick: the bindings would be
        # dropped silently (#2454).
        with pytest.raises(ValueError, match="route search and bindings"):
            expand_sweep(
                {
                    "route": {"segments": [_junction()]},
                    "bindings": {"ego.spawn_s": {"type": "stop_line_offset"}},
                },
                road[0],
            )

    def test_exclude_drops_a_case_before_it_is_counted(
        self, road: tuple[Any, Any]
    ) -> None:
        search = {
            "segments": [
                _lane(length={"min": 30, "max": 60}),
                _junction(turn="left"),
                _lane(length={"max": 20}),
            ],
            "ego_spawn_s": 5.0,
        }
        every = expand_sweep({"route": search}, road[0])
        assert len(every) == 4

        # By the spawn's lanelet...
        kept = expand_sweep(
            {"route": search, "exclude": {"ego.spawn_lanelet_id": [rm.W_IN1]}},
            road[0],
        )
        assert kept
        assert len(kept) < len(every)
        assert not any(f"ego.spawn_lanelet_id={rm.W_IN1}" in case for case in kept)
        # ...and the cases left say how many are left (#2454).
        assert all(f"scenario.route.case_count={len(kept)}" in c for c in kept)
        # The match keeps its index: it is the search's, not the expansion's.
        assert {o for c in kept for o in c if o.startswith("scenario.route.index")} < {
            o for c in every for o in c if o.startswith("scenario.route.index")
        }

        # ...and by any one lanelet of the route, a list.
        through = expand_sweep(
            {"route": search, "exclude": {"scenario.route.lanelet_ids": [602]}},
            road[0],
        )
        for case in through:
            ids = next(o for o in case if o.startswith("scenario.route.lanelet_ids="))
            assert 602 not in [int(i) for i in ids.split("=")[1].strip("[]").split(",")]
        assert len(through) < len(every)
        assert all(f"scenario.route.case_count={len(through)}" in c for c in through)

    def test_exclude_matches_an_integer_against_the_float_spawn_s(
        self, road: tuple[Any, Any]
    ) -> None:
        # A route match writes ego.spawn_s as a float; an exclude written as
        # an integer still names it (#3795).
        search = {"segments": [_junction(turn="right")], "ego_spawn_s": 5.0}
        every = expand_sweep({"route": search}, road[0])
        assert every
        spawn_s = {o for c in every for o in c if o.startswith("ego.spawn_s=")}
        assert spawn_s == {"ego.spawn_s=5.0"}

        assert (
            expand_sweep({"route": search, "exclude": {"ego.spawn_s": [5]}}, road[0])
            == []
        )
        # ...and a float names the integer lanelet id it equals.
        spawn_id = next(o for o in every[0] if o.startswith("ego.spawn_lanelet_id="))
        kept = expand_sweep(
            {
                "route": search,
                "exclude": {"ego.spawn_lanelet_id": [float(spawn_id.split("=")[1])]},
            },
            road[0],
        )
        assert not any(spawn_id in case for case in kept)

    @pytest.mark.parametrize(
        "exclude, named",
        [
            # A misspelling would drop no match (#4126)...
            ({"ego.spawn_lanelet_ids": [602]}, "ego.spawn_lanelet_ids"),
            # ...nor would a grid key, nor a lanelet sweep's binding key.
            ({"scenario.params.v": [20]}, "scenario.params.v"),
            (
                {"scenario.expected_route_lanelet_ids": [602]},
                "scenario.expected_route_lanelet_ids",
            ),
        ],
    )
    def test_exclude_on_a_key_no_match_sets_is_refused(
        self, road: tuple[Any, Any], exclude: dict[str, Any], named: str
    ) -> None:
        search = {"segments": [_junction(turn="right")], "ego_spawn_s": 5.0}

        with pytest.raises(
            ValueError,
            match=rf"^sweep\.exclude names {re.escape(named)}, which no route "
            r"match sets, .* a match sets ego\.spawn_lanelet_id, ego\.spawn_s,",
        ):
            expand_sweep(
                {
                    "route": search,
                    "constraints": {
                        "scenario.params.v": [{"type": "values", "values": [10, 20]}]
                    },
                    "exclude": exclude,
                },
                road[0],
            )
        # ...whatever the search finds: the keys are the same on any map.
        with pytest.raises(ValueError, match=r"^sweep\.exclude names"):
            expand_route(
                {"segments": [_junction(turn="right")], "ego_spawn_s": 500.0},
                road[0],
                exclude=exclude,
            )

    def test_exclude_on_the_keys_an_export_writes_is_kept(
        self, road: tuple[Any, Any]
    ) -> None:
        # The export excludes the map's lanelets from the goal too, though a
        # search without ego_goal places none; and an empty list (an empty
        # ${map.no_3d_model_lanelet_ids}) drops nothing.
        search = {
            "segments": [_junction(turn="right")],
            "ego_spawn_s": 5.0,
            "ego_goal": False,
        }
        every = expand_sweep({"route": search}, road[0])
        assert every
        assert not any(o.startswith("ego.goal_lanelet_id=") for c in every for o in c)

        for excluded in ([], [99999]):
            assert (
                expand_sweep(
                    {
                        "route": search,
                        "exclude": {key: excluded for key in ROUTE_EXCLUDED_KEYS},
                    },
                    road[0],
                )
                == every
            )

    def test_the_keys_exclude_can_name_are_the_keys_a_match_sets(
        self, road: tuple[Any, Any]
    ) -> None:
        cases = expand_sweep(
            {
                "route": {
                    "segments": [_junction(turn="left"), _lane(length={"max": 20})]
                }
            },
            road[0],
        )
        assert cases
        written = {o.split("=", 1)[0] for c in cases for o in c}
        assert written - {"scenario.route.case_count"} == set(
            expand_module._ROUTE_MATCH_KEYS
        )
        assert set(ROUTE_EXCLUDED_KEYS) <= set(expand_module._ROUTE_MATCH_KEYS)

    def test_a_spawn_past_the_route_drops_the_case(self, road: tuple[Any, Any]) -> None:
        cases = expand_sweep(
            {"route": {"segments": [_junction(turn="right")], "ego_spawn_s": 500.0}},
            road[0],
        )
        assert cases == []

    def test_the_expanded_overrides_compose(
        self, road: tuple[Any, Any], tmp_path: Path
    ) -> None:
        """What the expansion writes is what an exported config declares."""
        from omegaconf import OmegaConf

        from autoware_carla_scenario.authoring.hydra_config import (
            ROUTE_CONFIG_DEFAULTS,
        )

        (case, *_rest) = expand_sweep(
            {
                "route": {
                    "segments": [_junction(turn="left"), _lane(length={"max": 20})]
                }
            },
            road[0],
        )
        config = OmegaConf.create(
            {
                "scenario": {"route": dict(ROUTE_CONFIG_DEFAULTS)},
                "ego": {
                    "spawn_lanelet_id": 0,
                    "spawn_s": 0.0,
                    "goal_lanelet_id": None,
                    "goal_s": 0.0,
                },
            }
        )
        OmegaConf.set_struct(config, True)
        from hydra.core.override_parser.overrides_parser import OverridesParser

        parser = OverridesParser.create()
        for override in parser.parse_overrides(case):
            OmegaConf.update(
                config, override.key_or_group, override.value(), merge=False
            )
        route = OmegaConf.to_container(config.scenario.route)
        assert isinstance(route, dict)
        match = RouteMatch.from_config({str(k): v for k, v in route.items()})
        assert match is not None and match.junctions[0].turn == "left"


# ---------------------------------------------------------------------------
# A real map
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


class TestNishishinjuku:
    def test_right_turns_with_and_without_an_arrow_for_them(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        def ways(value: str, light: str = "yes") -> set[tuple[int, ...]]:
            matches = _find(
                nishishinjuku,
                segments=[
                    _lane(length={"min": 30, "max": 60}),
                    _junction(
                        turn="right", traffic_light=light, traffic_light_arrow=value
                    ),
                    _lane(length={"min": 20, "max": 40}),
                ],
                max_matches=200,
            )
            return {m.segments[1].lanelet_ids for m in matches}

        # The map has right-turn arrows at some of its signals and not others.
        with_arrow, without = ways("yes"), ways("no")
        assert with_arrow and without
        assert not with_arrow & without
        # "no" is a signalised turn without an arrow: not one of the map's
        # unsignalised right turns as well (#3541).
        assert ways("any", light="no")
        assert ways("no", light="any") == without

    def test_a_signalised_right_turn_with_crossing_traffic(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        matches = _find(
            nishishinjuku,
            segments=[
                _lane(length={"min": 30, "max": 60}, opposite_lane="yes"),
                _junction(
                    turn="right",
                    traffic_light="yes",
                    crossing_from_opposite="yes",
                    crosswalk_exit="yes",
                ),
                _lane(length={"min": 20, "max": 40}),
            ],
            max_matches=10,
        )
        assert matches
        graph = nishishinjuku[1]
        layer = nishishinjuku[0].laneletLayer
        for match in matches:
            # Consecutive in the routing graph, no lane change.
            for a, b in zip(match.lanelet_ids, match.lanelet_ids[1:]):
                assert b in {ll.id for ll in graph.following(layer[a])}
            lane, way, out = match.segments
            assert 30.0 - 1e-6 <= lane.length <= 60.0 + 1e-6
            assert 20.0 - 1e-6 <= out.length <= 40.0 + 1e-6
            assert all(
                str(layer[i].attributes["turn_direction"]) == "right"
                for i in way.lanelet_ids
            )
            assert way.turn == "right"

    @pytest.mark.parametrize("key", ["stop_line", "traffic_light_stop_line"])
    def test_a_last_segment_ends_at_its_stop_line(
        self, nishishinjuku: tuple[Any, Any], key: str
    ) -> None:
        """A last segment asking for a stop line ends at one, cut short or run
        to a junction (#3776): the line of the junction's way in it leads
        into (wherever along its last lanelet, or at the junction's entry),
        or one no more than light_clearance_m() short of where it ends and
        not past it."""
        from autoware_carla_scenario.route.geometry import MapFeatures
        from autoware_carla_scenario.route.stop_index import (
            TRAFFIC_LIGHT,
            UNSIGNALISED_KINDS,
        )

        segments = [
            _lane(length={"min": 30, "max": 60}),
            _junction(),
            _lane(length={"min": 10, "max": 80}, **{key: "yes"}),
        ]
        matches = _find(nishishinjuku, segments=segments, max_matches=1000)
        assert matches
        features = MapFeatures(*nishishinjuku)
        kinds = UNSIGNALISED_KINDS if key == "stop_line" else {TRAFFIC_LIGHT}
        clearance = light_clearance_m()
        for match in matches:
            ids = match.segments[-1].lanelet_ids
            way: list[Any] = [features.lanelet(i) for i in ids]
            end = sum(features.length(ll) for ll in way[:-1]) + match.end_s
            # Ended short of a light: read where it ended before, at the
            # way in (the end of its last lanelet).
            full = sum(features.length(ll) for ll in way)
            found = features.stop_lines.ending_at(
                way, end, clearance, then_any=True, kinds=kinds
            ) or features.stop_lines.ending_at(
                way, full, clearance, then_any=True, kinds=kinds
            )
            assert found, (match.lanelet_ids, match.end_s)
            assert all(0.0 <= short for short, _record in found.values()), (
                match.lanelet_ids,
                found,
            )
        keys = [(m.lanelet_ids, m.start_s, m.end_s) for m in matches]
        assert keys == sorted(keys)
        assert [m.index for m in matches] == list(range(len(matches)))
        again = _find(nishishinjuku, segments=segments, max_matches=1000)
        assert [(m.lanelet_ids, m.start_s, m.end_s) for m in again] == keys

    def test_opposite_lanes_are_found_on_a_left_hand_traffic_map(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        features = MapFeatures(*nishishinjuku)
        sides = {
            found[1]
            for ll in nishishinjuku[0].laneletLayer
            if features.is_road(ll) and not features.is_junction(ll)
            for found in [features.opposite(ll)]
            if found is not None
        }
        # Japan drives on the left: the opposite road is mostly on the right.
        assert "right" in sides


class TestASpeedLimit:
    """A lane segment's ``speed_limit`` keeps the roads whose lanelets'
    Lanelet2 ``speed_limit`` (km/h) lies in its range."""

    def _road(self, slow: int) -> tuple[Any, Any]:
        lanelet_map = rm.crossroads()
        lanelet_map.laneletLayer[slow].attributes["speed_limit"] = "15"
        return lanelet_map, rm.routing_graph(lanelet_map)

    def test_a_slower_road_is_not_matched(self) -> None:
        road = self._road(rm.W_IN1)
        segments = [_lane(length={"max": 60}), _junction(turn="left")]
        every = _find(road, segments=segments)
        assert any(rm.W_IN1 in m.segments[0].lanelet_ids for m in every)
        fast = _find(
            road, segments=[{**segments[0], "speed_limit": {"min": 30}}, segments[1]]
        )
        assert fast
        assert not any(rm.W_IN1 in m.segments[0].lanelet_ids for m in fast)
        # A lanelet without a limit holds any range: the others still match.
        assert len(fast) == len(
            [m for m in every if rm.W_IN1 not in m.segments[0].lanelet_ids]
        )
        slow = _find(
            road, segments=[{**segments[0], "speed_limit": {"max": 20}}, segments[1]]
        )
        assert {m.lanelet_ids for m in slow} == {m.lanelet_ids for m in every}

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ({"min": -1}, r"speed_limit must not be negative"),
            ({"min": 40, "max": 30}, r"above its max"),
            ({"min": float("inf")}, r"finite"),
        ],
    )
    def test_a_malformed_speed_limit_is_refused(self, value: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search({"segments": [_lane(speed_limit=value)]})

    def test_the_document_says_nothing_of_an_unset_one(self) -> None:
        search = RouteSearch.model_validate({"segments": [{"kind": "lane"}]})
        assert "speed_limit" not in search.to_sweep_dict()["segments"][0]
        search = RouteSearch.model_validate(
            {"segments": [{"kind": "lane", "speed_limit": {"min": 40}}]}
        )
        assert search.to_sweep_dict()["segments"][0]["speed_limit"] == {"min": 40.0}
        spec = parse_route_search(search.to_sweep_dict()).segments[0]
        assert isinstance(spec, LaneSegmentSpec) and spec.speed_limit.min == 40.0
        assert "speed limit >= 40 km/h" in search.segments[0].summary()


class TestAnOppositeLaneGap:
    """A lane segment's ``opposite_lane_gap`` is read and written as a range
    of metres; the map's side of it is in test_route_lanes_beside."""

    @pytest.mark.parametrize(
        ("value", "message"),
        [
            ({"min": -1}, r"opposite_lane_gap must not be negative"),
            ({"max": -0.5}, r"opposite_lane_gap must not be negative"),
            ({"min": 3, "max": 2}, r"above its max"),
            ({"max": float("nan")}, r"finite"),
        ],
    )
    def test_a_malformed_one_is_refused(self, value: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search({"segments": [_lane(opposite_lane_gap=value)]})

    def test_it_cannot_go_with_no_opposite_lane(self) -> None:
        segment = _lane(opposite_lane="no", opposite_lane_gap={"max": 2.5})
        with pytest.raises(ValueError, match=r"cannot go with opposite_lane"):
            parse_route_search({"segments": [segment]})
        with pytest.raises(ValueError, match=r"cannot go with opposite_lane"):
            RouteSearch.model_validate({"segments": [segment]})

    def test_the_document_says_nothing_of_an_unset_one(self) -> None:
        search = RouteSearch.model_validate({"segments": [{"kind": "lane"}]})
        assert "opposite_lane_gap" not in search.to_sweep_dict()["segments"][0]
        assert parse_route_search(search.to_sweep_dict()).segments[0] == (
            LaneSegmentSpec()
        )
        search = RouteSearch.model_validate(
            {"segments": [{"kind": "lane", "opposite_lane_gap": {"max": 0}}]}
        )
        segment = search.to_sweep_dict()["segments"][0]
        assert segment["opposite_lane_gap"] == {"max": 0.0}
        spec = parse_route_search(search.to_sweep_dict()).segments[0]
        assert isinstance(spec, LaneSegmentSpec)
        assert spec.opposite_lane_gap.max == 0.0
        assert "opposite lane gap <= 0 m" in search.segments[0].summary()


class TestAPrivateArea:
    """#3517: ``private`` keeps or drops lanelets tagged ``location=private``
    (a car park, a filling station) -- on the route, and on a junction path."""

    def test_a_route_leaving_a_private_area_for_the_road(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        features = MapFeatures(*nishishinjuku)
        layer = nishishinjuku[0].laneletLayer
        matches = _find(
            nishishinjuku,
            segments=[
                _lane(private="yes"),
                _junction(private="yes"),
                _lane(private="no", length={"min": 10, "max": 40}),
            ],
            max_matches=1000,
        )
        assert matches
        for match in matches:
            inside, way, out = match.segments
            assert all(features.is_private(layer[i]) for i in inside.lanelet_ids)
            assert all(features.is_private(layer[i]) for i in way.lanelet_ids)
            assert not any(features.is_private(layer[i]) for i in out.lanelet_ids)

    def _passing(
        self, road: tuple[Any, Any], private: str
    ) -> dict[tuple[int, ...], RouteMatch]:
        segments = [
            _lane(length={"min": 20, "max": 60}),
            _junction(
                private="no",
                turn="straight",
                paths=[{"approach": "right", "turn": "left", "private": private}],
            ),
            _lane(length={"min": 10, "max": 40}),
        ]
        return {
            m.lanelet_ids: m for m in _find(road, segments=segments, max_matches=1000)
        }

    def test_a_path_out_of_a_private_area_across_the_egos_way(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.geometry import MapFeatures
        from autoware_carla_scenario.route.positions import crossing_path
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        out_of_private = self._passing(nishishinjuku, "yes")
        assert out_of_private
        assert set(out_of_private) <= set(self._passing(nishishinjuku, "any"))
        features = MapFeatures(*nishishinjuku)
        layer = nishishinjuku[0].laneletLayer
        frame = RouteFrame(next(iter(out_of_private.values())), *nishishinjuku)
        first, _, _ = crossing_path(frame, 0, "right", "left", None, private="yes")
        assert features.is_private(layer[first])
        with pytest.raises(ValueError, match="from the road"):
            crossing_path(frame, 0, "right", "left", None, private="no")
        with pytest.raises(ValueError, match="private"):
            RouteCrossingPose(approach="right", private="maybe")


# ---------------------------------------------------------------------------
# Review fixes
# ---------------------------------------------------------------------------


def test_each_split_between_two_lane_segments_is_its_own_match() -> None:
    """Three lanelets, two lane segments: split after the first or the second."""
    builder = rm._Builder()
    for lanelet_id, (a, b) in enumerate(((0, 50), (50, 100), (100, 150)), start=1):
        builder.lanelet(lanelet_id, rm._line((a, -rm._HALF), (b, -rm._HALF)))
    graph = rm.routing_graph(builder.map)
    matches = find_route_matches(
        parse_route_search({"segments": [_lane(), _lane()]}), builder.map, graph
    )
    splits = [[s.lanelet_ids for s in m.segments] for m in matches]
    assert splits == [[(1,), (2, 3)], [(1, 2), (3,)]]
    assert [m.index for m in matches] == [0, 1]


class TestJunctionPaths:
    """A path drawn as two junction lanelets is classified by where it enters."""

    @pytest.fixture(scope="class")
    def split(self) -> tuple[Any, Any]:
        lanelet_map = rm.crossroads(split_path=True)
        return lanelet_map, rm.routing_graph(lanelet_map)

    def test_a_member_is_named_by_its_first_lanelet(
        self, split: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        lanelet_map, graph = split
        members = MapFeatures(lanelet_map, graph).junction_members(
            [lanelet_map.laneletLayer[rm.J[("W", "E")]]]
        )
        by_id = {int(m.lanelet.id): m for m in members}
        # Its second lanelet heads within 45 deg of the ego: by its own
        # heading it would read as the ego's approach and be dropped.
        assert rm.SPLIT_SECOND not in by_id
        first = by_id[rm.SPLIT_FIRST]
        assert (first.approach, first.turn, first.conflicts) == ("left", "left", True)

    def test_a_crossing_pose_is_measured_from_where_the_path_enters(
        self, split: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.positions import resolve_route_pose
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        (match,) = find_route_matches(
            parse_route_search(
                {
                    "segments": [
                        _lane(length={"max": 50}),
                        _junction(turn="straight", traffic_light="yes"),
                    ]
                }
            ),
            *split,
        )
        pose = resolve_route_pose(
            RouteCrossingPose(approach="left", turn="left", distance=1.0),
            RouteFrame(match, *split),
        )
        assert (pose.lanelet_id, pose.s) == (rm.SPLIT_FIRST, pytest.approx(1.0))  # type: ignore[union-attr]


class TestASplitTurnTaggedStraightFirst:
    """#2724: a turn split in two junction lanelets, the first tagged
    ``straight`` (as nishishinjuku's 3002028 straight -> 3002147 left), is one
    path turning left, classified by all of it -- not also a straight path
    entering on its first lanelet."""

    @pytest.fixture(scope="class")
    def split(self) -> tuple[Any, Any]:
        lanelet_map = rm.crossroads(split_path=True)
        lanelet_map.laneletLayer[rm.SPLIT_FIRST].attributes["turn_direction"] = (
            "straight"
        )
        return lanelet_map, rm.routing_graph(lanelet_map)

    def test_it_is_one_member_turning_left(self, split: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        lanelet_map, graph = split
        members = MapFeatures(lanelet_map, graph).junction_members(
            [lanelet_map.laneletLayer[rm.J[("W", "E")]]]
        )
        found = [
            (m.approach, m.turn, m.conflicts)
            for m in members
            if int(m.lanelet.id) == rm.SPLIT_FIRST
        ]
        assert found == [("left", "left", True)]

    def test_it_is_not_a_straight_path(self, split: tuple[Any, Any]) -> None:
        def ways(path: int) -> list[tuple[int, ...]]:
            wanted = [{"approach": "left", "turn": "straight", "path": path}]
            search = {
                "segments": [
                    _lane(),
                    _junction(turn="straight", paths=wanted),
                    _lane(),
                ]
            }
            return [m.segments[1].lanelet_ids for m in _find(split, **search)]

        # The one straight path from the ego's left is the N road's (621).
        ego = (rm.J[("W", "E")],)
        assert ego in ways(1)
        assert ego not in ways(2)


@pytest.mark.parametrize("split_path", [False, True])
def test_the_search_and_the_junction_members_read_a_path_s_turn_alike(
    split_path: bool,
) -> None:
    """#2551: the ego's way through a junction (the search) and the other
    paths through it (junction_members) are given their turn by one rule."""
    from autoware_carla_scenario.route import geometry, search
    from autoware_carla_scenario.route.geometry import MapFeatures

    # Still importable from route.search, where it used to be.
    assert search.junction_turn is geometry.junction_turn
    lanelet_map = rm.crossroads(split_path=split_path)
    graph = rm.routing_graph(lanelet_map)
    features = MapFeatures(lanelet_map, graph)
    matches = find_route_matches(
        parse_route_search({"segments": [_junction()], "max_matches": 1000}),
        lanelet_map,
        graph,
    )
    by_way = {
        segment.lanelet_ids: segment.turn
        for match in matches
        for segment in match.segments
        if segment.kind == "junction"
    }
    compared = 0
    for ids in by_way:
        way = [lanelet_map.laneletLayer[i] for i in ids]
        for member in features.junction_members(way):
            path = tuple(int(ll.id) for ll in features._path_through(member.lanelet))
            if path in by_way:
                assert member.turn == by_way[path], path
                compared += 1
    assert compared > 0
    assert {"left", "right", "straight"} <= set(by_way.values())
    if split_path:
        assert any(len(ids) == 2 for ids in by_way)


class TestPathsOfTheEgosApproach:
    """Other paths of the ego's own approach through its junction (``same``):
    the ego's lane turning another way, and another lane of its road."""

    @pytest.fixture(scope="class")
    def side(self) -> tuple[Any, Any]:
        lanelet_map = rm.crossroads(side_turn=True)
        return lanelet_map, rm.routing_graph(lanelet_map)

    @staticmethod
    def _straight(**junction: Any) -> dict[str, Any]:
        return {
            "segments": [
                _lane(length={"max": 50}),
                _junction(turn="straight", traffic_light="yes", **junction),
            ]
        }

    def test_members_of_the_egos_approach_are_same(
        self, road: tuple[Any, Any], side: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        def members(at: tuple[Any, Any]) -> dict[int, tuple[str, str]]:
            lanelet_map, graph = at
            found = MapFeatures(lanelet_map, graph).junction_members(
                [lanelet_map.laneletLayer[rm.J[("W", "E")]]]
            )
            return {int(m.lanelet.id): (m.approach, m.turn) for m in found}

        # The ego's own lane turning right and left...
        plain = members(road)
        assert plain[rm.J[("W", "S")]] == ("same", "right")
        assert plain[rm.J[("W", "N")]] == ("same", "left")
        # ...and the lane beside it turning right.
        assert members(side)[rm.SIDE_RIGHT] == ("same", "right")

    def test_a_path_is_required_by_approach_and_turn(
        self, road: tuple[Any, Any]
    ) -> None:
        def ways(approach: str, turn: str) -> list[tuple[int, ...]]:
            wanted = [{"approach": approach, "turn": turn}]
            return [
                m.segments[1].lanelet_ids
                for m in _find(road, **self._straight(paths=wanted))
            ]

        assert ways("same", "right") == [(rm.J[("W", "E")],)]
        # The S road (the ego's right) turns left onto the W road.
        assert ways("right", "left") == [(rm.J[("W", "E")],)]
        # The plain crossroads has no left turn from beside the ego's lane:
        # the W road's own left turn leaves from the ego's lane.
        assert ways("same", "left") == [(rm.J[("W", "E")],)]

    def test_a_crossing_pose_from_the_egos_approach(
        self, road: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.positions import resolve_route_pose
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        (match,) = find_route_matches(
            parse_route_search(
                self._straight(paths=[{"approach": "same", "turn": "right"}])
            ),
            *road,
        )
        frame = RouteFrame(match, *road)
        inside = resolve_route_pose(
            RouteCrossingPose(approach="same", turn="right", distance=1.0), frame
        )
        assert (inside.lanelet_id, inside.s) == (rm.J[("W", "S")], pytest.approx(1.0))  # type: ignore[union-attr]
        before = resolve_route_pose(
            RouteCrossingPose(approach="same", turn="right", distance=-5.0), frame
        )
        assert (before.lanelet_id, before.s) == (rm.W_IN2, pytest.approx(45.0))  # type: ignore[union-attr]

    def test_a_path_the_junction_lacks_is_no_match(self, road: tuple[Any, Any]) -> None:
        """No member of the plain crossroads goes straight from the ego's
        approach, so a path requiring one refuses every match rather than
        being skipped (which would let all four ways through)."""
        search = {
            "segments": [
                _lane(length={"max": 100}),
                _junction(
                    turn="straight",
                    paths=[{"approach": "same", "turn": "straight"}],
                ),
            ]
        }
        assert _find(road, **search) == []

    def test_a_second_path_is_required_by_its_number(
        self, road: tuple[Any, Any], side: tuple[Any, Any]
    ) -> None:
        """``path: 2`` needs two right turns from the ego's approach: the side
        lane's crossroads has them, the plain one only its own lane's."""
        wanted = [{"approach": "same", "turn": "right", "path": 2}]
        assert _find(side, **self._straight(paths=wanted))
        assert not _find(road, **self._straight(paths=wanted))

    def test_a_crossing_pose_names_one_of_two_paths_from_the_left(
        self, side: tuple[Any, Any]
    ) -> None:
        """Two lanes of the ego's approach turn right: ``path`` 1 is the left
        one (the ego's own lane), 2 the one beside it; a third is refused."""
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.positions import resolve_route_pose
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        (match,) = find_route_matches(
            parse_route_search(
                self._straight(paths=[{"approach": "same", "turn": "right"}])
            ),
            *side,
        )
        frame = RouteFrame(match, *side)

        def on(path: Any) -> int:
            pose = RouteCrossingPose(
                approach="same", turn="right", distance=1.0, path=path
            )
            return int(resolve_route_pose(pose, frame).lanelet_id)  # type: ignore[union-attr]

        assert (on(1), on(2)) == (rm.J[("W", "S")], rm.SIDE_RIGHT)
        with pytest.raises(ValueError, match="there is no path 3"):
            on(3)
        with pytest.raises(ValueError, match="counts from 1"):
            RouteCrossingPose(approach="same", turn="right", path=0)
        # The search counts the paths of one turn: a path names one.
        with pytest.raises(ValueError, match="needs a turn"):
            RouteCrossingPose(approach="same", path=1)

    @pytest.mark.parametrize(
        ("paths", "message"),
        [
            ("same", "paths must be a list"),
            ([{"approach": "behind", "turn": "left"}], "approach must be one of"),
            ([{"approach": "same", "turn": "u"}], "turn must be one of"),
            ([{"approach": "same", "turn": "left", "lanes": 2}], "does not take"),
            ([{"approach": "same", "turn": "left", "path": 0}], "counts paths from 1"),
        ],
    )
    def test_a_malformed_path_is_refused(self, paths: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search(self._straight(paths=paths))

    @pytest.mark.parametrize(
        ("path", "message"),
        [
            ({"approach": None, "turn": "left"}, r"paths\[0\]\.approach .*, got None$"),
            ({"approach": False, "turn": "left"}, r"\.approach .*, got False$"),
            ({"approach": "same", "turn": None}, r"paths\[0\]\.turn .*, got None$"),
            ({"approach": "same", "turn": 0}, r"\.turn .*, got 0$"),
        ],
    )
    def test_a_path_refusal_shows_the_value(
        self, path: dict[str, Any], message: str
    ) -> None:
        """#2161: a null approach or turn was refused without showing it."""
        with pytest.raises(ValueError, match=message):
            parse_route_search(self._straight(paths=[path]))


class TestPathReach:
    """How far a path's road runs before and after its junction, and a
    crossing pose on another lane of it."""

    @pytest.fixture(scope="class")
    def side(self) -> tuple[Any, Any]:
        lanelet_map = rm.crossroads(side_turn=True)
        return lanelet_map, rm.routing_graph(lanelet_map)

    @staticmethod
    def _straight(**junction: Any) -> dict[str, Any]:
        return {
            "segments": [
                _lane(length={"max": 50}),
                _junction(turn="straight", traffic_light="yes", **junction),
            ]
        }

    def test_the_reach_of_a_path(self, road: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        lanelet_map, graph = road
        features = MapFeatures(lanelet_map, graph)
        # From the S road (100 m) turning left onto the W road (100 m back).
        before, after = features.path_reach(lanelet_map.laneletLayer[rm.J[("S", "W")]])
        assert before == pytest.approx(100.0, abs=0.5)
        assert after == pytest.approx(100.0, abs=0.5)

    @pytest.mark.parametrize(
        ("reach", "found"),
        [
            ({"before": {"min": 90}}, True),
            ({"before": {"min": 110}}, False),
            ({"after": {"min": 90, "max": 110}}, True),
            ({"after": {"max": 50}}, False),
        ],
    )
    def test_a_path_is_required_with_its_reach(
        self, road: tuple[Any, Any], reach: dict[str, Any], found: bool
    ) -> None:
        wanted = [{"approach": "right", "turn": "left", **reach}]
        assert bool(_find(road, **self._straight(paths=wanted))) is found

    @pytest.mark.parametrize(
        ("approach", "turn", "crosses"),
        [
            # Straight across W -> E: the oncoming straight and right turn
            # stay on their side; a left turn from it, and every path from
            # the sides, cross (or join) the ego's way.
            ("opposite", "straight", False),
            ("opposite", "right", False),
            ("opposite", "left", True),
            ("right", "left", True),
            ("left", "straight", True),
            ("right", "right", True),
        ],
    )
    def test_a_path_is_required_to_cross_the_egos_way(
        self, road: tuple[Any, Any], approach: str, turn: str, crosses: bool
    ) -> None:
        def found(wanted: Any) -> bool:
            paths = [{"approach": approach, "turn": turn, "crosses": wanted}]
            return bool(_find(road, **self._straight(paths=paths)))

        assert found("any")
        assert found("yes") is crosses
        assert found(True) is crosses  # a YAML boolean reads as yes / no
        assert found("no") is not crosses

    def test_crosses_is_a_tristate(self) -> None:
        paths = [{"approach": "opposite", "turn": "straight", "crosses": "maybe"}]
        with pytest.raises(ValueError, match=r"paths\[0\]\.crosses must be one of"):
            parse_route_search(self._straight(paths=paths))
        # The editor's model reads it as the search does, and leaves "any" out.
        search = RouteSearch.model_validate(
            self._straight(
                paths=[{"approach": "opposite", "turn": "left", "crosses": True}]
            )
        )
        dumped = search.to_sweep_dict()["segments"][1]["paths"][0]
        assert dumped["crosses"] == "yes"
        assert "crosses the ego's way: yes" in search.segments[1].summary()
        plain = RouteSearch.model_validate(
            self._straight(paths=[{"approach": "opposite", "turn": "left"}])
        )
        assert "crosses" not in plain.to_sweep_dict()["segments"][1]["paths"][0]

    def test_a_crossing_pose_on_another_lane_of_its_road(
        self, side: tuple[Any, Any]
    ) -> None:
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.positions import resolve_route_pose
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        (match,) = find_route_matches(
            parse_route_search(
                self._straight(paths=[{"approach": "same", "turn": "right"}])
            ),
            *side,
        )
        frame = RouteFrame(match, *side)
        # Five metres back from the W road's own right turn, one lane to its
        # right: the outer lane.
        pose = resolve_route_pose(
            RouteCrossingPose(approach="same", turn="right", distance=-5.0, d_lane=-1),
            frame,
        )
        assert (pose.lanelet_id, pose.s) == (rm.W_OUT_LANE2, pytest.approx(45.0))  # type: ignore[union-attr]

    def test_a_malformed_reach_is_refused(self) -> None:
        with pytest.raises(ValueError, match="before"):
            parse_route_search(
                self._straight(
                    paths=[
                        {"approach": "same", "turn": "right", "before": {"min": "x"}}
                    ]
                )
            )


@pytest.mark.parametrize(
    ("length", "found"),
    [({"min": 15, "max": 25}, True), ({"min": 25}, False), ({"max": 15}, False)],
)
def test_a_junction_segment_bounds_the_length_of_the_egos_way(
    road: tuple[Any, Any], length: dict[str, float], found: bool
) -> None:
    # The W road's straight way through the 20 m junction box.
    matches = _find(
        road,
        segments=[
            _lane(length={"max": 50}),
            _junction(turn="straight", traffic_light="yes", length=length),
        ],
    )
    assert bool(matches) is found


class TestJunctionTrafficLights:
    """The lights of a route junction's paths, on the map the run is on."""

    @staticmethod
    def _frame(road: tuple[Any, Any]) -> Any:
        from autoware_carla_scenario.route.frame import RouteFrame

        (match,) = _find(
            road,
            segments=[
                _lane(length={"max": 50}),
                _junction(turn="straight", traffic_light="yes"),
            ],
        )
        return RouteFrame(match, *road)

    @pytest.mark.parametrize(
        ("approach", "turn", "lights"),
        [
            # The W road's light: on its approach and its junction lanelets.
            ("same", None, [rm.TRAFFIC_LIGHT]),
            ("same", "straight", [rm.TRAFFIC_LIGHT]),
            ("same", "right", [rm.TRAFFIC_LIGHT]),
            # The ego goes straight on: its own way is not a left turn, but
            # its lane turning left is.
            ("same", "left", [rm.TRAFFIC_LIGHT]),
            # Nothing else is signalised.
            ("right", None, []),
            ("opposite", "straight", []),
        ],
    )
    def test_the_lights_of_a_path(
        self, road: tuple[Any, Any], approach: str, turn: Any, lights: list[int]
    ) -> None:
        from autoware_carla_scenario.route.positions import junction_traffic_lights

        assert junction_traffic_lights(self._frame(road), 0, approach, turn) == lights

    def test_a_junction_the_route_lacks(self, road: tuple[Any, Any]) -> None:
        from autoware_carla_scenario.route.positions import junction_traffic_lights

        with pytest.raises((ValueError, IndexError)):
            junction_traffic_lights(self._frame(road), 3, "same", None)


def test_a_numpy_bool_is_no_whole_number() -> None:
    """``float()`` takes numpy's bool_ as 0 or 1 (#1902)."""
    import numpy as np

    from autoware_carla_scenario.route.model import _whole_number

    for value in (np.True_, np.False_, np.array(True)):
        with pytest.raises(ValueError, match=r"^k must be a whole number"):
            _whole_number("k", value)
    assert _whole_number("k", np.int64(4)) == 4


def test_a_numpy_integer_too_big_for_a_float_stays_exact() -> None:
    """``float()`` rounded ``np.int64(2**53 + 1)`` to its neighbour (#4097)."""
    import numpy as np

    from autoware_carla_scenario.map_fit import _lanelet_id
    from autoware_carla_scenario.route.model import _whole_number

    for value in (
        np.int64(2**53 + 1),
        np.int64(2**62 + 1),
        np.uint64(2**64 - 1),
        np.array(2**53 + 1),  # a 0-d integer array
        Decimal(2**53 + 1),
        Decimal("9007199254740993.0"),
    ):
        for whole in (_whole_number("k", value), _lanelet_id("k", value)):
            assert whole == int(value)
            assert type(whole) is int
    # A fraction float() rounds away is still a fraction, and so is a
    # number Decimal cannot read that float() rounds to 0.
    for fraction in (
        Decimal("9007199254740993.5"),
        Fraction(2 * 2**53 + 3, 2),
        "9007199254740993.5",
        "9007199254740992.5",
        b"9007199254740992.5",
        "1e-9999999999999999999",
        b"1e-9999999999999999999",
        "1e-400",
    ):
        with pytest.raises(ValueError, match=r"^k must be a whole number"):
            _whole_number("k", fraction)
    # What only a float reads is read as before.
    assert _whole_number("k", "2.0") == 2
    assert _whole_number("k", np.float64(2.0)) == 2
    assert _whole_number("k", Fraction(4, 2)) == 2


@pytest.mark.parametrize(
    ("text", "whole"),
    [
        ("9007199254740993.0", 2**53 + 1),  # float() read it as 2**53 (#4097)
        (" 9007199254740993.0 ", 2**53 + 1),
        ("9.007199254740993e15", 2**53 + 1),
        ("1_000.0", 1000),
        ("4.6e2", 460),
        ("460.0", 460),
        ("-0.0", 0),
        ("+5", 5),
        ("1_000", 1000),
        ("\u0664\u0666\u0660", 460),  # Arabic-Indic digits, as int() reads them
        ("\u0664\u0666\u0660.\u0660", 460),
        (b"9007199254740993", 2**53 + 1),  # bytes, read as ASCII text
        (b" 9007199254740993.0 ", 2**53 + 1),
        (bytearray(b"9007199254740993"), 2**53 + 1),
        (b"1_000", 1000),
    ],
)
def test_text_is_read_as_the_whole_number_it_spells(text: Any, whole: int) -> None:
    from autoware_carla_scenario.route.model import _whole_number

    got = _whole_number("k", text)
    assert got == whole
    assert type(got) is int


@pytest.mark.parametrize(
    "text",
    ["0x1F", "abc", "460.5", "nan", "inf", "1e400", b"", b"abc", b"\xd9\xa4"],
)
def test_text_that_spells_no_whole_number_is_refused(text: Any) -> None:
    from autoware_carla_scenario.route.model import _whole_number

    with pytest.raises(ValueError, match=r"^k must be a whole number"):
        _whole_number("k", text)


class _Index:
    """Only ``__index__``, which float() falls back to as well."""

    def __index__(self) -> int:
        return 2**53 + 1


class _IntAndFloat:
    """``__int__`` and ``__float__``, compared by identity only."""

    def __int__(self) -> int:
        return 460

    def __float__(self) -> float:
        return 460.0


class _IntOnly:
    """``__int__`` alone, which float() does not read."""

    def __int__(self) -> int:
        return 460


def test_an_index_or_int_and_float_object_is_read_as_before() -> None:
    """Master's int() read both; the exact check must not refuse them (#4097)."""
    from autoware_carla_scenario.route.model import _whole_number

    assert _whole_number("k", _Index()) == 2**53 + 1  # exact, by __index__
    assert _whole_number("k", _IntAndFloat()) == 460
    with pytest.raises(ValueError, match=r"^k must be a whole number"):
        _whole_number("k", _IntOnly())  # as master refused it


def test_an_array_of_one_element_is_no_whole_number() -> None:
    """The numpy on Python 3.10 still converts one to a float (#1904)."""
    import numpy as np

    from autoware_carla_scenario.route.model import _whole_number

    with pytest.raises(ValueError, match=r"^k must be a whole number"):
        _whole_number("k", np.array([3.0]))


# ---------------------------------------------------------------------------
# A path that forks off the ego's own lane (#3179)
# ---------------------------------------------------------------------------


def test_a_path_forking_off_a_line_does_not_cross_it_where_they_share() -> None:
    from autoware_carla_scenario.route.geometry import polylines_cross

    line = [(0.0, 0.0), (10.0, 0.0), (20.0, 0.0), (30.0, -5.0)]
    diverging = [(10.0, 0.0), (20.0, 0.0), (30.0, 5.0)]
    assert not polylines_cross(diverging, line, fork=True)
    # Its own centreline a few cm either side of the line before they part.
    wobbling = [(10.0, 0.0), (15.0, 0.03), (20.0, -0.04), (25.0, -0.6), (30.0, 3.0)]
    assert not polylines_cross(wobbling, line, fork=True)
    # Touching is crossing, as before, of a path that does not fork off it.
    assert polylines_cross(diverging, line)
    # A path that forks off the line, then crosses it, crosses it.
    back = [(10.0, 0.0), (20.0, 0.0), (25.0, 5.0), (25.0, -10.0)]
    assert polylines_cross(back, line, fork=True)


_FORKING = [
    # Straight on; lanelet 393 turns left out of the same entry lanelet 27,
    # through the same vertices of it.
    ((27, 392, 25), "left", True),
    # Straight on; lanelet 394 turns left out of entry lanelet 2, its
    # centreline a few cm either side of the ego's before they part.
    ((124409, 124461, 2, 467, 25), "left", True),
    # A junction starting the route; lanelet 499 turns right out of entry
    # 178 alongside 400 for 15 m, then 1.2 mm aside, before they part.
    ((400, 208), "right", False),
]


@pytest.mark.parametrize(("route", "turn", "lane_first"), _FORKING)
class TestASameApproachPathForkingOffTheEgos:
    """A path from the ego's own entry lanelet shares that lane with the
    ego's way, and runs along it before they part: they never cross
    (#3179)."""

    def _matches(
        self, road: tuple[Any, Any], turn: str, lane_first: bool, crosses: str
    ) -> dict[Any, RouteMatch]:
        segments = [
            _junction(paths=[{"approach": "same", "turn": turn, "crosses": crosses}]),
            _lane(length={"min": 10, "max": 40}),
        ]
        if lane_first:
            segments.insert(0, _lane(length={"min": 20, "max": 60}))
        return {
            m.lanelet_ids: m for m in _find(road, segments=segments, max_matches=1000)
        }

    def test_crosses_no_keeps_it_and_crosses_yes_drops_it(
        self,
        nishishinjuku: tuple[Any, Any],
        route: tuple[int, ...],
        turn: str,
        lane_first: bool,
    ) -> None:
        assert route in self._matches(nishishinjuku, turn, lane_first, "no")
        assert route not in self._matches(nishishinjuku, turn, lane_first, "yes")

    def test_its_cross_anchor_and_crossing_pose_are_refused(
        self,
        nishishinjuku: tuple[Any, Any],
        route: tuple[int, ...],
        turn: str,
        lane_first: bool,
    ) -> None:
        from autoware_carla_scenario.route.frame import RouteFrame
        from autoware_carla_scenario.route.positions import (
            resolve_route_pose,
            route_anchor_s,
        )
        from autoware_carla_scenario.trajectory.model import RouteCrossingPose

        match = self._matches(nishishinjuku, turn, lane_first, "any")[route]
        frame = RouteFrame(match, *nishishinjuku)
        with pytest.raises(ValueError, match="does not cross"):
            route_anchor_s(frame, f"cross:0:same:{turn}")
        pose = RouteCrossingPose(junction=0, approach="same", turn=turn, origin="cross")
        with pytest.raises(ValueError, match="does not cross"):
            resolve_route_pose(pose, frame)


# ---------------------------------------------------------------------------
# A lane segment turning past half a turn (#3216)
# ---------------------------------------------------------------------------


def _loop_ramp(sweep_deg: float, pieces: int) -> tuple[Any, Any]:
    """A one-way lane on a 30 m circle, *sweep_deg* round it (anticlockwise
    for a positive sweep), cut into *pieces* lanelets one after another."""
    from lanelet2.core import (
        AttributeMap,
        Lanelet,
        LaneletMap,
        LineString3d,
        Point3d,
    )

    ids = iter(range(10_000, 10**6))
    steps = 24
    lanelet_map = LaneletMap()

    def bound(radius: float, a0: float, a1: float) -> Any:
        points = [
            Point3d(
                next(ids),
                radius * math.cos(a0 + (a1 - a0) * i / steps),
                radius * math.sin(a0 + (a1 - a0) * i / steps),
                0.0,
            )
            for i in range(steps + 1)
        ]
        return LineString3d(next(ids), points)

    inner, outer = 30.0 - 1.75, 30.0 + 1.75
    left, right = (inner, outer) if sweep_deg > 0 else (outer, inner)
    edges = [math.radians(-90.0 + sweep_deg * k / pieces) for k in range(pieces + 1)]
    lefts = [bound(left, a0, a1) for a0, a1 in zip(edges, edges[1:])]
    rights = [bound(right, a0, a1) for a0, a1 in zip(edges, edges[1:])]
    for k in range(1, pieces):  # neighbours share their end points
        lefts[k][0] = lefts[k - 1][-1]
        rights[k][0] = rights[k - 1][-1]
    for k, (lb, rb) in enumerate(zip(lefts, rights)):
        lanelet_map.add(
            Lanelet(
                k + 1,
                lb,
                rb,
                AttributeMap(
                    {
                        "type": "lanelet",
                        "subtype": "road",
                        "location": "urban",
                        "one_way": "yes",
                    }
                ),
            )
        )
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.mark.parametrize("pieces", [1, 3])
@pytest.mark.parametrize(
    ("sweep_deg", "shape"),
    [
        (90.0, "curved_left"),
        (190.0, "curved_left"),
        (270.0, "curved_left"),
        (300.0, "curved_left"),
        (-190.0, "curved_right"),
        (-270.0, "curved_right"),
    ],
)
def test_a_lane_turning_past_half_a_turn_keeps_its_side(
    sweep_deg: float, shape: str, pieces: int
) -> None:
    """A loop ramp turning 270 deg left is curved left -- its net heading
    change is +270 deg, not the -90 deg its end headings differ by."""
    road = _loop_ramp(sweep_deg, pieces)
    found = {
        candidate: len(
            _find(road, segments=[_lane(shape=candidate, length={"max": 1000})])
        )
        for candidate in ("straight", "curved_left", "curved_right")
    }
    assert found == {
        "straight": 0,
        "curved_left": int(shape == "curved_left"),
        "curved_right": int(shape == "curved_right"),
    }


class TestJunctionForms:
    """#3508: a junction by its form, and by which approaches have a way in."""

    CROSSROAD = [0.0, 90.0, 180.0, 270.0]
    T_JUNCTION = [0.0, 90.0, 180.0]
    #: A fork: both branches run on 25 deg off straight from the stem.
    FORK = [180.0, 25.0, -25.0]
    #: Three arms 120 deg apart.
    Y_JUNCTION = [180.0, 60.0, -60.0]

    @staticmethod
    def _ways(
        arms: list[float], one_way_out: tuple[int, ...] = (), **junction: Any
    ) -> set[int]:
        lanelet_map = rm.junction(arms, one_way_out)
        matches = _find(
            (lanelet_map, rm.routing_graph(lanelet_map)),
            segments=[_junction(**junction)],
        )
        return {m.segments[0].lanelet_ids[0] for m in matches}

    @pytest.mark.parametrize(
        ("arms", "form"),
        [
            (CROSSROAD, "crossroad"),
            (T_JUNCTION, "t_junction"),
            (FORK, "y_junction"),
            (Y_JUNCTION, "y_junction"),
        ],
    )
    def test_every_way_through_a_junction_has_its_form(
        self, arms: list[float], form: str
    ) -> None:
        every = self._ways(arms)
        assert every and self._ways(arms, form=form) == every
        for other in ("crossroad", "t_junction", "y_junction"):
            if other != form:
                assert self._ways(arms, form=other) == set()

    def test_a_one_way_arm_is_still_an_arm(self) -> None:
        # Arm 2 only leaves the junction: the ego from arm 0 has no way in
        # from the opposite approach, nor anything crossing from it, yet the
        # junction is a crossroad, not a T.
        ways: dict[str, Any] = {"one_way_out": (2,), "turn": "right"}
        assert self._ways(self.CROSSROAD, **ways, approach_from_opposite="no") == {
            rm.arm_path(0, 1)
        }
        assert self._ways(self.CROSSROAD, **ways, crossing_from_opposite="no") >= {
            rm.arm_path(0, 1)
        }
        assert self._ways(self.CROSSROAD, **ways, form="t_junction") == set()

    def test_a_right_turn_from_the_stem_of_a_t(self) -> None:
        # Arm 1 (north) is the stem; turning right from it heads west.
        assert self._ways(
            self.T_JUNCTION,
            turn="right",
            form="t_junction",
            approach_from_opposite="no",
        ) == {rm.arm_path(1, 2)}

    def test_straight_along_the_bar_of_a_t(self) -> None:
        # From the east (arm 0) the stem is on the ego's right; from the west
        # (arm 2) on its left.
        straight: dict[str, Any] = {"turn": "straight", "form": "t_junction"}
        assert self._ways(self.T_JUNCTION, **straight) == {
            rm.arm_path(0, 2),
            rm.arm_path(2, 0),
        }
        assert self._ways(self.T_JUNCTION, **straight, approach_from_left="yes") == {
            rm.arm_path(2, 0)
        }
        assert self._ways(self.T_JUNCTION, **straight, approach_from_right="yes") == {
            rm.arm_path(0, 2)
        }

    def test_approaches_of_a_crossroad_all_have_a_way_in(self) -> None:
        every = self._ways(self.CROSSROAD)
        for side in ("left", "right", "opposite"):
            for want, found in (("yes", every), ("no", set())):
                wanted: dict[str, Any] = {f"approach_from_{side}": want}
                assert self._ways(self.CROSSROAD, **wanted) == found

    def test_form_and_approaches_are_read(self) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    _junction(
                        form="t_junction",
                        approach_from_left=True,
                        approach_from_opposite="no",
                    )
                ]
            }
        )
        junction = spec.segments[0]
        assert isinstance(junction, JunctionSegmentSpec)
        assert junction.form == "t_junction"
        assert (
            junction.approach_from_left,
            junction.approach_from_right,
            junction.approach_from_opposite,
        ) == ("yes", "any", "no")
        assert parse_route_search({"segments": [_junction()]}).segments[0] == (
            JunctionSegmentSpec()
        )

    @pytest.mark.parametrize("value", ["roundabout", "T", False, ""])
    def test_an_unknown_form_is_refused_showing_it(self, value: Any) -> None:
        with pytest.raises(ValueError) as error:
            parse_route_search({"segments": [_junction(form=value)]})
        assert str(error.value).startswith("segments[0].form must be one of [")
        assert str(error.value).endswith(f"], got {value!r}")
