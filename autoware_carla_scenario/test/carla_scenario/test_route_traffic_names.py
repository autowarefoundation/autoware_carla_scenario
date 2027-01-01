"""A route search, its route vertices and its ego stops named by the traffic.

``kerb`` and ``offside`` (``opposite`` for a pose's ``side``) name the left
and the right by the map's traffic, so one document runs on left- and on
right-hand-traffic maps alike: ``lanes_kerb``, ``crossing_from_offside``,
``turn: offside``, a path's ``approach: kerb``, a ``crossing`` vertex's
``approach`` and ``turn``, and a lane pose's ``side=kerb`` that signs its
``offset`` and ``d_lane``.  On the synthetic crossroads of
:mod:`._route_maps` (right-hand traffic) the kerb is on the right; on the same
map reflected across the x axis (:func:`._route_maps.mirrored`, left-hand
traffic) it is on the left.
"""

from __future__ import annotations

from typing import Any, get_args

import pytest

from autoware_carla_scenario.authoring.models import (
    JunctionPath,
    JunctionSegment,
    PlacementSide,
    RouteSearch,
)
from autoware_carla_scenario.authoring.registry import get_action_spec
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.route import parse_route_search
from autoware_carla_scenario.route.frame import RouteFrame, ego_placement
from autoware_carla_scenario.route.geometry import MapFeatures
from autoware_carla_scenario.route.model import (
    PATH_APPROACHES,
    PATH_TURNS,
    PLACEMENT_SIDES,
    TURNS,
    JunctionSegmentSpec,
    LaneSegmentSpec,
    Range,
    parse_anchor,
    same_name,
)
from autoware_carla_scenario.route.positions import (
    junction_traffic_lights,
    resolve_route_pose,
)
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.trajectory.authoring import (
    format_route_vertices,
    parse_route_vertices,
    route_pose,
)
from autoware_carla_scenario.trajectory.model import (
    RouteCrossingPose,
    RouteLanePose,
    RouteOppositePose,
)

from . import _route_maps as rm

#: Which side the kerb is on, and the map's traffic side (where opposite
#: traffic keeps to), by the map's traffic.
_KERB = {"right_hand": "right", "left_hand": "left"}
_OTHER = {"left": "right", "right": "left"}


def _map(traffic: str) -> tuple[Any, Any]:
    lanelet_map = rm.crossroads()
    if traffic == "left_hand":
        lanelet_map = rm.mirrored(lanelet_map)
    return lanelet_map, rm.routing_graph(lanelet_map)


@pytest.fixture(scope="module", params=sorted(_KERB))
def traffic(request: pytest.FixtureRequest) -> str:
    return str(request.param)


@pytest.fixture(scope="module")
def road(traffic: str) -> tuple[Any, Any]:
    return _map(traffic)


def _turn(turn: str, **lane: Any) -> dict[str, Any]:
    """The W approach through the junction, turning *turn*."""
    return {
        "segments": [
            {"kind": "lane", "length": {"max": 60}, **lane},
            {"kind": "junction", "turn": turn},
            {"kind": "lane", "length": {"max": 50}},
        ]
    }


def _found(road: tuple[Any, Any], search: dict[str, Any]) -> set[tuple[int, ...]]:
    return {
        m.lanelet_ids for m in find_route_matches(parse_route_search(search), *road)
    }


class TestParsing:
    def test_the_traffic_keys_are_read(self) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane", "lanes_kerb": {"max": 0}, "lanes_offside": 1},
                    {
                        "kind": "junction",
                        "turn": "offside",
                        "crossing_from_kerb": "yes",
                        "approach_from_offside": False,
                        "paths": [{"approach": "kerb", "turn": "offside"}],
                    },
                ]
            }
        )
        lane, junction = spec.segments
        assert isinstance(lane, LaneSegmentSpec)
        assert isinstance(junction, JunctionSegmentSpec)
        assert (lane.lanes_kerb, lane.lanes_offside) == (Range(None, 0), Range(1, 1))
        assert (junction.crossing_from_kerb, junction.approach_from_offside) == (
            "yes",
            "no",
        )
        assert (junction.paths[0].approach, junction.paths[0].turn) == (
            "kerb",
            "offside",
        )

    @pytest.mark.parametrize(
        ("traffic_side", "kerb", "offside"),
        [("left", "right", "left"), ("right", "left", "right")],
    )
    def test_by_traffic_names_them_by_direction(
        self, traffic_side: str, kerb: str, offside: str
    ) -> None:
        spec = parse_route_search(
            {
                "segments": [
                    {"kind": "lane", "lanes_kerb": {"max": 0}, "lanes_offside": 1},
                    {
                        "kind": "junction",
                        "turn": "kerb",
                        "crossing_from_offside": "yes",
                        "approach_from_kerb": "no",
                        "crossing_from_opposite": "no",
                        "paths": [{"approach": "offside", "turn": "kerb"}],
                    },
                ]
            }
        )
        lane, junction = spec.by_traffic(lambda: traffic_side).segments
        assert isinstance(lane, LaneSegmentSpec)
        assert isinstance(junction, JunctionSegmentSpec)
        assert getattr(lane, f"lanes_{kerb}") == Range(None, 0)
        assert getattr(lane, f"lanes_{offside}") == Range(1, 1)
        assert not lane.lanes_kerb.is_set and not lane.lanes_offside.is_set
        assert junction.turn == kerb
        assert junction.crossing(offside) == "yes"
        assert junction.approach(kerb) == "no"
        assert junction.crossing("opposite") == "no"
        assert junction.crossing_from_offside == junction.approach_from_kerb == "any"
        assert (junction.paths[0].approach, junction.paths[0].turn) == (offside, kerb)

    def test_a_search_naming_nothing_by_the_traffic_needs_no_traffic_side(
        self,
    ) -> None:
        spec = parse_route_search(_turn("left", lanes_right={"min": 1}))

        def unasked() -> str:
            raise AssertionError("the traffic side is asked for")

        # Not rebuilt: the same search, its segments untouched.
        assert spec.by_traffic(unasked) is spec

    def test_the_traffic_side_is_asked_once_a_side_is_named_by_it(self) -> None:
        spec = parse_route_search(_turn("offside", lanes_kerb={"max": 0}))
        asked: list[str] = []

        def traffic_side() -> str:
            asked.append("right")
            return "right"

        named = spec.by_traffic(traffic_side)
        assert asked
        # The segments naming nothing by the traffic are kept as they are.
        assert named.segments[2] is spec.segments[2]

    def test_a_search_naming_by_the_traffic_needs_the_traffic_side(self) -> None:
        spec = parse_route_search(_turn("offside"))
        with pytest.raises(
            ValueError,
            match=r"segments\[1\]\.turn: offside names a side by the traffic"
            r".*traffic side",
        ):
            spec.by_traffic(lambda: None)

    def test_an_unnamed_path_is_kept_as_it_is(self) -> None:
        search = _turn("any")
        search["segments"][1]["paths"] = [
            {"approach": "left", "turn": "straight"},
            {"approach": "kerb", "turn": "straight"},
        ]
        spec = parse_route_search(search)
        junction = spec.by_traffic(lambda: "right").segments[1]
        assert isinstance(junction, JunctionSegmentSpec)
        before = spec.segments[1]
        assert isinstance(before, JunctionSegmentSpec)
        assert junction.paths[0] is before.paths[0]
        assert junction.paths[1].approach == "left"

    @pytest.mark.parametrize(
        "segment",
        [
            {"kind": "lane", "lanes_left": 1, "lanes_kerb": 0},
            {"kind": "lane", "lanes_right": 1, "lanes_kerb": 0},
            {"kind": "lane", "lanes_left": 1, "lanes_offside": 0},
            {
                "kind": "junction",
                "crossing_from_right": "no",
                "crossing_from_kerb": "yes",
            },
            {
                "kind": "junction",
                "approach_from_left": "yes",
                "approach_from_offside": "no",
            },
            {
                "kind": "junction",
                "sight_right": {"max": 20},
                "sight_offside": {"max": 30},
            },
        ],
    )
    def test_a_side_by_direction_and_by_the_traffic_is_refused(
        self, segment: dict[str, Any]
    ) -> None:
        with pytest.raises(ValueError, match="by direction and .* by the traffic"):
            parse_route_search({"segments": [segment]})

    def test_the_document_refuses_them_together_too(self) -> None:
        document = RouteSearch.model_validate(
            {
                "segments": [
                    {"kind": "lane", "lanes_left": {"min": 1}, "lanes_kerb": {"max": 0}}
                ]
            }
        )
        with pytest.raises(ValueError, match="lanes_left names a side by direction"):
            parse_route_search(document.to_sweep_dict())

    def test_both_traffic_sides_and_the_opposite_approach_go_together(self) -> None:
        parse_route_search(
            {
                "segments": [
                    {"kind": "lane", "lanes_kerb": 0, "lanes_offside": 1},
                    {
                        "kind": "junction",
                        "crossing_from_kerb": "yes",
                        "crossing_from_offside": "no",
                        "crossing_from_opposite": "yes",
                        "approach_from_left": "yes",
                    },
                ]
            }
        )

    def test_the_editor_document_carries_them(self) -> None:
        sweep = RouteSearch.model_validate(
            {
                "segments": [
                    {"kind": "lane", "lanes_kerb": {"max": 0}},
                    {
                        "kind": "junction",
                        "turn": "kerb",
                        "approach_from_offside": "yes",
                        "paths": [{"approach": "kerb", "turn": "offside"}],
                    },
                ],
                "ego_stops": [{"ds": 20, "offset": 1.0, "side": "kerb"}],
            }
        ).to_sweep_dict()
        spec = parse_route_search(sweep)
        lane, junction = spec.segments
        assert isinstance(lane, LaneSegmentSpec)
        assert isinstance(junction, JunctionSegmentSpec)
        assert lane.lanes_kerb == Range(None, 0)
        assert (junction.turn, junction.approach_from_offside) == ("kerb", "yes")
        assert spec.ego_stops[0].side == "kerb"

    def test_an_ego_stop_side_is_a_placement_side(self) -> None:
        with pytest.raises(ValueError, match=r"ego_stops\[0\].side must be one of"):
            parse_route_search(
                {"segments": [{"kind": "lane"}], "ego_stops": [{"side": "verge"}]}
            )

    def test_same_name_is_undecided_across_the_two_namings(self) -> None:
        assert same_name("kerb", "kerb") is True
        assert same_name("kerb", "left") is None
        assert same_name("right", "offside") is None
        assert same_name("kerb", "offside") is False
        assert same_name("kerb", "opposite") is False
        assert same_name("same", "left") is False

    def test_a_cross_anchor_takes_them(self) -> None:
        assert parse_anchor("cross:0:kerb:offside:1") == (
            "cross",
            0,
            "kerb:offside:1",
        )

    def test_the_ego_spawn_side_is_read(self) -> None:
        def side(value: Any) -> str:
            return parse_route_search(
                {**_turn("any"), "ego_spawn_side": value}
            ).ego_spawn_side

        assert side(None) == "left"
        assert side("kerb") == "kerb"
        # As a pose's side: offside is opposite.
        assert side("offside") == "opposite"
        with pytest.raises(ValueError, match="ego_spawn_side must be one of"):
            side("verge")
        # The editor writes it only when it is not the default.
        assert (
            "ego_spawn_side"
            not in RouteSearch.model_validate(_turn("any")).to_sweep_dict()
        )
        written = RouteSearch.model_validate(
            {**_turn("any"), "ego_spawn_side": "offside"}
        ).to_sweep_dict()
        assert written["ego_spawn_side"] == "opposite"

    def test_the_editor_offers_the_model_s_names(self) -> None:
        # The editor's choices are written out (a Literal, select options);
        # they must stay the route model's.
        assert get_args(JunctionSegment.model_fields["turn"].annotation) == TURNS
        assert (
            get_args(JunctionPath.model_fields["approach"].annotation)
            == PATH_APPROACHES
        )
        assert get_args(JunctionPath.model_fields["turn"].annotation) == PATH_TURNS
        assert get_args(PlacementSide) == PLACEMENT_SIDES
        spec = get_action_spec("traffic_signal")
        assert spec is not None
        options = {f.name: tuple(o.value for o in f.options or ()) for f in spec.fields}
        assert options["route_approach"] == PATH_APPROACHES
        # A path through a junction may turn round (#3608); the ego's way
        # (TURNS) may not.
        assert options["route_turn"] == ("any", *PATH_TURNS)
        assert "u_turn" not in TURNS


class TestSearch:
    def test_the_map_s_kerb(self, road: tuple[Any, Any], traffic: str) -> None:
        assert MapFeatures(*road).traffic_side() == _OTHER[_KERB[traffic]]

    @pytest.mark.parametrize("named", ["kerb", "offside"])
    def test_a_turn_by_the_traffic_is_that_turn_on_the_map(
        self, road: tuple[Any, Any], traffic: str, named: str
    ) -> None:
        kerb = _KERB[traffic]
        turn = kerb if named == "kerb" else _OTHER[kerb]
        found = _found(road, _turn(named))
        assert found
        assert found == _found(road, _turn(turn))

    def test_offside_is_the_turn_across_opposite_traffic(
        self, road: tuple[Any, Any]
    ) -> None:
        # The W approach turning north crosses the eastbound road's opposite
        # traffic in right-hand traffic, and turning south (north reflected)
        # in left-hand traffic: the same lanelets on both maps.
        found = _found(road, _turn("offside"))
        assert {ids[ids.index(rm.W_IN2) + 1] for ids in found if rm.W_IN2 in ids} == {
            rm.J[("W", "N")]
        }

    def test_lanes_towards_the_kerb_are_the_same_lanes_on_either_map(
        self, road: tuple[Any, Any]
    ) -> None:
        # The W approach's inner lane has the outer one towards the kerb on
        # either map; the outer one has none.
        found = _found(road, _turn("straight", lanes_kerb={"min": 1}))
        assert found and all(ids[0] in (rm.W_IN1, rm.W_IN2) for ids in found)
        assert not any(
            ids[0] in (rm.W_OUT_LANE1, rm.W_OUT_LANE2)
            for ids in _found(road, _turn("any", lanes_offside={"min": 1}))
        )

    @pytest.mark.parametrize(
        "stem", ["lanes", "crossing_from", "approach_from"], ids=lambda s: s
    )
    @pytest.mark.parametrize("named", ["kerb", "offside"])
    def test_a_key_by_the_traffic_matches_as_its_side_by_direction(
        self, road: tuple[Any, Any], traffic: str, stem: str, named: str
    ) -> None:
        kerb = _KERB[traffic]
        side = kerb if named == "kerb" else _OTHER[kerb]
        if stem == "lanes":
            # No road has a same-direction lane on its offside.
            lanes = {"min": 1} if named == "kerb" else {"max": 0}
            by_traffic = _turn("any", **{f"lanes_{named}": lanes})
            by_direction = _turn("any", **{f"lanes_{side}": lanes})
        else:
            by_traffic = _turn("any")
            by_traffic["segments"][1][f"{stem}_{named}"] = "yes"
            by_direction = _turn("any")
            by_direction["segments"][1][f"{stem}_{side}"] = "yes"
        found = _found(road, by_traffic)
        assert found
        assert found == _found(road, by_direction)

    def test_a_path_by_the_traffic(self, road: tuple[Any, Any], traffic: str) -> None:
        kerb = _KERB[traffic]
        by_traffic = _turn("straight")
        by_traffic["segments"][1]["paths"] = [{"approach": "kerb", "turn": "offside"}]
        by_direction = _turn("straight")
        by_direction["segments"][1]["paths"] = [
            {"approach": kerb, "turn": _OTHER[kerb]}
        ]
        found = _found(road, by_traffic)
        assert found
        assert found == _found(road, by_direction)

    def test_a_map_that_does_not_tell_its_traffic_side_refuses_them(
        self, road: tuple[Any, Any], monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setattr(MapFeatures, "traffic_side", lambda self: None)
        with pytest.raises(ValueError, match="traffic side"):
            _found(road, _turn("straight", lanes_kerb={"min": 1}))
        # A search naming none does not ask.
        assert _found(road, _turn("straight", lanes_right={"min": 0}))


@pytest.fixture(scope="module")
def frame(road: tuple[Any, Any]) -> RouteFrame:
    matches = find_route_matches(parse_route_search(_turn("straight")), *road)
    (match,) = [m for m in matches if m.lanelet_ids[0] in (rm.W_IN1, rm.W_IN2)]
    return RouteFrame(match, *road)


class TestPoses:
    def test_a_lane_pose_s_offset_towards_the_kerb(
        self, frame: RouteFrame, traffic: str
    ) -> None:
        towards = resolve_route_pose(
            RouteLanePose(ds=10.0, offset=1.0, side="kerb", anchor="start"), frame
        )
        assert isinstance(towards, Lanelet2Pose)
        # Positive t is to the lane's left: the kerb in left-hand traffic.
        assert towards.t == (1.0 if _KERB[traffic] == "left" else -1.0)
        away = resolve_route_pose(
            RouteLanePose(ds=10.0, offset=1.0, side="opposite", anchor="start"),
            frame,
        )
        assert isinstance(away, Lanelet2Pose)
        assert away.t == -towards.t

    def test_a_lane_pose_s_d_lane_towards_the_kerb(self, frame: RouteFrame) -> None:
        pose = resolve_route_pose(
            RouteLanePose(ds=10.0, d_lane=1, side="kerb", anchor="start"), frame
        )
        assert isinstance(pose, Lanelet2Pose)
        # The outer lane of the W approach, on either map.
        assert pose.lanelet_id in (rm.W_OUT_LANE1, rm.W_OUT_LANE2)

    def test_the_ego_spawns_a_lane_towards_the_kerb(
        self, frame: RouteFrame, traffic: str
    ) -> None:
        def spawn(side: str, d_lane: int = 1) -> int:
            (lanelet_id, _s), _goal = ego_placement(
                frame, 10.0, False, 0.0, d_lane=d_lane, side=side
            )
            return lanelet_id

        # The outer lane of the W approach, on either map.
        assert spawn("kerb") in (rm.W_OUT_LANE1, rm.W_OUT_LANE2)
        assert spawn("kerb") == spawn(_KERB[traffic])
        assert spawn("opposite", -1) == spawn("kerb")
        assert spawn(_OTHER[_KERB[traffic]], -1) == spawn("kerb")

    def test_left_and_right_keep_their_meaning(self, frame: RouteFrame) -> None:
        left = resolve_route_pose(
            RouteLanePose(ds=10.0, offset=0.5, anchor="start"), frame
        )
        right = resolve_route_pose(
            RouteLanePose(ds=10.0, offset=-0.5, side="right", anchor="start"), frame
        )
        assert left == right
        assert isinstance(left, Lanelet2Pose) and left.t == 0.5

    def test_an_opposite_pose_s_offset_towards_its_kerb(
        self, frame: RouteFrame, traffic: str
    ) -> None:
        pose = resolve_route_pose(
            RouteOppositePose(ds=10.0, offset=1.0, side="kerb", anchor="start"),
            frame,
        )
        assert isinstance(pose, Lanelet2Pose)
        assert pose.t == (1.0 if _KERB[traffic] == "left" else -1.0)

    @pytest.mark.parametrize("approach", ["kerb", "offside"])
    @pytest.mark.parametrize("turn", ["kerb", "offside", "straight"])
    def test_a_crossing_pose_by_the_traffic(
        self, frame: RouteFrame, traffic: str, approach: str, turn: str
    ) -> None:
        kerb = _KERB[traffic]

        def side(name: str) -> str:
            return {"kerb": kerb, "offside": _OTHER[kerb]}.get(name, name)

        by_traffic = resolve_route_pose(
            RouteCrossingPose(approach=approach, turn=turn, distance=-5.0), frame
        )
        by_direction = resolve_route_pose(
            RouteCrossingPose(approach=side(approach), turn=side(turn), distance=-5.0),
            frame,
        )
        assert by_traffic == by_direction
        assert junction_traffic_lights(frame, 0, approach, turn) == (
            junction_traffic_lights(frame, 0, side(approach), side(turn))
        )

    def test_a_crossing_pose_s_offset_towards_the_kerb(
        self, frame: RouteFrame, traffic: str
    ) -> None:
        pose = resolve_route_pose(
            RouteCrossingPose(
                approach="kerb", turn="straight", distance=-5.0, offset=1.0, side="kerb"
            ),
            frame,
        )
        assert isinstance(pose, Lanelet2Pose)
        assert pose.t == (1.0 if _KERB[traffic] == "left" else -1.0)

    def test_the_vertex_text_takes_side(self) -> None:
        rows = parse_route_vertices(
            "lane ds=5 offset=1 side=kerb\n"
            "opposite ds=5 side=opposite\n"
            "crossing junction=0 approach=offside turn=kerb side=kerb\n"
            "lane ds=7"
        )
        assert route_pose(rows[0]) == RouteLanePose(ds=5.0, offset=1.0, side="kerb")
        assert route_pose(rows[1]) == RouteOppositePose(ds=5.0, side="opposite")
        assert route_pose(rows[2]) == RouteCrossingPose(
            approach="offside", turn="kerb", side="kerb"
        )
        text = format_route_vertices(rows)
        assert "lane ds=5 offset=1 side=kerb" in text
        # The default side is not written out.
        assert text.splitlines()[-1] == "lane ds=7"

    def test_a_pose_side_must_be_a_placement_side(self) -> None:
        with pytest.raises(ValueError, match="RouteLanePose.side must be one of"):
            RouteLanePose(side="verge")

    def test_offside_is_another_name_for_opposite(self) -> None:
        # As a route search names it: read as opposite where it is parsed.
        assert RouteLanePose(side="offside").side == "opposite"
        assert RouteCrossingPose(approach="kerb", side="offside").side == "opposite"
        stop = parse_route_search(
            {**_turn("any"), "ego_stops": [{"side": "offside"}]}
        ).ego_stops[0]
        assert stop.side == "opposite"
