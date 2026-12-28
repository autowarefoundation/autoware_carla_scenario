"""A road user passing the ego on its kerb side rides where the map has room.

A cyclist overtaking the ego from behind on the kerb side keeps a clearance
from it, box to box (the left hook at a junction, a bus at its stop).  The
route search's ``kerb_pass`` skips a match whose drivable room on the kerb
side of the ego's lane -- the lane, and a road shoulder or bicycle lane
beside it -- is less than ``ego_width_m / 2 + clearance_m + width_m``, by an
expansion and by a run alike; a lane or crossing pose's ``offset=kerb_pass``
rides it in the middle of the room left.

The road here is two-way and right-hand: eastbound along y = -1.75 (x 0 to
100, two lanelets), westbound along y = +1.75, lanes 3.5 m wide; the kerb is
on the right.  ``shoulder`` puts a road shoulder 1.5 m wide beside the
eastbound lane, sharing its bound, in one lanelet.
"""

from __future__ import annotations

from typing import Any, Optional

import pytest
import yaml
from lanelet2.core import AttributeMap, Lanelet

from autoware_carla_scenario.authoring.models import RouteSearch, ScenarioDocument
from autoware_carla_scenario.authoring.parameters import resolve_route_dict
from autoware_carla_scenario.authoring.validator import validate_document
from autoware_carla_scenario.coordinate.poses import Lanelet2Pose
from autoware_carla_scenario.route.frame import RouteFrame, kerb_pass_fits
from autoware_carla_scenario.route.model import KerbPassSpec, parse_route_search
from autoware_carla_scenario.route.positions import kerb_room, resolve_route_pose
from autoware_carla_scenario.route.search import find_route_matches
from autoware_carla_scenario.sweeper.expand import find_placed_route_matches
from autoware_carla_scenario.trajectory.authoring import (
    format_route_vertices,
    parse_route_vertices,
    route_pose,
)
from autoware_carla_scenario.trajectory.gap import Box, settle_gap
from autoware_carla_scenario.trajectory.model import (
    RouteCrossingPose,
    RouteLanePose,
)

from . import _route_maps as rm

EAST1, EAST2 = 1, 2
WEST2, WEST1 = 11, 12
SHOULDER = 21
KERB1, KERB2 = 31, 32
LANE_HALF = 1.75
SHOULDER_W = 1.5
#: The specified bus, R23's clearance, and a crossbike at the most its
#: size range lets it be.
EGO_W, CLEARANCE, BIKE_W = 2.427, 1.0, 0.866
INNER = EGO_W / 2 + CLEARANCE


def _road(
    shoulder: Optional[str] = None,
    kerb_type: Optional[str] = None,
    shoulder_to: float = 100.0,
    kerb_lane: bool = False,
) -> tuple[Any, Any]:
    """The module docstring's road; *shoulder* the subtype of the lanelet
    beside the eastbound lane (none: no lanelet), from x = 0 to
    *shoulder_to*; *kerb_type* the type of the eastbound lane's right bound
    (``road_border``: a kerb between it and the shoulder).  *kerb_lane* adds
    a second eastbound lane, ``KERB1 KERB2`` along y = -5.25, on the kerb
    side of the first."""
    b = rm._Builder()
    if kerb_lane:
        for lid, xa, xb in ((KERB1, 0.0, 50.0), (KERB2, 50.0, 100.0)):
            b.lanelet(lid, rm._line((xa, -3 * LANE_HALF), (xb, -3 * LANE_HALF)))
    for lid, xa, xb in ((EAST1, 0.0, 50.0), (EAST2, 50.0, 100.0)):
        b.lanelet(lid, rm._line((xa, -LANE_HALF), (xb, -LANE_HALF)))
    for lid, xa, xb in ((WEST2, 100.0, 50.0), (WEST1, 50.0, 0.0)):
        b.lanelet(lid, rm._line((xa, LANE_HALF), (xb, LANE_HALF)))
    edge = -2 * LANE_HALF
    if kerb_type is not None:
        for lid in (EAST1, EAST2):
            bound = b.map.laneletLayer[lid].rightBound
            bound.attributes["type"] = kerb_type
    if shoulder is not None:
        left = rm._line((0.0, edge), (shoulder_to, edge))
        right = rm._line((0.0, edge - SHOULDER_W), (shoulder_to, edge - SHOULDER_W))
        # The lane's right bound is the shoulder's left, point for point.
        points = [b.point(x, y) for x, y in left]
        from lanelet2.core import LineString3d  # noqa: PLC0415

        b.map.add(
            Lanelet(
                SHOULDER,
                LineString3d(
                    next(b._next), points, AttributeMap({"type": "line_thin"})
                ),
                b.line(right, "solid"),
                AttributeMap(
                    {"type": "lanelet", "subtype": shoulder, "location": "urban"}
                ),
            )
        )
    return b.map, rm.routing_graph(b.map)


def _search(**route: Any) -> dict[str, Any]:
    return {
        "segments": [{"kind": "lane", "length": {"min": 90, "max": 100}}],
        **route,
    }


def _kerb(**more: Any) -> dict[str, Any]:
    return {
        "ego_width_m": EGO_W,
        "kerb_pass": {"width_m": BIKE_W, "clearance_m": CLEARANCE, **more},
    }


def _frame(
    road: tuple[Any, Any], raw: dict[str, Any], on: int = EAST1
) -> tuple[RouteFrame, Any]:
    spec = parse_route_search(raw)
    matches = [m for m in find_route_matches(spec, *road) if on in m.lanelet_ids]
    assert matches
    return RouteFrame(matches[0], *road, kerb_pass=spec.kerb_pass), spec


# ---------------------------------------------------------------------------
# The search's field
# ---------------------------------------------------------------------------


class TestTheField:
    def test_it_is_read(self) -> None:
        spec = parse_route_search(_search(**_kerb(to_anchor="end")))
        assert spec.kerb_pass == KerbPassSpec(
            width_m=BIKE_W,
            clearance_m=CLEARANCE,
            ego_width_m=EGO_W,
            to_anchor="end",
        )
        assert spec.kerb_pass.need_m == pytest.approx(INNER + BIKE_W)
        assert parse_route_search(_search()).kerb_pass is None

    def test_it_needs_the_ego_s_width(self) -> None:
        raw = _search(kerb_pass={"width_m": BIKE_W, "clearance_m": CLEARANCE})
        with pytest.raises(ValueError, match="kerb_pass needs ego_width_m"):
            parse_route_search(raw)

    @pytest.mark.parametrize(
        ("kerb_pass", "message"),
        [
            ({"clearance_m": 1.0}, "kerb_pass.width_m is required"),
            ({"width_m": 0.8}, "kerb_pass.clearance_m is required"),
            ({"width_m": 0, "clearance_m": 1.0}, "kerb_pass.width_m"),
            ({"width_m": 0.8, "clearance_m": -1.0}, "kerb_pass.clearance_m"),
            ({"width_m": True, "clearance_m": 1.0}, "kerb_pass.width_m"),
            ({"width_m": 0.8, "clearance_m": 1.0, "to_anchor": "x"}, "to_anchor"),
            ({"width_m": 0.8, "clearance_m": 1.0, "gap": 1}, "does not take"),
            ("wide", "must be a mapping"),
        ],
    )
    def test_a_bad_one_is_refused(self, kerb_pass: Any, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_search(_search(ego_width_m=EGO_W, kerb_pass=kerb_pass))

    def test_the_document_hands_it_to_the_search(self) -> None:
        raw = _search(**_kerb(to_anchor="junction:0:entry"))
        spec = parse_route_search(RouteSearch.model_validate(raw).to_sweep_dict())
        assert spec.kerb_pass is not None
        assert spec.kerb_pass.to_anchor == "junction:0:entry"
        assert spec.kerb_pass.from_anchor is None
        plain = RouteSearch.model_validate(_search()).to_sweep_dict()
        assert "kerb_pass" not in plain

    def test_its_numbers_may_be_expressions(self) -> None:
        raw = _search(
            ego_width_m=EGO_W,
            kerb_pass={"width_m": "${bike_w}", "clearance_m": "${gap}"},
        )
        RouteSearch.model_validate(raw)
        spec = parse_route_search(resolve_route_dict(raw, {"bike_w": 0.7, "gap": 1.5}))
        assert spec.kerb_pass is not None
        assert spec.kerb_pass.width_m == pytest.approx(0.7)
        assert spec.kerb_pass.clearance_m == pytest.approx(1.5)
        assert spec.kerb_pass.ego_offset_m == 0.0
        raw["kerb_pass"]["ego_offset_m"] = "${pull_in}"
        RouteSearch.model_validate(raw)
        resolved = resolve_route_dict(raw, {"bike_w": 0.7, "gap": 0.0, "pull_in": 1.0})
        spec = parse_route_search(resolved)
        assert spec.kerb_pass is not None
        assert spec.kerb_pass.ego_offset_m == pytest.approx(1.0)
        assert spec.kerb_pass.need_m == pytest.approx(1.0 + EGO_W / 2 + 0.7)

    def test_a_negative_ego_offset_is_refused(self) -> None:
        raw = _search(**_kerb(ego_offset_m=-0.5))
        with pytest.raises(ValueError, match="kerb_pass.ego_offset_m"):
            parse_route_search(raw)

    def test_the_offset_is_the_middle_of_the_free_room(self) -> None:
        spec = KerbPassSpec(width_m=BIKE_W, clearance_m=CLEARANCE, ego_width_m=EGO_W)
        least = INNER + BIKE_W / 2
        # At the least room the middle is the road user's half width out.
        assert spec.offset_m(spec.need_m) == pytest.approx(least)
        assert spec.offset_m(4.0) == pytest.approx((INNER + 4.0) / 2)
        # No nearer the ego than that: less room, or none the map bounds.
        assert spec.offset_m(2.0) == pytest.approx(least)
        assert spec.offset_m(None) == pytest.approx(least)

    def test_the_ego_s_offset_moves_the_room_out(self) -> None:
        spec = KerbPassSpec(
            width_m=BIKE_W, clearance_m=CLEARANCE, ego_width_m=EGO_W, ego_offset_m=1.0
        )
        assert spec.need_m == pytest.approx(1.0 + INNER + BIKE_W)
        assert spec.offset_m(None) == pytest.approx(1.0 + INNER + BIKE_W / 2)
        assert spec.offset_m(5.0) == pytest.approx((1.0 + INNER + 5.0) / 2)


# ---------------------------------------------------------------------------
# The room on the map
# ---------------------------------------------------------------------------


class TestTheRoom:
    def test_a_lane_alone_has_its_half_width(self) -> None:
        lanelet_map, graph = _road()
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()))
        lane = lanelet_map.laneletLayer[EAST1]
        assert kerb_room(frame.features, lane, 20.0) == pytest.approx(LANE_HALF)

    @pytest.mark.parametrize("subtype", ["road_shoulder", "bicycle_lane"])
    def test_a_shoulder_or_bicycle_lane_beside_it_adds_its_width(
        self, subtype: str
    ) -> None:
        lanelet_map, graph = _road(subtype)
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()))
        for lid in (EAST1, EAST2):
            lane = lanelet_map.laneletLayer[lid]
            assert kerb_room(frame.features, lane, 20.0) == pytest.approx(
                LANE_HALF + SHOULDER_W
            )

    def test_a_walkway_beside_it_does_not(self) -> None:
        lanelet_map, graph = _road("walkway")
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()))
        lane = lanelet_map.laneletLayer[EAST1]
        assert kerb_room(frame.features, lane, 20.0) == pytest.approx(LANE_HALF)

    def test_a_kerb_between_them_ends_it(self) -> None:
        lanelet_map, graph = _road("road_shoulder", kerb_type="road_border")
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()))
        lane = lanelet_map.laneletLayer[EAST1]
        assert kerb_room(frame.features, lane, 20.0) == pytest.approx(LANE_HALF)


# ---------------------------------------------------------------------------
# The matches
# ---------------------------------------------------------------------------


def _placed(road: tuple[Any, Any], raw: dict[str, Any]) -> Any:
    return find_placed_route_matches(parse_route_search(raw), *road)


class TestTheMatches:
    def test_a_road_with_room_keeps_its_match(self) -> None:
        road = _road("road_shoulder")
        frame, spec = _frame(road, _search(**_kerb()))
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        plain = _placed(road, _search(ego_width_m=EGO_W))
        kept = _placed(road, _search(**_kerb()))
        # The eastbound match is kept; the westbound lane has no shoulder.
        assert [p.match for p in kept.placed] == [
            p.match for p in plain.placed if EAST1 in p.match.lanelet_ids
        ]
        assert kept.skipped == plain.skipped + 1

    def test_one_without_skips_it(self) -> None:
        road = _road()
        frame, spec = _frame(road, _search(**_kerb()))
        with pytest.raises(ValueError, match="less than the kerb pass needs"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        plain = _placed(road, _search(ego_width_m=EGO_W))
        skipped = _placed(road, _search(**_kerb()))
        assert len(plain.placed) == 2
        assert skipped.placed == []
        assert skipped.skipped == plain.skipped + 2

    def test_a_narrower_road_user_fits_where_the_bus_s_bike_does_not(self) -> None:
        # 1.75 m of lane: 1.2135 + 0.3 + 0.2 fits.
        road = _road()
        raw = _search(ego_width_m=EGO_W, kerb_pass={"width_m": 0.2, "clearance_m": 0.3})
        frame, spec = _frame(road, raw)
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)

    def test_only_its_stretch_is_measured(self) -> None:
        # A shoulder on the first 50 m only: room up to route s 50, none
        # past it.
        road = _road("road_shoulder", shoulder_to=50.0)
        frame, spec = _frame(road, _search(**_kerb()))
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, 50.0)
        with pytest.raises(ValueError, match="at route s 5[0-9.]+ m|at route s [6-9]"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        # The anchors hold it: to the route's start only, or from its end.
        frame, spec = _frame(road, _search(**_kerb(to_anchor="start")))
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        frame, spec = _frame(road, _search(**_kerb(from_anchor="end")))
        with pytest.raises(ValueError, match="at route s 100.0 m"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        frame, spec = _frame(
            road, _search(**_kerb(from_anchor="end", to_anchor="start"))
        )
        with pytest.raises(ValueError, match="stretch is empty"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)

    def test_a_ds_moves_an_end_off_its_anchor(self) -> None:
        # The shoulder runs to x = 50: a stretch 10 to 45 m along has room,
        # one 10 to 60 m along has not.
        road = _road("road_shoulder", shoulder_to=50.0)
        around = _kerb(from_anchor="start", from_ds=10, to_anchor="start", to_ds=45)
        frame, spec = _frame(road, _search(**around))
        assert (spec.kerb_pass.from_ds, spec.kerb_pass.to_ds) == (10.0, 45.0)
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        past = _kerb(from_anchor="start", from_ds=10, to_anchor="end", to_ds=-40)
        frame, spec = _frame(road, _search(**past))
        with pytest.raises(ValueError, match="lanelet 2 has 1.75 m"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)

    @pytest.mark.parametrize("end", ["from", "to"])
    def test_a_ds_without_its_anchor_is_refused(self, end: str) -> None:
        with pytest.raises(ValueError, match=f"kerb_pass.{end}_ds needs"):
            parse_route_search(_search(**_kerb(**{f"{end}_ds": 5})))

    def test_a_ds_may_be_an_expression(self) -> None:
        raw = _search(**_kerb(from_anchor="start", from_ds="${stop_ds - 10}"))
        RouteSearch.model_validate(raw)
        spec = parse_route_search(resolve_route_dict(raw, {"stop_ds": 60}))
        assert spec.kerb_pass is not None
        assert spec.kerb_pass.from_ds == pytest.approx(50.0)


# ---------------------------------------------------------------------------
# The pose
# ---------------------------------------------------------------------------


class TestThePose:
    def test_it_parses_and_formats(self) -> None:
        text = (
            "lane ds=-5 offset=kerb_pass side=kerb\n"
            "crossing junction=0 approach=same distance=-10 turn=straight "
            "offset=kerb_pass side=kerb"
        )
        rows = parse_route_vertices(text)
        assert [row["offset"] for row in rows] == ["kerb_pass", "kerb_pass"]
        assert format_route_vertices(rows) == text
        assert route_pose(rows[0]) == RouteLanePose(
            ds=-5.0, offset="kerb_pass", side="kerb"
        )
        assert isinstance(route_pose(rows[1]), RouteCrossingPose)

    @pytest.mark.parametrize(
        ("text", "message"),
        [
            ("lane offset=kerb_pass", "write side=kerb"),
            ("lane offset=kerb_pass side=right", "write side=kerb"),
            ("lane offset=kerb_pass side=kerb d_lane=1", "d_lane must be 0"),
            ("crossing offset=kerb_pass side=kerb d_lane=-1", "d_lane must be 0"),
            ("lane offset=kerb side=kerb", "not a number"),
            ("opposite offset=kerb_pass side=kerb", "must be a number"),
        ],
    )
    def test_a_bad_one_is_refused(self, text: str, message: str) -> None:
        with pytest.raises(ValueError, match=message):
            parse_route_vertices(text)

    def test_it_rides_in_the_middle_of_the_room(self) -> None:
        road = _road("road_shoulder")
        frame, _spec = _frame(road, _search(**_kerb()))
        pose = RouteLanePose(ds=20.0, offset="kerb_pass", side="kerb", anchor="start")
        placed = resolve_route_pose(pose, frame)
        assert isinstance(placed, Lanelet2Pose)
        # The kerb is on the right: negative t.
        room = LANE_HALF + SHOULDER_W
        assert placed.t == pytest.approx(-(INNER + room) / 2)

    def test_an_ego_pulled_in_needs_more_room(self) -> None:
        # 3.25 m of room: the bus's 3.0795 m fits on the centreline, not
        # pulled in 0.5 m; the road user rides the middle past it.
        road = _road("road_shoulder")
        frame, spec = _frame(road, _search(**_kerb()))
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        frame, spec = _frame(road, _search(**_kerb(ego_offset_m=0.5)))
        with pytest.raises(ValueError, match="the ego's offset 0.500 m"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        pose = RouteLanePose(ds=20.0, offset="kerb_pass", side="kerb", anchor="start")
        placed = resolve_route_pose(pose, frame)
        assert isinstance(placed, Lanelet2Pose)
        least = 0.5 + INNER + BIKE_W / 2
        assert placed.t == pytest.approx(
            -max(least, (0.5 + INNER + LANE_HALF + SHOULDER_W) / 2)
        )

    def test_at_the_least_room_it_rides_its_half_width_out(self) -> None:
        road = _road()
        frame, _spec = _frame(road, _search(**_kerb()))
        pose = RouteLanePose(ds=20.0, offset="kerb_pass", side="kerb", anchor="start")
        placed = resolve_route_pose(pose, frame)
        assert isinstance(placed, Lanelet2Pose)
        assert placed.t == pytest.approx(-(INNER + BIKE_W / 2))

    def test_a_crossing_pose_rides_so_on_its_path(self) -> None:
        lanelet_map = rm.crossroads()
        road = (lanelet_map, rm.routing_graph(lanelet_map))
        raw = {
            "segments": [
                {"kind": "lane", "length": {"max": 60}},
                {
                    "kind": "junction",
                    "turn": "right",
                    "paths": [{"approach": "same", "turn": "straight"}],
                },
                {"kind": "lane", "length": {"max": 50}},
            ],
            **_kerb(to_anchor="junction:0:entry"),
        }
        spec = parse_route_search(raw)
        # The ego turning right off the W road; its lane goes straight too.
        (match,) = [
            m
            for m in find_route_matches(spec, *road)
            if rm.J[("W", "S")] in m.lanelet_ids
        ]
        frame = RouteFrame(match, *road, kerb_pass=spec.kerb_pass)
        pose = RouteCrossingPose(
            junction=0,
            approach="same",
            turn="straight",
            distance=-10.0,
            offset="kerb_pass",
            side="kerb",
        )
        placed = resolve_route_pose(pose, frame)
        assert isinstance(placed, Lanelet2Pose)
        assert placed.lanelet_id == rm.W_IN2
        assert placed.t == pytest.approx(-(INNER + BIKE_W / 2))

    def test_it_takes_a_gap_too(self) -> None:
        # A cyclist 3 m behind the bus's box, riding the kerb-side room:
        # the gap settles the ds, the offset stays kerb_pass.
        text = "lane ds=20 offset=kerb_pass side=kerb anchor=start gap=-3"
        (row,) = parse_route_vertices(text)
        assert format_route_vertices([row]) == text
        pose = route_pose(row)
        assert pose == RouteLanePose(
            ds=20.0, offset="kerb_pass", side="kerb", anchor="start", gap=-3.0
        )
        bus, bike = Box(5.275, EGO_W / 2), Box(0.9, BIKE_W / 2)
        assert isinstance(pose, RouteLanePose)
        settled = settle_gap(pose, bike, bus)
        assert isinstance(settled, RouteLanePose)
        assert settled.gap is None
        assert settled.offset == "kerb_pass" and settled.side == "kerb"
        assert settled.ds == pytest.approx(20.0 - 3.0 - 5.275 - 0.9)
        road = _road("road_shoulder")
        frame, _spec = _frame(road, _search(**_kerb()))
        with pytest.raises(ValueError, match="gap"):
            resolve_route_pose(pose, frame)
        placed = resolve_route_pose(settled, frame)
        assert isinstance(placed, Lanelet2Pose)
        assert placed.t == pytest.approx(-(INNER + LANE_HALF + SHOULDER_W) / 2)
        unset = resolve_route_pose(RouteLanePose(ds=settled.ds, anchor="start"), frame)
        assert isinstance(unset, Lanelet2Pose)
        assert (placed.lanelet_id, placed.s) == pytest.approx(
            (unset.lanelet_id, unset.s)
        )

    def test_without_the_route_s_kerb_pass_it_is_refused(self) -> None:
        road = _road("road_shoulder")
        frame, _spec = _frame(road, _search(ego_width_m=EGO_W))
        pose = RouteLanePose(ds=20.0, offset="kerb_pass", side="kerb", anchor="start")
        with pytest.raises(ValueError, match="has none"):
            resolve_route_pose(pose, frame)


# ---------------------------------------------------------------------------
# The validator
# ---------------------------------------------------------------------------

_DOCUMENT = """
version: 1
id: kerb_pass
map: {name: Town01}
entities:
  - {id: ego, kind: ego}
  - {id: bike, kind: bicycle}
route:
  segments:
    - {kind: lane, length: {min: 60, max: 100}}
    - {kind: junction, turn: kerb}
    - {kind: lane, length: {max: 40}}
actions:
  - id: bike_passes
    type: routing
    actor: bike
    params:
      path_source: route
      time_domain: none
      route_vertices: |
        crossing junction=0 approach=same turn=straight distance=-30 offset=kerb_pass side=kerb
        crossing junction=0 approach=same turn=straight distance=5 offset=kerb_pass side=kerb
assertions:
  fail:
    - type: timeout
      params: {timeout_seconds: 60}
"""


def _issues(route: dict[str, Any]) -> list[str]:
    raw = yaml.safe_load(_DOCUMENT)
    raw["route"].update(route)
    report = validate_document(ScenarioDocument.model_validate(raw))
    return [f"{i.path}: {i.message}" for i in report.errors]


class TestTheValidator:
    def test_a_route_with_a_kerb_pass_takes_the_pose(self) -> None:
        issues = _issues(_kerb(to_anchor="junction:0:entry"))
        assert not [i for i in issues if "kerb" in i.lower()], issues

    def test_a_pose_without_it_is_an_error(self) -> None:
        issues = _issues({"ego_width_m": EGO_W})
        assert any(
            "route_vertices" in i and "has no kerb_pass" in i for i in issues
        ), issues

    def test_a_kerb_pass_without_the_ego_s_width_is_an_error(self) -> None:
        issues = _issues({"kerb_pass": {"width_m": BIKE_W, "clearance_m": CLEARANCE}})
        assert any("kerb_pass needs ego_width_m" in i for i in issues), issues

    def test_a_lane_pose_with_a_gap_takes_it(self) -> None:
        raw = yaml.safe_load(_DOCUMENT)
        raw["route"].update(_kerb(to_anchor="junction:0:entry"))
        (action,) = raw["actions"]
        action["params"]["route_vertices"] = (
            "lane anchor=junction:0:entry ds=-30 gap=-3 offset=kerb_pass side=kerb\n"
            + action["params"]["route_vertices"]
        )
        report = validate_document(ScenarioDocument.model_validate(raw))
        issues = [f"{i.path}: {i.message}" for i in report.errors]
        assert not [i for i in issues if "route_vertices" in i], issues

    def test_its_anchors_must_be_in_the_pattern(self) -> None:
        issues = _issues(_kerb(to_anchor="junction:3:entry"))
        assert any(i.startswith("route.kerb_pass.to_anchor") for i in issues), issues


# ---------------------------------------------------------------------------
# The opposite side
# ---------------------------------------------------------------------------


class TestTheOppositeSide:
    def test_it_is_read(self) -> None:
        spec = parse_route_search(_search(**_kerb(side="offside")))
        assert spec.kerb_pass is not None
        assert spec.kerb_pass.side == "opposite"
        plain = parse_route_search(_search(**_kerb())).kerb_pass
        assert plain is not None
        assert plain.side == "kerb"
        with pytest.raises(ValueError, match="kerb_pass.side"):
            parse_route_search(_search(**_kerb(side="left")))
        model = RouteSearch.model_validate(_search(**_kerb(side="offside")))
        assert model.kerb_pass is not None
        assert model.kerb_pass.side == "opposite"

    def test_a_lane_of_the_ego_s_way_beside_it_counts(self) -> None:
        lanelet_map, graph = _road(kerb_lane=True)
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()), on=KERB1)
        lane = lanelet_map.laneletLayer[KERB1]
        assert kerb_room(frame.features, lane, 20.0, "opposite") == pytest.approx(
            3 * LANE_HALF
        )
        # Its kerb side has nothing beyond its own half.
        assert kerb_room(frame.features, lane, 20.0) == pytest.approx(LANE_HALF)

    def test_an_oncoming_lane_does_not(self) -> None:
        lanelet_map, graph = _road(kerb_lane=True)
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()))
        lane = lanelet_map.laneletLayer[EAST1]
        assert kerb_room(frame.features, lane, 20.0, "opposite") == pytest.approx(
            LANE_HALF
        )

    def test_a_shoulder_on_that_side_does_not(self) -> None:
        # The lanelet on the kerb lane's offside drawn as a shoulder.
        lanelet_map, graph = _road(kerb_lane=True)
        frame, _spec = _frame((lanelet_map, graph), _search(**_kerb()), on=KERB1)
        lanelet_map.laneletLayer[EAST1].attributes["subtype"] = "road_shoulder"
        lane = lanelet_map.laneletLayer[KERB1]
        assert kerb_room(frame.features, lane, 20.0, "opposite") == pytest.approx(
            LANE_HALF
        )

    def test_the_check_and_the_pose_use_it(self) -> None:
        road = _road(kerb_lane=True)
        raw = _search(**_kerb(side="opposite"))
        frame, spec = _frame(road, raw, on=KERB1)
        kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)
        pose = RouteLanePose(
            ds=20.0, offset="kerb_pass", side="opposite", anchor="start"
        )
        placed = resolve_route_pose(pose, frame)
        assert isinstance(placed, Lanelet2Pose)
        # The opposite side is the left: positive t.
        assert placed.t == pytest.approx((INNER + 3 * LANE_HALF) / 2)
        with pytest.raises(ValueError, match="passes on the opposite side"):
            resolve_route_pose(
                RouteLanePose(ds=20.0, offset="kerb_pass", side="kerb", anchor="start"),
                frame,
            )
        frame, spec = _frame(road, raw)
        with pytest.raises(ValueError, match="room on its opposite side"):
            kerb_pass_fits(frame, spec.kerb_pass, 0.0, frame.length)

    def test_the_validator_wants_the_pose_on_the_pass_s_side(self) -> None:
        issues = _issues(_kerb(to_anchor="junction:0:entry", side="opposite"))
        assert any("passes on the opposite side" in i for i in issues), issues
