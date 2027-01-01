"""Trajectory vertices given relative to an entity, in lane coordinates.

A :class:`RelativeLanePose` is OpenSCENARIO's ``RelativeLanePosition``: so many
metres along the reference entity's lane, so many lanes across, so far from the
centreline.  These tests work on a small synthetic Lanelet2 map --

* two lanes of three 10 m lanelets each, running East: the right lane
  ``R0 R1 R2`` (centreline y = 0) and the left lane ``L0 L1 L2`` (y = 3.5),
  lane-changeable between them except alongside ``R0``, where the line is solid;
* a branch ``B`` that leaves ``R1``'s end bending 45 degrees to the right, with
  a lower id than ``R2`` so that choosing by id alone would take it --

first the arithmetic, then whole trajectories placed in CARLA coordinates, then
the action following one against the simulated vehicle of
``test_routing_trajectory_action``.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# autoware_lanelet2_extension_python must be imported before lanelet2.
import autoware_lanelet2_extension_python.projection  # noqa: F401
import lanelet2.core
import lanelet2.geometry
import lanelet2.routing
import lanelet2.traffic_rules

from autoware_carla_scenario import (
    CarlaWorldPose,
    ElapsedTimeCondition,
    Lanelet2Pose,
    RelativeLanePose,
    Trajectory,
    TrajectoryTiming,
    TrajectoryVertex,
)
from autoware_carla_scenario.coordinate.map_manager import MapManager
from autoware_carla_scenario.coordinate.stacked import height_at
from autoware_carla_scenario.entity.registry import register_entity, unregister_entity
from autoware_carla_scenario.entity_role import EntityRole
from autoware_carla_scenario.coordinate.transform import (
    _heading_at_s,
    _interpolate_at_s,
)
from autoware_carla_scenario.trajectory.relative_lane import (
    _end_heading,
    _heading_at,
    _length,
    _point_at,
    _straightest,
    advance_along_lane,
    reference_lane_pose,
    relative_lane_pose,
    shift_lanes,
)
from autoware_carla_scenario.trajectory.resolve import resolve_trajectory

from .test_routing_trajectory_action import _Actor, _Entity, _run, _World, _route
from .test_routing_trajectory_action import _at as _time

B, R0, R1, R2, L0, L1, L2 = 100, 101, 102, 103, 111, 112, 113

_LANE = {"type": "lanelet", "subtype": "road", "location": "urban", "one_way": "yes"}


def _map() -> Any:
    """The two lanes and the branch described in the module docstring."""
    from lanelet2.core import AttributeMap, Lanelet, LaneletMap, LineString3d, Point3d

    next_id = iter(range(1000, 100000))

    def points(coords: list[tuple[float, float]]) -> list[Any]:
        return [Point3d(next(next_id), x, y, 0.0) for x, y in coords]

    # The three lines that bound the two lanes, as shared points every 10 m.
    lines = {y: points([(10.0 * i, y) for i in range(4)]) for y in (-1.75, 1.75, 5.25)}

    def bound(y: float, i: int, subtype: str = "dashed") -> Any:
        return LineString3d(
            next(next_id),
            lines[y][i : i + 2],
            AttributeMap({"type": "line_thin", "subtype": subtype}),
        )

    lanelet_map = LaneletMap()
    middle = [bound(1.75, i, "solid" if i == 0 else "dashed") for i in range(3)]
    for i, (right_id, left_id) in enumerate(zip((R0, R1, R2), (L0, L1, L2))):
        lanelet_map.add(
            Lanelet(right_id, middle[i], bound(-1.75, i), AttributeMap(_LANE))
        )
        lanelet_map.add(
            Lanelet(left_id, bound(5.25, i), middle[i], AttributeMap(_LANE))
        )

    # The branch: from R1's end, 10 m at 45 degrees to the right.
    step = 10.0 / math.sqrt(2.0)
    start_left, start_right = lines[1.75][2], lines[-1.75][2]
    branch_left = LineString3d(
        next(next_id),
        [start_left, *points([(20.0 + step, 1.75 - step)])],
    )
    branch_right = LineString3d(
        next(next_id),
        [start_right, *points([(20.0 + step, -1.75 - step)])],
    )
    lanelet_map.add(Lanelet(B, branch_left, branch_right, AttributeMap(_LANE)))
    return lanelet_map


def _graph(lanelet_map: Any) -> Any:
    rules = lanelet2.traffic_rules.create(
        lanelet2.traffic_rules.Locations.Germany,
        lanelet2.traffic_rules.Participants.Vehicle,
    )
    return lanelet2.routing.RoutingGraph(lanelet_map, rules)


@pytest.fixture(scope="module")
def road() -> tuple[Any, Any]:
    lanelet_map = _map()
    return lanelet_map, _graph(lanelet_map)


@pytest.fixture
def loaded(road: tuple[Any, Any]) -> Iterator[None]:
    """The synthetic map as the loaded one, Lanelet2 and CARLA frames aligned."""
    saved = MapManager._instance
    MapManager.reset()
    manager = MapManager.get_instance()
    manager._lanelet_map, manager._routing_graph = road
    manager._mgrs_offset = (0.0, 0.0)
    manager._z_offset = 0.0
    yield
    MapManager._instance = saved


# ---------------------------------------------------------------------------
# The pose itself
# ---------------------------------------------------------------------------


class TestThePose:
    def test_defaults_are_where_the_entity_itself_is(self) -> None:
        pose = RelativeLanePose()
        assert (pose.ds, pose.offset, pose.d_lane) == (0.0, 0.0, 0)
        assert pose.yaw is None and pose.entity_ref is None

    def test_an_entity_role_is_stored_as_its_role_name(self) -> None:
        # One type whatever it was built with (docs/typecheck.md); the
        # constructor still takes an EntityRole.
        pose = RelativeLanePose(5.0, entity_ref=EntityRole("npc1"))
        assert pose.entity_ref == "npc1" and type(pose.entity_ref) is str
        assert pose == RelativeLanePose(5.0, entity_ref="npc1")
        assert hash(pose) == hash(RelativeLanePose(5.0, entity_ref="npc1"))
        assert dataclasses.replace(pose, ds=1.0).entity_ref == "npc1"
        assert RelativeLanePose(entity_ref="lead").entity_ref == "lead"

    def test_ds_and_offset_are_finite(self) -> None:
        with pytest.raises(ValueError, match=r"RelativeLanePose\.ds must be finite"):
            RelativeLanePose(math.inf)
        with pytest.raises(ValueError, match=r"RelativeLanePose\.offset"):
            RelativeLanePose(0.0, math.nan)

    def test_d_lane_is_a_whole_number(self) -> None:
        assert RelativeLanePose(d_lane=2.0).d_lane == 2  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="d_lane"):
            RelativeLanePose(d_lane=1.5)  # type: ignore[arg-type]

    def test_a_numpy_bool_or_array_is_no_d_lane(self) -> None:
        """int() takes numpy's bool_, and the numpy on Python 3.10 an array
        of one element (#1906)."""
        import numpy as np

        for value in (np.True_, np.array([1]), np.array([[1.0]])):
            with pytest.raises(ValueError, match=r"d_lane must be a whole number"):
                RelativeLanePose(d_lane=value)  # type: ignore[arg-type]
        assert RelativeLanePose(d_lane=np.int64(-1)).d_lane == -1  # type: ignore[arg-type]

    @pytest.mark.parametrize("value", [math.inf, math.nan, None, "2.5", "2"])
    def test_a_value_int_refuses_is_no_d_lane_either(self, value: object) -> None:
        """int() of inf, nan, None or "2.5" raises its own OverflowError,
        TypeError or ValueError; the pose names the field instead (#2151),
        as seed.check_whole_number does (#2261)."""
        with pytest.raises(
            ValueError,
            match=r"RelativeLanePose\.d_lane must be (a whole number|finite)",
        ):
            RelativeLanePose(d_lane=value)  # type: ignore[arg-type]

    def test_a_trajectory_with_one_is_relative(self) -> None:
        mixed = Trajectory(
            "mixed",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0)),
                TrajectoryVertex(RelativeLanePose(10.0)),
            ],
        )
        assert mixed.is_relative
        absolute = Trajectory(
            "absolute",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0)),
                TrajectoryVertex(CarlaWorldPose(1.0, 0.0, 0.0)),
            ],
        )
        assert not absolute.is_relative


# ---------------------------------------------------------------------------
# The arithmetic, on the map frame
# ---------------------------------------------------------------------------


class TestWhereTheReferenceIs:
    def test_a_point_on_a_lane(self, road: tuple[Any, Any]) -> None:
        pose = reference_lane_pose(road[0], 15.0, 0.5, 0.0)
        assert pose.lanelet_id == R1
        assert pose.s == pytest.approx(5.0)
        assert pose.t == pytest.approx(0.5)

    def test_where_lanelets_overlap_the_heading_chooses(
        self, road: tuple[Any, Any]
    ) -> None:
        # Just past the fork, inside both R2 and the branch.
        assert reference_lane_pose(road[0], 20.5, -0.2, 0.0).lanelet_id == R2
        assert reference_lane_pose(road[0], 20.5, -0.2, -math.pi / 4).lanelet_id == B


class TestTheHeadingAtAVertex:
    """A vertex belongs to the segment that starts there, as in
    coordinate.transform (#2329)."""

    _BEND = [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0)]

    def test_an_interior_vertex_takes_the_leaving_segment(self) -> None:
        assert _heading_at(self._BEND, 1.0) == pytest.approx(math.pi / 2)
        assert _heading_at(self._BEND, 0.999) == pytest.approx(0.0)

    def test_it_agrees_with_the_transform_helpers(self) -> None:
        import numpy as np

        line = np.array(self._BEND)
        arc = np.array([0.0, 1.0, 2.0])
        points = [(x, y, 0.0) for x, y in self._BEND]
        for s in (0.0, 0.5, 1.0, 1.5, 2.0, 3.0):
            assert _heading_at(self._BEND, s) == pytest.approx(
                _heading_at_s(line, arc, s)
            )
            assert _heading_at(self._BEND, s) == pytest.approx(
                _interpolate_at_s(points, s)[3]
            )

    def test_an_s_an_ulp_short_of_the_vertex_is_at_the_vertex(self) -> None:
        """Lanelet2 sums the segments in its own order: the s it snaps a wedge
        point to can fall an ulp short of the vertex (#2329)."""
        assert _heading_at(self._BEND, math.nextafter(1.0, 0.0)) == pytest.approx(
            math.pi / 2
        )
        # Asking a little before the vertex still reads the arriving segment.
        assert _heading_at(self._BEND, 1.0 - 1e-6) == pytest.approx(0.0)

    def test_the_end_and_beyond_take_the_last_segment(self) -> None:
        assert _heading_at(self._BEND, 2.0) == pytest.approx(math.pi / 2)
        assert _heading_at(self._BEND, 5.0) == pytest.approx(math.pi / 2)

    def test_zero_length_segments_are_skipped(self) -> None:
        doubled = [(0.0, 0.0), (1.0, 0.0), (1.0, 0.0), (1.0, 1.0), (1.0, 1.0)]
        assert _heading_at(doubled, 0.5) == pytest.approx(0.0)
        assert _heading_at(doubled, 1.0) == pytest.approx(math.pi / 2)
        assert _heading_at(doubled, 2.0) == pytest.approx(math.pi / 2)

    def test_the_reference_pose_is_measured_as_the_transform_reads_it(
        self,
    ) -> None:
        """A point in the wedge outside a convex bend projects onto the vertex;
        its heading is measured against the segment to_carla_world reads
        there, not the one arriving."""
        from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d, getId

        def bound(coords: list[tuple[float, float]]) -> Any:
            return LineString3d(
                getId(), [Point3d(getId(), x, y, 0.0) for x, y in coords]
            )

        # Centreline (0, 0) -> (10, 0) -> (10, 10).
        bend = Lanelet(
            getId(),
            bound([(0.0, 1.0), (9.0, 1.0), (9.0, 10.0)]),
            bound([(0.0, -1.0), (11.0, -1.0), (11.0, 10.0)]),
            AttributeMap(_LANE),
        )
        lanelet_map = lanelet2.core.LaneletMap()
        lanelet_map.add(bend)
        pose = reference_lane_pose(lanelet_map, 10.5, -0.5, math.pi / 2)
        assert pose.s == pytest.approx(10.0)
        centre = [(float(p.x), float(p.y), float(p.z)) for p in bend.centerline]
        along = _interpolate_at_s(centre, pose.s)[3]
        assert along == pytest.approx(math.pi / 2)
        assert pose.heading == pytest.approx(0.0)


def _lanelet_along(coords: list[tuple[float, float]]) -> Any:
    """A lanelet whose centreline runs through *coords* (each bound 1 m to
    either side in y, so the centreline keeps every point, repeats too)."""
    from lanelet2.core import AttributeMap, Lanelet, LineString3d, Point3d, getId

    def bound(dy: float) -> Any:
        return LineString3d(
            getId(), [Point3d(getId(), x - dy, y, 0.0) for x, y in coords]
        )

    return Lanelet(getId(), bound(1.0), bound(-1.0), AttributeMap(_LANE))


class TestTheHeadingAtTheEnd:
    """A centreline ending on a repeated point ends facing its last real
    segment, not East (#2367)."""

    def test_a_repeated_end_point_is_skipped(self) -> None:
        lanelet = _lanelet_along([(0.0, 0.0), (0.0, 10.0), (0.0, 10.0)])
        assert [(float(p.x), float(p.y)) for p in lanelet.centerline][-2:] == [
            (0.0, 10.0),
            (0.0, 10.0),
        ]
        assert _end_heading(lanelet) == pytest.approx(math.pi / 2)

    def test_the_straight_predecessor_is_preferred(self) -> None:
        straight = _lanelet_along([(0.0, 0.0), (0.0, 10.0), (0.0, 10.0)])
        slanted = _lanelet_along([(-10.0, 0.0), (0.0, 10.0)])
        assert _end_heading(slanted) == pytest.approx(math.pi / 4)
        assert _straightest([slanted, straight], math.pi / 2, ahead=False) is straight

    def test_a_lane_walk_runs_on_along_the_last_real_segment(self) -> None:
        """adversity's lane walk carries on past the end along the end's
        heading, which a repeated end point does not turn East."""
        from autoware_carla_scenario.adversity.command import _LaneWalk
        from autoware_carla_scenario.route.geometry import MapFeatures

        lanelet = _lanelet_along([(0.0, 0.0), (0.0, 10.0), (0.0, 10.0)])
        lanelet_map = lanelet2.core.LaneletMap()
        lanelet_map.add(lanelet)
        rules = lanelet2.traffic_rules.create(
            lanelet2.traffic_rules.Locations.Germany,
            lanelet2.traffic_rules.Participants.Vehicle,
        )
        graph = lanelet2.routing.RoutingGraph(lanelet_map, rules)
        features = MapFeatures(lanelet_map, graph)
        walk = _LaneWalk(features, lanelet_map.laneletLayer[lanelet.id], 0.0)
        assert walk.at(15.0) == pytest.approx((0.0, 15.0, math.pi / 2))


def _stacked_lanelet(z0: float, z1: float, dy_end: float) -> Any:
    """A 100 m lanelet East from x = 0, rising from *z0* to *z1*, its end
    *dy_end* north of its start."""
    from lanelet2.core import Lanelet, LineString3d, Point3d, getId

    def bound(y: float) -> Any:
        return LineString3d(
            getId(),
            [Point3d(getId(), 0.0, y, z0), Point3d(getId(), 100.0, y + dy_end, z1)],
        )

    return Lanelet(
        getId(), bound(1.75), bound(-1.75), lanelet2.core.AttributeMap(_LANE)
    )


class TestStackedLanelets:
    """A deck over a nearly parallel road: elevation picks the level, heading
    only chooses among lanelets on it (#2221)."""

    def test_a_pose_on_the_deck_is_on_the_deck(self) -> None:
        lanelet_map = lanelet2.core.LaneletMap()
        ground = _stacked_lanelet(0.0, 0.0, 0.0)  # heading 0
        deck = _stacked_lanelet(10.0, 10.0, 0.5)  # heading about 0.005 rad
        lanelet_map.add(ground)
        lanelet_map.add(deck)
        # Heading 0.002 is nearer the ground road's direction than the deck's.
        on_deck = reference_lane_pose(lanelet_map, 50.0, 0.2, 0.002, z=10.0)
        assert on_deck.lanelet_id == deck.id
        on_ground = reference_lane_pose(lanelet_map, 50.0, 0.2, 0.004, z=0.0)
        assert on_ground.lanelet_id == ground.id
        # Without an elevation, heading alone decides.
        assert reference_lane_pose(lanelet_map, 50.0, 0.2, 0.004).lanelet_id == deck.id

    def test_the_height_is_read_where_the_pose_is_not_averaged(self) -> None:
        lanelet_map = lanelet2.core.LaneletMap()
        # A ramp from 0 to 16 m (mean 8 m) and a deck level at 8 m: at x = 10
        # the ramp is 1.6 m high, so a pose at z = 1.6 is on the ramp even
        # though its heading matches the deck's exactly.
        ramp = _stacked_lanelet(0.0, 16.0, 0.5)
        deck = _stacked_lanelet(8.0, 8.0, 0.0)
        lanelet_map.add(ramp)
        lanelet_map.add(deck)
        pose = reference_lane_pose(lanelet_map, 10.0, 0.0, 0.0, z=1.6)
        assert pose.lanelet_id == ramp.id


class TestAlongTheLane:
    def test_within_one_lanelet(self, road: tuple[Any, Any]) -> None:
        assert advance_along_lane(*road, R0, 2.0, 5.0) == (R0, pytest.approx(7.0))

    def test_into_the_lanelet_that_follows(self, road: tuple[Any, Any]) -> None:
        assert advance_along_lane(*road, L0, 5.0, 12.0) == (L1, pytest.approx(7.0))
        assert advance_along_lane(*road, L0, 5.0, 22.0) == (L2, pytest.approx(7.0))

    def test_at_a_fork_the_straightest_is_taken(self, road: tuple[Any, Any]) -> None:
        # B has the lower id; R2 goes straight on.
        assert advance_along_lane(*road, R1, 5.0, 10.0) == (R2, pytest.approx(5.0))

    def test_at_branch_chooses_instead_ahead_and_behind(
        self, road: tuple[Any, Any]
    ) -> None:
        """The ssv2 importer's rule (#4526): the caller's choice of the
        lanelets following, or preceding, in the routing graph's order."""
        asked: list[list[int]] = []

        def branch(options: Any) -> Any:
            asked.append(sorted(int(o.id) for o in options))
            return min(options, key=lambda o: int(o.id)) if options else None

        assert advance_along_lane(*road, R1, 5.0, 10.0, at_branch=branch) == (
            B,
            pytest.approx(5.0),
        )
        assert asked == [sorted([B, R2])]
        asked.clear()
        assert advance_along_lane(*road, R1, 2.0, -5.0, at_branch=branch) == (
            R0,
            pytest.approx(7.0),
        )
        assert asked == [[R0]]

    def test_a_negative_ds_goes_back(self, road: tuple[Any, Any]) -> None:
        assert advance_along_lane(*road, R1, 2.0, -5.0) == (R0, pytest.approx(7.0))
        assert advance_along_lane(*road, R2, 1.0, -21.0) == (R0, pytest.approx(0.0))

    def test_off_the_end_of_the_map(self, road: tuple[Any, Any]) -> None:
        with pytest.raises(ValueError, match=f"past the end of lanelet {L2}"):
            advance_along_lane(*road, L0, 0.0, 31.0)
        with pytest.raises(ValueError, match=f"before the start of lanelet {R0}"):
            advance_along_lane(*road, R1, 2.0, -13.0)


_DATA = Path(__file__).resolve().parents[3] / "data"


@pytest.fixture(scope="module")
def nishishinjuku() -> tuple[Any, Any]:
    from autoware_carla_scenario.sweeper.constraints import create_routing_graph
    from autoware_carla_scenario.sweeper.map_loader import load_lanelet2_map

    lanelet_map = load_lanelet2_map(
        _DATA / "nishishinjuku.osm", _DATA / "nishishinjuku_carla.xodr"
    )
    return lanelet_map, create_routing_graph(lanelet_map)


def _turns(road: tuple[Any, Any], lanelet_id: int) -> dict[int, str]:
    """The predecessors of *lanelet_id*, by id: the ``turn_direction`` of each."""
    lanelet_map, graph = road
    return {
        int(p.id): str(p.attributes["turn_direction"])
        for p in graph.previous(lanelet_map.laneletLayer[lanelet_id])
    }


#: A lanelet of the fixture map that runs over another, about 7 m above it,
#: and the lanelet beneath it (test_coordinate.py's ``TestOnLaneletStacked``).
_DECK, _BENEATH = 132, 552


def _deck_edge(lanelet_map: Any, t: float) -> tuple[float, float, float, float]:
    """``(x, y, z, heading)`` halfway along the deck, *t* m left of its
    centreline (just past its left bound for ``t`` of 1.5 m or more), at its
    surface's height and facing along it."""
    deck = lanelet_map.laneletLayer[_DECK]
    points = [(float(p.x), float(p.y), float(p.z)) for p in deck.centerline]
    plan = [(px, py) for px, py, _pz in points]
    s = _length(deck) / 2
    cx, cy = _point_at(plan, s)
    heading = _heading_at(plan, s)
    x, y = cx - t * math.sin(heading), cy + t * math.cos(heading)
    return x, y, height_at(points, s), heading


class TestTheLaneletsWeighedAreThoseToLanelet2Weighs:
    """reference_lane_pose gathers the lanelets it chooses among as
    to_lanelet2 does (#4124): height before plan distance at a deck's edge
    (#2678), and every lanelet as near where more than eight are (#2909)."""

    @pytest.mark.parametrize("t", [1.5, 1.6, 1.7, 1.8])
    def test_an_entity_just_past_a_deck_s_bound_is_on_the_deck(
        self, nishishinjuku: tuple[Any, Any], t: float
    ) -> None:
        lanelet_map, graph = nishishinjuku
        x, y, z, heading = _deck_edge(lanelet_map, t)
        # In plan view the point is inside the road beneath, nearer than the
        # deck: by plan distance alone it is on the road 7 m below.
        found = lanelet2.geometry.findNearest(
            lanelet_map.laneletLayer, lanelet2.core.BasicPoint2d(x, y), 8
        )
        distance = {int(lanelet.id): float(d) for d, lanelet in found}
        assert distance[_BENEATH] < distance[_DECK]
        assert reference_lane_pose(lanelet_map, x, y, heading).lanelet_id != _DECK
        reference = reference_lane_pose(lanelet_map, x, y, heading, z)
        assert reference.lanelet_id == _DECK
        assert reference.t == pytest.approx(t, abs=1e-6)
        # A vertex 10 m ahead stays on the deck, not under the bridge.
        ahead = relative_lane_pose(
            lanelet_map, graph, reference, RelativeLanePose(ds=10.0)
        )
        lanelet = lanelet_map.laneletLayer[ahead.lanelet_id]
        points = [(float(p.x), float(p.y), float(p.z)) for p in lanelet.centerline]
        assert abs(height_at(points, ahead.s) - z) < 1.0

    def test_the_same_point_on_the_road_beneath_is_on_it(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, _graph = nishishinjuku
        x, y, z, heading = _deck_edge(lanelet_map, 1.7)
        beneath = lanelet_map.laneletLayer[_BENEATH]
        drop = z - min(float(p.z) for p in beneath.centerline)
        assert drop > 5.0
        pose = reference_lane_pose(lanelet_map, x, y, heading, z - drop)
        assert pose.lanelet_id == _BENEATH

    @pytest.mark.parametrize("z", [None, 0.0])
    def test_every_heading_of_a_large_junction_reads_its_own_lanelet(
        self, z: Any
    ) -> None:
        """Twelve lanelets crossing one point 30 degrees apart: more than the
        eight nearest, all at distance 0, so which eight come back is
        arbitrary (#2909)."""
        from lanelet2.core import Lanelet, LineString3d, Point3d, getId

        count = 12

        def side(heading: float, off: float) -> Any:
            return LineString3d(
                getId(),
                [
                    Point3d(
                        getId(),
                        s * math.cos(heading) - off * math.sin(heading),
                        s * math.sin(heading) + off * math.cos(heading),
                        0.0,
                    )
                    for s in (-20.0, 0.0, 20.0)
                ],
            )

        lanelet_map = lanelet2.core.LaneletMap()
        ids = []
        for k in range(count):
            heading = 2.0 * math.pi * k / count
            lanelet = Lanelet(getId(), side(heading, 1.75), side(heading, -1.75))
            lanelet_map.add(lanelet)
            ids.append(lanelet.id)
        read = [
            reference_lane_pose(
                lanelet_map, 0.3, 0.1, 2.0 * math.pi * k / count, z
            ).lanelet_id
            for k in range(count)
        ]
        assert read == ids


class TestBackAlongTheLaneThatLeadsIn:
    """Every lanelet of a junction ends aligned with the road it leads onto,
    so at a junction's exit the turns end as straight as the straight
    lanelet: a walk back takes the one that is no turn (#3400)."""

    @pytest.mark.parametrize(
        ("lanelet_id", "turns", "behind"),
        [
            (19, {394: "right", 395: "straight"}, 395),
            (46, {425: "right", 428: "straight"}, 428),
        ],
    )
    def test_straightest_previous_is_the_straight_lanelet(
        self,
        nishishinjuku: tuple[Any, Any],
        lanelet_id: int,
        turns: dict[int, str],
        behind: int,
    ) -> None:
        from autoware_carla_scenario.route.geometry import MapFeatures

        assert _turns(nishishinjuku, lanelet_id) == turns
        lanelet_map, graph = nishishinjuku
        features = MapFeatures(lanelet_map, graph)
        found = features.straightest_previous(lanelet_map.laneletLayer[lanelet_id])
        assert found is not None and int(found.id) == behind

    def test_a_path_s_reach_before_runs_back_along_the_road_not_a_turn(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """Back from junction lanelet 3002031 the road runs 3002159, 3002157,
        3002155; 3002155 is entered by 3002202 (a right turn of a junction)
        and by 3002210, the road straight behind it, which the walk takes on
        through 3002211, 3002209, 3002203 and 193 to the junction before.
        Through the turn it stopped at 241.4 m."""
        from autoware_carla_scenario.route.geometry import MapFeatures

        lanelet_map, graph = nishishinjuku
        features = MapFeatures(lanelet_map, graph)
        layer = lanelet_map.laneletLayer
        assert {int(p.id) for p in graph.previous(layer[3002155])} == {
            3002202,
            3002210,
        }
        assert str(layer[3002202].attributes["turn_direction"]) == "right"
        assert features.is_junction(layer[3002202])
        assert not features.is_junction(layer[3002210])
        before, after = features.path_reach(layer[3002031])
        assert before == pytest.approx(320.6, abs=0.1)
        assert after == pytest.approx(126.1, abs=0.1)

    def test_a_negative_ds_goes_back_through_the_straight_lanelet(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        """19 is entered by 394 (a right turn out of 2) and by 395 (straight
        on from 7, 22.15 m long): 1 m back is on 395, 1 m past it on 7."""
        lanelet_map, graph = nishishinjuku
        assert advance_along_lane(lanelet_map, graph, 19, 0.0, -1.0) == (
            395,
            pytest.approx(21.15, abs=0.01),
        )
        length = lanelet2.geometry.length2d(lanelet_map.laneletLayer[395])
        lanelet_id, _s = advance_along_lane(
            lanelet_map, graph, 19, 0.0, -(length + 1.0)
        )
        assert lanelet_id == 7


class TestAbreastWhereLanesAreCutElsewhere:
    """141 (98.78 m) and 142 (87.60 m) are routing-graph neighbours, but the
    two lanes are cut into lanelets at different places: 146 follows 142 and
    145 follows 141, 11 m further on.  A shift steps to the neighbour, then
    on along its lane to the lanelet abreast of the point (#3430); it was
    clamped onto the neighbour's end or start."""

    def test_past_the_neighbour_s_end_is_on_its_successor(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        layer = lanelet_map.laneletLayer
        assert int(graph.right(layer[141]).id) == 142
        assert [int(ll.id) for ll in graph.following(layer[142])] == [146]
        pose = relative_lane_pose(
            *nishishinjuku, Lanelet2Pose(141, 95.0), RelativeLanePose(d_lane=-1)
        )
        assert pose.lanelet_id == 146
        assert pose.s == pytest.approx(7.31, abs=0.01)

    def test_before_the_neighbour_s_start_is_on_its_predecessor(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_map, graph = nishishinjuku
        assert int(graph.left(lanelet_map.laneletLayer[146]).id) == 145
        assert shift_lanes(*nishishinjuku, 146, 2.0, 1) == (
            141,
            pytest.approx(89.67, abs=0.01),
        )

    def test_each_lane_of_a_shift_is_abreast(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        one = shift_lanes(*nishishinjuku, 141, 95.0, -1)
        assert one[0] == 146
        two = shift_lanes(*nishishinjuku, 141, 95.0, -2)
        assert two[0] == 147
        assert two == shift_lanes(*nishishinjuku, *one, -1)

    def test_a_neighbour_beside_the_point_is_kept(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        lanelet_id, _s = shift_lanes(*nishishinjuku, 141, 50.0, -1)
        assert lanelet_id == 142

    @pytest.mark.parametrize(
        ("lanelet_id", "at_end", "d_lane", "expected"),
        [(144, False, -1, 145), (82, True, 1, 81), (57, False, -2, 59)],
    )
    def test_a_point_at_a_seam_stays_on_the_neighbour(
        self,
        nishishinjuku: tuple[Any, Any],
        lanelet_id: int,
        at_end: bool,
        d_lane: int,
        expected: int,
    ) -> None:
        """At a lanelet's start or end, the neighbour's start or end is
        abreast, up to float noise: the walk must not move on to the lanelet
        before or after it, nor, two lanes over, lose the lane beyond."""
        lanelet_map, _graph = nishishinjuku
        s = _length(lanelet_map.laneletLayer[lanelet_id]) if at_end else 0.0
        found, _s = shift_lanes(*nishishinjuku, lanelet_id, s, d_lane)
        assert found == expected

    def test_two_lanes_from_a_seam_in_a_junction(
        self, nishishinjuku: tuple[Any, Any]
    ) -> None:
        assert shift_lanes(*nishishinjuku, 3002149, 0.0, 2)[0] == 3002147


class TestAcrossLanes:
    def test_one_lane_to_the_left_and_back(self, road: tuple[Any, Any]) -> None:
        assert shift_lanes(*road, R1, 4.0, 1) == (L1, pytest.approx(4.0))
        assert shift_lanes(*road, L1, 4.0, -1) == (R1, pytest.approx(4.0))

    def test_across_a_solid_line_too(self, road: tuple[Any, Any]) -> None:
        # Not lane-changeable, but still the next lane over.
        assert shift_lanes(*road, R0, 4.0, 1) == (L0, pytest.approx(4.0))

    def test_no_lane_there(self, road: tuple[Any, Any]) -> None:
        with pytest.raises(ValueError, match=f"lanelet {R1} has no lane to its right"):
            shift_lanes(*road, R1, 4.0, -1)
        with pytest.raises(
            ValueError, match=f"lanelet {L1} has no lane to its left .after 1 of 2"
        ):
            shift_lanes(*road, R1, 4.0, 2)


class TestAltogether:
    def test_ds_then_d_lane_then_offset(self, road: tuple[Any, Any]) -> None:
        reference = Lanelet2Pose(R0, 5.0, t=-0.4, heading=0.2)
        pose = relative_lane_pose(
            *road, reference, RelativeLanePose(ds=12.0, offset=0.5, d_lane=1, yaw=0.1)
        )
        # The reference's own offset and heading do not carry over.
        assert (pose.lanelet_id, pose.t, pose.heading) == (L1, 0.5, 0.1)
        assert pose.s == pytest.approx(7.0)

    def test_an_unstated_yaw_is_along_the_lane(self, road: tuple[Any, Any]) -> None:
        pose = relative_lane_pose(*road, Lanelet2Pose(R0, 5.0), RelativeLanePose(1.0))
        assert pose.heading == 0.0


# ---------------------------------------------------------------------------
# Whole trajectories, in CARLA coordinates
# ---------------------------------------------------------------------------


def _at(x: float, y: float, yaw: float = 0.0) -> Any:
    """A reference lookup that finds every entity at the CARLA pose given."""
    return lambda entity_ref: CarlaWorldPose(x, y, 0.0, yaw=yaw)


class TestResolution:
    def test_offset_left_is_north_which_is_carla_minus_y(self, loaded: None) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose(0.0, offset=1.0)),
                TrajectoryVertex(RelativeLanePose(5.0, offset=-1.0)),
            ],
        )
        resolved = resolve_trajectory(trajectory, reference=_at(2.0, 0.0))
        assert (resolved.xs[0], resolved.ys[0]) == (
            pytest.approx(2.0),
            pytest.approx(-1.0),
        )
        assert (resolved.xs[1], resolved.ys[1]) == (
            pytest.approx(7.0),
            pytest.approx(1.0),
        )

    def test_d_lane_left_is_carla_minus_y(self, loaded: None) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose()),
                TrajectoryVertex(RelativeLanePose(15.0, d_lane=1)),
            ],
        )
        resolved = resolve_trajectory(trajectory, reference=_at(2.0, 0.0))
        assert (resolved.xs[1], resolved.ys[1]) == (
            pytest.approx(17.0),
            pytest.approx(-3.5),
        )

    def test_a_stated_yaw_is_relative_to_the_lane(self, loaded: None) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose(yaw=math.radians(10.0))),
                TrajectoryVertex(RelativeLanePose(5.0)),
            ],
        )
        resolved = resolve_trajectory(trajectory, reference=_at(2.0, 0.0))
        # Ten degrees to the left is ten degrees anticlockwise: -10 in CARLA.
        assert resolved.yaws[0] == pytest.approx(-10.0)
        assert resolved.yaws[1] is None

    def test_mixed_with_absolute_vertices(self, loaded: None) -> None:
        trajectory = Trajectory(
            "mixed",
            [
                TrajectoryVertex(CarlaWorldPose(0.0, 0.0, 0.0), _time(0.0)),
                TrajectoryVertex(RelativeLanePose(10.0, d_lane=1), _time(1.0)),
                TrajectoryVertex(Lanelet2Pose(L2, 5.0), _time(2.0)),
            ],
        )
        resolved = resolve_trajectory(trajectory, reference=_at(5.0, 0.0))
        assert list(zip(resolved.xs, resolved.ys)) == [
            (0.0, 0.0),
            (pytest.approx(15.0), pytest.approx(-3.5)),
            (pytest.approx(25.0), pytest.approx(-3.5)),
        ]
        assert resolved.times == [0.0, 1.0, 2.0]

    def test_each_entity_ref_is_looked_up(self, loaded: None) -> None:
        asked: list[Any] = []

        def reference(entity_ref: Any) -> CarlaWorldPose:
            asked.append(entity_ref)
            x = 2.0 if entity_ref is None else 22.0
            return CarlaWorldPose(x, 0.0, 0.0)

        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose()),
                TrajectoryVertex(RelativeLanePose(1.0)),
                TrajectoryVertex(RelativeLanePose(entity_ref="ego")),
            ],
        )
        resolved = resolve_trajectory(trajectory, reference=reference)
        assert resolved.xs == [
            pytest.approx(2.0),
            pytest.approx(3.0),
            pytest.approx(22.0),
        ]
        # Once per reference entity, whatever the number of vertices.
        assert asked == [None, "ego"]

    def test_an_error_names_the_vertex(self, loaded: None) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose()),
                TrajectoryVertex(RelativeLanePose(d_lane=-1)),
            ],
        )
        with pytest.raises(ValueError, match="'t', vertex 1: d_lane=-1"):
            resolve_trajectory(trajectory, reference=_at(2.0, 0.0))

    def test_no_reference_no_relative_pose(self, loaded: None) -> None:
        trajectory = Trajectory(
            "t",
            [
                TrajectoryVertex(RelativeLanePose()),
                TrajectoryVertex(RelativeLanePose(1.0)),
            ],
        )
        with pytest.raises(ValueError, match="no reference pose"):
            resolve_trajectory(trajectory)


# ---------------------------------------------------------------------------
# The action
# ---------------------------------------------------------------------------


@pytest.fixture
def npc(loaded: None) -> Iterator[_Entity]:
    registered = _Entity(_Actor(x=5.0, y=0.0))
    register_entity("npc1", registered)
    yield registered
    unregister_entity("npc1")


def _overtake() -> Trajectory:
    """Pull out into the left lane over 10 m and drive on in it, at 10 m/s."""
    return Trajectory(
        "overtake",
        [
            TrajectoryVertex(RelativeLanePose(), _time(0.0)),
            TrajectoryVertex(RelativeLanePose(10.0, d_lane=1), _time(1.0)),
            TrajectoryVertex(RelativeLanePose(20.0, d_lane=1), _time(2.0)),
        ],
    )


class TestTheAction:
    def test_it_follows_a_path_placed_where_the_entity_started(
        self, npc: _Entity
    ) -> None:
        action = _route("npc1", _overtake(), TrajectoryTiming())
        _run(action, npc.actor, 2.5)
        assert action.finished
        assert (npc.actor.x, npc.actor.y) == (pytest.approx(25.0), pytest.approx(-3.5))

    def test_a_relative_vertex_can_hold_it(self, npc: _Entity) -> None:
        """A condition on a relative vertex holds the entity where it was placed."""
        # Its time replaced by the condition; to it, at the action's speed.
        action = _route(
            "npc1",
            _overtake().gated({1: ElapsedTimeCondition(2.0, label="go")}),
            TrajectoryTiming(),
            speed=10.0,
        )
        _run(action, npc.actor, 1.5)
        # Placed against where npc1 started (5 m along R0): 10 m on, one lane left.
        assert (npc.actor.x, npc.actor.y) == (pytest.approx(15.0), pytest.approx(-3.5))
        assert action.held_vertex == 1
        _run(action, npc.actor, 2.0, start=1.5)
        assert action.finished
        assert (npc.actor.x, npc.actor.y) == (pytest.approx(25.0), pytest.approx(-3.5))

    def test_it_is_placed_once_at_the_start_not_every_tick(self, npc: _Entity) -> None:
        ego = _Entity(_Actor(x=2.0, y=0.0))
        register_entity("ego", ego)
        try:
            ahead_of_ego = Trajectory(
                "ahead",
                [
                    TrajectoryVertex(CarlaWorldPose(5.0, 0.0, 0.0), _time(0.0)),
                    TrajectoryVertex(
                        RelativeLanePose(20.0, entity_ref="ego"), _time(1.0)
                    ),
                ],
            )
            action = _route("npc1", ahead_of_ego, TrajectoryTiming())
            _run(action, npc.actor, 0.5)
            ego.actor.x = 12.0  # the reference moves on; the path does not
            _run(action, npc.actor, 1.0, start=0.5)
        finally:
            unregister_entity("ego")
        assert action.finished
        assert npc.actor.x == pytest.approx(22.0)

    def test_it_waits_for_a_reference_that_is_not_there_yet(self, npc: _Entity) -> None:
        trajectory = Trajectory(
            "behind",
            [
                TrajectoryVertex(CarlaWorldPose(5.0, 0.0, 0.0), _time(0.0)),
                TrajectoryVertex(RelativeLanePose(-2.0, entity_ref="late"), _time(1.0)),
            ],
        )
        action = _route("npc1", trajectory, TrajectoryTiming())
        _run(action, npc.actor, 0.2)
        assert npc.actor.teleports == 0
        assert npc.released == 0

        late = _Entity(_Actor(x=20.0, y=0.0))
        register_entity("late", late)
        try:
            _run(action, npc.actor, 1.5, start=0.2)
        finally:
            unregister_entity("late")
        assert action.finished
        assert npc.actor.x == pytest.approx(18.0)

    def test_a_repeat_waits_for_a_reference_gone_since_the_last_run(
        self, npc: _Entity
    ) -> None:
        """The last run's arrival does not end a run still waiting to start."""
        trajectory = Trajectory(
            "hop",
            [
                TrajectoryVertex(RelativeLanePose(entity_ref="lead"), _time(0.0)),
                TrajectoryVertex(RelativeLanePose(5.0, entity_ref="lead"), _time(0.5)),
            ],
        )
        action = _route("npc1", trajectory, TrajectoryTiming(), once=False)
        world = _World()
        register_entity("lead", _Entity(_Actor(x=20.0, y=0.0)))
        elapsed = 0.0
        try:
            while not action.finished and elapsed < 2.0:
                action.tick(world, elapsed)
                npc.actor.step(0.05, driven=False)
                elapsed += 0.05
        finally:
            unregister_entity("lead")
        assert action.finished
        stopped = npc.actor.x
        # The lead is gone: the next runs wait, and nothing reports an end.
        for _ in range(20):
            action.tick(world, elapsed)
            npc.actor.step(0.05, driven=False)
            elapsed += 0.05
            assert not action.finished
        assert npc.actor.x == pytest.approx(stopped)

    def test_a_missing_reference_is_warned_about_once(
        self, npc: _Entity, caplog: pytest.LogCaptureFixture
    ) -> None:
        trajectory = Trajectory(
            "behind",
            [
                TrajectoryVertex(CarlaWorldPose(5.0, 0.0, 0.0), _time(0.0)),
                TrajectoryVertex(
                    RelativeLanePose(-2.0, entity_ref="nobody"), _time(1.0)
                ),
            ],
        )
        action = _route("npc1", trajectory, TrajectoryTiming())
        with caplog.at_level("WARNING"):
            _run(action, npc.actor, 1.0)
        assert sum("'nobody'" in r.getMessage() for r in caplog.records) == 1

    def test_a_repeated_run_is_placed_afresh(self, npc: _Entity) -> None:
        trajectory = Trajectory(
            "hop",
            [
                TrajectoryVertex(RelativeLanePose(), _time(0.0)),
                TrajectoryVertex(RelativeLanePose(5.0), _time(0.5)),
            ],
        )
        action = _route("npc1", trajectory, TrajectoryTiming(), once=False)
        world = _World()
        elapsed = 0.0
        ends: list[float] = []
        while len(ends) < 2 and elapsed < 5.0:
            was = action.finished
            action.tick(world, elapsed)
            npc.actor.step(0.05, driven=False)
            elapsed += 0.05
            if action.finished and not was:
                ends.append(npc.actor.x)
        # Each run starts where the last one stopped and goes 5 m further.
        assert ends == [pytest.approx(10.0), pytest.approx(15.0)]
