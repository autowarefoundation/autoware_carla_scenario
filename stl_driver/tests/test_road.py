# SPDX-License-Identifier: Apache-2.0
"""A requested lateral offset kept on the road the map shows, through the policy."""

from __future__ import annotations

import json
import logging
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from carla_driver_interface.driver import DriveContext, SessionState
from carla_driver_interface.geometry import Pose, Trajectory
from carla_driver_interface.protocol import (
    CarlaRendererData,
    DynamicState,
    TrafficLightState,
    Vec3,
)

from stl_driver import policy as policy_module
from tests.conftest import made_up_ego
from tests.fake_world import FakeWorld
from tests.test_closed_loop import shared_policy


class _Road:
    """A road reaching ``left`` and ``right`` of every point, and nothing past
    its edges; records what it was asked."""

    def __init__(self, left: float, right: float) -> None:
        self.left, self.right = left, right
        self.points: np.ndarray | None = None
        self.headings: np.ndarray | None = None

    def drivable_extent(self, points, headings, reach_m=20.0):
        n = len(headings)
        self.points, self.headings = np.asarray(points), np.asarray(headings)
        return np.full(n, self.left), np.full(n, self.right)


def _straight_rig(n: int = 60) -> np.ndarray:
    xs = np.arange(n, dtype=np.float64) * 2.0
    return np.stack([xs, np.zeros(n), np.zeros(n)], axis=1)


def _context(
    uuid: str, offset: float, road, anchor: Pose | None = None, time_now_us: int = 0
) -> DriveContext:
    anchor = anchor or Pose.identity()
    session = SessionState(uuid=uuid, seed=0, scene_id="t", cameras={})
    session.route_waypoints_in_rig = _straight_rig()
    session.ego_trajectory = Trajectory([time_now_us], [anchor])
    session.dynamic_states = [DynamicState(linear_velocity=Vec3(x=5.0, y=0.0, z=0.0))]
    data = CarlaRendererData(
        ego_traffic_light=TrafficLightState.TRAFFIC_LIGHT_STATE_NONE,
        ego_traffic_light_distance_m=-1.0,
        speed_limit_mps=13.9,
        lateral_offset_m=offset,
    )
    return DriveContext(
        session=session,
        time_now_us=time_now_us,
        time_query_us=time_now_us + 100_000,
        renderer_data=data,
        map=road,
    )


def _kept(policy, offset: float, road, anchor: Pose | None = None, uuid: str = "road") -> float:
    """The offset the policy drives where the ego is, asked ``offset`` on ``road``."""
    result = policy.drive(_context(uuid, offset, road, anchor))
    policy.on_session_close(SessionState(uuid=uuid, seed=0, scene_id="t", cameras={}))
    if offset == 0.0:
        assert "lateral_offset_on_road_m" not in result.debug_scalars
        return 0.0
    assert result.debug_scalars["lateral_offset_asked_m"] == offset
    return result.debug_scalars["lateral_offset_on_road_m"]


@pytest.fixture(scope="module")
def policy():
    return shared_policy()


def _inside(policy) -> float:
    """How far from the road's edge the ego's centre keeps: half its width
    and its tracking error (`Limits.ego_tracking_error_m`)."""
    limits = made_up_ego(policy.config).limits
    return limits.ego_width_m / 2.0 + limits.ego_tracking_error_m


def test_an_offset_towards_the_edge_stops_short_of_it(policy):
    # The right edge 3.5 m from the route: the side keeps the tracking error in.
    kept = _kept(policy, -3.5, _Road(left=5.25, right=3.5))
    assert kept == pytest.approx(-(3.5 - _inside(policy)))


def test_an_offset_with_room_is_driven_as_asked(policy):
    assert _kept(policy, 3.5, _Road(left=3.5 + _inside(policy) + 0.5, right=1.75)) == (
        pytest.approx(3.5)
    )


def test_no_offset_asks_nothing_of_the_map(policy):
    road = _Road(left=5.25, right=1.75)
    _kept(policy, 0.0, road)
    assert road.points is None


def test_a_lane_narrower_than_the_car_keeps_the_route(policy):
    assert _kept(policy, -1.0, _Road(left=0.9, right=0.9)) == pytest.approx(0.0)
    assert _kept(policy, 1.0, _Road(left=0.9, right=0.9)) == pytest.approx(0.0)


def test_a_route_on_no_road_the_map_knows_drives_the_offset_as_asked(policy):
    assert _kept(policy, -3.5, _Road(left=0.0, right=0.0)) == pytest.approx(-3.5)


def test_the_road_is_asked_in_the_maps_frame(policy):
    road = _Road(left=5.25, right=1.75)
    anchor = Pose.from_xyz_yaw(100.0, 50.0, 0.0, math.pi / 2)
    _kept(policy, -1.0, road, anchor)
    assert road.points is not None and road.headings is not None
    # The rig's +x is the local +y here.
    np.testing.assert_allclose(road.points[:, 0], 100.0, atol=1e-9)
    np.testing.assert_allclose(road.points[:, 1], 50.0 + _straight_rig()[:, 0], atol=1e-9)
    np.testing.assert_allclose(road.headings, math.pi / 2)


class _Unreadable:
    """A map that cannot say where the road is (an xodr-only map set, say)."""

    def __init__(self) -> None:
        self.asked = 0

    def drivable_extent(self, points, headings, reach_m=20.0):
        self.asked += 1
        raise ValueError("no Lanelet2 map")


class _Broken:
    """A map that fails for a reason of its own, not for want of a road."""

    def drivable_extent(self, points, headings, reach_m=20.0):
        raise RuntimeError("the map server went away")


def test_an_unreadable_map_is_forgotten_with_its_session(policy, caplog):
    # One policy serves every session of a run: a map that could not say where
    # the road is must not switch clamping off for the sessions after it.
    edge = 3.0 - _inside(policy)
    unreadable = _Unreadable()
    session = SessionState(uuid="unreadable", seed=0, scene_id="t", cameras={})
    try:
        with caplog.at_level(logging.WARNING, logger="stl_driver.policy"):
            for step in range(3):
                result = policy.drive(
                    _context("unreadable", 3.5, unreadable, time_now_us=step * 100_000)
                )
                assert result.debug_scalars["lateral_offset_on_road_m"] == pytest.approx(3.5)
        # Reported once, and not asked again, for the rest of that session.
        assert unreadable.asked == 1
        warnings = [r for r in caplog.records if "cannot say" in r.getMessage()]
        assert len(warnings) == 1
        assert "no Lanelet2 map" in caplog.text
    finally:
        policy.on_session_close(session)
    # The next session's map can say: the offset is clamped again.
    assert _kept(policy, 3.5, _Road(left=3.0, right=3.0), uuid="readable") == pytest.approx(edge)


def test_a_map_that_fails_otherwise_fails_the_step(policy):
    """Only a `ValueError` is the map saying it cannot tell; anything else is
    a fault, raised from `drive` as it was before the core moved to Rust."""
    with pytest.raises(RuntimeError, match="map server went away"):
        _kept(policy, 3.5, _Broken(), uuid="broken")


# -- closed loop, with a map ---------------------------------------------------

_MAP_ID = "Strip-000000000000"


def _write_map_set(
    map_dir: Path,
    oncoming_from_m: float = 1.75,
    road_border_at_m: float | None = None,
    stop_sign_at_m: float | None = None,
) -> None:
    """A Lanelet2 map set: the ego's lane (y -1.75..1.75), an oncoming one left
    of it from ``oncoming_from_m``, and a bicycle lane right of it; with a
    ``road_border`` line along y ``road_border_at_m``, and a stop sign's
    line across the ego's lane at x ``stop_sign_at_m``, when given."""
    directory = map_dir / _MAP_ID
    directory.mkdir(parents=True)
    xs = np.linspace(-50.0, 1600.0, 34)
    strips = {
        1: (-1.75, 1.75, "road"),
        2: (oncoming_from_m, oncoming_from_m + 3.5, "road"),
        3: (-4.75, -1.75, "bicycle_lane"),
    }
    nodes, ways, relations = [], [], []
    for k, (y0, y1, subtype) in strips.items():
        left = [k * 1000 + j for j in range(len(xs))]
        right = [k * 1000 + 500 + j for j in range(len(xs))]
        for j, x in enumerate(xs):
            nodes.append((left[j], x, y1))
            nodes.append((right[j], x, y0))
        ways += [(k * 10, left, ""), (k * 10 + 1, right, "")]
        relations.append(
            f'<relation id="{k * 100}"><member type="way" ref="{k * 10}" role="left"/>'
            f'<member type="way" ref="{k * 10 + 1}" role="right"/>'
            f'<tag k="type" v="lanelet"/><tag k="subtype" v="{subtype}"/></relation>'
        )
    if road_border_at_m is not None:
        border = [9000 + j for j in range(len(xs))]
        nodes += [(border[j], x, road_border_at_m) for j, x in enumerate(xs)]
        ways.append((90, border, '<tag k="type" v="road_border"/>'))
    if stop_sign_at_m is not None:
        nodes += [(9500, stop_sign_at_m, -1.75), (9501, stop_sign_at_m, 1.75)]
        nodes += [(9502, stop_sign_at_m + 1.0, -2.5), (9503, stop_sign_at_m + 1.0, -2.0)]
        ways.append((95, [9500, 9501], '<tag k="type" v="stop_line"/>'))
        ways.append(
            (96, [9502, 9503], '<tag k="type" v="traffic_sign"/><tag k="subtype" v="stop_sign"/>')
        )
        relations.append(
            '<relation id="9600"><member type="way" ref="96" role="refers"/>'
            '<member type="way" ref="95" role="ref_line"/>'
            '<tag k="type" v="regulatory_element"/><tag k="subtype" v="traffic_sign"/></relation>'
        )
        relations[0] = relations[0].replace(
            "</relation>",
            '<member type="relation" ref="9600" role="regulatory_element"/></relation>',
        )
    osm = ["<osm>"]
    osm += [
        f'<node id="{i}" lat="0" lon="0"><tag k="local_x" v="{x}"/>'
        f'<tag k="local_y" v="{y}"/></node>'
        for i, x, y in nodes
    ]
    osm += [
        f'<way id="{i}">' + "".join(f'<nd ref="{n}"/>' for n in refs) + tags + "</way>"
        for i, refs, tags in ways
    ]
    osm += relations + ["</osm>"]
    (directory / "lanelet2_map.osm").write_text("".join(osm))
    files = {
        "manifest.json": {
            "map_id": _MAP_ID,
            "map_name": "Strip",
            "source": "map.xodr",
            "ir": "map.ir.json",
            "read_trace": "read.trace.json",
            "formats": {
                "lanelet2": {
                    "path": "lanelet2_map.osm",
                    "trace": "lanelet2.trace.json",
                    "provided": True,
                }
            },
        },
        "map.ir.json": {},
        "read.trace.json": {"links": []},
        "lanelet2.trace.json": {"links": []},
    }
    for name, content in files.items():
        (directory / name).write_text(json.dumps(content))
    (directory / "map.xodr").write_text("<OpenDRIVE/>")


class _Drifting(FakeWorld):
    """Asks for a lateral offset, on a world whose map the policy can open."""

    def __init__(self, *args, offset: float, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.offset = offset

    def environment(self, pose, now_us):
        data = super().environment(pose, now_us)
        data.velocity_limit_mps = 10.0
        data.lateral_offset_m = self.offset
        data.map_id = _MAP_ID
        return data


@pytest.mark.slow
def test_it_drifts_to_the_road_edge_and_no_further(tmp_path: Path):
    _write_map_set(tmp_path)
    xs = np.arange(0.0, 1500.0, 2.0)
    route = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    policy = shared_policy()
    policy.map_dir = str(tmp_path)
    try:
        # To the right, towards the bicycle lane: the side stops the tracking
        # error inside the road, 1.75 m less that and half the width off the
        # route (none, the lane's edge already nearer than the tracking error).
        right = _Drifting(route, speed_limit_mps=8.33, horizon_m=200.0, offset=-3.5).run(
            policy, 120
        )
        # To the left, onto the oncoming lane: the road is there, to 5.25 m.
        left = _Drifting(route, speed_limit_mps=8.33, horizon_m=200.0, offset=3.5).run(policy, 120)
    finally:
        policy.map_dir = None
    kept = max(1.75 - _inside(policy), 0.0)
    assert np.asarray(right.route_errors_m[-20:]) == pytest.approx(kept, abs=0.1)
    assert np.asarray(left.route_errors_m[-20:]) == pytest.approx(
        min(3.5, 5.25 - _inside(policy)), abs=0.1
    )


def test_a_road_border_is_across_a_segment_only_where_it_crosses_it(tmp_path: Path):
    _write_map_set(tmp_path, oncoming_from_m=3.25, road_border_at_m=2.5)
    path = tmp_path / _MAP_ID / "lanelet2_map.osm"
    query = policy_module._RoadQuery(SimpleNamespace(path=path, format="lanelet2"))
    starts = [[100.0, 1.65], [100.0, 1.65], [-80.0, 1.65], [100.0, 2.5]]
    ends = [[100.0, 3.35], [100.0, 2.4], [-80.0, 3.35], [100.0, 2.6]]
    assert query.barriers_across(starts, ends) == [True, False, False, True]
    # A map that is not Lanelet2 cannot say: a barrier everywhere.
    other = policy_module._RoadQuery(SimpleNamespace(path=path, format="opendrive"))
    assert other.barriers_across(starts, ends) == [True] * 4


@pytest.mark.slow
@pytest.mark.parametrize(
    ("strip_m", "road_border_at_m", "kept_m"),
    [(1.5, None, 3.5), (3.0, None, None), (1.5, 2.5, None)],
)
def test_it_drifts_across_an_unmapped_painted_area_only_if_narrow_and_unbarred(
    tmp_path: Path, strip_m: float, road_border_at_m: float | None, kept_m: float | None
):
    # The oncoming lane `strip_m` past the edge of the ego's, nothing mapped
    # between: across 1.5 m (under `road_bridge_m`) the road goes on to it,
    # unless a road border lies across the gap.
    _write_map_set(tmp_path, oncoming_from_m=1.75 + strip_m, road_border_at_m=road_border_at_m)
    xs = np.arange(0.0, 1500.0, 2.0)
    route = np.stack([xs, np.zeros_like(xs), np.zeros_like(xs)], axis=1)
    policy = shared_policy()
    if kept_m is None:
        # Kept to the ego's lane, its side the tracking error inside its edge.
        kept_m = max(1.75 - _inside(policy), 0.0)
    policy.map_dir = str(tmp_path)
    try:
        left = _Drifting(route, speed_limit_mps=8.33, horizon_m=200.0, offset=3.5).run(policy, 120)
    finally:
        policy.map_dir = None
    assert np.asarray(left.route_errors_m[-20:]) == pytest.approx(kept_m, abs=0.1)
